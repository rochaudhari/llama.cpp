# Policy for the KV-swap v2 design: admission, eviction, resume and deadline (simulation, 2026-11-03)

The v2 KV-swap branch (`llama-kv-swap-mvp-v2`, 3fa45f3ce) implements its memory estimator (SPEC-0001) and request pause and wait (SPEC-0001.5). Admission (SPEC-0002), replay (SPEC-0003) and eviction (SPEC-0004) are drafts. This note proposes the policy those drafts leave open, and checks it and v2's own rules in the simulator described in KVSWAP.md.

Nothing here is implemented in llama.cpp or was run on a GPU. Every number comes from `scripts/kvswap_sim.py`, whose step and copy costs are fitted to A40 measurements. Result 8 compares the design with a later branch that pauses requests at free-cell watermarks instead of evicting them.

## Proposal

Foundation: evict by recompute, with no RAM snapshots, as v2 does. Copies to RAM run on the inference thread, and in KVSWAP.md snapshots didn't beat recompute.

1. **Admission check: known work plus v2's shared guard (1 batch).** Nothing is reserved for output by default; reservation is opt-in, per server or per request.
   - Once evictions recompute, reserving for output never beat reserving nothing, except on MoE agent loads.
   - Extra slack at admission costs batching all the time (result 4).
2. **Admission order: the oldest queued request that fits (v2's order), but the oldest can be overtaken at most as many times as there are slots.**
   - Strict arrival order leaves space unused behind a large request.
   - Unlimited overtaking can push a large request back forever. A counter bounds it without a timer.
3. **No admissions while an evicted request waits.** Otherwise new requests take the space it needs. Read literally, v2 keeps admitting, and on generic loads that evicts five times as often (results 6 and 7).
4. **Each step: fill prompt chunks in arrival order,** not slot order. The protected oldest request then always gets batch room first.
5. **When a step doesn't fit:**
   1. reclaim idle slots;
   2. hold back the first chunk of a request with nothing in the cache yet (unless it is the oldest). Waiting a step is free; an eviction isn't.
   3. evict the request with the fewest tokens to replay. llama.cpp keeps nothing of freed cells, so every eviction is a full recompute. Never evict the oldest running request, which guarantees every request finishes, and never the last runnable one. Ties go to the newer request.
6. **Resume: the oldest evicted request first, once its replay, its next step and a quarter of the pool are free** (capped at the pool size).
   - Resuming whichever request fits loses goodput on long outputs.
   - The slack is a back-off, as in TCP: coming back into a full pool causes the next eviction.
7. **Deadline: only for requests that haven't started,** timed from arrival until the first prompt chunk runs. Off by default; a server option with a per-request override; expiry returns 503 (unavailable).
   - Started requests always finish and their wait is bounded, so expiring them throws work away and truncates the answer.
   - The queue is the only wait that can grow without bound.
   - Clients already time out, and llama-server cancels queued and running requests when the client disconnects.

**Starvation-freedom** comes from rules 2 and 3 and from never evicting the oldest, not from the deadline. While an evicted request waits, nothing new starts, so the set of requests can only shrink. The oldest running request always progresses, and every request eventually becomes the oldest.

**Open dials:**
- the resume slack: an eighth of the pool gives shorter evicted waits;
- the overtaking cap: more than the number of slots gives more throughput on agent loads with many slots.

## Differences from v2's specs

| | v2's specs | Proposal |
|---|---|---|
| Admission order | oldest feasible waiter; starvation bounded by the deadline (SPEC-0002 ADM-3) | the same, with an overtaking cap |
| Admission stop | while the running set is over budget (SPEC-0004 EVI-6) | while any evicted request waits |
| Prompt chunks | slot order (llama-server today) | arrival order |
| First chunk of a request with nothing cached | evicts a cached request (as simulated) | waits a step |
| Victim | fewest retained tokens, ties by slot id (SPEC-0004) | the same, never the oldest running request, ties to the newer |
| Resume | oldest feasible waiter; slack is open question 3 of SPEC-0004 | strictly the oldest; a quarter of the pool |
| Deadline | any wait without progress, queued or evicted (SPEC-0001.5 WAIT-4) | queued requests only; off by default |

## Results

Simulator policies:
- `v2-g` is v2 as simulated: v2's eviction and resume, with arrival-order admission and no admissions while an evicted request waits.
- `v2-lit` reads the specs literally.
- `proposal` is the design above.
- The others are intermediate steps, listed in the docstring of `kvswap_sim.py`.

Settings:
- All runs use the launch-order fix (`--idle-before-load`), both models, and light and heavy output tails. With the heavy tail, 10% of generic requests generate 20x the median output.
- `rel` is goodput over the best policy's at the same point.
- No policy failed a request in any of these runs; no deadline was set.

### 1. Reservation at admission (grid9)

Goodput vs the best, light / heavy tail, all points:

| policy | MoE agents | MoE generic | dense agents | dense generic |
|---|---|---|---|---|
| known work + guard (`v2-g`) | 0.92 / 0.94 | 0.97 / 0.98 | 0.99 / 0.99 | 1.00 / 1.00 |
| known work only (`v2-k`) | 0.92 / 0.95 | 0.97 / 0.98 | 0.99 / 1.00 | 1.00 / 1.00 |
| + 1x average output (`v2-m1`) | 0.92 / 0.94 | 0.96 / 0.97 | 0.99 / 0.99 | 0.97 / 0.97 |
| + 2x average output (`v2-m2`) | 0.91 / 0.94 | 0.94 / 0.95 | 0.99 / 0.98 | 0.91 / 0.90 |
| full `max_tokens` (`admit`) | 0.97 / 0.96 | 0.86 / 0.88 | 0.81 / 0.83 | 0.64 / 0.67 |
| 1x average, swap on overflow (`hybrid`) | 0.92 / 0.94 | 0.96 / 0.97 | 1.00 / 0.99 | 0.97 / 0.97 |

- Reserving nothing is best or within 1% everywhere except MoE agent loads, where reserving full `max_tokens` is 2-5% better.
- The cost is churn. With the heavy tail on generic loads there are 68 evictions per run, the same request is evicted up to 11 times (p90 of points), and replays are 20% of the prompt tokens.
- Hence: reserve nothing by default, with reservation opt-in.

### 2. Victim (grid10, grid10s)

Generic loads, heavy tail, MoE, at the 578 points that evict. The dense model gives the same token numbers.

| rule | replayed per generated token | requests evicted 3+ times per run (of 200) | most evictions of one request | goodput vs best, mean / worst point |
|---|---|---|---|---|
| fewest tokens, v2's resume order (`v2-g`) | 0.72 | 12.7 | 25 | 0.995 / 0.934 |
| fewest tokens (`v2-few`) | 0.61 | 12.1 | 15 | 0.999 / 0.984 |
| newest first (`v2-new`) | 0.66 | 9.0 | 11 | 0.994 / 0.955 |
| fewest, never the oldest (`v2-old`) | 0.62 | 11.9 | 19 | 0.998 / 0.984 |
| fewest, cap of 2 evictions, then newest (`v2-cap`) | 0.65 | 5.4 | 10 | 0.995 / 0.937 |

- With the light tail, newest-first replays 25% more than fewest tokens, and never-the-oldest 4% more.
- At half and double prompt cost (`--prefill-scale`, grid10s) the ranking is the same, and the token numbers move by a few percent at most.
- Ties to the newer request (`prop`) matched `v2-old` exactly at 15 of 16 sampled points.
- Who pays (grid11): fewest tokens puts 64-65% of evictions on the smaller half of requests with the light tail (newest-first: 50%), and 47-49% with the heavy tail (40%). The smaller half's p99 latency is the same under every rule, within about 1%.

### 3. Resume order and slack (grid11, grid11r, grid11f, grid11s, grid12; samples `room`, `room-hw`, `mid-replay`)

Resume order, strict oldest (`prop`) vs the oldest that fits (`prop-ff`), both with 4 batches of slack. MoE, generic loads, heavy tail:

| condition | strict: goodput mean / worst point | oldest that fits: mean / worst point | longest evicted wait (p90 of points), strict -> fits |
|---|---|---|---|
| normal | 0.999 / 0.983 | 0.998 / 0.945 | 738 -> 538 s |
| double prompt cost | 0.999 / 0.976 | 0.996 / 0.902 | 741 -> 601 s |
| CPU 4x slower (`--cpu-scale 4`) | 0.998 / 0.964 | 0.997 / 0.932 | 805 -> 617 s |
| CPU 8x slower | 0.997 / 0.950 | 0.996 / 0.926 | 926 -> 717 s |

- Waits are 19-27% shorter when resuming whichever fits, but only at the most overloaded quarter of points. At the median point both orders give the same longest wait.
- The worst points of the oldest-that-fits order are all long-output loads: a 128K pool, 16 slots, short prompts and a 4K median output. Requests that come back ahead of the oldest are evicted again later with longer contexts, which means 60% more replay.
- With 1 batch of slack, the oldest-that-fits order replays 20% more than strict order, and at double prompt cost its worst point drops to 0.86.

Resume slack, strict order, 1 -> 4 batches (grid11 vs grid11r4):
- evictions down 29%;
- requests evicted 3+ times down 55% (heavy tail) to 77% (light tail);
- replay down 15-17%;
- goodput from 0.1% lower to 0.8% higher;
- worst waits up 0-15%.

No slack at all is worst on evictions, replay and goodput.

Resume slack beyond 4 batches (sample `room`, 180 points that evict): the best slack grows with the pool, at about a quarter of it.

| pool | goodput vs best at 1 / 2 / 4 / 8 / 16 batches |
|---|---|
| 32K | 0.994 / **0.996** / **0.996** / 0.981 / 0.901 (worst point 0.47) |
| 64K | 0.986 / 0.989 / 0.992 / **0.994** / 0.987 |
| 128K | 0.992 / 0.993 / 0.994 / 0.997 / **0.998** |

- **A quarter of the pool, compared with 1 batch:**
  - 29-44% fewer evictions;
  - 18-28% less replay;
  - goodput 0.2-0.8% higher;
  - the longest evicted wait 2-19% longer.
- **Why it helps (`mid-replay`):** mostly not because it protects the request that just came back. Evictions within 100 steps of the victim's own resume are 15% of all evictions with no slack, 5% with 1 batch, and 2% with 4. The gain is that the pool isn't full the moment a request comes back, so there are fewer eviction episodes overall.
- **Speed and model (`room-hw`):** goodput vs the best of the four slacks.

| condition | dense: 1 batch / 1/8 / 1/4 / 1/2 of the pool | MoE: 1 batch / 1/8 / 1/4 / 1/2 of the pool |
|---|---|---|
| half prompt cost | 0.998 / 0.998 / 0.993 / 0.965 | 0.990 / 0.994 / 0.997 / 0.996 |
| normal | 0.996 / 0.999 / 0.995 / 0.971 | 0.984 / 0.990 / 0.995 / 0.997 |
| double prompt cost | 0.993 / 0.998 / 0.998 / 0.978 | 0.973 / 0.983 / 0.991 / 0.999 |
| CPU 4x slower | 0.995 / 0.998 / 0.997 / 0.977 | 0.962 / 0.973 / 0.985 / 0.999 |

- The dense model gains the most from batching and wants little slack.
- The MoE wants half the pool, and more so when prefill is dear or the CPU is slow.
- A quarter is within 1.4% of the best in every case.

### 4. Slack at admission vs at resume (samples `slack`, `admit-slack`)

The same amount of slack at admission or at resume, against 1 batch at both (sample `slack`, 180 points):

| slack | tokens per step | replay removed | replay removed per 1% of batching lost | goodput vs baseline (worst point) |
|---|---|---|---|---|
| 4 batches at resume | -1.2% | 15% | 12.7% | +0.4% (-2.3%) |
| 4 batches at admission | -7.6% | 60% | 7.8% | -3.1% (-22.5%) |
| a quarter of the pool at resume | -2.3% | 22% | 9.9% | +0.5% (-2.3%) |
| a quarter of the pool at admission | -15.2% | 72% | 4.8% | -4.4% (-22.5%) |

- **Why they differ:** admission slack holds requests back all the time, including calm periods when there is nothing to prevent. Resume slack only applies right after an eviction.
- **The exchange rate:** for each 1% of batching given up, resume slack removes 1.6-2.1x as much replay.
- **`admit-slack`** (4 batches at admission as well as at resume, 120 points): 1.7-4.7% less goodput, 7% fewer tokens per step, 56-72% fewer evictions.

### 5. Admission order (sample `admit-order`)

Strict arrival order (`prop`) vs the oldest that fits, uncapped and capped, all with a quarter-pool resume slack (sample `admit-order`, 180 generic and 120 agent points):

| | agents, heavy tail | agents, light tail | generic, heavy tail | generic, light tail |
|---|---|---|---|---|
| goodput, strict (worst point) | 0.965 (0.81) | 0.984 (0.94) | 0.988 (0.95) | 0.984 (0.94) |
| goodput, no cap | 0.998 (0.99) | 0.996 (0.93) | 0.998 (0.98) | 0.995 (0.96) |
| goodput, cap 4 | 0.982 (0.80) | 0.990 (0.89) | 0.992 (0.96) | 0.994 (0.96) |
| goodput, cap 16 | 0.992 (0.84) | 0.994 (0.91) | 0.994 (0.96) | 0.994 (0.95) |
| longest wait of any request (p90 of points), strict / no cap / cap 16 | 1039 / 1964 / 1626 s | 410 / 815 / 733 s | about the same | about the same |

- **Strict order loses 1.0-3.3% goodput** to head-of-line blocking.
- **Without a cap,** the longest waits roughly double on agent loads, because large requests are overtaken again and again, and evictions rise 53-69%.
- **Cap 16 keeps most of the gain and part of the protection.** Cap 4 gives up most of the gain on agent loads.
- The full grid (result 7) uses the number of slots, 8 or 16.

### 6. The admission stop (samples `admit-while-waiting`, `held-back`)

Holding new requests while an evicted request waits, vs admitting them if they fit (an evicted request that fits still comes back first). Sample `admit-while-waiting`, 120 points, 4 batches of resume slack.
- **Goodput:** the same, within 0.4%.
- **New requests barely gain.** Their first-token times change by less than 2% at the median and at p99, because they mostly wait behind the backlog anyway.
- **Evicted requests lose.** Their longest waits are 1.3-3.3x longer (p90 of points), with 56-103% more evictions and 42-56% more replay.

`held-back`: at heavily loaded points, the stop alone holds back a request that would otherwise fit for 14-17% of the time requests are queued; at lightly loaded points, 4-8%. It's more with 4 batches of resume slack than with 1. Result 7 shows the version that keeps admitting (`v2-lit`) on the full grid.

### 7. The whole design on the full grid (grid13)

Both models pooled; goodput is mean / p10 vs the best of the four:

| | `proposal` | `proposal-nocap` | `v2-g` | `v2-lit` |
|---|---|---|---|---|
| goodput, agents, heavy tail | 0.988 / 0.964 | 0.995 / 0.985 | 0.967 / 0.921 | 0.995 / 0.986 |
| goodput, agents, light tail | 0.989 / 0.968 | 0.993 / 0.980 | 0.982 / 0.946 | 0.993 / 0.980 |
| goodput, generic, heavy tail | 0.992 / 0.974 | 0.994 / 0.978 | 0.987 / 0.961 | 0.973 / 0.923 |
| goodput, generic, light tail | 0.995 / 0.985 | 0.995 / 0.986 | 0.989 / 0.965 | 0.984 / 0.950 |
| evictions per run, generic heavy | 74 | 76 | 96 | 369 |
| most evictions of one request, generic heavy | 14 | 15 | 26 | 144 |
| replayed per generated token, generic heavy | 0.60 | 0.61 | 0.71 | 2.04 |
| longest evicted wait (p90 of points), generic heavy | 1258 s | 1275 s | 669 s | 1837 s |
| median first-token time, generic heavy | 1684 s | 1570 s | 1843 s | 1515 s |

- **The proposal beats v2 as simulated in every group,** by 0.5-2.1% goodput with better p10. It has fewer evictions and less replay on heavy generic loads, and earlier first tokens.
- **Read literally, v2 churns on generic loads,** because it keeps admitting while evicted requests wait: five times the evictions, one request evicted up to 144 times, and a worst point of 0.71.
- **The cost:** in generic loads, evicted requests wait about twice as long as with `v2-g` (21 against 11 minutes at the p90 point with the heavy tail). In agent loads they wait about 20% longer. This comes from strict oldest-first resume plus the quarter-pool slack.
- **The cap only binds on agent loads with 16 slots.** There it costs 1-2% goodput (worst point 0.81 against 0.91 without it) and cuts the longest waits by 13-33%.

### 8. Pausing at watermarks instead of evicting (grid14, grid15)

A later branch, `llama-kv-swap-mvp-v3-clean` (ced8d91dd), drops eviction and pauses instead (`LLAMA_SERVER_KV_WATERMARKS=20,10`):
- at 20% free cells, only the oldest half of the running requests run, and admissions are held;
- at 10% free, only the oldest runs;
- paused requests keep their KV, and the levels drop only after a request finishes;
- a step that still doesn't fit takes master's path, which errors every request.

Simulator policies, with descriptive aliases:
- `watermark-pause` (alias of `v3-wm`) is modelled from that code. It includes llama-server's deferred queue (a held request is retried once per released slot) and the one-hour pause timeout.
- `master` is master with its retry at half the batch size: a step processes what fits, and only when no token fits does every request get an error.
- `admit-evict` (alias of `proposal`) is the design above.

Points under pressure (any of the three paused, evicted or errored), both models, 1,206-1,500 points per load. Each cell is master / watermark-pause / admit-evict:

| load | completed | points with errors | "error everyone" events per run | speed when error-free (share of points error-free) |
|---|---|---|---|---|
| agents, heavy tail | 9% / 46% / 100% | 98% / 75% / 0% | 7.4 / 4.7 / 0 | 1.00 (2%) / 0.72 (25%) / 1.00 (100%) |
| agents, light tail | 9% / 95% / 100% | 98% / 31% / 0% | 7.4 / 0.5 / 0 | 1.00 (2%) / 0.64 (69%) / 1.00 (100%) |
| generic, heavy tail | 33% / 72% / 100% | 93% / 71% / 0% | 14.2 / 6.2 / 0 | 1.00 (7%) / 0.94 (29%) / 1.00 (100%) |
| generic, light tail | 28% / 80% / 100% | 90% / 52% / 0% | 14.9 / 4.3 / 0 | 1.00 (10%) / 0.94 (48%) / 1.00 (100%) |

Columns:
- **completed:** requests for generic loads; for agent loads, workflows in which every request finished. There are no client retries.
- **"error everyone":** master's "Context size has been exceeded" path. Each event errors every request in flight, paused ones included.
- **speed when error-free:** completed per hour of the policy's own run time, measured only at points where it made no error, and compared with the fastest error-free policy there. A run that errors requests ends early, so plain goodput would reward errors.

Findings:
- **Pausing can't free memory.** When the requests still running outgrow the free cells, master's path errors every request. Errors are most frequent in small pools and with long outputs: in 32K pools, 51-100% of runs under pressure had errors.
- **Where it makes no error, `watermark-pause` is 6-36% slower than `admit-evict`.** Paused requests keep their KV, so batches shrink. It pauses 410-3,773 times per run, even on agent loads where `admit-evict` never evicts.
- **An eviction fallback alone doesn't close the gap.**
  - `v3-evict` (`watermark-pause` that evicts instead of erroring everyone) completes everything, except a few one-hour pause timeouts at 1% of heavy generic points, but stays 12-35% slower than `admit-evict`.
  - `prop-pause` (`admit-evict` with v3's pausing added) is 6-19% slower.
  - On generic loads, pausing cuts replay, from about 0.5 to 0.05-0.30 replayed tokens per generated token. But the smaller batches cost more than the replay saved.

## Limits

- Simulation only, calibrated on one A40 with two models (KVSWAP.md). None of it is implemented in llama.cpp.
- Runs are finite: 200 generic requests, or 10 agent workflows. Starvation can only show up as long waits, not as waits that never end, so the guarantees rest on the argument under Proposal.
- Most rule-by-rule checks are on samples of 120-300 points. The whole design was checked on the full grid.
- Not modelled:
  - prefix sharing between slots, which could let a replay reuse a shared prefix;
  - a best-effort RAM backup of evicted requests, which hasn't been tested at this eviction rate;
  - hybrid and recurrent models;
  - speculative decoding.
- The cap (the number of slots) and the quarter-pool slack are robust defaults, not optima. The best slack ranges from 1 batch (dense) to half the pool (MoE).
- Under sustained overload, queues grow without bound under every rule. On generic loads, the median first token at the median point came after 17-31 minutes. Shedding that load is left to the deadline.

## Data and reproduce

Raw results (`data/kvswap-sim/<run>/results.jsonl`) are not committed. Every run is seeded, so the commands below regenerate them. Commands run from `server-profiling/`. Full grids take about 10-25 minutes each with 28 jobs; follow-ups take 7-15 minutes, and samples 1-12 minutes.

```sh
cd scripts
X="--idle-before-load --out-margin 1.0"
for m in moe30b dense27b; do for t in light heavy; do
  python3 kvswap_grid.py --out ../data/kvswap-sim/grid9-$m-$t --policies v2-k,v2-g,v2-m1,v2-m2,admit,hybrid \
      --extra "$X --model $m --out-tail $t"
  python3 kvswap_grid.py --out ../data/kvswap-sim/grid10-$m-$t --policies v2-g,v2-few,v2-new,v2-old,v2-cap \
      --extra "$X --model $m --out-tail $t"
  for s in 0.5 2; do
    python3 kvswap_grid.py --grid generic --out ../data/kvswap-sim/grid10s-$m-$t-p$s --policies v2-few,v2-new,v2-old,v2-cap \
        --extra "$X --model $m --out-tail $t --prefill-scale $s"
  done
  python3 kvswap_grid.py --out ../data/kvswap-sim/grid13-$m-$t --policies proposal,proposal-nocap,v2-g,v2-lit \
      --extra "$X --model $m --out-tail $t"
  # result 8: the watermark branch, then the two pause-then-evict hybrids
  python3 kvswap_grid.py --out ../data/kvswap-sim/grid14-$m-$t --policies master,watermark-pause,admit-evict \
      --extra "$X --model $m --out-tail $t"
  python3 kvswap_grid.py --out ../data/kvswap-sim/grid15-$m-$t --policies v3-evict,prop-pause,admit-evict \
      --extra "$X --model $m --out-tail $t"
done; done
# follow-ups: generic points where grid10 evicted anything, both models and tails
python3 kvswap_eviction.py followup --out grid11 --policies v2-g,v2-new,v2-cap,prop,prop-ff,prop-cap
for r in 0 2 4; do
  python3 kvswap_eviction.py followup --out grid11r$r --policies prop --extra "--resume-room $r"
  python3 kvswap_eviction.py followup --out grid11f-r$r --policies prop-ff --extra "--resume-room $r"
done
for s in 0.5 2; do python3 kvswap_eviction.py followup --out grid11s-p$s --policies prop,prop-ff --extra "--prefill-scale $s"; done
python3 kvswap_eviction.py followup --out grid12-p2 --policies prop,prop-ff --extra "--resume-room 4 --prefill-scale 2"
for c in 4 8; do python3 kvswap_eviction.py followup --out grid12-c$c --policies prop,prop-ff --extra "--resume-room 4 --cpu-scale $c"; done
# samples (need grid10 and grid11)
for e in admit-while-waiting admit-slack slack room room-hw admit-order mid-replay held-back; do
  python3 kvswap_eviction.py sample $e
done
# tables
python3 kvswap_grid.py --summarize ../data/kvswap-sim/grid10-moe30b-heavy
python3 kvswap_eviction.py summary grid13
python3 kvswap_eviction.py compare old=prop@grid11r4 ff=prop-ff@grid11f-r4
python3 kvswap_eviction.py outcomes --runs grid14 --policies master,watermark-pause,admit-evict
python3 kvswap_eviction.py outcomes --runs grid15 --policies v3-evict,prop-pause,admit-evict
```
