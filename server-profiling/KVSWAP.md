# llama-server under unified-KV pressure: admit-evict (simulation, 2026-11-05)

With `--kv-unified`, all slots share one KV pool, and nobody knows how long a request's output will be. This proposes how llama-server should admit, evict and resume requests when they outgrow the pool. It is compared, in simulation, with master and with pausing requests at free-cell watermarks. Nothing here is implemented in llama.cpp yet.

## Problem

- A request is admitted on its prompt alone. Its output then grows until the running requests no longer fit.
- Master then retries the step at half the batch size. Once not even one token fits, every request in flight gets "Context size has been exceeded".
- At the simulated points under pressure, master completes 9% of agent workflows and 28-33% of generic requests.

## Approach: admit-evict

An evicted request is recomputed: its KV is freed, it keeps its tokens, and it replays them as a prompt when it resumes. Nothing is copied to RAM. Copies run on the inference thread, so every request waits for them, and they need RAM that the prompt cache also uses.

1. **Admit on known work.** A queued request starts if the pool can hold every running request's prompt and generated tokens plus one more token each, the new prompt plus one token, and one batch (`n_batch`) of guard. Nothing is reserved for output; a reservation can be opt-in, per server or per request.
   - Why: a reservation for unknown outputs holds cells back all the time, while an eviction costs only when an output actually grows.
2. **Start the oldest queued request that fits, but the oldest can be overtaken at most as many times as there are slots.**
   - Why: strict arrival order leaves space unused behind a large request, and unlimited overtaking can push a large request back forever. A counter bounds it without a timer.
3. **Nothing new starts while an evicted request waits.**
   - Why: new requests would take the space it needs, and the same requests would be evicted again and again.
4. **Fill prompt chunks in arrival order,** not slot order.
   - Why: the oldest request, which is never evicted, always gets batch room first.
5. **When a step doesn't fit:**
   1. reclaim idle slots;
   2. hold back the first chunk of a request with nothing cached yet (unless it is the oldest): waiting a step is free, an eviction isn't;
   3. evict the request with the fewest tokens to replay. Never the oldest running request and never the last one left in the step; ties go to the newer request.
6. **Resume the oldest evicted request first, once its replay, its next step and a quarter of the pool are free** (capped at the pool).
   - Why: the slack keeps the pool from being full the moment a request comes back, much as TCP backs off after a loss. A quarter of the pool was within 1.4% of the best slack for both models, at half and double prompt cost and with a 4x slower CPU.
7. **Deadline only for queued requests,** from arrival until the first prompt chunk runs. Off by default; a server option with a per-request override; 503 on expiry.
   - Why: started requests always finish and their wait is bounded, so expiring them throws work away and truncates the answer. The queue is the only wait that can grow without bound.

**Why nothing starves.** The oldest running request is never evicted, so it always progresses, and every request eventually becomes the oldest. While an evicted request waits, nothing new starts, so the set of requests can only shrink.

**Trade-offs:**
- **Replay.** On generic loads, 0.50-0.57 tokens are replayed per generated token; on agent loads with the heavy tail, 0.16.
- **Waits under overload.** Every request is served, so queues get long where arrivals outpace the server. On generic loads with the heavy tail, the median first token comes after 36 minutes at the median point (watermark-pause: 22 minutes, while erroring 28% of the requests). At the p90 point, an evicted request waits up to 22 minutes. Shedding such load is the deadline's job.
- **The overtaking cap** leaves some head-of-line blocking. On agent loads with 16 slots, it costs 1-2% throughput against no cap, and it cuts the longest waits by 13-33%.

## Benchmark

Policies:
- `master`: llama-server today, with its retry at half the batch size.
- `watermark-pause`: at 20% free cells, only the oldest half of the running requests run and admissions are held; at 10%, only the oldest runs. Paused requests keep their KV, and the level drops only after a request finishes. A held request waits in llama-server's deferred queue; a request paused for an hour gets an error. A step that still doesn't fit takes master's path.
- `admit-evict`: the approach above.

Each cell is master / watermark-pause / admit-evict:

| load | completed | points with errors | "error everyone" events per run | speed when error-free (share of points error-free) |
|---|---|---|---|---|
| agents, heavy tail | 9% / 46% / 100% | 98% / 75% / 0% | 7.4 / 4.7 / 0 | 1.00 (2%) / 0.72 (25%) / 1.00 (100%) |
| agents, light tail | 9% / 95% / 100% | 98% / 31% / 0% | 7.4 / 0.5 / 0 | 1.00 (2%) / 0.64 (69%) / 1.00 (100%) |
| generic, heavy tail | 33% / 72% / 100% | 93% / 71% / 0% | 14.2 / 6.2 / 0 | 1.00 (7%) / 0.94 (29%) / 1.00 (100%) |
| generic, light tail | 28% / 80% / 100% | 90% / 52% / 0% | 14.9 / 4.3 / 0 | 1.00 (10%) / 0.94 (48%) / 1.00 (100%) |

Columns:
- **completed:** requests for generic loads; for agent loads, workflows in which every request finished. Clients don't retry.
- **"error everyone":** master's "Context size has been exceeded" path. Each event errors every request in flight, paused ones included.
- **speed when error-free:** completed per hour of the policy's own run time, only at points where it made no error, against the fastest error-free policy there. A run that errors requests ends early, so plain throughput would reward errors.

Findings:
- **Pausing can't free memory.** When the running requests outgrow the free cells, watermark-pause takes master's path and errors every request. Errors are most frequent in small pools and with long outputs: in 32K pools, 51-100% of the points under pressure had errors.
- **Where it makes no error, watermark-pause is 6-36% slower than admit-evict.** Paused requests keep their KV, so batches shrink. It pauses 410-3,773 times per run, even on agent loads with the light tail, where admit-evict evicted at only 3 of 1,206 points.
- **admit-evict completed every request at every point, with no errors.**

## How it was measured

- **Simulator:** a step-level model of llama-server, covering the unified pool, slots, prompt chunks up to `n_batch`, the RAM prompt cache and its idle-slot saves. Step times are fitted to an A40 running Qwen3-30B-A3B (MoE) and Qwen3.6-27B (dense), both Q4_K_M; copy costs come from micro-benchmarks. On a real A40 server running master, a multi-turn load came within 5% of the simulator's wall time and generated tokens/s.
- **Same requests:** at each point, all three policies serve the same requests, and none knows output lengths. All three include the launch-order fix: idle slots are saved and cleared before a task loads its cached prompt, not after, so the load finds room.
- **Grid,** 1,512 points per model and output tail:
  - agent workflows of 4-8 parallel multi-turn subagents with tool-call gaps, contexts growing to 10-90K tokens;
  - generic loads of Poisson single requests;
  - pools of 32K-128K cells, 8 or 16 slots, attention over the whole pool or each request's own cells, an 8 or 32 GiB RAM cache, `max_tokens` tight or unset, 2 seeds;
  - light and heavy output tails: with the heavy tail, 10% of outputs are 20x the median.
- **Points under pressure:** the tables count only points where any policy paused, evicted or errored, 1,206-1,500 per load, both models pooled.

## Limits

- Simulation only, on one GPU and two models, with synthetic loads. In the real-server check, the simulator under-predicted the re-prefilled tokens of returning turns by about 25%, mostly from RAM-cache evictions.
- Runs are finite (200 generic requests or 10 agent workflows), so starvation can only show up as long waits. The guarantee rests on the argument above.
- Not modelled: prefix sharing between slots, a RAM backup of evicted requests, hybrid and recurrent models, speculative decoding.
- The deadline was off in every run.
- The overtaking cap (the number of slots) and the quarter-pool slack are robust defaults, not optima.

README.md has the commands to rerun everything.
