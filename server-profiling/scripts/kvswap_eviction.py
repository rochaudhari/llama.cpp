"""Eviction, resume and admission study for the KV-swap v2 design (KVSWAP-POLICY.md), on top of kvswap_sim.py and
kvswap_grid.py. Runs are read from and written to data/kvswap-sim/ (--data).

  followup  run policies on the generic grid points where a base grid evicted anything
  compare   paired comparison of policy runs (label=policy@run), by model and output tail, points that evict
  summary   every policy of one grid, both models pooled, by workload and output tail
  outcomes  completions, errors and speed when error-free, for policies that may error (the watermark comparison)
  sample    one of the quick experiments below, on points drawn from grid11 (and grid10 for agent loads)

usage: kvswap_eviction.py followup --out grid11 --policies prop,prop-ff [--base grid10] [--extra '--resume-room 2']
       kvswap_eviction.py compare old=prop@grid11 ff=prop-ff@grid11
       kvswap_eviction.py summary grid13
       kvswap_eviction.py outcomes --runs grid14 --policies master,watermark-pause,admit-evict
       kvswap_eviction.py sample room
"""
import argparse
import collections
import json
import multiprocessing
import os
import random
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kvswap_grid as kg  # noqa: E402
import kvswap_sim as ks  # noqa: E402

MODELS = ("moe30b", "dense27b")
TAILS = ("heavy", "light")
GENERIC_KEYS = list(next(kg.generic_grid()))
AGENT_KEYS = list(next(kg.agents_grid()))


def flags(model, tail):
    """The settings every grid of this study runs with."""
    return ["--idle-before-load", "--model", model, "--out-tail", tail, "--out-margin", "1.0"]


def load(data, run, policy=None):
    rows = []
    path = os.path.join(data, run, "results.jsonl")
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if "error" not in r and (policy is None or r["policy"] == policy):
                rows.append(r)
    return rows


def med(xs):
    return statistics.median(xs) if xs else 0


def quarter(cfg):
    """A quarter of the pool, in n_batch units of --resume-room."""
    return max(1, cfg["pool"] // 4 // 2048)


# followup ----------------------------------------------------------------------------------------------------------

def followup_job(job):
    dest, j = job
    return dest, kg.run_point(j)


def followup(a):
    jobs = []
    for m in a.models.split(","):
        for t in a.tails.split(","):
            pts = collections.defaultdict(list)
            for r in load(a.data, f"{a.base}-{m}-{t}"):
                if r["workload"] == "generic":
                    pts[kg.point_key(r)].append(r)
            dest = os.path.join(a.data, f"{a.out}-{m}-{t}")
            os.makedirs(dest, exist_ok=True)
            open(os.path.join(dest, "results.jsonl"), "w").close()
            extra = flags(m, t) + a.extra.split()
            for rs in pts.values():
                if any(r["drops"] for r in rs):
                    cfg = {k: rs[0][k] for k in GENERIC_KEYS}
                    jobs.append((sum(r["wall_s"] for r in rs),
                                 (dest, (cfg, rs[0]["seed"], a.policies.split(","), 600, extra))))
    jobs = [j for _, j in sorted(jobs, key=lambda x: -x[0])]   # longest first
    t0 = time.monotonic()
    with multiprocessing.Pool(a.jobs) as pool:
        for i, (dest, rows) in enumerate(pool.imap_unordered(followup_job, jobs), 1):
            with open(os.path.join(dest, "results.jsonl"), "a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            if i % 50 == 0 or i == len(jobs):
                print(f"{a.out}: {i}/{len(jobs)} points, {time.monotonic() - t0:.0f} s", file=sys.stderr, flush=True)


# compare -----------------------------------------------------------------------------------------------------------

def compare(a):
    specs = [(x.split("=")[0], *x.split("=")[1].split("@")) for x in a.specs]
    for tail in TAILS:
        for model in MODELS:
            data = {}
            for label, pol, run in specs:
                data[label] = {kg.point_key(r): r for r in load(a.data, f"{run}-{model}-{tail}", pol)
                               if r["workload"] == a.workload}
            keys = set.intersection(*(set(d) for d in data.values()))
            keys = [k for k in keys if any(data[lb][k]["drops"] for lb in data)]
            if not keys:
                continue
            print(f"\n{model}, {tail} tail, {a.workload}: {len(keys)} points that evict")
            print(f"{'variant':10} {'evict':>6} {'max1':>5} {'>=3x':>5} {'replay':>7} {'tok/st':>6} | {'rel':>5} {'p10':>5}"
                  f" {'min':>5} {'wait90':>6} {'gap90':>6} | {'small%':>6} {'evsm99':>6} {'evlg99':>6}")
            best = {k: max(kg.goodput(data[lb][k]) for lb in data) for k in keys}
            for label in data:
                rs = [data[label][k] for k in keys]
                rel = sorted(kg.goodput(data[label][k]) / best[k] for k in keys)
                m = lambda f: sum(r[f] for r in rs) / len(rs)   # noqa: E731
                ev = sum(r.get("evictions_small", 0) + r.get("evictions_large", 0) for r in rs)
                small = f"{sum(r.get('evictions_small', 0) for r in rs) / ev:6.0%}" if ev else f"{'-':>6}"
                print(f"{label:10} {m('drops'):6.1f} {max(r['evict_max'] for r in rs):5} {m('evict_ge3'):5.2f}"
                      f" {sum(r['tok_recompute'] for r in rs) / sum(r['tok_gen'] for r in rs):7.3f} {m('gen_per_step'):6.2f} |"
                      f" {sum(rel) / len(rel):5.3f} {ks.pct(rel, 10):5.3f} {rel[0]:5.3f}"
                      f" {ks.pct([r['wait_max_s'] for r in rs], 90):6.0f} {ks.pct([r['gap_max_s'] for r in rs], 90):6.0f} |"
                      f" {small} {med([r.get('ev_small_p99_steps', 0) for r in rs]):6.0f}"
                      f" {med([r.get('ev_large_p99_steps', 0) for r in rs]):6.0f}")
    print("\nevict = evictions per run; max1 = most evictions of one request; >=3x = requests evicted 3+ times per run;"
          " replay = replayed per generated token (pooled); tok/st = generated tokens per step; rel = goodput / best"
          " variant (mean, p10, worst point); wait90 / gap90 = p90 over points of the longest wait of an evicted"
          " request and of the worst pause between two tokens (s); small% = share of evictions on the smaller half of"
          " requests; evsm99 / evlg99 = p99 steps spent evicted, smaller / larger half (median over points)")


# summary -----------------------------------------------------------------------------------------------------------

def summary(a):
    for wl in ("agents", "generic"):
        for tail in TAILS:
            pts, pols = [], None
            for model in MODELS:
                d = collections.defaultdict(dict)
                for r in load(a.data, f"{a.run}-{model}-{tail}"):
                    if r["workload"] == wl:
                        d[kg.point_key(r)][r["policy"]] = r
                pols = pols or list(dict.fromkeys(p for v in d.values() for p in v))
                pts += [v for v in d.values() if len(v) == len(pols)]
            if not pts:
                continue
            ev = [p for p in pts if any(r["drops"] for r in p.values())]
            print(f"\n{wl}, {tail} tail: {len(pts)} points, {len(ev)} evict (both models)")
            print(f"{'policy':15} {'rel':>5} {'p10':>5} {'min':>5} | {'evict':>6} {'max1':>4} {'replay':>6} | {'wait90':>6}"
                  f" {'gap90':>6} | {'ttft50':>6} {'ttft99':>6} | {'lat99 sm':>8} {'lat99 lg':>8} | {'lwait90':>7}"
                  + (" | wf_max" if wl == "agents" else ""))
            for p in pols:
                rel = sorted(kg.goodput(x[p]) / max(kg.goodput(y) for y in x.values()) for x in pts)
                rs = [x[p] for x in pts]
                es = [x[p] for x in ev] or [{"drops": 0, "evict_max": 0, "tok_recompute": 0, "tok_gen": 1}]
                q = lambda k, pc=50: ks.pct([r.get(k, 0) for r in rs], pc)   # noqa: E731
                print(f"{p:15} {sum(rel) / len(rel):5.3f} {ks.pct(rel, 10):5.3f} {rel[0]:5.3f} |"
                      f" {sum(r['drops'] for r in es) / len(es):6.1f} {max(r['evict_max'] for r in es):4}"
                      f" {sum(r['tok_recompute'] for r in es) / max(1, sum(r['tok_gen'] for r in es)):6.3f} |"
                      f" {q('wait_max_s', 90):6.0f} {q('gap_max_s', 90):6.0f} | {q('ttft_p50_s'):6.0f} {q('ttft_p99_s'):6.0f} |"
                      f" {q('lat_small_p99_s'):8.0f} {q('lat_large_p99_s'):8.0f} | {q('longest_wait_max_s', 90):7.0f}"
                      + (f" | {q('wf_max_s'):6.0f}" if wl == "agents" else ""))
    print("\nrel = goodput / best policy at the point (mean, p10, worst); evict / max1 / replay over points that evict;"
          " wait90 = p90 over points of the longest wait of an evicted request (s); gap90 = the same for the worst pause"
          " between two tokens; ttft and lat99 (p99 latency of the smaller / larger half of requests) are medians over"
          " points (s); lwait90 = p90 over points of the longest wait without progress of any request; wf_max = median"
          " over points of the slowest workflow (s)")


# outcomes ----------------------------------------------------------------------------------------------------------

def outcomes(a):
    """Policies that may error, where goodput over a run's own length rewards erroring (a run that errors requests
    ends early): completions and errors first, then speed only where a policy made no error. Rows are the points under
    pressure, where any of the policies paused, evicted or errored. --policies takes names or label=name pairs."""
    specs = [x.split("=") if "=" in x else (x, x) for x in a.policies.split(",")]
    for wl in ("agents", "generic"):
        for tail in TAILS:
            pts = []
            for model in MODELS:
                d = collections.defaultdict(dict)
                for run in a.runs.split(","):
                    for r in load(a.data, f"{run}-{model}-{tail}"):
                        if r["workload"] == wl:
                            d[kg.point_key(r)][r["policy"]] = r
                pts += [{label: v[p] for label, p in specs} for v in d.values() if all(p in v for _, p in specs)]
            press = [x for x in pts if any(r["drops"] or r["pauses"] or r["failed"] for r in x.values())]
            if not press:
                continue
            unit = "workflows" if wl == "agents" else "requests"
            print(f"\n{wl}, {tail} tail: {len(press)} of {len(pts)} points under pressure, both models")
            print(f"{'policy':16} {'completed':>9} {'err pts':>7} {'err-all':>7} | {'speed':>5} {'p10':>5} {'at':>5} |"
                  f" {'evict':>6} {'pause':>6} | {'wait90':>6} {'gap90':>6} {'ttft50':>6}")
            for label, _ in specs:
                rs = [x[label] for x in press]
                done = sum(r["wf_ok"] if wl == "agents" else r["done"] for r in rs)
                total = sum(r["wf_started"] if wl == "agents" else r["requests"] for r in rs)
                ok = [x for x in press if x[label]["failed"] == 0]
                rel = sorted(kg.goodput(x[label]) / max(kg.goodput(r) for r in x.values() if r["failed"] == 0) for x in ok)
                speed = f"{sum(rel) / len(rel):5.3f} {ks.pct(rel, 10):5.3f}" if rel else f"{'-':>5} {'-':>5}"
                m = lambda k: sum(r[k] for r in rs) / len(rs)   # noqa: E731
                q = lambda k, pc=50: ks.pct([r[k] for r in rs], pc)   # noqa: E731
                print(f"{label:16} {done / total:9.1%} {1 - len(ok) / len(press):7.0%} {m('fail_all'):7.2f} | {speed}"
                      f" {len(ok) / len(press):5.0%} | {m('drops'):6.1f} {m('pauses'):6.1f} |"
                      f" {q('wait_max_s', 90):6.0f} {q('gap_max_s', 90):6.0f} {q('ttft_p50_s'):6.0f}")
    print("\ncompleted = requests (generic) or workflows with no errored request (agents); err pts = points with an"
          " errored request; err-all = 'Context size has been exceeded' events per run, each erroring every request in"
          " flight; speed = completed per hour of the policy's own run time vs the fastest error-free policy, only at"
          " points where it made no error (mean, p10), at = share of such points; evict / pause = per run; wait90 /"
          " gap90 = p90 over points of the longest wait of a paused or evicted request and of the worst pause between"
          " two tokens (s); ttft50 = median over points of the median first-token time (s). For policies that error,"
          " latencies cover only requests that did not error.")


# sample: policies and instruments that only these experiments use --------------------------------------------------

class AdmitGuard(ks.Proposal):
    """prop with --admit-guard (set on the args) batches of shared guard at admission instead of one."""
    name = "prop-adm"

    def can_launch(self, sim, r):
        if sim.waiters:
            return False
        run = sim.running()
        if not run:
            return True
        held = sum(x.prompt + x.done_gen + 1 for x in run)
        return held + r.prompt + 1 + self.a.admit_guard * self.a.n_batch <= sim.pool


class AdmitWhileWaiting(ks.Proposal):
    """prop, but new requests are admitted while an evicted request waits, if they fit; an evicted request that fits
    still comes back first."""
    name = "prop-aww"

    def can_launch(self, sim, r):
        if sim.waiters:
            self.restore(sim)
        run = sim.running()
        if not run:
            return True
        held = sum(x.prompt + x.done_gen + 1 for x in run)
        return held + r.prompt + 1 + self.a.n_batch <= sim.pool


ks.POLICIES.update({p.name: p for p in (AdmitGuard, AdmitWhileWaiting)})


def instrument_replays():
    """Count evictions of a request still replaying, of one with no new token since it resumed, and within 100 steps
    of its resume."""
    drop, resume = ks.Sim.drop, ks.Sim.resume_dropped

    def counted_drop(self, r, b, front=False):
        st = self.st
        st["mid_replay"] = st.get("mid_replay", 0) + (r.recompute > 0)
        st["no_progress"] = st.get("no_progress", 0) + (getattr(r, "gen_at_resume", None) == r.done_gen)
        st["soon"] = st.get("soon", 0) + (self.step_no - getattr(r, "resume_step", -10 ** 9) < 100)
        return drop(self, r, b, front)

    def marked_resume(self, r, newest):
        r.gen_at_resume, r.resume_step = r.done_gen, self.step_no
        return resume(self, r, newest)

    ks.Sim.drop, ks.Sim.resume_dropped = counted_drop, marked_resume


def instrument_held():
    """Time a request is queued; of that, time an evicted request waits; and time the first queued request would pass
    admission (known work + guard, a free slot) were it not for the waiting evicted request."""
    execute = ks.Sim.execute

    def timed_execute(self, b):
        t0, queued, waiting = self.t, bool(self.queue), bool(self.waiters)
        fit = False
        if queued and waiting and any(s.req is None for s in self.slots):
            held = sum(x.prompt + x.done_gen + 1 for x in self.running())
            fit = held + self.queue[0].prompt + 1 + self.a.n_batch <= self.pool
        execute(self, b)
        dt, st = self.t - t0, self.st
        st["t_queued"] = st.get("t_queued", 0.0) + dt * queued
        st["t_held_any"] = st.get("t_held_any", 0.0) + dt * (queued and waiting)
        st["t_held_fit"] = st.get("t_held_fit", 0.0) + dt * fit

    ks.Sim.execute = timed_execute


# sample: experiments -----------------------------------------------------------------------------------------------
# Each variant: (label, policy, function of the point's config returning extra flags, attributes set on the args).

def room(n):
    return lambda cfg: ["--resume-room", str(n)]


def pool_div(div):
    return lambda cfg: ["--resume-room", str(max(1, cfg["pool"] // div // 2048))]


def both(*fs):
    return lambda cfg: [x for f in fs for x in f(cfg)]


def const(*xs):
    return lambda cfg: list(xs)


EXPERIMENTS = {
    # new requests held back while an evicted request waits (the proposal) vs admitted if they fit
    "admit-while-waiting": dict(seed=9, n=30, variants=[("held", "prop", room(4), {}),
                                                        ("admitted", "prop-aww", room(4), {})]),
    # 4 batches of slack at admission as well as at resume
    "admit-slack": dict(seed=9, n=30, variants=[("prop", "prop", room(4), {}),
                                                ("admit 4", "prop-adm", room(4), {"admit_guard": 4})]),
    # the same amount of slack at admission or at resume, paired against 1 batch at both
    "slack": dict(seed=11, n=45, variants=[("base", "prop-adm", room(1), {"admit_guard": 1}),
                                           ("resume 4", "prop-adm", room(4), {"admit_guard": 1}),
                                           ("admit 4", "prop-adm", room(1), {"admit_guard": 4}),
                                           ("resume q", "prop-adm", pool_div(4), {"admit_guard": 1}),
                                           ("admit q", "prop-adm", room(1), {"admit_guard": "q"})]),
    # resume slack from 1 to 16 batches, by pool size
    "room": dict(seed=11, n=45, variants=[(f"{k} batches", "prop", room(k), {}) for k in (1, 2, 4, 8, 16)]),
    # resume slack as a share of the pool, at other prompt costs and CPU shares
    "room-hw": dict(seed=11, n=45, conditions=[("prompt 0.5x", ["--prefill-scale", "0.5"]), ("prompt 1x", []),
                                               ("prompt 2x", ["--prefill-scale", "2"]),
                                               ("CPU 4x slower", ["--cpu-scale", "4"])],
                    variants=[("1 batch", "prop", room(1), {}), ("1/8 pool", "prop", pool_div(8), {}),
                              ("1/4 pool", "prop", pool_div(4), {}), ("1/2 pool", "prop", pool_div(2), {})]),
    # admission order: strict arrival order vs the oldest that fits, uncapped and capped
    "admit-order": dict(seed=11, n=45, n_agents=30,
                        variants=[("strict", "prop", pool_div(4), {}), ("no cap", "proposal-nocap", const(), {}),
                                  ("cap 4", "proposal", const("--overtake-cap", "4"), {}),
                                  ("cap 16", "proposal", const("--overtake-cap", "16"), {})]),
    # who is evicted right after coming back
    "mid-replay": dict(seed=5, n=40, tails=("heavy",), instrument=instrument_replays,
                       variants=[(f"{k} batches", "prop", room(k), {}) for k in (0, 1, 2, 4)]),
    # how long the admission stop holds back a request that would otherwise fit
    "held-back": dict(seed=9, n=30, instrument=instrument_held,
                      variants=[(f"{k} batches", "prop", room(k), {}) for k in (1, 4)]),
}


def draw(data, e):
    """Points that evict under prop in grid11 (generic) and agent points of grid10, drawn in a fixed order."""
    rng = random.Random(e["seed"])
    items = []
    for tail in e.get("tails", TAILS):
        for model in MODELS:
            rows = sorted((r for r in load(data, f"grid11-{model}-{tail}", "prop") if r["drops"]), key=kg.point_key)
            items += [(model, tail, {k: r[k] for k in GENERIC_KEYS}, r["seed"]) for r in rng.sample(rows, e["n"])]
            if e.get("n_agents"):
                rows = sorted((r for r in load(data, f"grid10-{model}-{tail}", "v2-old") if r["workload"] == "agents"),
                              key=kg.point_key)
                items += [(model, tail, {k: r[k] for k in AGENT_KEYS}, r["seed"])
                          for r in rng.sample(rows, e["n_agents"])]
    return items


def sample_job(job):
    name, (model, tail, cfg, seed), cond, extra = job
    out = []
    for label, policy, fn, attrs in EXPERIMENTS[name]["variants"]:
        a = ks.parse(kg.argv_of(cfg, seed, 900) + flags(model, tail) + fn(cfg) + extra)
        for k, v in attrs.items():
            setattr(a, k, quarter(cfg) if v == "q" else v)
        r = ks.run_one(a, policy)
        r.update(cfg, seed=seed)
        out.append(r)
    return model, tail, cfg, cond, out


def sample(a):
    e = EXPERIMENTS[a.experiment]
    if "instrument" in e:
        e["instrument"]()
    items = draw(a.data, e)
    jobs = [(a.experiment, it, cond, extra) for it in items for cond, extra in e.get("conditions", [(None, [])])]
    res = []
    with multiprocessing.Pool(a.jobs) as pool:
        for r in pool.imap_unordered(sample_job, jobs):
            res.append(r)
    labels = [v[0] for v in e["variants"]]
    globals()["report_" + a.experiment.replace("-", "_")](res, labels)


def rel_goodput(points, i):
    return [kg.goodput(p[i]) / max(kg.goodput(q) for q in p) for p in points]


def report_admit_while_waiting(res, labels):
    for key in sorted({(m, t) for m, t, *_ in res}, key=lambda x: (x[1], x[0])):
        pts = [out for m, t, _, _, out in res if (m, t) == key]
        print(f"\n{key[0]} {key[1]} tail, {len(pts)} points")
        for i, label in enumerate(labels):
            rs, rel = [p[i] for p in pts], rel_goodput(pts, i)
            q = lambda k, pc=50: ks.pct([r[k] for r in rs], pc)   # noqa: E731
            print(f"  {label:9} goodput {sum(rel) / len(rel):.3f} (worst {min(rel):.3f}) | TTFT p50 {q('ttft_p50_s'):6.0f} s"
                  f" p99 {q('ttft_p99_s'):6.0f} s | evicted wait max p50/p90 {q('wait_max_s'):5.0f}/{q('wait_max_s', 90):5.0f} s"
                  f" | evictions {sum(r['drops'] for r in rs) / len(rs):5.1f} | replay/gen"
                  f" {sum(r['tok_recompute'] for r in rs) / sum(r['tok_gen'] for r in rs):.3f} | failed {sum(r['failed'] for r in rs)}")


def report_admit_slack(res, labels):
    for key in sorted({(m, t) for m, t, *_ in res}, key=lambda x: (x[1], x[0])):
        pts = [out for m, t, _, _, out in res if (m, t) == key]
        print(f"\n{key[0]} {key[1]} tail, {len(pts)} points")
        for i, label in enumerate(labels):
            rs, rel = [p[i] for p in pts], rel_goodput(pts, i)
            q = lambda k, pc=50: ks.pct([r[k] for r in rs], pc)   # noqa: E731
            print(f"  {label:8} goodput {sum(rel) / len(rel):.3f} (worst {min(rel):.3f}) | tokens/step"
                  f" {sum(r['gen_per_step'] for r in rs) / len(rs):.2f} | evictions {sum(r['drops'] for r in rs) / len(rs):5.1f}"
                  f" | replay/gen {sum(r['tok_recompute'] for r in rs) / sum(r['tok_gen'] for r in rs):.3f}"
                  f" | evicted wait max p50/p90 {q('wait_max_s'):5.0f}/{q('wait_max_s', 90):5.0f} s | TTFT p50 {q('ttft_p50_s'):6.0f} s")


def report_slack(res, labels):
    pts = [out for *_, out in res]
    gps0 = sum(p[0]["gen_per_step"] for p in pts) / len(pts)
    rep0 = sum(p[0]["tok_recompute"] for p in pts) / sum(p[0]["tok_gen"] for p in pts)
    print(f"{len(pts)} points; base (1 batch at both): {gps0:.2f} tokens/step, {rep0:.3f} replayed per generated token")
    for i, label in enumerate(labels):
        rs = [p[i] for p in pts]
        gps = sum(r["gen_per_step"] for r in rs) / len(rs)
        rep = sum(r["tok_recompute"] for r in rs) / sum(r["tok_gen"] for r in rs)
        gp = [p[i]["goodput_req_h"] / p[0]["goodput_req_h"] for p in pts]
        lost, saved = (1 - gps / gps0) * 100, rep0 - rep
        rate = f"{saved / rep0 * 100 / lost:.1f}%" if lost > 0.05 else "-"
        print(f"  {label:9} tokens/step {gps:.2f} ({-lost:+.1f}%) | replay {rep:.3f} ({saved / rep0:.0%} removed, {rate} of"
              f" it per 1% of batching lost) | goodput vs base {sum(gp) / len(gp) - 1:+.1%} (worst {min(gp) - 1:+.1%})"
              f" | evictions {sum(r['drops'] for r in rs) / len(rs):5.1f}")


def report_room(res, labels):
    by = collections.defaultdict(list)
    for _, _, cfg, _, out in res:
        by["all"].append(out)
        by[cfg["pool"]].append(out)
    for key in ("all", 32768, 65536, 131072):
        pts = by[key]
        print(f"\npool {key}: {len(pts)} points (both tails, both models)")
        for i, label in enumerate(labels):
            rs, rel = [p[i] for p in pts], rel_goodput(pts, i)
            print(f"  {label:10} goodput {sum(rel) / len(rel):.3f} (worst {min(rel):.3f}) | evictions"
                  f" {sum(r['drops'] for r in rs) / len(rs):5.1f} | 3+ times {sum(r['evict_ge3'] for r in rs) / len(rs):4.1f}"
                  f" | replay/gen {sum(r['tok_recompute'] for r in rs) / sum(r['tok_gen'] for r in rs):.3f}"
                  f" | evicted wait max p90 {ks.pct([r['wait_max_s'] for r in rs], 90):5.0f} s"
                  f" | tokens/step {sum(r['gen_per_step'] for r in rs) / len(rs):.2f}")


def report_room_hw(res, labels):
    for cond, _ in EXPERIMENTS["room-hw"]["conditions"]:
        for model in ("both",) + MODELS:
            pts = [out for m, _, _, c, out in res if c == cond and model in ("both", m)]
            cells = []
            for i, label in enumerate(labels):
                rel = rel_goodput(pts, i)
                cells.append(f"{label} {sum(rel) / len(rel):.3f} ({min(rel):.2f})")
            print(f"{cond:14} {model:8} {len(pts):3} pts | " + " | ".join(cells))


def report_admit_order(res, labels):
    for key in sorted({(cfg["workload"], t) for _, t, cfg, _, _ in res}):
        wl, tail = key
        pts = [out for _, t, cfg, _, out in res if (cfg["workload"], t) == key]
        print(f"\n{wl}, {tail} tail: {len(pts)} points")
        for i, label in enumerate(labels):
            rs, rel = [p[i] for p in pts], rel_goodput(pts, i)
            q = lambda k, pc=50: ks.pct([r[k] for r in rs], pc)   # noqa: E731
            print(f"  {label:7} goodput {sum(rel) / len(rel):.3f} (worst {min(rel):.3f}) | TTFT p50/p99"
                  f" {q('ttft_p50_s'):6.0f}/{q('ttft_p99_s'):6.0f} s | latency p99 small/large {q('lat_small_p99_s'):6.0f}/"
                  f"{q('lat_large_p99_s'):6.0f} s | longest wait max p50/p90 {q('longest_wait_max_s'):6.0f}/"
                  f"{q('longest_wait_max_s', 90):6.0f} s | evictions {sum(r['drops'] for r in rs) / len(rs):5.1f}"
                  f" | replay/gen {sum(r['tok_recompute'] for r in rs) / max(1, sum(r['tok_gen'] for r in rs)):.3f}"
                  + (f" | slowest workflow p50 {q('wf_max_s'):5.0f} s" if wl == "agents" else ""))


def report_mid_replay(res, labels):
    for i, label in enumerate(labels):
        rs = [out[i] for *_, out in res]
        d = sum(r["drops"] for r in rs)
        f = lambda k: sum(r.get(k, 0) for r in rs) / d   # noqa: E731
        print(f"{label}: {d} evictions over {len(rs)} runs; still replaying {f('mid_replay'):.0%}, no new token since its"
              f" resume {f('no_progress'):.0%}, within 100 steps of its resume {f('soon'):.0%}")


def report_held_back(res, labels):
    for tail in TAILS:
        for i, label in enumerate(labels):
            rs = [out[i] for _, t, _, _, out in res if t == tail]
            span, q = sum(r["makespan_s"] for r in rs), sum(r.get("t_queued", 0) for r in rs)
            held, fit = sum(r.get("t_held_any", 0) for r in rs), sum(r.get("t_held_fit", 0) for r in rs)
            print(f"{tail:5} tail, room {label}: a request is queued {q / span:.0%} of the time; an evicted request waits"
                  f" during {held / q:.0%} of that; the admission stop alone holds back a request that would fit"
                  f" {fit / q:.1%} of queued time")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "..", "data", "kvswap-sim"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("followup")
    p.add_argument("--out", required=True)
    p.add_argument("--policies", required=True)
    p.add_argument("--base", default="grid10")
    p.add_argument("--extra", default="")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--tails", default="light,heavy")
    p = sub.add_parser("compare")
    p.add_argument("specs", nargs="+", help="label=policy@run, e.g. old=prop@grid11")
    p.add_argument("--workload", default="generic")
    p = sub.add_parser("summary")
    p.add_argument("run", help="a grid prefix, e.g. grid13 for grid13-<model>-<tail>")
    p = sub.add_parser("outcomes")
    p.add_argument("--runs", default="grid14", help="grid prefixes to merge, e.g. grid14,grid15")
    p.add_argument("--policies", default="master,watermark-pause,admit-evict")
    p = sub.add_parser("sample")
    p.add_argument("experiment", choices=list(EXPERIMENTS))
    a = ap.parse_args()
    {"followup": followup, "compare": compare, "summary": summary, "outcomes": outcomes, "sample": sample}[a.cmd](a)


if __name__ == "__main__":
    main()
