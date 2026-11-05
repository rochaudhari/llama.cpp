"""Run kvswap_sim.py over a grid of workloads and server settings, and compare the policies.

Each grid point runs every policy on the same requests (same seed). The summary pools grids (e.g. one per model and
output tail) and compares the policies over the points under pressure, where any of them evicted, paused or errored.
Completions and errors come first. Speed is compared only where a policy made no error: a run that errors requests
ends early, so plain goodput would reward errors.
usage: kvswap_grid.py --out DIR [--grid agents,generic] [--seeds 2] [--jobs 28] [--policies ...] [--extra '...']
       kvswap_grid.py --summarize DIR [DIR ...]
"""
import argparse
import collections
import itertools
import json
import multiprocessing
import os
import sys
import time

import kvswap_sim as ks


def agents_grid():
    for pool, (sub, conc, slots), tool, attn, ram, mt in itertools.product(
            [32768, 65536, 131072], [(4, 1, 8), (6, 1, 8), (8, 2, 16)], [500, 1500, 4000],
            ["shared", "own"], [8, 32], ["4096", "16384", "pool"]):
        yield dict(workload="agents", pool=pool, subagents=sub, concurrent=conc, slots=slots, workflows=10,
                   tool_tokens=tool, attn=attn, cache_ram=ram, max_tokens=pool if mt == "pool" else int(mt))


def generic_grid():
    for pool, slots, prompt, gen, rate, attn, mt in itertools.product(
            [32768, 65536, 131072], [8, 16], [1000, 4000, 16000], [256, 1024, 4096], [0.25, 1.0],
            ["shared", "own"], ["4x", "pool"]):
        yield dict(workload="generic", pool=pool, slots=slots, prompt_tokens=prompt, gen_tokens=gen, rate=rate,
                   requests=200, attn=attn, cache_ram=8, max_tokens=pool if mt == "pool" else 4 * gen)


def argv_of(cfg, seed, wall):
    argv = ["--seed", str(seed), "--wall-limit", str(wall)]
    for k, v in cfg.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    return argv


def run_point(job):
    cfg, seed, policies, wall, extra = job
    a = ks.parse(argv_of(cfg, seed, wall) + extra)
    rows = []
    for p in policies:
        t0 = time.monotonic()
        try:
            r = ks.run_one(a, p)
        except TimeoutError as e:
            r = dict(policy=p, error=str(e))
        r.update(cfg, seed=seed, wall_s=time.monotonic() - t0)
        rows.append(r)
    return rows


def goodput(r):
    if "error" in r:
        return 0.0
    return r["goodput_wf_h"] if r["workload"] == "agents" else r["goodput_req_h"]


def point_key(r):
    return tuple(sorted((k, v) for k, v in r.items() if k in POINT_KEYS))


POINT_KEYS = ["workload", "pool", "subagents", "concurrent", "slots", "workflows", "tool_tokens", "attn", "cache_ram",
              "max_tokens", "prompt_tokens", "gen_tokens", "rate", "requests", "seed"]


def grid_flags(path):
    """The model and output tail a grid ran with, from its --extra flags."""
    with open(os.path.join(path, "grid.json")) as f:
        extra = json.load(f)["args"]["extra"].split()
    a, _ = ks.parser().parse_known_args(extra)
    return a.model, a.out_tail


def summarize(paths, out=sys.stdout):
    points = collections.defaultdict(dict)   # (workload, tail, model, point) -> {policy: row}
    policies, models = [], []
    for path in paths:
        model, tail = grid_flags(path)
        if model not in models:
            models.append(model)
        with open(os.path.join(path, "results.jsonl")) as f:
            for r in map(json.loads, f):
                if "error" in r:   # over --wall-limit: the point drops out
                    continue
                points[r["workload"], tail, model, point_key(r)][r["policy"]] = r
                if r["policy"] not in policies:
                    policies.append(r["policy"])
    for wl in ("agents", "generic"):
        for tail in ("heavy", "light"):
            pts = [x for k, x in points.items() if k[:2] == (wl, tail) and len(x) == len(policies)]
            press = [x for x in pts if any(r["evictions"] or r["pauses"] or r["failed"] for r in x.values())]
            if not press:
                continue
            print(f"\n{wl}, {tail} tail: {len(press)} of {len(pts)} points under pressure ({', '.join(models)})",
                  file=out)
            print(f"{'policy':16} {'completed':>9} {'err pts':>7} {'err-all':>7} | {'speed':>5} {'p10':>5} {'at':>5} |"
                  f" {'evict':>6} {'pause':>6} | {'replay':>6} {'wait90':>6} {'gap90':>6} {'ttft50':>6}", file=out)
            for p in policies:
                rs = [x[p] for x in press]
                done = sum(r["wf_ok"] if wl == "agents" else r["done"] for r in rs)
                total = sum(r["wf_started"] if wl == "agents" else r["requests"] for r in rs)
                ok = [x for x in press if x[p]["failed"] == 0]
                rel = sorted(goodput(x[p]) / max(goodput(r) for r in x.values() if r["failed"] == 0) for x in ok)
                speed = f"{sum(rel) / len(rel):5.3f} {ks.pct(rel, 10):5.3f}" if rel else f"{'-':>5} {'-':>5}"
                m = lambda k: sum(r[k] for r in rs) / len(rs)   # noqa: E731
                q = lambda k, pc=50: ks.pct([r[k] for r in rs], pc)   # noqa: E731
                replay = sum(r["tok_recompute"] for r in rs) / max(1, sum(r["tok_gen"] for r in rs))
                print(f"{p:16} {done / total:9.1%} {1 - len(ok) / len(press):7.0%} {m('fail_all'):7.2f} | {speed}"
                      f" {len(ok) / len(press):5.0%} | {m('evictions'):6.1f} {m('pauses'):6.1f} | {replay:6.2f}"
                      f" {q('wait_max_s', 90):6.0f} {q('gap_max_s', 90):6.0f} {q('ttft_p50_s'):6.0f}", file=out)
    print("\ncompleted = requests (generic) or workflows with no errored request (agents); err pts = points with an"
          " errored request; err-all = 'Context size has been exceeded' events per run, each erroring every request in"
          " flight; speed = completed per hour of the policy's own run time vs the fastest error-free policy, only at"
          " points where it made no error (mean, p10), at = share of such points; evict / pause = per run; replay ="
          " replayed per generated token; wait90 / gap90 = p90 over points of the longest wait of a paused or evicted"
          " request and of the worst pause between two tokens (s); ttft50 = median over points of the median"
          " first-token time (s). For policies that error, latencies cover only requests that did not error.", file=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="directory for grid.json and results.jsonl (rows are appended)")
    ap.add_argument("--summarize", nargs="+", metavar="DIR", help="compare the policies over these grids, pooled")
    ap.add_argument("--grid", default="agents,generic")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--policies", default=",".join(ks.POLICIES))
    ap.add_argument("--wall-limit", type=float, default=600)
    ap.add_argument("--limit", type=int, default=0, help="only the first N grid points (a quick check)")
    ap.add_argument("--only", default="", help="keep grid points matching key=value,... (e.g. attn=shared,pool=65536)")
    ap.add_argument("--extra", default="", help="kvswap_sim.py flags added at every point, e.g. '--model dense27b'")
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    if not a.out:
        ap.error("--out or --summarize is required")
    os.makedirs(a.out, exist_ok=True)
    grids = {"agents": agents_grid, "generic": generic_grid}
    cfgs = [c for g in a.grid.split(",") for c in grids[g]()]
    for cond in filter(None, a.only.split(",")):
        k, v = cond.split("=")
        cfgs = [c for c in cfgs if str(c.get(k)) == v]
    if a.limit:
        cfgs = cfgs[:a.limit]
    extra = a.extra.split()
    jobs = [(c, s, a.policies.split(","), a.wall_limit, extra) for c in cfgs for s in range(1, a.seeds + 1)]
    with open(os.path.join(a.out, "grid.json"), "w") as f:
        json.dump(dict(args=vars(a), points=len(jobs)), f, indent=1)
    t0 = time.monotonic()
    with open(os.path.join(a.out, "results.jsonl"), "a") as f, multiprocessing.Pool(a.jobs) as pool:
        for i, rows in enumerate(pool.imap_unordered(run_point, jobs), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} points, {time.monotonic() - t0:.0f} s", file=sys.stderr)
    summarize([a.out])


if __name__ == "__main__":
    main()
