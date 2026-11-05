"""Simulate llama-server under unified-KV pressure and compare policies on the same requests.

No GPU: a step-time model fitted to llama-server measurements on an A40 stands in for the decode loop (--model). The
RAM prompt cache's copies cost what pinbench and restorebench measured: bytes at the copy rate, plus one call per
contiguous run of cells, per layer, for K and V. The point is the comparison between policies on the same load;
absolute times are only as good as the model.

The server: one unified pool (--pool cells) shared by --slots slots; each step one token per generating request plus
prompt chunks up to --n-batch; the RAM prompt cache (--cache-ram) is FIFO with a byte limit and hands an entry back on
load; --cache-idle-slots saves and clears the other idle slots when a task starts (--idle-before-load: before the task
loads its cached prompt instead of after). Not modelled: prefix sharing between slots, hybrid/recurrent memory,
speculative decoding, CUDA graph churn.

Policies (none knows how long an output will be):
  master           llama-server today: when a step doesn't fit, purge idle slots, then process what fits (the retry at
                   half the batch size); only when no token fits does every processing request get an error
  watermark-pause  pausing at free-cell watermarks: at --wm-low percent free only the oldest half of the running
                   requests run, at --wm-critical percent only the oldest; paused requests keep their KV; no eviction,
                   so a step that still doesn't fit takes master's path
  admit-evict      the proposed policy (KVSWAP.md): admission on known work, eviction by recompute of the request with
                   the fewest tokens (never the oldest), the oldest evicted request resumes first

Scoring: completed workflows (agents) or requests per hour, failures, evictions, pauses and waits.
usage: kvswap_sim.py --workload agents --pool 65536 --slots 8 --idle-before-load [--policies master,admit-evict]
       kvswap_sim.py --workload generic --rate 0.5 --requests 300 --prompt-tokens 8000 --gen-tokens 512
       kvswap_sim.py --selftest
"""
import argparse
import heapq
import itertools
import json
import math
import random
import sys
import time
from collections import deque

GIB = 1024 ** 3


def pct(xs, p):
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(p / 100 * len(s)))]


MODELS = {
    # Qwen3-30B-A3B Q4_K_M, f16 KV (48 layers x 4 KV heads x 128): server decode steps of 6.2 ms at 1 client, 32.4 ms
    # at 16 x 512+1024, 4 x 4K and 4 x 16K with shared KV; prompt processing at 4 x 4K and 4 x 16K, per-slot vs shared.
    # Of a decode step, the server's CPU work (sampling, response queue, graph launch) is 0.3 ms at 1 client and 5.5 ms
    # at 16 (nsys traces on the A40): cpu
    "moe30b": dict(cell_bytes=98304, attn_layers=48, tok=0.237e-3, att=10.1e-9, dec_att=0.185e-6, cpu=(0.0, 0.34e-3)),
    # Qwen3.6-27B Q4_K_M (dense; full attention every 4th of 64 layers, 4 KV heads x 256, f16): llama-batched-bench
    # -kvu at 4K and 16K, 1-16 sequences (README.md), plus the server's CPU time per step over the engine
    "dense27b": dict(cell_bytes=65536, attn_layers=16, tok=0.676e-3, att=6.8e-9, dec_att=0.115e-6,
                     dec=[(1, 32.3e-3), (4, 40.0e-3), (8, 59.7e-3), (16, 67.5e-3)], srv=(0.3e-3, 0.32e-3)),
}


class Model:
    """Step and copy times on the A40; --model picks the calibration."""

    def __init__(self, a):
        self.p = MODELS[a.model]
        self.cell_bytes = a.cell_bytes or self.p["cell_bytes"]
        self.layers = a.attn_layers or self.p["attn_layers"]
        self.save_bw = a.save_gbps * 1e9
        self.restore_bw = a.restore_gbps * 1e9
        self.save_call = a.copy_us * 1e-6
        self.restore_call = a.restore_copy_us * 1e-6
        self.shared = a.attn == "shared"
        self.prefill_scale = a.prefill_scale
        # --cpu-scale: the server's CPU work this many times slower relative to the GPU (a faster GPU at the same load)
        self.cpu_scale = a.cpu_scale
        self.cpu = self.p["srv"] if "srv" in self.p else self.p["cpu"]
        self.idle_step = 2.375e-3 if a.cpu_scale == 1 else 2.375e-3 + self.extra_cpu(1)

    def extra_cpu(self, n):
        return (self.cpu_scale - 1) * (self.cpu[0] + self.cpu[1] * n)

    def decode(self, n, attended):
        # attended = cells the step's attention reads (all used cells once per 16 queries with shared KV)
        p = self.p
        if "dec" not in p:
            t = 2.375e-3 + 3.545e-3 * n ** 0.733 + p["dec_att"] * attended
        else:
            pts = p["dec"]
            lo, hi = pts[0], pts[-1]
            for a, b in zip(pts, pts[1:]):
                if n <= b[0]:
                    lo, hi = a, b
                    break
            base = lo[1] + (hi[1] - lo[1]) * (n - lo[0]) / (hi[0] - lo[0])
            t = base + p["srv"][0] + p["srv"][1] * n + p["dec_att"] * attended
        return t if self.cpu_scale == 1 else t + self.extra_cpu(n)

    def prefill_token(self, attended):
        # each prompt token reads the cells it attends to; --prefill-scale stands in for hardware with more or less
        # compute per byte of memory bandwidth than the A40
        return (self.p["tok"] + self.p["att"] * attended) * self.prefill_scale

    def step(self, items, used):
        """items: (kind, tokens, the request's own cells before the step)."""
        n_dec = sum(1 for kind, _, _ in items if kind == "gen")
        if self.shared:
            att = used * math.ceil(n_dec / 16)
            pre = sum(k * self.prefill_token(used + k / 2) for kind, k, _ in items if kind == "pre")
        else:
            att = sum(c for kind, _, c in items if kind == "gen")
            pre = sum(k * self.prefill_token(c + k / 2) for kind, k, c in items if kind == "pre")
        return (self.decode(n_dec, att) if n_dec else self.idle_step) + pre

    def save(self, cells, runs):
        # into a fresh pageable buffer (page faults), plus one copy call per run, per layer, for K and V
        t = cells * self.cell_bytes / self.save_bw + 2 * self.layers * runs * self.save_call
        return t if self.cpu_scale == 1 else t * self.cpu_scale

    def restore(self, cells, runs):
        # restorebench: one tensor_set per destination run, per layer, for K and V, from the entry's buffer
        t = cells * self.cell_bytes / self.restore_bw + 2 * self.layers * runs * self.restore_call
        return t if self.cpu_scale == 1 else t * self.cpu_scale


class Req:
    def __init__(self, rid, arrival, prompt, gen, sess=None):
        self.id = rid
        self.arrival = arrival
        self.prompt = prompt          # tokens sent (the whole conversation for an agent turn)
        self.gen = gen                # tokens it will generate; no policy knows it
        self.sess = sess
        self.slot = None
        self.state = "queued"         # queued, prefill, gen, evicted, done, failed
        self.done_prompt = 0
        self.done_gen = 0
        self.recompute = 0            # tokens to evaluate again after an eviction
        self.next_work = 1            # tokens of the step it was evicted from
        self.t_first = None
        self.t_last = None
        self.t_end = None
        self.t_evicted = None
        self.n_evicted = 0
        self.paused = False           # watermark-pause: kept out of the batch with its KV resident
        self.t_paused = None
        self.overtaken = 0            # times a younger queued request started ahead of it

    def prompt_left(self):
        return self.recompute + self.prompt - self.done_prompt


class Slot:
    def __init__(self, i):
        self.id = i
        self.req = None
        self.owner = None   # the session (or request) whose KV the slot holds
        self.cells = 0
        self.runs = 0       # contiguous runs of cells: one per prompt chunk, one per token decoded alongside others
        self.t_used = 0.0


class Entry:
    """A conversation saved in the RAM prompt cache."""

    def __init__(self, key, cells, runs, nbytes):
        self.key = key
        self.cells = cells
        self.runs = runs
        self.bytes = nbytes
        self.pinned = False   # about to be loaded: not evicted to make room for others


class Cache:
    """The RAM prompt cache: FIFO, a byte limit (0 = none); making room evicts entries, oldest first."""

    def __init__(self, limit, enabled=True):
        self.limit = limit
        self.enabled = enabled
        self.entries = []
        self.size = 0
        self.peak = 0
        self.evicted_cells = 0

    def add(self, e):
        self.entries.append(e)
        self.size += e.bytes
        self.peak = max(self.peak, self.size)

    def remove(self, e):
        self.entries.remove(e)
        self.size -= e.bytes

    def find(self, key):
        return next((e for e in self.entries if e.key == key), None)

    def room(self):
        if not self.enabled:
            return 0
        return math.inf if not self.limit else self.limit - self.size

    def make_room(self, nbytes):
        if not self.enabled or (self.limit and nbytes > self.limit):
            return False
        while self.limit and self.size + nbytes > self.limit:
            e = next((e for e in self.entries if not e.pinned), None)
            if e is None:
                return False
            self.remove(e)
            self.evicted_cells += e.cells
        return True


class Batch:
    def __init__(self):
        self.items = []     # [req, tokens, "gen" or "pre"]

    def tokens(self):
        return sum(it[1] for it in self.items)

    def owners(self):
        return {it[0] for it in self.items}

    def work(self, r):
        return sum(it[1] for it in self.items if it[0] is r)

    def remove(self, r):
        k = self.work(r)
        self.items = [it for it in self.items if it[0] is not r]
        return k


class Sim:
    def __init__(self, a, policy, workload, check=False):
        self.a = a
        self.m = Model(a)
        self.policy = policy
        self.wl = workload
        self.check = check
        self.t = 0.0
        self.step_no = 0
        self.pool = a.pool
        self.used = 0
        self.slots = [Slot(i) for i in range(a.slots)]
        self.cache = Cache(int(max(a.cache_ram, 0) * GIB), enabled=a.cache_ram != 0)
        self.queue = deque()
        self.events = []
        self.evicted = deque()    # evicted requests waiting to resume (admit-evict)
        self.deferred = deque()   # llama-server's deferred tasks (watermark-pause)
        self.ev_seq = itertools.count()
        self.reqs = []
        self.gaps = []
        self.waits = []           # each wait of an evicted or paused request until it runs again
        self.stuck = 0
        self.st = dict.fromkeys(["copy_idle", "copy_load", "step_s"], 0.0)
        self.st.update(dict.fromkeys(["steps", "episodes", "evictions", "tok_recompute", "trimmed", "fail_all",
                                      "timeouts", "tok_gen", "tok_prompt", "idle_saves", "idle_purges", "loads",
                                      "load_misses", "stuck_fails", "pauses"], 0))

    def free(self):
        return self.pool - self.used

    def copy(self, secs, kind):
        self.t += secs   # synchronous on the inference thread: every request waits
        self.st[kind] += secs

    def schedule(self, t, r):
        heapq.heappush(self.events, (t, next(self.ev_seq), r))
        self.reqs.append(r)

    def running(self):
        return [s.req for s in self.slots if s.req is not None and s.req.state in ("prefill", "gen")]

    def idle(self):
        return [s for s in self.slots if s.req is None and s.cells]

    @staticmethod
    def key(r):
        return ("s", r.sess.id) if r.sess else ("r", r.id)

    def clear(self, s):
        self.used -= s.cells
        s.cells = s.runs = 0
        s.owner = None

    def save_idle(self, s):
        """prompt_save(): unless the cache holds this conversation already or can't make room."""
        old = self.cache.find(s.owner)
        if old is not None:
            if old.cells >= s.cells:
                return False
            self.cache.remove(old)
        nbytes = s.cells * self.m.cell_bytes
        if not self.cache.make_room(nbytes):
            return False
        self.cache.add(Entry(s.owner, s.cells, s.runs, nbytes))
        self.copy(self.m.save(s.cells, s.runs), "copy_idle")
        self.st["idle_saves"] += 1
        return True

    # tasks

    def launch(self):
        while self.queue:
            r = self.policy.next_admission(self)
            if r is None:
                return
            s = self.pick_slot(r)
            if s is None:
                return
            self.queue.remove(r)
            self.start(r, s)

    def pick_slot(self, r):
        free = [s for s in self.slots if s.req is None]
        if not free:
            return None
        own = [s for s in free if s.cells and s.owner == self.key(r)]
        empty = [s for s in free if not s.cells]
        return (own or empty or [min(free, key=lambda s: s.t_used)])[0]

    def start(self, r, s):
        key = self.key(r)
        if s.cells and s.owner != key:
            self.save_idle(s)
            self.clear(s)
        s.req = r
        if self.a.idle_before_load and self.a.cache_idle_slots:
            # the --cache-idle-slots pass ahead of the load instead of after it, so the load finds the cells. The entry
            # to load is pinned, or saving the idle slots could evict it, and its bytes count as already handed back
            # (as when the load comes first), so the cache briefly holds one entry over its limit
            pin = self.cache.find(key) if not s.cells else None
            if pin is not None:
                pin.pinned = True
                self.cache.size -= pin.bytes
            for o in self.idle():
                self.save_idle(o)
                self.clear(o)
            if pin is not None:
                pin.pinned = False
                self.cache.size += pin.bytes
        if s.cells:
            r.done_prompt = min(s.cells, r.prompt - 1)
        else:
            e = self.cache.find(key)
            if e is not None and e.cells <= self.free():
                self.cache.remove(e)
                self.copy(self.m.restore(e.cells, e.runs), "copy_load")
                s.cells, s.runs = e.cells, e.runs
                self.used += e.cells
                r.done_prompt = min(e.cells, r.prompt - 1)
                self.st["loads"] += 1
            elif e is not None:
                self.st["load_misses"] += 1
                self.cache.make_room(0)   # a pinned entry that did not load may leave the cache over its limit
        if s.cells > r.done_prompt:
            self.used -= s.cells - r.done_prompt
            s.cells = r.done_prompt
        s.owner, r.slot = key, s
        r.state = "prefill"
        if self.a.cache_idle_slots and not self.a.idle_before_load:
            for o in self.idle():
                self.save_idle(o)
                self.clear(o)

    def finish(self, r, state):
        r.state = state
        r.t_end = self.t
        s = r.slot
        if s is not None:
            s.req = None
            s.t_used = self.t
            if state != "done":
                self.clear(s)
            self.policy.on_release(self, r)
        if r in self.evicted:
            self.evicted.remove(r)
        r.slot = None
        self.wl.on_end(self, r)

    def fail_all(self, b):
        """Master's last resort: every processing request gets an error, paused and evicted ones included."""
        for s in self.slots:
            if s.req is not None:
                self.finish(s.req, "failed")
        b.items = []
        self.st["fail_all"] += 1

    # eviction

    def evict(self, r, b):
        """Free its KV; it keeps its slot and its tokens, and evaluates them again when it resumes."""
        k = b.remove(r)
        r.next_work = max(1, k)
        r.recompute += r.slot.cells
        r.state = "evicted"
        r.t_evicted = self.t
        r.n_evicted += 1
        self.used -= r.slot.cells
        r.slot.cells = r.slot.runs = 0
        self.evicted.append(r)
        self.st["evictions"] += 1

    def resume(self, r):
        """Its replay runs as prompt chunks, then its pending token."""
        self.evicted.remove(r)
        r.state = "prefill"
        self.waits.append(self.t - r.t_evicted)

    # steps

    def build_batch(self):
        b = Batch()
        for s in self.slots:
            if s.req is not None and s.req.state == "gen" and not s.req.paused:
                b.items.append([s.req, 1, "gen"])
        room = self.a.n_batch - b.tokens()
        for s in self.policy.prefill_order(self):
            r = s.req
            if r is not None and r.state == "prefill" and not r.paused and room > 0:
                k = min(r.prompt_left(), room)
                b.items.append([r, k, "pre"])
                room -= k
        return b

    def token(self, r):
        r.done_gen += 1
        self.st["tok_gen"] += 1
        if r.t_last is None:
            r.t_first = self.t
        else:
            self.gaps.append(self.t - r.t_last)
        r.t_last = self.t
        if r.done_gen >= r.gen:
            self.finish(r, "done")
        else:
            r.state = "gen"

    def execute(self, b):
        dt = self.m.step([(kind, k, r.slot.cells) for r, k, kind in b.items], self.used)
        self.t += dt
        self.st["steps"] += 1
        self.st["step_s"] += dt
        for r, k, kind in b.items:
            s = r.slot
            s.cells += k
            self.used += k
            if kind == "pre":
                s.runs += 1
                x = min(k, r.recompute)
                r.recompute -= x
                r.done_prompt += k - x
                self.st["tok_prompt"] += k
                self.st["tok_recompute"] += x
                if r.prompt_left() == 0:
                    if r.done_gen == 0:
                        self.token(r)       # the first token is sampled at the end of the prompt
                    else:
                        r.state = "gen"     # back from an eviction: the pending token goes in next step
            else:
                if len(b.items) > 1:
                    s.runs += 1             # cells of concurrent requests interleave
                self.token(r)
        if self.check:
            self.verify()

    def verify(self):
        assert self.used == sum(s.cells for s in self.slots), "cell count"
        assert 0 <= self.used <= self.pool, "pool overflow"
        assert not self.cache.limit or self.cache.size <= self.cache.limit, "cache over its limit"
        assert self.cache.size == sum(e.bytes for e in self.cache.entries), "cache size"
        for s in self.slots:
            if s.req is not None:
                assert s.req.slot is s, "slot link"
                if s.req.state == "evicted":
                    assert s.cells == 0, "an evicted request holds cells"

    def idle_advance(self):
        if self.events:
            self.t = max(self.t, self.events[0][0])
            return True
        if not (self.queue or self.evicted or self.deferred):
            return False
        self.stuck += 1
        if self.stuck > 2:   # nothing can move: fail the oldest blocked request
            r = self.evicted[0] if self.evicted else self.queue.popleft() if self.queue else self.deferred.popleft()
            self.finish(r, "failed")
            self.st["stuck_fails"] += 1
            self.stuck = 0
        return True

    def run(self, max_steps=20_000_000):
        t_wall = time.monotonic()
        self.wl.start(self)
        while not self.wl.finished():
            if self.a.wall_limit and self.step_no % 4096 == 0 and time.monotonic() - t_wall > self.a.wall_limit:
                raise TimeoutError(f"over {self.a.wall_limit} s of wall time at simulated {self.t:.0f} s")
            while self.events and self.events[0][0] <= self.t:
                self.queue.append(heapq.heappop(self.events)[2])
            self.launch()
            self.policy.before_step(self)
            b = self.build_batch()
            if b.items and b.tokens() > self.free():
                self.policy.pressure(self, b)
                if b.tokens() > self.free():
                    self.fail_all(b)
            if b.items:
                self.execute(b)
                self.step_no += 1
                self.stuck = 0
            elif not self.idle_advance():
                break
            if self.step_no > max_steps:
                raise RuntimeError("too many steps")
        return self


class Policy:
    name = "none"

    def __init__(self, a):
        self.a = a

    def next_admission(self, sim):
        """The queued request to start next, or None. llama-server starts the oldest."""
        return sim.queue[0]

    def prefill_order(self, sim):
        return sim.slots   # llama-server fills the batch's prompt chunks in slot order

    def before_step(self, sim):
        pass

    def pressure(self, sim, b):
        """The step's tokens don't fit in the free cells."""
        pass

    def on_release(self, sim, r):
        """A request that held a slot has finished or failed."""
        pass


def purge_idle(sim):
    """llama-server's try_clear_idle_slots(): drop the first idle slot's cells, without saving them."""
    for s in sim.slots:
        if s.req is None and s.cells:
            sim.clear(s)
            sim.st["idle_purges"] += 1
            return True
    return False


def fit_or_fail(sim, b):
    """llama-server when llama_decode finds no free cells: purge idle slots one at a time, then retry at half the
    batch size, so a step processes its tokens in batch order until the pool is full. Only when not even one more
    token fits does every processing request get an error (run() calls fail_all)."""
    while b.tokens() > sim.free() and purge_idle(sim):
        pass
    over = b.tokens() - sim.free()
    if over <= 0 or sim.free() == 0:
        return
    # decode tokens come first in the batch and prompt chunks after them: the last chunks lose what doesn't fit
    for it in reversed(b.items):
        if over <= 0:
            break
        if it[2] == "pre":
            cut = min(it[1], over)
            it[1] -= cut
            over -= cut
            sim.st["trimmed"] += cut
    b.items = [it for it in b.items if it[1] > 0]


class Master(Policy):
    """llama-server today: fit_or_fail."""
    name = "master"

    def pressure(self, sim, b):
        fit_or_fail(sim, b)


class ByArrival:
    """Prompt chunks filled oldest arrival first (the order of llama-server's task ids), so a newcomer's chunk never
    takes the room an older request's next step needs."""

    @staticmethod
    def age(r):
        return r.arrival, r.id

    def prefill_order(self, sim):
        return sorted(sim.slots, key=lambda s: self.age(s.req) if s.req is not None else (math.inf, 0))


class WatermarkPause(ByArrival, Policy):
    """Pausing at free-cell watermarks. Before each step, idle slots are purged while at most --wm-low percent of the
    cells are free. At --wm-low percent free only the oldest half of the running requests (rounded up) run, at
    --wm-critical percent only the oldest; paused requests keep their cells. The level rises at once but falls only
    when a running request finishes. Pressure also holds admissions, which reopen when a running request finishes with
    --wm-low percent free; a held request joins llama-server's deferred queue, which hands back one request per
    released slot. A request paused for --wm-timeout seconds gets an error. Prompt chunks go oldest first. No eviction:
    a step that doesn't fit takes master's path (fit_or_fail)."""
    name = "watermark-pause"

    def __init__(self, a):
        super().__init__(a)
        self.level = 0
        self.held = False
        self.completed = False   # a running, not paused, request released its slot since the last update

    def update(self, sim, schedule):
        """The free percentage and the number of resident requests; with schedule, also pause and resume them."""
        if schedule:
            for r in sim.running():
                if r.paused and sim.t - r.t_paused >= self.a.wm_timeout:
                    sim.st["timeouts"] += 1
                    sim.finish(r, "failed")
        while 100.0 * sim.free() / sim.pool <= self.a.wm_low and purge_idle(sim):
            pass
        free = 100.0 * sim.free() / sim.pool
        run = sorted(sim.running(), key=self.age)
        if not run:
            self.level, self.held = 0, False
        else:
            pressure = 2 if free <= self.a.wm_critical else 1 if free <= self.a.wm_low else 0
            if pressure > self.level:
                self.level, self.held = pressure, True
            elif self.completed:
                self.level = pressure
            if self.completed and free >= self.a.wm_low:
                self.held = False
        self.completed = False
        n = len(run)
        runnable = min(1, n) if self.level == 2 else (n + 1) // 2 if self.level == 1 else n
        if schedule:
            for i, r in enumerate(run):
                pause = i >= runnable
                if pause == r.paused:
                    continue
                r.paused = pause
                if pause:
                    r.t_paused = sim.t
                    sim.st["pauses"] += 1
                else:
                    sim.waits.append(sim.t - r.t_paused)
                    r.t_paused = None
        return free, n

    def next_admission(self, sim):
        while sim.queue:
            free, resident = self.update(sim, schedule=False)
            if (resident == 0 or (not self.held and free >= self.a.wm_low)) and any(s.req is None for s in sim.slots):
                return sim.queue[0]
            sim.deferred.append(sim.queue.popleft())
        return None

    def before_step(self, sim):
        self.update(sim, schedule=True)

    def pressure(self, sim, b):
        fit_or_fail(sim, b)

    def on_release(self, sim, r):
        # pop_deferred_task(): each released slot sends one deferred request back to the front of the queue
        if sim.deferred:
            sim.queue.appendleft(sim.deferred.popleft())
        self.completed |= not r.paused


def reclaim_idle(sim):
    """Free the least recently used idle slot: saved to the prompt cache if it fits there without evicting, else
    dropped."""
    idle = sim.idle()
    if not idle:
        return False
    s = min(idle, key=lambda s: s.t_used)
    if s.cells * sim.m.cell_bytes <= sim.cache.room():
        sim.save_idle(s)
    else:
        sim.st["idle_purges"] += 1
    sim.clear(s)
    return True


def admission_budget(sim, a):
    """Prompt tokens a new request may bring: the pool minus the known work of the running requests (prompt, tokens
    generated and the next one), the new request's first token and one n_batch of guard."""
    return sim.pool - sum(x.prompt + x.done_gen + 1 for x in sim.running()) - 1 - a.n_batch


class AdmitEvict(ByArrival, Policy):
    """The proposed policy (KVSWAP.md).
    Admission: the oldest queued request if its known work fits (admission_budget), else the oldest one that fits; once
    the oldest has been overtaken --overtake-cap times (0: the number of slots), only it may start. Nothing starts while
    an evicted request waits.
    A step: prompt chunks oldest arrival first. If it doesn't fit, reclaim idle slots, then evict by recompute the
    request with the fewest tokens, never the oldest running request, ties going to the newer; a request with nothing
    in the cache yet has its prompt chunk held back instead.
    Resume: the oldest evicted request first, once its replay, its next step and --resume-frac of the pool are free."""
    name = "admit-evict"

    def next_admission(self, sim):
        if sim.evicted or all(s.req is not None for s in sim.slots):
            return None
        head = sim.queue[0]
        if not sim.running():
            return head
        budget = admission_budget(sim, self.a)
        if head.prompt <= budget:
            return head
        if head.overtaken >= (self.a.overtake_cap or self.a.slots):
            return None
        r = next((q for q in sim.queue if q.prompt <= budget), None)
        if r is not None:
            head.overtaken += 1
        return r

    def before_step(self, sim):
        if not sim.evicted:
            return
        r = min(sim.evicted, key=self.age)
        base = r.recompute + r.next_work
        if base > sim.pool:
            sim.finish(r, "failed")
            return
        need = min(sim.pool, base + int(self.a.resume_frac * sim.pool))
        while need > sim.free() and reclaim_idle(sim):
            pass
        if need <= sim.free():
            sim.resume(r)

    @classmethod
    def victim(cls, sim, cands):
        """The fewest tokens to replay, never the oldest running request, ties going to the newer."""
        oldest = min(sim.running(), key=cls.age)
        return min([r for r in cands if r is not oldest] or cands, key=lambda r: (r.slot.cells, -r.arrival, -r.id))

    def pressure(self, sim, b):
        while b.tokens() > sim.free() and reclaim_idle(sim):
            pass
        evicted = False
        while b.tokens() > sim.free():
            owners = b.owners()
            cands = [r for r in sim.running()
                     if (r.slot.cells or r in owners) and not (r in owners and len(owners) == 1)]
            if not cands:
                break
            r = self.victim(sim, cands)
            if r.slot.cells:
                sim.evict(r, b)
                evicted = True
            else:
                b.remove(r)   # nothing in the cache yet: its prompt chunk waits for a later step
        sim.st["episodes"] += evicted


POLICIES = {p.name: p for p in (Master, WatermarkPause, AdmitEvict)}


class Session:
    def __init__(self, sid, wf, ctx, turns):
        self.id = sid
        self.wf = wf
        self.ctx = ctx
        self.turns = deque(turns)
        self.gap = 0.0
        self.failed = False


class Workflow:
    def __init__(self, wid, t, n):
        self.id = wid
        self.t_start = t
        self.t_end = None
        self.left = n
        self.failed = False


class Agents:
    """Workflows of parallel subagents. A subagent is a multi-turn session: a system prompt, then turns of a tool
    result in and a reply out with a tool-call gap between them; every turn sends the whole conversation. A workflow
    is done when all its subagents are; the next one starts then (--concurrent workflows at a time)."""

    def __init__(self, a, rng):
        self.a = a
        self.rng = rng
        self.ids = itertools.count()
        self.started = 0
        self.ended = 0
        self.wfs = []

    def lognorm(self, median, sigma, lo, hi):
        return int(min(hi, max(lo, self.rng.lognormvariate(math.log(median), sigma))))

    def start(self, sim):
        for _ in range(self.a.concurrent):
            self.new_workflow(sim)

    def new_workflow(self, sim):
        a = self.a
        if self.started >= a.workflows:
            return
        wf = Workflow(self.started, sim.t, a.subagents)
        self.started += 1
        self.wfs.append(wf)
        cap = int(a.pool * 0.9)   # every request fits the pool on its own
        for k in range(a.subagents):
            ctx, turns = a.sys_tokens, []
            for _ in range(self.rng.randint(a.turns_min, a.turns_max)):
                u = self.lognorm(a.tool_tokens, 0.8, 50, 8 * a.tool_tokens)
                g = self.lognorm(a.gen_tokens, 0.6, 16, min(6 * a.gen_tokens, a.max_tokens))
                if a.out_tail == "heavy" and self.rng.random() < a.long_p:   # a long write, e.g. a whole file
                    g = self.lognorm(a.long_mult * a.gen_tokens, 0.5, 16, a.max_tokens)
                gap = self.rng.lognormvariate(math.log(a.gap), 0.7) if a.gap > 0 else 0.0
                if ctx + u + g > cap:
                    break
                turns.append((u, g, gap))
                ctx += u + g
            if not turns:
                turns.append((50, 16, 0.0))
            sess = Session((wf.id, k), wf, a.sys_tokens, turns)
            self.next_turn(sim, sess, sim.t + self.rng.uniform(0, a.stagger))

    def next_turn(self, sim, sess, t):
        u, g, sess.gap = sess.turns.popleft()
        sess.ctx += u
        sim.schedule(t, Req(next(self.ids), t, sess.ctx, g, sess))

    def on_end(self, sim, r):
        sess = r.sess
        if r.state == "done":
            sess.ctx += r.gen
            if sess.turns:
                return self.next_turn(sim, sess, sim.t + sess.gap)
        else:
            sess.failed = True
        wf = sess.wf
        wf.left -= 1
        wf.failed |= sess.failed
        if wf.left == 0:
            wf.t_end = sim.t
            self.ended += 1
            self.new_workflow(sim)

    def finished(self):
        return self.ended >= self.a.workflows


class Returning:
    """returning.py: each client owns sessions/clients sessions and takes their turns round-robin, one request at a
    time; a session's first turn is --prompt-tokens, each later one the whole conversation plus --tool-tokens."""

    def __init__(self, a, rng):
        self.a = a
        self.ended = 0
        self.wfs = None
        self.ids = itertools.count()
        self.total = a.sessions * a.turns_max

    def start(self, sim):
        a = self.a
        self.ctx = [0] * a.sessions
        self.turn = [0] * a.sessions
        for c in range(a.clients):
            self.issue(sim, c, list(range(c, a.sessions, a.clients)), 0)

    def issue(self, sim, client, own, i):
        if i >= len(own) * self.a.turns_max:
            return
        s = own[i % len(own)]
        self.ctx[s] += self.a.prompt_tokens if self.turn[s] == 0 else self.a.tool_tokens
        r = Req(next(self.ids), sim.t, self.ctx[s], self.a.gen_tokens)
        r.sess = Session(s, None, 0, [])
        r.client = (client, own, i)
        sim.schedule(sim.t, r)

    def on_end(self, sim, r):
        self.ended += 1
        s = r.sess.id
        self.ctx[s] += r.done_gen if r.state != "done" else r.gen
        self.turn[s] += 1
        client, own, i = r.client
        self.issue(sim, client, own, i + 1)

    def finished(self):
        return self.ended >= self.total


class Generic:
    """Independent single requests arriving at random (Poisson)."""

    def __init__(self, a, rng):
        self.a = a
        self.rng = rng
        self.ended = 0
        self.wfs = None

    def start(self, sim):
        a, rng, t = self.a, self.rng, 0.0
        cap = int(a.pool * 0.9)
        for i in range(a.requests):
            t += rng.expovariate(a.rate)
            p = int(min(cap // 2, max(16, rng.lognormvariate(math.log(a.prompt_tokens), 0.8))))
            g = int(min(cap - p, a.max_tokens, max(16, rng.lognormvariate(math.log(a.gen_tokens), 0.6))))
            if a.out_tail == "heavy" and rng.random() < a.long_p:
                g = int(min(cap - p, a.max_tokens, max(16, rng.lognormvariate(math.log(a.long_mult * a.gen_tokens), 0.5))))
            sim.schedule(t, Req(i, t, p, g))

    def on_end(self, sim, r):
        self.ended += 1

    def finished(self):
        return self.ended >= self.a.requests


def run_one(a, name, check=False):
    rng = random.Random(a.seed)
    wl = {"agents": Agents, "generic": Generic, "returning": Returning}[a.workload](a, rng)
    sim = Sim(a, POLICIES[name](a), wl, check).run()
    reqs = [r for r in sim.reqs if r.t_end is not None]
    done = [r for r in reqs if r.state == "done"]
    span = max((r.t_end for r in reqs), default=sim.t) or 1e-9
    ttft = [r.t_first - r.arrival for r in done]
    out = dict(policy=name, ended=len(reqs), done=len(done), failed=len(reqs) - len(done), makespan_s=span,
               goodput_req_h=len(done) / span * 3600, gen_tok_s=sim.st["tok_gen"] / span,
               ttft_p50_s=pct(ttft, 50), ttft_p99_s=pct(ttft, 99), gap_p99_s=pct(sim.gaps, 99),
               gap_max_s=max(sim.gaps, default=0.0), wait_max_s=max(sim.waits, default=0.0),
               peak_ram_gib=sim.cache.peak / GIB, cache_evicted_cells=sim.cache.evicted_cells, **sim.st)
    # who gets evicted and how often; replayed tokens per generated token; generated tokens per step (batching)
    victims = [r for r in sim.reqs if r.n_evicted]
    out.update(evicted_reqs=len(victims), evict_max=max((r.n_evicted for r in victims), default=0),
               evict_ge3=sum(1 for r in victims if r.n_evicted >= 3),
               replay_per_gen=sim.st["tok_recompute"] / max(1, sim.st["tok_gen"]),
               gen_per_step=sim.st["tok_gen"] / max(1, sim.st["steps"]))
    if wl.wfs is not None:
        ok = [w for w in wl.wfs if w.t_end is not None and not w.failed]
        out.update(wf_started=len(wl.wfs), wf_ok=len(ok), goodput_wf_h=len(ok) / span * 3600,
                   wf_p50_s=pct([w.t_end - w.t_start for w in ok], 50),
                   wf_max_s=max((w.t_end - w.t_start for w in ok), default=0.0))
    return out


COLUMNS = [
    ("policy", "policy", "{}"),
    ("wf ok", "wf_ok", "{}"),
    ("failed req", "failed", "{}"),
    ("goodput wf/h", "goodput_wf_h", "{:.1f}"),
    ("req/h", "goodput_req_h", "{:.0f}"),
    ("gen tok/s", "gen_tok_s", "{:.0f}"),
    ("TTFT p50/p99 s", ("ttft_p50_s", "ttft_p99_s"), "{:.1f}/{:.1f}"),
    ("gap p99/max s", ("gap_p99_s", "gap_max_s"), "{:.2f}/{:.1f}"),
    ("wait max s", "wait_max_s", "{:.0f}"),
    ("err-all", "fail_all", "{}"),
    ("evictions", "evictions", "{}"),
    ("pauses", "pauses", "{}"),
    ("trimmed tok", "trimmed", "{}"),
    ("replay tok", "tok_recompute", "{}"),
    ("cache copies s", ("copy_idle", "copy_load"), "{:.1f}+{:.1f}"),
    ("peak RAM GiB", "peak_ram_gib", "{:.1f}"),
]


def table(rows):
    cols = [c for c in COLUMNS if all(not isinstance(c[1], str) or c[1] in r for r in rows)]
    cells = [[c[0] for c in cols]]
    for r in rows:
        cells.append([fmt.format(*(r[k] for k in key)) if not isinstance(key, str) else fmt.format(r[key])
                      for _, key, fmt in cols])
    w = [max(len(row[i]) for row in cells) for i in range(len(cols))]
    return "\n".join("  ".join(v.rjust(w[i]) if i else v.ljust(w[i]) for i, v in enumerate(row)) for row in cells)


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--workload", choices=["agents", "generic", "returning"], default="agents")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="write the results as JSON")
    ap.add_argument("--wall-limit", type=float, default=0, help="give up on a policy after this many seconds")
    ap.add_argument("--out-tail", choices=["light", "heavy"], default="light",
                    help="heavy: --long-p of the replies are long writes of --long-mult times the usual length")
    ap.add_argument("--long-p", type=float, default=0.1)
    ap.add_argument("--long-mult", type=float, default=20)
    g = ap.add_argument_group("server")
    g.add_argument("--pool", type=int, default=65536, help="KV cells in the unified pool (-c)")
    g.add_argument("--slots", type=int, default=8)
    g.add_argument("--n-batch", type=int, default=2048)
    g.add_argument("--cache-ram", type=float, default=8, help="GiB; -1 = no limit, 0 = no cache (as llama-server)")
    g.add_argument("--no-cache-idle-slots", dest="cache_idle_slots", action="store_false")
    g.add_argument("--idle-before-load", action="store_true",
                   help="save and clear idle slots before a task loads its prompt from the cache, not after")
    g = ap.add_argument_group("model and copies")
    g.add_argument("--model", choices=list(MODELS), default="moe30b", help="step-time calibration")
    g.add_argument("--cell-bytes", type=int, default=0, help="KV bytes per cell (default: the model's)")
    g.add_argument("--attn-layers", type=int, default=0, help="(default: the model's)")
    g.add_argument("--save-gbps", type=float, default=2.0, help="into fresh pages (pinbench; also measured on server saves)")
    g.add_argument("--restore-gbps", type=float, default=12.0, help="from the entry's buffer (restorebench: 12-18)")
    g.add_argument("--copy-us", type=float, default=6.5, help="per save copy call (pinbench: 98,500 calls in 716 ms)")
    g.add_argument("--restore-copy-us", type=float, default=5.2, help="per restore copy call (restorebench)")
    g.add_argument("--attn", choices=["shared", "own"], default="shared",
                   help="what attention reads: every used cell (unified KV today) or each request's own")
    g.add_argument("--cpu-scale", type=float, default=1.0,
                   help="the server's CPU work per step and its RAM copies this many times slower relative to the GPU")
    g.add_argument("--prefill-scale", type=float, default=1.0,
                   help="multiply prompt-processing (and replay) time, against unchanged decode steps")
    g = ap.add_argument_group("policies")
    g.add_argument("--overtake-cap", type=int, default=0,
                   help="admit-evict: times the oldest queued request may be overtaken (0: the number of slots)")
    g.add_argument("--resume-frac", type=float, default=0.25,
                   help="admit-evict: share of the pool free beyond a replay and its next step before it resumes")
    g.add_argument("--wm-low", type=float, default=20,
                   help="watermark-pause: free-cell percentage that pauses half the requests")
    g.add_argument("--wm-critical", type=float, default=10,
                   help="watermark-pause: free-cell percentage that leaves one running")
    g.add_argument("--wm-timeout", type=float, default=3600, help="watermark-pause: seconds a request may stay paused")
    g = ap.add_argument_group("agents workload")
    g.add_argument("--workflows", type=int, default=10)
    g.add_argument("--concurrent", type=int, default=1, help="workflows at a time")
    g.add_argument("--subagents", type=int, default=6)
    g.add_argument("--sys-tokens", type=int, default=3000)
    g.add_argument("--tool-tokens", type=int, default=1500, help="median tool result per turn")
    g.add_argument("--gen-tokens", type=int, default=300, help="median reply (agents) or output (generic)")
    g.add_argument("--turns-min", type=int, default=8)
    g.add_argument("--turns-max", type=int, default=20)
    g.add_argument("--gap", type=float, default=3.0, help="median tool-call seconds between turns")
    g.add_argument("--stagger", type=float, default=1.0)
    g.add_argument("--max-tokens", type=int, default=4096, help="the clients' max_tokens: caps every output")
    g = ap.add_argument_group("returning workload (returning.py; also --prompt-tokens, --tool-tokens, --gen-tokens, "
                              "--turns-max)")
    g.add_argument("--sessions", type=int, default=12)
    g.add_argument("--clients", type=int, default=4)
    g = ap.add_argument_group("generic workload")
    g.add_argument("--requests", type=int, default=200)
    g.add_argument("--rate", type=float, default=0.5, help="requests per second")
    g.add_argument("--prompt-tokens", type=int, default=4000, help="median prompt")
    return ap


def parse(argv=None):
    return parser().parse_args(argv)


def gen_state(sim, cells):
    """Hand-made state: one generating request per slot with these cells, arrivals 0, 1, 2, ..."""
    reqs = []
    for i, c in enumerate(cells):
        r = Req(i, float(i), 100, 10)
        r.state, r.slot, sim.slots[i].req, sim.slots[i].cells = "gen", sim.slots[i], r, c
        sim.used += c
        reqs.append(r)
    return reqs


def selftest():
    base = ["--workflows", "2", "--subagents", "3", "--turns-min", "3", "--turns-max", "6", "--seed", "3"]
    # without pressure nothing is evicted, paused, trimmed or failed; the two arrival-order policies run the same steps
    a = parse(base + ["--pool", "2000000"])
    res = {p: run_one(a, p, check=True) for p in POLICIES}
    assert all(r["evictions"] == r["pauses"] == r["failed"] == r["trimmed"] == 0 for r in res.values()), res
    assert res["watermark-pause"]["makespan_s"] == res["admit-evict"]["makespan_s"], res

    # under pressure master errors requests and watermark-pause pauses, while admit-evict completes every request: on
    # agents by admission alone, on a heavy-tailed generic load with evictions
    a = parse(base + ["--pool", "24000", "--cache-ram", "-1", "--subagents", "6", "--turns-min", "8", "--turns-max", "12"])
    res = {p: run_one(a, p, check=True) for p in POLICIES}
    assert res["master"]["fail_all"] > 0 and res["watermark-pause"]["pauses"] > 0, res
    assert res["admit-evict"]["failed"] == 0, res
    a = parse(["--workload", "generic", "--requests", "40", "--rate", "1", "--pool", "24000", "--prompt-tokens", "2000",
               "--gen-tokens", "1500", "--out-tail", "heavy", "--max-tokens", "16384", "--seed", "3"])
    res = {p: run_one(a, p, check=True) for p in POLICIES}
    assert res["master"]["fail_all"] > 0 and res["watermark-pause"]["pauses"] > 0, res
    assert res["admit-evict"]["failed"] == 0 and res["admit-evict"]["evictions"] > 0, res

    # the victim among three generating requests (arrivals 0, 1, 2), one cell short: the fewest tokens, never the
    # oldest running request, ties going to the newer
    for cells, victim in (([3000, 500, 1000], 1), ([3000, 500, 500], 2), ([500, 3000, 1000], 2)):
        a = parse(["--pool", str(sum(cells) + 2)])
        sim = Sim(a, AdmitEvict(a), Generic(a, random.Random(0)))
        reqs = gen_state(sim, cells)
        b = Batch()
        b.items = [[r, 1, "gen"] for r in reqs]
        sim.policy.pressure(sim, b)
        states = [r.state for r in reqs]
        assert states.count("evicted") == 1 and states.index("evicted") == victim, (cells, states)

    # resume: one request generating, two evicted; the older one needs more than is free, the newer one would fit.
    # Neither resumes until the older one fits with a quarter of the pool to spare
    a = parse(["--pool", "10000"])
    sim = Sim(a, AdmitEvict(a), Generic(a, random.Random(0)))
    reqs = gen_state(sim, [5000, 0, 0])
    for r, replay in zip(reqs[1:], (4000, 1000)):
        r.state, r.recompute, r.t_evicted = "evicted", replay, 0.0
        sim.evicted.append(r)
    sim.policy.before_step(sim)
    assert [r.state for r in reqs] == ["gen", "evicted", "evicted"], [r.state for r in reqs]
    sim.finish(reqs[0], "done")   # its cells stay in the idle slot until the resume reclaims them
    sim.policy.before_step(sim)
    assert [r.state for r in reqs] == ["done", "prefill", "evicted"] and sim.used == 0, [r.state for r in reqs]

    # admission: one request runs with 5000 of 10000 cells; queued: a 6000-token prompt, then a 1000-token one. The
    # younger one overtakes, at most --overtake-cap times (0: the number of slots, 4 here); nothing starts while an
    # evicted request waits
    a = parse(["--pool", "10000", "--slots", "4", "--n-batch", "512"])
    sim = Sim(a, AdmitEvict(a), Generic(a, random.Random(0)))
    r = Req(0, 0.0, 4999, 10)
    r.state, r.slot, sim.slots[0].req, sim.slots[0].cells, sim.used = "gen", sim.slots[0], r, 5000, 5000
    sim.queue.extend([Req(1, 1.0, 6000, 10), Req(2, 2.0, 1000, 10)])
    got = [getattr(sim.policy.next_admission(sim), "id", None) for _ in range(5)]
    assert got == [2, 2, 2, 2, None], got
    sim.queue[0].overtaken = 0
    sim.evicted.append(Req(3, 3.0, 100, 10))
    assert sim.policy.next_admission(sim) is None

    # master's retry at half the batch size: the prompt chunk keeps what fits in the 100 free cells
    a = parse(["--pool", "1000"])
    sim = Sim(a, Master(a), Generic(a, random.Random(0)))
    g, p = Req(0, 0.0, 100, 10), Req(1, 1.0, 900, 10)
    for i, (r, state, cells) in enumerate(((g, "gen", 800), (p, "prefill", 100))):
        r.state, r.slot, sim.slots[i].req, sim.slots[i].cells = state, sim.slots[i], r, cells
    sim.used = 900
    b = Batch()
    b.items = [[g, 1, "gen"], [p, 500, "pre"]]
    sim.policy.pressure(sim, b)
    assert [it[1] for it in b.items] == [1, 99], b.items

    # watermarks: three running requests (arrivals 0, 1, 2) and one queued; free cells set the level and who runs
    a = parse(["--pool", "1000", "--slots", "4"])
    for each, paused in ((283, [False, False, True]), (316, [False, True, True])):
        sim = Sim(a, WatermarkPause(a), Generic(a, random.Random(0)))
        reqs = gen_state(sim, [each] * 3)
        sim.policy.before_step(sim)
        assert [r.paused for r in reqs] == paused, (each, [r.paused for r in reqs])
        sim.queue.append(Req(3, 3.0, 50, 10))
        assert sim.policy.next_admission(sim) is None and len(sim.deferred) == 1   # held: deferred
        if each == 283:
            # the oldest finishes; its idle cells are purged, 43% is free: the level drops and admission reopens
            sim.finish(reqs[0], "done")
            assert getattr(sim.policy.next_admission(sim), "id", None) == 3 and sim.policy.level == 0
    print("selftest ok")


def main():
    a = parse()
    if a.selftest:
        return selftest()
    rows = []
    for name in a.policies.split(","):
        rows.append(run_one(a, name))
        print(f"{name}: done", file=sys.stderr)
    print(table(rows))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(args=vars(a), results=rows), f, indent=1)


if __name__ == "__main__":
    main()
