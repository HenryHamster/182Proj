"""Post-review campaign (docs/PLAN_review_response.md v3.1; Henry 2026-12-02: "just run everything on iconlab").
One scheduler process, at most 2 concurrent jobs, each on its own GPU (never GPU 1; lihuan <= 2 GPUs). Slot 0 prefers
99.1M jobs, slot 1 everything else; each falls back to the shared queue. Ready jobs are recomputed from the records
every minute, so the queue follows the selection rule as results arrive:
  - LR selection (val only): lowest seed-0 val BPB among non-diverged runs at default steps, old + new records.
  - Grid edges: if the selected LR is the largest (smallest) tried value, queue x3 (/3) on seed 0, up to LIMIT extra
    values beyond the original grid per direction. A config's LR is final when no edge job is pending.
  - Seeds at the final LR: the config's new seeds, plus 1-2 if the LR moved from the pre-campaign selection.
  - I5 hardware check first (10.6M, rerun-tagged). If the mean paired shift L40S - RTX 5080 exceeds 0.01, every
    10.6M configuration's seed-0 grid and seeds 1-2 are rerun on L40S (tag l40s) and replace the old records; old
    10.6M configurations wait for that. Otherwise rerun-tagged records are ignored.
Every job: --score_test (full test split; never read here), --save_model models/, --eval_windows 2000, own
drive.py subprocess. Outputs: results/v2_{10M,50M,100M,match}.jsonl. Log: logs/campaign_rev.out. Resumable.
usage: python campaigns/campaign_rev.py"""
import json, os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import campaign_seeds as cs

W = cs.W
OLD = {"10M": ["campaign_10M.jsonl", "10M.jsonl"], "50M": ["campaign_50M.jsonl"], "100M": ["campaign_100M.jsonl"],
       "match49": []}
NEW = {"10M": "v2_10M.jsonl", "50M": "v2_50M.jsonl", "100M": "v2_100M.jsonl", "match49": "v2_match.jsonl"}
STEPS = {"10M": 8000, "50M": 30000, "100M": 60000, "match49": 30000}
COST = {"10M": 0.1, "50M": 1.55, "100M": 4.5, "match49": 0.6, "bench": 0.8, "r1b": 0.3}
NEED = {"10M": 10000, "50M": 24000, "100M": 30000, "match49": 12000, "bench": 40000, "r1b": 12000}      # MiB free to start
LIMIT = {"10M": 2, "50M": 2, "100M": 1, "match49": 2}
CAP = 2                  # lab rule: at most 2 GPUs for lihuan; one of our jobs per GPU (Henry 2026-12-02)
NEVER = set()            # Henry 2026-12-02: "GPU3 is fine if it follows the rules" (the complaint was about sharing)
# Henry 2026-12-02 (lab complaint "wait like the rest of us"): never share a GPU; wait for an empty one
EMPTY_MIB = 1000         # a GPU is empty if nobody has a process on it and < this much memory is used
# Henry 2026-12-02: take an empty GPU right away ("just go for it"); if someone else is on it, our job yields
HOLD_IDLE = 120          # s: a placeholder keeps our GPU between jobs; released after this long with nothing to run
HB = os.path.join(W, "logs", "campaign_rev.heartbeat")       # placeholders exit when this goes stale

L5 = [0.001111, 0.003333, 0.01, 0.03, 0.09]
M4 = [0.000333, 0.001, 0.003, 0.009]
C4 = [0.003333, 0.01, 0.03, 0.09]
C3 = [0.01, 0.03, 0.09]

# (preset, method, new seeds, priority, initial grid for new methods / extra grid points for old ones)
CONFIGS = []
def add(p, ms, seeds, prio, grid=None):
    for m in ms:
        CONFIGS.append(dict(p=p, m=m, seeds=seeds if isinstance(seeds, str) else list(seeds), prio=prio, grid=grid))

# 2026-12-02 Henry: "we could drop 99M extra experiments" -- no 99.1M jobs (99.1M stays val-only, seeds 0-2)
add("50M", ["srq_rot@b0", "srq_sr@b0", "srq_rot@b6", "srq_sr@b6", "muon_qat", "adam_qat", "adamw_ste", "fp_muon"],
    [3, 4, 5], 3)
add("50M", ["srq_rot@b2", "srq_sr@b2"], [3, 4, 5, 6, 7], 3)
add("50M", ["adam8_qat"], [1, 2, 3], 2.5, [0.01, 0.03, 0.09])                                       # R3b
add("match49", ["fp_muon"], [1, 2, 3], 2.5, [0.0011111, 0.0033333, 0.01])                           # R3c
R1A_NEW = ["adam_rr", "dqt"] + [f"{d}_cb@g{g}_{r}" for d in ("adam", "muon") for g in (32, 256) for r in ("near", "rot")]
add("10M", ["adam_rr", "dqt"], [1, 2], 2.6, L5)                                                      # R1a / R1e
add("10M", ["muon_rr", "muon_sr"], [1, 2], 2.6, M4)
add("10M", [f"{d}_cb@g{g}_{r}" for d in ("adam", "muon") for g in (32, 256) for r in ("near", "rot")], [1, 2], 2.6, C4)
add("10M", ["gpef@e0_cl1", "gpef@e0_cl2", "gpef@e0_clinf", "gpef@e0g256_cl2", "gpef@e0g256_cl8", "gpef@e0g256_clinf"],
    [1, 2], 2.6, C3)                                                                                 # R1c
add("10M", ["adam8_qat"], [1, 2, 3], 2.6, C3)                                                        # R3b
add("10M", ["adam_sr@m2", "adam_sr@m4"], [], 2.6, L5)                                                 # R1e grid (seeds below)
add("10M", ["srq_sr@b0", "srq_rot@b0", "gpef_frz@e0_near", "gpef_frz@e0_rot", "gpef_rot@e0", "gpef_sr@e0",
            "gpefr@g256_after"], [3, 4], 2.6)                                                        # R1a existing cells
add("50M", ["gpef@e0", "gpef@e0g256", "gpef@e4", "muon_sr@m2", "adam_sr@m2", "fp_adam"], [3, 4, 5], 5)
T3_10 = ["gpef@e0g256", "gpef@e0", "gpef@e4", "gpef@e8", "srq_rot@b0", "srq_rot@b2", "srq_rot@b6", "srq_sr@b0",
         "srq_sr@b2", "srq_sr@b6", "muon_sr@m2", "adam_sr@m2", "adam_sr@m4", "fp_muon", "fp_adam", "muon_qat",
         "adam_qat", "adamw_ste"]
T4_10 = ["gpefv@e0g256_c2", "gpefv@e8intg32_c2", "gpefv@e8fp8g32_c4", "gpefv@e4fp4g32_c4",
         "gpefv@e8fp8g32_c4_gm0.9", "gpefv@e8fp8g32_c4_gm0.99", "gpef@e0g64", "gpef@e0g128"]
add("10M", [m for m in T3_10 + T4_10 if m not in ("srq_sr@b0", "srq_rot@b0")], "AUTO", 5)          # R4b 10.6M
FIXED = [("10M", "adam_qat", 0.03, s, 2) for s in (1, 2)]                                          # sensitivity row
I5 = [("10M", m, 0.03, s) for m in ("srq_sr@b2", "srq_rot@b2", "gpef@e4") for s in (0, 1, 2)]


def log(*x):
    print(time.strftime("%m-%d %H:%M:%S"), *x, flush=True)


def same(a, b):
    return abs(a - b) <= 0.01 * max(abs(a), abs(b))


_CACHE = {}


def read(f):
    p = os.path.join(W, "results", f)
    if not os.path.exists(p):
        return []
    st = os.stat(p)
    if _CACHE.get(p, (None,))[0] != (st.st_mtime, st.st_size):
        rs = []
        for l in open(p):
            r = json.loads(l)
            r.pop("curve", None); r.pop("val_curve", None)
            rs.append(r)
        _CACHE[p] = ((st.st_mtime, st.st_size), rs)
    return _CACHE[p][1]


def records(p, use_tag):
    """Old then new records at default steps; later records replace earlier ones with the same (method, lr, seed)."""
    rs = [dict(r, _new=False) for f in OLD[p] for r in read(f)] + [dict(r, _new=True) for r in read(NEW[p])]
    out = {}
    for r in rs:
        if r.get("steps", STEPS[p]) != STEPS[p] or r.get("preset", p) != p:
            continue
        if r.get("rerun_tag") and r["rerun_tag"] != use_tag:
            continue
        k = (r["method"], round(r["lr"], 12), r["seed"])
        prev = [kk for kk in out if kk[0] == k[0] and kk[2] == k[2] and same(kk[1], k[1])]
        for kk in prev:
            del out[kk]
        out[k] = r
    return list(out.values())


def old(p):
    return [r for f in OLD[p] for r in read(f)]


# script jobs (not drive.py): preset key -> (script in campaigns/, done marker in results/)
SCRIPTS = {"bench": ("pack_bench.py", "pack_bench.done"),     # packed 2-bit RR speed/memory on the L40S
           "r1b": ("r1b_replay.py", "r1b.done")}              # RR vs SR cumulative rounding-error replay (10.6M)
SJOB = {p: dict(p=p, m=v[0][:-3], lr=0.0, s=0, tag=None) for p, v in SCRIPTS.items()}


def done(p, m, lr, s, tag=None):
    """New records count if diverged or their model file exists; old records count for untagged jobs, and for tag
    l40s only if they already ran on an L40S."""
    if p in SCRIPTS:
        return os.path.exists(os.path.join(W, "results", SCRIPTS[p][1]))
    match = lambda r: r["method"] == m and same(r["lr"], lr) and r["seed"] == s and r.get("steps", STEPS[p]) == STEPS[p]
    for r in read(NEW[p]):
        if match(r) and (r.get("rerun_tag") == tag or (tag == "l40s" and not r.get("rerun_tag"))) \
                and (r.get("diverged") or os.path.exists(r.get("model_path") or "")):
            return True
    for r in old(p):
        if match(r) and (tag is None or (tag == "l40s" and "L40S" in (r.get("device") or ""))):
            return True
    return False


def best(rs, m):
    c = [r for r in rs if r["method"] == m and r["seed"] == 0 and not r["diverged"]]
    return min(c, key=lambda r: r["val_bpb"])["lr"] if c else None


def r4(x):
    return float(f"{x:.3g}")


def i5_state():
    """None while running, else (triggered, shift)."""
    if not all(done(p, m, lr, s, "l40s") for p, m, lr, s in I5):
        return None
    new = {(r["method"], r["seed"]): r["val_bpb"] for r in read(NEW["10M"]) if r.get("rerun_tag") == "l40s" and same(r["lr"], 0.03)}
    old = {(r["method"], r["seed"]): r["val_bpb"] for r in read("campaign_10M.jsonl")
           if same(r["lr"], 0.03) and r["seed"] in (0, 1, 2)}
    d = [new[k] - old[k] for k in new if k in old and (k[0], k[1]) in {(m, s) for _, m, _, s in I5}]
    shift = sum(d) / len(d) if d else 0.0
    return abs(shift) > 0.01, shift


def jobs():
    """Ready jobs as dicts, priority order."""
    out = []
    for p, j in SJOB.items():                                  # Henry 2026-12-02: "just queue it" (< 1 GPU-h each)
        if not done(**j):
            out.append(dict(j, prio=0))
    i5 = i5_state()
    for p, m, lr, s in I5:
        if not done(p, m, lr, s, "l40s"):
            out.append(dict(p=p, m=m, lr=lr, s=s, tag="l40s", prio=0))
    trig = bool(i5 and i5[0])
    oldm10 = {r["method"] for f in OLD["10M"] for r in read(f)}
    if trig:                                                   # L40S reruns of old 10.6M configurations
        rs = records("10M", None)
        for c in CONFIGS:
            if c["p"] != "10M" or c["m"] not in oldm10:
                continue
            for lr in sorted({r["lr"] for r in rs if r["method"] == c["m"] and r["seed"] == 0}):
                if not done("10M", c["m"], lr, 0, "l40s"):
                    out.append(dict(p="10M", m=c["m"], lr=lr, s=0, tag="l40s", prio=0.5))
    for p, m, lr, s, pr in FIXED:
        tag = "l40s" if trig else None
        if i5 is not None and not done(p, m, lr, s, tag):
            out.append(dict(p=p, m=m, lr=lr, s=s, tag=tag, prio=pr))
    grids = {}
    for c in CONFIGS:
        grids.setdefault((c["p"], c["m"]), set()).update(c["grid"] or [])
    for c in CONFIGS:
        p, m = c["p"], c["m"]
        old10 = p == "10M" and m in oldm10
        if old10 and (i5 is None or (trig and any(j["prio"] == 0.5 and j["m"] == m for j in out))):
            continue                                           # wait for the hardware check / L40S reruns
        tag = "l40s" if (old10 and trig) else None
        rs = records(p, tag)
        orig = {r["lr"] for r in old(p) if r["method"] == m and r["seed"] == 0}
        grid0 = sorted(orig | grids[(p, m)])
        pend = [lr for lr in grid0 if not any(same(lr, r["lr"]) for r in rs if r["method"] == m and r["seed"] == 0)]
        if not pend:
            b = best(rs, m)
            tried = sorted(r["lr"] for r in rs if r["method"] == m and r["seed"] == 0)
            if b is None:
                continue
            for direction in (1, -1):
                edge = same(b, max(tried)) if direction == 1 else same(b, min(tried))
                if not edge:
                    continue
                ext = [x for x in tried if (x > max(grid0) * 1.01 if direction == 1 else x < min(grid0) * 0.99)]
                if len(ext) < LIMIT[p]:
                    pend.append(r4(b * 3) if direction == 1 else r4(b / 3))
        for lr in pend:
            if not done(p, m, lr, 0, tag):
                out.append(dict(p=p, m=m, lr=lr, s=0, tag=tag, prio=c["prio"] - 0.5 if p == "10M" else min(c["prio"] - 0.5, 1 if p == "100M" else 2)))
        if pend:
            continue                                           # LR not final yet
        b = best(rs, m)
        pre = best(old(p), m)
        if c["seeds"] == "AUTO":
            have = {r["seed"] for r in old(p) if r["method"] == m and pre is not None and same(r["lr"], pre)}
            seeds = [5, 6] if {3, 4} <= have else [3, 4, 5]
        else:
            seeds = list(c["seeds"])
        if pre is None or not same(pre, b) or tag == "l40s":
            seeds = sorted(set(seeds) | {1, 2})
        for s in seeds:
            if not done(p, m, b, s, tag):
                out.append(dict(p=p, m=m, lr=b, s=s, tag=tag, prio=c["prio"]))
    # Henry 2026-12-03: "A-level" results by Saturday first, the rest (full) after. A = every 10M/match49 job, 50M LR
    # (seed 0) runs and seeds 1-2, plus seed 3 for 50M methods whose seeds 1-2 already exist.
    low = {}
    for j in out:
        if j["p"] == "50M" and j["s"] > 0:
            low[j["m"]] = min(low.get(j["m"], 99), j["s"])
    def tier(j):
        if j["p"] != "50M" or j["s"] <= 2:
            return 0
        return 0 if j["s"] == 3 and low.get(j["m"], 99) >= 3 else 1
    seen, uniq = set(), []
    for j in sorted(out, key=lambda j: (tier(j), j["prio"], -COST[j["p"]])):
        k = (j["p"], j["m"], j["lr"], j["s"], j["tag"])
        if k not in seen:
            seen.add(k); uniq.append(j)
    return uniq


SEEN = {}                # (gpu, pid) -> when that process was first seen on that GPU


def snapshot():
    """{gpu: dict(others=[(user, on_gpu_s, MiB)], mine=[(pid, on_gpu_s)], used=MiB, free=MiB)} from nvidia-smi + ps.
    on_gpu_s = how long the process has been ON THIS GPU (first time this scheduler saw it there; for processes already
    there when the scheduler starts, their process age). A process can start long before it allocates on a GPU (data
    loading), so process age alone would wrongly say "they were there first" (21:25 hongrui on GPU 4)."""
    now, first_call = time.time(), not SEEN
    q = lambda *a: subprocess.run(["nvidia-smi", *a, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    idx, snap = {}, {}
    for l in q("--query-gpu=uuid,index,memory.used,memory.free").splitlines():
        if l.strip():
            u, g, used, free = [x.strip() for x in l.split(",")]
            idx[u], snap[g] = g, dict(others=[], mine=[], used=int(used), free=int(free))
    for l in q("--query-compute-apps=gpu_uuid,pid,used_memory").splitlines():
        if not l.strip():
            continue
        u, pid, mib = [x.strip() for x in l.split(",")]
        mib = int(mib) if mib.isdigit() else 10 ** 6
        out = subprocess.run(["ps", "-o", "user=,etimes=", "-p", pid], capture_output=True, text=True).stdout.split()
        user, age = (out[0], int(out[1])) if len(out) == 2 else ("?", 10 ** 9)
        if idx.get(u) is not None:
            g = idx[u]
            t0 = SEEN.setdefault((g, pid), now - age if first_call else now)
            if user == "lihuan":
                snap[g]["mine"].append((pid, now - t0))
            else:
                snap[g]["others"].append((user, now - t0, mib))
    if first_call and not SEEN:
        SEEN[("", "")] = now                                  # mark the first call as done even if no process exists
    return snap


def there_first(v):
    """Other users (>= EMPTY_MIB of memory) who were on this GPU before our earliest process there (job or
    placeholder). Someone who joined after us is the one sharing; we stay (Henry 2026-12-02)."""
    ours = max((a for _, a in v["mine"]), default=0)
    return sorted({u for u, a, m in v["others"] if m >= EMPTY_MIB and a > ours})


def empty_gpus(snap):
    return {g for g, v in snap.items() if not v["others"] and not v["mine"] and v["used"] < EMPTY_MIB and g not in NEVER}


def place(p, busy, held, snap):
    """GPU for a new job of preset p: one of our held idle GPUs first, else (within CAP GPUs) an empty GPU. Never a GPU
    with anyone else on it. None: wait."""
    held_idle = held - busy
    for g in sorted(held_idle):
        if not snap.get(g, {}).get("others") and snap[g]["free"] >= NEED[p]:
            return g
    if len(busy | held_idle) >= CAP:
        return None
    empty = sorted(g for g in empty_gpus(snap) if g not in busy and g not in held and snap[g]["free"] >= NEED[p])
    return empty[0] if empty else None


def hold(g):
    return subprocess.Popen([sys.executable, os.path.join(W, "campaigns", "gpu_hold.py"), HB], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, cwd=W, env={**os.environ, "CUDA_VISIBLE_DEVICES": g})


def stop(pr):
    pr.terminate()
    try:
        pr.wait(60)
    except subprocess.TimeoutExpired:
        pr.kill(); pr.wait()


class Adopted:
    """A drive.py job started by an earlier scheduler instance; looks like a Popen to the main loop."""

    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        if os.path.exists(f"/proc/{self.pid}"):
            st = open(f"/proc/{self.pid}/stat").read().split(")")[-1].split()[0]
            if st != "Z":
                return None
        self.returncode = self.returncode if self.returncode is not None else -1
        return self.returncode

    def terminate(self):
        try:
            os.kill(self.pid, 15)
        except ProcessLookupError:
            pass

    def kill(self):
        try:
            os.kill(self.pid, 9)
        except ProcessLookupError:
            pass

    def wait(self, timeout=None):
        t0 = time.time()
        while self.poll() is None:
            if timeout is not None and time.time() - t0 > timeout:
                raise subprocess.TimeoutExpired("drive.py", timeout)
            time.sleep(1)
        return self.returncode


def adopt():
    """{rid: (Adopted, job, gpu)} for our drive.py runs that are already training (a restart must not kill them)."""
    out = subprocess.run(["ps", "-u", "lihuan", "-o", "pid=,args="], capture_output=True, text=True).stdout
    found, holders = {}, {}
    for l in out.splitlines():
        pid, _, args = l.strip().partition(" ")
        a = args.split()
        is_hold = "gpu_hold.py" in args
        script = next((p for p, v in SCRIPTS.items() if v[0] in args), None)
        if not is_hold and not script and ("drive.py" not in args or "run" not in a or "--preset" not in a):
            continue
        val = lambda k, d=None: a[a.index(k) + 1] if k in a else d
        try:
            env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
        except OSError:
            continue
        gpu = next((e.split(b"=", 1)[1].decode() for e in env if e.startswith(b"CUDA_VISIBLE_DEVICES=")), None)
        if gpu is None:
            continue
        if is_hold:
            holders[gpu] = Adopted(int(pid))
            continue
        if script:
            found[-int(pid)] = (Adopted(int(pid)), dict(SJOB[script]), gpu)
            continue
        j = dict(p=val("--preset"), m=val("--method"), lr=float(val("--lr")), s=int(val("--seed")), tag=val("--rerun_tag"))
        found[-int(pid)] = (Adopted(int(pid)), j, gpu)
    return found, holders


def ckpt_dir(j):
    return os.path.join(W, "ckpts", j["tag"]) if j["tag"] else os.path.join(W, "ckpts")


def movable(j):
    """True if killing the job now loses < 1000 steps: it has a resume checkpoint (or is still before the first
    one) and has not finished training (after training the checkpoint is deleted and final eval runs)."""
    if j["p"] in SCRIPTS:
        return True                                           # short; rerun from scratch (shared-GPU timings are useless)
    key = f"{j['p']}_{j['m']}_lr{float(j['lr']):g}_s{j['s']}".replace("@", "-").replace(":", "-")
    log_f = os.path.join(W, "logs", logname(j) + ".log")
    step = 0
    try:
        with open(log_f, "rb") as fh:
            fh.seek(0, 2); fh.seek(max(0, fh.tell() - 8192))
            tail = fh.read().decode("utf-8", "replace")
        hits = re.findall(r"\] step (\d+)/(\d+)", tail)
        if hits:
            step, total = int(hits[-1][0]), int(hits[-1][1])
            if step >= total:
                return False
    except OSError:
        pass
    return os.path.exists(os.path.join(ckpt_dir(j), key + ".pt")) or step < 1000


def logname(j):
    return f"rev_{j['p']}_{j['m'].replace('@', '-')}_lr{j['lr']:g}_s{j['s']}" + (f"_{j['tag']}" if j["tag"] else "")


def launch(j, gpu):
    p = j["p"]
    name = logname(j)
    if p in SCRIPTS:
        f = open(os.path.join(W, "logs", name + ".log"), "a")
        return subprocess.Popen([sys.executable, os.path.join(W, "campaigns", SCRIPTS[p][0])], stdout=f,
                                stderr=subprocess.STDOUT, cwd=W, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
    cmd = [sys.executable, os.path.join(W, "drive.py"), "run", "--preset", p, "--method", j["m"], "--lr", str(j["lr"]),
           "--seed", str(j["s"]), "--eval_windows", "2000", "--score_test", "--save_model", os.path.join(W, "models"),
           "--out", os.path.join(W, "results", NEW[p])]
    cmd += ["--ckpt_dir", ckpt_dir(j)]                        # every job resumable, so it can be moved
    if j["tag"]:
        cmd += ["--rerun_tag", j["tag"]]
    f = open(os.path.join(W, "logs", name + ".log"), "a")
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=W, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})


if __name__ == "__main__":
    os.makedirs(os.path.join(W, "logs"), exist_ok=True)
    if "--dry" in sys.argv:
        for j in jobs():
            print(j)
        sys.exit()
    fails, last_i5, n, idle_since = {}, None, 0, {}
    open(HB, "a").close(); os.utime(HB)
    running, holders = adopt()
    for rid, (_, j, g) in running.items():
        log("ADOPT", -rid, "gpu", g, j)
    for g in holders:
        log("ADOPT placeholder gpu", g)
    while True:
        os.utime(HB)
        for rid, (pr, j, gpu) in list(running.items()):
            if pr.poll() is not None:
                k = (j["p"], j["m"], j["lr"], j["s"], j["tag"])
                ok = done(j["p"], j["m"], j["lr"], j["s"], j["tag"])
                log("END", rid, "gpu", gpu, k, "ok" if ok else f"FAILED rc={pr.returncode}")
                if not ok:
                    fails[k] = fails.get(k, 0) + 1
                del running[rid]
        for g in [g for g, h in holders.items() if h.poll() is not None]:
            del holders[g]
        st = i5_state()
        if st != last_i5 and st is not None:
            log("I5 hardware check: triggered=%s mean shift=%.4f" % st); last_i5 = st
        snap = snapshot()
        now = time.time()
        # 1) never join anyone: if someone (>= 1 GB) was on the GPU before us, our job steps aside (requeued, resumes
        #    from its checkpoint; a job in final eval is left to finish). If they joined after us, we stay.
        #    An idle placeholder gives way to anyone.
        for rid, (pr, j, g) in list(running.items()):
            first = there_first(snap[g]) if g in snap else []
            if first and pr.poll() is None and movable(j):
                stop(pr)
                del running[rid]
                log("YIELD", rid, "gpu", g, "(%s was there first; requeued, resumes from checkpoint)" % ",".join(first), j)
        busy = {g for _, _, g in running.values()}
        for g in list(holders):
            if snap.get(g, {}).get("others") and g not in busy:
                stop(holders.pop(g)); log("RELEASE gpu", g, "(someone else is on it)")
        # 2) start queued jobs: our held GPUs first, then empty GPUs; one job per GPU, at most CAP GPUs
        q = [j for j in jobs() if fails.get((j["p"], j["m"], j["lr"], j["s"], j["tag"]), 0) < 2
             and all(not (j["p"] == r[1]["p"] and j["m"] == r[1]["m"] and same(j["lr"], r[1]["lr"]) and j["s"] == r[1]["s"]
                          and j["tag"] == r[1]["tag"]) for r in running.values())]
        if not q and not running:
            for g in list(holders):
                stop(holders.pop(g))
            log("CAMPAIGN DONE"); break
        for j in q:
            busy = {g for _, _, g in running.values()}
            gpu = place(j["p"], busy, set(holders), snap)
            if gpu is None:
                continue                                      # a smaller job may still fit
            n += 1
            running[n] = (launch(j, gpu), j, gpu)
            log("START", n, "gpu", gpu, j)
        # 3) placeholders: one on every GPU we run on; an idle one is released after HOLD_IDLE s
        busy = {g for _, _, g in running.values()}
        for g in busy:
            idle_since.pop(g, None)
            if g not in holders and not snap.get(g, {}).get("others"):
                holders[g] = hold(g)
        for g in set(holders) - busy:
            if now - idle_since.setdefault(g, now) > HOLD_IDLE:
                stop(holders.pop(g)); idle_since.pop(g, None); log("RELEASE gpu", g, "(idle %d s, nothing to run)" % HOLD_IDLE)
        for _ in range(12):                                   # notice a finished job within 5 s
            time.sleep(5)
            os.utime(HB)
            if any(pr.poll() is not None for pr, _, _ in running.values()):
                break
