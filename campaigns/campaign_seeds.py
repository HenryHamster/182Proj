"""flip-vs-srqrr-005: extra seeds at the already-selected lr, on IconLab, one GPU.
Henry 2026-11-26: "we should prob keep running seeds? we kinda have two weeks" ... "we should run it on one GPU but yes".
Each job reruns a method at its selected lr (lowest seed-0 val BPB among non-diverged runs in that preset's results
file), so the selection rule and every lr in Table 3 stay unchanged; only the seed means move.
  1. 50M, seed 2, all 16 methods; the 2-bit-residual pair (RR vs SR, RR seeds 0.083 apart) first.
  2. 100M, seed 2, all 6 methods.
  3. 10M, seeds 3 and 4, the Table 4 / Sec. 6 rows whose 3 seeds spread widely, plus the defaults they are compared to.
     The earlier 10M seeds ran on hamsterwheel's RTX 5080; these run on an L40S (recorded per row in "device").
One worker. Before each job it takes the least-utilized GPU with >= 24 GB free (Henry: "just choose one under lesser
load"), keeping lihuan at <= 2 GPUs
across all projects (checked every 10 min). Resumable: skips (method, lr, seed) already recorded.
usage: python campaigns/campaign_seeds.py"""
import json, os, subprocess, sys, time

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = {p: os.path.join(W, "results", f"campaign_{p}.jsonl") for p in ("10M", "50M", "100M")}
CAP = 2
MIN_FREE = 24000  # MiB; a 99.1M run fits comfortably
EXCLUDE = {"0", "1", "2", "5", "6"}  # 2026-11-27: GPU 1 freed for a lab mate's RSS deadline; Henry approved moving to GPU 4 ("Yes, move now")
M50 = ["srq_rot@b2", "srq_sr@b2", "srq_rot@b0", "srq_sr@b0", "srq_rot@b6", "srq_sr@b6", "gpef@e0", "gpef@e0g256",
       "gpef@e4", "muon_sr@m2", "adam_sr@m2", "fp_muon", "fp_adam", "muon_qat", "adam_qat", "adamw_ste"]
M100 = ["srq_rot@b0", "srq_sr@b0", "srq_rot@b6", "srq_sr@b6", "gpef@e0", "fp_muon"]
M10 = ["gpefv@e8fp8g32_c4_gm0.9", "gpefv@e8fp8g32_c4_gm0.99", "gpefv@e8fp8g32_c4", "gpefv@e4fp4g32_c4", "gpef@e4",
       "srq_rot@b2", "srq_sr@b2", "adam_qat"]
JOBS = [("50M", m, 2) for m in M50] + [("100M", m, 2) for m in M100] + [("10M", m, s) for s in (3, 4) for m in M10]


def log(*x):
    print(time.strftime("%m-%d %H:%M:%S"), *x, flush=True)


def rows(p):
    return [json.loads(l) for l in open(OUT[p])] if os.path.exists(OUT[p]) else []


def best(p, m):
    rs = [r for r in rows(p) if r["method"] == m and r["seed"] == 0 and not r["diverged"]]
    return min(rs, key=lambda r: r["val_bpb"])["lr"] if rs else None


def rec(p, m, lr, s):
    r = [x for x in rows(p) if x["method"] == m and x["lr"] == lr and x["seed"] == s]
    return r[0] if r else None


def gpu_procs():
    """{gpu index: [user, ...]} for every compute process."""
    q = lambda a: subprocess.run(["nvidia-smi", a, "--format=csv,noheader"], capture_output=True, text=True).stdout
    idx = dict(l.split(", ") for l in q("--query-gpu=uuid,index").splitlines() if l)
    out = {g: [] for g in idx.values()}
    for l in q("--query-compute-apps=gpu_uuid,pid").splitlines():
        if not l: continue
        u, pid = l.split(", ")
        user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
        out[idx[u]].append(user or "?")
    for l in q("--query-gpu=index,memory.used").splitlines():  # container processes can be invisible to ps
        g, mem = l.split(", ")
        if int(mem.split()[0]) > 1000 and not out[g]: out[g].append("?")
    return out


def load():
    """{gpu index: (mean utilization % over 5 samples 2 s apart, free MiB)}."""
    acc = {}
    for _ in range(5):
        for l in subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True).stdout.splitlines():
            g, u, f = [x.strip() for x in l.split(",")]
            acc.setdefault(g, []).append((int(u), int(f)))
        time.sleep(2)
    return {g: (sum(u for u, _ in v) / len(v), min(f for _, f in v)) for g, v in acc.items()}


def wait_gpu():
    """Least-utilized GPU with >= MIN_FREE MiB free; lihuan stays at <= CAP GPUs."""
    first = True
    while True:
        procs, ld = gpu_procs(), load()
        mine = {g for g, us in procs.items() if "lihuan" in us}
        ok = [g for g, (u, f) in ld.items() if g not in EXCLUDE and f >= MIN_FREE and (g in mine or len(mine) + 1 <= CAP)]
        if ok:
            g = min(ok, key=lambda g: (ld[g][0], -ld[g][1]))
            log("gpu", g, "util %.0f%% free %d MiB" % ld[g]); return g
        if first:
            log("waiting: no GPU with", MIN_FREE, "MiB free, or lihuan at cap", sorted(mine)); first = False
        time.sleep(600)


if __name__ == "__main__":
    os.makedirs(os.path.join(W, "logs"), exist_ok=True)
    for p, m, s in JOBS:
        lr = best(p, m)
        if lr is None:
            log("SKIP no seed-0 record", p, m); continue
        if rec(p, m, lr, s):
            continue
        gpu = wait_gpu()
        log("start", p, m, lr, s, "gpu", gpu)
        lf = os.path.join(W, "logs", f"camp_{p}_{m.replace('@', '-')}_lr{lr:g}_s{s}.log")
        with open(lf, "w") as f:
            subprocess.run([sys.executable, os.path.join(W, "drive.py"), "run", "--preset", p, "--method", m,
                            "--lr", str(lr), "--seed", str(s), "--eval_windows", "2000", "--out", OUT[p]],
                           stdout=f, stderr=subprocess.STDOUT, cwd=W, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
        r = rec(p, m, lr, s)
        log("JOB", p, m, lr, s, ("val_bpb %.4f%s" % (r["val_bpb"], " DIVERGED" if r["diverged"] else "")) if r else "FAILED")
    log("CAMPAIGN DONE")
