"""Final runtime / memory campaign for the paper (Henry 2026-12-08: "just use one GPU"; plan: we-a/work/runtime_plan_2026-12-08.md).

One GPU (CUDA_VISIBLE_DEVICES set by the caller). Every measurement runs in a fresh process (one per preset x method),
so the fused-vs-cuBLAS choices (_pick) and allocator state never carry over between methods or reps.
  A  correctness: kernel tests (RR, SR, lean weight; GPEF); 300-step check vs the simulated harness for every packed
     method (torch packed RR / GPEF must match exactly; Triton variants and the 8-bit baselines drift, loss is logged);
     checkpointed packed RR must match the harness exactly.
  D  end-to-end: full 10M training (8000 steps, batch 64, ctx 256, lr 0.03, seed 1, val 2000 windows) for every packed
     Triton method; val BPB is compared with the simulated runs' seeds != 0 at the same LR.
  B  speed + memory grid: 10M / 50M / 100M x batch 1, 4, 16, 64, 60-step medians (p10/p90 too), 2 reps in reversed
     method order. Memory: allocator peak, reserved peak (cache emptied after warm-up) and whole-process total.
  C  activation checkpointing (per block), packed and Adam QAT methods, batch 1, 16, 64, 1 rep.
Waits (up to 30 min) for the GPU to have no other process before each cell; records GPU state either way.
Output: results/runtime_final.jsonl (one line per measurement, with phase/rep), results/runtime_final.done."""
import json, os, subprocess, sys, time

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(W, "results", "runtime_final.jsonl")
DATA = os.path.join(W, "data", "wt103")
PY = sys.executable
PACKED_TRI = ["packed_rr_tri", "packed_sr_tri", "pgpef_tri@e0g256", "pgpef_tri@e0g32", "pgpef_tri@e4g32"]
ADAM = ["adam_qat_lean", "adam_qat_fast", "adam8_qat_bnb"]
GRID = PACKED_TRI + ADAM + ["fp_muon"]                       # fp_muon: simulated harness storage (not a memory baseline)


def gpu_busy():
    idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    bus = subprocess.run(["nvidia-smi", "-i", idx, "--query-gpu=pci.bus_id", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout
    return sum(1 for l in apps.splitlines() if l.split(",")[0].strip() == bus)


def wait_free():
    for _ in range(30):
        if gpu_busy() == 0:
            return True
        time.sleep(60)
    return False


def run(args, tag, required=None):
    free = wait_free()
    print("+", tag, " ".join(args), flush=True)
    r = subprocess.run([PY] + args, cwd=W, capture_output=True, text=True)
    out = r.stdout
    print(out[-3000:], r.stderr[-3000:] if r.returncode else "", flush=True)
    if required and required not in out:
        sys.exit(f"required output {required!r} missing: {tag}")
    if r.returncode:
        with open(OUT, "a") as f:
            f.write(json.dumps(dict(tag, failed=True, rc=r.returncode, err=r.stderr[-1500:])) + "\n")
    return out, free


def collect(tmp, tag, free):
    if not os.path.exists(tmp):
        return
    with open(OUT, "a") as f:
        for l in open(tmp):
            f.write(json.dumps(dict(json.loads(l), **tag, gpu_was_free=free)) + "\n")
    os.remove(tmp)


if __name__ == "__main__":
    phases = sys.argv[1] if len(sys.argv) > 1 else "ADBC"
    tmp = os.path.join(W, "results", "runtime_final.tmp")
    if "A" in phases:
        run(["test_pack_kernels.py"], dict(phase="A", test="kernels"), required="ALL OK")
        run(["test_pack_gpef.py"], dict(phase="A", test="gpef"), required="ALL OK")
        for m in ["packed_rr", "pgpef@e0g256", "pgpef@e4g32"] + PACKED_TRI + ADAM[1:]:
            tag = dict(phase="A", test="check", method=m)
            _, free = run(["pack_rr.py", "check", "--preset", "10M", "--steps", "300", "--data", DATA, "--impl_method", m,
                           "--out", tmp], tag)
            collect(tmp, tag, free)
        tag = dict(phase="A", test="check_ckpt", method="packed_rr")
        _, free = run(["pack_rr.py", "check", "--preset", "10M", "--steps", "100", "--data", DATA, "--impl_method",
                       "packed_rr", "--ckpt", "--out", tmp], tag)
        collect(tmp, tag, free)
    if "D" in phases:
        for m in PACKED_TRI:
            tag = dict(phase="D", method=m)
            _, free = run(["pack_rr.py", "train", "--preset", "10M", "--method", m, "--lr", "0.03", "--seed", "1",
                           "--eval_windows", "2000", "--data", DATA, "--out", tmp], tag)
            collect(tmp, tag, free)
    if "B" in phases:
        for rep in range(2):
            for preset in ("10M", "50M", "100M"):
                for m in (GRID if rep == 0 else GRID[::-1]):
                    tag = dict(phase="B", rep=rep)
                    _, free = run(["pack_rr.py", "speed", "--preset", preset, "--batches", "1,4,16,64", "--methods", m,
                                   "--time_steps", "60", "--data", DATA, "--out", tmp], dict(tag, method=m, preset=preset))
                    collect(tmp, tag, free)
    if "C" in phases:
        for preset in ("10M", "50M", "100M"):
            for m in PACKED_TRI + ADAM:
                tag = dict(phase="C", rep=0)
                _, free = run(["pack_rr.py", "speed", "--preset", preset, "--batches", "1,16,64", "--methods", m, "--ckpt",
                               "--time_steps", "60", "--data", DATA, "--out", tmp], dict(tag, method=m, preset=preset))
                collect(tmp, tag, free)
    open(os.path.join(W, "results", "runtime_final.done"), "w").write(phases + " ok\n")
