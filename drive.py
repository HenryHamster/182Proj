"""Driver for the teammate's qtrain.py. By default the test split stays sealed: 'test' is aliased to val and test_*
fields are dropped from the record. With --score_test (final runs only, decided 2026-12-02; never used for selection)
the real test.bin is scored on the FULL split (val keeps --eval_windows). Modes:
  time  --preset P --methods a,b --steps N    : s/step for each method (short run, no eval)
  run    --preset P --method M --lr X --seed S  : full run, appends a JSON record to --out
         [--score_test] [--save_model DIR] [--ckpt_dir DIR] [--rerun_tag T]
  verify --model FILE --out RESULTS            : rebuild a saved model, re-score val, compare with its record"""
import argparse, glob, hashlib, json, os, sys, time
W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W)
import torch, qtrain as Q
import srq_ext  # registers srq_sr/srq_rot/srqrr@bB (no effect on existing methods)
import team_ext  # registers gpef@eE, adamw_ste, adam_sr@mB (no effect on existing methods)
import team_grp  # registers gpef@e0gG, G in 32/64/128/256 (GPEF below 4 b/w; no effect on existing methods)
import team_rot  # registers gpef_rot@e0, gpef_sr@e0 (format-matched rounding check; no effect on existing methods)
import team_gpx  # registers gpefx@eEgG_<scale>_<rnd>_b<beta>, gpef_frz@e0_<rnd> (rotation x GPEF; no effect on existing methods)
import team_gpf  # registers gpefv@... (teammate GPEF revisions 2026-11-12; no effect on existing methods)
import team_rev  # registers post-review methods and preset match49 (2026-12-02; no effect on existing methods)

SRC_SHA = hashlib.sha256(b"".join(open(f, "rb").read() for f in sorted(glob.glob(os.path.join(W, "*.py"))))).hexdigest()[:16]
TEST = {}
_eval = Q.evaluate


def _evaluate(model, data, ctx, device, bs=32, max_windows=None, starts=None):
    if TEST.get("arr") is not None and data is TEST["arr"]:
        max_windows = None                                          # test: the full split
    return _eval(model, data, ctx, device, bs=bs, max_windows=max_windows, starts=starts)


Q.evaluate = _evaluate
MODELS = []
_init = Q.QGPT.__init__


def _qgpt_init(self, *a, **k):
    _init(self, *a, **k)
    MODELS.append(self)


Q.QGPT.__init__ = _qgpt_init

def load(name, score_test=False):
    data, meta = Q.load_data(os.path.join(W, "data", name))
    if score_test:
        tb = os.path.join(W, "data", name, "test.bin")
        assert not os.path.islink(tb) and os.path.getsize(tb) == meta["test"]["bytes"], "real test.bin missing"
        TEST["arr"] = data["test"]
    else:
        data["test"] = data["val"]; meta["test"] = meta["val"]      # sealed: never read test.bin
    return data, meta


def qstate(q):
    return {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in vars(q).items()
            if k not in ("gen", "w", "c") and (torch.is_tensor(v) or isinstance(v, (int, float, str, bool)))}

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["time", "run", "verify"]); p.add_argument("--preset", default="pilot")
p.add_argument("--data", default=None); p.add_argument("--methods", default="flip@m4,muon_sr@m4,muon_qat")
p.add_argument("--method", default="flip@m4"); p.add_argument("--lr", type=float, default=0.003)
p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=None)
p.add_argument("--out", default=os.path.join(W, "results", "runs.jsonl")); p.add_argument("--eval_windows", type=int, default=None)
p.add_argument("--score_test", action="store_true"); p.add_argument("--save_model", default=None)
p.add_argument("--ckpt_dir", default=None); p.add_argument("--rerun_tag", default=None); p.add_argument("--model", default=None)
a = p.parse_args()
if a.mode == "verify":
    s = torch.load(a.model, map_location="cuda", weights_only=False)
    a.preset, a.data = s["preset"], s["data"]
data, meta = load(a.data or ("wt2_pytorch" if a.preset in ("pilot", "tiny") else "wt103"), a.score_test)
ov = {} if a.steps is None else dict(steps=a.steps)
if a.mode == "time":
    LR = {"flip": 0.003, "muon_sr": 0.01, "muon_qat": 0.01, "adam_qat": 0.03, "dqt": 0.03, "muon_ef4": 0.01, "fp_muon": 0.01}
    for m in a.methods.split(","):
        n = a.steps or 40
        torch.cuda.synchronize(); t = time.time()
        r = Q.run(m, LR[m.split("@")[0]], 0, data, meta, preset=a.preset, device="cuda", log=lambda *x: None, eval_windows=1, steps=n)
        torch.cuda.synchronize()
        print(json.dumps(dict(preset=a.preset, method=m, steps=n, s_per_step=r["train_seconds"] / n, wall=time.time() - t,
                              peak_gb=torch.cuda.max_memory_allocated() / 1e9)), flush=True)
        torch.cuda.reset_peak_memory_stats()
elif a.mode == "verify":
    cfg = dict(Q.PRESETS[s["preset"]], **s["overrides"])
    gen = torch.Generator(device="cuda").manual_seed(0)
    model = Q.QGPT(meta["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["ctx"], s["method"], gen, "cuda")
    with torch.no_grad():
        for k, v in s["P"].items():
            model.P[k].copy_(v)
        for k, v in s["W"].items():
            model.Q[k].w.copy_(v)
    val = Q.evaluate(model, data["val"], cfg["ctx"], "cuda", max_windows=s["eval_windows"])
    rec = [json.loads(l) for l in open(a.out) if json.loads(l).get("model_path") == a.model][-1]
    print("VERIFY", a.model, "val_nats", val, "record", rec["val_nats"], "diff", abs(val - rec["val_nats"]), flush=True)
else:
    r = Q.run(a.method, a.lr, a.seed, data, meta, preset=a.preset, device="cuda", eval_windows=a.eval_windows,
              ckpt_dir=a.ckpt_dir, log=lambda *x: print(*x, flush=True), **ov)
    if not a.score_test:
        r = {k: v for k, v in r.items() if not k.startswith("test_")}
    r["source_commit"] = "ea4471c+" + SRC_SHA; r["data"] = a.data or ("wt2_pytorch" if a.preset in ("pilot", "tiny") else "wt103")
    r["val_windows"] = a.eval_windows; r["test_windows"] = "full" if a.score_test else None
    r["rerun_tag"] = a.rerun_tag; r["overrides"] = ov
    if a.save_model and not r["diverged"]:
        m = MODELS[-1]
        os.makedirs(a.save_model, exist_ok=True)
        path = os.path.join(a.save_model, r["key"] + (f"_{a.rerun_tag}" if a.rerun_tag else "") + ".pt")
        torch.save(dict(method=a.method, preset=a.preset, data=r["data"], overrides=ov, lr=a.lr, seed=a.seed,
                        eval_windows=a.eval_windows, P={k: v.detach().cpu() for k, v in m.P.items()},
                        W={k: q.w.detach().cpu() for k, q in m.Q.items()}, Q={k: qstate(q) for k, q in m.Q.items()}), path)
        r["model_path"] = path
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(r) + "\n")
    print("RESULT", json.dumps({k: r[k] for k in ("preset", "method", "lr", "seed", "val_bpb", "train_eval_bpb", "train_seconds", "changed_frac_mean", "on_grid", "diverged")}), flush=True)
