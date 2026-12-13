"""R1b: cumulative rounding error of RR vs SR on real update sequences (docs/PLAN_review_response.md, R1b).

For each of srq_sr@b0 and srq_rot@b0 (10.6M, lr 0.03 = both methods' selected LR, seed 0, full 8000 steps) this trains
the real run and records, for 2048 fixed random entries in each of two matrices (qkv and fc of the middle layer, 4096
entries in all), the target increment the optimizer asks for at every step, in grid levels:
    d_t = -lr_t * g / rms(g) / (alpha_r/alpha0)          (exactly the term srq_ext.SRQMat.step adds before rounding)
and the code K_t after rounding. The entries are chosen with a separate CPU generator; nothing here draws from the
training generator, so the runs are the same runs drive.py would train.

Two measurements, both against the ideal FP accumulator A_t = clip(A_{t-1} + d_t, -1.5, 1.5), A_0 = K_0 (same clamp
as the quantized position):
  closed loop  e_t = K_t - A_t along the real run (the increments react to the rounding that happened)
  open loop    replay both rounding rules on the SAME recorded increments: x_t = round(clip(x_{t-1} + d_t)) with SR
               thresholds (uniform, fresh each step) or RR thresholds frac(u0 + t*phi) (u0 uniform per entry, fixed);
               e_t = x_t - A_t. Done for the increment sequences of both runs. Replay thresholds use their own generator.
Reported per step (log-spaced): mean e, var e, mean |e| over entries. Theory: SR error variance grows ~linearly in
the number of rounding events; RR's stays bounded.
Outputs: results/r1b_replay.json (curves), results/r1b/<method>.pt (raw increments and codes), then results/r1b.done.
usage: python campaigns/r1b_replay.py [--data DIR] [--steps N] [--out_dir DIR]"""
import argparse, json, math, os, sys, time
import numpy as np
import torch

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, W)
import qtrain as Q
import srq_ext

PHI = (5 ** .5 - 1) / 2
N_PER = 2048
REC = {}            # id(SRQMat) -> dict(name, idx, inc, K)
MODELS = []

_init = Q.QGPT.__init__


def _qgpt_init(self, *a, **k):
    _init(self, *a, **k)
    MODELS.append(self)
    L = len([n for n in self.Q if n.startswith("qkv")])
    g = torch.Generator().manual_seed(2026)                    # CPU generator, independent of training
    for name in (f"qkv{L // 2}", f"fc{L // 2}"):
        q = self.Q[name]
        idx = torch.randperm(q.K.numel(), generator=g)[:N_PER].to(q.K.device)
        REC[id(q)] = dict(name=name, idx=idx, K0=q.K.flatten()[idx].float().cpu(), inc=[], K=[])


Q.QGPT.__init__ = _qgpt_init
_step = srq_ext.SRQMat.step


@torch.no_grad()
def _rec_step(self, lr):
    r = REC.get(id(self))
    if r is not None:
        gw = self.w.grad.float()
        sp = self.ar / self.alpha0
        d = -lr * gw / gw.square().mean().sqrt().clamp_min(1e-30) / sp
        r["inc"].append(d.flatten()[r["idx"]])
    _step(self, lr)
    if r is not None:
        r["K"].append(self.K.flatten()[r["idx"]])


srq_ext.SRQMat.step = _rec_step


def accum(K0, inc):
    A, out = K0.clone(), []
    for d in inc:
        A = (A + d).clamp(-1.5, 1.5)
        out.append(A)
    return torch.stack(out)


def replay(K0, inc, rule, seed):
    g = torch.Generator().manual_seed(seed)
    u0 = torch.rand(K0.shape, generator=g)
    x, out = K0.clone(), []
    for t, d in enumerate(inc):
        xn = (x + d).clamp(-1.5, 1.5)
        y = xn - 0.5
        lo = torch.floor(y)
        thr = torch.rand(K0.shape, generator=g) if rule == "sr" else torch.frac(u0 + (t * PHI) % 1.0)
        x = (lo + (thr < (y - lo)).float() + 0.5).clamp(-1.5, 1.5)
        out.append(x)
    return torch.stack(out)


def curve(e):
    T = e.shape[0]
    ts = sorted({min(T, max(1, round(10 ** (k / 20)))) for k in range(0, int(20 * math.log10(T)) + 1)} | {T})
    return [dict(step=t, mean=float(e[t - 1].mean()), var=float(e[t - 1].var()), mean_abs=float(e[t - 1].abs().mean()))
            for t in ts]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(W, "data", "wt103"))
    ap.add_argument("--steps", type=int, default=None, help="override (test only); default: preset steps")
    ap.add_argument("--out_dir", default=os.path.join(W, "results"))
    a = ap.parse_args()
    data, meta = Q.load_data(a.data)
    data["test"] = data["val"]; meta["test"] = meta["val"]       # never read test.bin
    os.makedirs(os.path.join(a.out_dir, "r1b"), exist_ok=True)
    ov = dict(steps=a.steps) if a.steps else {}
    seqs = {}
    for method in ("srq_sr@b0", "srq_rot@b0"):
        REC.clear(); MODELS.clear(); srq_ext._COUNT[0] = 0
        t0 = time.time()
        r = Q.run(method, 0.03, 0, data, meta, preset="10M", device="cuda", eval_windows=200,
                  log=lambda *x: print(*x, flush=True), **ov)
        print(method, "trained in %.0f s, val_bpb %.4f" % (time.time() - t0, r["val_bpb"]), flush=True)
        recs = list(REC.values())
        inc = torch.cat([torch.stack(x["inc"]) for x in recs], 1).cpu()           # (T, 4096)
        K = torch.cat([torch.stack(x["K"]) for x in recs], 1).float().cpu()
        K0 = torch.cat([x["K0"] for x in recs])
        torch.save(dict(method=method, names=[x["name"] for x in recs], idx=[x["idx"].cpu() for x in recs], K0=K0,
                        inc=inc, K=K.to(torch.float16), val_bpb=r["val_bpb"]),
                   os.path.join(a.out_dir, "r1b", method.replace("@", "-") + ".pt"))
        seqs[method] = (K0, inc, K, r["val_bpb"])
    res = dict(n_entries=2 * N_PER, lr=0.03, preset="10M", seed=0, closed_loop={}, open_loop={})
    for method, (K0, inc, K, vb) in seqs.items():
        A = accum(K0, inc)
        res["closed_loop"][method] = dict(val_bpb=vb, curve=curve(K - A))
        for rule in ("sr", "rr"):
            res["open_loop"][f"{method} increments, {rule} replay"] = curve(replay(K0, inc, rule, 7) - A)
    json.dump(res, open(os.path.join(a.out_dir, "r1b_replay.json"), "w"), indent=1)
    for k, v in list(res["closed_loop"].items()) + list(res["open_loop"].items()):
        c = v["curve"] if "curve" in v else v
        print("%-40s var e at steps %s: %s" % (k, [c[i]["step"] for i in (0, len(c) // 2, -1)],
                                             ["%.4f" % c[i]["var"] for i in (0, len(c) // 2, -1)]), flush=True)
    open(os.path.join(a.out_dir, "r1b.done"), "w").write("ok\n")
