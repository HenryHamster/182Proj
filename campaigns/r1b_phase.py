"""Reviewers 2 and 5: does RR's advantage over SR depend on the training phase, and how correlated are real updates
from step to step? CPU-only analysis of the recorded increments in results/r1b/*.pt (10.6M, lr .03, seed 0, 4096
entries; see r1b_replay.py). No training.

1. Windowed replay. For each window [s, s+W) both the ideal accumulator A and the rounded weight x start at the
   recorded code K_s; both rounding rules are replayed on the recorded increments d_t (same clip to +-1.5 as the
   run); error e = x - A at the end of the window. Var(e) over entries, RR vs SR, for windows in three phases:
   early (steps 100-1000), middle (1000-5600, constant LR), decay (5600-8000, linear LR decay). 5 window starts
   per phase, RR offsets and SR draws from fixed seeds. Restarting at K_s keeps the +-1.5 clip from saturating the
   error, which is what flattens the full-run curves in Appendix D.
2. Update correlation: mean over entries of the lag-1 and lag-10 autocorrelation of d_t within each phase, and
   the coefficient of variation of |d_t| (a constant update, the case Eq. (8) assumes, has lag-1 corr 1, CV 0).
Writes results/r1b_phase.json and prints a table."""
import json, os, sys
import torch

PHI = (5 ** .5 - 1) / 2
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
PHASES = {"early": (100, 1000), "middle": (1000, 5600), "decay": (5600, 8000)}


def replay(x0, inc, t0, rule, g):
    A, x = x0.clone(), x0.clone()
    u0 = torch.rand(x0.shape, generator=g)
    for k, d in enumerate(inc):
        A = (A + d).clamp(-1.5, 1.5)
        y = (x + d).clamp(-1.5, 1.5) - 0.5
        lo = torch.floor(y)
        thr = torch.rand(x0.shape, generator=g) if rule == "sr" else torch.frac(u0 + ((t0 + k) * PHI) % 1.0)
        x = (lo + (thr < (y - lo)).float() + 0.5).clamp(-1.5, 1.5)
    return x - A


def acorr(d, lag):
    a, b = d[:-lag], d[lag:]
    a = a - a.mean(0); b = b - b.mean(0)
    c = (a * b).mean(0) / (a.std(0) * b.std(0)).clamp_min(1e-12)
    return float(c.mean())


out = {}
for m in ("srq_sr-b0", "srq_rot-b0"):
    D = torch.load(os.path.join(R, "r1b", m + ".pt"))
    inc, K = D["inc"].float(), D["K"].float()
    T = inc.shape[0]
    res = {}
    for ph, (a, b) in PHASES.items():
        b = min(b, T)
        seg = inc[a:b]
        r = dict(lag1=acorr(seg, 1), lag10=acorr(seg, 10),
                 cv_abs=float((seg.abs().std(0) / seg.abs().mean(0).clamp_min(1e-12)).median()),
                 mean_abs_step=float(seg.abs().mean()))
        for W in (50, 200):
            starts = [int(s) for s in torch.linspace(a, b - W - 1, 5)]
            v = {"sr": [], "rr": []}
            for i, s in enumerate(starts):
                for rule in ("sr", "rr"):
                    g = torch.Generator().manual_seed(1000 * i + (rule == "rr"))
                    v[rule].append(float(replay(K[s - 1], inc[s:s + W], s, rule, g).var()))
            sr, rr = sum(v["sr"]) / 5, sum(v["rr"]) / 5
            r[f"W{W}"] = dict(var_sr=sr, var_rr=rr, rr_reduction=1 - rr / sr, per_start_sr=v["sr"], per_start_rr=v["rr"])
        res[ph] = r
    out[m] = res

json.dump(out, open(os.path.join(R, "r1b_phase.json"), "w"), indent=1)
print("%-12s %-7s %6s %6s %6s %8s | %-28s | %-28s" % ("increments", "phase", "lag1", "lag10", "CV|d|", "mean|d|",
                                                       "W=50  SR / RR / RR gain", "W=200 SR / RR / RR gain"))
for m, res in out.items():
    for ph, r in res.items():
        w = [r[k] for k in ("W50", "W200")]
        print("%-12s %-7s %6.3f %6.3f %6.2f %8.4f | %.3f / %.3f / %5.1f%%       | %.3f / %.3f / %5.1f%%" % (
            m, ph, r["lag1"], r["lag10"], r["cv_abs"], r["mean_abs_step"],
            w[0]["var_sr"], w[0]["var_rr"], 100 * w[0]["rr_reduction"],
            w[1]["var_sr"], w[1]["var_rr"], 100 * w[1]["rr_reduction"]))
