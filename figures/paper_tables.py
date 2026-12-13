"""Appendix tables of the report, written next to this script.
lr_table.tex (report Table 4): grid tested (seed 0) and selected lr per method and model size; a selected lr at the end of
its grid is marked with a dagger.
controls_table.tex (report Table 2): GPEF update rule vs learned codebooks at 10.6M.
ablation_table.tex (report Table 5): GPEF ablations at 10.6M, each changing one setting from the default.
Records are loaded and deduplicated exactly as in paper_figs.py. Selection rule as in the figures: lowest seed-0
val BPB among non-diverged runs, then the mean over the other seeds at that lr (seed 0 only if it is the sole run).
usage: python paper_tables.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
SIZES = [("10M", ["campaign_10M.jsonl", "10M.jsonl", "v2_10M.jsonl"]), ("50M", ["campaign_50M.jsonl", "v2_50M.jsonl"]),
         ("100M", ["campaign_100M.jsonl", "v2_100M.jsonl"])]
STEPS = {"10M": 8000, "50M": 30000, "100M": 60000}
ROWS = [("GPEF, $S{=}256$, no residual", "gpef@e0g256", 2.25), ("GPEF, no residual", "gpef@e0", 4),
        ("GPEF, 4-bit residual", "gpef@e4", 8), ("GPEF, 8-bit residual", "gpef@e8", 12),
        ("RR", "srq_rot@b0", 2), ("RR, 2-bit residual", "srq_rot@b2", 4), ("RR, 6-bit residual", "srq_rot@b6", 8),
        ("SR", "srq_sr@b0", 2), ("SR, 2-bit residual", "srq_sr@b2", 4), ("SR, 6-bit residual", "srq_sr@b6", 8),
        ("Muon+SR, 2-bit momentum", "muon_sr@m2", 4.06), ("Adam+SR, 2-bit moments", "adam_sr@m2", 6.12),
        ("Adam+SR, 4-bit moments", "adam_sr@m4", 10.1), ("Muon (FP)", "fp_muon", 64), ("Adam (FP)", "fp_adam", 96),
        ("Muon QAT", "muon_qat", 66), ("Adam QAT", "adam_qat", 98), ("AdamW STE", "adamw_ste", 102)]


def load(files, preset):
    d = {}
    for f in files:  # oldest file first, so later (newer) records win, as in paper_figs.py
        if not (RES / f).exists():
            continue
        for r in map(json.loads, open(RES / f, encoding="utf-8")):
            if r.get("preset", preset) != preset or r.get("rerun_tag") or r.get("steps", STEPS[preset]) != STEPS[preset]:
                continue
            d[(r["method"], r["lr"], r["seed"])] = r
    return list(d.values())


def fmt(x):
    s = f"{x:.2g}" if x >= 0.001 else f"{x:.1e}".replace("e-0", "e-")
    return {"0.0033": ".0033", "0.0011": ".0011", "0.00033": "3.3e-4"}.get(s, s.lstrip("0") if s.startswith("0.") else s)


def best_lr(rs, m):
    ok = [r for r in rs if r["method"] == m and r["seed"] == 0 and not r["diverged"]]
    return min(ok, key=lambda r: r["val_bpb"])["lr"] if ok else None


def mean_bpb(rs, m):
    lr = best_lr(rs, m)
    at = [r for r in rs if r["method"] == m and r["lr"] == lr]
    v = [r["val_bpb"] for r in at if r["seed"] != 0] or [r["val_bpb"] for r in at]
    return sum(v) / len(v)


def cell(rs, m):
    s0 = [r for r in rs if r["method"] == m and r["seed"] == 0]
    if not s0:
        return "--"
    grid = sorted({r["lr"] for r in s0})
    ok = [r for r in s0 if not r["diverged"]]
    best = min(ok, key=lambda r: r["val_bpb"])["lr"]
    edge = len(grid) > 1 and best in (grid[0], grid[-1])
    return f"\\textbf{{{fmt(best)}}}{'$^\\dagger$' if edge else ''} \\{{{', '.join(fmt(g) for g in grid)}\\}}"


data = {p: load(fs, p) for p, fs in SIZES}
lines = [r"\begin{tabular}{lr" + "l" * len(SIZES) + "}", r"\toprule",
         r"Method & b/w & 10.6M & 49.2M & 99.1M \\", r"\midrule"]
for name, m, bits in ROWS:
    lines.append(f"{name} & {bits:g} & " + " & ".join(cell(data[p], m) for p, _ in SIZES) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "lr_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))

# Report Table 5. Each row: setting, (label, method) for the default, then the alternatives.
ABL = [("Group size", ("32", "gpef@e0"),
        [("64", "gpef@e0g64"), ("128", "gpef@e0g128"), ("256", "gpef@e0g256")]),
       ("Codebook bound $c$, 2.25 b/w", ("$c = 4$", "gpef@e0g256"), [("$c = 2$", "gpefv@e0g256_c2")]),
       ("Codebook bound $c$, 12 b/w", ("$c = 4$", "gpef@e8"), [("$c = 2$", "gpefv@e8intg32_c2")]),
       ("Gradient clip, 4 b/w", ("4", "gpef@e0"),
        [("1", "gpef@e0_cl1"), ("2", "gpef@e0_cl2"), ("none", "gpef@e0_clinf")]),
       ("Gradient clip, 2.25 b/w", ("4", "gpef@e0g256"),
        [("2", "gpef@e0g256_cl2"), ("8", "gpef@e0g256_cl8"), ("none", "gpef@e0g256_clinf")]),
       ("8-bit residual", ("INT8", "gpef@e8"), [("FP8", "gpefv@e8fp8g32_c4")]),
       ("4-bit residual", ("INT4", "gpef@e4"), [("FP4", "gpefv@e4fp4g32_c4")]),
       ("Momentum (FP8 residual)", ("none", "gpefv@e8fp8g32_c4"),
        [(r"$\beta = 0.9$", "gpefv@e8fp8g32_c4_gm0.9"), (r"$\beta = 0.99$", "gpefv@e8fp8g32_c4_gm0.99")])]
rs = data["10M"]
lines = [r"\begin{tabular}{lll}", r"\toprule", r"Setting & Default & Alternative \\", r"\midrule"]
for name, (dl, dm), alts in ABL:
    alt = "; ".join(f"{l}: {mean_bpb(rs, m):.3f}" for l, m in alts)
    lines.append(f"{name} & {dl}: {mean_bpb(rs, dm):.3f} & {alt} " + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "ablation_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))

# Report Table 2: GPEF's update rule vs its learned codebooks (10.6M). Fixed grid = one scale per matrix; learned
# codebooks = groups of 32 with nearest-level assignment; Adam/Muon keep FP moments and use SR on the fixed grid.
CTRL = [("GPEF", "gpef_frz@e0_near", 2, "gpef@e0", 4), ("GPEF, 8-bit residual", None, None, "gpef@e8", 12),
        ("Adam (FP moments)", "dqt", 66, "adam_cb@g32_near", 68),
        ("Muon (FP momentum)", "muon_sr", 34, "muon_cb@g32_near", 36)]
lines = [r"\begin{tabular}{lcccc}", r"\toprule", r"& \multicolumn{2}{c}{Fixed grid} & \multicolumn{2}{c}{Learned codebooks} \\",
         r"Update direction & BPB & bits/w & BPB & bits/w \\", r"\midrule"]
for name, mf, bf, ml, bl in CTRL:
    f = f"{mean_bpb(rs, mf):.3f} & {bf}" if mf else "-- & --"
    lines.append(f"{name} & {f} & {mean_bpb(rs, ml):.3f} & {bl} " + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "controls_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
