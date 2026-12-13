# 2-bit training at a fixed optimizer-state budget

CS182 project code. Every method here trains a byte-level transformer from scratch with **2-bit deployed weights**.
The question is how validation bits per byte (bpb) depends on how much state each weight carries during training,
counting the weight, any stored residual and any optimizer moments, in bits per weight (b/w).

The methods compared:

- **SR and RR (ours).** A normalized gradient step that keeps a B-bit sub-grid residual. The residual is rounded to
  the 2-bit grid either by stochastic rounding (SR) or by rotation rounding (RR), which uses the threshold
  frac(u0 + tφ). See `srq_ext.py`, with the derivation in `docs/rotation_rounding.tex`.
- **GPEF (ours).** Learned group codebooks with error feedback (`team_ext.py`), plus larger groups for 2.25-3 b/w
  (`team_grp.py`).
- **Baselines.** Muon and Adam in full precision, with QAT, and with SR-quantized moments, plus AdamW STE.

All results are on byte-level WikiText-103, validation split only.

## Results (val bpb, lower is better)

Each cell is the mean over the seeds other than seed 0 at the learning rate that scored best for seed 0 (seed 0 only
selects). Non-selection seeds: 4-6 at 10.6M, 3-7 at 49.2M, 2 at 99.1M (exact counts in `figures/paper_figs.py` output).
These are the numbers in the final report.

| state b/w | method | 10.6M | 49.2M | 99.1M |
|---|---|---|---|---|
| 2 | SR / RR | 2.388 / **2.337** | 2.093 / **1.966** | 1.956 / **1.858** |
| 2.25 | GPEF, groups of 256 | **2.219** | **1.896** | |
| 4 | SR / RR | 2.035 / 1.957 | 1.687 / 1.674 | |
| 4 | GPEF | **1.887** | **1.478** | **1.326** |
| 8 | SR / RR | **1.638** / 1.641 | 1.260 / **1.242** | 1.159 / **1.141** |
| 8 | GPEF, 4-bit residual | 1.761 | 1.589 | |
| 4.06 / 6.12 | Muon+SR / Adam+SR (2-bit moments) | 2.556 / 2.556 | 2.240 / 2.284 | |
| 64 | Muon (FP) | 1.458 | 1.130 | 1.053 |
| 66 / 98 | Muon QAT / Adam QAT | 1.529 / 1.961 | 1.171 / 1.188 | |
| 50.25 / 102 | 8-bit Adam QAT / AdamW STE | 1.557 / 1.595 | 1.185 / 1.215 | |

- With no state beyond the 2-bit weights, RR beats SR by 0.051-0.127 bpb at every size.
- GPEF is best at 2.25-4 b/w; Table 2 of the report attributes the gain mainly to its learned codebooks.
- At 8 b/w and 49.2M, RR is 0.071 bpb behind Muon QAT with about 8x less state.
- At 99.1M every selected learning rate sits at the edge of a two-point grid.

![quality vs state bits/weight, 49.2M](figures/fig1_frontier.png)
![scaling](figures/fig3_scale.png)

## Reproducing the report's figures and tables

The run records in `results/` are committed, so every figure and table rebuilds on a CPU in about a minute,
**without retraining**. Run from the repo root:

```bash
pip install matplotlib numpy
python figures/paper_figs.py      # Fig. 1-3 -> figures/fig{1,2,3}_*.pdf/.png
python figures/paper_tables.py    # Tables 2, 4, 5 -> figures/{controls,lr,ablation}_table.tex
```

| report item | script | inputs / output |
|---|---|---|
| Fig. 1, quality vs state b/w (49.2M) | `figures/paper_figs.py` | `results/campaign_50M.jsonl`, `v2_50M.jsonl` |
| Fig. 2, training curves at matched state (49.2M) | `figures/paper_figs.py` | same |
| Fig. 3, three model sizes | `figures/paper_figs.py` | `results/campaign_{10M,50M,100M}.jsonl`, `10M.jsonl`, `v2_*.jsonl` |
| Table 2, GPEF update rule vs learned codebooks (10.6M) | `figures/paper_tables.py` | `results/campaign_10M.jsonl`, `10M.jsonl`, `v2_10M.jsonl` |
| Tables 1 and 3, presets and settings | in the report; values in `qtrain.py` presets and each method's code | |
| Table 4, learning-rate grids | `figures/paper_tables.py` | as Fig. 3 |
| Table 5, GPEF ablations (10.6M) | `figures/paper_tables.py` | as Table 2 |
| Table 6 and the Appendix D phase sentence, rounding-error replay | `campaigns/r1b_replay.py`, `campaigns/r1b_phase.py`; see `docs/ROUNDING_REPLAY.md` | `results/r1b_replay.json`, `r1b_phase.json` |
| Tables 7 and 8, packed 2-bit training: quality check and speed/memory (Appendix E) | `pack_rr.py`, `campaigns/runtime_final.py`; see `docs/RUNTIME_RESULTS.md` | `results/runtime_final.jsonl` |
| Sec. 7, GPEF indices rounded by RR/SR and on a frozen grid | `team_rot.py`, `team_gpx.py`; `campaigns/campaign_rot.py`, `campaign_gpx.py` | `results/campaign_10M.jsonl` |
| Sec. 7, revised residual (`gpefx@e4g32_narrow_rot_b0.99`; 1.648 at 10.6M, 1.397 at 49.2M) | `team_gpx.py`; `campaigns/campaign_gpx.py`, `campaign_gpefix_50M.py`; record `docs/RECORD_flip-vs-srqrr-003.md` | `results/campaign_10M.jsonl`, `campaign_50M_gpefix.jsonl` |
| Sec. 7, zero-update diagnostic (index moves per step at lr 0) | `python tests/zero_lr.py .` (CPU, about a minute) | none |
| Review-response runs (extra seeds, grid extensions, controls, 8-bit Adam QAT, 6.3M FP Muon) | `team_rev.py`; `campaigns/campaign_rev.py` | `results/v2_{10M,50M,match}.jsonl` |

**Selection rule**, used by every script:

- For each method and size, the selected learning rate is the one with the lowest **seed-0** val bpb among
  non-diverged runs.
- The reported value is the mean over the other seeds at that learning rate (seed 0 only when it is the sole run).
- Error bars and bands show the min-max over those seeds.
- Records are deduplicated by (method, lr, seed), newer files winning, in both scripts.

**Test split.** All reported numbers and every selection use the validation split. The review-response runs also
scored the test split (`test_*` fields), which no script reads.

## Retraining

- **Software.** Python 3.12, PyTorch 2.9.1 with CUDA 12.8, numpy, and `datasets` for data preparation.
- **Data.** The datasets are public and are not included in the repo. `python prep.py` downloads them and builds
  byte-level WikiText-2 (pilot) and WikiText-103 (all other sizes) in `data/`.
- **Hardware used.** The pilot and 10.6M runs used an RTX 5080 (16 GB), several at a time. The 49.2M and 99.1M runs
  used an L40S, one run per GPU.

One run is a single command:

```bash
python drive.py run --preset 10M --method srq_rot@b2 --lr 0.03 --seed 0 --eval_windows 2000 --out results/runs.jsonl
```

Each campaign is resumable: it skips any `(method, lr, seed)` already in its output. Its learning-rate protocol is in
the script's header. To start a campaign fresh, move its output file aside first.

| size (preset) | command(s), in order | writes (`results/`) | runs | GPU-h |
|---|---|---|---|---|
| 2.65M pilot and 10.6M | `campaigns/campaign.py`, `campaign_10M_v2.py`, `campaign_rot.py`, `campaign_team.py`, `campaign_hi.py`, `campaign_gsz.py`, `campaign_gpx.py`, `campaign_gpf.py` | `campaign_pilot.jsonl`, `campaign_10M.jsonl` | 476 | 65 |
| 10.6M Muon QAT | `campaigns/ladder.py` | `10M.jsonl` | 13 | 7 |
| 49.2M (`50M`) | `campaigns/campaign_50M.py GPU_A GPU_B` | `campaign_50M.jsonl` | 57 | 92 |
| 99.1M (`100M`) | `campaigns/campaign_100M.py GPU_A GPU_B` | `campaign_100M.jsonl` | 18 | 79 |

- **Run time.** A 10.6M run takes under 0.6 h. A 49.2M run takes 1.2-2.5 h on an L40S, and a 99.1M run 4.2-5.2 h.
- **Pruned methods.** The 10.6M result files also hold exploratory methods (Flip, GPEF variants) whose code has
  been pruned from this repo. The figure scripts select only the methods in the report.

## Layout

| path | contents |
|---|---|
| `qtrain.py` | Training harness: the model, data loading and the baseline optimizers. It also contains the teammate's Flip optimizer, which is not in the report. |
| `drive.py` | Runs one (method, lr, seed) and appends a val-only JSON record. |
| `prep.py` | Downloads and builds the datasets. |
| `srq_ext.py` | SR and RR: `srq_sr@bB`, `srq_rot@bB`. |
| `team_ext.py`, `team_grp.py` | GPEF (`gpef@eE`, `gpef@e0gG`), Adam+SR (`adam_sr@mB`) and AdamW STE. |
| `team_gpf.py` | GPEF ablation variants used in the appendix: clip, FP8/FP4 residual, momentum. |
| `team_rev.py` | Review-response methods: Table 2 controls (`adam_cb`, `muon_cb`, `adam_rr`, `muon_rr`), gradient-clip variants, 8-bit Adam QAT, and the 6.3M `match49` preset. |
| `pack_rr.py`, `pack_*kernels.py` | Packed 2-bit training with real storage (Triton kernels) for Appendix E. |
| `campaigns/` | The executed sweep scripts. |
| `results/` | Run records, one JSON object per run. Each has `val_bpb`, `state_bits`, `curve` (train loss every 100 steps) and the full config. |
| `figures/` | Report figures and tables, and the scripts that build them. |
| `tests/` | CPU checks for the extensions: on-grid codes, unbiasedness, and equivalence to the reference implementation. |
| `docs/` | Rotation-rounding derivation, and experiment records with design, results and limits for each campaign. |

## Measured runtime and memory

Packed 2-bit kernels (real storage, not simulated) and their L40S speed and memory grid: `docs/RUNTIME_RESULTS.md`.

## Rounding-error replay

The RR vs SR replay on real training updates behind the report's Appendix D: `docs/ROUNDING_REPLAY.md`.
