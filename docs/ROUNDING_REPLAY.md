# Rounding-error replay (report Appendix D)

Tests whether rotation rounding's errors cancel on real training updates, where the fixed-update bound of Eq. (8)
does not hold. Both scripts use 10.6M, lr 0.03, seed 0, and 4096 random entries of two middle-layer matrices.

- `campaigns/r1b_replay.py` trains SR (`srq_sr@b0`) and RR (`srq_rot@b0`), records every step's target increment and
  rounded code for those entries, and writes `results/r1b_replay.json` (Table 6: closed- and open-loop error variance
  against an ideal accumulator) plus the raw recordings `results/r1b/*.pt` (~400 MB, not committed; rerun to regenerate).
- `campaigns/r1b_phase.py` (CPU only, reads `results/r1b/*.pt`) restarts the replay every 50 or 200 steps so the
  +-1.5 clip does not saturate the error, in the early (100-1000), middle (1000-5600) and decay (5600-8000) phases,
  and measures step-to-step update correlation. Output `results/r1b_phase.json`.

Result (Appendix D's last sentence): RR's error variance is 6-12% below SR's in every phase, with no growth during the
learning-rate decay. Real updates are anti-correlated step to step (lag-1 correlation -0.30 to -0.47, ~0 at lag 10)
and their size varies by about 100% (CV of |d| ~1), far from the constant update Eq. (8) assumes.
