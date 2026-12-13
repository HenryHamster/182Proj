# Measured runtime and memory of packed 2-bit training

The paper's quantization is simulated in FP32. This records real 2-bit storage: codes packed 4 per byte, Triton
matmuls that decode tile by tile, and fused update kernels. Hardware: one NVIDIA L40S (IconLab), Dec 8-9 2026.

## Code
- `pack_kernels.py`: Triton kernels for packed RR/SR (matmuls, fused update, `lean_weight`).
- `pack_gpef_kernels.py`: Triton kernels for packed GPEF (codebook-gather matmuls, one fused update pass).
- `pack_rr.py`: packed model, Adam QAT baselines with real storage, modes `check` (vs the simulated harness),
  `speed` (time and memory grid) and `train` (full run with the harness protocol).
- `test_pack_kernels.py`, `test_pack_gpef.py`: kernel tests against the torch reference (both print ALL OK).
- `campaigns/runtime_final.py`: the campaign that produced `results/runtime_final.jsonl` (414 records).

## Methods
| Name | What it is | Paper method |
|---|---|---|
| packed_rr_tri / packed_sr_tri | 2-bit codes, RR / SR rounding | srq_rot@b0 / srq_sr@b0 |
| pgpef_tri@e0g256, @e0g32, @e4g32 | GPEF: 2-bit codes + per-group codebook (+ 4-bit residual) | gpef@e0g256, gpef@e0, gpef@e4 |
| adam_qat_lean | Adam QAT: FP32 shadow + FP32 moments (12 B/weight) | adam_qat |
| adam8_qat_bnb | FP32 shadow + bitsandbytes 8-bit Adam (~6 B/weight) | adam8_qat |
| fp_muon | full-precision Muon | fp_muon |

## Checks (phase A and D)
- Kernel tests: ALL OK. Packed GPEF in torch matches the harness exactly for 300 steps; checkpointed packed RR
  matches exactly for 100 steps. Triton versions drift chaotically (different random draws / float order) with
  similar loss.
- Full 10.6M training with the Triton kernels (8000 steps, seed 1, lr .03), val BPB vs the paper's seeds != 0:
  RR 2.341 (paper 2.329-2.342), GPEF g256 2.211 (2.206-2.232), GPEF e4 1.764 (1.748-1.775),
  GPEF g32 1.893 (1.881-1.891), SR 2.417 (2.386-2.391, not yet explained). About 20 ms/step, ~160 s per run.

## Why peak memory looks similar at large batch
State is O(parameters); activations are O(batch x context x width x layers). At 100M (context 512) each sequence
costs ~190 MB of activations, so Adam QAT's extra ~1.1 GB of state equals ~6 sequences. With per-block
activation checkpointing a sequence costs ~38 MB and the crossover moves to ~30 sequences.
Model weights at 100M: packed codes 25 MB, bf16 198 MB, fp32 396 MB.

## Caveats
- ms/step: median of 60 steps; phase B is 2 reps (second in reversed order), phase C 1 rep. Packed RR at 100M
  batch 1 was noisy (22 and 29 ms).
- Peak MB is the allocator peak after warm-up (cache emptied at step 1). Every process also holds ~560 MB of
  CUDA context; `process_total_MB` in the jsonl includes it.
- `adam_qat_fast` rows (torch fused Adam) were timed with a bug: the step counter never advanced, so its update
  was wrong. Fixed in `pack_rr.py`; after the fix a 300-step check is within 0.02 loss of the harness Adam QAT
  (code mismatch 3%, like 8-bit Adam). Its per-step cost is unaffected; it is left out of the tables.

## Results (median ms/step and allocator peak MB; state in bytes per quantized weight)

### Plain training, 10M

| Method | State B/weight | b1 ms | b4 ms | b16 ms | b64 ms | b1 peak MB | b4 peak MB | b16 peak MB | b64 peak MB |
|---|---|---|---|---|---|---|---|---|---|
| packed_rr_tri | 0.25 | 8.7 | 10.8 | 13.6 | 16.7 | 29 | 97 | 357 | 1400 |
| packed_sr_tri | 0.25 | 9.6 | 12.5 | 13.8 | 16.7 | 29 | 97 | 357 | 1400 |
| pgpef_tri@e0g256 | 0.28 | 7.9 | 12.1 | 12.5 | 16.7 | 30 | 101 | 359 | 1400 |
| pgpef_tri@e0g32 | 0.50 | 8.4 | 12.2 | 10.2 | 16.8 | 32 | 103 | 362 | 1402 |
| pgpef_tri@e4g32 | 1.00 | 10.5 | 12.6 | 9.4 | 17.0 | 37 | 109 | 367 | 1407 |
| adam_qat_lean | 12.24 | 12.1 | 14.9 | 14.9 | 18.1 | 161 | 235 | 491 | 1531 |
| adam8_qat_bnb | 6.13 | 12.3 | 15.1 | 13.7 | 19.9 | 91 | 158 | 418 | 1462 |
| fp_muon | 12.72 | 19.2 | 17.6 | 19.4 | 21.3 | 183 | 247 | 512 | 1547 |

### Plain training, 50M

| Method | State B/weight | b1 ms | b4 ms | b16 ms | b64 ms | b1 peak MB | b4 peak MB | b16 peak MB | b64 peak MB |
|---|---|---|---|---|---|---|---|---|---|
| packed_rr_tri | 0.26 | 16.4 | 16.1 | 27.7 | 129.7 | 145 | 494 | 1903 | 7538 |
| packed_sr_tri | 0.26 | 15.5 | 14.7 | 27.6 | 129.8 | 142 | 494 | 1903 | 7538 |
| pgpef_tri@e0g256 | 0.29 | 15.8 | 19.4 | 27.4 | 129.3 | 152 | 495 | 1904 | 7539 |
| pgpef_tri@e0g32 | 0.51 | 12.2 | 15.3 | 27.6 | 129.3 | 162 | 505 | 1915 | 7550 |
| pgpef_tri@e4g32 | 1.01 | 12.4 | 16.2 | 28.0 | 130.2 | 185 | 529 | 1938 | 7573 |
| adam_qat_lean | 12.00 | 17.1 | 17.6 | 31.9 | 135.8 | 730 | 1080 | 2484 | 8118 |
| adam8_qat_bnb | 6.40 | 21.7 | 21.3 | 32.4 | 134.3 | 444 | 785 | 2191 | 7822 |
| fp_muon | 12.04 | 31.6 | 31.3 | 41.7 | 146.0 | 789 | 1141 | 2549 | 8184 |

### Plain training, 100M

| Method | State B/weight | b1 ms | b4 ms | b16 ms | b64 ms | b1 peak MB | b4 peak MB | b16 peak MB | b64 peak MB |
|---|---|---|---|---|---|---|---|---|---|
| packed_rr_tri | 0.26 | 25.2 | 23.4 | 49.0 | 225.2 | 238 | 822 | 3158 | 12517 |
| packed_sr_tri | 0.26 | 22.9 | 21.2 | 48.9 | 225.5 | 238 | 822 | 3158 | 12517 |
| pgpef_tri@e0g256 | 0.29 | 17.0 | 17.4 | 48.5 | 225.6 | 242 | 827 | 3161 | 12520 |
| pgpef_tri@e0g32 | 0.51 | 16.5 | 17.4 | 48.4 | 225.3 | 263 | 847 | 3182 | 12540 |
| pgpef_tri@e4g32 | 1.21 | 16.4 | 17.0 | 49.7 | 227.1 | 331 | 913 | 3249 | 12608 |
| adam_qat_lean | 12.02 | 24.9 | 25.0 | 57.9 | 237.3 | 1410 | 1982 | 4314 | 13675 |
| adam8_qat_bnb | 6.26 | 31.7 | 27.7 | 56.0 | 234.0 | 818 | 1395 | 3730 | 13081 |
| fp_muon | 12.01 | 43.8 | 45.9 | 78.4 | 259.5 | 1564 | 2132 | 4474 | 13835 |

### With per-block activation checkpointing, 10M

| Method | State B/weight | b1 ms | b16 ms | b64 ms | b1 peak MB | b16 peak MB | b64 peak MB |
|---|---|---|---|---|---|---|---|
| packed_rr_tri | 0.25 | 16.6 | 17.9 | 21.4 | 14 | 117 | 436 |
| packed_sr_tri | 0.25 | 17.4 | 20.4 | 22.1 | 14 | 117 | 436 |
| pgpef_tri@e0g256 | 0.28 | 17.3 | 19.2 | 24.4 | 15 | 118 | 437 |
| pgpef_tri@e0g32 | 0.50 | 19.8 | 19.0 | 23.4 | 17 | 120 | 439 |
| pgpef_tri@e4g32 | 1.00 | 19.5 | 19.9 | 23.3 | 22 | 125 | 444 |
| adam_qat_lean | 12.24 | 21.5 | 20.0 | 23.0 | 146 | 252 | 568 |
| adam8_qat_bnb | 6.13 | 21.9 | 23.0 | 23.2 | 76 | 178 | 499 |

### With per-block activation checkpointing, 50M

| Method | State B/weight | b1 ms | b16 ms | b64 ms | b1 peak MB | b16 peak MB | b64 peak MB |
|---|---|---|---|---|---|---|---|
| packed_rr_tri | 0.25 | 30.1 | 36.5 | 165.8 | 51 | 459 | 1762 |
| packed_sr_tri | 0.25 | 37.7 | 37.7 | 165.8 | 51 | 459 | 1762 |
| pgpef_tri@e0g256 | 0.28 | 36.3 | 35.8 | 166.2 | 53 | 460 | 1763 |
| pgpef_tri@e0g32 | 0.50 | 30.3 | 36.1 | 165.9 | 63 | 471 | 1774 |
| pgpef_tri@e4g32 | 1.00 | 29.5 | 37.0 | 167.3 | 87 | 494 | 1797 |
| adam_qat_lean | 12.02 | 30.1 | 41.5 | 174.1 | 631 | 1040 | 2342 |
| adam8_qat_bnb | 6.50 | 37.9 | 46.0 | 174.1 | 351 | 745 | 2045 |

### With per-block activation checkpointing, 100M

| Method | State B/weight | b1 ms | b16 ms | b64 ms | b1 peak MB | b16 peak MB | b64 peak MB |
|---|---|---|---|---|---|---|---|
| packed_rr_tri | 0.26 | 44.5 | 64.4 | 289.7 | 80 | 656 | 2507 |
| packed_sr_tri | 0.26 | 42.2 | 64.4 | 290.2 | 80 | 656 | 2507 |
| pgpef_tri@e0g256 | 0.29 | 41.6 | 64.3 | 291.2 | 82 | 658 | 2509 |
| pgpef_tri@e0g32 | 0.51 | 39.7 | 64.4 | 290.4 | 103 | 679 | 2530 |
| pgpef_tri@e4g32 | 1.20 | 39.5 | 65.1 | 292.6 | 170 | 747 | 2596 |
| adam_qat_lean | 12.02 | 45.5 | 75.1 | 304.8 | 1238 | 1810 | 3658 |
| adam8_qat_bnb | 6.18 | 54.8 | 75.1 | 303.6 | 649 | 1222 | 3071 |
