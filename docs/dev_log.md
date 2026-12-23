# DermHiera development log

Every configuration tried during model development, so the number of attempts can be reported.
All development runs: fold 0, inner-validation split only (test fold never used), 12 epochs.
Baselines received 3-4 learning-rate configurations each (equal-budget rule in the proposal).

| Round | Date | Configs | What | Outcome (inner-val macro-F1) |
|---|---|---|---|---|
| 0 | 2026-12-15 | 4 | DermHiera (ConvNeXt-T, all modules) LR search 5e-5 / 1.5e-4 / 4.5e-4 / 1.35e-3 | best 0.663 @ 4.5e-4 (ConvNeXt-T baseline 0.683, old split) |
| 1 | 2026-12-17 | 10 | Ablation A1-A8, D1, D2 on ConvNeXt-T (new split) | bare 0.672, +HLA 0.684, +CA-SupCon 0.654, full 0.668; D2 crashed (fp16 bug, fixed) |
| 2 | 2026-12-18 | 7 | Swin-T backbone, CA-SupCon dropped: bare / +HLA / +HLA+AMFF / +HLA+THH / +HLA+AMFF+THH, plain Swin-T reference rerun, D2 rerun | ref Swin-T 0.669; bare 0.652, +HLA 0.679, +HLA+AMFF 0.675, +HLA+THH 0.652, +HLA+AMFF+THH 0.645; D2 (ConvNeXt, plain SupCon) 0.642. Gaps within single-run noise (same Swin-T config gave 0.692 in tuning) |
| 3 | 2026-12-19 | 6 | Seed repeats (repeat 1, 2) of +HLA, +HLA+AMFF and the Swin-T reference, same settings | mean of 3 seeds: ref Swin-T 0.679±0.015, +HLA 0.674±0.007, +HLA+AMFF 0.680±0.006. No variant beats plain Swin-T |
| 4 | 2026-12-20 | 3 (x3 seeds) | Fix: keep the backbone's native path (pretrained final norm + global pool) concatenated with the multi-scale branch. N1 native+HLA+AMFF, N2 N1+attention pooling, N3 native+HLA (single scale) | 3-seed means: N1 0.681±0.008, N2 0.681±0.012, N3 0.685±0.008 vs ref Swin-T 0.679±0.015. N3 best but +0.006 is within noise; N3 chosen as candidate |
| 5 | 2026-12-20 | 2 | LR search for N3 at 5e-5 and 4.5e-4 (1.5e-4 = round 4), same grid as baselines | 5e-5 0.604, 1.5e-4 0.685 (round 4, seed 0), 4.5e-4 0.659 -> lr 1.5e-4 (interior, no extra step). Final model frozen: Swin-T + native path + top-down HLA |
| final | 2026-12-21 | - | 3x5 repeated CV (test folds), DermHiera-final vs Swin-T | macro-F1 0.7129±0.0088 vs 0.7133±0.0070; NB corrected t p=0.93; bootstrap CI [-0.001, 0.012] includes 0. Tie. DermHiera beats the other 8 baselines (bootstrap CI excludes 0 for all) |
| 6 | 2026-12-21 | 2 (x3 seeds) | Attention-guided zoom on DermHiera-final: Z1 zoom (+0.5 per-view CE), Z2 zoom without per-view CE | Z1 0.692±0.009, Z2 0.684±0.012 (N3 0.685, ref Swin-T 0.679). XAI then showed the HLA map is image-independent (corner/edge pattern from 7x7 conv on a 7x7 map) and worse than random on deletion/insertion, so the zoom crop was not lesion-driven |
| 7 | 2026-12-22 | 3 (x3 seeds) | Fix the zoom source: C1 CAM-guided zoom (exact CAM of the native linear head), C2 content-based HLA (per-location 1x1 MLP) + CAM zoom, H1 content-based HLA + HLA zoom | 3-seed means: C1 0.694±0.009, C2 0.687±0.012, H1 0.686±0.017 (N3 0.685, ref Swin-T 0.679). C1 chosen; LR kept at 1.5e-4 (same backbone/recipe as N3, no new LR search) |
| final-2 | 2026-12-22 | - | 3x5 repeated CV of DermHiera + CAM-guided zoom (C1) vs Swin-T | macro-F1 0.7150±0.0071 vs Swin-T 0.7133±0.0070 (+0.0017), NB p=0.67, bootstrap CI [-0.003, 0.010] includes 0; vs DermHiera-final p=0.54. Tie; 2x compute (65 vs 34 min/run) |
