# Reuse-first generator recovery — 2026-12-19

Data: nba_results_01.txt, 24337 bits; Git blob f4f8b1ad7a58089ff89dea86155bfdd900cd39c7. The file is already repeatedly explored; none of these real-data results constitute a new independent confirmation.

## Prior art
- Herbster & Warmuth, Tracking the Best Expert: https://www.sciencedirect.com/science/article/pii/B9781558603776500438
- CTS (2012): https://arxiv.org/abs/1111.3182
- PTW (2013), piecewise stationary sources: https://arxiv.org/abs/1211.0587
- SkipCTS (2014), skip contexts: https://github.com/mgbellemare/SkipCTS
- BCT changepoint segmentation (2022): https://arxiv.org/abs/2203.04341 ; ready R package https://github.com/cran/BCT
- Active PTW (bandit-specific): https://github.com/google-deepmind/active_ptw

## Results
1. [Fixed-share switching](switching_generator_report.json), 698 experts, 6 switch rates. Real 50.8729%, frequency baseline 50.9801%; synthetic switching 83.30% average (noise ceiling 85%).
2. [Periodic recovery](periodic_generator_recovery_report.json), 129 schedules, 182 rules. Synthetic exact interval 400, 3 modes recovered, test 85%; actual test 50.6368%, equal to baseline. Berlekamp–Massey complexity ~ half the training sequence; no short linear rule found.
3. CTS predictive-only excerpt copied from upstream Python model.py and fastmath.py, with sampling and documentation omitted. Ran locally with identical input blob verified, original predictive equations preserved. All 23313 scored bits: depth 0 50.9801% / logloss .69300052; depth 2 50.8729% / .69302870; depth 4 50.8300% / .69302970; depth 8 50.8729% / .69302970; depth 12 50.8557% / .69303043; depth 16 50.8600% / .69303041. All depths on final 4868 bits 50.6368%. Synthetic switching depth 16 64.6593%, IID depth 16 50.6560%.
4. [Upstream runner](benchmark_upstream_cts.py) downloads the original files from pinned commit ff142fa87bc16b1e2e381cf4f9e4959e754b9028 and verifies their Git blob hashes. Runner with network download was not executed in this session; local predictive excerpt was executed. BCT/SkipCTS full/Active PTW not run.

## Decision
Do not continue brute-force search on the same file. Next: use ready BCT segmentation on new or held-out sequence and compare with fixed-frequency and no-changepoint model. Test changes in transition rules rather than just mean. If source is NBA match outcomes or a derived bit, recover original chronological events and covariates (not a software PRNG assumption). Freeze models before new data. Switching that preserves the observable distribution is not identifiable from bits alone. No claimed profitable or reliable forecasting edge.
