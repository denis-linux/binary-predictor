# Exact binary generator cryptanalysis — 2026-12-19

Input: nba_results_01.txt, 24,337 bits, verified Git blob f4f8b1ad7a58089ff89dea86155bfdd900cd39c7. Ran system libz3 via Python ctypes, plus exact GF(2) elimination. Models output the most significant bit after each update.

## Results
- Xorshift32 (13,17,5): synthetic seed 12345 recovered, 1984/1984 continuation; actual first 36 bits inconsistent.
- LCG16 (25173,13849): synthetic seed 12345 recovered, 1984/1984 continuation; actual unsat.
- Unknown LCG8 multiplier, increment, seed: synthetic fit 64/64 but continuation 1968/1984 (ambiguous parameters); actual unsat. Unknown LCG12 and two fixed LCG32 variants timed out, not excluded.
- SAT synthesis of arbitrary truth table on k distinct lags among last 16: synthetic XOR(3,7,11) recovered exactly, 1520/1520 continuation; actual prefix 512 constraints unsat for k=2,3,4,5.
- All 20 nonoverlapping 5% blocks independently inconsistent with fixed Xorshift32 (33–37 bits) and fixed LCG16 (14–22 bits, enumerated all 65536 seeds). This does not exclude other rules or within-block switches.
- Exact context conflicts: all deterministic time-invariant functions of last 1..29 bits excluded on full dataset (29 bits: 2 contradictory observations); 30 bits: no observed conflicting context, but all 24307 contexts unique, so lookup is memorization, not predictive evidence.

Synthetic streams are PRNG outputs, not ciphertext. Real input provenance not established beyond filename; exact recovery assumes a compatible deterministic model. Further work: expand model families only with plausible source constraints; FCSR not tested. No source key recovered. Dataset previously explored.
