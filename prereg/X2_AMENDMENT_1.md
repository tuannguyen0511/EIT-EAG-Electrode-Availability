# X2 AMENDMENT 1 (revised) — 2026-11-13
Author: Director. `X2_PREREG_V1.md` stays the reference; this amendment records what changed.

## 1. Accepted correction (D-23)
Label-layout bug: MATLAB v7.3 `gt64/gt256` read with h5py are transposed relative to MATLAB (simulation-only proof: T6 exact 200/200 at
64 and 256, identity 0/200). Networks were trained in a transposed label frame. Fix = `prediction.T` after inference, before scoring on real
data. Simulation scores, G2, P-X1 and P-X3 are unaffected.

## 2. Seeds (Tuan decision, 2026-11-13)
Single seed 42 only, for X2 and for all later work (Rule 14). Seeds 43/44 are not run. X2 remains single-seed; seed variance is not estimated
and is stated as a limitation.

## 3. Final X2 evaluation (seed 42, B16 and CA16)
T6 applied to every network prediction. Calibration of real inputs = per-channel rescale-to-sim-moments (leave-one-case-out per dataset,
ddof 0, clip ±8), Tuan's standard preprocessing. The X2 R1-global results (corrected with T6) remain on file as the preregistered reference.
Tests and statistics as `X2_PREREG_V1.md` §3 on seed 42.
