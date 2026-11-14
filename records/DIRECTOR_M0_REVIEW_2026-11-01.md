# DIRECTOR REVIEW — M0 contact-drift library — 2026-11-01
Verified on disk: report c7072cfc…c215, provenance 8e838775…9616, library.npz 5fab6074…7b70b. Initial run HARD_STOP
(`NameError: common` after the library was written; `provenance_initial_HARD_STOP.json` kept); recovery `14b_m0_recover.py`
(7a661cf1…f400) reused the library without regeneration. Accepted.

## Findings
- Library: 4000 responses, median 99.96 % of energy on on-current channels.
- Additivity: 250 comparisons, median relative error 0.005, max 0.055 → a homogeneous-background contact response can be added to object data.
- Offset null: objects only median R² 0.18, p95 0.59; real P4 0.974 is above all 600 sim samples → P4 carries a protocol-structured
  perturbation that sim objects do not produce; contact drift reproduces it (augmented max 0.974). Consistent with, not proof of, contact drift.
- Amplitude: the M0 spec was internally inconsistent (Director error): s was calibrated on exact FEM recomputation, while the stored
  library is at Δz unscaled; s·D is 40 % below target because the response is concave in Δz.

## Decision
**Option B (physical).** Training library = U(z0 + s·Δz) − U(z0) for all 4000 entries, s fixed from M0, no new bisection (M0b, CPU, ~40 min).
Disclosure: the amplitude range is calibrated on dev phantoms P1–P4; dev results with this augmentation are developmental; the sealed set is confirmatory.
