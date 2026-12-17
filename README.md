# Exact Classical Vacuum Positivity, Site-Reflection Positivity Classification, Link-Reflection Rigidity, and the $d_c = 4$ No-Go Transition for Six-Link Improved Lattice Gauge Actions

Companion MIT-licensed four-layer verification repository for the manuscript by **Lluis Eriksson** (`editor@airr.science`).

## Repository Layout

- `paper/main.tex` -- Full LaTeX source of the manuscript.
- `lean/` -- **Layer 1 (Pure-`Init` Lean 4.36.0):** 36 audited public theorems across `ImprovedRP/EdgeSOS.lean` (11), `ImprovedRP/LoopGeometry.lean` (5), `ImprovedRP/DispersionAndSpectrum.lean` (8), and `ImprovedRP/FactorialBreakdown.lean` (12), with `lean-toolchain`, `lakefile.toml`, `ImprovedRP.lean`, and `AuditAxioms.lean` (`0` Mathlib, `0 sorry`, `0 Classical.choice`, `0 native_decide`, `0 grind`).
- `src/verify_exact_q.py` -- **Layer 2 (Zero-Float Symbolic/Rational Verification):** Passes AST audit `AST=(0, 0, 0)` and produces/checks `certs/exact_q_cert.json` (with embedded `source_script_sha256`).
- `src/verify_intervals.py` -- **Layer 3 (Dual Interval Arithmetic):** Independently encloses all 21 4D tree-level ghost-pole quantities and the exact 3-index 1-square U(1) Bessel ratios in both 256-bit Arb (`python-flint`) and 85-digit `mpmath.iv`, producing/checking `certs/interval_cert.json`.
- `tests/test_improved_rp.py` -- **Layer 4 (Nonlinear Lattice Test Suite):** 8 nonlinear and combinatorial tests (`pytest -v -W error`), including 4D/3D random SU(N) edge-SOS, Z_2-involution crystals and staggered $x=5/48$ zero-action family, 2D strip transfer operators, center-parity and 7-link SU(3) baryon contractions, 6-group central Weingarten reconstruction, exact 20-vertex/24-edge 540-cover DFS and 12-edge Weingarten contractions, certificate provenance/schema concordance, and independent 5-angle periodic trapezoidal quadrature.
- `certs/` -- Archived machine-readable certificates (`lean_axioms_audit.txt`, `exact_q_cert.json`, `interval_cert.json`, `verification_transcript.txt`).
- `MANIFEST.sha256` -- SHA-256 integrity manifest covering all source files and archived certificates.

## Reproducing All Four Layers Locally

```bash
# Layer 1 (Lean 4.36.0 pure-Init)
(cd lean && lake build --wfail && lake env lean AuditAxioms.lean | diff -u ../certs/lean_axioms_audit.txt -)

# Layer 2 (Exact-Q symbolic, AST=(0,0,0))
python src/verify_exact_q.py --check

# Layer 3 (Dual Arb256 + mpmath.iv85 intervals)
python src/verify_intervals.py --check

# Layer 4 (Nonlinear lattice pytest suite)
pytest -v -W error tests/test_improved_rp.py

# Integrity manifest
sha256sum -c MANIFEST.sha256
```
