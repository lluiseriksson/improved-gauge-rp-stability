"""Layer 2: Exact zero-float symbolic and rational verification (AST=(0,0,0)).

Verifies exact algebraic, combinatorial, spectral, and non-Abelian identities for:
  M4 Paper #19 -- Exact Classical Vacuum Positivity, Site-Reflection Positivity
  Classification, Link-Reflection Rigidity, and the d_c = 4 No-Go Transition for
  Six-Link Improved Lattice Gauge Actions.

Output: certs/exact_q_cert.json
"""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import sys
from fractions import Fraction
from itertools import permutations, product

import sympy as sp


def audit_zero_float_ast(filepath: pathlib.Path) -> tuple[int, int, int]:
    """Verify zero float literals, zero float/complex calls, zero raw '/' divisions."""
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    n_float_lit = 0
    n_float_call = 0
    n_raw_div = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            n_float_lit += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("float", "complex"):
                n_float_call += 1
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            n_raw_div += 1
    return (n_float_lit, n_float_call, n_raw_div)


def distinct_loops_at_origin(base_steps: list[tuple[int, int]], d: int) -> list[list[tuple[int, int]]]:
    seen = set()
    loops = []
    for perm in permutations(range(d)):
        for signs in product((-1, 1), repeat=d):
            mapped = [(perm[mu], sgn * signs[mu]) for mu, sgn in base_steps]
            verts = [tuple(0 for _ in range(d))]
            p = [0] * d
            for mu, sgn in mapped:
                p[mu] += sgn
                verts.append(tuple(p))
            verts = verts[:-1]
            best = None
            for seq in (verts, list(reversed(verts))):
                for sh in range(len(seq)):
                    rot = seq[sh:] + seq[:sh]
                    o = rot[0]
                    rel = tuple(tuple(v[j] - o[j] for j in range(d)) for v in rot)
                    if best is None or rel < best:
                        best = rel
            if best not in seen:
                seen.add(best)
                loops.append(mapped)
    return loops


def temporal_span(steps: list[tuple[int, int]]) -> int:
    cur = 0
    mn = 0
    mx = 0
    for mu, sgn in steps:
        if mu == 0:
            cur += sgn
            if cur < mn:
                mn = cur
            if cur > mx:
                mx = cur
    return mx - mn


def verify_loop_geometry_and_spans() -> dict:
    P01 = [(0, 1), (1, 1), (0, -1), (1, -1)]
    R01 = [(0, 1), (0, 1), (1, 1), (0, -1), (0, -1), (1, -1)]
    PG = [(0, 1), (1, 1), (2, 1), (0, -1), (1, -1), (2, -1)]
    CH = [(1, 1), (0, 1), (1, -1), (2, 1), (0, -1), (2, -1)]

    res = {}
    for d in (3, 4):
        fams = {
            "plaq": distinct_loops_at_origin(P01, d),
            "rect": distinct_loops_at_origin(R01, d),
            "pg": distinct_loops_at_origin(PG, d),
            "chair": distinct_loops_at_origin(CH, d),
        }
        counts = {k: len(v) for k, v in fams.items()}
        max_spans = {k: max(temporal_span(lp) for lp in v) for k, v in fams.items()}
        span2_counts = {k: sum(1 for lp in v if temporal_span(lp) == 2) for k, v in fams.items()}
        assert max_spans["plaq"] == 1
        assert max_spans["pg"] == 1
        assert max_spans["chair"] == 1
        assert max_spans["rect"] == 2
        assert span2_counts["plaq"] == 0
        assert span2_counts["pg"] == 0
        assert span2_counts["chair"] == 0
        assert span2_counts["rect"] == d - 1
        res[f"d{d}"] = {"counts": counts, "max_spans": max_spans, "span2_counts": span2_counts}

    assert res["d3"]["counts"] == {"plaq": 3, "rect": 6, "pg": 4, "chair": 12}
    assert res["d4"]["counts"] == {"plaq": 6, "rect": 12, "pg": 16, "chair": 48}
    return res


def verify_onshell_lw_all_d() -> dict:
    """Verify exact tree-level on-shell O(a^2) dispersion (d=3,4,5) including ALL FOUR loop families
    (S_0, S_1, S_2, S_3) proving c_1 - c_2 - c_3 = -1/12, AND exact non-Abelian SU(2) O(t^6) EOM
    proportionality computed directly from SU(2) Lie-algebra commutators proving c_2 = 0."""
    t = sp.Symbol("t")
    c0, c1, c2, c3 = sp.symbols("c0 c1 c2 c3")
    dim_results = {}

    P01 = [(0, 1), (1, 1), (0, -1), (1, -1)]
    R01 = [(0, 1), (0, 1), (1, 1), (0, -1), (0, -1), (1, -1)]
    PG = [(0, 1), (1, 1), (2, 1), (0, -1), (1, -1), (2, -1)]
    CH = [(1, 1), (0, 1), (1, -1), (2, 1), (0, -1), (2, -1)]

    def exp_poly_4(dot_val: sp.Expr) -> sp.Expr:
        return sum((sp.I * t * dot_val) ** n * sp.Rational(1, sp.factorial(n)) for n in range(5))

    for d in (3, 4, 5):
        kv = [sp.I, sp.Integer(1)] + [sp.Integer(0)] * (d - 2)
        ev = [sp.Integer(0), sp.Integer(0), sp.Integer(1)] + [sp.Integer(0)] * (d - 3)

        def loop_t2_t4(steps_list: list[list[tuple[int, int]]]) -> tuple[sp.Expr, sp.Expr]:
            tot = sp.Integer(0)
            for steps in steps_list:
                pos = [0] * d
                ap, am = sp.Integer(0), sp.Integer(0)
                for mu, sgn in steps:
                    if sgn == 1:
                        epos = tuple(pos)
                        pos[mu] += 1
                    else:
                        pos[mu] -= 1
                        epos = tuple(pos)
                    if ev[mu] != 0:
                        dot = sum(kv[j] * epos[j] for j in range(d))
                        ap += sgn * ev[mu] * exp_poly_4(dot)
                        am += sgn * ev[mu] * exp_poly_4(-dot)
                tot += sp.expand(ap * am)
            poly = sp.Poly(tot, t)
            return poly.nth(2), poly.nth(4)

        q0_2, p4 = loop_t2_t4(distinct_loops_at_origin(P01, d))
        q1_2, r4 = loop_t2_t4(distinct_loops_at_origin(R01, d))
        q2_2, pg4 = loop_t2_t4(distinct_loops_at_origin(PG, d))
        q3_2, ch4 = loop_t2_t4(distinct_loops_at_origin(CH, d))
        assert (q0_2, q1_2, q2_2, q3_2) == (0, 0, 0, 0)
        assert p4 == sp.Rational(-1, 6)
        assert r4 == sp.Rational(-10, 3)
        assert pg4 == sp.Rational(2 * (5 - d), 3)
        assert ch4 == sp.Rational(14 - 4 * d, 3)

        disp_shift = sp.simplify(
            (c0 * p4 + c1 * r4 + c2 * pg4 + c3 * ch4).subs(
                c0, 1 - 8 * c1 - 4 * (d - 2) * c2 - 8 * (d - 2) * c3
            )
        )
        assert sp.simplify(disp_shift - (-2 * (c1 - c2 - c3 + sp.Rational(1, 12)))) == 0

        sol = sp.solve(
            [c0 + 8 * c1 + 4 * (d - 2) * c2 + 8 * (d - 2) * c3 - 1, c0 * p4 + c1 * r4 + c2 * pg4 + c3 * ch4],
            [c0, c1],
        )
        expected_c0_full = sp.Rational(5, 3) - 4 * d * c2 - 8 * (d - 1) * c3
        expected_c1_full = c2 + c3 - sp.Rational(1, 12)
        assert sp.simplify(sol[c0] - expected_c0_full) == 0
        assert sp.simplify(sol[c1] - expected_c1_full) == 0

        expected_c0 = sp.Rational(5, 3) - 8 * (d - 1) * c3
        expected_c1 = c3 - sp.Rational(1, 12)

        x_plus = Fraction(5, 24 * (d - 1))
        x_rp = Fraction(1, 12)
        gap = x_rp - x_plus
        assert gap == Fraction(2 * d - 7, 24 * (d - 1))
        dim_results[f"d{d}"] = {
            "t4_coeffs": {"S0": str(p4), "S1": str(r4), "S2": str(pg4), "S3": str(ch4)},
            "disp_shift_after_norm": str(disp_shift),
            "c0_c2_zero": str(expected_c0),
            "c1_c2_zero": str(expected_c1),
            "x_plus": str(x_plus),
            "x_rp": str(x_rp),
            "gap_x_rp_minus_x_plus": str(gap),
            "compatible": gap <= 0,
        }

    # Exact symbolic non-Abelian SU(2) constant-background O(t^6) check in d=4 proving c_2 = 0!
    # EOM norm is computed DIRECTLY from the SU(2) gauge-field commutators (zero hardcoded norms).
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])
    I2 = sp.eye(2)

    def alg_mat(vec: list[int]) -> sp.Matrix:
        return sp.I * (vec[0] * s1 + vec[1] * s2 + vec[2] * s3)

    def comm(X: sp.Matrix, Y: sp.Matrix) -> sp.Matrix:
        return X * Y - Y * X

    def compute_eom_norm(vecs: list[list[int]]) -> sp.Expr:
        """Compute exact EOM invariant (1/2) sum_nu Tr(J_nu^dag J_nu) where
        J_nu = sum_mu [A_mu, [A_mu, A_nu]] for constant SU(2) connection A_mu = i (vec_mu . sigma)."""
        As = [alg_mat(v) for v in vecs]
        tot = sp.Integer(0)
        for nu in range(4):
            Jnu = sp.zeros(2, 2)
            for mu in range(4):
                Jnu += comm(As[mu], comm(As[mu], As[nu]))
            tot += sp.simplify(-(Jnu * Jnu).trace())
        return sp.Rational(1, 2) * tot

    def exp_su2_poly(vec: list[int]) -> sp.Matrix:
        n2 = sum(v * v for v in vec)
        if n2 == 0:
            return I2
        c_part = (
            1
            - n2 * t**2 * sp.Rational(1, 2)
            + n2**2 * t**4 * sp.Rational(1, 24)
            - n2**3 * t**6 * sp.Rational(1, 720)
        )
        s_part = t - n2 * t**3 * sp.Rational(1, 6) + n2**2 * t**5 * sp.Rational(1, 120)
        V = vec[0] * s1 + vec[1] * s2 + vec[2] * s3
        return c_part * I2 + sp.I * s_part * V

    def mat_mul_trunc_exact(A: sp.Matrix, B: sp.Matrix, max_deg: int = 6) -> sp.Matrix:
        C = A * B
        out = sp.zeros(2, 2)
        for i in range(2):
            for j in range(2):
                poly = sp.Poly(sp.expand(C[i, j]), t)
                expr = sp.Integer(0)
                for (deg,), coeff in poly.terms():
                    if deg <= max_deg:
                        expr += coeff * t**deg
                out[i, j] = expr
        return out

    fams4 = {
        "plaq": distinct_loops_at_origin(P01, 4),
        "rect": distinct_loops_at_origin(R01, 4),
        "pg": distinct_loops_at_origin(PG, 4),
        "chair": distinct_loops_at_origin(CH, 4),
    }

    bgs = [
        ("bg_2d", [[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]]),
        ("bg_3d_iso", [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]),
        ("bg_3d_aniso", [[2, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]),
    ]
    nonab_rows = {}
    for bname, vecs in bgs:
        eom_norm = compute_eom_norm(vecs)
        Us = [exp_su2_poly(v) for v in vecs]
        Uds = [exp_su2_poly([-x for x in v]) for v in vecs]
        row = {}
        for fname, lps in fams4.items():
            tot6 = sp.Integer(0)
            for steps in lps:
                M = I2
                for mu, sgn in steps:
                    M = mat_mul_trunc_exact(M, Us[mu] if sgn == 1 else Uds[mu], 6)
                tr_expr = sp.expand(M[0, 0] + M[1, 1])
                tot6 += -sp.Rational(1, 2) * sp.Poly(tr_expr, t).coeff_monomial(t**6)
            row[fname] = sp.Rational(tot6)
        nonab_rows[bname] = {k: str(v) for k, v in row.items()}
        nonab_rows[bname]["computed_eom_norm"] = str(eom_norm)
        sym6 = sp.Rational(5, 3) * row["plaq"] - sp.Rational(1, 12) * row["rect"]
        assert sym6 == 0, f"Symanzik O(t^6) nonzero: {sym6}"
        ch6 = -sp.Rational(1, 3) * row["plaq"] + sp.Rational(1, 12) * row["chair"]
        assert ch6 == -sp.Rational(1, 24) * eom_norm, f"Chair EOM mismatch: {ch6} vs {-eom_norm}"
        pg6 = sp.Rational(1, 3) * row["plaq"] + sp.Rational(1, 12) * row["pg"]
        nonab_rows[bname]["pg_ratio_to_eom"] = str(sp.Rational(pg6, eom_norm))

    assert nonab_rows["bg_2d"]["computed_eom_norm"] == "32"
    assert nonab_rows["bg_3d_iso"]["computed_eom_norm"] == "192"
    assert nonab_rows["bg_3d_aniso"]["computed_eom_norm"] == "1056"
    assert nonab_rows["bg_2d"]["pg_ratio_to_eom"] == "-1/24"
    assert nonab_rows["bg_3d_iso"]["pg_ratio_to_eom"] == "-1/36"
    assert nonab_rows["bg_3d_aniso"]["pg_ratio_to_eom"] == "-25/792"

    # Exact symbolic verification of the dimension-6 Bianchi cubic sign identity on isotropic SU(2):
    # With F_{mu,nu} = [A_mu, A_nu] and D_mu F_{nu,rho} = [A_mu, F_{nu,rho}] (anti-Hermitian A_mu),
    # O_2 = sum_{mu,nu,rho} Tr((D_mu F_{nu,rho})^2), O_3 = sum_{mu,nu,rho} Tr(D_mu F_{mu,rho} D_nu F_{nu,rho}),
    # and C_3 = sum_{mu,nu,rho} Tr(F_{mu,nu} F_{nu,rho} F_{rho,mu}) satisfy O_2 == 2 O_3 - 4 C_3.
    As_iso = [alg_mat(v) for v in [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]]
    F_iso = [[comm(As_iso[m], As_iso[n]) for n in range(4)] for m in range(4)]
    O2_iso = sp.Integer(0)
    O3_iso = sp.Integer(0)
    C3_iso = sp.Integer(0)
    for m in range(4):
        for n in range(4):
            for r in range(4):
                Dmnr = comm(As_iso[m], F_iso[n][r])
                O2_iso += sp.simplify((Dmnr * Dmnr).trace())
                Dmmr = comm(As_iso[m], F_iso[m][r])
                Dnnr = comm(As_iso[n], F_iso[n][r])
                O3_iso += sp.simplify((Dmmr * Dnnr).trace())
                C3_iso += sp.simplify((F_iso[m][n] * F_iso[n][r] * F_iso[r][m]).trace())
    assert O2_iso == sp.Integer(-384)
    assert O3_iso == sp.Integer(-384)
    assert C3_iso == sp.Integer(-96)
    assert O2_iso == 2 * O3_iso - 4 * C3_iso

    return {
        "dimensions": dim_results,
        "nonabelian_eom_check": nonab_rows,
        "bianchi_dim6_cubic_sign_su2_iso": {
            "O2": str(O2_iso),
            "O3": str(O3_iso),
            "cubic_tr_FFF": str(C3_iso),
            "identity_O2_eq_2O3_minus_4C3": True,
        },
    }


def verify_edge_sos_and_crystals() -> dict:
    """Verify exact symbolic edge-SOS identities for d = 3, 4, 5, exact closed-form evaluation of
    the Z_2-involution pi-flux crystal action formula (explicit 4D lattice construction tested in
    Layer 4), and exact cancellation of the 4D staggered nonlinear zero-action family at x = 5/48."""
    x = sp.Symbol("x")
    sos_res = {}
    for d in (3, 4, 5):
        m = d - 1
        ws = sp.symbols(f"w0:{2*m}")
        c0 = sp.Rational(5, 3) - 8 * m * x
        c1 = x - sp.Rational(1, 12)
        c3 = x
        sum_plaq = sum(w**2 for w in ws)
        sum_rect = sum((ws[2 * k] - ws[2 * k + 1]) ** 2 for k in range(m))
        sum_all_pairs = sum((ws[a] - ws[b]) ** 2 for a in range(2 * m) for b in range(a + 1, 2 * m))
        sum_chair = sum_all_pairs - sum_rect
        s_edge = (
            sp.Rational(1, 8) * c0 * sum_plaq
            + sp.Rational(1, 2) * c1 * sum_rect
            + sp.Rational(1, 2) * c3 * sum_chair
        )
        vs = [ws[2 * k] + ws[2 * k + 1] for k in range(m)]
        s_neg = (
            sp.Rational(1, 8) * sum_plaq
            + sp.Rational(1, 24) * sum(v**2 for v in vs)
            - sp.Rational(1, 2) * x * (sum(vs) ** 2)
        )
        s_pos = (
            sp.Rational(1, 16) * sum_rect
            + sp.Rational(1, 2) * x * sum((vs[j] - vs[k]) ** 2 for j in range(m) for k in range(j + 1, m))
            + sp.Rational(m, 2) * (sp.Rational(5, 24 * m) - x) * sum(v**2 for v in vs)
        )
        assert sp.expand(s_edge - s_neg) == 0
        assert sp.expand(s_edge - s_pos) == 0
        sos_res[f"d{d}"] = {"x_plus": str(Fraction(5, 24 * m)), "sos_neg_verified": True, "sos_pos_verified": True}

    crystals = {}
    for N in (2, 3, 4, 5, 6):
        plaq_cost = Fraction(4, N)
        crystals[f"SU({N})"] = {
            "plaq_cost": str(plaq_cost),
            "site_action_at_5_72": "0",
            "site_action_at_1_12": str(6 * (Fraction(5, 3) - 24 * Fraction(1, 12)) * plaq_cost),
        }
        assert 6 * (Fraction(5, 3) - 24 * Fraction(1, 12)) * plaq_cost == Fraction(-8, N)

    # Exact symbolic verification of the staggered nonlinear zero-action family at x = 5/48 in d = 4
    a0, a1, a2, a3 = sp.symbols("a0 a1 a2 a3")
    av = [a0, a1, a2, a3]
    P01 = [(0, 1), (1, 1), (0, -1), (1, -1)]
    R01 = [(0, 1), (0, 1), (1, 1), (0, -1), (0, -1), (1, -1)]
    CH = [(1, 1), (0, 1), (1, -1), (2, 1), (0, -1), (2, -1)]

    def staggered_angle(steps: list[tuple[int, int]]) -> sp.Expr:
        pos = [0, 0, 0, 0]
        ang = sp.Integer(0)
        for mu, sgn in steps:
            if sgn == 1:
                par = 1 if sum(pos) % 2 == 0 else -1
                ang += par * av[mu]
                pos[mu] += 1
            else:
                pos[mu] -= 1
                par = 1 if sum(pos) % 2 == 0 else -1
                ang -= par * av[mu]
        return sp.expand(ang)

    def canonical_ang(expr: sp.Expr) -> sp.Expr:
        terms = sp.Poly(expr, a0, a1, a2, a3).terms()
        if not terms:
            return sp.Integer(0)
        return expr if terms[0][1] > 0 else -expr

    counts_stag = {}
    for name, base in (("plaq", P01), ("rect", R01), ("chair", CH)):
        bag: dict[sp.Expr, int] = {}
        for steps in distinct_loops_at_origin(base, 4):
            ca = canonical_ang(staggered_angle(steps))
            if ca != 0:
                bag[ca] = bag.get(ca, 0) + 1
        counts_stag[name] = bag

    assert counts_stag["rect"] == {}
    assert set(counts_stag["chair"].keys()) == set(counts_stag["plaq"].keys())
    for k_ang, cnt_p in counts_stag["plaq"].items():
        assert counts_stag["chair"][k_ang] == 8 * cnt_p
    assert sp.Rational(5, 3) - 24 * sp.Rational(5, 48) + 8 * sp.Rational(5, 48) == 0

    return {
        "edge_sos": sos_res,
        "z2_crystals_4d": crystals,
        "staggered_zero_action_4d_x_5_48": {
            "S1_vanishes": True,
            "S3_over_S0_ratio": 8,
            "S_LW_at_5_48": "0",
        },
    }


def verify_hessian_and_pg_spectrum() -> dict:
    """Verify exact 4D perturbative Hessian threshold x_Hess = 5/48 and d-dim M_pg(k) extremal eigenvalues."""
    x = sp.Symbol("x")
    c0 = sp.Rational(5, 3) - 24 * x
    c3 = x

    dvec = [sp.Integer(-2)] * 4
    M = sp.zeros(4, 4)

    def vP(mu: int, nu: int) -> sp.Matrix:
        v = sp.zeros(4, 1)
        v[mu] = -dvec[nu]
        v[nu] = dvec[mu]
        return v

    for mu in range(4):
        for nu in range(mu + 1, 4):
            v = vP(mu, nu)
            M += c0 * (v * v.T)
    for mu in range(4):
        others = [a for a in range(4) if a != mu]
        for i1 in range(3):
            for i2 in range(i1 + 1, 3):
                nu, rho = others[i1], others[i2]
                v1, v2 = vP(mu, nu), vP(mu, rho)
                M += c3 * (4 * (v1 * v1.T + v2 * v2.T) - 4 * (v2 * v1.T + v1 * v2.T))
    eigs_corner = {str(k): int(v) for k, v in M.eigenvals().items()}
    assert sp.simplify(sp.Rational(80, 3) - 256 * x) in M.eigenvals()
    x_hess_4d = sp.solve(sp.Rational(80, 3) - 256 * x, x)[0]
    assert x_hess_4d == sp.Rational(5, 48)

    pg_spec = {}
    for d in (3, 4, 5):
        ds_dim = d - 1
        M0 = 4 * (d - 2) * sp.eye(ds_dim)
        Mpi = -4 * (d - 1) * sp.eye(ds_dim) + 4 * sp.ones(ds_dim, ds_dim)
        e0 = {str(k): int(v) for k, v in M0.eigenvals().items()}
        epi = {str(k): int(v) for k, v in Mpi.eigenvals().items()}
        assert sp.Integer(4 * (d - 2)) in M0.eigenvals()
        assert sp.Integer(-4 * (d - 1)) in Mpi.eigenvals()
        pg_spec[f"d{d}"] = {
            "eigs_k0": e0,
            "eigs_kpi": epi,
            "gaussian_window_c2_over_c0": [str(Fraction(-1, 4 * (d - 2))), str(Fraction(1, 4 * (d - 1)))],
        }

    return {"hessian_4d_corner_eigs": eigs_corner, "x_hess_4d": str(x_hess_4d), "pg_cross_slab_spectrum": pg_spec}


def verify_gauss_law_crossing_and_weingarten() -> dict:
    """Verify exact 4D Gauss-law-invariant crossing-loop bounds, exact 16-loop O(beta^2)
    anti-Hermitian plaquette pairing, exact Gaussian Schur-complement identities (including
    symbolic M_pg(k) alongside sigma_pg(k) and v_pg(k)), and exact triple-plaquette mixed-chair
    rational factors gamma_SO(N) and gamma_Sp(n)."""
    P01 = [(0, 1), (1, 1), (0, -1), (1, -1)]
    PG = [(0, 1), (1, 1), (2, 1), (0, -1), (1, -1), (2, -1)]
    CH = [(1, 1), (0, 1), (1, -1), (2, 1), (0, -1), (2, -1)]

    w_plus = {
        (1, 0, 0, 0, 1): 1, (1, 1, 0, 0, 2): 1, (1, 0, 1, 0, 1): -1, (1, 0, 0, 0, 2): -1,
        (0, 0, 0, 0, 1): 1, (0, 1, 0, 0, 2): 1, (0, 0, 1, 0, 1): -1, (0, 0, 0, 0, 2): -1,
    }
    w_minus = {
        (1, 0, 0, 0, 1): 1, (1, 1, 0, 0, 2): 1, (1, 0, 1, 0, 1): -1, (1, 0, 0, 0, 2): -1,
        (0, 0, 0, 0, 1): -1, (0, 1, 0, 0, 2): -1, (0, 0, 1, 0, 1): 1, (0, 0, 0, 0, 2): 1,
    }

    dot_stats = {}
    for name, base in (("plaq", P01), ("pg", PG), ("chair", CH)):
        fams = distinct_loops_at_origin(base, 4)
        seen = set()
        max_wp, max_wm = 0, 0
        cnt_wp4, cnt_wm_ge3 = 0, 0
        wp4_outside_counts = set()
        for steps in fams:
            for t0 in range(-2, 3):
                for x0 in range(-2, 3):
                    for y0 in range(-2, 3):
                        for z0 in range(-2, 3):
                            pos = [t0, x0, y0, z0]
                            verts = [tuple(pos)]
                            edges = []
                            for mu, sgn in steps:
                                if sgn == 1:
                                    ek = (pos[0], pos[1], pos[2], pos[3], mu)
                                    es = 1
                                else:
                                    nxt = list(pos)
                                    nxt[mu] -= 1
                                    ek = (nxt[0], nxt[1], nxt[2], nxt[3], mu)
                                    es = -1
                                edges.append((ek, es))
                                pos[mu] += sgn
                                verts.append(tuple(pos))
                            verts = verts[:-1]
                            ts = {v[0] for v in verts}
                            if not (0 in ts and 1 in ts):
                                continue
                            if not any(ek in w_plus for ek, _ in edges):
                                continue
                            best = None
                            for seq in (verts, list(reversed(verts))):
                                for sh in range(len(seq)):
                                    rot = tuple(seq[sh:] + seq[:sh])
                                    if best is None or rot < best:
                                        best = rot
                            if best in seen:
                                continue
                            seen.add(best)
                            dp = abs(sum(w_plus.get(ek, 0) * es for ek, es in edges))
                            dm = abs(sum(w_minus.get(ek, 0) * es for ek, es in edges))
                            n_out = sum(1 for ek, _ in edges if ek[4] >= 1 and ek not in w_plus)
                            if dp > max_wp:
                                max_wp = dp
                            if dm > max_wm:
                                max_wm = dm
                            if dp == 4:
                                cnt_wp4 += 1
                                wp4_outside_counts.add(n_out)
                            if dm >= 3:
                                cnt_wm_ge3 += 1
        dot_stats[name] = {
            "total_crossing_touching_square": len(seen),
            "max_abs_dot_w_plus": max_wp,
            "max_abs_dot_w_minus": max_wm,
            "count_dot_w_plus_eq_4": cnt_wp4,
            "count_dot_w_minus_ge_3": cnt_wm_ge3,
            "wp4_outside_edge_counts": sorted(wp4_outside_counts),
        }

    assert dot_stats["plaq"]["total_crossing_touching_square"] == 4
    assert dot_stats["plaq"]["max_abs_dot_w_minus"] == 2
    assert dot_stats["pg"]["total_crossing_touching_square"] == 52
    assert dot_stats["pg"]["max_abs_dot_w_minus"] == 1
    assert dot_stats["pg"]["count_dot_w_plus_eq_4"] == 4
    assert dot_stats["pg"]["wp4_outside_edge_counts"] == [0]
    assert dot_stats["chair"]["total_crossing_touching_square"] == 132
    assert dot_stats["chair"]["count_dot_w_plus_eq_4"] == 8
    assert dot_stats["chair"]["count_dot_w_minus_ge_3"] == 4

    for d_val in (3, 4, 5):
        n_pg = 4 + 4 * (4 * (2 * (d_val - 2) - 1))
        assert n_pg == 32 * d_val - 76
        assert 4 + n_pg == 32 * d_val - 72

    # Exact symbolic 16-loop central O(beta^2) U(1) pairing (link variables u, v, w, z)
    u1, v1, w1, z1, u0, v0, w0, z0 = sp.symbols("u1 v1 w1 z1 u0 v0 w0 z0")
    c2_s, c3_s = sp.symbols("c2 c3")
    P1 = u1 * v1 * w1 ** (-1) * z1 ** (-1)
    P0 = u0 * v0 * w0 ** (-1) * z0 ** (-1)
    pgs = [
        u1 * v1 * w0 ** (-1) * z0 ** (-1),
        z1 * w1 * v0 ** (-1) * u0 ** (-1),
        v1 * u0 * w1 ** (-1) * z0 ** (-1),
        z1 * w0 * u1 ** (-1) * v0 ** (-1),
    ]
    chs_sp = [
        u1 * u0 ** (-1) * P0, v1 * v0 ** (-1) * P0, w0 * w1 ** (-1) * P0, z0 * z1 ** (-1) * P0,
        u0 * u1 ** (-1) * P1, v0 * v1 ** (-1) * P1, w1 * w0 ** (-1) * P1, z1 * z0 ** (-1) * P1,
    ]
    chs_tmp = [
        u1 * z0 * z1 ** (-1) * u0 ** (-1),
        u1 * v1 * u0 ** (-1) * v0 ** (-1),
        v1 * w0 * w1 ** (-1) * v0 ** (-1),
        w1 * z1 * w0 ** (-1) * z0 ** (-1),
    ]
    S1 = c2_s * sum((w + w ** (-1)) * sp.Rational(1, 2) for w in pgs) + c3_s * sum(
        (w + w ** (-1)) * sp.Rational(1, 2) for w in chs_sp + chs_tmp
    )
    S2 = sp.expand(sp.Rational(1, 2) * S1**2)
    link_vars = (u1, v1, w1, z1, u0, v0, w0, z0)

    def const_laurent(expr: sp.Expr) -> sp.Expr:
        tot = sp.Integer(0)
        for term in sp.Add.make_args(sp.expand(expr)):
            if not any(v in term.free_symbols for v in link_vars):
                tot += term
        return sp.simplify(tot)

    m_diff = const_laurent(S2 * P0 * P1 ** (-1))
    m_sum = const_laurent(S2 * (P1 * P0) ** (-1))
    sin_o2 = sp.simplify((m_diff - m_sum) * sp.Rational(1, 2))
    assert sp.simplify(m_diff - c3_s**2 * sp.Rational(1, 2)) == 0
    assert sp.simplify(m_sum - (c2_s**2 * sp.Rational(1, 2) + c3_s**2)) == 0
    assert sp.simplify(sin_o2 - (-(c2_s**2 + c3_s**2) * sp.Rational(1, 4))) == 0

    # Exact symbolic Gaussian Gauss-law Schur complement B_pg(k) in d = 3, 4:
    # Compute sigma_pg(k), v_pg(k), AND the full (d-1)x(d-1) cross-slab matrix M_pg(k) symbolically!
    schur_res = {}
    for d in (3, 4):
        ds_dim = d - 1
        zs = sp.symbols(f"z1:{d}")
        zcs = [z ** (-1) for z in zs]
        dvs = [1 - z for z in zs]
        dvcs = [1 - zc for zc in zcs]
        Ds = [sp.expand(dvs[i] * dvcs[i]) for i in range(ds_dim)]
        S_tot = sp.expand(sum(Ds))
        sig_pg = sp.Integer(0)
        v_pg = [sp.Integer(0) for _ in range(ds_dim)]
        M_pg = sp.zeros(ds_dim, ds_dim)
        for i in range(ds_dim):
            for j in range(i + 1, ds_dim):
                zi, zj, zic, zjc = zs[i], zs[j], zcs[i], zcs[j]
                pg_loops = [
                    (1 - zi * zj, 1 - zic * zjc, [1, zi], [1, zic], [-zj, -1]),
                    (zi * zj - 1, zic * zjc - 1, [-zj, -1], [-zjc, -1], [1, zi]),
                    (zi - zj, zic - zjc, [-zj, zi], [-zjc, zic], [1, -1]),
                    (zj - zi, zjc - zic, [1, -1], [1, -1], [-zj, zi]),
                ]
                for alp, alpc, u1, u1c, u0 in pg_loops:
                    sig_pg += sp.expand(alp * alpc)
                    v_pg[i] += sp.expand(alp * u1c[0])
                    v_pg[j] += sp.expand(alp * u1c[1])
                    M_pg[i, i] -= sp.expand(u1c[0] * u0[0])
                    M_pg[i, j] -= sp.expand(u1c[0] * u0[1])
                    M_pg[j, i] -= sp.expand(u1c[1] * u0[0])
                    M_pg[j, j] -= sp.expand(u1c[1] * u0[1])

        expected_sig = sp.expand(4 * (d - 2) * S_tot - S_tot**2 + sum(sp.expand(Di**2) for Di in Ds))
        assert sp.simplify(sig_pg - expected_sig) == 0
        for i in range(ds_dim):
            expected_vi = sp.expand(dvs[i] * (4 * (d - 2) - S_tot + Ds[i]))
            assert sp.simplify(v_pg[i] - expected_vi) == 0
        for i in range(ds_dim):
            exp_diag = sp.expand(4 * (d - 2) - 2 * (S_tot - Ds[i]))
            assert sp.simplify(M_pg[i, i] - exp_diag) == 0
            for j in range(ds_dim):
                if i != j:
                    exp_off = sp.expand(dvs[i] * dvcs[j])
                    assert sp.simplify(M_pg[i, j] - exp_off) == 0
        schur_res[f"d{d}"] = "EXACT_SYMBOLIC_MATCH_SIGMA_V_AND_M_PG"

    # Exact general-N symbolic 3-link Weingarten graph contraction deriving ALL 8 terms of the
    # mixed-chair dagger expansion from first principles for SO(N) (eps=+1) and Sp(n) (eps=-1, N=2n),
    # AND exact non-commutative symbolic proof of X - X_inv == 8 F_0 under ReTr(W) = ReTr(W^dag)!
    N_sym, n_sym, eps_sym = sp.symbols("N n eps")
    adj_map = {"P1": "P1i", "P1i": "P1", "P2": "P2i", "P2i": "P2", "P3": "P3i", "P3i": "P3"}

    def canon_re_tr(word: tuple[str, ...]) -> tuple[str, ...]:
        rev_adj = tuple(adj_map[x] for x in reversed(word))
        rots = [word[i:] + word[:i] for i in range(len(word))]
        rots += [rev_adj[i:] + rev_adj[:i] for i in range(len(rev_adj))]
        return min(rots)

    # Universal symbolic 3-link Haar contraction engine for E_{u1,u2,u3}[ReTr(B1^{s1} B2^{s2} B3^{s3})]
    # with B1 = u1 P1 u2^dag, B2 = u2 P2 u3^dag, B3 = u3 P3 u1^dag:
    # Uses exact invariant tensor rules valid for BOTH SO(N) (eps=+1, J=I) and Sp(n) (eps=-1, J^T=-J, J^2=-I):
    #   (1) J^T = eps * J,  J^2 = eps * I,  Tr(I) = N;
    #   (2) J * P_r^{s} = (P_r^{-s})^T * J  and  J * (P_r^{s})^T = P_r^{-s} * J (universal for both SO and Sp).
    def symbolic_contract_mixed_word(s1: int, s2: int, s3: int) -> tuple[sp.Expr, tuple[str, ...]]:
        factors: list[tuple] = []
        for r_idx, s_val in enumerate((s1, s2, s3), start=1):
            r_nxt = (r_idx % 3) + 1
            if s_val == 1:
                factors.extend([("u", r_idx, 1), ("P", r_idx, 1), ("u", r_nxt, -1)])
            else:
                factors.extend([("u", r_nxt, 1), ("P", r_idx, -1), ("u", r_idx, -1)])

        adj_g: dict[int, list[tuple[int, tuple]]] = {}

        def add_sym_edge(a: int, b: int, fwd: tuple, rev: tuple) -> None:
            adj_g.setdefault(a, []).append((b, fwd))
            adj_g.setdefault(b, []).append((a, rev))

        u_occ: dict[int, list[tuple[int, int, int]]] = {1: [], 2: [], 3: []}
        for idx_f, fac in enumerate(factors):
            nxt_f = (idx_f + 1) % 9
            if fac[0] == "P":
                _, r_id, s_p = fac
                add_sym_edge(idx_f, nxt_f, ("P", r_id, s_p), ("PT", r_id, s_p))
            else:
                _, u_id, s_u = fac
                u_occ[u_id].append((idx_f, nxt_f, s_u))

        for u_id in (1, 2, 3):
            (p, q, sa), (r, s, sb) = u_occ[u_id]
            if sa == -sb:
                add_sym_edge(p, s, ("I", sp.Integer(1)), ("I", sp.Integer(1)))
                add_sym_edge(q, r, ("I", sp.Integer(1)), ("I", sp.Integer(1)))
            else:
                add_sym_edge(p, r, ("J", sp.Integer(1)), ("J", eps_sym))
                add_sym_edge(q, s, ("J", sp.Integer(1)), ("J", eps_sym))

        visited: set[int] = set()
        scalar_coeff = sp.Integer(s1 * s2 * s3) * (N_sym ** (-3))
        p_words_found: list[tuple[str, ...]] = []

        for st_v in sorted(adj_g.keys()):
            if st_v in visited:
                continue
            cyc_edges: list[tuple] = []
            cur = st_v
            nxt, e_lbl = adj_g[cur][0]
            visited.add(cur)
            cyc_edges.append(e_lbl)
            prev = cur
            cur = nxt
            while cur != st_v:
                visited.add(cur)
                nbrs = adj_g[cur]
                if len(nbrs) == 2 and nbrs[0][0] == prev and nbrs[1][0] == prev:
                    nxt, e_lbl = nbrs[1]
                else:
                    nxt, e_lbl = nbrs[0] if nbrs[0][0] != prev else nbrs[1]
                cyc_edges.append(e_lbl)
                prev = cur
                cur = nxt

            # Sweep all J factors to the right using J * P(r,s) = PT(r,-s) * J and J * PT(r,s) = P(r,-s) * J
            j_count = 0
            cyc_sign = sp.Integer(1)
            p_seq: list[tuple[str, int, int]] = []
            for lbl in cyc_edges:
                if lbl[0] == "I":
                    cyc_sign *= lbl[1]
                elif lbl[0] == "J":
                    cyc_sign *= lbl[1]
                    j_count += 1
                else:
                    kind, r_id, s_p = lbl
                    if j_count % 2 == 1:
                        kind = "PT" if kind == "P" else "P"
                        s_p = -s_p
                    p_seq.append((kind, r_id, s_p))

            assert j_count % 2 == 0
            cyc_sign *= eps_sym ** (j_count // 2)
            cyc_sign = sp.expand(cyc_sign).subs(eps_sym**4, 1).subs(eps_sym**2, 1)

            if not p_seq:
                scalar_coeff *= cyc_sign * N_sym
            else:
                # If all factors are PT, transpose the entire trace: Tr(A^T B^T C^T) = Tr(C B A)
                if all(item[0] == "PT" for item in p_seq):
                    p_seq = [("P", r_id, s_p) for (_, r_id, s_p) in reversed(p_seq)]
                assert all(item[0] == "P" for item in p_seq), f"Mixed P/PT in cycle: {p_seq}"
                word_str = tuple(f"P{r_id}" if s_p == 1 else f"P{r_id}i" for (_, r_id, s_p) in p_seq)
                p_words_found.append(canon_re_tr(word_str))
                scalar_coeff *= cyc_sign

        assert len(p_words_found) == 1
        return sp.simplify(sp.expand(scalar_coeff).subs(eps_sym**3, eps_sym).subs(eps_sym**2, 1)), p_words_found[0]

    derived_by_daggers: dict[int, list[sp.Expr]] = {0: [], 1: [], 2: [], 3: []}
    eight_term_derived_sum = sp.Integer(0)
    for s1 in (1, -1):
        for s2 in (1, -1):
            for s3 in (1, -1):
                n_dag = (1 if s1 == -1 else 0) + (1 if s2 == -1 else 0) + (1 if s3 == -1 else 0)
                c_word, p_canon = symbolic_contract_mixed_word(s1, s2, s3)
                assert p_canon == canon_re_tr(("P1", "P2", "P3"))
                derived_by_daggers[n_dag].append(c_word)
                eight_term_derived_sum += sp.Rational(1, 8) * c_word

    assert derived_by_daggers[0] == [sp.Integer(1)]
    assert derived_by_daggers[1] == [-eps_sym * N_sym ** (-1)] * 3
    assert derived_by_daggers[2] == [N_sym ** (-2)] * 3
    assert derived_by_daggers[3] == [-N_sym ** (-2)]

    expected_factored = (N_sym - eps_sym) * (N_sym - 2 * eps_sym) * sp.Rational(1, 8) * N_sym ** (-2)
    assert sp.simplify(sp.expand(eight_term_derived_sum - expected_factored).subs(eps_sym**2, 1)) == 0
    # Multiply by 4 from E_0[X F_0] = 4 E_0[F_0^2] (from X - X_inv = 8 F_0):
    gamma_SO_sym = sp.simplify(4 * eight_term_derived_sum.subs(eps_sym, 1))
    gamma_Sp_sym = sp.simplify(4 * eight_term_derived_sum.subs({eps_sym: -1, N_sym: 2 * n_sym}))
    assert sp.simplify(gamma_SO_sym - (N_sym - 1) * (N_sym - 2) * sp.Rational(1, 2) * N_sym ** (-2)) == 0
    assert sp.simplify(gamma_Sp_sym - (2 * n_sym + 1) * (n_sym + 1) * sp.Rational(1, 4) * n_sym ** (-2)) == 0

    def add_re_tr(bag: dict[tuple[str, ...], sp.Expr], word: tuple[str, ...], coeff: sp.Expr) -> None:
        key = canon_re_tr(word)
        bag[key] = bag.get(key, sp.Integer(0)) + coeff

    bag_X_minus_Xinv: dict[tuple[str, ...], sp.Expr] = {}
    X_terms = [
        (("P1i", "P2i", "P3"), sp.Integer(1)),
        (("P1i", "P3i", "P2i"), sp.Integer(1)),
        (("P1i", "P3i", "P2"), sp.Integer(-1)),
        (("P1i", "P3", "P2"), sp.Integer(1)),
    ]
    for w, c_val in X_terms:
        add_re_tr(bag_X_minus_Xinv, w, c_val)
        w_inv = tuple(adj_map[x] for x in w)
        add_re_tr(bag_X_minus_Xinv, w_inv, -c_val)

    bag_8F0: dict[tuple[str, ...], sp.Expr] = {}
    for w1, s1 in (("P1", 1), ("P1i", -1)):
        for w2, s2 in (("P2", 1), ("P2i", -1)):
            for w3, s3 in (("P3", 1), ("P3i", -1)):
                add_re_tr(bag_8F0, (w1, w2, w3), sp.Integer(s1 * s2 * s3))

    all_keys = set(bag_X_minus_Xinv.keys()) | set(bag_8F0.keys())
    for key in all_keys:
        assert bag_X_minus_Xinv.get(key, sp.Integer(0)) == bag_8F0.get(key, sp.Integer(0))

    gamma_table = {
        "SO(3)": str(gamma_SO_sym.subs(N_sym, 3)),
        "SO(4)": str(gamma_SO_sym.subs(N_sym, 4)),
        "SO(5)": str(gamma_SO_sym.subs(N_sym, 5)),
        "SU(2)=Sp(1)": str(gamma_Sp_sym.subs(n_sym, 1)),
        "Sp(2)": str(gamma_Sp_sym.subs(n_sym, 2)),
        "Sp(3)": str(gamma_Sp_sym.subs(n_sym, 3)),
    }
    assert gamma_table["SO(3)"] == "1/9"
    assert gamma_table["SO(4)"] == "3/16"
    assert gamma_table["SU(2)=Sp(1)"] == "3/2"
    assert gamma_table["Sp(2)"] == "15/16"

    return {
        "z4_crossing_dot_stats": dot_stats,
        "u1_16loop_central_O_beta2": {
            "target_minus": str(m_diff),
            "target_plus": str(m_sum),
            "sin_P1_sin_P0": str(sin_o2),
        },
        "gaussian_schur_B_pg": schur_res,
        "mixed_chair_symbolic_derivation": {
            "derived_table_by_dagger_count": {
                str(k): [str(v) for v in vs] for k, vs in derived_by_daggers.items()
            },
            "eight_term_dagger_sum_factored": str(sp.factor(eight_term_derived_sum)),
            "X_minus_Xinv_eq_8F0_noncomm_verified": True,
            "gamma_SO_N": str(gamma_SO_sym),
            "gamma_Sp_n": str(gamma_Sp_sym),
        },
        "mixed_chair_gamma_factors": gamma_table,
    }


def verify_ghost_exact_rationals() -> dict:
    actions = {
        "Symanzik": Fraction(-1, 12),
        "Iwasaki": Fraction(-331, 1000),
        "DBW2": Fraction(-14088, 10000),
    }
    out = {}
    for name, c1 in actions.items():
        g = -c1
        c0 = 1 - 8 * c1
        cosh_ghost = 1 + Fraction(1, 2 * g)
        cosh_coll = 1 + Fraction(1, 4 * g)
        out[name] = {
            "c0": str(c0),
            "c1": str(c1),
            "cosh_E_ghost_p0": str(cosh_ghost),
            "cosh_E_coll": str(cosh_coll),
        }
    assert out["Symanzik"]["cosh_E_ghost_p0"] == "7"
    assert out["Symanzik"]["cosh_E_coll"] == "4"
    return out


def main() -> None:
    this_file = pathlib.Path(__file__).resolve()
    ast_tuple = audit_zero_float_ast(this_file)
    assert ast_tuple == (0, 0, 0), f"AST audit failed: {ast_tuple}"

    src_sha256 = hashlib.sha256(this_file.read_bytes()).hexdigest()
    cert = {
        "provenance": {
            "source_script": "src/verify_exact_q.py",
            "source_script_sha256": src_sha256,
            "python_version": sys.version.split()[0],
            "sympy_version": sp.__version__,
        },
        "ast_audit": {"float_literals": ast_tuple[0], "float_complex_calls": ast_tuple[1], "raw_div_ops": ast_tuple[2]},
        "loop_geometry": verify_loop_geometry_and_spans(),
        "onshell_lw": verify_onshell_lw_all_d(),
        "edge_sos_and_crystals": verify_edge_sos_and_crystals(),
        "hessian_and_pg_spectrum": verify_hessian_and_pg_spectrum(),
        "gauss_law_crossing_and_weingarten": verify_gauss_law_crossing_and_weingarten(),
        "ghost_exact_rationals": verify_ghost_exact_rationals(),
    }

    out_path = this_file.parent.parent.joinpath("certs", "exact_q_cert.json")
    payload = json.dumps(cert, indent=2) + "\n"
    if "--check" in sys.argv:
        existing_text = out_path.read_text(encoding="utf-8")
        existing_obj = json.loads(existing_text)
        assert existing_obj["provenance"]["source_script_sha256"] == src_sha256, "Source script SHA-256 mismatch!"
        for k, v in cert.items():
            if k != "provenance":
                assert existing_obj[k] == v, f"Certificate mathematical mismatch in section {k}!"
        mode = "byte-for-byte match" if existing_text == payload else "exact mathematical + source-SHA256 match"
        print(f"LAYER 2 EXACT_Q CHECK PASS: AST={ast_tuple}, {mode} with {out_path}")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8", newline="\n")
    print(f"LAYER 2 EXACT_Q PASS: AST={ast_tuple}, wrote {out_path}")


if __name__ == "__main__":
    main()
