"""Layer 4: Nonlinear 4D/3D/2D lattice gauge test suite (pytest -v -W error).

Provides independent nonlinear numerical and combinatorial checks on SU(2), SU(3), SU(4),
SO(3), SO(4), Sp(2), and U(1) lattice gauge configurations (8 tests):
  1. Exact 4D & 3D edge-SOS identity on random non-Abelian SU(2), SU(3), SU(4) configurations
     on T_3^4 and T_4^3 (matching direct loop sum to < 1e-11 across x in [-0.3, 0.15]).
  2. Exact Z_2-involution pi-flux crystal U^(pi) on T_4^4 for SU(2), SU(3), SU(4) (zero at x = 5/72,
     collapse -8/N per site at x = 1/12) AND the nonlinear staggered zero-action family at the
     degenerate Hessian endpoint x = 5/48 (S_1 = 0, S_3 = 8 S_0, S_LW = 0 to < 1e-11).
  3. 3D simultaneous compatibility at (c0, c1, c3) = (1/3, 0, 1/12): positive flat-connection
     minimizer on random SU(3) configurations on T_4^3 AND positive crystal action.
  4. Direct non-perturbative site-RP breakdown for Symanzik/Iwasaki/DBW2 (c1 < 0) vs
     preservation for c1 >= 0 on the 2D U(1) transfer operator, even-step Bachas/effective-mass
     monotonicity, odd-step staggered oscillations for c1 > 0, and W(1, odd) = 0 at c0 = 0.
  5. Pure Wilson c0 < 0 center-parity mechanism: exact theta_{1/2}-commuting plaquette-flip
     involution sigma' on T_4^4 for SU(2), algebraic 7-link SU(3) baryon tensor contraction
     matching the exact ((N!)^2 / N^N) a_N^7 formula to < 1e-15, and Monte Carlo sign checks
     for m_G(gamma)/N on SU(3) and SO(3).
  6. Gauge-invariant Link-RP channels & Gaussian Schur complement: Channel 1 pointwise -h^2
     witness (c1 != 0) on U(1), SU(2), and SO(3) (with R_x(1), R_y(1), R_z(1)); joint-saturated
     central 16-loop (+ 4 crossing-plaquette) O(beta^2) Weingarten anti-Hermitian pairing with
     full matrix reconstruction (including the (1/N) Tr(A_0) I_N scalar term and Hermitian c0*c3
     cancellation) for SU(3), SU(4), SU(2), SO(3), SO(4), and Sp(2); and Gaussian Gauss-law
     Schur complement M_eff(k)|_{d^perp} >= 0 across d = 3, 4 including both singular endpoints.
  7. Exact 4D triple-plaquette O(beta^6) 540-covering geometry DFS & numerical Weingarten
     contractions: builds the 20-vertex 24-edge 3-plaquette geometry, enumerates all 57 crossing
     6-cycles and all 540 exact 6-loop covers (512 unmixed + 24 mixed=2 + 4 mixed=3), evaluates
     all 540 covers via double-precision 12-edge Weingarten graph contraction on SO(3), SO(4),
     SU(2), and Sp(2) verifying exact unmixed sum -(c2^2+c3^2)^3 F_0 / N^6, vanishing of all 24
     mixed=2 covers (both sum and per-group / individual diagnostics < 1e-13), mixed=3 sum
     ((N -/+ 1)(N -/+ 2)/(8 N^2)) c3^6 X / N^6, and algebraic identity X - X_inv = 8 F_0.
  8. Direct verification of 4D tree-level gluon propagator ghost poles (including exact zone-corner
     p=(pi,pi,pi) dispersion g X^2 + (1 + 4g) X + 12(1 + 8g) = 0), comprehensive schema, parameter,
     and equation concordance checks on certs/interval_cert.json (including precision metadata,
     action coefficients, all 7 scalar/complex ghost equations, all lower-mode ratios, and exact
     box_Mr_Mp_at_k_star values), AND independent 5-angle periodic trapezoidal quadrature
     cross-checking the exact 3-index 1-square U(1) Bessel formulas on float64-clean instances.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from decimal import Decimal

import numpy as np
import pytest


def rand_suN(rng: np.random.Generator, N: int, shape: tuple[int, ...]) -> np.ndarray:
    """Generate Haar-random SU(N) matrices of given leading shape via QR + determinant projection."""
    z = rng.normal(size=shape + (N, N)) + 1j * rng.normal(size=shape + (N, N))
    flat = z.reshape(-1, N, N)
    out = np.empty_like(flat)
    for idx in range(flat.shape[0]):
        q, r = np.linalg.qr(flat[idx])
        diag = np.diag(r)
        ph = diag / np.abs(diag)
        q = q * ph[None, :]
        det = np.linalg.det(q)
        q[:, 0] *= np.exp(-1j * np.angle(det))
        out[idx] = q
    return out.reshape(shape + (N, N))


def rand_soN(rng: np.random.Generator, N: int, shape: tuple[int, ...]) -> np.ndarray:
    """Generate Haar-random SO(N) matrices of given leading shape via real QR + sign fix."""
    z = rng.normal(size=shape + (N, N))
    flat = z.reshape(-1, N, N)
    out = np.empty_like(flat)
    for idx in range(flat.shape[0]):
        q, r = np.linalg.qr(flat[idx])
        d = np.sign(np.diag(r))
        d[d == 0.0] = 1.0
        q = q * d[None, :]
        if np.linalg.det(q) < 0.0:
            q[:, 0] *= -1.0
        out[idx] = q
    return out.reshape(shape + (N, N))


def rand_spN(rng: np.random.Generator, n: int) -> np.ndarray:
    """Generate a Haar-random Sp(n) matrix in C^{2n x 2n} preserving J = diag([[0,1],[-1,0]])."""
    def qmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        a0, a1, a2, a3 = A[..., 0], A[..., 1], A[..., 2], A[..., 3]
        b0, b1, b2, b3 = B[..., 0], B[..., 1], B[..., 2], B[..., 3]
        return np.stack([
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ], axis=-1)

    def qconj(A: np.ndarray) -> np.ndarray:
        r = A.copy()
        r[..., 1:] *= -1.0
        return r

    Q = rng.normal(size=(n, n, 4))
    cols: list[np.ndarray] = []
    for j in range(n):
        v = Q[:, j, :].copy()
        for u in cols:
            ip = np.sum(qmul(qconj(u), v), axis=0)
            v = v - qmul(u, ip[None, :])
        cols.append(v / np.sqrt(np.sum(v * v)))
    M = np.stack(cols, axis=1)
    C = np.zeros((2 * n, 2 * n), dtype=complex)
    for i in range(n):
        for j in range(n):
            a, b, c, d = M[i, j]
            z, w = a + 1j * b, c + 1j * d
            C[2 * i, 2 * j] = z
            C[2 * i, 2 * j + 1] = w
            C[2 * i + 1, 2 * j] = -np.conj(w)
            C[2 * i + 1, 2 * j + 1] = np.conj(z)
    return C


def roll_lattice(U: np.ndarray, shift: int, axis: int) -> np.ndarray:
    return np.roll(U, shift, axis=axis)


def compute_plaq_and_edge_sos(
    U: np.ndarray, d: int, x: float
) -> tuple[float, float, float, float, float, float]:
    """Compute S_LW(U; x) directly from plaquettes, rectangles, chairs AND via edge-SOS,
    returning (S_direct, S_sos_pos, S_sos_neg, S_pl, S_rt, S_ch)."""
    N = U.shape[-1]
    c0 = 5.0 / 3.0 - 8.0 * (d - 1) * x
    c1 = x - 1.0 / 12.0
    c3 = x

    def dag(A: np.ndarray) -> np.ndarray:
        return np.conj(np.swapaxes(A, -1, -2))

    def retr_defect(A: np.ndarray) -> float:
        tr = np.real(np.trace(A, axis1=-2, axis2=-1))
        return float(np.sum(1.0 - tr / N))

    S_pl = 0.0
    S_rt = 0.0
    S_ch = 0.0
    I_N = np.eye(N, dtype=complex)
    S_sos_pos = 0.0
    S_sos_neg = 0.0
    m = d - 1

    for mu in range(d):
        others = [nu for nu in range(d) if nu != mu]
        Q_pairs = []
        for nu in others:
            U_mu = U[mu]
            U_nu = U[nu]
            Q_p = U_mu @ roll_lattice(U_nu, -1, mu) @ dag(roll_lattice(U_mu, -1, nu)) @ dag(U_nu)
            Q_m = (
                U_mu
                @ dag(roll_lattice(roll_lattice(U_nu, -1, mu), 1, nu))
                @ dag(roll_lattice(U_mu, 1, nu))
                @ roll_lattice(U_nu, 1, nu)
            )
            Q_pairs.append((Q_p, Q_m))
            S_rt += retr_defect(Q_p @ dag(Q_m))
            S_pl += 0.25 * (retr_defect(Q_p) + retr_defect(Q_m))

        for j in range(m):
            for k in range(j + 1, m):
                for Qa in Q_pairs[j]:
                    for Qb in Q_pairs[k]:
                        S_ch += retr_defect(Qa @ dag(Qb))

        vs = [(Qp - I_N) + (Qm - I_N) for Qp, Qm in Q_pairs]
        ds = [(Qp - Qm) for Qp, Qm in Q_pairs]
        sum_w2 = sum(float(np.sum(np.abs(Qp - I_N) ** 2 + np.abs(Qm - I_N) ** 2)) for Qp, Qm in Q_pairs) / N
        sum_d2 = sum(float(np.sum(np.abs(dk) ** 2)) for dk in ds) / N
        sum_v2 = sum(float(np.sum(np.abs(vk) ** 2)) for vk in vs) / N
        sum_vdiff2 = sum(float(np.sum(np.abs(vs[j] - vs[k]) ** 2)) for j in range(m) for k in range(j + 1, m)) / N
        v_all = sum(vs)
        v_all2 = float(np.sum(np.abs(v_all) ** 2)) / N

        S_sos_neg += (1.0 / 8.0) * sum_w2 + (1.0 / 24.0) * sum_v2 - 0.5 * x * v_all2
        S_sos_pos += (1.0 / 16.0) * sum_d2 + 0.5 * x * sum_vdiff2 + (0.5 * m * (5.0 / (24.0 * m) - x)) * sum_v2

    S_direct = c0 * S_pl + c1 * S_rt + c3 * S_ch
    return S_direct, S_sos_pos, S_sos_neg, S_pl, S_rt, S_ch


def test_exact_edge_sos_4d_and_3d_suN() -> None:
    """Verify exact equality S_direct == S_sos_pos == S_sos_neg on random 4D and 3D SU(N) lattices."""
    rng = np.random.default_rng(101)
    for d, L in [(4, 3), (3, 4)]:
        for N in (2, 3, 4):
            U = rand_suN(rng, N, (d,) + (L,) * d)
            for x in (-0.3, -1.0 / 12.0, 0.0, 0.05, 5.0 / (24.0 * (d - 1)), 1.0 / 12.0, 0.15):
                sd, sp_val, sn_val, _, _, _ = compute_plaq_and_edge_sos(U, d, x)
                assert abs(sd - sp_val) < 1e-11
                assert abs(sd - sn_val) < 1e-11
                if x <= 5.0 / (24.0 * (d - 1)):
                    assert sd > 0.0


def test_z2_involution_crystal_and_staggered_zero_action_4d() -> None:
    """Verify (a) Z_2-involution pi-flux crystal U^(pi) on T_4^4 for SU(2), SU(3), SU(4), and
    (b) nonlinear staggered zero-action family U_mu(y) = exp(i (-1)^{sum y} a_mu sigma_3) at the
    degenerate Hessian endpoint x = 5/48 (explicitly asserting S_1 = 0, S_3 = 8 S_0, and
    S_LW(x = 5/48) = 0 to < 1e-11)."""
    d, L = 4, 4
    vol = L**d
    for N in (2, 3, 4):
        J = np.eye(N, dtype=complex)
        J[0, 0] = -1.0
        J[1, 1] = -1.0
        assert abs(np.linalg.det(J) - 1.0) < 1e-14
        assert np.allclose(J @ J, np.eye(N))

        U = np.zeros((d, L, L, L, L, N, N), dtype=complex)
        for mu in range(d):
            for idx in np.ndindex(L, L, L, L):
                parity = sum(idx[alpha] for alpha in range(mu)) % 2
                U[(mu,) + idx] = J if parity == 1 else np.eye(N, dtype=complex)

        sd0, sp0, _, _, s1_c, s3_c = compute_plaq_and_edge_sos(U, d, 5.0 / 72.0)
        assert abs(s1_c) < 1e-12 and abs(s3_c) < 1e-12
        assert abs(sd0) < 1e-11 and abs(sp0) < 1e-11

        sd1, _, _, _, _, _ = compute_plaq_and_edge_sos(U, d, 1.0 / 12.0)
        assert abs(sd1 - vol * (-8.0 / N)) < 1e-10
        assert sd1 < -100.0

        sdm, _, _, _, _, _ = compute_plaq_and_edge_sos(U, d, 5.0 / 72.0 - 1e-3)
        assert sdm > 0.0

    # Nonlinear staggered zero-action family at x = 5/48 for SU(2) on T_4^4 (arbitrarily small unequal a_mu!)
    a_vec = [0.07, -0.13, 0.21, -0.05]
    U_stag = np.zeros((4, L, L, L, L, 2, 2), dtype=complex)
    for mu in range(4):
        for idx in np.ndindex(L, L, L, L):
            par = 1.0 if (sum(idx) % 2 == 0) else -1.0
            ang = par * a_vec[mu]
            U_stag[(mu,) + idx] = np.diag([np.exp(1j * ang), np.exp(-1j * ang)])
    sd_5_48, _, _, s0_st, s1_st, s3_st = compute_plaq_and_edge_sos(U_stag, 4, 5.0 / 48.0)
    assert s0_st > 1.0
    assert abs(s1_st) < 1e-11
    assert abs(s3_st - 8.0 * s0_st) < 1e-11
    assert abs(sd_5_48) < 1e-11
    # Slightly below 5/48 -> strictly positive; slightly above 5/48 -> strictly negative!
    sd_below, _, _, _, _, _ = compute_plaq_and_edge_sos(U_stag, 4, 5.0 / 48.0 - 1e-3)
    sd_above, _, _, _, _, _ = compute_plaq_and_edge_sos(U_stag, 4, 5.0 / 48.0 + 1e-3)
    assert sd_below > 1e-4 and sd_above < -1e-4


def test_3d_simultaneous_compatibility_at_x_1_12() -> None:
    """In d=3 at x = 1/12 (c0=1/3, c1=0, c3=1/12), action is classically positive with unique
    flat-connection minimizer AND site-RP holds because c1 = 0."""
    rng = np.random.default_rng(202)
    U = rand_suN(rng, 3, (3, 4, 4, 4))
    sd, sp_val, _, _, _, _ = compute_plaq_and_edge_sos(U, 3, 1.0 / 12.0)
    assert abs(sd - sp_val) < 1e-11 and sd > 0.0
    J = np.diag([-1.0, -1.0, 1.0]).astype(complex)
    Upi = np.zeros((3, 4, 4, 4, 3, 3), dtype=complex)
    for mu in range(3):
        for idx in np.ndindex(4, 4, 4):
            Upi[(mu,) + idx] = J if (sum(idx[a] for a in range(mu)) % 2 == 1) else np.eye(3, dtype=complex)
    sd_pi, _, _, _, _, _ = compute_plaq_and_edge_sos(Upi, 3, 1.0 / 12.0)
    assert abs(sd_pi - (4**3) * (4.0 / 3.0)) < 1e-11


def test_site_rp_dichotomy_and_bachas_even_vs_odd() -> None:
    """Verify site-RP dichotomy, even-step Bachas monotonicity, odd-step staggered oscillations,
    and exact W(1, odd) = 0 at c0 = 0 on the 2D U(1) transfer operator."""
    N_g = 64
    th = np.linspace(0.0, 2.0 * np.pi, N_g, endpoint=False)
    beta = 1.0
    S_op = np.diag(np.sin(th))
    D = np.diag(np.exp(1j * th))

    for name, c0, c1, expect_rp in [
        ("Wilson", 1.0, 0.0, True),
        ("PosRect", 1.0 / 3.0, 1.0 / 12.0, True),
        ("Symanzik", 5.0 / 3.0, -1.0 / 12.0, False),
        ("Iwasaki", 3.648, -0.331, False),
        ("DBW2", 12.2704, -1.4088, False),
    ]:
        SRK = beta * (0.5 * c0 * (np.cos(th[:, None]) + np.cos(th[None, :])) + c1 * np.cos(th[None, :] - th[:, None]))
        RK = np.exp(SRK - np.max(SRK)) / N_g
        min_eig = float(np.linalg.eigvalsh(RK)[0])

        SK = beta * (0.5 * c0 * (np.cos(th[:, None]) + np.cos(th[None, :])) + c1 * np.cos(th[:, None] + th[None, :]))
        K = np.exp(SK - np.max(SK)) / N_g
        vals, vecs = np.linalg.eigh(K)
        v0 = vecs[:, -1]
        lam0 = vals[-1]
        Kn = K / lam0
        c_odd_1 = float(np.dot(v0, S_op @ (Kn @ (S_op @ v0))))

        if expect_rp:
            assert min_eig >= -1e-13
            assert c_odd_1 <= 1e-13
        else:
            assert min_eig < -1e-3
            assert c_odd_1 > 1e-3

        if name == "PosRect":
            w_vals = []
            vec = D @ v0
            for T in range(1, 9):
                w_vals.append(float(np.real(np.vdot(v0, vec))) / (lam0 ** (T - 1)))
                vec = D @ (K @ vec)
            even_w = [w_vals[1], w_vals[3], w_vals[5], w_vals[7]]
            assert even_w[1] ** 2 <= even_w[0] * even_w[2] + 1e-12
            assert even_w[2] ** 2 <= even_w[1] * even_w[3] + 1e-12
            meff_even = [-0.5 * np.log(even_w[i + 1] / even_w[i]) for i in range(3)]
            assert meff_even[0] >= meff_even[1] - 1e-12 >= meff_even[2] - 1e-12
            svec = S_op @ v0
            for m in range(1, 5):
                svec = Kn @ svec
                cm = float(np.dot(v0, S_op @ svec))
                assert ((-1) ** m) * cm > 1e-7

    SK0 = beta * (0.5 * np.cos(th[:, None] + th[None, :]))
    K0 = np.exp(SK0 - np.max(SK0)) / N_g
    vals0, vecs0 = np.linalg.eigh(K0)
    v00, lam00 = vecs0[:, -1], vals0[-1]
    vec0 = D @ v00
    w0 = []
    for T in range(1, 7):
        w0.append(float(np.real(np.vdot(v00, vec0))) / (lam00 ** (T - 1)))
        vec0 = D @ (K0 @ vec0)
    assert abs(w0[0]) < 1e-13 and abs(w0[2]) < 1e-13 and abs(w0[4]) < 1e-13
    assert w0[1] > 1e-2 and w0[3] > 1e-4 and w0[5] > 1e-6


def test_pure_wilson_c0_neg_center_parity_dichotomy() -> None:
    """Verify (a) exact theta_{1/2}-commuting plaquette-flip involution sigma' on T_4^4 for SU(2),
    (b) exact 7-link SU(3) baryon correlator identity ((3!)^2 / 3^3) a_3(gamma)^7 < 0 at gamma < 0
    via direct factorized path evaluation, and (c) strict negativity of a_3(gamma) for SO(3)."""
    rng = np.random.default_rng(77)
    d, L = 4, 4
    U = rand_suN(rng, 2, (d, L, L, L, L))

    def sigma_prime(cfg: np.ndarray) -> np.ndarray:
        out = np.empty_like(cfg)
        for idx in np.ndindex(L, L, L, L):
            _, y1, y2, y3 = idx
            out[(0,) + idx] = ((-1) ** (y1 + y2 + y3)) * cfg[(0,) + idx]
            out[(1,) + idx] = cfg[(1,) + idx]
            out[(2,) + idx] = ((-1) ** y1) * cfg[(2,) + idx]
            out[(3,) + idx] = ((-1) ** (y1 + y2)) * cfg[(3,) + idx]
        return out

    def theta_half(cfg: np.ndarray) -> np.ndarray:
        out = np.empty_like(cfg)
        for y0 in range(L):
            out[0, y0] = np.swapaxes(cfg[0, (-y0) % L].conj(), -1, -2)
            for j in range(1, d):
                out[j, y0] = cfg[j, (1 - y0) % L]
        return out

    Usig = sigma_prime(U)
    for mu in range(d):
        for nu in range(mu + 1, d):
            P = (
                U[mu] @ np.roll(U[nu], -1, axis=mu)
                @ np.swapaxes(np.roll(U[mu], -1, axis=nu).conj(), -1, -2)
                @ np.swapaxes(U[nu].conj(), -1, -2)
            )
            Psig = (
                Usig[mu] @ np.roll(Usig[nu], -1, axis=mu)
                @ np.swapaxes(np.roll(Usig[mu], -1, axis=nu).conj(), -1, -2)
                @ np.swapaxes(Usig[nu].conj(), -1, -2)
            )
            assert np.max(np.abs(Psig + P)) < 1e-12
    assert np.max(np.abs(theta_half(Usig) - sigma_prime(theta_half(U)))) < 1e-14

    # Direct verification of the 7-link SU(3) baryon witness (3 paths of lengths 1, 3, 3):
    # Check exact single-link integral E[(U1)_{ab} conj((U0)_{cd}) e^{gamma ReTr(g_x U1 g_y^dag U0^dag)}]
    # = (a_3(gamma) / 3) (g_x^dag)_{ac} (g_y)_{db}, and exact 3-path baryon contraction = ((3!)^2 / 3^3) a_3^7 < 0!
    N = 3
    eps3 = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                if len({i, j, k}) == 3:
                    eps3[i, j, k] = 1.0 if ((i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1))) else -1.0

    # Verify the exact tensor contraction of the 7-link baryon (1-link + two 3-link staples) algebraically!
    # For any a_val in R and random SU(3) vertex variables g_x, g_y, g_v1, g_v2, g_v3, g_v4:
    # Single-link transfer tensor T(g_u, g_v)_{a,b,c,d} = (a_val / 3) * (g_u^dag)_{a,c} * (g_v)_{d,b}.
    g_x, g_y, g_v1, g_v2, g_v3, g_v4 = rand_suN(rng, 3, (6,))
    a_val = -0.37

    def link_T(gu: np.ndarray, gv: np.ndarray) -> np.ndarray:
        return (a_val / 3.0) * np.einsum("ac,db->abcd", gu.conj().T, gv)

    # Path 1 (length 1: x -> y): T1[a,b,c,d]
    T1 = link_T(g_x, g_y)
    # Path 2 (length 3: x -> v1 -> v2 -> y): contract internal (b1,d1) and (b2,d2)!
    T2 = np.einsum("apcq,prqs,rbsd->abcd", link_T(g_x, g_v1), link_T(g_v1, g_v2), link_T(g_v2, g_y))
    # Path 3 (length 3: x -> v3 -> v4 -> y):
    T3 = np.einsum("apcq,prqs,rbsd->abcd", link_T(g_x, g_v3), link_T(g_v3, g_v4), link_T(g_v4, g_y))
    # Full 7-link baryon correlator: eps_{a1 a2 a3} eps_{b1 b2 b3} eps_{c1 c2 c3} eps_{d1 d2 d3} T1 T2 T3
    baryon_val = float(np.real(np.einsum("ijk,lmn,opq,rst,ilor,jmps,knqt->", eps3, eps3, eps3, eps3, T1, T2, T3, optimize=True)))
    expected_baryon = ((6.0 * 6.0) / (3.0**3)) * (a_val**7)
    assert abs(baryon_val - expected_baryon) < 1e-15
    assert baryon_val < 0.0

    # Verify strict negativity of a_3(gamma) for BOTH SU(3) and SO(3) at gamma < 0
    U3 = rand_suN(rng, 3, (40000,))
    O3 = rand_soN(rng, 3, (40000,))
    for grp_mats in (U3, O3):
        re_tr = np.real(np.trace(grp_mats, axis1=-2, axis2=-1))
        for gamma in (-0.5, -1.5):
            w = np.exp(gamma * re_tr)
            a_N = float(np.sum(re_tr * w) / np.sum(w)) / 3.0
            assert a_N < -0.04 and (a_N**7) < 0.0


def test_gauge_invariant_link_rp_channels_and_gaussian_schur() -> None:
    """Verify:
    (a) Channel 1 (c1 != 0): exact U(1) Bessel formula + SU(2) AND SO(3) non-Abelian witnesses;
    (b) Exact 16-loop O(beta^2) Weingarten anti-Hermitian pairing with FULL matrix reconstruction
        (including the (1/N) Tr(A_0) I_N scalar term and Hermitian c0*c3 cancellation) for
        SU(3), SU(4), SU(2), SO(3), SO(4), and Sp(2);
    (c) Exact Gaussian Gauss-law Schur complement M_eff(k)|_{d^perp} >= 0 across d = 3, 4
        including explicit checks of BOTH singular endpoints."""
    from scipy.special import iv

    # (a) Channel 1 exact U(1) integral
    for c0 in (-1.0, 0.0, 1.0, 5.0 / 3.0):
        for c1 in (-1.0 / 12.0, 1.0 / 12.0):
            val = 0.5 * float(iv(1, c1) ** 2) * float(iv(2, c0) - iv(0, c0))
            assert val < -1e-5

    # Channel 1 non-Abelian witness h(A, B, C) = ReTr(A B C) - ReTr(C B A) != 0 in SU(2) AND SO(3)
    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    s3 = np.array([[1, 0], [0, -1]], dtype=complex)
    assert abs(float(np.real(np.trace((1j * s1) @ (1j * s2) @ (1j * s3) - (1j * s3) @ (1j * s2) @ (1j * s1)))) - 4.0) < 1e-12

    # Explicit SO(3) rotations R_x(1), R_y(1), R_z(1)
    c1r, s1r = np.cos(1.0), np.sin(1.0)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, c1r, -s1r], [0.0, s1r, c1r]])
    Ry = np.array([[c1r, 0.0, s1r], [0.0, 1.0, 0.0], [-s1r, 0.0, c1r]])
    Rz = np.array([[c1r, -s1r, 0.0], [s1r, c1r, 0.0], [0.0, 0.0, 1.0]])
    h_so3 = float(np.trace(Rx @ Ry @ Rz) - np.trace(Rz @ Ry @ Rx))
    assert abs(h_so3) > 0.5

    # (b) Exact 16-loop O(beta^2) Weingarten pairing for SU(3), SU(4), SU(2), SO(3), SO(4), Sp(2)
    # checking FULL matrix residual < 1e-14 against -(kappa_G / (4 N^2)) (c2^2 + c3^2) (A0 + (Tr A0 / N) I_N)!
    verts = [(t, x, y) for t in (0, 1) for x in (0, 1) for y in (0, 1)]
    adj = {v: [tuple(1 - v[k] if k == m else v[k] for k in range(3)) for m in range(3)] for v in verts}

    def canon_cyc(cyc: list[tuple[int, int, int]]) -> tuple[tuple[int, int, int], ...]:
        return min(tuple(seq[i:] + seq[:i]) for seq in (cyc, list(reversed(cyc))) for i in range(6))

    cycles6: set[tuple[tuple[int, int, int], ...]] = set()
    for st in verts:
        def dfs(path: list[tuple[int, int, int]]) -> None:
            if len(path) == 6:
                if st in adj[path[-1]]:
                    cycles6.add(canon_cyc(path))
                return
            for nxt in adj[path[-1]]:
                if nxt not in path and nxt > st:
                    dfs(path + [nxt])
        dfs([st])

    edge_map = {
        ((0, 0), (1, 0)): ("a", +1), ((1, 0), (0, 0)): ("a", -1),
        ((1, 0), (1, 1)): ("b", +1), ((1, 1), (1, 0)): ("b", -1),
        ((1, 1), (0, 1)): ("c", +1), ((0, 1), (1, 1)): ("c", -1),
        ((0, 1), (0, 0)): ("d", +1), ((0, 0), (0, 1)): ("d", -1),
    }

    loops_16 = []
    for cyc in sorted(cycles6):
        steps = [tuple(cyc[(i + 1) % 6][k] - cyc[i][k] for k in range(3)) for i in range(6)]
        axes = [next(k for k in range(3) if s[k] != 0) for s in steps]
        dists = sorted(
            min((j - i) % 6, (i - j) % 6)
            for ax in (0, 1, 2)
            for i, j in [[idx for idx, a in enumerate(axes) if a == ax]]
        )
        typ = "c2" if dists == [3, 3, 3] else "c3"
        word = [(cyc[i][0], *edge_map[(cyc[i][1:], cyc[(i + 1) % 6][1:])]) for i in range(6) if cyc[i][0] == cyc[(i + 1) % 6][0]]
        loops_16.append((typ, word))
    # Also include the 4 crossing plaquettes (c0) to verify Hermitian c0*c3 cancellation in A1!
    for nm in ("a", "b", "c", "d"):
        loops_16.append(("c0", [(1, nm, +1), (0, nm, -1)]))

    def inv_word(w: list[tuple[int, str, int]]) -> list[tuple[int, str, int]]:
        return [(sl, nm, -sgn) for (sl, nm, sgn) in reversed(w)]

    def eval_word_pair(
        grp: str,
        N: int,
        J: np.ndarray | None,
        M0: dict[str, np.ndarray],
        w1: list,
        w2: list,
        joint_saturated_only: bool = True,
    ) -> np.ndarray:
        def split_w(w: list) -> tuple[list[tuple[str, int]], list[str], np.ndarray]:
            for r in range(len(w)):
                rot = w[r:] + w[:r]
                s1_idx = [i for i, x in enumerate(rot) if x[0] == 1]
                if s1_idx == list(range(len(s1_idx))):
                    s1 = [(x[1], x[2]) for x in rot[: len(s1_idx)]]
                    s0_names = [x[1] for x in rot[len(s1_idx) :]]
                    X = np.eye(N, dtype=complex)
                    for x in rot[len(s1_idx) :]:
                        mat = M0[x[1]]
                        X = X @ (mat if x[2] == 1 else mat.conj().T)
                    return s1, s0_names, X
            raise RuntimeError("Non-contiguous slice-1 word")

        s1_1, s0_1, X1 = split_w(w1)
        s1_2, s0_2, X2 = split_w(w2)
        names1 = [x[0] for x in s1_1]
        names2 = [x[0] for x in s1_2]
        if set(names1) | set(names2) != {"a", "b", "c", "d"} or len(names1) + len(names2) != 4:
            return np.zeros((N, N), dtype=complex)
        if joint_saturated_only:
            if set(s0_1) | set(s0_2) != {"a", "b", "c", "d"} or len(s0_1) + len(s0_2) != 4:
                return np.zeros((N, N), dtype=complex)

        def link_T(sgn: int) -> np.ndarray:
            T = np.zeros((N, N, N, N), dtype=complex)
            if sgn == -1:
                for p in range(N):
                    for q in range(N):
                        T[p, q, q, p] = 1.0 / N
            elif grp == "SO":
                for p in range(N):
                    for q in range(N):
                        T[p, q, p, q] = 1.0 / N
            elif grp == "Sp":
                assert J is not None
                T = np.einsum("pr,qs->pqrs", J, J) / N
            return T

        pos = {}
        for idx, (nm, sgn) in enumerate(s1_1):
            pos[nm] = (10 + idx, 10 + idx + 1, sgn)
        for idx, (nm, sgn) in enumerate(s1_2):
            pos[nm] = (20 + idx, 20 + idx + 1, sgn)
        args: list = [X1, [10 + len(s1_1), 10], X2, [20 + len(s1_2), 20]]
        for p_idx, nm in enumerate(["a", "b", "c", "d"]):
            r_i, s_i, sgn = pos[nm]
            args.extend([link_T(sgn), [p_idx, p_idx + 1, r_i, s_i]])
        return np.einsum(*args, [0, 4], optimize=True)

    # Verify exact count of ordered joint-saturated 8-edge central pairs == 16 (8 unordered pairs!)
    n_ordered_joint_sat = 0
    for t1, w1 in loops_16:
        for t2, w2 in loops_16:
            s1_a = [x[1] for x in w1 if x[0] == 1]
            s1_b = [x[1] for x in w2 if x[0] == 1]
            s0_a = [x[1] for x in w1 if x[0] == 0]
            s0_b = [x[1] for x in w2 if x[0] == 0]
            if (
                set(s1_a) | set(s1_b) == {"a", "b", "c", "d"}
                and len(s1_a) + len(s1_b) == 4
                and set(s0_a) | set(s0_b) == {"a", "b", "c", "d"}
                and len(s0_a) + len(s0_b) == 4
            ):
                n_ordered_joint_sat += 1
    assert n_ordered_joint_sat == 16

    rng = np.random.default_rng(314)
    c0_v, c2_v, c3_v = 1.3, 0.7, -0.4
    w_map = {"c0": c0_v, "c2": c2_v, "c3": c3_v}
    for grp, N, kappa, sampler in [
        ("SU", 3, 1.0, lambda: rand_suN(rng, 3, ())),
        ("SU", 4, 1.0, lambda: rand_suN(rng, 4, ())),
        ("Sp", 2, 4.0, lambda: rand_spN(rng, 1)),
        ("Sp", 4, 4.0, lambda: rand_spN(rng, 2)),
        ("SO", 3, 4.0, lambda: rand_soN(rng, 3, ())),
        ("SO", 4, 4.0, lambda: rand_soN(rng, 4, ())),
    ]:
        J = None
        if grp == "Sp":
            J = np.zeros((N, N), dtype=complex)
            for i in range(N // 2):
                J[2 * i, 2 * i + 1] = 1.0
                J[2 * i + 1, 2 * i] = -1.0
        M0 = {nm: sampler() for nm in ["a", "b", "c", "d"]}
        P0 = M0["a"] @ M0["b"] @ M0["c"] @ M0["d"]
        A0 = 0.5 * (P0 - P0.conj().T)
        tot_joint_sat = np.zeros((N, N), dtype=complex)
        tot_slice1_sat = np.zeros((N, N), dtype=complex)
        for t1, w1 in loops_16:
            for t2, w2 in loops_16:
                acc_j = np.zeros((N, N), dtype=complex)
                acc_s1 = np.zeros((N, N), dtype=complex)
                for s1 in (w1, inv_word(w1)):
                    for s2 in (w2, inv_word(w2)):
                        acc_j += eval_word_pair(grp, N, J, M0, s1, s2, joint_saturated_only=True)
                        acc_s1 += eval_word_pair(grp, N, J, M0, s1, s2, joint_saturated_only=False)
                wt = 0.125 * w_map[t1] * w_map[t2]
                tot_joint_sat += wt * acc_j
                tot_slice1_sat += wt * acc_s1
        A_joint_sat = 0.5 * (tot_joint_sat - tot_joint_sat.conj().T)
        A_slice1_sat = 0.5 * (tot_slice1_sat - tot_slice1_sat.conj().T)
        pred = -(kappa / (4.0 * N * N)) * (c2_v**2 + c3_v**2) * (A0 + (np.trace(A0) / N) * np.eye(N))
        assert np.linalg.norm(A_joint_sat - pred) < 1e-14
        assert np.linalg.norm(A_slice1_sat - pred) < 1e-14

    # (c) Exact Gaussian Gauss-law Schur complement across d = 3, 4 AND explicit singular endpoint tests
    for d_dim in (3, 4):
        ds = d_dim - 1
        c2_lo = -1.0 / (4 * (d_dim - 2))
        c2_hi = 1.0 / (4 * (d_dim - 1))

        # Singular lower endpoint: sigma_00(pi, 0, ..., 0) == 0 at c2 = -1/(4(d-2))
        D_axis = np.array([4.0] + [0.0] * (ds - 1))
        S_axis = float(np.sum(D_axis))
        sig_axis = S_axis + c2_lo * (4 * (d_dim - 2) * S_axis - S_axis * S_axis + float(np.sum(D_axis * D_axis)))
        assert abs(sig_axis) < 1e-14

        # Singular upper endpoint: M_eff(pi, ..., pi)|_{d^perp} has exact zero eigenvalue at c2 = 1/(4(d-1))
        kv_pi = np.full(ds, np.pi)
        dv_pi = 1.0 - np.exp(1j * kv_pi)
        D_pi = np.abs(dv_pi) ** 2
        S_pi = float(np.sum(D_pi))
        sig_pi = S_pi + c2_hi * (4 * (d_dim - 2) * S_pi - S_pi * S_pi + float(np.sum(D_pi * D_pi)))
        assert sig_pi > 0.1
        v_pi = dv_pi * (1.0 + c2_hi * (4 * (d_dim - 2) - S_pi + D_pi))
        Mxy_pi = np.eye(ds, dtype=complex) + c2_hi * (
            (4 * (d_dim - 2) - 2 * S_pi) * np.eye(ds, dtype=complex) + np.diag(D_pi) + np.outer(dv_pi, np.conj(dv_pi))
        )
        Meff_pi = Mxy_pi - np.outer(v_pi, np.conj(v_pi)) / sig_pi
        u_pi = dv_pi / np.linalg.norm(dv_pi)
        U_pi, _, _ = np.linalg.svd(np.eye(ds, dtype=complex) - np.outer(u_pi, np.conj(u_pi)))
        Q_pi = U_pi[:, : ds - 1]
        eigs_pi = np.linalg.eigvalsh(Q_pi.conj().T @ Meff_pi @ Q_pi)
        assert np.max(np.abs(eigs_pi)) < 1e-13

        # Strictly positive on interior of open interval (c2_lo, c2_hi) across random momenta
        for c2_in in (c2_lo + 1e-3, 0.0, c2_hi - 1e-3):
            for _ in range(250):
                kv = rng.uniform(-np.pi, np.pi, ds)
                dv = 1.0 - np.exp(1j * kv)
                if np.linalg.norm(dv) < 1e-3:
                    continue
                D = np.abs(dv) ** 2
                S_tot = float(np.sum(D))
                sig00 = S_tot + c2_in * (4 * (d_dim - 2) * S_tot - S_tot * S_tot + float(np.sum(D * D)))
                assert sig00 > 0.0
                v = dv * (1.0 + c2_in * (4 * (d_dim - 2) - S_tot + D))
                Mxy = np.eye(ds, dtype=complex) + c2_in * (
                    (4 * (d_dim - 2) - 2 * S_tot) * np.eye(ds, dtype=complex) + np.diag(D) + np.outer(dv, np.conj(dv))
                )
                Meff = Mxy - np.outer(v, np.conj(v)) / sig00
                u_d = dv / np.linalg.norm(dv)
                U_s, _, _ = np.linalg.svd(np.eye(ds, dtype=complex) - np.outer(u_d, np.conj(u_d)))
                Q = U_s[:, : ds - 1]
                eigs = np.linalg.eigvalsh(Q.conj().T @ Meff @ Q)
                assert float(eigs[0]) > 0.0


def test_triple_plaquette_540_coverings_and_exact_mixed_chair_identity() -> None:
    """Build the genuine 4D 3-plaquette geometry (20 vertices, 24 spatial edges), enumerate all
    57 crossing 6-cycles and all 540 exact 6-loop partitions (512 unmixed + 24 mixed=2 + 4 mixed=3),
    and evaluate ALL 540 coverings directly via exact 12-edge Weingarten graph contraction on
    SO(3), SO(4), SU(2), and Sp(2), verifying:
      (a) exact count 512 + 24 + 4 = 540;
      (b) exact unmixed sum == -((c2^2 + c3^2)^3 / N^6) * F_0 (< 1e-13);
      (c) exact vanishing of all 24 mixed=2 coverings (< 1e-13);
      (d) exact mixed=3 sum == +((N -/+ 1)(N -/+ 2)/(8 N^2)) * (c3^6 / N^6) * X (< 1e-13);
      (e) exact algebraic identity X - X_inv = 8 F_0 (< 1e-13)."""
    # 1. Construct the exact 4D 3-plaquette geometry in slices t in {0, 1}:
    #    P1 in (+1, +2), P2 in (-1, +3), P3 in (-2, -3), meeting at origin (0, 0, 0).
    plaq_verts_3d = [
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
        [(0, 0, 0), (-1, 0, 0), (-1, 0, 1), (0, 0, 1)],
        [(0, 0, 0), (0, -1, 0), (0, -1, -1), (0, 0, -1)],
    ]

    def sp_key(u: tuple[int, int, int], v: tuple[int, int, int]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        return (u, v) if u < v else (v, u)

    spatial_verts: set[tuple[int, int, int]] = set()
    spatial_edges_12: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
    edge_to_plaq: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}
    plaq_oriented_edges: list[list[tuple[tuple[tuple[int, int, int], tuple[int, int, int]], int]]] = []
    for p_idx, pv in enumerate(plaq_verts_3d):
        pe = []
        for i in range(4):
            u, v = pv[i], pv[(i + 1) % 4]
            spatial_verts.add(u)
            ek = sp_key(u, v)
            spatial_edges_12.add(ek)
            edge_to_plaq[ek] = p_idx
            pe.append((ek, +1 if u < v else -1))
        plaq_oriented_edges.append(pe)

    assert len(spatial_verts) == 10
    assert len(spatial_edges_12) == 12

    # 20 vertices (t, x, y, z) and 34 undirected edges (24 spatial + 10 temporal)
    verts_20 = sorted((t, x, y, z) for t in (0, 1) for (x, y, z) in spatial_verts)
    adj_20: dict[tuple[int, int, int, int], list[tuple[int, int, int, int]]] = {v: [] for v in verts_20}
    for (u, v) in spatial_edges_12:
        for t in (0, 1):
            vt1, vt2 = (t,) + u, (t,) + v
            adj_20[vt1].append(vt2)
            adj_20[vt2].append(vt1)
    for x, y, z in spatial_verts:
        v0, v1 = (0, x, y, z), (1, x, y, z)
        adj_20[v0].append(v1)
        adj_20[v1].append(v0)

    # Enumerate ALL simple 6-cycles in this 20-vertex graph crossing Pi_{1/2} with 3 distinct axes
    def canon_cyc6(cyc: list[tuple[int, int, int, int]]) -> tuple[tuple[int, int, int, int], ...]:
        return min(tuple(seq[i:] + seq[:i]) for seq in (cyc, list(reversed(cyc))) for i in range(6))

    raw_cycles: set[tuple[tuple[int, int, int, int], ...]] = set()
    for st in verts_20:
        def dfs6(path: list[tuple[int, int, int, int]]) -> None:
            if len(path) == 6:
                if st in adj_20[path[-1]]:
                    raw_cycles.add(canon_cyc6(path))
                return
            for nxt in adj_20[path[-1]]:
                if nxt not in path and nxt > st:
                    dfs6(path + [nxt])
        dfs6([st])

    edge24_list = sorted((t, ek) for t in (0, 1) for ek in spatial_edges_12)
    edge24_idx = {e: i for i, e in enumerate(edge24_list)}
    assert len(edge24_list) == 24

    loops_57 = []
    for cyc in sorted(raw_cycles):
        steps = [tuple(cyc[(i + 1) % 6][k] - cyc[i][k] for k in range(4)) for i in range(6)]
        axes = [next(k for k in range(4) if s[k] != 0) for s in steps]
        # Must cross Pi_{1/2} (2 temporal steps) and span 3 distinct axes (excludes 3 planar c1 rectangles)
        if axes.count(0) != 2 or len(set(axes)) != 3:
            continue
        unique_axes = sorted(set(axes))
        dists = sorted(
            min((j - i) % 6, (i - j) % 6)
            for ax in unique_axes
            for i, j in [[idx for idx, a in enumerate(axes) if a == ax]]
        )
        typ = "c2" if dists == [3, 3, 3] else "c3"
        word = []
        mask = 0
        plaqs_touched: set[int] = set()
        for i in range(6):
            a, b = cyc[i], cyc[(i + 1) % 6]
            if a[0] == b[0]:
                t = a[0]
                u3, v3 = a[1:], b[1:]
                ek = sp_key(u3, v3)
                sgn = +1 if u3 < v3 else -1
                word.append((t, ek, sgn))
                mask |= 1 << edge24_idx[(t, ek)]
                plaqs_touched.add(edge_to_plaq[ek])
        assert len(word) == 4
        loops_57.append({
            "typ": typ,
            "is_mixed": len(plaqs_touched) > 1,
            "mask": mask,
            "word": word,
        })

    assert len(loops_57) == 57
    assert sum(1 for lp in loops_57 if not lp["is_mixed"]) == 48
    assert sum(1 for lp in loops_57 if lp["is_mixed"]) == 9

    # Exact-cover backtracking partitioning all 24 spatial edges into 6 disjoint crossing loops
    edge_to_loops: list[list[int]] = [[] for _ in range(24)]
    for li, lp in enumerate(loops_57):
        m = lp["mask"]
        for ei in range(24):
            if (m >> ei) & 1:
                edge_to_loops[ei].append(li)

    FULL_MASK = (1 << 24) - 1
    exact_covers: list[tuple[int, ...]] = []

    def solve_cover(used_mask: int, chosen: list[int]) -> None:
        if used_mask == FULL_MASK:
            assert len(chosen) == 6
            exact_covers.append(tuple(sorted(chosen)))
            return
        # Pick uncovered edge with fewest compatible loops (MRV heuristic)
        best_e = -1
        best_cands: list[int] = []
        for ei in range(24):
            if not ((used_mask >> ei) & 1):
                cands = [li for li in edge_to_loops[ei] if (loops_57[li]["mask"] & used_mask) == 0]
                if not cands:
                    return
                if best_e == -1 or len(cands) < len(best_cands):
                    best_e = ei
                    best_cands = cands
        for li in best_cands:
            solve_cover(used_mask | loops_57[li]["mask"], chosen + [li])

    solve_cover(0, [])
    # Deduplicate (MRV is deterministic so covers are already unique, verify explicitly)
    unique_covers = sorted(set(exact_covers))
    assert len(unique_covers) == len(exact_covers) == 540

    covers_by_mixed: dict[int, list[tuple[int, ...]]] = {0: [], 2: [], 3: []}
    for cov in unique_covers:
        nm = sum(1 for li in cov if loops_57[li]["is_mixed"])
        assert nm in (0, 2, 3)
        covers_by_mixed[nm].append(cov)
    assert len(covers_by_mixed[0]) == 512
    assert len(covers_by_mixed[2]) == 24
    assert len(covers_by_mixed[3]) == 4

    # 2. Universal exact 12-edge Weingarten graph contractor for ANY of the 540 coverings on SO(N)/Sp(n)
    #    (on SO(N) and Sp(n), ReTr(W) = Tr(W) identically, so each crossing loop has a single orientation).
    def eval_covering_weingarten(
        grp: str,
        N: int,
        J: np.ndarray | None,
        M0: dict[tuple[tuple[int, int, int], tuple[int, int, int]], np.ndarray],
        cov: tuple[int, ...],
    ) -> float:
        I_N = np.eye(N, dtype=complex)
        # Pre-collect slice-1 edge locations inside the 6 action loops (vertex IDs 100 + 4*k + pos)
        action_s1_pos: dict[tuple[tuple[int, int, int], tuple[int, int, int]], tuple[int, int, int]] = {}
        base_adj: dict[int, list[tuple[int, np.ndarray]]] = {}

        def add_e(adj_d: dict[int, list[tuple[int, np.ndarray]]], a: int, b: int, M: np.ndarray) -> None:
            adj_d.setdefault(a, []).append((b, M))
            adj_d.setdefault(b, []).append((a, M.T))

        for k_lp, li in enumerate(cov):
            w = loops_57[li]["word"]
            base_v = 100 + 4 * k_lp
            for pos, (t, ek, sgn) in enumerate(w):
                v_a = base_v + pos
                v_b = base_v + ((pos + 1) % 4)
                if t == 0:
                    mat = M0[ek] if sgn == +1 else M0[ek].conj().T
                    add_e(base_adj, v_a, v_b, mat)
                else:
                    action_s1_pos[ek] = (v_a, v_b, sgn)

        assert len(action_s1_pos) == 12
        inv_N12 = (1.0 / N) ** 12
        total_val = 0.0

        # Sum over the 8 sign choices (s1, s2, s3) in {+1, -1}^3 of F_1 = ReTr(A_1^(1) A_1^(2) A_1^(3))
        for s1 in (+1, -1):
            for s2 in (+1, -1):
                for s3 in (+1, -1):
                    obs_seq: list[tuple[tuple[tuple[int, int, int], tuple[int, int, int]], int]] = []
                    for pe, sgn_p in zip(plaq_oriented_edges, (s1, s2, s3)):
                        if sgn_p == +1:
                            obs_seq.extend(pe)
                        else:
                            obs_seq.extend([(ek, -sg) for ek, sg in reversed(pe)])
                    adj_m = {k: list(v) for k, v in base_adj.items()}
                    for pos, (ek, a_sg) in enumerate(obs_seq):
                        p, q = pos, (pos + 1) % 12
                        r, s, b_sg = action_s1_pos[ek]
                        if a_sg == -b_sg:
                            add_e(adj_m, p, s, I_N)
                            add_e(adj_m, q, r, I_N)
                        elif grp == "SO":
                            add_e(adj_m, p, r, I_N)
                            add_e(adj_m, q, s, I_N)
                        else:
                            assert J is not None
                            add_e(adj_m, p, r, J)
                            add_e(adj_m, q, s, J)

                    visited: set[int] = set()
                    val = inv_N12
                    for st_v in adj_m:
                        if st_v in visited:
                            continue
                        cur = st_v
                        nxt, M_prod = adj_m[cur][0]
                        visited.add(cur)
                        prev = cur
                        cur = nxt
                        while cur != st_v:
                            visited.add(cur)
                            nbrs = adj_m[cur]
                            if len(nbrs) == 2 and nbrs[0][0] == prev and nbrs[1][0] == prev:
                                nxt, M_step = nbrs[1]
                            else:
                                nxt, M_step = nbrs[0] if nbrs[0][0] != prev else nbrs[1]
                            M_prod = M_prod @ M_step
                            prev = cur
                            cur = nxt
                        val *= complex(np.trace(M_prod))
                    total_val += (s1 * s2 * s3 / 8.0) * float(np.real(val))
        return total_val

    rng = np.random.default_rng(512)
    c2_v, c3_v = 0.7, -0.4
    w_typ = {"c2": c2_v, "c3": c3_v}
    for grp, N, sampler, expected_pref in [
        ("SO", 3, lambda: rand_soN(rng, 3, ()), (2.0 * 1.0) / (8.0 * 9.0)),
        ("SO", 4, lambda: rand_soN(rng, 4, ()), (3.0 * 2.0) / (8.0 * 16.0)),
        ("Sp", 2, lambda: rand_spN(rng, 1), (3.0 * 4.0) / (8.0 * 4.0)),
        ("Sp", 4, lambda: rand_spN(rng, 2), (5.0 * 6.0) / (8.0 * 16.0)),
    ]:
        J = None
        if grp == "Sp":
            J = np.zeros((N, N), dtype=complex)
            for i in range(N // 2):
                J[2 * i, 2 * i + 1] = 1.0
                J[2 * i + 1, 2 * i] = -1.0
        M0 = {ek: sampler() for ek in spatial_edges_12}
        P0 = []
        for pe in plaq_oriented_edges:
            M = np.eye(N, dtype=complex)
            for ek, sg in pe:
                M = M @ (M0[ek] if sg == +1 else M0[ek].conj().T)
            P0.append(M)
        P0i = [m.conj().T for m in P0]
        A0 = [0.5 * (m - mi) for m, mi in zip(P0, P0i)]
        F0 = float(np.real(np.trace(A0[0] @ A0[1] @ A0[2])))
        X = float(np.real(
            np.trace(P0i[0] @ P0i[1] @ P0[2]) + np.trace(P0i[0] @ P0i[2] @ P0i[1])
            - np.trace(P0i[0] @ P0i[2] @ P0[1]) + np.trace(P0i[0] @ P0[2] @ P0[1])
        ))
        X_inv = float(np.real(
            np.trace(P0[0] @ P0[1] @ P0i[2]) + np.trace(P0[0] @ P0[2] @ P0[1])
            - np.trace(P0[0] @ P0[2] @ P0i[1]) + np.trace(P0[0] @ P0i[2] @ P0i[1])
        ))
        assert abs((X - X_inv) - 8.0 * F0) < 1e-13

        def cov_weight(cov: tuple[int, ...]) -> float:
            wt = 1.0
            for li in cov:
                wt *= w_typ[loops_57[li]["typ"]]
            return wt

        # Evaluate ALL 512 unmixed, ALL 24 mixed=2, and ALL 4 mixed=3 coverings directly from the 4D DFS!
        sum_unmixed = sum(cov_weight(cov) * eval_covering_weingarten(grp, N, J, M0, cov) for cov in covers_by_mixed[0])
        vals_mixed2 = [cov_weight(cov) * eval_covering_weingarten(grp, N, J, M0, cov) for cov in covers_by_mixed[2]]
        sum_mixed2 = sum(vals_mixed2)
        max_indiv_mixed2 = max(abs(v) for v in vals_mixed2)
        sum_mixed3 = sum(cov_weight(cov) * eval_covering_weingarten(grp, N, J, M0, cov) for cov in covers_by_mixed[3])

        pred_unmixed = -((c2_v**2 + c3_v**2) ** 3 / (N**6)) * F0
        pred_mixed3 = (c3_v**6 / (N**6)) * expected_pref * X
        assert abs(sum_unmixed - pred_unmixed) < 1e-13
        assert abs(sum_mixed2) < 1e-13
        assert max_indiv_mixed2 < 1e-13
        assert abs(sum_mixed3 - pred_mixed3) < 1e-13


def test_ghost_pole_and_gauss_law_3index_quadrature_concordance() -> None:
    """Verify comprehensive schema, parameter, script-SHA256 provenance, and equation concordance
    across certs/interval_cert.json, certs/exact_q_cert.json, and certs/lean_axioms_audit.txt,
    AND independently cross-check the exact 3-index Bessel formulas T_+(k), T_-(k) against direct
    5-angle periodic trapezoidal quadrature on float64-clean instances."""
    root_dir = pathlib.Path(__file__).resolve().parent.parent
    cert_path = root_dir / "certs" / "interval_cert.json"
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    iv_src_sha = hashlib.sha256((root_dir / "src" / "verify_intervals.py").read_bytes()).hexdigest()
    assert cert["provenance"]["source_script"] == "src/verify_intervals.py"
    assert cert["provenance"]["source_script_sha256"] == iv_src_sha
    assert cert["precision"] == {"arb_bits": 256, "mpmath_iv_dps": 85}

    eq_cert = json.loads((root_dir / "certs" / "exact_q_cert.json").read_text(encoding="utf-8"))
    eq_src_sha = hashlib.sha256((root_dir / "src" / "verify_exact_q.py").read_bytes()).hexdigest()
    assert eq_cert["provenance"]["source_script"] == "src/verify_exact_q.py"
    assert eq_cert["provenance"]["source_script_sha256"] == eq_src_sha
    assert eq_cert["ast_audit"] == {"float_literals": 0, "float_complex_calls": 0, "raw_div_ops": 0}
    assert eq_cert["onshell_lw"]["dimensions"]["d3"]["gap_x_rp_minus_x_plus"] == "-1/48"
    assert eq_cert["onshell_lw"]["dimensions"]["d4"]["gap_x_rp_minus_x_plus"] == "1/72"
    assert eq_cert["onshell_lw"]["bianchi_dim6_cubic_sign_su2_iso"]["identity_O2_eq_2O3_minus_4C3"] is True
    assert eq_cert["onshell_lw"]["nonabelian_eom_check"]["bg_2d"]["computed_eom_norm"] == "32"
    assert eq_cert["onshell_lw"]["nonabelian_eom_check"]["bg_3d_iso"]["computed_eom_norm"] == "192"
    assert eq_cert["onshell_lw"]["nonabelian_eom_check"]["bg_3d_aniso"]["computed_eom_norm"] == "1056"
    assert eq_cert["hessian_and_pg_spectrum"]["x_hess_4d"] == "5/48"
    assert eq_cert["gauss_law_crossing_and_weingarten"]["gaussian_schur_B_pg"] == {
        "d3": "EXACT_SYMBOLIC_MATCH_SIGMA_V_AND_M_PG",
        "d4": "EXACT_SYMBOLIC_MATCH_SIGMA_V_AND_M_PG",
    }
    mc_sym = eq_cert["gauss_law_crossing_and_weingarten"]["mixed_chair_symbolic_derivation"]
    assert mc_sym["X_minus_Xinv_eq_8F0_noncomm_verified"] is True
    assert eq_cert["gauss_law_crossing_and_weingarten"]["mixed_chair_gamma_factors"]["SO(3)"] == "1/9"
    assert eq_cert["gauss_law_crossing_and_weingarten"]["mixed_chair_gamma_factors"]["SU(2)=Sp(1)"] == "3/2"
    assert eq_cert["gauss_law_crossing_and_weingarten"]["mixed_chair_gamma_factors"]["Sp(2)"] == "15/16"
    assert eq_cert["ghost_exact_rationals"]["DBW2"]["c0"] == "7669/625"

    lean_audit = (root_dir / "certs" / "lean_axioms_audit.txt").read_text(encoding="utf-8")
    assert "sorryAx" not in lean_audit
    assert "Classical.choice" not in lean_audit
    assert "Lean.ofReduceBool" not in lean_audit
    expected_lean_decls = {
        "ImprovedRP.EdgeSOS.lagrange_3_int",
        "ImprovedRP.EdgeSOS.parallelogram_int",
        "ImprovedRP.EdgeSOS.all_pairs_6",
        "ImprovedRP.EdgeSOS.lw_4d_sos_neg_identity",
        "ImprovedRP.EdgeSOS.lw_4d_sos_pos_identity",
        "ImprovedRP.EdgeSOS.lw_4d_nonneg_neg_halfline",
        "ImprovedRP.EdgeSOS.lw_4d_nonneg_pos_interval",
        "ImprovedRP.EdgeSOS.lw_4d_unique_vacuum_pos",
        "ImprovedRP.EdgeSOS.lw_4d_pi_flux_crystal",
        "ImprovedRP.EdgeSOS.lw_3d_sos_pos_identity",
        "ImprovedRP.EdgeSOS.dimensional_transition_dc4",
        "ImprovedRP.LoopGeometry.plaquette_temporal_span_le_one",
        "ImprovedRP.LoopGeometry.parallelogram_temporal_span_le_one",
        "ImprovedRP.LoopGeometry.chair_temporal_span_le_one",
        "ImprovedRP.LoopGeometry.rectangle_temporal_span",
        "ImprovedRP.LoopGeometry.loop_counts_d3_d4",
        "ImprovedRP.DispersionAndSpectrum.lw_normalization_all_d",
        "ImprovedRP.DispersionAndSpectrum.nonperturbative_collapse_window_4d",
        "ImprovedRP.DispersionAndSpectrum.pg_zone_corner_eigenvalues",
        "ImprovedRP.DispersionAndSpectrum.pg_gaussian_window_and_failure",
        "ImprovedRP.DispersionAndSpectrum.pg_schur_endpoint_bounds",
        "ImprovedRP.DispersionAndSpectrum.symanzik_ghost_cosh_exact",
        "ImprovedRP.DispersionAndSpectrum.zone_corner_4d_dispersion_exact",
        "ImprovedRP.DispersionAndSpectrum.hessian_4d_global_positivity_sos",
        "ImprovedRP.FactorialBreakdown.fact_pos",
        "ImprovedRP.FactorialBreakdown.fact_add_ge_pow",
        "ImprovedRP.FactorialBreakdown.fact_mul_le_fact_add",
        "ImprovedRP.FactorialBreakdown.torus_u1_factorial_dominance",
        "ImprovedRP.FactorialBreakdown.target_minus_3index_triangle_bound",
        "ImprovedRP.FactorialBreakdown.target_minus_order_lower_bound",
        "ImprovedRP.FactorialBreakdown.crossing_loop_count_general_d",
        "ImprovedRP.FactorialBreakdown.mixed_chair_bound_SO",
        "ImprovedRP.FactorialBreakdown.mixed_chair_bound_Sp",
        "ImprovedRP.FactorialBreakdown.mixed_chair_SU2_sign_flip",
        "ImprovedRP.FactorialBreakdown.staggered_zero_action_4d_endpoint",
        "ImprovedRP.FactorialBreakdown.odd_baryon_total_length",
    }
    found_decls = set()
    n_zero_ax = 0
    n_propext_only = 0
    n_propext_quot = 0
    for ln in lean_audit.splitlines():
        if "does not depend on any axioms" in ln:
            found_decls.add(ln.split("'")[1])
            n_zero_ax += 1
        elif "depends on axioms:" in ln:
            found_decls.add(ln.split("'")[1])
            if "[propext, Quot.sound]" in ln:
                n_propext_quot += 1
            elif "[propext]" in ln:
                n_propext_only += 1
    assert found_decls == expected_lean_decls
    assert (n_zero_ax, n_propext_only, n_propext_quot) == (6, 4, 26)
    for name, c1_str, c1_val in [
        ("Symanzik", "-1/12", -1.0 / 12.0),
        ("Iwasaki", "-331/1000", -0.331),
        ("DBW2", "-1761/1250", -1.4088),
    ]:
        g = -c1_val
        row = cert["ghost_pole_thresholds_4d"][name]
        assert row["c1"] == c1_str
        for key in (
            "E_ghost_p0", "E_coll", "p_coll_on_axis",
            "E_edge_pi00_re", "E_edge_pi00_im", "E_corner_pipipi_re", "E_corner_pipipi_im",
        ):
            assert row[key]["overlap_verified"] is True
            assert Decimal(row[key]["lo"]) <= Decimal(row[key]["hi"])
            assert Decimal(row[key]["arb_width"]) >= Decimal(0)
            assert Decimal(row[key]["iv_width"]) >= Decimal(0)

        eg = 0.5 * (float(row["E_ghost_p0"]["lo"]) + float(row["E_ghost_p0"]["hi"]))
        assert abs(np.cosh(eg) - (1.0 + 1.0 / (2.0 * g))) < 1e-8
        ec = 0.5 * (float(row["E_coll"]["lo"]) + float(row["E_coll"]["hi"]))
        assert abs(np.cosh(ec) - (1.0 + 1.0 / (4.0 * g))) < 1e-8
        pc = 0.5 * (float(row["p_coll_on_axis"]["lo"]) + float(row["p_coll_on_axis"]["hi"]))
        assert abs(np.sin(0.5 * pc) ** 2 - (np.sqrt(2.0) - 1.0) / (8.0 * g)) < 1e-8

        er1 = 0.5 * (float(row["E_edge_pi00_re"]["lo"]) + float(row["E_edge_pi00_re"]["hi"]))
        ei1 = 0.5 * (float(row["E_edge_pi00_im"]["lo"]) + float(row["E_edge_pi00_im"]["hi"]))
        X1 = 2.0 * (1.0 - np.cosh(er1 + 1j * ei1))
        assert abs(g * X1 * X1 + X1 + 4.0 * (1.0 + 4.0 * g)) < 1e-8

        er3 = 0.5 * (float(row["E_corner_pipipi_re"]["lo"]) + float(row["E_corner_pipipi_re"]["hi"]))
        ei3 = 0.5 * (float(row["E_corner_pipipi_im"]["lo"]) + float(row["E_corner_pipipi_im"]["hi"]))
        X3 = 2.0 * (1.0 - np.cosh(er3 + 1j * ei3))
        assert abs(g * X3 * X3 + (1.0 + 4.0 * g) * X3 + 12.0 * (1.0 + 8.0 * g)) < 1e-7

    gl = cert["gauss_law_1square_u1_breakdown_inside_gaussian_window"]
    assert gl["A0_k1_B_1_40_ratio_to_B2_over_2"]["overlap_verified"] is True
    assert Decimal("1.0004") < Decimal(gl["A0_k1_B_1_40_ratio_to_B2_over_2"]["lo"]) <= Decimal(gl["A0_k1_B_1_40_ratio_to_B2_over_2"]["hi"]) < Decimal("1.0005")
    cases = gl["cases"]
    assert len(cases) == 2
    expected_meta = [
        ("1/2", "1", "1/20", 6, [14, 18]),
        ("1", "1", "1/20", 12, [26, 33]),
    ]
    for row, (b_s, c0_s, c2_s, ks, box) in zip(cases, expected_meta):
        assert row["beta"] == b_s and row["c0"] == c0_s and row["c2_abs"] == c2_s
        assert row["k_star"] == ks and row["box_Mr_Mp_at_k_star"] == box
        assert row["strictly_negative_sin_correlator_certified"] is True
        assert row["all_lower_k_strictly_lt_1_certified_dual"] is True
        assert set(row["lower_k_ratios"].keys()) == {str(k) for k in range(1, ks)}
        for k_str, k_enc in row["lower_k_ratios"].items():
            assert Decimal(0) < Decimal(k_enc["lo"]) <= Decimal(k_enc["hi"]) < Decimal(1)
        r_star = row["T_plus_over_T_minus_ratio_at_k_star"]
        assert r_star["overlap_verified"] is True
        assert Decimal("1") < Decimal(r_star["lo"]) <= Decimal(r_star["hi"])

    # Direct independent 5D periodic trapezoidal quadrature (zero Bessel code!) on the gauge-reduced
    # 1-square U(1) model (spanning tree fixes all 4 vertical links and a0=b0=c0=0, leaving 5 free angles
    # a1, b1, c1, d1, d0 with P1 = a1 + b1 + c1 + d1 and P0 = d0):
    from scipy.special import iv as scipy_iv

    M_grid = 16
    th = np.linspace(0.0, 2.0 * np.pi, M_grid, endpoint=False)
    a1, b1, c1, d1 = np.meshgrid(th, th, th, th, indexing="ij")
    P1 = a1 + b1 + c1 + d1

    def quad_1sq(A_v: float, B_v: float, ks: tuple[int, ...]) -> dict[int, tuple[float, float, float]]:
        base_A = A_v * (np.cos(a1) + np.cos(b1) + np.cos(c1))
        base_B = B_v * (np.cos(c1 + d1) + np.cos(d1 + a1))
        out = {k: [0.0, 0.0, 0.0] for k in ks}
        for d0_v in th:
            S = base_A + A_v * np.cos(d1 - d0_v) + base_B + B_v * (np.cos(a1 + b1 + d0_v) + np.cos(b1 + c1 + d0_v))
            W = np.exp(S)
            for k in ks:
                out[k][0] += float(np.mean(W * np.cos(k * (P1 + d0_v)))) / M_grid
                out[k][1] += float(np.mean(W * np.cos(k * (P1 - d0_v)))) / M_grid
                out[k][2] += float(np.mean(W * np.sin(k * P1) * np.sin(k * d0_v))) / M_grid
        return {k: (v[0], v[1], v[2]) for k, v in out.items()}

    # (i) Match Layer 3 certified 3-index enclosures at beta = 1/2 (A=0.5, B=0.025) for k = 1, 2
    #     (where T_-(k) >= 5e-7 so float64 has > 9 significant digits; k >= 3 has T_-(k) < 5e-11)
    q_half = quad_1sq(0.5, 0.025, (1, 2))
    row_half = cases[0]
    for k in (1, 2):
        tp_q, tm_q, sin_q = q_half[k]
        r_quad = tp_q / tm_q
        lo_k = float(row_half["lower_k_ratios"][str(k)]["lo"])
        hi_k = float(row_half["lower_k_ratios"][str(k)]["hi"])
        assert abs(r_quad - 0.5 * (lo_k + hi_k)) < 1e-8
        assert sin_q > 0.0

    # (ii) Exact A = 0, B = 0.5, k = 1 quadrature vs 3-index Bessel sum sum_p I_p(B)^2 I_{1-p}(B)^2 (rules out 2x error!)
    q_a0 = quad_1sq(0.0, 0.5, (1,))
    tp_a0_exact = float(sum(scipy_iv(abs(p), 0.5) ** 2 * scipy_iv(abs(1 - p), 0.5) ** 2 for p in range(-12, 13)))
    assert abs(q_a0[1][0] - tp_a0_exact) < 1e-12
    assert q_a0[1][2] < -0.05  # strictly negative <sin(P1) sin(P0)> at A = 0!

    # (iii) Direct float64-clean sign-flip verification at A = 0.8, B = 0.4, k = 2 against exact 3-index Bessel formula
    q_flip = quad_1sq(0.8, 0.4, (2,))
    tp_q2, tm_q2, sin_q2 = q_flip[2]
    assert sin_q2 < -1e-4 and tp_q2 > tm_q2
    IA_f = {n: float(scipy_iv(n, 0.8)) for n in range(25)}
    IB_f = {n: float(scipy_iv(n, 0.4)) for n in range(35)}

    def bessel_3idx(k: int, is_plus: bool) -> float:
        C = 2 * k if is_plus else 0
        c2_i = k if is_plus else 0
        tot = 0.0
        for r1 in range(c2_i - 10, c2_i + 11):
            ia1 = IA_f[abs(k - r1)] * IA_f[abs(k - (C - r1))]
            for r2 in range(c2_i - 10, c2_i + 11):
                ia12 = ia1 * IA_f[abs(k - r2)] * IA_f[abs(k - (C - r2))]
                sb = 0.0
                for p1 in range(-10, 13):
                    p2 = C + p1 - r1 - r2
                    p3 = r2 - p1
                    p4 = r1 - p1
                    if max(abs(p1), abs(p2), abs(p3), abs(p4)) < 34:
                        sb += IB_f[abs(p1)] * IB_f[abs(p2)] * IB_f[abs(p3)] * IB_f[abs(p4)]
                tot += ia12 * sb
        return tot

    assert abs(tp_q2 - bessel_3idx(2, True)) < 1e-12
    assert abs(tm_q2 - bessel_3idx(2, False)) < 1e-12
