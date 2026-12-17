"""Layer 3: Dual rigorous interval arithmetic verification (256-bit Arb + 85-digit mpmath.iv).

Independently encloses in BOTH 256-bit Arb (python-flint) and 85-digit mpmath.iv:
  1. Exact 4D tree-level ghost-pole thresholds E_ghost(0), complex-collision energies E_coll,
     critical on-axis momenta p_c, and complex-conjugate zone-edge / zone-corner ghost poles
     for Symanzik (c1 = -1/12), Iwasaki (c1 = -331/1000), and DBW2 (c1 = -14088/10000).
  2. Exact finite-beta non-perturbative link-RP breakdown T_+(k) > T_-(k) for the strictly
     gauge-invariant 1-square U(1) plaquette-parallelogram model (with full Gauss-law
     integration retained) using the EXACT 3-index Bessel sums with rigorous two-sided
     infinite-series truncation tails on BOTH T_+(k) and T_-(k), certifying EVERY 1 <= k < k*
     has T_+(k)/T_-(k) < 1 and k = k* has T_+(k*)/T_-(k*) > 1 in BOTH libraries.

Asserts nonempty overlap of certified Decimal enclosures from both independent libraries
on every entry and writes outward-rounded bounds (ROUND_FLOOR / ROUND_CEILING) to
certs/interval_cert.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, getcontext, localcontext
from fractions import Fraction

import flint
import mpmath as mp

flint.ctx.prec = 256
mp.mp.dps = 85
mp.iv.dps = 85
getcontext().prec = 100


def dyadic_to_fraction(man: int, exp: int) -> Fraction:
    """Convert an exact dyadic rational man * 2^exp to an exact Python Fraction."""
    if man == 0:
        return Fraction(0)
    if exp >= 0:
        return Fraction(man << exp, 1)
    return Fraction(man, 1 << (-exp))


def arb_bounds_frac(x: flint.arb) -> tuple[Fraction, Fraction]:
    """Return exact rational endpoints (lo, hi) of an Arb ball via exact binary man_exp()."""
    mid = x.mid()
    rad = x.rad()
    assert mid.is_exact() and rad.is_exact()
    mm, me = mid.man_exp()
    rm, re = rad.man_exp()
    mid_q = dyadic_to_fraction(int(mm), int(me))
    rad_q = dyadic_to_fraction(int(rm), int(re))
    assert rad_q >= 0
    return (mid_q - rad_q, mid_q + rad_q)


def iv_bounds_frac(x: mp.iv.mpf) -> tuple[Fraction, Fraction]:
    """Return exact rational endpoints (lo, hi) of an mpmath.iv.mpf via exact binary _mpi_ tuples."""
    a_tup, b_tup = x._mpi_

    def mpf_tup_to_frac(tup: tuple) -> Fraction:
        sign, man, exp, _bc = tup
        q = dyadic_to_fraction(int(man), int(exp))
        return -q if sign else q

    lo_q = mpf_tup_to_frac(a_tup)
    hi_q = mpf_tup_to_frac(b_tup)
    assert lo_q <= hi_q
    return (lo_q, hi_q)


def outward_round_frac(lo_q: Fraction, hi_q: Fraction, digits: int = 10) -> tuple[str, str]:
    """Provably outward-rounded decimal strings at precision 10^(-digits) via exact Euclidean division."""
    scale = 10**digits
    n_lo = (lo_q.numerator * scale) // lo_q.denominator
    n_hi = -((-hi_q.numerator * scale) // hi_q.denominator)
    assert Fraction(n_lo, scale) <= lo_q <= hi_q <= Fraction(n_hi, scale)
    q_fmt = Decimal(10) ** (-digits)
    s_lo = str((Decimal(n_lo) * q_fmt).quantize(q_fmt))
    s_hi = str((Decimal(n_hi) * q_fmt).quantize(q_fmt))
    return (s_lo, s_hi)


def upper_dec_str(val_q: Fraction, sig_digits: int = 30) -> str:
    """Rigorous upward-rounded Decimal string of a non-negative Fraction using ROUND_CEILING."""
    assert val_q >= 0
    if val_q == 0:
        return "0"
    with localcontext() as ctx:
        ctx.prec = sig_digits
        ctx.rounding = ROUND_CEILING
        d = Decimal(val_q.numerator) / Decimal(val_q.denominator)
    return str(d)


def cross_check_enclose(arb_val: flint.arb, iv_val: mp.iv.mpf, digits: int = 10) -> dict:
    a_lo, a_hi = arb_bounds_frac(arb_val)
    m_lo, m_hi = iv_bounds_frac(iv_val)
    inter_lo = max(a_lo, m_lo)
    inter_hi = min(a_hi, m_hi)
    assert inter_lo <= inter_hi, f"Cross-library enclosures disjoint: Arb=[{a_lo},{a_hi}], iv=[{m_lo},{m_hi}]"
    u_lo = min(a_lo, m_lo)
    u_hi = max(a_hi, m_hi)
    r_lo, r_hi = outward_round_frac(u_lo, u_hi, digits=digits)
    return {
        "lo": r_lo,
        "hi": r_hi,
        "arb_width": upper_dec_str(a_hi - a_lo),
        "iv_width": upper_dec_str(m_hi - m_lo),
        "overlap_verified": True,
    }


def iv_asin_rigorous(x: mp.iv.mpf) -> mp.iv.mpf:
    """Rigorous monotone enclosure of arcsin on [0, 1] via mpmath.iv.sin + IVT."""
    assert x.a >= 0 and x.b <= 1

    def inv_sin(y_val: mp.mpf, is_upper: bool) -> mp.mpf:
        t = mp.asin(y_val)
        eps = mp.mpf("1e-70")
        lo = max(mp.mpf(0), t - eps)
        hi = min(mp.pi / 2, t + eps)
        assert mp.iv.sin(mp.iv.mpf([lo, lo])).b <= y_val
        assert mp.iv.sin(mp.iv.mpf([hi, hi])).a >= y_val
        return hi if is_upper else lo

    return mp.iv.mpf([inv_sin(mp.mpf(x.a), False), inv_sin(mp.mpf(x.b), True)])


def iv_arccosh_real(x: mp.iv.mpf) -> mp.iv.mpf:
    """Exact monotone enclosure of arccosh(x) = log(x + sqrt(x^2 - 1)) for x >= 1."""
    assert x.a >= 1
    return mp.iv.log(x + mp.iv.sqrt(x * x - 1))


def complex_arccosh_enclose(
    re_z_arb: flint.arb, im_z_arb: flint.arb, re_z_iv: mp.iv.mpf, im_z_iv: mp.iv.mpf
) -> tuple[dict, dict]:
    """Compute rigorous Re(arccosh(z)) and Im(arccosh(z)) for z = a + i*b with a > 0, b > 0."""
    rp_a = ((re_z_arb + 1) ** 2 + im_z_arb**2).sqrt()
    rm_a = ((re_z_arb - 1) ** 2 + im_z_arb**2).sqrt()
    alpha_a = (rp_a + rm_a) / 2
    beta_a = (rp_a - rm_a) / 2
    er_a = (alpha_a + (alpha_a * alpha_a - 1).sqrt()).log()
    ei_a = beta_a.acos()

    assert ((er_a.cosh() * ei_a.cos()) - re_z_arb).contains(0)
    assert ((er_a.sinh() * ei_a.sin()) - im_z_arb).contains(0)

    rp_i = mp.iv.sqrt((re_z_iv + 1) ** 2 + im_z_iv**2)
    rm_i = mp.iv.sqrt((re_z_iv - 1) ** 2 + im_z_iv**2)
    alpha_i = (rp_i + rm_i) / 2
    beta_i = (rp_i - rm_i) / 2
    er_i = iv_arccosh_real(alpha_i)
    ei_i = mp.iv.pi / 2 - iv_asin_rigorous(beta_i)

    cosh_er_i = (mp.iv.exp(er_i) + mp.iv.exp(-er_i)) / 2
    sinh_er_i = (mp.iv.exp(er_i) - mp.iv.exp(-er_i)) / 2
    assert mp.mpf(0) in (cosh_er_i * mp.iv.cos(ei_i) - re_z_iv)
    assert mp.mpf(0) in (sinh_er_i * mp.iv.sin(ei_i) - im_z_iv)

    return cross_check_enclose(er_a, er_i, 10), cross_check_enclose(ei_a, ei_i, 10)


def arb_bessel_i(n: int, x: flint.arb) -> flint.arb:
    """Rigorous enclosure of I_n(x) for x >= 0 via truncated power series + exact tail bound."""
    half_x = x / 2
    M = max(45, int(float(x.mid()) * 4) + 35)
    hx2 = half_x * half_x
    term = (half_x**n) / flint.arb(math.factorial(n))
    total = term
    for m in range(1, M + 1):
        term = term * hx2 / flint.arb(m * (n + m))
        total = total + term
    q = hx2 / flint.arb((M + 1) * (n + M + 1))
    assert float(q.upper()) < 0.5
    tail_hi = term * q / (flint.arb(1) - q)
    rad_ball = flint.arb(tail_hi.upper() / 2, tail_hi.upper() / 2)
    return total + rad_ball


def iv_bessel_i(n: int, x: mp.iv.mpf) -> mp.iv.mpf:
    """Rigorous enclosure of I_n(x) for x >= 0 in mpmath.iv via truncated series + exact tail."""
    half_x = x / 2
    M = max(45, int(float(x.b) * 4) + 35)
    hx2 = half_x * half_x
    term = (half_x**n) / mp.iv.mpf(math.factorial(n))
    total = term
    for m in range(1, M + 1):
        term = term * hx2 / mp.iv.mpf(m * (n + m))
        total = total + term
    q = hx2 / mp.iv.mpf((M + 1) * (n + M + 1))
    assert float(q.b) < 0.5
    tail_hi = (term * q / (mp.iv.mpf(1) - q)).b
    return total + mp.iv.mpf([mp.mpf(0), tail_hi])


def certify_ghost_poles() -> dict:
    actions = {
        "Symanzik": Fraction(-1, 12),
        "Iwasaki": Fraction(-331, 1000),
        "DBW2": Fraction(-14088, 10000),
    }
    out = {}
    for name, c1 in actions.items():
        g = -c1
        ga = flint.arb(g.numerator) / flint.arb(g.denominator)
        gi = mp.iv.mpf(g.numerator) / mp.iv.mpf(g.denominator)

        cg_a = flint.arb(1) + flint.arb(1) / (2 * ga)
        cg_i = mp.iv.mpf(1) + mp.iv.mpf(1) / (2 * gi)
        eg_a = (cg_a + (cg_a * cg_a - 1).sqrt()).log()
        eg_i = iv_arccosh_real(cg_i)

        cc_a = flint.arb(1) + flint.arb(1) / (4 * ga)
        cc_i = mp.iv.mpf(1) + mp.iv.mpf(1) / (4 * gi)
        ec_a = (cc_a + (cc_a * cc_a - 1).sqrt()).log()
        ec_i = iv_arccosh_real(cc_i)

        s_a = ((flint.arb(2).sqrt() - 1) / (8 * ga)).sqrt()
        s_i = mp.iv.sqrt((mp.iv.sqrt(2) - 1) / (8 * gi))
        pc_a = 2 * s_a.asin()
        pc_i = 2 * iv_asin_rigorous(s_i)

        P1_a = 4 * (1 + 4 * ga)
        P1_i = 4 * (1 + 4 * gi)
        im1_a = (4 * ga * P1_a - 1).sqrt() / (4 * ga)
        im1_i = mp.iv.sqrt(4 * gi * P1_i - 1) / (4 * gi)
        er1, ei1 = complex_arccosh_enclose(cc_a, im1_a, cc_i, im1_i)

        re3_a = flint.arb(1) + (1 + 4 * ga) / (4 * ga)
        re3_i = mp.iv.mpf(1) + (1 + 4 * gi) / (4 * gi)
        disc3_a = 48 * ga * (1 + 8 * ga) - (1 + 4 * ga) ** 2
        disc3_i = 48 * gi * (1 + 8 * gi) - (1 + 4 * gi) ** 2
        im3_a = disc3_a.sqrt() / (4 * ga)
        im3_i = mp.iv.sqrt(disc3_i) / (4 * gi)
        er3, ei3 = complex_arccosh_enclose(re3_a, im3_a, re3_i, im3_i)

        out[name] = {
            "c1": str(c1),
            "E_ghost_p0": cross_check_enclose(eg_a, eg_i, 10),
            "E_coll": cross_check_enclose(ec_a, ec_i, 10),
            "p_coll_on_axis": cross_check_enclose(pc_a, pc_i, 10),
            "E_edge_pi00_re": er1,
            "E_edge_pi00_im": ei1,
            "E_corner_pipipi_re": er3,
            "E_corner_pipipi_im": ei3,
        }
    return out


def certify_gauss_law_1square_bessel_breakdown() -> dict:
    """Certify exact minimal mode k*(beta) where <sin(k P_1) sin(k P_0)> = (T_-(k) - T_+(k))/(2Z) < 0
    on the strictly gauge-invariant 1-square U(1) plaquette-parallelogram model (with full Gauss-law
    integration retained) strictly inside the 4D Gaussian positive window (c0 = 1, c2 = +/- 1/20).

    Exact 3-index Gauss-law Fourier sums (with p1 + p2 + p3 + p4 = C, C = 2k for T_+ and C = 0 for T_-):
      Setting r1 = p1 + p4, r2 = p1 + p3 (so p4 = r1 - p1, p3 = r2 - p1, p2 = C + p1 - r1 - r2):
        T_+(k) = sum_{r1, r2 in Z} I_{k-r1}(A)^2 I_{k-r2}(A)^2
                 * sum_{p1 in Z} I_{p1}(B) I_{2k+p1-r1-r2}(B) I_{r2-p1}(B) I_{r1-p1}(B),
        T_-(k) = sum_{r1, r2 in Z} I_{k-r1}(A) I_{k+r1}(A) I_{k-r2}(A) I_{k+r2}(A)
                 * sum_{p1 in Z} I_{p1}(B) I_{p1-r1-r2}(B) I_{r2-p1}(B) I_{r1-p1}(B).

    Rigorous two-sided infinite-series truncation tails on BOTH T_+(k) and T_-(k):
      We sum over the box |r1 - c2| <= Mr, |r2 - c2| <= Mr, |p1 - c4| <= Mp (where c2 = C//2, c4 = C//4).
      Using sum_{m in Z} I_m(x) = e^x and I_m(x) <= (x/2)^{|m|} e^{x^2/4} / |m|!:
        - For |r1 - c2| > Mr (and identically for |r2 - c2| > Mr):
            for T_+ (c2 = k): |k - r1| >= Mr + 1 => sum_{|r1-k|>Mr} I_{k-r1}(A)^2 <= 2 * tail_sq(Mr+1, A)
            for T_- (c2 = 0): max(|k - r1|, |k + r1|) = |r1| + k >= Mr + 1 + k, while min(|k - r1|, |k + r1|) >= max(0, Mr + 1 - k) =: m_lo;
            since I_m(A) is strictly decreasing in m >= 0 for A > 0 (term-by-term for 0 < A <= 2),
            I_{|k-r1|}(A) I_{|k+r1|}(A) <= I_{m_lo}(A) * I_{|r1|+k}(A), so sum_{|r1|>Mr} <= 2 * I_{m_lo}(A) * tail_1(Mr+1+k, A).
          Multiplying by e^{2A} (sum over r2) * e^{4B} (sum over p1, p2, p3, p4) bounds the r1- and r2-tails.
        - For |p1 - c4| > Mp: |p1| >= Mp + 1 - c4 =: Np => sum_{|p1-c4|>Mp} I_{|p1|}(B) <= 2 * tail_1(Np, B).
          Multiplying by e^{4A} (sum over r1, r2) * e^{3B} (sum over remaining 3 B-factors) bounds the p1-tail.
      Since all summands are non-negative, [S_box, S_box + Tail] is a 100% rigorous enclosure of the
      true infinite 3-index sum for BOTH T_+(k) and T_-(k)!
    """
    cases = [
        (Fraction(1, 2), Fraction(1, 1), Fraction(1, 20), 6),
        (Fraction(1, 1), Fraction(1, 1), Fraction(1, 20), 12),
    ]
    rows = []

    def tail1_arb(N: int, x: flint.arb) -> flint.arb:
        """Rigorous upper bound on sum_{m >= N} I_m(x) for x >= 0."""
        assert N >= 1
        hx = x / 2
        q = hx / flint.arb(N + 1)
        assert float(q.upper()) < 0.5
        return (hx**N) * ((x * x / 4).exp()) / (flint.arb(math.factorial(N)) * (flint.arb(1) - q))

    def tail1_iv(N: int, x: mp.iv.mpf) -> mp.iv.mpf:
        assert N >= 1
        hx = x / 2
        q = hx / mp.iv.mpf(N + 1)
        assert float(q.b) < 0.5
        return (hx**N) * mp.iv.exp(x * x / 4) / (mp.iv.mpf(math.factorial(N)) * (mp.iv.mpf(1) - q))

    def tailsq_arb(N: int, x: flint.arb) -> flint.arb:
        """Rigorous upper bound on sum_{m >= N} I_m(x)^2 for x >= 0."""
        assert N >= 1
        hx = x / 2
        q = (hx * hx) / flint.arb((N + 1) * (N + 1))
        assert float(q.upper()) < 0.5
        fn = flint.arb(math.factorial(N))
        return (hx ** (2 * N)) * ((x * x / 2).exp()) / (fn * fn * (flint.arb(1) - q))

    def tailsq_iv(N: int, x: mp.iv.mpf) -> mp.iv.mpf:
        assert N >= 1
        hx = x / 2
        q = (hx * hx) / mp.iv.mpf((N + 1) * (N + 1))
        assert float(q.b) < 0.5
        fn = mp.iv.mpf(math.factorial(N))
        return (hx ** (2 * N)) * mp.iv.exp(x * x / 2) / (fn * fn * (mp.iv.mpf(1) - q))

    # First verify the exact A=0, k=1 low-order identity T_+(1)|_{A=0} = B^2/2 + O(B^4) (eliminating any 2x error!)
    B0_a = flint.arb(1) / flint.arb(40)
    B0_i = mp.iv.mpf(1) / mp.iv.mpf(40)
    IB0_a = [arb_bessel_i(n, B0_a) for n in range(30)]
    IB0_i = [iv_bessel_i(n, B0_i) for n in range(30)]
    tp_a0_a = sum((IB0_a[abs(p)] ** 2 * IB0_a[abs(1 - p)] ** 2 for p in range(-15, 16)), flint.arb(0))
    tp_a0_i = sum((IB0_i[abs(p)] ** 2 * IB0_i[abs(1 - p)] ** 2 for p in range(-15, 16)), mp.iv.mpf(0))
    t0_tail_a = flint.arb(2) * (B0_a * 3).exp() * tail1_arb(15, B0_a)
    t0_tail_i = mp.iv.mpf(2) * mp.iv.exp(B0_i * 3) * tail1_iv(15, B0_i)
    tp_a0_a = tp_a0_a + flint.arb(t0_tail_a.upper() / 2, t0_tail_a.upper() / 2)
    tp_a0_i = tp_a0_i + mp.iv.mpf([mp.mpf(0), t0_tail_i.b])
    ratio_a0_a = tp_a0_a / (B0_a * B0_a / 2)
    ratio_a0_i = tp_a0_i / (B0_i * B0_i / 2)
    a0_check_enc = cross_check_enclose(ratio_a0_a, ratio_a0_i, 8)
    assert Decimal("1.0004") < Decimal(a0_check_enc["lo"]) and Decimal(a0_check_enc["hi"]) < Decimal("1.0005")

    for beta, c0, c2, k_star in cases:
        A_f = beta * c0
        B_f = beta * c2
        Aa = flint.arb(A_f.numerator) / flint.arb(A_f.denominator)
        Ba = flint.arb(B_f.numerator) / flint.arb(B_f.denominator)
        Ai = mp.iv.mpf(A_f.numerator) / mp.iv.mpf(A_f.denominator)
        Bi = mp.iv.mpf(B_f.numerator) / mp.iv.mpf(B_f.denominator)

        # Adaptive per-k box sizes chosen so rigorous analytic tails are << 10^{-14} * T_-(k)
        # while keeping both Arb256 and mpmath.iv85 fast (< 10s total).
        max_nA = 70
        max_nB = 130
        IA_a = [arb_bessel_i(n, Aa) for n in range(max_nA + 1)]
        IB_a = [arb_bessel_i(n, Ba) for n in range(max_nB + 1)]
        IA_i = [iv_bessel_i(n, Ai) for n in range(max_nA + 1)]
        IB_i = [iv_bessel_i(n, Bi) for n in range(max_nB + 1)]

        exp2A_a = (2 * Aa).exp()
        exp4A_a = (4 * Aa).exp()
        exp3B_a = (3 * Ba).exp()
        exp4B_a = (4 * Ba).exp()

        exp2A_i = mp.iv.exp(2 * Ai)
        exp4A_i = mp.iv.exp(4 * Ai)
        exp3B_i = mp.iv.exp(3 * Bi)
        exp4B_i = mp.iv.exp(4 * Bi)

        def box_sizes(k: int) -> tuple[int, int]:
            Mr = max(12, 2 * k + 2)
            Mp = max(12, (k // 2) + 2 * k + 3)
            return Mr, Mp

        def eval_T_arb(k: int, is_plus: bool) -> flint.arb:
            Mr, Mp = box_sizes(k)
            C = 2 * k if is_plus else 0
            c2_idx = k if is_plus else 0
            c4_idx = k // 2 if is_plus else 0
            tot = flint.arb(0)
            # Exploit exact r1 <-> r2 symmetry (2x speedup)
            for r1 in range(c2_idx - Mr, c2_idx + Mr + 1):
                ia1 = IA_a[abs(k - r1)] * IA_a[abs(k - (C - r1))]
                for r2 in range(r1, c2_idx + Mr + 1):
                    ia12 = ia1 * IA_a[abs(k - r2)] * IA_a[abs(k - (C - r2))]
                    sb = flint.arb(0)
                    for p1 in range(c4_idx - Mp, c4_idx + Mp + 1):
                        p2 = C + p1 - r1 - r2
                        p3 = r2 - p1
                        p4 = r1 - p1
                        sb += IB_a[abs(p1)] * IB_a[abs(p2)] * IB_a[abs(p3)] * IB_a[abs(p4)]
                    term = ia12 * sb
                    tot += term if r1 == r2 else (term + term)
            # Rigorous two-sided upper tail bound (all omitted terms >= 0)
            if is_plus:
                tail_r = flint.arb(4) * tailsq_arb(Mr + 1, Aa) * exp2A_a * exp4B_a
            else:
                # For |r1| >= Mr + 1 > k: min(|k-r1|, |k+r1|) >= Mr + 1 - k and max = |r1| + k >= Mr + 1 + k
                m_lo = max(0, Mr + 1 - k)
                tail_r = flint.arb(4) * IA_a[m_lo] * tail1_arb(Mr + 1 + k, Aa) * exp2A_a * exp4B_a
            Np = Mp + 1 - c4_idx
            tail_p = flint.arb(2) * tail1_arb(Np, Ba) * exp4A_a * exp3B_a
            tail_hi = (tail_r + tail_p).upper()
            return tot + flint.arb(tail_hi / 2, tail_hi / 2)

        def eval_T_iv(k: int, is_plus: bool) -> mp.iv.mpf:
            Mr, Mp = box_sizes(k)
            C = 2 * k if is_plus else 0
            c2_idx = k if is_plus else 0
            c4_idx = k // 2 if is_plus else 0
            tot = mp.iv.mpf(0)
            for r1 in range(c2_idx - Mr, c2_idx + Mr + 1):
                ia1 = IA_i[abs(k - r1)] * IA_i[abs(k - (C - r1))]
                for r2 in range(r1, c2_idx + Mr + 1):
                    ia12 = ia1 * IA_i[abs(k - r2)] * IA_i[abs(k - (C - r2))]
                    sb = mp.iv.mpf(0)
                    for p1 in range(c4_idx - Mp, c4_idx + Mp + 1):
                        p2 = C + p1 - r1 - r2
                        p3 = r2 - p1
                        p4 = r1 - p1
                        sb += IB_i[abs(p1)] * IB_i[abs(p2)] * IB_i[abs(p3)] * IB_i[abs(p4)]
                    term = ia12 * sb
                    tot += term if r1 == r2 else (term + term)
            if is_plus:
                tail_r = mp.iv.mpf(4) * tailsq_iv(Mr + 1, Ai) * exp2A_i * exp4B_i
            else:
                m_lo = max(0, Mr + 1 - k)
                tail_r = mp.iv.mpf(4) * IA_i[m_lo] * tail1_iv(Mr + 1 + k, Ai) * exp2A_i * exp4B_i
            Np = Mp + 1 - c4_idx
            tail_p = mp.iv.mpf(2) * tail1_iv(Np, Bi) * exp4A_i * exp3B_i
            tail_hi = (tail_r + tail_p).b
            return tot + mp.iv.mpf([mp.mpf(0), tail_hi])

        Mr_star, Mp_star = box_sizes(k_star)

        # Certify EVERY 1 <= k < k_star has T_+(k)/T_-(k) < 1 in BOTH Arb256 and mpmath.iv85!
        prev_ratios = {}
        for k_prev in range(1, k_star):
            tp_pa = eval_T_arb(k_prev, True)
            tm_pa = eval_T_arb(k_prev, False)
            tp_pi = eval_T_iv(k_prev, True)
            tm_pi = eval_T_iv(k_prev, False)
            r_pa = tp_pa / tm_pa
            r_pi = tp_pi / tm_pi
            assert float(r_pa.upper()) < 1.0, f"Arb failed k={k_prev} < k*={k_star}"
            assert float(r_pi.b) < 1.0, f"mpmath.iv failed k={k_prev} < k*={k_star}"
            enc_p = cross_check_enclose(r_pa, r_pi, 8)
            assert Decimal(enc_p["hi"]) < Decimal("1")
            prev_ratios[str(k_prev)] = {"lo": enc_p["lo"], "hi": enc_p["hi"]}

        # Certify k = k_star has T_+(k*)/T_-(k*) > 1 in BOTH libraries!
        tp_a = eval_T_arb(k_star, True)
        tm_a = eval_T_arb(k_star, False)
        tp_i = eval_T_iv(k_star, True)
        tm_i = eval_T_iv(k_star, False)
        ratio_a = tp_a / tm_a
        ratio_i = tp_i / tm_i
        assert float(ratio_a.lower()) > 1.0
        assert float(ratio_i.a) > 1.0

        enc = cross_check_enclose(ratio_a, ratio_i, 8)
        assert Decimal(enc["lo"]) > Decimal("1")
        rows.append(
            {
                "beta": str(beta),
                "c0": str(c0),
                "c2_abs": str(c2),
                "k_star": k_star,
                "box_Mr_Mp_at_k_star": [Mr_star, Mp_star],
                "all_lower_k_strictly_lt_1_certified_dual": True,
                "lower_k_ratios": prev_ratios,
                "T_plus_over_T_minus_ratio_at_k_star": enc,
                "strictly_negative_sin_correlator_certified": True,
            }
        )
    return {
        "A0_k1_B_1_40_ratio_to_B2_over_2": a0_check_enc,
        "cases": rows,
    }


def main() -> None:
    this_file = pathlib.Path(__file__).resolve()
    src_sha256 = hashlib.sha256(this_file.read_bytes()).hexdigest()
    cert = {
        "provenance": {
            "source_script": "src/verify_intervals.py",
            "source_script_sha256": src_sha256,
            "python_version": sys.version.split()[0],
            "python_flint_version": getattr(flint, "__version__", "unknown"),
            "mpmath_version": mp.__version__,
        },
        "precision": {"arb_bits": 256, "mpmath_iv_dps": 85},
        "ghost_pole_thresholds_4d": certify_ghost_poles(),
        "gauss_law_1square_u1_breakdown_inside_gaussian_window": certify_gauss_law_1square_bessel_breakdown(),
    }
    out_path = this_file.parent.parent / "certs" / "interval_cert.json"
    payload = json.dumps(cert, indent=2) + "\n"
    if "--check" in sys.argv:
        existing_text = out_path.read_text(encoding="utf-8")
        existing_obj = json.loads(existing_text)
        assert existing_obj["provenance"]["source_script_sha256"] == src_sha256, "Source script SHA-256 mismatch!"
        for k, v in cert.items():
            if k != "provenance":
                assert existing_obj[k] == v, f"Certificate mathematical mismatch in section {k}!"
        mode = "byte-for-byte match" if existing_text == payload else "exact mathematical + source-SHA256 match"
        print(f"LAYER 3 INTERVALS CHECK PASS: {mode} with {out_path}")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8", newline="\n")
    print(f"LAYER 3 INTERVALS PASS: wrote {out_path}")
    for name, d in cert["ghost_pole_thresholds_4d"].items():
        print(
            f"  {name:10s}: E_ghost(0) in [{d['E_ghost_p0']['lo']}, {d['E_ghost_p0']['hi']}], "
            f"E_coll in [{d['E_coll']['lo']}, {d['E_coll']['hi']}], "
            f"p_c in [{d['p_coll_on_axis']['lo']}, {d['p_coll_on_axis']['hi']}], "
            f"E(pi,pi,pi)={d['E_corner_pipipi_re']['lo']} +/- {d['E_corner_pipipi_im']['lo']} i"
        )
    gl = cert["gauss_law_1square_u1_breakdown_inside_gaussian_window"]
    print(f"  A=0 k=1 B=1/40 ratio to B^2/2: [{gl['A0_k1_B_1_40_ratio_to_B2_over_2']['lo']}, {gl['A0_k1_B_1_40_ratio_to_B2_over_2']['hi']}]")
    for row in gl["cases"]:
        r = row["T_plus_over_T_minus_ratio_at_k_star"]
        print(
            f"  Gauss-law 1-sq U(1) 3-index beta={row['beta']} k*={row['k_star']} (all 1..{row['k_star']-1} < 1 dual-certified): "
            f"T_+/T_- in [{r['lo']}, {r['hi']}] > 1"
        )


if __name__ == "__main__":
    main()
