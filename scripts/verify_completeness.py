#!/usr/bin/env python3
"""Numerical checks of the completeness proposition (when CPF's proxies are exactly complete).

  .venv/bin/python scripts/verify_completeness.py | tee results/verify_completeness.log

(a) Linear factor model, k = 3, Gaussian content and noise, style = a 5-dimensional subspace that overlaps the signal.
    Population algebra (no sampling): rank of Cov(W~, L) for CCA (ridge 0, 0.1, 1) and PCA proxies of dimension
    d = 1..5 at style multipliers 0, 8, 64, and the population limit of proximal 2SLS (true effect 1).  Prediction:
    complete, and 2SLS unbiased, exactly when d >= k, for every style and ridge; PCA fails under dominant style.
(b) Discrete confounder, K = 4 states, Gaussian emissions with a shared covariance and style.  Population algebra:
    sufficiency of the top-d linear canonical variates (the K - 1 discriminant directions Sigma^{-1}(mu_l - mu_K) inside
    their span), the moment rank sigma_min[1, E(W~ | L)], and Monte Carlo proximal 2SLS (n = 10^6).  Prediction: exact
    for d >= K - 1, not for d = K - 2.
(c) Necessity: two states share the outcome-side law.  No compression -- CCA of any d, PCA, random projections, the raw
    modality itself -- has a full-rank moment matrix.
(d) Continuous confounder, nonlinear emissions.  CCA on a growing polynomial dictionary: the share of the information
    about L, L^2, L^3 that the full dictionary carries and the top-d variates keep.  Prediction: below 1 at every
    finite d, rising towards 1 (completeness in the limit, not exactly).
"""
from __future__ import annotations

import numpy as np
from numpy.linalg import eigh, matrix_rank, pinv, svd

RNG = np.random.default_rng(20261102)
FAILS: list[str] = []


def check(ok: bool, msg: str):
    print(("  PASS " if ok else "  FAIL ") + msg)
    if not ok:
        FAILS.append(msg)


def isqrt(S):
    e, U = eigh(S)
    return U @ np.diag(e ** -0.5) @ U.T


def cca_dirs(Szz, Sww, Szw, d, lam=0.0):
    Iz, Iw = isqrt(Szz + lam * np.eye(len(Szz))), isqrt(Sww + lam * np.eye(len(Sww)))
    G, s, Ht = svd(Iz @ Szw @ Iw)
    return Iz @ G[:, :d], Iw @ Ht.T[:, :d], s


def pca_dirs(S, d):
    e, U = eigh(S)
    return U[:, ::-1][:, :d]


def tsls_limit(C):
    """Population 2SLS of Y on (A, W~) with instruments (A, Z~); C = dict of covariance blocks.  Returns (tau limit,
    whether tau is unique: the A-component of the null space of the moment matrix vanishes)."""
    za, wa = C["za"].reshape(-1, 1), C["wa"].reshape(-1, 1)
    aa = np.array([[C["aa"]]])
    I_I = np.block([[aa, za.T], [za, C["zz"]]])                          # E[I I'], instruments I = (A, Z~)
    R_I = np.block([[aa, za.T], [wa, C["wz"]]])                          # E[R I'], regressors R = (A, W~)
    I_Y = np.concatenate([[C["ay"]], np.ravel(C["zy"])])
    M = R_I @ np.linalg.solve(I_I, R_I.T)
    th = pinv(M) @ R_I @ np.linalg.solve(I_I, I_Y)
    _, s, Vt = svd(M)
    null = Vt[s < 1e-10 * s[0]]
    return th[0], (len(null) == 0 or np.max(np.abs(null[:, 0])) < 1e-8)


# ---------------------------------------------------------------------------------------------------------------------
def part_a():
    print("== (a) linear factor model, k = 3: completeness iff d >= k, for every style and ridge")
    k, p, ns = 3, 60, 5
    Lz, Lw = RNG.standard_normal((p, k)), RNG.standard_normal((p, k))
    Vz, Vw = RNG.standard_normal((p, ns)), RNG.standard_normal((p, ns))
    pi, b, tau = np.array([1.0, 0.6, -0.4]), np.array([1.0, -0.5, 0.8]), 1.0
    for s in (0.0, 8.0, 64.0):
        Pz, Pw = np.eye(p) + s * Vz @ Vz.T / ns, np.eye(p) + s * Vw @ Vw.T / ns
        Szz, Sww, Szw = Lz @ Lz.T + Pz, Lw @ Lw.T + Pw, Lz @ Lw.T
        out = []
        for name, lam in (("CCA", 0.0), ("CCA ridge .1", 0.1), ("CCA ridge 1", 1.0), ("PCA", None)):
            ranks, sig, bias, uniq = [], [], [], []
            for d in range(1, 6):
                if lam is None:
                    Tz, Tw = pca_dirs(Szz, d), pca_dirs(Sww, d)
                else:
                    Tz, Tw, _ = cca_dirs(Szz, Sww, Szw, d, lam)
                Cw = Tw.T @ Lw                                   # Cov(W~, L), d x k
                sv = svd(Cw, compute_uv=False)
                ranks.append(int((sv > 1e-9 * max(sv[0], 1e-300)).sum()))
                sig.append(sv[min(d, k) - 1] / np.sqrt(np.trace(Tw.T @ Sww @ Tw) / d))   # smallest relevant, scaled
                C = {"aa": pi @ pi + 1.0, "za": Tz.T @ Lz @ pi, "zz": Tz.T @ Szz @ Tz, "wa": Tw.T @ Lw @ pi,
                     "wz": Tw.T @ Lw @ Lz.T @ Tz, "ay": tau * (pi @ pi + 1.0) + pi @ b, "zy": Tz.T @ Lz @ (tau * pi + b)}
                t, u = tsls_limit(C)
                bias.append(t - tau)
                uniq.append(u)
            out.append((name, ranks, sig, bias, uniq))
            print(f"  style {s:4.0f}  {name:13s} rank Cov(W~,L) d=1..5: {ranks}  2SLS bias: "
                  + " ".join(f"{x:+.2e}" for x in bias))
        for name, ranks, sig, bias, uniq in out:
            if name.startswith("CCA"):
                check(ranks == [1, 2, 3, 3, 3] and all(abs(x) < 1e-8 for x in bias[2:]) and all(abs(x) > 1e-3 for x in bias[:2])
                      and all(uniq[2:]),
                      f"style {s:g}, {name}: complete and 2SLS exactly unbiased iff d >= 3 (bias d=1,2: {bias[0]:+.3f}, {bias[1]:+.3f})")
        pca = out[-1]
        if s >= 64:
            check(max(pca[2]) < 0.05 * min(out[0][2][2:]), f"style {s:g}: PCA proxies nearly incomplete "
                  f"(scaled sigma_min {max(pca[2]):.3g} vs CCA {min(out[0][2][2:]):.3g}), 2SLS bias at d=5 {pca[3][4]:+.3f}")


# ---------------------------------------------------------------------------------------------------------------------
def gauss_mixture(K, p, sep, s, ns, same=None):
    mu = RNG.standard_normal((K, p)) * sep
    if same is not None:                       # two states share the law (necessity check)
        mu[same[1]] = mu[same[0]]
    V = RNG.standard_normal((p, ns))
    return mu, np.eye(p) + s * V @ V.T / ns


def part_b():
    print("== (b) discrete confounder, K = 4: exact sufficiency and completeness iff d >= K - 1")
    K, p, s, ns = 4, 40, 16.0, 5
    pl = np.full(K, 1 / K)
    muz, Sz = gauss_mixture(K, p, 0.6, s, ns)
    muw, Sw = gauss_mixture(K, p, 0.6, s, ns)
    cz, cw = muz - pl @ muz, muw - pl @ muw
    Szz, Sww, Szw = Sz + cz.T @ np.diag(pl) @ cz, Sw + cw.T @ np.diag(pl) @ cw, cz.T @ np.diag(pl) @ cw
    disc = np.linalg.solve(Sw, (muw[:-1] - muw[-1]).T)                 # the K - 1 discriminant directions
    gL, a_L, tau = np.array([1.0, -1.0, 2.0, 0.0]), np.array([1.0, -0.8, 0.6, -0.2]), 1.0
    for d in (K - 2, K - 1, K):
        Tz, Tw, sv = cca_dirs(Szz, Sww, Szw, d)
        # sufficiency: the discriminants lie in span(Tw) <=> the posterior P(L | M_w) is a function of W~
        Q, _ = np.linalg.qr(Tw)
        resid = np.linalg.norm(disc - Q @ (Q.T @ disc)) / np.linalg.norm(disc)   # discriminants outside span(Tw)
        mom = np.column_stack([np.ones(K), muw @ Tw])                     # [1, E(W~ | L = l)]
        # Monte Carlo proximal 2SLS, n = 10^6
        n = 1_000_000
        L = RNG.integers(0, K, n)
        A = a_L[L] + RNG.standard_normal(n)
        Y = tau * A + gL[L] + RNG.standard_normal(n)
        cholz, cholw = np.linalg.cholesky(Sz), np.linalg.cholesky(Sw)
        Zt = (muz[L] + RNG.standard_normal((n, p)) @ cholz.T) @ Tz
        Wt = (muw[L] + RNG.standard_normal((n, p)) @ cholw.T) @ Tw
        Ri = np.column_stack([np.ones(n), A, Wt]); Ii = np.column_stack([np.ones(n), A, Zt])
        Rh = Ii @ np.linalg.lstsq(Ii, Ri, rcond=None)[0]
        t = np.linalg.lstsq(Rh, Y, rcond=None)[0][1]
        print(f"  d={d}: nonzero canonical corr {np.sum(sv > 1e-10)} ({', '.join(f'{x:.3f}' for x in sv[:K])}); "
              f"discriminants outside span(W~) {resid:.2e}; rank [1, E(W~|L)] {matrix_rank(mom)}/{K}; 2SLS bias {t - tau:+.4f}")
        if d >= K - 1:
            check(resid < 1e-10 and matrix_rank(mom) == K and abs(t - tau) < 0.02,
                  f"d={d} >= K-1: W~ sufficient (residual {resid:.1e}), moment matrix full rank, 2SLS bias {t - tau:+.4f}")
        else:
            check(resid > 1e-3 and matrix_rank(mom) < K and abs(t - tau) > 0.02,      # Monte Carlo SE ~0.003 at n = 10^6
                  f"d={d} < K-1: not sufficient (residual {resid:.2f}), moment rank {matrix_rank(mom)} < {K}, 2SLS bias {t - tau:+.3f}")


def part_c():
    print("== (c) necessity: two states share the outcome-side law -> no compression is complete")
    K, p = 4, 40
    muw, Sw = gauss_mixture(K, p, 0.6, 16.0, 5, same=(1, 2))
    muz, Sz = gauss_mixture(K, p, 0.6, 16.0, 5)
    pl = np.full(K, 1 / K)
    cz, cw = muz - pl @ muz, muw - pl @ muw
    Szz, Sww, Szw = Sz + cz.T @ np.diag(pl) @ cz, Sw + cw.T @ np.diag(pl) @ cw, cz.T @ np.diag(pl) @ cw
    worst = 0.0
    maps = {f"CCA d={d}": cca_dirs(Szz, Sww, Szw, d)[1] for d in (1, 3, 5, 10)}
    maps.update({f"PCA d={d}": pca_dirs(Sww, d) for d in (3, 10)})
    maps.update({f"random d={d}": RNG.standard_normal((p, d)) for d in (3, 10, 40)})
    maps["raw modality (identity)"] = np.eye(p)
    for name, T in maps.items():
        mom = np.column_stack([np.ones(K), muw @ T])
        sv = svd(mom, compute_uv=False)
        kth = sv[K - 1] / sv[0] if len(sv) >= K else 0.0          # rank K needed; fewer than K columns -> rank < K
        worst = max(worst, kth)
        print(f"  {name:24s} K-th singular value / largest of [1, E(W~|L)] = {kth:.1e}")
    check(worst < 1e-12, f"every compression and the raw modality itself: rank of [1, E(W~|L)] below K (max ratio {worst:.1e})")


def part_d():
    print("== (d) continuous confounder, nonlinear emissions: completeness approached as d grows, not exact")
    n, p = 200_000, 12
    L = RNG.standard_normal(n)
    def emit():
        a, c = RNG.uniform(0.5, 2.0, p), RNG.uniform(0, np.pi, p)
        return np.sin(np.outer(L, a) + c) + 0.6 * RNG.standard_normal((n, p))
    Mz, Mw = emit(), emit()
    def poly(M, deg):
        cols = [M ** j for j in range(1, deg + 1)]
        D = np.column_stack(cols)
        return (D - D.mean(0)) / D.std(0)
    targets = np.column_stack([L, L ** 2, L ** 3])
    targets = (targets - targets.mean(0)) / targets.std(0)
    def r2(F, T):
        F = np.column_stack([np.ones(len(F)), F])
        res = T - F @ np.linalg.lstsq(F, T, rcond=None)[0]
        return 1 - res.var(0) / T.var(0)
    Dz, Dw = poly(Mz, 4), poly(Mw, 4)
    full = r2(Dw, targets)
    m = n
    Szz, Sww, Szw = Dz.T @ Dz / m, Dw.T @ Dw / m, Dz.T @ Dw / m
    shares = []
    for d in (1, 2, 4, 8, 16, 32):
        _, Tw, _ = cca_dirs(Szz + 1e-6 * np.eye(len(Szz)), Sww + 1e-6 * np.eye(len(Sww)), Szw, d)
        sh = r2(Dw @ Tw, targets) / full
        shares.append(sh)
        print(f"  d={d:2d}: share of the dictionary's R^2 for (L, L^2, L^3) kept by the top-d variates: "
              + ", ".join(f"{x:.3f}" for x in sh))
    sh = np.array(shares)
    check(np.all(np.diff(sh, axis=0) > -0.005) and np.all(sh[0] < 0.999) and np.all(sh[-1] > sh[0]),
          f"shares rise with d (d=1: {sh[0].min():.3f}..{sh[0].max():.3f}; d=32: {sh[-1].min():.3f}..{sh[-1].max():.3f})")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
    print(f"\n{len(FAILS)} failed" + "".join(f"\n  FAILED: {f}" for f in FAILS))
    raise SystemExit(1 if FAILS else 0)
