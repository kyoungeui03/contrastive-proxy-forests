#!/usr/bin/env python3
"""Numerical checks of the paper's lemmas and theorems (exact algebra or large-sample Monte Carlo).

  OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/verify_theory.py

Every check prints PASS / FAIL with the quantity compared; exit code 1 if any check fails.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpf.encoders.base import PCAProjector, XCondCCAProjector  # noqa: E402
from cpf.encoders.dictionary import RawDictionary, RawInputConfig  # noqa: E402

FAILS = []


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


def factor_model(n, *, k=2, p_z=24, p_w=20, p_x=3, style=0.0, m_style=8, x_load=0.5, seed=0, aniso=True):
    """E_z = Lz L + Gz X + eps_z (+ style in a subspace orthogonal to Lz), same for W; L shared, eps independent."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p_x))
    L = rng.normal(size=(n, k))
    Lz, Lw = rng.normal(size=(p_z, k)), rng.normal(size=(p_w, k))
    Gz, Gw = x_load * rng.normal(size=(p_z, p_x)), x_load * rng.normal(size=(p_w, p_x))
    sz = np.exp(rng.normal(scale=0.7, size=p_z)) if aniso else np.ones(p_z)
    sw = np.exp(rng.normal(scale=0.7, size=p_w)) if aniso else np.ones(p_w)
    Ez = L @ Lz.T + X @ Gz.T + rng.normal(size=(n, p_z)) * sz
    Ew = L @ Lw.T + X @ Gw.T + rng.normal(size=(n, p_w)) * sw
    S = None
    if style > 0:                                   # style subspace orthogonal to col(Lz)
        q, _ = np.linalg.qr(np.column_stack([Lz, rng.normal(size=(p_z, m_style))]))
        S = q[:, k:k + m_style]
        Ez = Ez + style * rng.normal(size=(n, m_style)) @ S.T
    return dict(X=X, L=L, Ez=Ez, Ew=Ew, Lz=Lz, Lw=Lw, Gz=Gz, Gw=Gw, sz=sz, sw=sw, S=S)


def resid(M, X):
    Xa = np.column_stack([np.ones(len(X)), X])
    return M - Xa @ np.linalg.lstsq(Xa, M, rcond=None)[0]


def r2(y, F, X=None):
    """incremental linear R^2 of y from F beyond X (in-sample, n large)."""
    def fit(G):
        Ga = np.column_stack([np.ones(len(y)), G])
        e = y - Ga @ np.linalg.lstsq(Ga, y, rcond=None)[0]
        return 1 - e.var() / y.var()
    base = fit(X) if X is not None else 0.0
    return fit(F if X is None else np.column_stack([X, F])) - base


def principal_cos(A, B):
    qa, _ = np.linalg.qr(A); qb, _ = np.linalg.qr(B)
    return np.linalg.svd(qa.T @ qb, compute_uv=False)


# ---------------------------------------------------------------------------
def lemma3_contrastive_equals_cca():
    d = factor_model(4000, k=3, seed=1)
    Rz, Rw = resid(d["Ez"], d["X"]), resid(d["Ew"], d["X"])
    n = len(Rz); dd = 3
    Czz, Cww, C = Rz.T @ Rz / n, Rw.T @ Rw / n, Rz.T @ Rw / n
    pz, pw = Czz.shape[0], Cww.shape[0]

    def loss(theta):
        A = theta[: pz * dd].reshape(pz, dd); B = theta[pz * dd:].reshape(pw, dd)
        return -2 * np.trace(A.T @ C @ B) + np.trace(A.T @ Czz @ A @ B.T @ Cww @ B)

    def grad(theta):
        A = theta[: pz * dd].reshape(pz, dd); B = theta[pz * dd:].reshape(pw, dd)
        gA = -2 * C @ B + 2 * Czz @ A @ (B.T @ Cww @ B)
        gB = -2 * C.T @ A + 2 * Cww @ B @ (A.T @ Czz @ A)
        return np.concatenate([gA.ravel(), gB.ravel()])
    best = min((minimize(loss, np.random.default_rng(s).normal(scale=0.1, size=(pz + pw) * dd), jac=grad, method="L-BFGS-B",
                         options={"maxiter": 20000, "gtol": 1e-12}) for s in range(3)), key=lambda r: r.fun)
    cca = XCondCCAProjector(dd, ridge=0.0).fit(d["Ez"], d["Ew"], d["X"])
    closed = -np.sum(np.square(cca.canonical_corr_))
    check("L3 contrastive minimum = -sum rho^2", abs(best.fun - closed) < 1e-7, f"SGD-free L-BFGS {best.fun:.9f} vs closed form {closed:.9f}")
    A = best.x[: pz * dd].reshape(pz, dd)
    cos = principal_cos(A, cca.a_)
    check("L3 minimiser spans the CCA directions", cos.min() > 1 - 1e-6, f"principal cosines {np.round(cos, 8).tolist()}")
    # population form with X-conditional negatives: X discrete -> exact conditional independent copies by
    # shuffling W within X-strata
    rng = np.random.default_rng(5)
    n2 = 200_000
    xs = rng.integers(0, 4, size=n2).astype(float)[:, None]
    Lt = rng.normal(size=(n2, 2))
    Ez = Lt @ rng.normal(size=(2, 6)) + xs * 1.5 + rng.normal(size=(n2, 6))
    Ew = Lt @ rng.normal(size=(2, 5)) + xs * 0.8 + rng.normal(size=(n2, 5))
    Xd = np.column_stack([(xs[:, 0] == v).astype(float) for v in (1, 2, 3)])     # strata dummies -> exact centring
    Rz2, Rw2 = resid(Ez, Xd), resid(Ew, Xd)
    A2, B2 = rng.normal(size=(6, 2)), rng.normal(size=(5, 2))
    fz, fw = Rz2 @ A2, Rw2 @ B2
    perm = np.arange(n2)
    for v in range(4):
        idx = np.flatnonzero(xs[:, 0] == v)
        perm[idx] = rng.permutation(idx)
    mc = -2 * np.mean(np.sum(fz * fw, 1)) + np.mean(np.sum(fz * fw[perm], 1) ** 2)
    m = n2
    formula = -2 * np.trace(A2.T @ (Rz2.T @ Rw2 / m) @ B2) + np.trace(A2.T @ (Rz2.T @ Rz2 / m) @ A2 @ B2.T @ (Rw2.T @ Rw2 / m) @ B2)
    check("L3 E_pos/E_neg form = trace form", abs(mc - formula) / abs(formula) < 0.02, f"Monte Carlo {mc:.4f} vs trace {formula:.4f}")


def pop_cca(Szz, Sww, C):
    """CCA from POPULATION covariance matrices: directions A (columns), canonical correlations rho."""
    def isqrt(M):
        w, V = np.linalg.eigh(M)
        return V @ np.diag(w ** -0.5) @ V.T
    Kz, Kw = isqrt(Szz), isqrt(Sww)
    u, rho, vt = np.linalg.svd(Kz @ C @ Kw)
    return Kz @ u, Kw @ vt.T, rho


def lemma4_cca_is_linear_posterior_mean():
    # (exact) population matrices of the factor model, X already conditioned on: Szz = Lz Lz' + Psi_z, C = Lz Lw'
    rng = np.random.default_rng(2)
    k, pz, pw = 2, 24, 20
    Lz, Lw = rng.normal(size=(pz, k)), rng.normal(size=(pw, k))
    Psi_z = np.diag(np.exp(rng.normal(scale=1.5, size=pz)))           # arbitrary anisotropic noise
    Psi_z[:5, :5] += 50 * np.eye(5)                                     # plus a large "style" block
    Psi_w = np.diag(np.exp(rng.normal(scale=1.5, size=pw)))
    Szz, Sww, C = Lz @ Lz.T + Psi_z, Lw @ Lw.T + Psi_w, Lz @ Lw.T
    A, _, rho = pop_cca(Szz, Sww, C)
    check("L4(a) exactly k nonzero canonical correlations (population)", rho[k - 1] > 0.1 and rho[k:].max() < 1e-10,
          f"rho = {np.round(rho[:4], 12).tolist()} ...")
    cos = principal_cos(A[:, :k], np.linalg.solve(Szz, Lz))
    check("L4(b) top-k CCA span = col(Szz^-1 Lz) (population)", cos.min() > 1 - 1e-10, f"principal cosines {cos.tolist()}")
    # (sample) the canonical variates are an invertible linear map of the best linear predictor E_lin[L | E_z, X]
    d = factor_model(200_000, k=2, seed=2)
    Rz, L = resid(d["Ez"], d["X"]), resid(d["L"], d["X"])
    n = len(Rz)
    cca = XCondCCAProjector(8, ridge=0.0).fit(d["Ez"], d["Ew"], d["X"])
    Lhat = Rz @ np.linalg.solve(Rz.T @ Rz / n, Rz.T @ L / n)
    zt = Rz @ cca.a_[:, :2]
    res = 1 - ((Lhat - zt @ np.linalg.lstsq(zt, Lhat, rcond=None)[0]) ** 2).sum() / (Lhat ** 2).sum()
    check("L4(b) canonical variates = invertible map of E_lin[L | E_z, X] (sample)", res > 0.999, f"R^2 {res:.5f}")


def prop5_pca_loses_cca_keeps():
    out = []
    for style in (0.0, 3.0, 10.0, 30.0):
        d = factor_model(40_000, k=2, style=style, m_style=8, seed=3)
        pz = PCAProjector(8).fit(resid(d["Ez"], d["X"]))
        zp = pz.transform(resid(d["Ez"], d["X"]))
        cca = XCondCCAProjector(8, ridge=0.0).fit(d["Ez"], d["Ew"], d["X"])
        zc, _ = cca.transform(d["Ez"], d["Ew"])
        Lr = resid(d["L"], d["X"])[:, 0]
        out.append((style, r2(Lr, zp), r2(Lr, zc), cca.canonical_corr_[:2]))
    r_pca = [o[1] for o in out]; r_cca = [o[2] for o in out]
    check("P5 PCA-8 relevance -> 0 as style grows", r_pca[-1] < 0.02 and r_pca[0] > 0.5,
          "R^2(L1 | PCA-8) = " + ", ".join(f"style {s:g}: {v:.3f}" for s, v, _, _ in out))
    check("P5 CCA-8 relevance unchanged by style", max(r_cca) - min(r_cca) < 0.02,
          "R^2(L1 | CCA-8) = " + ", ".join(f"{v:.3f}" for v in r_cca))


def lemma6_rank_completeness():
    d = factor_model(100_000, k=2, style=30.0, m_style=8, seed=4)
    L = resid(d["L"], d["X"])
    cca = XCondCCAProjector(8, ridge=0.0).fit(d["Ez"], d["Ew"], d["X"])
    zc, wc = cca.transform(d["Ez"], d["Ew"])
    zp = PCAProjector(8).fit(resid(d["Ez"], d["X"])).transform(resid(d["Ez"], d["X"]))
    sv = lambda F: np.linalg.svd(np.cov(np.column_stack([L, F]).T)[:2, 2:], compute_uv=False)   # noqa: E731
    s_c, s_w, s_p = sv(zc), sv(wc), sv(zp)
    check("L6 rank Cov(L, Z~) = k for CCA (both sides)", s_c.min() > 0.1 and s_w.min() > 0.1,
          f"singular values Z~ {np.round(s_c, 3).tolist()}, W~ {np.round(s_w, 3).tolist()}")
    check("L6 rank Cov(L, PCA) = 0 under dominant style", s_p.max() < 0.02, f"singular values {np.round(s_p, 4).tolist()}")


def lemma1_pool_vs_insample():
    """Exclusion W~ _||_ Z~ | L, X: fitted on a disjoint pool it holds; fitted on the analysis rows themselves the
    head chases sample noise and the proxies become correlated beyond L (finite-n violation)."""
    pool = factor_model(400, k=1, p_z=60, p_w=60, seed=10, aniso=False)
    ana = factor_model(400, k=1, p_z=60, p_w=60, seed=10, aniso=False)
    rng = np.random.default_rng(11)                     # same loadings, fresh rows for the analysis sample
    n = 400
    ana["L"] = rng.normal(size=(n, 1)); ana["X"] = rng.normal(size=(n, 3))
    ana["Ez"] = ana["L"] @ pool["Lz"].T + ana["X"] @ pool["Gz"].T + rng.normal(size=(n, 60))
    ana["Ew"] = ana["L"] @ pool["Lw"].T + ana["X"] @ pool["Gw"].T + rng.normal(size=(n, 60))

    def partial_corr(zt, wt, d):
        C = np.column_stack([d["L"], d["X"]])
        rz, rw = resid(zt[:, :1], C)[:, 0], resid(wt[:, :1], C)[:, 0]
        return np.corrcoef(rz, rw)[0, 1]
    in_s = XCondCCAProjector(8, ridge=1e-3).fit(ana["Ez"], ana["Ew"], ana["X"])
    pc_in = np.mean([partial_corr(*[t[:, [j]] for t in in_s.transform(ana["Ez"], ana["Ew"])], ana) for j in range(1, 8)])
    out_s = XCondCCAProjector(8, ridge=1e-3).fit(pool["Ez"], pool["Ew"], pool["X"])
    pc_out = np.mean([partial_corr(*[t[:, [j]] for t in out_s.transform(ana["Ez"], ana["Ew"])], ana) for j in range(1, 8)])
    check("L1 pool-fitted head keeps W~ _||_ Z~ | L, X", abs(pc_out) < 0.1,
          f"mean partial corr of dims 2-8 given (L, X): pool-fitted {pc_out:+.3f} vs fitted on the analysis rows {pc_in:+.3f}")
    check("L1 remark: in-sample fitting violates it at finite n", pc_in > 0.3, f"{pc_in:+.3f}")


def prop8_proximal_vs_covariate():
    """Linear-Gaussian outcome model: adjusting for the learned proxies is biased; the proximal (2SLS) estimator is not."""
    rng = np.random.default_rng(20)
    tau, ests_cov, ests_px = 1.0, [], []
    for r in range(200):
        n = 5000
        X = rng.normal(size=(n, 2)); L = rng.normal(size=n)
        A = (0.8 * L + X @ [0.3, -0.2] + rng.normal(size=n) > 0).astype(float)
        Y = tau * A + 1.0 * L + X @ [0.5, 0.2] + rng.normal(size=n)
        Zt = 0.8 * L + rng.normal(scale=0.8, size=n)            # learned treatment-side proxy (reliability ~0.5)
        Wt = 0.9 * L + rng.normal(scale=0.8, size=n)            # learned outcome-side proxy
        D = np.column_stack([np.ones(n), A, X, Zt, Wt])
        ests_cov.append(np.linalg.lstsq(D, Y, rcond=None)[0][1])
        # 2SLS: regress Y on (1, A, X, W~) with instruments (1, A, X, Z~)
        Rg = np.column_stack([np.ones(n), A, X, Wt]); Iv = np.column_stack([np.ones(n), A, X, Zt])
        Rhat = Iv @ np.linalg.lstsq(Iv, Rg, rcond=None)[0]
        ests_px.append(np.linalg.lstsq(Rhat, Y, rcond=None)[0][1])
    bc, bp = np.mean(ests_cov) - tau, np.mean(ests_px) - tau
    se = np.std(ests_px) / np.sqrt(len(ests_px))
    check("P8 covariate adjustment with proxies is biased", abs(bc) > 0.1, f"bias {bc:+.3f}")
    check("P8 proximal (2SLS) with the same proxies is unbiased", abs(bp) < 3 * se + 0.01, f"bias {bp:+.4f} (MC SE {se:.4f})")


def prop9_x_conditioning():
    """X entering both modalities: X-conditional CCA with d = k keeps ALL the linear information on L beyond X that
    the embedding has (the bound R^2(L | X, E_z)); plain CCA spends canonical directions on X and loses part of it."""
    out = []
    for xl in (1.0, 3.0, 10.0):
        d = factor_model(50_000, k=1, p_x=1, x_load=xl, seed=30)
        L = d["L"][:, 0]
        bound = r2(L, d["Ez"], d["X"])
        plain = XCondCCAProjector(1, ridge=0.0, xcond=False).fit(d["Ez"], d["Ew"], d["X"])
        xc = XCondCCAProjector(1, ridge=0.0, xcond=True).fit(d["Ez"], d["Ew"], d["X"])
        zp, _ = plain.transform(d["Ez"], d["Ew"]); zx, _ = xc.transform(d["Ez"], d["Ew"])
        corr_x = abs(np.corrcoef(zp[:, 0], d["X"][:, 0])[0, 1])
        out.append((xl, bound, r2(L, zx, d["X"]), r2(L, zp, d["X"]), corr_x))
    check("P9(a) X-conditional CCA (d = k) attains the bound R^2(L | X, E_z)", all(abs(b - x) < 2e-3 for _, b, x, _, _ in out),
          "; ".join(f"x_load {a:g}: bound {b:.3f}, X-cond {x:.3f}" for a, b, x, _, _ in out))
    check("P9(b) plain CCA (d = k) spends its direction on X and falls below the bound",
          all(p < b - 0.1 and c > 0.95 for _, b, _, p, c in out[1:]),
          "; ".join(f"x_load {a:g}: plain {p:.3f} (corr with X {c:.3f})" for a, _, _, p, c in out))


def theorem11_optimality():
    """Theorem 11: 2SLS variance V(P,Q) = sigma_u^2(Q) (1/s + alpha' H(P)^-1 alpha); CCA attains the minimum on both
    sides (Z side lossless vs the whole embedding, W side attains the sigma_u^2 bound)."""
    rng = np.random.default_rng(0)
    k, pz, pw, px = 2, 20, 16, 2
    Lz, Lw = rng.normal(size=(pz, k)), rng.normal(size=(pw, k))
    Psi_z = np.diag(np.exp(rng.normal(size=pz))); Psi_z[:6, :6] += 25 * np.eye(6)
    Psi_w = np.diag(np.exp(rng.normal(size=pw))); Psi_w[:4, :4] += 25 * np.eye(4)
    Cz, Cw = np.linalg.cholesky(Psi_z), np.linalg.cholesky(Psi_w)
    tau, beta = 1.0, np.array([1.0, -0.7])

    def draw(n, g):
        X = g.normal(size=(n, px)); L = g.normal(size=(n, k))
        A = (L @ [0.9, 0.5] + X @ [0.3, -0.2] + g.logistic(size=n) > 0).astype(float)
        Rz = L @ Lz.T + g.normal(size=(n, pz)) @ Cz.T
        Rw = L @ Lw.T + g.normal(size=(n, pw)) @ Cw.T
        return X, L, A, Rz, Rw, tau * A + L @ beta + X @ [0.5, 0.3] + g.normal(size=n)
    Ac, Bc, _ = pop_cca(Lz @ Lz.T + Psi_z, Lw @ Lw.T + Psi_w, Lz @ Lw.T)
    Pc, Qc = Ac[:, :k], Bc[:, :k]
    Pp = np.linalg.eigh(Lz @ Lz.T + Psi_z)[1][:, ::-1][:, :k]
    Qp = np.linalg.eigh(Lw @ Lw.T + Psi_w)[1][:, ::-1][:, :k]
    big = draw(1_000_000, np.random.default_rng(1))

    def formula(P, Q):
        X, L, A, Rz, Rw, Y = big
        n = len(A); one = np.ones((n, 1)); C = np.column_stack([one, X]); CA = np.column_stack([one, X, A])
        m = Q @ np.linalg.solve(Lw.T @ Q, beta)
        s2u = 1.0 + m @ Psi_w @ m
        a = A - C @ np.linalg.lstsq(C, A, rcond=None)[0]
        alpha = np.linalg.lstsq(CA, L, rcond=None)[0][-1]
        Lr = L - CA @ np.linalg.lstsq(CA, L, rcond=None)[0]
        Zr = Rz @ P; Zr = Zr - CA @ np.linalg.lstsq(CA, Zr, rcond=None)[0]
        proj = Zr @ np.linalg.lstsq(Zr, Lr, rcond=None)[0]
        H = proj.T @ proj / n
        return s2u * (1 / a.var() + alpha @ np.linalg.solve(H, alpha)), s2u

    def tsls(Y, A, X, Wt, Zt):
        one = np.ones((len(Y), 1)); D = np.column_stack([one, A, X, Wt]); I = np.column_stack([one, A, X, Zt])
        return np.linalg.lstsq(I @ np.linalg.lstsq(I, D, rcond=None)[0], Y, rcond=None)[0][1]
    combos = {"ours": (Pc, Qc), "fullZ": (np.eye(pz), Qc), "ours+null": (np.column_stack([Pc, Ac[:, k:6]]), Qc),
              "PCAz": (Pp, Qc), "PCAw": (Pc, Qp), "PCA": (Pp, Qp)}
    V = {kk: formula(*pq) for kk, pq in combos.items()}
    bound = 1.0 + beta @ np.linalg.solve(Lw.T @ np.linalg.solve(Psi_w, Lw), beta)
    g, n, R = np.random.default_rng(2), 4000, 200
    mc = {kk: [] for kk in ("ours", "PCA")}
    for _ in range(R):
        X, L, A, Rz, Rw, Y = draw(n, g)
        for kk in mc:
            P, Q = combos[kk]
            mc[kk].append(tsls(Y, A, X, Rw @ Q, Rz @ P))
    mcv = {kk: n * np.var(v) for kk, v in mc.items()}
    check("T11 variance formula (Lemma 11.1) = Monte Carlo", all(abs(mcv[kk] / V[kk][0] - 1) < 0.2 for kk in mcv),
          ", ".join(f"{kk}: formula {V[kk][0]:.2f} vs n*Var {mcv[kk]:.2f}" for kk in mcv))
    check("T11(a) Z side lossless: CCA = whole embedding = CCA + null directions",
          abs(V["ours"][0] - V["fullZ"][0]) < 1e-3 * V["ours"][0] and abs(V["ours"][0] - V["ours+null"][0]) < 1e-3 * V["ours"][0],
          f"V {V['ours'][0]:.4f} / {V['fullZ'][0]:.4f} / {V['ours+null'][0]:.4f}")
    check("T11(b) W side: CCA attains the sigma_u^2 bound", abs(V["ours"][1] - bound) < 1e-8 and V["PCAw"][1] > bound,
          f"sigma_u^2 CCA {V['ours'][1]:.6f} = bound {bound:.6f}; PCA {V['PCAw'][1]:.4f}")
    check("T11(c) CCA minimises V over the alternatives", V["ours"][0] < min(V["PCAz"][0], V["PCAw"][0], V["PCA"][0]),
          ", ".join(f"{kk} {v[0]:.2f}" for kk, v in V.items()))


# ===========================================================================
# Section 7: the final pipeline -- raw-input dictionary, label-free (B, ridge), ridge CCA
# ---------------------------------------------------------------------------
def psd_isqrt(M):
    w, V = np.linalg.eigh(M)
    return V @ np.diag(np.maximum(w, 1e-300) ** -0.5) @ V.T


def ridge_corrs(Szz, Sww, C, lam=0.0):
    """singular values of (Szz + lam I)^-1/2 C (Sww + lam I)^-1/2 (lam = 0: canonical correlations)."""
    return np.linalg.svd(psd_isqrt(Szz + lam * np.eye(len(Szz))) @ C @ psd_isqrt(Sww + lam * np.eye(len(Sww))), compute_uv=False)


def random_law(rng, p):
    F = rng.normal(size=(p, rng.integers(1, 6)))
    G = rng.normal(size=(p, p))
    return F @ F.T + np.diag(np.exp(rng.normal(size=p))) + 0.3 * G @ G.T / p


def linear_proximal(rng, k=2, pz=12, pw=10, s_nu=1.0, s_e=1.0):
    """population pieces of the linear proximal model (L1)-(L4) with a continuous treatment A = gam'L + nu, X absent."""
    SigL = (lambda G: G @ G.T / k + np.eye(k))(rng.normal(size=(k, k)))
    Lz, Lw = rng.normal(size=(pz, k)), rng.normal(size=(pw, k))
    Gz, Gw = rng.normal(size=(pz, pz)), rng.normal(size=(pw, pw))
    Pz = Gz @ Gz.T / pz + np.diag(np.exp(rng.normal(size=pz)))
    Pw = Gw @ Gw.T / pw + np.diag(np.exp(rng.normal(size=pw)))
    return dict(SigL=SigL, gam=rng.normal(size=k), beta=rng.normal(size=k), Lz=Lz, Lw=Lw, Pz=Pz, Pw=Pw, s_nu=s_nu, s_e=s_e)


def V_of(m, P, Q):
    """Lemma 11.1: V(P, Q) = sigma_u^2(Q) (1/s + alpha' H(P)^-1 alpha), exact population algebra."""
    SigL, gam, Lz, Lw, Pz, Pw, beta = m["SigL"], m["gam"], m["Lz"], m["Lw"], m["Pz"], m["Pw"], m["beta"]
    s = gam @ SigL @ gam + m["s_nu"]
    alpha = SigL @ gam / s
    cZA = Lz @ SigL @ gam
    covLZo = (SigL @ Lz.T - np.outer(SigL @ gam, cZA) / s) @ P
    varZo = P.T @ (Lz @ SigL @ Lz.T + Pz - np.outer(cZA, cZA) / s) @ P
    H = covLZo @ np.linalg.pinv(varZo) @ covLZo.T
    mQ = Q @ np.linalg.solve(Lw.T @ Q, beta)
    s2u = m["s_e"] + mQ @ Pw @ mQ
    return s2u * (1 / s + alpha @ np.linalg.solve(H, alpha))


def cca_dirs(m, lam=0.0):
    """population top-k (ridge) X-conditional canonical directions: col((S + lam I)^-1 Lambda) (Lemma 4 / Theorem 14)."""
    Szz = m["Lz"] @ m["SigL"] @ m["Lz"].T + m["Pz"]
    Sww = m["Lw"] @ m["SigL"] @ m["Lw"].T + m["Pw"]
    return (np.linalg.solve(Szz + lam * np.eye(len(Szz)), m["Lz"]), np.linalg.solve(Sww + lam * np.eye(len(Sww)), m["Lw"]))


# ------------------------------------------------------------------ Theorem 12 + Proposition 12b
def theorem12_dictionary():
    rng = np.random.default_rng(40)
    w0 = wl = np.inf
    for _ in range(300):
        S = random_law(rng, 16)
        Szz, Sww, C = S[:9, :9], S[9:, 9:], S[:9, 9:]
        Tz, Tw = rng.normal(size=(5, 9)), rng.normal(size=(4, 7))                    # D = T D' (any linear map)
        small = ridge_corrs(Tz @ Szz @ Tz.T, Tw @ Sww @ Tw.T, Tz @ C @ Tw.T)
        w0 = min(w0, (ridge_corrs(Szz, Sww, C)[:len(small)] - small).min())
        lam = 10 ** rng.uniform(-3, 0)                                               # ridge: coordinate subsets
        iz, iw = np.sort(rng.choice(9, 5, replace=False)), np.sort(rng.choice(7, 4, replace=False))
        small = ridge_corrs(Szz[np.ix_(iz, iz)], Sww[np.ix_(iw, iw)], C[np.ix_(iz, iw)], lam)
        wl = min(wl, (ridge_corrs(Szz, Sww, C, lam)[:len(small)] - small).min())
    check("T12(a) canonical correlations are monotone in the dictionary (lam = 0, any linear map D = T D')", w0 > -1e-10,
          f"min over 300 random laws of rho_j(D') - rho_j(D) = {w0:.2e}")
    check("T12(a) ridge canonical correlations are monotone under column nesting (lam > 0)", wl > -1e-10,
          f"min over 300 random laws, lam in [1e-3, 1] = {wl:.2e}")
    # (c) efficiency: V*(D') <= V*(D) for D = coordinate subset of D'; CCA on D' attains V*(D')
    ok, strict, ex = True, 0, None
    for _ in range(200):
        m = linear_proximal(rng, pz=11, pw=9)
        sub = dict(m, Lz=m["Lz"][:6], Lw=m["Lw"][:5], Pz=m["Pz"][:6, :6], Pw=m["Pw"][:5, :5])
        vb, vs = V_of(m, *cca_dirs(m)), V_of(sub, *cca_dirs(sub))
        vfull = V_of(m, np.eye(11), cca_dirs(m)[1])
        ok &= (vb <= vs * (1 + 1e-10)) and abs(vb - vfull) < 1e-8 * vb
        strict += vb < vs * (1 - 1e-6)
        ex = ex or (vs, vb)
    check("T12(c) bigger dictionary: V*(D') <= V*(D), attained by CCA on D'", ok and strict == 200,
          f"200/200 random laws ({strict} strict); e.g. V*(D) {ex[0]:.4f} -> V*(D') {ex[1]:.4f}")
    # (d) PCA is NOT monotone: adding a high-variance unshared column moves PCA-1 off the signal; CCA unchanged
    S = np.array([[2.0, 0.0, 1.0], [0.0, 100.0, 0.0], [1.0, 0.0, 2.0]])            # (r1 = L + n, style s, W = L + n')
    pc1 = lambda M: np.linalg.eigh(M)[1][:, -1]                                     # noqa: E731
    rel = lambda v, Szz: (v @ S[:len(v), 2]) ** 2 / (v @ Szz @ v) / 1.0             # noqa: E731  R^2 of L (Var L = 1, Cov(r, L) = Cov(r, W))
    r_small, r_big = rel(pc1(S[:1, :1]), S[:1, :1]), rel(pc1(S[:2, :2]), S[:2, :2])
    c_small, c_big = ridge_corrs(S[:1, :1], S[2:, 2:], S[:1, 2:])[0], ridge_corrs(S[:2, :2], S[2:, 2:], S[:2, 2:])[0]
    check("T12(d) PCA is not monotone: adding an unshared high-variance column destroys PCA-1's relevance",
          r_small > 0.4 and r_big < 1e-12 and abs(c_small - c_big) < 1e-12,
          f"R^2(L | PCA-1) {r_small:.3f} -> {r_big:.1e}; canonical corr {c_small:.4f} -> {c_big:.4f}")


def prop12b_summary_loses():
    # a frozen reconstruction encoder: a linear AE trained on squared error spans the principal subspace (Baldi-Hornik)
    rng = np.random.default_rng(41)
    n, p, h = 5000, 6, 2
    Lt = rng.normal(size=n)
    style = rng.normal(size=(n, 2)) * [10.0, 7.0]
    R = np.column_stack([0.6 * Lt, 0.4 * Lt, style, rng.normal(size=(n, 2))]) + rng.normal(scale=0.5, size=(n, p))
    R = R - R.mean(0)

    def loss(th):
        E, D = th[:p * h].reshape(h, p), th[p * h:].reshape(p, h)
        res = R - R @ E.T @ D.T
        return (res ** 2).sum() / n

    def grad(th):
        E, D = th[:p * h].reshape(h, p), th[p * h:].reshape(p, h)
        res = R - R @ E.T @ D.T
        gD = -2 * res.T @ (R @ E.T) / n
        gE = -2 * D.T @ res.T @ R / n
        return np.concatenate([gE.ravel(), gD.ravel()])
    best = min((minimize(loss, np.random.default_rng(s).normal(scale=0.3, size=2 * p * h), jac=grad, method="L-BFGS-B",
                         options={"maxiter": 5000, "gtol": 1e-12}) for s in range(3)), key=lambda r: r.fun)
    E = best.x[:p * h].reshape(h, p)
    top = np.linalg.eigh(R.T @ R / n)[1][:, ::-1][:, :h]
    cos = principal_cos(E.T, top)
    code = R @ E.T
    check("P12b(i) a linear autoencoder's code spans the top principal subspace (Baldi-Hornik)", cos.min() > 1 - 1e-6,
          f"principal cosines {np.round(cos, 8).tolist()}")
    check("P12b(ii) that summary carries ~no shared signal; the dictionary [summary, raw] keeps it",
          r2(Lt, code) < 0.01 and r2(Lt, np.column_stack([code, R])) > 0.3,
          f"R^2(L | AE code) {r2(Lt, code):.4f} vs R^2(L | [code, raw]) {r2(Lt, np.column_stack([code, R])):.3f}")


# ------------------------------------------------------------------ Proposition 13 (random phase, spectrum)
def prop13_phase():
    rng = np.random.default_rng(42)
    n, N = 20_000, 256
    U = rng.normal(size=n)
    amp, f = 1 + 0.6 * np.tanh(U), 3 + 2 / (1 + np.exp(-U))                         # the DGP's amplitude and frequency
    phi = rng.uniform(0, 2 * np.pi, size=n)
    t = np.arange(N) / N
    x = amp[:, None] * np.sin(2 * np.pi * f[:, None] * t[None, :] + phi[:, None]) + rng.normal(scale=0.3, size=(n, N))
    xc = x - x.mean(1, keepdims=True)
    tr, te = slice(0, n // 2), slice(n // 2, n)

    def oos_r2(y, F):
        Fa = np.column_stack([np.ones(n), F])
        b = np.linalg.lstsq(Fa[tr], y[tr], rcond=None)[0]
        return 1 - np.var(y[te] - Fa[te] @ b) / np.var(y[te])
    raw = max(oos_r2(g, xc[:, ::4]) for g in (U, amp, f))
    spec = np.log1p(np.abs(np.fft.rfft(xc, n=4 * N, axis=1)))[:, 1:49]
    check("P13(a) random phase: no linear functional of the raw samples carries U (out-of-sample R^2)", raw < 0.01,
          f"max over g in (U, amp(U), freq(U)) of R^2(g | 64 raw samples) = {raw:.4f}")
    check("P13(b) the log-magnitude spectrum recovers it", oos_r2(U, spec) > 0.5, f"R^2(U | 48 log-spectrum bins) = {oos_r2(U, spec):.3f}")
    # (c) the pipeline's feature (mean-centred, 4x zero-padded |DFT|): its phase sensitivity is bounded by the
    #     negative-frequency leakage |D_N(f + k/4)|/2 plus the DC leakage of the centring |D_N(f)| |D_N(k/4)| / N
    def DN(nu):
        nu = np.asarray(nu, float)
        den = np.sin(np.pi * nu / N)
        return np.where(np.abs(den) < 1e-12, N, np.abs(np.sin(np.pi * nu) / np.where(np.abs(den) < 1e-12, 1, den)))
    worst, rel_peak = -np.inf, 0.0
    kk = np.arange(1, 4 * N // 2)
    for f0 in (3.0, 3.37, 4.81):
        ph = np.linspace(0, 2 * np.pi, 97)[:, None]
        sig = np.sin(2 * np.pi * f0 * t[None, :] + ph)
        F = np.abs(np.fft.rfft(sig - sig.mean(1, keepdims=True), n=4 * N, axis=1))[:, 1:4 * N // 2]
        main = DN(f0 - kk / 4) / 2
        leak = DN(f0 + kk / 4) / 2 + DN(f0) * DN(kk / 4) / N
        worst = max(worst, (np.abs(F - main[None, :]) - leak[None, :]).max())
        kp = int(round(4 * f0)) - 1
        rel_peak = max(rel_peak, (F[:, kp].max() - F[:, kp].min()) / F[:, kp].mean())
    check("P13(c) phase sensitivity of the pipeline's |DFT| feature <= leakage bound (Prop 13b)", worst < 1e-8,
          f"max(| |F_k| - |D(f-k/4)|/2 | - leakage) = {worst:.1e}; peak-bin variation over phases <= {rel_peak:.1%} (f >= 3 cycles)")


# ------------------------------------------------------------------ Lemma 6b (completeness without Gaussianity)
def lemma6b_completeness():
    """W = L + xi.  g(L) p(L) = h(L) cos(3L) has a Fourier transform supported on 2 <= |t| <= 4.  With Fejer noise
    (characteristic function (1 - |t|)_+, zero for |t| >= 1) E[g(L) | W] = 0 for every w although g != 0: completeness
    FAILS.  With Laplace noise (characteristic function 1 / (1 + t^2), never zero) it is non-zero: Lemma 6b's condition
    is what matters, not Gaussianity."""
    h = lambda l: np.sinc(l / (2 * np.pi)) ** 2                                       # noqa: E731  (sin(l/2)/(l/2))^2
    gp = lambda l: h(l) * np.cos(3 * l)                                               # noqa: E731
    fejer = lambda x: np.where(np.abs(x) < 1e-8, 1 / (2 * np.pi), (1 - np.cos(x)) / (np.pi * np.maximum(x * x, 1e-16)))  # noqa: E731
    laplace = lambda x: 0.5 * np.exp(-np.abs(x))                                     # noqa: E731
    grid = np.linspace(-4000, 4000, 4_000_001)
    dl = grid[1] - grid[0]
    vals_f = [np.sum(gp(grid) * fejer(w - grid)) * dl for w in (0.0, 0.7, 2.3, 5.0)]
    vals_l = [quad(lambda l: gp(l) * laplace(w - l), -200, 200, limit=2000, points=[w])[0] for w in (0.0, 0.7, 2.3, 5.0)]
    scale = np.sum(np.abs(gp(grid)) * fejer(-grid)) * dl
    check("L6b completeness fails when the noise characteristic function vanishes on an open set (Fejer)",
          max(abs(v) for v in vals_f) < 1e-3 * scale, f"int g p f(w - l) dl at w = 0, .7, 2.3, 5: {np.round(vals_f, 7).tolist()} (scale {scale:.3f})")
    check("L6b ... and holds with a non-vanishing one (Laplace), L non-Gaussian allowed", max(abs(v) for v in vals_l) > 1e-2,
          f"same integrals with Laplace noise: {np.round(vals_l, 4).tolist()}")


# ------------------------------------------------------------------ Theorem 14 (ridge CCA = contrastive with augmentation)
def theorem14_ridge_contrastive():
    d = factor_model(4000, k=3, seed=1)
    Rz, Rw = resid(d["Ez"], d["X"]), resid(d["Ew"], d["X"])
    n, dd, lam = len(Rz), 3, 0.7
    Czz, Cww, C = Rz.T @ Rz / n + lam * np.eye(Rz.shape[1]), Rw.T @ Rw / n + lam * np.eye(Rw.shape[1]), Rz.T @ Rw / n
    pz, pw = Czz.shape[0], Cww.shape[0]

    def loss(th):
        A, B = th[:pz * dd].reshape(pz, dd), th[pz * dd:].reshape(pw, dd)
        return -2 * np.trace(A.T @ C @ B) + np.trace(A.T @ Czz @ A @ B.T @ Cww @ B)

    def grad(th):
        A, B = th[:pz * dd].reshape(pz, dd), th[pz * dd:].reshape(pw, dd)
        return np.concatenate([(-2 * C @ B + 2 * Czz @ A @ (B.T @ Cww @ B)).ravel(), (-2 * C.T @ A + 2 * Cww @ B @ (A.T @ Czz @ A)).ravel()])
    best = min((minimize(loss, np.random.default_rng(s).normal(scale=0.1, size=(pz + pw) * dd), jac=grad, method="L-BFGS-B",
                         options={"maxiter": 20000, "gtol": 1e-12}) for s in range(3)), key=lambda r: r.fun)
    cca = XCondCCAProjector(dd, ridge=lam).fit(d["Ez"], d["Ew"], d["X"])
    closed = -np.sum(np.square(cca.canonical_corr_))
    cos = principal_cos(best.x[:pz * dd].reshape(pz, dd), cca.a_)
    check("T14(a) ridge contrastive minimum = -sum rho_j(lam)^2 and its minimiser spans ridge-CCA (XCondCCAProjector)",
          abs(best.fun - closed) < 1e-7 and cos.min() > 1 - 1e-6, f"L-BFGS {best.fun:.9f} vs closed form {closed:.9f}; cosines >= {cos.min():.8f}")
    # (b) the same loss is the spectral contrastive loss with independent N(0, lam I) feature-noise augmentation
    rng = np.random.default_rng(43)
    k, p1, p2, n2, lam2 = 2, 6, 5, 400_000, 0.5
    Lz, Lw = rng.normal(size=(p1, k)), rng.normal(size=(p2, k))
    Lt = rng.normal(size=(n2, k))
    Z, W = Lt @ Lz.T + rng.normal(size=(n2, p1)), Lt @ Lw.T + rng.normal(size=(n2, p2))
    A2, B2 = rng.normal(size=(p1, 2)), rng.normal(size=(p2, 2))
    aug = lambda M: M + rng.normal(scale=np.sqrt(lam2), size=M.shape)                 # noqa: E731
    fz, fw, fwn = aug(Z) @ A2, aug(W) @ B2, aug(W[rng.permutation(n2)]) @ B2
    mc = -2 * np.mean(np.sum(fz * fw, 1)) + np.mean(np.sum(fz * fwn, 1) ** 2)
    Sz, Sw, Cp = Lz @ Lz.T + np.eye(p1), Lw @ Lw.T + np.eye(p2), Lz @ Lw.T
    formula = -2 * np.trace(A2.T @ Cp @ B2) + np.trace(A2.T @ (Sz + lam2 * np.eye(p1)) @ A2 @ B2.T @ (Sw + lam2 * np.eye(p2)) @ B2)
    check("T14(b) ridge loss = spectral contrastive loss under N(0, lam I) feature-noise augmentation (Monte Carlo)",
          abs(mc - formula) / abs(formula) < 0.02, f"Monte Carlo {mc:.4f} vs ridge trace form {formula:.4f}")
    big = XCondCCAProjector(dd, ridge=1e7).fit(d["Ez"], d["Ew"], d["X"])
    pls = np.linalg.svd(Rz.T @ Rw / n)[0][:, :dd]
    cos2 = principal_cos(big.a_, pls)
    check("T14(c) lam -> infinity: ridge-CCA -> PLS-SVD of the conditional cross-covariance", cos2.min() > 1 - 1e-6,
          f"principal cosines {np.round(cos2, 8).tolist()}")


# ------------------------------------------------------------------ Proposition 15 (finite pool: degeneracy, noise edge, ridge)
def prop15_ridge_noise():
    rng = np.random.default_rng(44)
    m, pz, pw, px = 300, 200, 150, 3
    X = rng.normal(size=(m, px))
    Ez, Ew = rng.normal(size=(m, pz)), rng.normal(size=(m, pw))                      # pure noise: population rho = 0
    rho0 = XCondCCAProjector(1, ridge=0.0).fit(Ez, Ew, X).canonical_corr_[0]
    Rz, Rw = resid(Ez, X), resid(Ew, X)
    Szz, Sww, Szw = Rz.T @ Rz / m, Rw.T @ Rw / m, Rz.T @ Rw / m
    lams = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
    rhos = [XCondCCAProjector(1, ridge=l).fit(Ez, Ew, X).canonical_corr_[0] for l in lams]
    bounds = [np.linalg.norm(Szw, 2) / np.sqrt((np.linalg.eigvalsh(Szz)[0] + l) * (np.linalg.eigvalsh(Sww)[0] + l)) for l in lams]
    check("P15(a) p_z + p_w > m - p_x - 1: unregularised sample CCA has rho_1 = 1 on PURE NOISE", rho0 > 1 - 1e-6,
          f"m = {m}, p_z + p_w = {pz + pw}: rho_1 = {rho0:.9f}")
    check("P15(b) ridge: rho_1(lam) non-increasing and <= ||S_zw|| / sqrt((s_min(S_zz)+lam)(s_min(S_ww)+lam))",
          all(np.diff(rhos) <= 1e-12) and all(r <= b + 1e-12 for r, b in zip(rhos, bounds)),
          "pure noise, lam = " + ", ".join(f"{l:g}: {r:.3f} (bound {min(b, 99):.3f})" for l, r, b in zip(lams, rhos, bounds)))
    # (c) noise edge (Wachter) and the detection threshold (Bao, Hu, Pan & Zhou 2019): c_z = c_w = 1/4
    m, p = 4000, 1000
    c1 = c2 = p / m
    edge = (np.sqrt(c1 * (1 - c2)) + np.sqrt(c2 * (1 - c1))) ** 2
    rc = np.sqrt(c1 * c2 / ((1 - c1) * (1 - c2)))
    xi = lambda r: (r * (1 - c1) + c1) * (r * (1 - c2) + c2) / r                      # noqa: E731
    out = {}
    for r in (0.0, 0.2, 0.6):
        z, w = rng.normal(size=(m, p)), rng.normal(size=(m, p))
        w[:, 0] = np.sqrt(r) * z[:, 0] + np.sqrt(1 - r) * w[:, 0]                      # one population pair, rho^2 = r
        z, w = z - z.mean(0), w - w.mean(0)
        qz, _ = np.linalg.qr(z); qw, _ = np.linalg.qr(w)
        out[r] = np.linalg.svd(qz.T @ qw, compute_uv=False)[0] ** 2
    ok = abs(out[0.0] - edge) < 0.02 and abs(out[0.2] - edge) < 0.02 and abs(out[0.6] - xi(0.6)) < 0.02
    check("P15(c) noise edge and detection threshold of the top squared sample canonical correlation", ok,
          f"edge {edge:.3f}, threshold rho^2 > {rc:.3f}: pure noise {out[0.0]:.3f}, rho^2 = .2 (below) {out[0.2]:.3f}, "
          f"rho^2 = .6 (above) {out[0.6]:.3f} vs predicted {xi(0.6):.3f}")
    # (d) population cost of the ridge and of Stage-1 direction error is SECOND order in V
    m_ = linear_proximal(np.random.default_rng(45), pz=12, pw=10)
    Pc, Qc = cca_dirs(m_)
    vstar = V_of(m_, Pc, Qc)
    lams = 0.01 * 2.0 ** np.arange(5)
    ex = np.array([V_of(m_, *cca_dirs(m_, l)) - vstar for l in lams])
    Ez_, Ew_ = np.random.default_rng(46).normal(size=Pc.shape), np.random.default_rng(47).normal(size=Qc.shape)
    th = 0.01 * 2.0 ** np.arange(5)
    ex2 = np.array([V_of(m_, Pc + t * Ez_, Qc + t * Ew_) - vstar for t in th])
    r1, r2_ = ex[1:] / ex[:-1], ex2[1:] / ex2[:-1]
    check("P15(d) V(ridge) - V* = O(lam^2) and V(perturbed directions) - V* = O(theta^2)",
          np.all(ex > 0) and np.all(np.abs(r1 - 4) < 0.6) and np.all(np.abs(r2_ - 4) < 0.6),
          f"excess ratios per doubling: ridge {np.round(r1, 2).tolist()}, direction error {np.round(r2_, 2).tolist()} (4 = quadratic)")


# ------------------------------------------------------------------ Theorem 16 (label-free held-out selection)
def theorem16_selection():
    """Factor model whose W columns come in bands of decreasing signal (like the spectral bins).  For every
    (B, lam) the directions are fitted on the training part EXACTLY as RawDictionary._select does; the population
    value J(c) of those fitted directions is computed from the known covariance.  Deterministic part of the oracle
    inequality: J(c_hat) >= max J - 2 d eta, eta = largest held-out correlation error."""
    rng = np.random.default_rng(48)
    k, d, pz = 2, 4, 30
    bands = (10, 20, 40, 80, 160)
    ridges = (1e-3, 1e-2, 1e-1, 1.0)
    pw = max(bands)
    band_w = np.arange(1, pw + 1)
    load_w = rng.normal(size=(pw, k)) * np.exp(-band_w / 25.0)[:, None]               # later bins: weaker signal
    Lz = rng.normal(size=(pz, k)) * 0.5
    Sz, Sw = Lz @ Lz.T + np.eye(pz), load_w @ load_w.T + np.eye(pw)
    Cp = Lz @ load_w.T
    S = np.block([[Sz, Cp], [Cp.T, Sw]])
    chol = np.linalg.cholesky(S)
    res = []
    for m in (600, 2400, 9600):
        regrets, etas, spreads, picks = [], [], [], []
        for rep in range(6):
            D = rng.normal(size=(m, pz + pw)) @ chol.T
            Dz, Dw, X = D[:, :pz], D[:, pz:], rng.normal(size=(m, 1))
            cfg = RawInputConfig(bands=bands, ridges=ridges, val_frac=0.2)
            sel = RawDictionary(cfg, d=d, seed=rep)
            scores = sel._select(Dz, Dw, X, np.zeros(pz, int), band_w, bands)
            perm = np.random.default_rng([rep, 6_161]).permutation(m)
            n_va = int(round(0.2 * m)); va, tr = perm[:n_va], perm[n_va:]
            Xa = np.column_stack([np.ones(len(tr)), X[tr]])
            E = np.column_stack([Dz[tr], Dw[tr]])
            R = E - Xa @ np.linalg.lstsq(Xa, E, rcond=None)[0]
            Rz, Rw = R[:, :pz], R[:, pz:]
            mt = len(tr)
            Szz, Sww, Szw = Rz.T @ Rz / mt, Rw.T @ Rw / mt, Rz.T @ Rw / mt
            mz, mw = Dz[tr].mean(0), Dw[tr].mean(0)
            J, Jhat, eta = {}, {}, 0.0
            for B in bands:
                iw = band_w <= B
                for lam in ridges:
                    Kz = psd_isqrt(Szz + lam * np.eye(pz)); Kw = psd_isqrt(Sww[np.ix_(iw, iw)] + lam * np.eye(int(iw.sum())))
                    u, _, vt = np.linalg.svd(Kz @ Szw[:, iw] @ Kw)
                    a, b = Kz @ u[:, :d], Kw @ vt.T[:, :d]
                    fz, fw = (Dz[va] - mz) @ a, (Dw[va][:, iw] - mw[iw]) @ b
                    fz, fw = fz - fz.mean(0), fw - fw.mean(0)
                    rh = (fz * fw).sum(0) / np.sqrt((fz ** 2).sum(0) * (fw ** 2).sum(0))
                    Swi = Sw[np.ix_(iw, iw)]
                    rp = np.array([a[:, j] @ Cp[:, iw] @ b[:, j] / np.sqrt(a[:, j] @ Sz @ a[:, j] * b[:, j] @ Swi @ b[:, j]) for j in range(d)])
                    J[(B, lam)], Jhat[(B, lam)] = rp.sum(), rh.sum()
                    eta = max(eta, np.abs(rh - rp).max())
            assert max(abs(Jhat[c] - scores[c]) for c in J) < 1e-8, "re-implementation differs from RawDictionary._select"
            ch = max(Jhat, key=Jhat.get)
            regrets.append(max(J.values()) - J[ch]); etas.append(eta); spreads.append(max(J.values()) - min(J.values()))
            picks.append(ch)
            assert regrets[-1] <= 2 * d * eta + 1e-12
        res.append((m, np.mean(regrets), np.mean(etas), np.mean(spreads), picks))
    ok_rate = 2.5 < res[0][2] / res[-1][2] < 6.5                                       # 16x more rows: eta / ~4
    check("T16(b) held-out selection: regret <= 2 d eta (every rep), eta ~ m^-1/2, regret -> 0",
          ok_rate and res[-1][1] < 0.05 * res[-1][3] and res[0][1] > res[1][1] > res[2][1],
          "; ".join(f"pool {m}: regret {g:.3f} / spread {s:.3f}, eta {e:.3f}, picks {sorted(set(p))}" for m, g, e, s, p in res))


# ------------------------------------------------------------------ Corollary 9c (when X-conditioning is not needed)
def cor9c_xcond_rank():
    """Plain (unconditional) CCA attains the bound R^2(L | X, E_z) when d >= k + r and the X-part of Z is visible in W
    (single shared index, as in the DGP); it falls below when the X-part has higher rank than d - k allows, or when it
    is invisible in W (Z and W read independent X-indices), however large d is."""
    out = {}
    for case, d in (("shared index", 3), ("rank 3", 3), ("invisible", 8)):
        rng = np.random.default_rng(49)
        n, k, px, pz, pw = 200_000, 2, 3, 24, 20
        X, L = rng.normal(size=(n, px)), rng.normal(size=(n, k))
        Lz, Lw = rng.normal(size=(pz, k)) * (0.2 if case == "invisible" else 1.0), rng.normal(size=(pw, k))
        if case == "shared index":
            idx = X @ rng.normal(size=px)
            Xz, Xw = 3 * np.outer(idx, rng.normal(size=pz)), 3 * np.outer(idx, rng.normal(size=pw))
        elif case == "rank 3":
            Xz, Xw = 3 * X @ rng.normal(size=(px, pz)), 3 * X @ rng.normal(size=(px, pw))
        else:                                          # Z reads X1 along its own L-loading, W reads X2: invisible in W
            Xz, Xw = 8 * np.outer(X[:, 0], Lz[:, 0] / np.linalg.norm(Lz[:, 0])), 3 * np.outer(X[:, 1], rng.normal(size=pw))
        Ez = L @ Lz.T + Xz + rng.normal(size=(n, pz)) * np.exp(rng.normal(scale=0.5, size=pz))
        Ew = L @ Lw.T + Xw + rng.normal(size=(n, pw)) * np.exp(rng.normal(scale=0.5, size=pw))
        zp, _ = XCondCCAProjector(d, ridge=0.0, xcond=False).fit(Ez, Ew, X).transform(Ez, Ew)
        zx, _ = XCondCCAProjector(d, ridge=0.0, xcond=True).fit(Ez, Ew, X).transform(Ez, Ew)
        bound = np.mean([r2(L[:, j], Ez, X) for j in range(k)])
        out[case] = (bound, np.mean([r2(L[:, j], zp, X) for j in range(k)]), np.mean([r2(L[:, j], zx, X) for j in range(k)]))
    (b1, g1, x1), (b3, g3, x3), (bi, gi, xi_) = out["shared index"], out["rank 3"], out["invisible"]
    check("C9c plain CCA attains the bound iff d >= k + r AND the X-part is visible across modalities; X-conditional always does",
          abs(b1 - g1) < 2e-3 and g3 < b3 - 0.02 and gi < bi - 0.02 and max(abs(b1 - x1), abs(b3 - x3), abs(bi - xi_)) < 2e-3,
          f"bound / plain / X-cond: shared index (d=3) {b1:.4f} / {g1:.4f} / {x1:.4f}; rank-3 X (d=3) {b3:.4f} / {g3:.4f} / {x3:.4f}; "
          f"invisible X-part (d=8) {bi:.4f} / {gi:.4f} / {xi_:.4f}")


# ------------------------------------------------------------------ Proposition 17 (ASYM: valid but not efficient; label-free impossibility)
def prop17_asym():
    rng = np.random.default_rng(50)
    k, pz, pw, kq = 1, 8, 10, 1
    tau, beta, eta_q = 1.0, np.array([1.0]), np.array([1.2])
    Lz, Lw, Lq = rng.normal(size=(pz, k)), rng.normal(size=(pw, k)), rng.normal(size=(pw, kq)) * 1.5
    Pz, Pw = np.diag(np.exp(rng.normal(size=pz))), np.diag(np.exp(rng.normal(size=pw)))
    Peff = Lq @ Lq.T + Pw                                                             # W-private covariance (Q + noise)
    mC = np.linalg.solve(Peff, Lw) @ np.linalg.solve(Lw.T @ np.linalg.solve(Peff, Lw), beta)   # CCA's bridge direction
    c = (Lq @ eta_q)
    Pi = np.linalg.svd(Lw.T)[2][k:].T                                                 # basis of null(Lw')
    gain = (Pi.T @ c) @ np.linalg.solve(Pi.T @ Peff @ Pi, Pi.T @ c)
    s2u = 1.0 + eta_q @ eta_q - 2 * mC @ c + mC @ Peff @ mC
    Qc = np.linalg.solve(Lw @ Lw.T + Peff, Lw)
    Pc = np.linalg.solve(Lz @ Lz.T + Pz, Lz)
    g = np.random.default_rng(51)
    est = {"cca": [], "cca+controls": []}
    n, R = 4000, 300
    for _ in range(R):
        L, Q = g.normal(size=(n, k)), g.normal(size=(n, kq))
        A = L[:, 0] * 0.8 + g.normal(size=n)
        Rz = L @ Lz.T + g.normal(size=(n, pz)) * np.sqrt(np.diag(Pz))
        Rw = L @ Lw.T + Q @ Lq.T + g.normal(size=(n, pw)) * np.sqrt(np.diag(Pw))
        Y = tau * A + L @ beta + Q @ eta_q + g.normal(size=n)
        one = np.ones((n, 1))
        for name, ctrl in (("cca", np.zeros((n, 0))), ("cca+controls", Rw @ Pi)):
            Dm = np.column_stack([one, A, Rw @ Qc, ctrl]); Iv = np.column_stack([one, A, Rz @ Pc, ctrl])
            est[name].append(np.linalg.lstsq(Iv @ np.linalg.lstsq(Iv, Dm, rcond=None)[0], Y, rcond=None)[0][1])
    bias = np.mean(est["cca"]) - tau
    se = np.std(est["cca"]) / np.sqrt(R)
    ratio_mc = np.var(est["cca+controls"]) / np.var(est["cca"])
    ratio_th = (s2u - gain) / s2u
    check("P17(a) ASYM: CPF proxies stay valid (2SLS unbiased)", abs(bias) < 3 * se + 0.005, f"bias {bias:+.4f} (MC SE {se:.4f})")
    check("P17(b) efficiency loss = c' Pi (Pi' Psi Pi)^-1 Pi' c (W-private outcome directions as controls)",
          gain > 0 and abs(ratio_mc / ratio_th - 1) < 0.2, f"variance ratio with/without controls: theory {ratio_th:.3f}, Monte Carlo {ratio_mc:.3f}")
    # (c) the label-free law does not involve eta; Q is label-free indistinguishable from private noise.  For the r-dim
    #     private selection a label-free rule makes (here: top-r PCA of the private part), pick an ASYM law with the SAME
    #     label-free law whose outcome direction c is Psi-orthogonal to the selection: the rule gains nothing, CCA + all
    #     controls gains the full amount.  With eta = 0 (style model, same label-free law) CCA alone is already efficient.
    r = 2
    Sel = Pi @ np.linalg.eigh(Pi.T @ Peff @ Pi)[1][:, ::-1][:, :r]
    Mcomp = Pi @ np.linalg.svd(Sel.T @ Peff @ Pi)[2][r:].T                            # private directions Psi-orthogonal to Sel
    c2 = Peff @ Mcomp[:, 0] * 0.3                                                      # outcome covariance direction of the new law
    gain_sel = (Sel.T @ c2) @ np.linalg.solve(Sel.T @ Peff @ Sel, Sel.T @ c2)
    gain_all = (Pi.T @ c2) @ np.linalg.solve(Pi.T @ Peff @ Pi, Pi.T @ c2)
    check("P17(c) no label-free budgeted rule is efficient for every ASYM law with its label-free distribution",
          gain_sel < 1e-12 and gain_all > 1e-3, f"in the constructed law: top-{r} private-PCA controls gain {gain_sel:.1e}, all private controls gain {gain_all:.4f}")


# ------------------------------------------------------------------ Proposition 18 (covariate adjustment vs proximal: crossover)
def closed_forms(eps, pi=0.8, s_nu=1.0, beta=1.0, s_e=1.0, a=1.0, b=1.0, nz=3):
    sz, sw = eps * nz, eps                         # nz treatment-side proxies of variance sz each = one of variance eps
    v = 1 / (1 + nz * a * a / sz + b * b / sw)
    bias = beta * pi * v / (pi * pi * v + s_nu)
    Vcov = (s_e + beta ** 2 * v * s_nu / (pi * pi * v + s_nu)) / (pi * pi * v + s_nu)
    s = pi * pi + s_nu
    alpha, wA = pi / s, s_nu / s
    zeff = sz / nz
    H = a * a * wA * wA / (a * a * wA + zeff)
    Vpx = (s_e + (beta / b) ** 2 * sw) * (1 / s + alpha ** 2 / H)
    return bias, Vcov, Vpx


def prop18_crossover():
    eps_grid = [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125]
    nstar = []
    for e in eps_grid:
        b, vc, vp = closed_forms(e)
        nstar.append((vp - vc) / b ** 2)
    prod = np.array(nstar) * np.array(eps_grid)
    check("P18(a) crossover n* = (V_prox - V_cov) / bias^2 grows like 1/eps as the proxies sharpen",
          np.all(np.diff(nstar) > 0) and abs(prod[-1] / prod[-2] - 1) < 0.05,
          "n* = " + ", ".join(f"{n_:.0f} (eps {e})" for n_, e in zip(nstar, eps_grid)) + f"; n* x eps -> {prod[-1]:.1f}")
    eps = 0.025
    b, vc, vp = closed_forms(eps)
    ns = (vp - vc) / b ** 2
    rng = np.random.default_rng(52)
    out = {}
    for n in (int(ns / 6), int(ns * 6)):
        ec, ep = [], []
        for _ in range(3000):
            L = rng.normal(size=n)
            A = 0.8 * L + rng.normal(size=n)
            Z = L[:, None] + rng.normal(scale=np.sqrt(3 * eps), size=(n, 3))
            W = L + rng.normal(scale=np.sqrt(eps), size=n)
            Y = 1.0 * A + L + rng.normal(size=n)
            one = np.ones(n)
            ec.append(np.linalg.lstsq(np.column_stack([one, A, Z, W]), Y, rcond=None)[0][1])
            Dm, Iv = np.column_stack([one, A, W]), np.column_stack([one, A, Z])
            ep.append(np.linalg.lstsq(Iv @ np.linalg.lstsq(Iv, Dm, rcond=None)[0], Y, rcond=None)[0][1])
        out[n] = (np.mean((np.array(ec) - 1) ** 2), np.mean((np.array(ep) - 1) ** 2), np.mean(ec) - 1, np.std(ec) / np.sqrt(len(ec)))
    (n_lo, (c_lo, p_lo, _, _)), (n_hi, (c_hi, p_hi, b_hi, se_hi)) = out.items()
    check("P18(b) Monte Carlo: covariate adjustment wins below n*, the proximal estimator above it",
          c_lo < p_lo and p_hi < c_hi and abs(b_hi - b) < 3 * se_hi,
          f"n* = {ns:.0f}; n = {n_lo}: MSE cov {c_lo:.5f} < prox {p_lo:.5f}; n = {n_hi}: prox {p_hi:.6f} < cov {c_hi:.6f}; "
          f"covariate-adjustment bias at n = {n_hi}: {b_hi:+.4f} (MC SE {se_hi:.4f}) vs formula {b:+.4f}")



# ---------------------------------------------------------------------------------------------------------------------
# Theorem 4 (identification without linearity; paper section 5, supplement section S5).  Exact population algebra with
# finite alphabets: L has K = 3 states, M_z = (Y, S) with content Y nonlinear in L and style S independent, M_w a
# 40-level nonlinear emission of L.  T = E[ . (M_w) | M_z] is the matrix Q = J / sqrt(p_z p_w') in L^2 coordinates.
def _nl_law(n_s=1, q=None, tie=False):
    K, n_y, n_w = 3, 6, 40
    pL = np.array([0.30, 0.45, 0.25])

    def emis(sc):
        e = np.exp(sc - sc.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    yy = np.arange(n_y)
    PY = emis(np.stack([2.0 * np.cos(1.3 * (l + 1) * yy) + 0.4 * (yy - 2.5) ** 2 * (l == 1) for l in range(K)]))
    tw = np.linspace(-2, 2, n_w)
    centres = (-0.7, 0.1, 0.8) if not tie else (-0.7, 0.1, 0.1)
    PW = emis(np.stack([-(np.tanh(1.5 * tw) - c) ** 2 / 0.08 + 0.6 * np.sin(3 * tw) * (l == 2 and not tie)
                        for l, c in enumerate(centres)]))
    q = np.ones(n_s) / n_s if q is None else np.asarray(q, float) / np.sum(q)
    PZ = (PY[:, :, None] * q[None, None, :]).reshape(K, n_y * n_s)          # z = y * n_s + s
    return pL, PZ, PW


def _nl_canon(pL, PZ, PW):
    J = (PZ * pL[:, None]).T @ PW
    pz, pw = J.sum(1), J.sum(0)
    U, sv, Vt = np.linalg.svd(J / np.sqrt(np.outer(pz, pw)))
    f = U[:, 1:] / np.sqrt(pz)[:, None]              # drop the trivial pair (constants, singular value 1)
    g = Vt[1:].T / np.sqrt(pw)[:, None]
    return sv, sv[1:], f, g, pz, pw, J


def _wls_resid(y, F, w):
    A = np.column_stack([np.ones(len(y)), F]) * np.sqrt(w)[:, None]
    coef = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)[0]
    return float(np.max(np.abs(np.column_stack([np.ones(len(y)), F]) @ coef - y)))


def theorem4_nonlinear_identification():
    K = 3
    pL, PZ, PW = _nl_law(n_s=8, q=[9, 1, 3, 7, 2, 5, 1, 4])
    sv, s, f, g, pz, pw, J = _nl_canon(pL, PZ, PW)
    check("T4 trivial singular value is 1 (constants) and exactly K-1 nonlinear canonical correlations are nonzero",
          abs(sv[0] - 1) < 1e-12 and s[K - 2] > 1e-3 and s[K - 1:].max() < 1e-12,
          f"top {np.round(sv[:5], 6).tolist()} (K = {K})")
    # (a) factorization T = A B*: f_j(z) = E[phi_j(L) | z] with phi_j = E[g_j(W) | L] / s_j; and the posterior form
    post_z = (PZ * pL[:, None]).T / pz[:, None]
    post_w = (PW * pL[:, None]).T / pw[:, None]
    fac = max(float(np.max(np.abs(f[:, j] - post_z @ (PW @ g[:, j]) / s[j]))) for j in range(K - 1))
    fac_w = max(float(np.max(np.abs(g[:, j] - post_w @ (PZ @ f[:, j]) / s[j]))) for j in range(K - 1))
    aff = max(_wls_resid(f[:, j], post_z[:, :K - 1], pz) for j in range(K - 1))
    aff_w = max(_wls_resid(post_w[:, k], g[:, :K - 1], pw) for k in range(K))
    check("T4(a,c) canonical functions = posterior means E[phi(L)|M] and an invertible affine map of P(L|M)",
          max(fac, fac_w, aff, aff_w) < 1e-10,
          f"factorisation residual z {fac:.1e} / w {fac_w:.1e}; affine-in-posterior residual z {aff:.1e} / w {aff_w:.1e}")
    # (a) style invariance: no style vs 8-level skewed style vs 12-level style -- same correlations, f_j constant in s
    _, s0, f0, g0, *_ = _nl_canon(*_nl_law(n_s=1))
    _, s12, f12, g12, *_ = _nl_canon(*_nl_law(n_s=12, q=np.arange(1, 13) ** 2))
    d_sv = max(float(np.max(np.abs(s[:K - 1] - s0[:K - 1]))), float(np.max(np.abs(s12[:K - 1] - s0[:K - 1]))))
    spread = float(np.max(np.ptp(f[:, :K - 1].reshape(-1, 8, K - 1), axis=1)))
    same_g = min(abs(float((pw * g[:, j] * g0[:, j]).sum())) for j in range(K - 1))
    check("T4(a) style of any law changes neither the canonical correlations nor the functions (f_j constant in s)",
          d_sv < 1e-12 and spread < 1e-10 and same_g > 1 - 1e-10,
          f"max |delta sigma| {d_sv:.1e}; max spread of f_j over style values {spread:.1e}; |<g_j, g_j^0>| >= {same_g:.12f}")
    # (b) nonlinear heads: the X-conditional spectral contrastive loss over ALL functions -> -sum_{j<=d} sigma_j^2
    d = K - 1
    rng = np.random.default_rng(4)

    def loss(theta):
        F = theta[:len(pz) * d].reshape(len(pz), d)
        G = theta[len(pz) * d:].reshape(len(pw), d)
        F = F - pz @ F
        G = G - pw @ G
        pos = np.trace(F.T @ J @ G)
        neg = np.trace((F.T * pz) @ F @ (G.T * pw) @ G)
        return -2 * pos + neg
    best = min((minimize(loss, rng.normal(size=(len(pz) + len(pw)) * d) * 0.3, method="L-BFGS-B",
                         options={"maxiter": 20000, "maxfun": 200000, "gtol": 1e-12, "ftol": 1e-15})
                for _ in range(3)), key=lambda r: r.fun)
    Fh = best.x[:len(pz) * d].reshape(len(pz), d)
    Fh = Fh - pz @ Fh
    Wz = np.sqrt(pz)[:, None]
    cos = principal_cos(Wz * Fh, Wz * f[:, :d])
    check("T4(b) nonlinear contrastive minimum = -sum_{j<=d} sigma_j^2; minimiser spans the top-d canonical functions",
          abs(best.fun + (s[:d] ** 2).sum()) < 1e-7 and cos.min() > 1 - 1e-6,
          f"L-BFGS {best.fun:.10f} vs {-(s[:d] ** 2).sum():.10f}; principal cosines {np.round(cos, 9).tolist()}")
    # (b) dictionary limit: linear CCA of (all functions of M_z, nested bin dictionaries of M_w) increases to sigma_j
    rho = []
    for nb in (2, 4, 8, 20, 40):
        Jb = J.reshape(len(pz), nb, -1).sum(2)
        sb = np.linalg.svd(Jb / np.sqrt(np.outer(Jb.sum(1), Jb.sum(0))), compute_uv=False)[1:K]
        rho.append(np.pad(sb, (0, K - 1 - len(sb))))          # a 2-bin dictionary has one non-trivial direction
    rho = np.array(rho)
    check("T4(b) CCA on nested dictionaries: canonical correlations non-decreasing, equal to sigma_j when dense",
          np.all(np.diff(rho, axis=0) > -1e-12) and np.max(np.abs(rho[-1] - s[:K - 1])) < 1e-12,
          f"rho_1 by #bins 2/4/8/20/40: {np.round(rho[:, 0], 5).tolist()}; rho_2: {np.round(rho[:, 1], 5).tolist()}")
    # (c) completeness inherited: E[W~ | L = l_k] (k = 1..K) affinely independent  <=>  rank [1, mu] = K
    mu = PW @ g[:, :K - 1]
    sm = np.linalg.svd(np.column_stack([np.ones(K), mu]), compute_uv=False)
    # ... and needs a complete raw modality: two latent states with the same M_w law -> rank drops, completeness fails
    _, st, ft, gt, _, pwt, _ = _nl_canon(*_nl_law(n_s=1, tie=True))
    PWt = _nl_law(n_s=1, tie=True)[2]
    smt = np.linalg.svd(np.column_stack([np.ones(K), PWt @ gt[:, :K - 1]]), compute_uv=False)
    check("T4(c) canonical proxies are complete for L (affinely independent conditional means) when M_w is",
          sm.min() > 1e-3, f"singular values of [1, E(W~|L)] {np.round(sm, 4).tolist()}")
    check("T4(c) the completeness of the raw modality is needed: equal M_w laws for two states -> rank K-2, not complete",
          st[K - 2] < 1e-12 and smt.min() < 1e-10,
          f"nonzero canonical correlations {np.round(st[:K - 1], 6).tolist()}; smallest singular value {smt.min():.1e}")


if __name__ == "__main__":
    for f in (lemma1_pool_vs_insample, lemma3_contrastive_equals_cca, lemma4_cca_is_linear_posterior_mean,
              prop5_pca_loses_cca_keeps, lemma6_rank_completeness, prop8_proximal_vs_covariate, prop9_x_conditioning,
              theorem11_optimality,
              # section 7: the final pipeline
              theorem12_dictionary, prop12b_summary_loses, prop13_phase, lemma6b_completeness, theorem14_ridge_contrastive,
              prop15_ridge_noise, theorem16_selection, cor9c_xcond_rank, prop17_asym, prop18_crossover,
              # paper Theorem 4: identification without linearity
              theorem4_nonlinear_identification):
        f()
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    raise SystemExit(1 if FAILS else 0)
