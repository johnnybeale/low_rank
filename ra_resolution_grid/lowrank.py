"""Low-rank methods for time-resolved data, X = A P.

Conventions
-----------
X : (m, T) data, m detector channels (wavelengths / Miller indices), T time points.
A : (m, n) pure-state signatures (columns).
P : (n, T) state populations (rows).
K : (n, n) rate matrix with dp/dt = K p.  K[j, i] = rate i -> j (i != j),
    diagonal K[i, i] = -sum_j K[j, i], so every COLUMN sums to zero and
    sum(p) is conserved.

Methods
-------
paper_svd_recipe   the procedure as written in the draft (V* = B, U = A Psi, ...)
global_fit         sum-of-exponentials fit (variable projection) -> rates + DAS
target_fit         kinetic-model fit (variable projection) -> rates, SADS (A), P
nmf                non-negative matrix factorisation with restarts
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares, linear_sum_assignment, nnls
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning


# --------------------------------------------------------------------------
# kinetic models
# --------------------------------------------------------------------------
def K_from_edges(n: int, edges) -> np.ndarray:
    """edges: iterable of (i, j, k) meaning state i -> state j with rate k."""
    K = np.zeros((n, n))
    for i, j, k in edges:
        K[j, i] += k
        K[i, i] -= k
    return K


def linear_K(rates) -> np.ndarray:
    """1 -> 2 -> ... -> n, rates[i] is the (i+1)->(i+2) rate."""
    n = len(rates) + 1
    return K_from_edges(n, [(i, i + 1, k) for i, k in enumerate(rates)])


def parallel_K(rates) -> np.ndarray:
    """1..n-1 each -> n (many-to-one)."""
    n = len(rates) + 1
    return K_from_edges(n, [(i, n - 1, k) for i, k in enumerate(rates)])


def populations(K: np.ndarray, p0, t) -> np.ndarray:
    """P (n, T) with p(t) = expm(K t) p0.  Eigen route, expm fallback when
    K is (near-)defective, e.g. two equal rates in a chain."""
    p0 = np.asarray(p0, float)
    t = np.asarray(t, float)
    w, R = np.linalg.eig(K)
    if np.linalg.cond(R) < 1e8:
        c = np.linalg.solve(R, p0)
        P = (R * c) @ np.exp(np.outer(w, t))
        return P.real
    return np.array([expm(K * ti) @ p0 for ti in t]).T


# --------------------------------------------------------------------------
# synthetic spectra / data
# --------------------------------------------------------------------------
def gaussian_spectra(wl, centers, widths, amps=None) -> np.ndarray:
    centers = np.atleast_1d(centers)
    widths = np.broadcast_to(np.atleast_1d(widths), centers.shape)
    amps = np.ones_like(centers, float) if amps is None else np.broadcast_to(amps, centers.shape)
    return np.stack([a * np.exp(-0.5 * ((wl - c) / w) ** 2)
                     for c, w, a in zip(centers, widths, amps)], axis=1)


def add_noise(X, frac, rng) -> np.ndarray:
    """Gaussian noise with sigma = frac * max|X|."""
    return X + frac * np.abs(X).max() * rng.standard_normal(X.shape)


# --------------------------------------------------------------------------
# SVD and rank
# --------------------------------------------------------------------------
def svd(X, n=None):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    if n is None:
        return U, s, Vt
    return U[:, :n], s[:n], Vt[:n]


def estimate_rank(X, sigma=None) -> int:
    """Number of singular values above the noise edge.
    sigma known: largest noise singular value ~ sigma (sqrt(m) + sqrt(T)).
    sigma unknown: Gavish & Donoho (2014) optimal hard threshold."""
    m, T = X.shape
    s = np.linalg.svd(X, compute_uv=False)
    if sigma is not None:
        thr = sigma * (np.sqrt(m) + np.sqrt(T))
    else:
        beta = min(m, T) / max(m, T)
        omega = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
        thr = omega * np.median(s)
    return int(np.sum(s > thr))


# --------------------------------------------------------------------------
# the draft's recipe, as written
# --------------------------------------------------------------------------
def _fit_single_exp(t, v):
    """v ~ a exp(-k t) + c, k >= 0.  Returns k."""
    best = None
    for k0 in np.logspace(np.log10(1 / t.max()), np.log10(1 / t[t > 0].min()), 12):
        def res(p):
            k = np.exp(p[0])
            E = np.stack([np.exp(-k * t), np.ones_like(t)], 1)
            coef, *_ = np.linalg.lstsq(E, v, rcond=None)
            return E @ coef - v
        r = least_squares(res, [np.log(k0)])
        if best is None or r.cost < best.cost:
            best = r
    return float(np.exp(best.x[0]))


def paper_svd_recipe(X, t, n, model="linear"):
    """Literal implementation of the draft's 'Asserting a rate model' steps:

    1. SVD, keep n components:  X = U S V*.
    2. Take V* = B, i.e. assume each right singular vector is one exp(lambda t);
       fit a single exponential to each to get the eigenvalues of K.
    3. The draft's sparsity assumption: K's diagonal is set by the eigenvalues
       (largest |lambda| first; the smallest is taken as the stationary 0).
    4. Psi = eigenvectors of K;  A = U Psi^T  (the draft writes Psi^T U, which
       does not conform; this is the only order that does);  P = Psi S B.
    """
    U, s, Vt = svd(X, n)
    ks = np.array([_fit_single_exp(t, v) for v in Vt])
    order = np.argsort(ks)[::-1]
    rates = ks[order][:-1]  # drop the slowest as the lambda = 0 mode
    K = linear_K(rates) if model == "linear" else parallel_K(rates)
    w, Psi = np.linalg.eig(K)
    Psi = Psi.real
    A = U @ Psi.T
    P = Psi @ (s[:, None] * Vt)
    return dict(rates=rates, K=K, A=A, P=P, Psi=Psi, U=U, s=s, Vt=Vt)


# --------------------------------------------------------------------------
# variable-projection fits
# --------------------------------------------------------------------------
def _reduce(X, n_svd):
    """Project data onto its leading right-singular space.  Fitting Y = S V*
    instead of X gives the same rates (U orthonormal) at a fraction of the cost."""
    U, s, Vt = svd(X, n_svd)
    return U, s[:, None] * Vt


def _vp_residual(Y, B):
    coef, *_ = np.linalg.lstsq(B.T, Y.T, rcond=None)
    return (Y - coef.T @ B).ravel()


def _starts(t, n_rates, n_starts, rng):
    lo, hi = np.log(1 / t.max()), np.log(1 / t[t > 0].min())
    grid = np.linspace(lo, hi, n_rates + 2)[1:-1]
    yield grid[::-1]
    for _ in range(n_starts - 1):
        yield np.sort(rng.uniform(lo, hi, n_rates))[::-1]


def exp_basis(t, rates, offset=True):
    B = [np.exp(-k * t) for k in rates]
    if offset:
        B.append(np.ones_like(t))
    return np.array(B)


def global_fit(X, t, n_rates, offset=True, n_starts=12, seed=0, n_svd=None):
    """Sum-of-exponentials (DAS) fit:  X ~ DAS @ B(k)."""
    rng = np.random.default_rng(seed)
    n_svd = n_svd or (n_rates + int(offset))
    U, Y = _reduce(X, n_svd)
    best = None
    for x0 in _starts(t, n_rates, n_starts, rng):
        r = least_squares(lambda p: _vp_residual(Y, exp_basis(t, np.exp(p), offset)), x0)
        if best is None or r.cost < best.cost:
            best = r
    rates = np.sort(np.exp(best.x))[::-1]
    B = exp_basis(t, rates, offset)
    DAS = np.linalg.lstsq(B.T, X.T, rcond=None)[0].T
    return dict(rates=rates, DAS=DAS, B=B, resid=rel_resid(X, DAS @ B))


def target_fit(X, t, K_builder, n_rates, p0, n_starts=12, seed=0, x0=None, n_svd=None):
    """Kinetic-model fit:  X ~ A @ P(K(k)),  A by linear least squares."""
    rng = np.random.default_rng(seed)
    n = len(p0)
    U, Y = _reduce(X, n_svd or n)
    f = lambda p: _vp_residual(Y, populations(K_builder(np.exp(p)), p0, t))
    starts = [np.log(x0)] if x0 is not None else _starts(t, n_rates, n_starts, rng)
    best = None
    for s0 in starts:
        r = least_squares(f, s0)
        if best is None or r.cost < best.cost:
            best = r
    rates = np.exp(best.x)
    return target_eval(X, t, K_builder, rates, p0)


def target_eval(X, t, K_builder, rates, p0):
    """A (SADS) and residual for fixed rates."""
    K = K_builder(np.asarray(rates))
    P = populations(K, p0, t)
    A = np.linalg.lstsq(P.T, X.T, rcond=None)[0].T
    return dict(rates=np.asarray(rates), K=K, P=P, A=A, resid=rel_resid(X, A @ P))


def permuted_chain_solutions(X, t, rates, p0):
    """Every ordering of the chain's rates fits the data equally well
    (same exponentials); the SADS differ.  Returns one entry per ordering."""
    out = []
    for perm in itertools.permutations(rates):
        r = target_eval(X, t, linear_K, perm, p0)
        r["min_A"] = r["A"].min() / np.abs(r["A"]).max()
        out.append(r)
    return out


def chain_fit_nonneg(X, t, p0, n_starts=12, seed=0):
    """Global fit for the rates, then pick the chain ordering whose SADS are
    least negative.  Non-negativity is what breaks the ordering degeneracy."""
    g = global_fit(X, t, len(p0) - 1, n_starts=n_starts, seed=seed)
    sols = permuted_chain_solutions(X, t, g["rates"], p0)
    best = max(sols, key=lambda r: r["min_A"])
    best["n_orderings"] = len(sols)
    best["n_nonneg"] = sum(r["min_A"] > -0.05 for r in sols)
    return best


# --------------------------------------------------------------------------
# NMF
# --------------------------------------------------------------------------
def nmf(X, n, restarts=10, seed=0, clip=True, max_iter=5000):
    """sklearn NMF (coordinate descent, Frobenius loss).  Negative entries
    (noise, or real negative signal in difference data) must be removed
    first; clip=True sets them to zero and reports how much was lost."""
    Xn = np.clip(X, 0, None) if clip else X
    lost = np.linalg.norm(X - Xn) / np.linalg.norm(X)
    sols = []
    for r in range(restarts):
        model = NMF(n_components=n, init="random", random_state=seed + r,
                    max_iter=max_iter, tol=1e-6)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            W = model.fit_transform(Xn)
        H = model.components_
        sols.append((rel_resid(X, W @ H), W, H))
    sols.sort(key=lambda z: z[0])
    resid, A, P = sols[0]
    # fix the scale ambiguity so populations sum to ~1 (non-negative weights)
    d, _ = nnls(P.T, np.ones(P.shape[1]))
    d = np.where(d > 0, d, 1.0)
    A, P = A / d, P * d[:, None]
    return dict(A=A, P=P, resid=resid, clipped_fraction=lost, all=sols)


def nmf_spread(sols, ref_A, top=5):
    """Non-uniqueness: worst spectral cosine to the truth over the `top` best restarts."""
    return min(match(ref_A.T, W.T)[1] for _, W, _ in sols[:top])


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def rel_resid(X, Xhat):
    return float(np.linalg.norm(X - Xhat) / np.linalg.norm(X))


def match(true_rows, est_rows, absolute=False):
    """Hungarian matching of components (rows) by cosine similarity.
    Returns (perm, mean cosine, per-component cosines) with est_rows[perm[i]]
    matched to true_rows[i].  absolute=True ignores sign (for SVD vectors)."""
    T = true_rows / np.linalg.norm(true_rows, axis=1, keepdims=True)
    E = est_rows / np.maximum(np.linalg.norm(est_rows, axis=1, keepdims=True), 1e-300)
    C = T @ E.T
    if absolute:
        C = np.abs(C)
    ri, ci = linear_sum_assignment(-C)
    cos = C[ri, ci]
    return ci, float(cos.mean()), cos


def score(truth, A, P):
    """Mean cosine of recovered spectra (A columns) and kinetics (P rows), and
    mean relative spectral error.  Components are paired once, on the spectra,
    and that pairing is used for P.  If fewer components were recovered than
    exist, each missing one counts as cosine 0 / error 1."""
    n_true = truth["A"].shape[1]
    perm, _, cosv = match(truth["A"].T, A.T)
    rows = np.arange(n_true) if len(perm) == n_true else \
        linear_sum_assignment(-_cos(truth["A"].T, A.T))[0]
    At, Ae = truth["A"][:, rows], A[:, perm]
    Pt, Pe = truth["P"][rows], P[perm]
    cP = np.sum(Pt * Pe, 1) / (np.linalg.norm(Pt, axis=1) * np.linalg.norm(Pe, axis=1) + 1e-300)
    # relative L2 error of each spectrum after its best scale; unlike the cosine
    # it does not saturate when the true spectra themselves are nearly parallel
    c = np.sum(Ae * At, 0) / np.maximum(np.sum(Ae * Ae, 0), 1e-300)
    err = np.linalg.norm(Ae * c - At, axis=0) / np.linalg.norm(At, axis=0)
    miss = n_true - len(perm)
    return dict(cos_A=float(np.sum(cosv) / n_true), cos_P=float(np.sum(cP) / n_true),
                err_A=float((np.sum(err) + miss) / n_true))


def _cos(T, E):
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-300)
    return T @ E.T
