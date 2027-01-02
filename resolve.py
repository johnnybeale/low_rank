"""Kinetically constrained resolution of X = A P with non-negativity.

Idea
----
A global fit gives X ~ DAS @ B, with B the rows exp(-k_i t) and a constant
(eigenvalues Lambda = diag(-k_1 .. -k_{n-1}, 0)).  EVERY first-order model with
these eigenvalues produces populations P = M B for some invertible n x n M, and
then A = DAS M^-1 -- with exactly the same fit to the data.  The data cannot
choose M; physics can:

  closure          1^T P = 1                ->  1^T M = (0, .., 0, 1)       (linear)
  initial state    P(0) = p0 (if known)     ->  M 1 = p0                     (linear)
  valid kinetics   K = M Lambda M^-1 has non-negative off-diagonal rates
  real signals     A + alpha g >= 0   (g = ground-state spectrum for
                   difference data, alpha >= 0; alpha = 0 for absolute data)

M is parametrised on the null space of the linear constraints, and the set of
M that satisfy the inequalities (to within noise) is explored by many
constrained optimisations.  Output:
  * candidate topologies (chain orderings, parallel) and whether each is feasible
  * the feasible band of spectra and of every rate constant k_ij
  * a point estimate: the feasible model with the sparsest K (fewest
    significant rate constants), i.e. the most parsimonious mechanism.
  * a lack-of-fit ratio that flags data a first-order n-state model cannot
    describe (e.g. dispersive kinetics), where the band would be meaningless.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares, nnls, minimize_scalar

import lowrank as lr
from ckd_signal import ROOT_RTOL, SignalConstraint, SignalConstraintError

FEAS_TOL = 0.05   # infeasibility below this = feasible (true models score ~0.002, wrong ones >10)
EDGE_REL = 0.05   # a rate constant counts as an edge if > EDGE_REL x slowest fitted rate
SPREAD_TOL = 0.05  # feasible solutions differing from the estimate by more than this = ambiguous
LOF_TOL = 1.02    # lack-of-fit ratio above this = first-order model with n states is inadequate


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _model_M(K, p0, rates):
    """M for a given rate matrix, with columns ordered like B's rows
    (rates..., then the stationary mode)."""
    w, R = np.linalg.eig(K)
    w, R = w.real, R.real
    c = np.linalg.solve(R, p0)
    cols = []
    used = set()
    for k in list(rates) + [0.0]:
        j = min((j for j in range(len(w)) if j not in used), key=lambda j: abs(w[j] + k))
        used.add(j)
        cols.append(R[:, j] * c[j])
    return np.array(cols).T


class KineticSpace:
    """The (n-1)^2 (p0 known) or n(n-1) (p0 unknown) dimensional space of M."""

    def __init__(self, X, t, n, p0=None, g=None, sigma=None, n_starts=12, seed=0, alpha_max=np.inf,
                 max_rows=None, *, signal_budget: float | None = None):
        self.X, self.t, self.n = X, t, n
        self.p0 = None if p0 is None else np.asarray(p0, float)
        self.alpha_max = alpha_max
        self.alpha_fixed: float | None = None
        self.signal: SignalConstraint | None = None
        if signal_budget is not None:
            # Map grids arrive in float32. Use the same precision for profiling
            # and testing the boundary, including the product alpha * g.
            if g is not None:
                g = np.asarray(g, dtype=np.float64)
            if g is not None and (
                np.shape(g) != (len(X),) or not np.all(np.isfinite(g)) or np.any(g < 0)
            ):
                msg = "the reference above the floor must be finite and non-negative on every row"
                raise SignalConstraintError(msg)
            if sigma is None and X.size <= n * (len(X) + 1):
                msg = f"no residual degrees of freedom for {len(t)} delays and {n} states"
                msg += ", supply sigma"
                raise SignalConstraintError(msg)
        self.g = g
        gf = lr.global_fit(X, t, n - 1, n_starts=n_starts, seed=seed)
        self.rates, self.DAS, self.B = gf["rates"], gf["DAS"], gf["B"]
        self.Lam = np.diag(np.r_[-self.rates, 0.0])
        fit = self.DAS @ self.B
        self.sigma = sigma if sigma is not None else float(
            np.linalg.norm(X - fit) / np.sqrt(X.size - n * (X.shape[0] + 1)))
        self.resid = lr.rel_resid(X, fit)
        # lack of fit: kinetic residual variance over the variance left after a
        # rank-n SVD (a model-free noise estimate).  ~1 for a correct first-order
        # model; > 1 for dispersive kinetics, missing states, etc.
        m, T = X.shape
        sv = np.linalg.svd(X, compute_uv=False)
        if m > n and T > n and np.any(sv[n:]):
            var_svd = np.sum(sv[n:] ** 2) / ((m - n) * (T - n))
            var_kin = np.linalg.norm(X - fit) ** 2 / (X.size - (m * n + n - 1))
            self.lof = float(var_kin / var_svd)
        else:
            self.lof = np.nan
        # linear constraints on vec(M) (row-major)
        rows, rhs = [], []
        for j in range(n):  # 1^T M e_j
            r = np.zeros((n, n)); r[:, j] = 1
            rows.append(r.ravel()); rhs.append(1.0 if j == n - 1 else 0.0)
        if self.p0 is not None:
            for i in range(n - 1):  # e_i^T M 1 = p0_i (last one redundant)
                r = np.zeros((n, n)); r[i, :] = 1
                rows.append(r.ravel()); rhs.append(self.p0[i])
        C, d = np.array(rows), np.array(rhs)
        self.m0 = np.linalg.lstsq(C, d, rcond=None)[0]
        self.N = null_space(C)
        self.dim = self.N.shape[1]
        # scale for rate penalties, and per-state spectral noise
        self.kscale = self.rates.min()
        self.Ascale = np.abs(self.DAS).max()
        # constraints are checked on a subset of rows (channels / voxels) when the
        # data are large: the rows with the strongest signal, where they bind,
        # plus a random sample.  Final spectra always use every row.
        if max_rows is not None and m > max_rows:
            rng = np.random.default_rng(seed)
            strong = np.argsort(-np.abs(X).max(1))[: int(0.8 * max_rows)]
            rest = np.setdiff1d(np.arange(m), strong)
            self.rows = np.sort(np.r_[strong, rng.choice(rest, max_rows - len(strong), replace=False)])
        else:
            self.rows = np.arange(m)
        self.DAS_c = self.DAS[self.rows]
        self.g_c = None if g is None else g[self.rows]
        if signal_budget is not None:
            self.signal = SignalConstraint.from_fit(
                X[self.rows] - fit[self.rows], self.B, pooled=self.sigma, budget=signal_budget
            )

    # ---- parametrisation --------------------------------------------------
    def M(self, theta):
        return (self.m0 + self.N @ theta).reshape(self.n, self.n)

    def theta_of(self, M):
        return np.linalg.lstsq(self.N, M.ravel() - self.m0, rcond=None)[0]

    def unpack(self, theta, alpha=0.0):
        M = self.M(theta)
        Minv = np.linalg.inv(M)
        A = self.DAS @ Minv
        K = M @ self.Lam @ Minv
        P = M @ self.B
        return dict(M=M, A=A, K=K, P=P, A_abs=A + alpha * self.g[:, None] if self.g is not None else A,
                    alpha=alpha)

    def unpack_c(self, theta, alpha=0.0):
        """As unpack, but spectra only on the constraint rows (fast)."""
        M = self.M(theta)
        Minv = np.linalg.inv(M)
        A = self.DAS_c @ Minv
        return dict(M=M, Minv=Minv, A=A, K=M @ self.Lam @ Minv, P=M @ self.B,
                    A_abs=A + alpha * self.g_c[:, None] if self.g_c is not None else A)

    def sigma_A(self, P):
        """Std of each state spectrum from the data noise: sigma sqrt(diag((P P^T)^-1))."""
        return self.sigma * np.sqrt(np.clip(np.diag(np.linalg.inv(P @ P.T)), 0, None))

    # ---- feasibility -------------------------------------------------------
    def violations(self, theta, alpha=0.0):
        """Residual vector of constraint violations, each in noise units
        (spectra) or relative to the fastest rate (rate constants)."""
        try:
            s = self.unpack_c(theta, alpha)
            if self.signal is None:
                sA = np.maximum(self.sigma_A(s["P"]), 1e-12)
                vA = np.clip(-s["A_abs"] / sA[None, :] - 2.0, 0, None)
                vA = vA.ravel() / np.sqrt(vA.size)
            else:
                vA = self.signal.excess(s["A_abs"], s["Minv"])
        except np.linalg.LinAlgError:
            count = self.n if self.signal is not None else len(self.rows) * self.n
            return np.full(count + self.n * self.n + 2, 1e3)
        Koff = s["K"] - np.diag(np.diag(s["K"]))
        vK = np.clip(-Koff / self.kscale - 0.01, 0, None) * 10
        np.fill_diagonal(vK, 0)
        cond = max(np.linalg.cond(s["M"]) / 1e6 - 1, 0)
        va = 0.0
        if alpha > self.alpha_max:
            va = (alpha / self.alpha_max - 1) * 10 if self.alpha_max > 0 else np.inf
        return np.r_[vA, vK.ravel(), cond, va]

    def infeasibility(self, theta, alpha=0.0):
        violations = self.violations(theta, alpha)
        score = float(np.sum(violations ** 2))
        # A signal overshoot cannot spend the separate kinetic/conditioning tolerance.
        if self.signal is not None and np.any(
            violations[:self.n] > ROOT_RTOL * np.sqrt(self.signal.budget)
        ):
            return FEAS_TOL + score
        return score

    def min_alpha(self, theta):
        """Difference data: smallest alpha >= 0 that makes A + alpha g feasible
        (or the fixed value, when alpha is given from outside, e.g. Xtrapol8)."""
        if self.g is None:
            return 0.0
        if self.alpha_fixed is not None:
            return float(self.alpha_fixed)
        s = self.unpack_c(theta)
        if self.signal is not None:
            return self.signal.minimum_scale(s["A"], self.g_c, s["Minv"])
        sA = np.maximum(self.sigma_A(s["P"]), 1e-12)
        A, g = s["A"], self.g_c
        # need A[:, i] + alpha g >= -2 sA_i wherever g > 0
        need = np.divide(-A - 2 * sA[None, :], g[:, None], out=np.full_like(A, -np.inf),
                         where=g[:, None] > 1e-3 * g.max())
        return float(max(0.0, need.max()))


# --------------------------------------------------------------------------
# candidate topologies
# --------------------------------------------------------------------------
def candidate_models(ks: KineticSpace):
    """Chain orderings and parallel (many-to-one) assignments of the fitted rates."""
    n, rates = ks.n, ks.rates
    p0 = ks.p0 if ks.p0 is not None else np.eye(n)[0]
    out = []
    for perm in itertools.permutations(rates):
        out.append((f"chain {'→'.join(f'{k:.3g}' for k in perm)}", lr.linear_K(perm), p0))
    if ks.p0 is not None and np.count_nonzero(ks.p0) > 1:
        for perm in itertools.permutations(rates):
            out.append((f"parallel {', '.join(f'{k:.3g}' for k in perm)}", lr.parallel_K(perm), ks.p0))
    return out


def screen_candidates(ks: KineticSpace):
    """Constrained residual of each candidate: is its A (+ alpha g) non-negative?"""
    res = []
    for name, K, p0 in candidate_models(ks):
        try:
            M = _model_M(K, p0, ks.rates)
            th = ks.theta_of(M)
            if np.linalg.norm(ks.M(th) - M) > 1e-6 * np.linalg.norm(M):
                continue  # violates the linear constraints (e.g. wrong p0)
            a = ks.min_alpha(th)
            infeas = ks.infeasibility(th, a)
        except np.linalg.LinAlgError:
            continue  # (near-)degenerate candidate: singular M or P P^T
        res.append(dict(name=name, theta=th, alpha=a, infeas=infeas))
    res.sort(key=lambda r: r["infeas"])
    return res


# --------------------------------------------------------------------------
# exploring the feasible set
# --------------------------------------------------------------------------
def _sparsity(K, kscale):
    off = K - np.diag(np.diag(K))
    return np.sqrt(np.clip(off, 0, None) / kscale + 1e-4).ravel()


def explore(ks: KineticSpace, n_random=60, seed=0, seeds=()):
    """Collect feasible M's: (1) sparsest-K solutions from each start,
    (2) random linear objectives pushed to the edge of the feasible set."""
    rng = np.random.default_rng(seed)
    starts = list(seeds) + [rng.normal(0, 1, ks.dim) * 0.5 + (seeds[0] if seeds else 0)
                            for _ in range(n_random)]
    sols = []

    def run(th0, objective):
        def f(th):
            # The loss decreases with scale. During a free-scale search test
            # the nominal upper limit, then profile and penalise the actual
            # minimum at the endpoint just as for the discrete candidates.
            if (ks.signal is not None and ks.g is not None and np.isfinite(ks.alpha_max)
                    and ks.alpha_fixed is None):
                a = ks.alpha_max
            else:
                a = ks.min_alpha(th)
            return np.r_[ks.violations(th, a) * 30.0, objective(th) * 0.05]
        try:
            r = least_squares(f, th0, max_nfev=400)
        except (np.linalg.LinAlgError, ValueError):
            return None
        a = ks.min_alpha(r.x)
        if ks.infeasibility(r.x, a) < FEAS_TOL:
            return r.x, a
        return None

    for i, th0 in enumerate(starts):
        # sparse objective
        def obj_sparse(th):
            try:
                return _sparsity(ks.unpack_c(th)["K"], ks.kscale)
            except np.linalg.LinAlgError:
                return np.zeros(ks.n * ks.n)
        out = run(th0, obj_sparse)
        if out is not None:
            sols.append(("sparse", *out))
        # random edge-seeking objective: push theta along a random direction
        if i >= len(seeds):
            d = rng.normal(size=ks.dim)
            d /= np.linalg.norm(d)
            out = run(th0, lambda th, d=d: np.atleast_1d(np.exp(-(th @ d))))
            if out is not None:
                sols.append(("edge", *out))
    return sols


def _align(ref_A, A, P, K):
    """Reorder states of a solution to match a reference by spectra; state 1
    (the initial state) is matched like the others."""
    perm, _, _ = lr.match(ref_A.T, A.T)
    return A[:, perm], P[perm], K[np.ix_(perm, perm)]


def resolve(X, t, n=None, p0=None, g=None, sigma=None, n_random=60, seed=0,
            alpha_slack=1.25, g_floor=0.0, max_rows=None, alpha_fixed=None, *,
            signal_budget: float | None = None):
    """Full pipeline.  Returns point estimate, feasible band and candidate table.

    g: ground-state spectrum for difference data (dX = (A - alpha g) P).  alpha is
    only bounded below by the data, and a large enough alpha makes almost any
    model feasible. We penalise scales exceeding alpha_slack times the smallest
    feasible scale. Use alpha_slack=np.inf to drop this penalty.

    alpha_fixed: use this alpha instead of the minimal one (alpha_slack is then
    ignored).  For Fo-Fo maps alpha is the occupancy of the triggered state, so
    an occupancy estimate from elsewhere (Xtrapol8) can be imposed here.

    g_floor: lower bound for the absolute signal instead of 0 (e.g. the most
    negative value a Fourier-truncated density map can legitimately take); the
    constraint becomes A + alpha g >= alpha g_floor.

    signal_budget: maximum mean squared standardised deficit per state. Use
    0.05 for the alternative criterion tuned on CarH. None reproduces the original paper fits.
    The row scale is the larger of the global sigma and the local residual
    standard deviation. A saturated fit requires an external positive sigma.

    If no feasible solution is found, the return value has feasible=False and
    contains the least-infeasible candidate for diagnostic use only."""
    if signal_budget is not None and g is not None:
        if alpha_fixed is not None and (not np.isfinite(alpha_fixed) or alpha_fixed < 0):
            msg = f"alpha_fixed must be finite and non-negative, got {alpha_fixed}"
            raise SignalConstraintError(msg)
        if alpha_fixed is None and not alpha_slack >= 1:
            msg = f"alpha_slack must be at least one, got {alpha_slack}"
            raise SignalConstraintError(msg)
    if g is not None and g_floor:
        g = g - g_floor
    if n is None:
        n = lr.estimate_rank(X, sigma)
    if p0 is None:
        p0 = np.eye(n)[0]  # photo-triggered default: only state 1 at t = 0
    ks = KineticSpace(X, t, n, p0=p0, g=g, sigma=sigma, seed=seed, max_rows=max_rows,
                      signal_budget=signal_budget)
    if g is not None and alpha_fixed is not None:
        ks.alpha_fixed = float(alpha_fixed)
        ks.alpha_max = ks.alpha_fixed
    cands = screen_candidates(ks)
    if g is not None and alpha_fixed is None:
        ok = [c for c in cands if c["infeas"] < FEAS_TOL]
        a_min = min((c["alpha"] for c in ok), default=min(c["alpha"] for c in cands))
        ks.alpha_max = max(a_min, 1e-9) * alpha_slack
        for c in cands:
            c["infeas"] = ks.infeasibility(c["theta"], c["alpha"])
        cands.sort(key=lambda c: c["infeas"])
    feasible_cands = [c for c in cands if c["infeas"] < FEAS_TOL]
    seeds = [c["theta"] for c in feasible_cands] or [cands[0]["theta"]]
    sols = explore(ks, n_random=n_random, seed=seed, seeds=seeds)
    sols += [("candidate", c["theta"], c["alpha"]) for c in feasible_cands]
    if not sols:  # nothing feasible within tolerance: least-infeasible candidate
        sols = [("least-infeasible", cands[0]["theta"], cands[0]["alpha"])]
    unpacked = [dict(kind=k, **ks.unpack(th, a)) for k, th, a in sols]

    def n_edges(s):
        off = s["K"] - np.diag(np.diag(s["K"]))
        return int(np.sum(off > EDGE_REL * ks.kscale))

    def sparse_score(s):
        return float(np.sum(_sparsity(s["K"], ks.kscale)))

    # point estimate: smallest alpha (difference data), then fewest edges, then sparsest
    a0 = min(s["alpha"] for s in unpacked)
    best = min(unpacked, key=lambda s: (s["alpha"] > 1.05 * a0 + 1e-9, n_edges(s), sparse_score(s)))
    ref = best["A"]
    As, Ks = [], []
    for s in unpacked:
        A, P, K = _align(ref, s["A"], s["P"], s["K"])
        scale = np.abs(A).max(0)
        As.append(A / np.where(scale > 0, scale, 1))
        Ks.append(K)
    As, Ks = np.array(As), np.array(Ks)
    # spread: largest spectral distance (same measure as err_A) of any feasible
    # solution from the point estimate -- an error bar in the units of the error
    spread = max(lr.score(dict(A=ref, P=best["P"]), s["A"], s["P"])["err_A"] for s in unpacked)
    edge_sets = {tuple(map(tuple, (K - np.diag(np.diag(K))) > EDGE_REL * ks.kscale)) for K in Ks}
    return dict(
        n=n, rates=ks.rates, sigma=ks.sigma, resid=ks.resid,
        lof=ks.lof, model_adequate=ks.lof < LOF_TOL,
        A=best["A"], P=best["P"], K=best["K"], alpha=best["alpha"], A_abs=best["A_abs"],
        n_edges=n_edges(best), n_topologies=len(edge_sets),
        spread=float(spread), ambiguous=bool(spread > SPREAD_TOL),
        candidates=[dict(name=c["name"], infeas=c["infeas"], alpha=c["alpha"]) for c in cands],
        n_feasible_candidates=len(feasible_cands),
        feasible=best["kind"] != "least-infeasible",
        band_A=(As.min(0), As.max(0)), band_K=(Ks.min(0), Ks.max(0)),
        n_solutions=len(unpacked), solutions=unpacked, space=ks,
    )


def band_width(res):
    """Mean width of the normalised spectral band (0 = unique, 1 = anything)."""
    lo, hi = res["band_A"]
    return float(np.mean(hi - lo))


def coverage(res, truth, tol=0.05):
    """Fraction of the true (max-normalised) spectra lying inside the feasible
    band, widened by tol.  States are paired to the point estimate by spectra."""
    lo, hi = res["band_A"]
    perm, _, _ = lr.match(res["A"].T, truth["A"].T)
    At = truth["A"][:, perm]
    At = At / np.abs(At).max(0)
    return float(np.mean((At >= lo - tol) & (At <= hi + tol)))


def rate_constant_ranges(res, rel=EDGE_REL):
    """{(i, j): (min, max)} over the feasible set for every rate constant
    i -> j that is significant in at least one feasible solution."""
    lo, hi = res["band_K"]
    thr = rel * res["space"].kscale
    n = res["n"]
    return {(i, j): (float(max(lo[j, i], 0)), float(hi[j, i]))
            for i in range(n) for j in range(n) if i != j and hi[j, i] > thr}
