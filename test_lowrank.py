"""Does the code do what the draft aims for on clean test data?

Run:  .venv/bin/python -m pytest -q
Tests marked `draft` document where the draft's recipe, as written, fails.
"""
import numpy as np
import pytest

import datasets as ds
import lowrank as lr


# ---- simulation sanity -------------------------------------------------------
@pytest.mark.parametrize("builder", [lr.linear_K, lr.parallel_K])
def test_K_conserves_population(builder):
    K = builder([1.0, 0.3, 0.02])
    assert np.allclose(K.sum(0), 0)
    P = lr.populations(K, [1, 0, 0, 0], ds.T)
    assert np.allclose(P.sum(0), 1)
    assert P.min() > -1e-12


def test_populations_degenerate_rates():
    """Equal rates make K defective; the expm fallback must still be right."""
    K = lr.linear_K([0.5, 0.5])
    P = lr.populations(K, [1, 0, 0], ds.T)
    t = ds.T
    assert np.allclose(P[1], 0.5 * t * np.exp(-0.5 * t), atol=1e-8)


@pytest.mark.parametrize("name", ds.BASELINE)
def test_rank_equals_number_of_states(name):
    X, tr = ds.BASELINE[name](noise=0.01)
    n = tr["K"].shape[0]
    assert lr.estimate_rank(X, tr["sigma"]) == n
    assert lr.estimate_rank(X) == n


# ---- recovery on baseline data -------------------------------------------------
def true_rates(tr):
    K = tr["K"]
    return np.sort(-np.diag(K)[:-1])[::-1]


@pytest.mark.parametrize("name", ds.BASELINE)
def test_global_fit_recovers_rates(name):
    X, tr = ds.BASELINE[name](noise=0.01)
    g = lr.global_fit(X, tr["t"], tr["K"].shape[0] - 1)
    assert np.allclose(g["rates"], true_rates(tr), rtol=0.03)
    assert g["resid"] < 1.2 * np.linalg.norm(X - tr["X0"]) / np.linalg.norm(X)


@pytest.mark.parametrize("name", ["D1 linear 3-state", "D3 photocycle 4-state"])
def test_chain_fit_nonneg_recovers_spectra(name):
    X, tr = ds.BASELINE[name](noise=0.01)
    r = lr.chain_fit_nonneg(X, tr["t"], tr["p0"])
    s = lr.score(tr, r["A"], r["P"])
    assert s["cos_A"] > 0.995 and s["cos_P"] > 0.999
    assert r["n_nonneg"] == 1  # non-negativity singles out one ordering


def test_parallel_target_fit():
    X, tr = ds.d2_parallel4(noise=0.01)
    r = lr.target_fit(X, tr["t"], lr.parallel_K, 3, tr["p0"])
    s = lr.score(tr, r["A"], r["P"])
    assert s["cos_A"] > 0.995 and s["cos_P"] > 0.999


@pytest.mark.parametrize("name", ["D1 linear 3-state", "D3 photocycle 4-state"])
def test_nmf_recovers_chain(name):
    X, tr = ds.BASELINE[name](noise=0.01)
    r = lr.nmf(X, tr["K"].shape[0])
    s = lr.score(tr, r["A"], r["P"])
    assert s["cos_A"] > 0.95 and s["cos_P"] > 0.95


# ---- where the draft's recipe fails ------------------------------------------------
@pytest.mark.draft
def test_draft_V_is_not_B():
    """Same row space, different basis."""
    X, tr = ds.d1_linear3(noise=0.0)
    _, _, Vt = lr.svd(X, 3)
    B = lr.exp_basis(tr["t"], [1.0, 0.05])
    _, cos, _ = lr.match(B, Vt, absolute=True)
    assert cos < 0.9
    from scipy.linalg import subspace_angles
    assert np.degrees(subspace_angles(Vt.T, B.T)).max() < 1e-6


@pytest.mark.draft
@pytest.mark.parametrize("name", ds.BASELINE)
def test_draft_recipe_does_not_recover(name):
    X, tr = ds.BASELINE[name](noise=0.0)
    n = tr["K"].shape[0]
    r = lr.paper_svd_recipe(X, tr["t"], n, "parallel" if "parallel" in name else "linear")
    assert lr.score(tr, r["A"], r["P"])["cos_A"] < 0.8


@pytest.mark.draft
def test_draft_chain_orderings_indistinguishable_by_fit():
    X, tr = ds.d3_photocycle4(noise=0.0)
    sols = lr.permuted_chain_solutions(X, tr["t"], [5.0, 0.3, 0.01], tr["p0"])
    assert max(r["resid"] for r in sols) < 1e-10
    assert min(lr.score(tr, r["A"], r["P"])["cos_A"] for r in sols) < 0.7


# ---- kinetically constrained resolution (resolve.py) -----------------------------
import resolve as rs


@pytest.mark.parametrize("name", ["D1 linear 3-state", "D2 parallel 4-state"])
def test_resolve_recovers_baseline(name):
    X, tr = ds.BASELINE[name](noise=0.01)
    r = rs.resolve(X, tr["t"], n=tr["K"].shape[0], p0=tr["p0"], n_random=10)
    assert lr.score(tr, r["A"], r["P"])["err_A"] < 0.04
    assert r["model_adequate"]


def test_resolve_difference_data_with_ground_state():
    X, tr = ds.d3_photocycle4(noise=0.01, ground=(450, 35, 1.0))
    g = lr.gaussian_spectra(tr["wl"], [450], 35, 1.0)[:, 0]
    r = rs.resolve(X, tr["t"], n=4, p0=tr["p0"], g=g, n_random=10)
    assert lr.score(tr, r["A"], r["P"])["err_A"] < 0.02
    assert 0.95 < r["alpha"] < 1.3


def test_resolve_reversible_band_contains_truth():
    K = lr.K_from_edges(3, [(0, 1, 1.0), (1, 0, 1.0), (1, 2, 0.05)])
    X, tr = ds.make(K, [1, 0, 0], [450, 530, 610])
    r = rs.resolve(X, tr["t"], n=3, p0=tr["p0"], n_random=30)
    assert rs.coverage(r, tr) > 0.95
    lo, hi = rs.rate_constant_ranges(r)[(1, 0)]  # back reaction 2 -> 1
    assert lo < 0.2 and hi > 0.9


def test_resolve_flags_dispersive_kinetics():
    import bench_resolve as b
    X, tr = ds.make(lr.linear_K([1, .05]), [1, 0, 0], [450, 530, 610], P=b.dispersive_P(1.0, 0))
    r = rs.resolve(X, tr["t"], n=3, p0=tr["p0"], n_random=5)
    assert not r["model_adequate"]


# ---- crystallography (crystal.py) -------------------------------------------------
import crystal as cx


def test_crystal_maps_match_complex_differences():
    """With exact complex structure factors, the masked difference map is linear: rank 3."""
    d = cx.simulate(f_act=0.2, noise=0.0)
    assert cx.nonlinearity(d["X_map_lin"]) < 1e-6


def test_crystal_amplitude_nonlinearity_grows_with_activation():
    lo = cx.nonlinearity(cx.simulate(f_act=0.05, noise=0.0)["dF_true"])
    hi = cx.nonlinearity(cx.simulate(f_act=0.8, noise=0.0)["dF_true"])
    assert hi > 5 * lo


def test_crystal_resolve_recovers_activation_and_intermediates():
    d = cx.simulate(f_act=0.4, noise=0.01)
    o = cx.analyse(d, n_random=10)
    c = o["Constrained kinetic"]
    assert 0.4 < c["alpha"] / d["f"] < 0.6          # Fo-Fo maps carry ~half the difference density
    assert min(c["cc_ext"]) > 0.97
    assert c["rate_err"] < 0.05
