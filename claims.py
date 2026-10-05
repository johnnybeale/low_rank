"""Numerical checks of the mathematical claims made in the draft (main.pdf).

Run:  .venv/bin/python claims.py      -> prints a table, writes results/claims.json
"""
import json
import os

import numpy as np
from scipy.linalg import subspace_angles

import datasets as ds
import lowrank as lr

rng = np.random.default_rng(1)
out = {}


def random_K(n, density=0.6, detailed_balance=False):
    if detailed_balance:
        pi = rng.dirichlet(np.ones(n))
        S = rng.exponential(1, (n, n)) * (rng.random((n, n)) < density)
        S = np.triu(S, 1)
        S = S + S.T  # symmetric conductances
        K = S * pi[:, None]  # k(i->j) = S_ij pi_j, so k(i->j) pi_i = k(j->i) pi_j
        np.fill_diagonal(K, 0)
        np.fill_diagonal(K, -K.sum(0))
        return K
    K = rng.exponential(1, (n, n)) * (rng.random((n, n)) < density)
    np.fill_diagonal(K, 0)
    np.fill_diagonal(K, -K.sum(0))
    return K


def orth_defect(Psi):
    Q = Psi / np.linalg.norm(Psi, axis=0)
    return float(np.abs(Q.T @ Q - np.eye(Q.shape[1])).max())


# C1  "By Gershgorin, K is negative semidefinite, 0 = l1 <= l2 <= ... <= ln"
Ks = [random_K(5) for _ in range(500)]
max_re = max(np.linalg.eigvals(K).real.max() for K in Ks)
nsd = sum(np.linalg.eigvalsh((K + K.T) / 2).max() > 1e-12 for K in Ks)
out["C1_eigs_nonpositive"] = dict(max_real_eig=max_re)
out["C1_negative_semidefinite"] = dict(frac_with_positive_quadratic_form=nsd / len(Ks))
out["C1_complex_eigs"] = dict(frac_with_complex_eigs=float(np.mean(
    [np.abs(np.linalg.eigvals(K).imag).max() > 1e-9 for K in Ks])))

# C2  "K is similar to a symmetric matrix; therefore Psi is orthogonal"
out["C2_orthogonal_random_K"] = dict(median_max_offdiag=float(np.median([orth_defect(np.linalg.eig(K)[1].real) for K in Ks if np.abs(np.linalg.eigvals(K).imag).max() < 1e-9])))
out["C2_orthogonal_detailed_balance"] = dict(median_max_offdiag=float(np.median(
    [orth_defect(np.linalg.eig(random_K(5, density=1.0, detailed_balance=True))[1]) for _ in range(200)])))
def weighted_defect(K):
    """Under detailed balance Psi is orthogonal in the pi^-1 metric (not the Euclidean one)."""
    w, Psi = np.linalg.eig(K)
    pi = Psi[:, np.argmin(np.abs(w))].real
    pi = pi / pi.sum()
    G = Psi.T @ np.diag(1 / pi) @ Psi
    d = np.sqrt(np.abs(np.diag(G)))
    return float(np.abs(G / np.outer(d, d) - np.eye(len(w))).max())


out["C2_pi_weighted_orthogonal_detailed_balance"] = dict(median_max_offdiag=float(np.median(
    [weighted_defect(random_K(5, density=1.0, detailed_balance=True)) for _ in range(200)])))
out["C2_complex_eigs_detailed_balance"] = dict(frac=float(np.mean(
    [np.abs(np.linalg.eigvals(random_K(5, density=1.0, detailed_balance=True)).imag).max() > 1e-9 for _ in range(200)])))
out["C2_orthogonal_linear_chain"] = dict(max_offdiag=orth_defect(np.linalg.eig(lr.linear_K([1.0, 0.05]))[1]))

# C3/C4  "V* = B" and "U = A Psi" -- noise-free D1
X, tr = ds.d1_linear3(noise=0.0)
U, s, Vt = lr.svd(X, 3)
B = lr.exp_basis(tr["t"], [1.0, 0.05])  # exp(-t), exp(-0.05 t), 1
_, cosVB, per = lr.match(B, Vt, absolute=True)
ang = np.degrees(subspace_angles(Vt.T, B.T)).max()
out["C3_V_equals_B"] = dict(mean_abs_cos_rows=cosVB, per_component=per.tolist(),
                            max_subspace_angle_deg=float(ang))
Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
out["C3_B_rows_orthogonal"] = dict(max_offdiag=float(np.abs(Bn @ Bn.T - np.eye(3)).max()))
w, Psi = np.linalg.eig(tr["K"])
APsi = tr["A"] @ Psi
_, cosU, _ = lr.match(APsi.T, U.T, absolute=True)
out["C4_U_equals_APsi"] = dict(mean_abs_cos=cosU, APsi_orth_defect=orth_defect(APsi))

# C5  "A = Psi^T U"  -- shapes
out["C5_shapes"] = dict(Psi=list(Psi.shape), U=list(U.shape), conforms=Psi.T.shape[1] == U.shape[0])

# C6  K as printed in Fig. 1 (row sums zero) under dp/dt = K p
K_fig = lr.linear_K([1.0, 0.05]).T  # the figure's layout is the transpose of ours
out["C6_fig1_population_conserved"] = dict(column_sums=K_fig.sum(0).tolist(),
                                           row_sums=K_fig.sum(1).tolist())

# C7  "eigenvalues uniquely determine the linear model"
X3, tr3 = ds.d3_photocycle4(noise=0.0)
sols = lr.permuted_chain_solutions(X3, tr3["t"], [5.0, 0.3, 0.01], tr3["p0"])
out["C7_chain_orderings"] = dict(
    n=len(sols), resid=[r["resid"] for r in sols],
    rates=[r["rates"].tolist() for r in sols],
    min_A=[float(r["min_A"]) for r in sols],
    cos_A=[lr.score(tr3, r["A"], r["P"])["cos_A"] for r in sols])

# C8  rank(X) = n
out["C8_rank"] = {name: int(np.linalg.matrix_rank(f(noise=0.0)[0], tol=1e-8 * 1e3))
                  for name, f in ds.BASELINE.items()}

# C9  Sigma_n = <phi_n|p0>
phi = np.linalg.inv(Psi)
out["C9_sigma_vs_phi_p0"] = dict(sigma=s.tolist(), phi_p0=(phi @ tr["p0"]).real.tolist())

os.makedirs("results", exist_ok=True)
json.dump(out, open("results/claims.json", "w"), indent=1, default=float)
for k, v in out.items():
    print(f"{k:34s} {v}")
