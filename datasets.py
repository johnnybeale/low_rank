"""Synthetic time-resolved datasets with known A, P, K.

Units are nominal: wavelength in nm, time in ps, rates in 1/ps.
"""
import numpy as np

import lowrank as lr

WL = np.linspace(400, 700, 301)
T = np.logspace(-2, 3, 120)


def make(K, p0, centers, widths=30.0, amps=None, noise=0.01, seed=0,
         t=T, wl=WL, ground=None, P=None):
    """X = A P + noise.

    ground=(center, width, amp): return light-minus-dark difference data
    dX = A P - g = (A - g) P (populations sum to 1), as in pump-probe dOD or
    Fo-Fo maps.  dX is negative wherever the ground state g is bleached; the
    true factors are then the difference spectra A - g.
    P: override populations (e.g. non-first-order kinetics)."""
    rng = np.random.default_rng(seed)
    A = lr.gaussian_spectra(wl, centers, widths, amps)
    if P is None:
        P = lr.populations(K, p0, t)
    if ground is not None:
        g = lr.gaussian_spectra(wl, [ground[0]], ground[1], ground[2])
        A = A - g
    X0 = A @ P
    X = lr.add_noise(X0, noise, rng)
    truth = dict(A=A, P=P, K=K, p0=np.asarray(p0, float), t=t, wl=wl,
                 X0=X0, sigma=noise * np.abs(X0).max())
    return X, truth


# ---- baseline datasets -------------------------------------------------------
def d1_linear3(noise=0.01, seed=0, **kw):
    """3-state chain 1 -> 2 -> 3, tau = 1 ps and 20 ps; separated bands."""
    rates = [1.0, 0.05]
    return make(lr.linear_K(rates), [1, 0, 0], [450, 530, 610], noise=noise, seed=seed, **kw)


def d2_parallel4(noise=0.01, seed=0, **kw):
    """4-state many-to-one: 1, 2, 3 -> 4 with tau = 0.5, 5, 50 ps."""
    rates = [2.0, 0.2, 0.02]
    return make(lr.parallel_K(rates), [0.4, 0.3, 0.3, 0.0], [430, 500, 570, 640],
                noise=noise, seed=seed, **kw)


def d3_photocycle4(noise=0.01, seed=0, **kw):
    """4-state chain, overlapping bands, rates over 3 decades (photocycle-like:
    ground state photoproduct -> red-shifted -> blue-shifted -> late)."""
    rates = [5.0, 0.3, 0.01]
    return make(lr.linear_K(rates), [1, 0, 0, 0], [500, 560, 420, 470],
                widths=[35, 40, 30, 45], amps=[1.0, 0.8, 0.9, 0.7],
                noise=noise, seed=seed, **kw)


BASELINE = {"D1 linear 3-state": d1_linear3,
            "D2 parallel 4-state": d2_parallel4,
            "D3 photocycle 4-state": d3_photocycle4}
