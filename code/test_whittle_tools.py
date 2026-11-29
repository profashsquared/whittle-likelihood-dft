"""Numerical checks of whittle_tools against direct (brute-force) computations.

Run:  python test_whittle_tools.py      (or: python -m pytest test_whittle_tools.py)
"""

import numpy as np
from scipy.stats import multivariate_normal

import whittle_tools as wt

AR4 = np.array([2.7607, -3.8106, 2.6535, -0.9238])   # Percival-Walden AR(4)


def toeplitz_from(gamma):
    n = gamma.size
    return gamma[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]


def test_dft_is_unitary():
    n = 17
    F = wt.dft_matrix(n)
    assert np.allclose(F @ F.conj().T, np.eye(n))
    x = np.random.default_rng(0).standard_normal(n)
    assert np.allclose(F @ x, wt.dft(x))


def test_autocovariance_matches_inverse_fourier_transform():
    # gamma(h) = (1/2pi) int S(w) exp(jwh) dw, computed on a fine grid
    for phi in ([0.9], [1.3435, -0.9025], AR4):
        N = 2 ** 18
        S = wt.ar_psd(phi, 1.0, wt.fourier_frequencies(N))
        gamma_grid = np.real(np.fft.ifft(S))[:40]
        assert np.allclose(wt.ar_autocovariance(phi, 1.0, 40), gamma_grid,
                           rtol=1e-6, atol=1e-8 * gamma_grid[0])


def test_simulation_has_the_right_autocovariance():
    rng = np.random.default_rng(1)
    phi = [1.3435, -0.9025]
    gamma = wt.ar_autocovariance(phi, 1.0, 4)
    acc = np.zeros(4)
    reps, n = 400, 400
    for _ in range(reps):
        x = wt.simulate_ar(phi, 1.0, n, rng)
        acc += np.array([x[:n - h] @ x[h:] / n for h in range(4)])
    assert np.allclose(acc / reps, gamma, rtol=0.05, atol=0.05 * gamma[0])


def test_pacf_round_trip_and_burg():
    assert np.allclose(wt.pacf_to_ar(wt.ar_to_pacf(AR4)), AR4)
    rng = np.random.default_rng(2)
    x = wt.simulate_ar(AR4, 1.0, 200_000, rng)
    assert np.allclose(wt.pacf_to_ar(wt.burg_pacf(x, 4)), AR4, atol=0.01)


def test_exact_loglik_matches_dense_gaussian():
    rng = np.random.default_rng(3)
    phi, n = [0.6, -0.3], 60
    x = wt.simulate_ar(phi, 2.0, n, rng)
    gamma1 = wt.ar_autocovariance(phi, 1.0, n)
    ll, s2 = wt.exact_profile_loglik(x, gamma1)
    dense = multivariate_normal(np.zeros(n), s2 * toeplitz_from(gamma1)).logpdf(x)
    assert np.isclose(ll, dense)
    # sigma2_hat maximizes over the scale
    for c in (0.9, 1.1):
        assert dense > multivariate_normal(np.zeros(n), c * s2 * toeplitz_from(gamma1)).logpdf(x)


def test_fourier_covariance_bounds_and_expected_periodogram():
    n, phi = 48, [0.8]
    gamma = wt.ar_autocovariance(phi, 1.0, 4000)
    F = wt.dft_matrix(n)
    C = F @ toeplitz_from(gamma[:n]) @ F.conj().T
    S = wt.ar_psd(phi, 1.0, wt.fourier_frequencies(n))
    h = np.arange(gamma.size)
    delta = gamma[0] * 0 + 2 * np.sum(np.minimum(1, h[1:] / n) * np.abs(gamma[1:]))
    assert np.all(np.abs(C - np.diag(S)) <= delta + 1e-12)
    assert np.allclose(np.real(np.diag(C)), wt.expected_periodogram(gamma[:n], n))


def test_circulant_model_gives_the_approximate_likelihood():
    # Gaussian log-likelihood with covariance F* D F equals the sum over k of
    # -(1/2)[log S_k + I_k / S_k] - (n/2) log 2pi  (zero mean).
    rng = np.random.default_rng(4)
    for n in (31, 32):
        phi = [0.7]
        x = wt.simulate_ar(phi, 1.0, n, rng)
        S = wt.ar_psd(phi, 1.0, wt.fourier_frequencies(n))
        F = wt.dft_matrix(n)
        circ = F.conj().T @ np.diag(S) @ F
        assert np.allclose(circ.imag, 0)
        dense = multivariate_normal(np.zeros(n), circ.real).logpdf(x)
        I = wt.periodogram(x)
        approx = -0.5 * np.sum(np.log(S) + I / S) - 0.5 * n * np.log(2 * np.pi)
        assert np.isclose(dense, approx)


def test_tapered_periodogram_and_its_expectation():
    n, phi = 40, [1.3435, -0.9025]
    x = np.random.default_rng(7).standard_normal(n)
    # a flat unit-energy taper gives the ordinary periodogram
    assert np.allclose(wt.tapered_periodogram(x, np.full(n, n ** -0.5)), wt.periodogram(x))
    assert np.isclose(np.sum(wt.hann_taper(n) ** 2), 1)
    # E|sum_t h_t x_t e^{-j w_k t}|^2 = v_k^H Gamma v_k with v_k = h * e^{j w_k t}
    h = wt.hann_taper(n)
    gamma = wt.ar_autocovariance(phi, 1.0, n)
    cov = toeplitz_from(gamma)
    t = np.arange(n)
    direct = [np.real(np.conj(h * np.exp(-1j * w * t)) @ cov @ (h * np.exp(-1j * w * t)))
              for w in wt.fourier_frequencies(n)]
    assert np.allclose(wt.expected_periodogram(gamma, n, taper=h), direct)
    # untapered weights reproduce the original formula
    assert np.allclose(wt.lag_weights(n, np.full(n, n ** -0.5)), wt.lag_weights(n))


def test_whittle_profile_matches_direct_formula():
    rng = np.random.default_rng(5)
    n, phi = 101, [0.5]
    x = wt.simulate_ar(phi, 1.0, n, rng)
    k = wt.interior_indices(n)
    I = wt.periodogram(x)[k]
    shape = wt.ar_psd(phi, 1.0, 2 * np.pi * k / n)
    ll, s2 = wt.whittle_profile_loglik(I, shape)
    direct = -np.sum(np.log(s2 * shape) + I / (s2 * shape))
    assert np.isclose(ll, direct)


def test_fits_recover_parameters_on_a_long_record():
    rng = np.random.default_rng(6)
    phi = [1.3435, -0.9025]
    x = wt.simulate_ar(phi, 1.0, 4096, rng)
    for method in ("whittle", "debiased", "tapered"):
        est, s2 = wt.fit_ar(x, 2, method)
        assert np.allclose(est, phi, atol=0.03) and abs(s2 - 1) < 0.1
    est, s2 = wt.fit_ar(x[:512], 2, "exact")
    assert np.allclose(est, phi, atol=0.08)


def test_ar4_is_stationary():
    roots = np.roots(np.r_[1, -AR4])           # roots of z^4 - phi_1 z^3 - ...
    assert np.all(np.abs(roots) < 1)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} checks passed")
