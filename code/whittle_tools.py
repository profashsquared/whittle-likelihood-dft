"""Core routines for the lecture note "The Whittle Likelihood Derived with the DFT".

Conventions (matching the note):
    spectral density   S(w) = sum_h gamma(h) exp(-j w h)      (no 1/(2 pi))
    DFT coefficients   J_k  = n^{-1/2} sum_t x_t exp(-j w_k t),  w_k = 2 pi k / n
    periodogram        I_k  = |J_k|^2
    interior indices   k = 1, ..., m,  m = floor((n - 1) / 2)

AR(p) model: x_t = sum_{i=1}^p phi_i x_{t-i} + e_t,  e_t ~ N(0, sigma2), so that
    S(w) = sigma2 / |1 - sum_i phi_i exp(-j i w)|^2.

Every likelihood below is "profiled": sigma2 enters S and gamma as a scale
factor, so for fixed shape parameters its maximizer has a closed form and is
substituted back. The optimizer then searches only over the shape parameters.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter, lfiltic

# ---------------------------------------------------------------------------
# Fourier coordinates
# ---------------------------------------------------------------------------


def fourier_frequencies(n):
    """w_k = 2 pi k / n for k = 0, ..., n - 1."""
    return 2 * np.pi * np.arange(n) / n


def interior_indices(n):
    """Indices k = 1, ..., m with 0 < w_k < pi, where m = floor((n - 1) / 2)."""
    return np.arange(1, (n - 1) // 2 + 1)


def dft_matrix(n):
    """Unitary DFT matrix F with entries n^{-1/2} exp(-j w_k t)."""
    t = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(t, t) / n) / np.sqrt(n)


def dft(x):
    """J_k = (F x)_k for k = 0, ..., n - 1."""
    x = np.asarray(x, dtype=float)
    return np.fft.fft(x) / np.sqrt(x.size)


def periodogram(x):
    """I_k = |J_k|^2 for k = 0, ..., n - 1."""
    return np.abs(dft(x)) ** 2


# ---------------------------------------------------------------------------
# AR(p) models
# ---------------------------------------------------------------------------


def ar_transfer_sq(phi, omega):
    """|1 - sum_i phi_i exp(-j i w)|^2 evaluated at the frequencies omega."""
    phi = np.atleast_1d(np.asarray(phi, dtype=float))
    lags = np.arange(1, phi.size + 1)
    a = 1 - np.exp(-1j * np.outer(omega, lags)) @ phi
    return np.abs(a) ** 2


def ar_psd(phi, sigma2, omega):
    """Spectral density S(w) of an AR(p) model."""
    return sigma2 / ar_transfer_sq(phi, omega)


def ar_autocovariance(phi, sigma2, nlags):
    """Exact autocovariances gamma(0), ..., gamma(nlags - 1) of an AR(p) model.

    gamma(0..p) solve gamma(h) - sum_i phi_i gamma(|h - i|) = sigma2 [h = 0];
    later lags follow the AR recursion gamma(h) = sum_i phi_i gamma(h - i).
    """
    phi = np.atleast_1d(np.asarray(phi, dtype=float))
    p = phi.size
    system = np.eye(p + 1)
    for h in range(p + 1):
        for i in range(1, p + 1):
            system[h, abs(h - i)] -= phi[i - 1]
    rhs = np.zeros(p + 1)
    rhs[0] = sigma2
    head = np.linalg.solve(system, rhs)
    total = max(nlags, p + 1)
    if total == p + 1:
        return head[:nlags]
    a = np.r_[1.0, -phi]
    zi = lfiltic([1.0], a, y=head[::-1][:p])
    tail, _ = lfilter([1.0], a, np.zeros(total - p - 1), zi=zi)
    return np.r_[head, tail][:nlags]


def simulate_ar(phi, sigma2, n, rng):
    """Exact draw of x_0, ..., x_{n-1} from a stationary Gaussian AR(p) model.

    The first p values come from their stationary distribution, so no
    burn-in is needed.
    """
    phi = np.atleast_1d(np.asarray(phi, dtype=float))
    p = phi.size
    gamma = ar_autocovariance(phi, sigma2, p)
    lags = np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    start = np.linalg.cholesky(gamma[lags]) @ rng.standard_normal(p)
    a = np.r_[1.0, -phi]
    zi = lfiltic([1.0], a, y=start[::-1])
    noise = np.sqrt(sigma2) * rng.standard_normal(n - p)
    rest, _ = lfilter([1.0], a, noise, zi=zi)
    return np.r_[start, rest]


def pacf_to_ar(kappa):
    """Levinson step-up: partial autocorrelations -> AR coefficients.

    Any kappa with |kappa_i| < 1 gives a stationary AR model, so optimizing
    over u with kappa = tanh(u) keeps every iterate stationary.
    """
    phi = np.zeros(0)
    for k in kappa:
        phi = np.r_[phi - k * phi[::-1], k]
    return phi


def ar_to_pacf(phi):
    """Levinson step-down: AR coefficients -> partial autocorrelations."""
    phi = np.array(phi, dtype=float)
    kappa = np.zeros(phi.size)
    for j in range(phi.size, 0, -1):
        k = phi[-1]
        kappa[j - 1] = k
        if j > 1:
            phi = (phi[:-1] + k * phi[:-1][::-1]) / (1 - k * k)
    return kappa


def burg_pacf(x, p):
    """Burg's estimate of the first p partial autocorrelations (always |k| < 1)."""
    f = np.asarray(x, dtype=float).copy()
    b = f.copy()
    kappa = np.zeros(p)
    for j in range(p):
        fj = f[j + 1:].copy()
        bj = b[j:-1].copy()
        k = 2 * np.dot(fj, bj) / (np.dot(fj, fj) + np.dot(bj, bj))
        f[j + 1:] = fj - k * bj
        b[j + 1:] = bj - k * fj
        kappa[j] = k
    return kappa


# ---------------------------------------------------------------------------
# Likelihoods (all profiled over sigma2)
# ---------------------------------------------------------------------------


def exact_profile_loglik(x, gamma1):
    """Exact Gaussian log-likelihood of zero-mean data, profiled over sigma2.

    gamma1 holds the model autocovariances gamma(0..n-1) at sigma2 = 1. The
    Durbin-Levinson recursion produces the one-step prediction errors e_t and
    their variances v_t, so that log det Gamma = sum log v_t and
    x' Gamma^{-1} x = sum e_t^2 / v_t. It works for any stationary model and
    costs O(n^2) per evaluation.

    Returns (log-likelihood, sigma2_hat).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    v = np.empty(n)
    e = np.empty(n)
    v[0] = gamma1[0]
    e[0] = x[0]
    phi = np.zeros(0)
    for t in range(1, n):
        k = (gamma1[t] - phi @ gamma1[t - 1:0:-1]) / v[t - 1]
        phi = np.r_[phi - k * phi[::-1], k]
        v[t] = v[t - 1] * (1 - k * k)
        e[t] = x[t] - phi @ x[t - 1::-1]
    sigma2 = np.sum(e * e / v) / n
    loglik = (-0.5 * np.sum(np.log(v)) - 0.5 * n * np.log(sigma2)
              - 0.5 * n - 0.5 * n * np.log(2 * np.pi))
    return loglik, sigma2


def whittle_profile_loglik(I_int, shape):
    """Whittle log-likelihood -sum[log S_k + I_k / S_k], with S_k = sigma2 * shape_k,
    profiled over sigma2 (constant terms kept so values are comparable).

    I_int and shape are evaluated at the interior indices k = 1, ..., m.
    Returns (log-likelihood, sigma2_hat).
    """
    m = I_int.size
    sigma2 = np.mean(I_int / shape)
    return -m * np.log(sigma2) - np.sum(np.log(shape)) - m, sigma2


def hann_taper(n):
    """Hann taper h_t = sin^2(pi (t + 1/2) / n), scaled to unit energy (sum h_t^2 = 1)."""
    h = np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2
    return h / np.linalg.norm(h)


def tapered_periodogram(x, taper):
    """I_k = |sum_t h_t x_t exp(-j w_k t)|^2 for k = 0, ..., n - 1.

    With the flat taper h_t = n^{-1/2} this is the ordinary periodogram.
    """
    return np.abs(np.fft.fft(taper * np.asarray(x, dtype=float))) ** 2


def lag_weights(n, taper=None):
    """Weights rho_h(tau), tau = 0, ..., n - 1, in E[I_k] = sum_{|tau|<n} rho_h(|tau|) gamma(tau) exp(-j w_k tau).

    Untapered: rho_h(tau) = 1 - tau / n. Tapered: rho_h(tau) = sum_t h_t h_{t+tau}.
    """
    if taper is None:
        return 1 - np.arange(n) / n
    spectrum = np.abs(np.fft.fft(taper, 2 * n)) ** 2
    return np.real(np.fft.ifft(spectrum))[:n]


def expected_periodogram(gamma, n, taper=None, weights=None):
    """E[I_k] for k = 0, ..., n - 1, for the plain (taper=None) or tapered periodogram.

    One FFT of length n. Used as the model in the debiased Whittle likelihood.
    Pass precomputed lag weights to avoid recomputing them.
    """
    if weights is None:
        weights = lag_weights(n, taper)
    c = weights * np.asarray(gamma, dtype=float)[:n]
    return 2 * np.real(np.fft.fft(c)) - c[0]


# ---------------------------------------------------------------------------
# Fitting AR(p) models with the four likelihoods
# ---------------------------------------------------------------------------

METHODS = ("exact", "whittle", "debiased", "tapered")


def fit_ar(x, p, method):
    """Fit an AR(p) model to zero-mean data x by maximizing one of four likelihoods.

    method: "exact"    exact Gaussian likelihood (Durbin-Levinson, O(n^2) per evaluation)
            "whittle"  Whittle likelihood (one FFT, then O(n) per evaluation)
            "debiased" debiased Whittle likelihood (one FFT, then O(n log n) per evaluation)
            "tapered"  debiased Whittle likelihood of the Hann-tapered periodogram;
                       the record is tapered as it is, because the model for the
                       tapered periodogram assumes the known mean of zero (removing
                       the sample mean first would change its expected value at k = 1)

    All four start from Burg's estimate and search over partial
    autocorrelations kappa = tanh(u), which keeps the model stationary.
    Returns (phi_hat, sigma2_hat).
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    x = np.asarray(x, dtype=float)
    n = x.size
    u0 = np.arctanh(np.clip(burg_pacf(x - x.mean(), p), -0.995, 0.995))

    if method == "exact":
        def objective(u):
            gamma1 = ar_autocovariance(pacf_to_ar(np.tanh(u)), 1.0, n)
            return -exact_profile_loglik(x, gamma1)[0]
    else:
        k = interior_indices(n)
        if method == "tapered":
            taper = hann_taper(n)
            I_int = tapered_periodogram(x, taper)[k]
        else:
            taper = None
            I_int = periodogram(x)[k]
        weights = lag_weights(n, taper)
        if method == "whittle":
            basis = np.exp(-1j * np.outer(2 * np.pi * k / n, np.arange(1, p + 1)))

            def objective(u):
                a = 1 - basis @ pacf_to_ar(np.tanh(u))
                return -whittle_profile_loglik(I_int, 1 / np.abs(a) ** 2)[0]
        else:
            def objective(u):
                gamma1 = ar_autocovariance(pacf_to_ar(np.tanh(u)), 1.0, n)
                shape = expected_periodogram(gamma1, n, weights=weights)[k]
                return -whittle_profile_loglik(I_int, shape)[0]

    def guarded(u):
        with np.errstate(all="ignore"):
            try:
                value = objective(u)
            except np.linalg.LinAlgError:
                return 1e12
        return value if np.isfinite(value) else 1e12

    # |u| <= 6 keeps |kappa| <= 0.99998, away from a unit root
    bound = 6.0
    result = minimize(guarded, np.clip(u0, -bound, bound), method="L-BFGS-B",
                      bounds=[(-bound, bound)] * p)
    phi = pacf_to_ar(np.tanh(result.x))

    # sigma2 at the optimum
    if method == "exact":
        sigma2 = exact_profile_loglik(x, ar_autocovariance(phi, 1.0, n))[1]
    elif method == "whittle":
        sigma2 = whittle_profile_loglik(I_int, 1 / ar_transfer_sq(phi, 2 * np.pi * k / n))[1]
    else:
        gamma1 = ar_autocovariance(phi, 1.0, n)
        shape = expected_periodogram(gamma1, n, weights=weights)[k]
        sigma2 = whittle_profile_loglik(I_int, shape)[1]
    return phi, sigma2
