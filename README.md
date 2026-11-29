# The Whittle Likelihood Derived with the DFT: code

Python code for the lecture note *The Whittle Likelihood Derived with the DFT* by
Ashkan Ashrafi (San Diego State University).

The code does three things.

- It implements the exact Gaussian likelihood, the Whittle likelihood, the debiased
  Whittle likelihood and the tapered debiased Whittle likelihood for autoregressive
  (AR) models.
- It runs the Monte Carlo study that compares the four estimators in accuracy and
  run time.
- It draws the six figures of the lecture note.

## Requirements

Python 3.10 or later with `numpy`, `scipy` and `matplotlib`. The code was tested with
Python 3.12, NumPy 2.1, SciPy 1.14 and Matplotlib 3.8.

```bash
pip install numpy scipy matplotlib
```

## Files

| File | What it is for |
|---|---|
| `code/whittle_tools.py` | The library. It holds the DFT, the plain and tapered periodograms, the AR(p) model, the four likelihoods and the fitting routine `fit_ar`. The other three scripts import it. |
| `code/test_whittle_tools.py` | Eleven numerical checks of the library against brute-force computations. |
| `code/run_simulation.py` | The Monte Carlo study behind Figure 6. It fits an AR(4) model to simulated records with all four estimators and saves the errors and run times. |
| `code/make_figures.py` | Draws Figures 1 to 6 of the lecture note. |

## Quick start

Run the three scripts in this order from the root of the repository.

```bash
python code/test_whittle_tools.py
```

```bash
python code/run_simulation.py
```

```bash
python code/make_figures.py
```

The scripts create two folders next to `code/`.

- `results/` holds the output of the simulation.
- `figures/` holds the figures.

## The scripts in detail

### `whittle_tools.py`

This file is a library and is not run on its own. Its main routines are listed
below.

| Routine | Purpose |
|---|---|
| `dft`, `dft_matrix`, `fourier_frequencies`, `interior_indices` | The unitary DFT, its matrix, the Fourier frequencies and the indices k = 1, …, ⌊(n−1)/2⌋ used in the Whittle sum |
| `periodogram`, `tapered_periodogram`, `hann_taper` | The periodogram of a record, with or without a taper |
| `ar_psd`, `ar_autocovariance`, `simulate_ar` | Spectrum, autocovariance and simulation of an AR(p) process |
| `pacf_to_ar`, `ar_to_pacf`, `burg_pacf` | Conversion between AR coefficients and partial autocorrelations, and Burg's estimate |
| `exact_profile_loglik` | Exact Gaussian log-likelihood, evaluated with the Durbin–Levinson recursion |
| `whittle_profile_loglik` | Whittle log-likelihood for a given periodogram and model spectrum |
| `expected_periodogram`, `lag_weights` | Exact expected value of the plain or tapered periodogram, computed with one FFT |
| `fit_ar` | Fits an AR(p) model to a record with one of the four estimators |

`fit_ar(x, p, method)` returns the estimated coefficients and the estimated
innovation variance. The argument `method` is one of the following.

| `method` | Likelihood that is maximized |
|---|---|
| `"exact"` | Exact Gaussian likelihood |
| `"whittle"` | Whittle likelihood |
| `"debiased"` | Debiased Whittle likelihood |
| `"tapered"` | Debiased Whittle likelihood of the Hann-tapered periodogram |

Example of use in your own work:

```python
import sys
sys.path.insert(0, "code")

import numpy as np
import whittle_tools as wt

rng = np.random.default_rng(1)
x = wt.simulate_ar(np.array([0.7]), 1.0, 1024, rng)   # AR(1) record, phi = 0.7

for method in wt.METHODS:
    phi_hat, sigma2_hat = wt.fit_ar(x, 1, method)
    print(method, phi_hat, sigma2_hat)
```

The record passed to `fit_ar` must have mean zero.

### `test_whittle_tools.py`

```bash
python code/test_whittle_tools.py
```

It runs eleven checks and prints `ok` for each one, then `11 checks passed`. It takes
a few seconds. It also runs under pytest with
`python -m pytest code/test_whittle_tools.py`.

The checks compare each routine with a direct computation. Examples are listed below.

- The DFT matrix is unitary.
- The exact likelihood equals the dense multivariate Gaussian density.
- The covariance matrix in the DFT domain respects the entrywise bounds of the
  lecture note.
- The expected periodogram, plain and tapered, equals a brute-force matrix
  computation.
- The four fits recover the true parameters on a long record.

### `run_simulation.py`

```bash
python code/run_simulation.py
```

It runs the Monte Carlo study behind Figure 6.

- **Model.** The AR(4) process of Percival and Walden, with coefficients
  (2.7607, −3.8106, 2.6535, −0.9238) and unit innovation variance. Its spectrum
  spans about 65 dB, so spectral leakage matters.
- **Design.** Record lengths N = 128, 256, 512, 1024, 2048 and 4096, with 200 records
  per length. Every estimator sees the same records.
- **Accuracy.** For each length and each estimator, the script computes the
  root-mean-square error (RMSE) of the four estimated coefficients. The error of one
  fit is the Euclidean distance between the estimated and the true coefficient
  vectors.
- **Run time.** Ten further fits per length and estimator are timed one after another,
  and the median is saved.
- **Duration.** About 6 minutes on 10 cores. The accuracy runs use all available
  cores.

Output:

| File | Content |
|---|---|
| `results/fig6_results.csv` | One row per record length and estimator, with the RMSE, its Monte Carlo standard error, the norm of the bias, the standard deviation, the median run time and the number of records |
| `results/fig6_estimates.npz` | The estimation error of every single fit |

The settings are constants at the top of the script (`NS`, `REPLICATES`, `TIMED_FITS`,
`SEED`, `PHI`, `SIGMA2`) and can be changed there.

### `make_figures.py`

```bash
python code/make_figures.py
```

It draws all six figures into `figures/`, each as a vector PDF with embedded fonts and
as a 300-dpi PNG. To draw only some figures, give their numbers.

```bash
python code/make_figures.py 2 5
```

Figures 1 to 5 need no input and take a few seconds each. Figure 6 reads
`results/fig6_results.csv`, so `run_simulation.py` must be run first. If that file
is missing, Figure 6 is skipped with a message.

| Figure | File | What it shows |
|---|---|---|
| 1 | `fig1_dft_covariance` | Magnitude, in dB, of every entry of the covariance matrix in the DFT domain for an AR(1) model with φ = 0.7 and N = 64. The diagonal follows the spectrum and the off-diagonal entries stay below the bound of the lecture note. |
| 2 | `fig2_periodogram_fit` | Periodogram of one AR(1) record with N = 256, the true spectrum, and the spectrum fitted by maximizing the Whittle likelihood. |
| 3 | `fig3_itakura_saito` | The Whittle penalty per frequency, r − log r − 1, as a function of the ratio r of the periodogram to the model spectrum. |
| 4 | `fig4_exponential_qq` | A QQ plot that checks two models fitted to the record of Figure 2, an AR(1) model and a white-noise model. The sorted ratios are plotted against standard exponential quantiles, with a pointwise 95% band. |
| 5 | `fig5_leakage` | The AR(4) spectrum and the exact expected periodogram for N = 64 and N = 1024, which shows spectral leakage. |
| 6 | `fig6_accuracy_runtime` | RMSE of the four estimators against the record length N, with the median run time per fit. |

## Implementation notes

- **Exact likelihood.** It is evaluated from the model autocovariances with the
  Durbin–Levinson recursion, which costs O(N²) operations per evaluation and works
  for any stationary model. Faster recursions exist for AR models. They are not
  used here, so the comparison reflects the general case.
- **Mean.** The simulated records have mean zero, and the exact likelihood uses this
  known mean. The Whittle likelihoods leave out the zero frequency.
- **Debiased Whittle likelihood.** The model spectrum is replaced by the exact
  expected periodogram, computed with one FFT (Sykulski et al., 2019).
- **Tapered debiased Whittle likelihood.** The same is done for the periodogram of the
  record multiplied by a Hann taper. The record is tapered as it is, without
  subtracting the sample mean.
- **Fitting.** In all four estimators the innovation variance is maximized in closed
  form. The search runs over partial autocorrelations, so every candidate is a
  stationary model. It starts from Burg's estimate and uses L-BFGS-B.
- **Run times.** They show how the cost grows with N. They are not the speed of an
  optimized implementation.
- **Reproducibility.** All random numbers come from fixed seeds, so the accuracy
  results repeat exactly. Run times depend on the machine.

## References

- P. Whittle, "Estimation and information in stationary time series," *Arkiv för
  Matematik*, vol. 2, pp. 423–434, 1953.
- A. M. Sykulski, S. C. Olhede, A. P. Guillaumin, J. M. Lilly, and J. J. Early, "The
  debiased Whittle likelihood," *Biometrika*, vol. 106, no. 2, pp. 251–266, 2019.
- R. Dahlhaus, "Small sample effects in time series analysis: A new asymptotic theory
  and a new estimate," *Ann. Statist.*, vol. 16, no. 2, pp. 808–841, 1988.
- D. B. Percival and A. T. Walden, *Spectral Analysis for Physical Applications*.
  Cambridge, U.K.: Cambridge Univ. Press, 1993.

## License

The code is released under the MIT License. See `LICENSE`.
