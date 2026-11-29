"""Figures for the lecture note "The Whittle Likelihood Derived with the DFT".

    python make_figures.py          # all figures
    python make_figures.py 2 5      # only figures 2 and 5

Figure 6 reads ../results/fig6_results.csv, written by run_simulation.py.
Every figure is a single panel (SPM counts subfigures as separate figures).
Output: ../figures/figN_<name>.pdf (vector, fonts embedded) and .png previews.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import whittle_tools as wt

HERE = Path(__file__).resolve().parent
FIGDIR = HERE.parent / "figures"
RESULTS = HERE.parent / "results" / "fig6_results.csv"

# ---------------------------------------------------------------------------
# Style: thin marks, hairline grid, one sans face, fixed series colours
# ---------------------------------------------------------------------------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID = "#e1e0d9"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # slots 1-4
DATA_GRAY = "#a9a8a1"                                     # raw data shown as context
BLUE_RAMP = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
             "#256abf", "#184f95", "#0d366b"]

WIDE = (4.75, 2.9)       # two SPM columns
SQUARE = (3.7, 3.15)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "lines.linewidth": 1.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

PI_TICKS = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
PI_LABELS = ["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"]


def db(v):
    return 10 * np.log10(v)


def frequency_axis(ax):
    ax.set_xlim(0, np.pi)
    ax.set_xticks(PI_TICKS, PI_LABELS)
    ax.set_xlabel(r"Frequency $\omega$ (rad/sample)")


def save(fig, name):
    FIGDIR.mkdir(exist_ok=True)
    fig.savefig(FIGDIR / f"{name}.pdf")
    fig.savefig(FIGDIR / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", FIGDIR / f"{name}.pdf")


# AR(1) example used in Figures 1, 2 and 4
AR1_PHI = 0.7
AR1_N = 256
AR1_SEED = 7

# AR(4) example of Percival and Walden, used in Figures 5 and 6
AR4_PHI = np.array([2.7607, -3.8106, 2.6535, -0.9238])


def ar1_record():
    return wt.simulate_ar([AR1_PHI], 1.0, AR1_N, np.random.default_rng(AR1_SEED))


# ---------------------------------------------------------------------------
# Figure 1: the covariance matrix in the DFT domain is nearly diagonal
# ---------------------------------------------------------------------------
def figure1():
    n = 64
    gamma = wt.ar_autocovariance([AR1_PHI], 1.0, n)
    cov = gamma[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]
    F = wt.dft_matrix(n)
    C = F @ cov @ F.conj().T

    order = np.fft.fftshift(np.arange(n))            # frequencies from -pi to pi
    mag = db(np.abs(C[np.ix_(order, order)]))
    step = 2 * np.pi / n
    lo, hi = -np.pi - step / 2, np.pi - step / 2      # pixel edges

    fig, ax = plt.subplots(figsize=SQUARE)
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    im = ax.imshow(mag, cmap=cmap, vmin=-30, vmax=12, extent=[lo, hi, hi, lo],
                   interpolation="nearest")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ticks = [-np.pi, -np.pi / 2, 0, np.pi / 2]
    labels = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$"]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.set_xlabel(r"Column frequency $\omega_k$")
    ax.set_ylabel(r"Row frequency $\omega_p$")
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    bar.set_label("Magnitude of entry (dB)")
    bar.outline.set_visible(False)
    bar.ax.tick_params(color=MUTED, labelcolor=INK2)

    # the bound delta_N(theta) = sum_l min(1, |l|/N) |gamma(l)|, marked on the bar
    lags = np.arange(1, 4096)
    tail = wt.ar_autocovariance([AR1_PHI], 1.0, 4096)[1:]
    delta = 2 * np.sum(np.minimum(1, lags / n) * np.abs(tail))
    bar.ax.axhline(db(delta), color=INK, linewidth=1.2)
    bar.set_ticks([-30, -20, -10, db(delta), 0, 10],
                  labels=["\u221230", "\u221220", "\u221210",
                          r"$\delta_N(\theta)$", "0", "10"])
    print(f"figure 1: delta = {delta:.4f} ({db(delta):.2f} dB)")
    save(fig, "fig1_dft_covariance")


# ---------------------------------------------------------------------------
# Figure 2: periodogram, true spectrum, Whittle fit
# ---------------------------------------------------------------------------
def figure2():
    x = ar1_record()
    n = x.size
    k = wt.interior_indices(n)
    w = 2 * np.pi * k / n
    I = wt.periodogram(x)[k]
    phi_hat, s2_hat = wt.fit_ar(x, 1, "whittle")
    grid = np.linspace(1e-3, np.pi, 800)

    fig, ax = plt.subplots(figsize=WIDE)
    ax.plot(w, db(I), "o", ms=2.6, color=DATA_GRAY, mec="none",
            label=r"Periodogram $I_k$")
    ax.plot(grid, db(wt.ar_psd([AR1_PHI], 1.0, grid)), color=INK,
            label=rf"True spectrum ($\phi = {AR1_PHI}$)")
    ax.plot(grid, db(wt.ar_psd(phi_hat, s2_hat, grid)), color=ORANGE, ls=(0, (4, 2)),
            label=rf"Whittle fit ($\hat\phi = {phi_hat[0]:.2f}$)")
    frequency_axis(ax)
    ax.set_ylabel("Power (dB)")
    ax.legend(loc="upper right", handlelength=2.4)
    save(fig, "fig2_periodogram_fit")


# ---------------------------------------------------------------------------
# Figure 3: the per-frequency Whittle penalty is asymmetric
# ---------------------------------------------------------------------------
def figure3():
    r = np.logspace(np.log10(0.05), np.log10(20), 800)
    fig, ax = plt.subplots(figsize=WIDE)
    ax.axvline(1, color=MUTED, lw=0.6)
    ax.plot(r, 0.5 * np.log(r) ** 2, color=MUTED, ls=(0, (4, 2)), lw=1.2,
            label=r"Symmetric reference $\frac{1}{2}(\log r)^2$")
    ax.plot(r, r - np.log(r) - 1, color=BLUE,
            label=r"Whittle penalty $r - \log r - 1$")
    ax.set_xscale("log")
    ax.set_xlim(r[0], r[-1])
    ax.set_ylim(0, 6)
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20],
                  ["0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlabel(r"Ratio of observed to predicted power, $r = I_k / S_\theta(\omega_k)$")
    ax.set_ylabel("Penalty")
    ax.text(0.054, 0.1, "model predicts\ntoo much power", color=INK2, fontsize=7.5,
            va="bottom", ha="left")
    ax.text(18.5, 0.1, "model predicts\ntoo little power", color=INK2, fontsize=7.5,
            va="bottom", ha="right")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), handlelength=2.4)
    save(fig, "fig3_itakura_saito")


# ---------------------------------------------------------------------------
# Figure 4: periodogram-to-model ratios against the standard exponential
# ---------------------------------------------------------------------------
def figure4():
    x = ar1_record()
    n = x.size
    k = wt.interior_indices(n)
    w = 2 * np.pi * k / n
    I = wt.periodogram(x)[k]
    phi_hat, s2_hat = wt.fit_ar(x, 1, "whittle")
    good = np.sort(I / wt.ar_psd(phi_hat, s2_hat, w))
    bad = np.sort(I / I.mean())                   # white-noise model: S constant
    m = k.size
    q = -np.log(1 - (np.arange(1, m + 1) - 0.5) / m)
    # pointwise 95% band for the ordered values of m independent standard exponentials
    sims = np.sort(np.random.default_rng(1).exponential(size=(20000, m)), axis=1)
    band_lo, band_hi = np.quantile(sims, [0.025, 0.975], axis=0)

    fig, ax = plt.subplots(figsize=WIDE)
    top = max(q.max(), bad.max()) * 1.05
    ax.fill_between(q, band_lo, band_hi, color="#eceae4", lw=0,
                    label="95% band for an exponential sample")
    ax.plot([0, top], [0, top], color=INK2, lw=1.0,
            label=r"Line of equality, $r_{(i)} = q_i$")
    ax.plot(q, good, "o", ms=3.2, color=BLUE, mec="white", mew=0.3,
            label="Ratios for the fitted AR(1) model")
    ax.plot(q, bad, "^", ms=3.4, color=ORANGE, mec="white", mew=0.3,
            label="Ratios for the fitted white-noise model")
    ax.set_xlim(0, q.max() * 1.05)
    ax.set_ylim(0, top)
    ax.set_xlabel(r"Standard exponential quantile $q_i$")
    ax.set_ylabel(r"Sorted ratio $r_{(i)}$")
    ax.legend(loc="upper left")
    outside = lambda r: int(np.sum((r < band_lo) | (r > band_hi)))
    print(f"figure 4: outside band, AR(1) {outside(good)}, white noise {outside(bad)} of {m}")
    save(fig, "fig4_exponential_qq")


# ---------------------------------------------------------------------------
# Figure 5: leakage, the expected periodogram against the spectrum
# ---------------------------------------------------------------------------
def expected_periodogram_curve(gamma, n, omega):
    h = np.arange(1, n)
    weights = (1 - h / n) * gamma[1:n]
    return gamma[0] + 2 * np.cos(np.outer(omega, h)) @ weights


def figure5():
    grid = np.linspace(0, np.pi, 1200)
    gamma = wt.ar_autocovariance(AR4_PHI, 1.0, 1024)
    fig, ax = plt.subplots(figsize=WIDE)
    ax.plot(grid, db(wt.ar_psd(AR4_PHI, 1.0, grid)), color=INK,
            label=r"Spectrum $S(\omega)$")
    ax.plot(grid, db(expected_periodogram_curve(gamma, 64, grid)), color=BLUE,
            label=r"Expected periodogram, $N = 64$")
    ax.plot(grid, db(expected_periodogram_curve(gamma, 1024, grid)), color=ORANGE,
            ls=(0, (4, 2)), label=r"Expected periodogram, $N = 1024$")
    frequency_axis(ax)
    ax.set_ylim(-30, 50)
    ax.set_ylabel("Power (dB)")
    ax.legend(loc="upper right", handlelength=2.4)
    save(fig, "fig5_leakage")


# ---------------------------------------------------------------------------
# Figure 6: accuracy against run time
# ---------------------------------------------------------------------------
def figure6():
    if not RESULTS.exists():
        print("skipping Figure 6: run run_simulation.py first")
        return
    data = np.genfromtxt(RESULTS, delimiter=",", names=True, dtype=None, encoding=None)
    styles = {   # method: (label, colour, marker, line style)
        "whittle": ("Whittle", ORANGE, "o", "-"),
        "debiased": ("Debiased Whittle", AQUA, "^", "-"),
        "tapered": ("Debiased Whittle, Hann taper", YELLOW, "D", (0, (4, 2))),
        "exact": ("Exact ML", BLUE, "s", "-"),
    }

    def ms(seconds):
        return f"{1000 * seconds:.0f}"

    fig, ax = plt.subplots(figsize=WIDE)
    for method, (label, color, marker, line) in styles.items():
        rows = np.sort(data[data["method"] == method], order="n")
        t = rows["median_time_s"]
        if method == "exact":
            label += " (time at each point)"
        else:
            label += f" ({ms(t.min())}–{ms(t.max())} ms)"
        ax.plot(rows["n"], rows["rmse"], marker=marker, ms=4.2 if marker == "D" else 4.5,
                color=color, ls=line, mec="white", mew=0.5, label=label)
        if method == "exact":
            for row in rows:
                seconds = row["median_time_s"]
                text = f"{seconds:.2f} s" if seconds < 1 else f"{seconds:.1f} s"
                ax.annotate(text, (row["n"], row["rmse"]), xytext=(0, -11),
                            textcoords="offset points", ha="center", fontsize=7,
                            color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ns = np.unique(data["n"])
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlim(ns[0] / 1.25, ns[-1] * 1.25)
    yt = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]
    ax.set_yticks(yt, [f"{v:g}" for v in yt])
    ax.set_ylim(0.012, 6)
    ax.minorticks_off()
    ax.set_xlabel(r"Record length $N$")
    ax.set_ylabel("RMSE of the AR coefficients")
    legend = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                       handlelength=2.2, columnspacing=1.6, fontsize=7.5,
                       title="Median run time per fit in parentheses", title_fontsize=7.5)
    legend.get_title().set_color(INK2)
    save(fig, "fig6_accuracy_runtime")


FIGURES = {1: figure1, 2: figure2, 3: figure3, 4: figure4, 5: figure5, 6: figure6}

if __name__ == "__main__":
    wanted = [int(a) for a in sys.argv[1:]] or sorted(FIGURES)
    for i in wanted:
        FIGURES[i]()
