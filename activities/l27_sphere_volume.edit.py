# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.24.0", "numpy>=2.0", "matplotlib>=3.9"]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    from math import gamma, pi
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    def ball_volume(d):
        return pi**(d / 2) / gamma(1 + d / 2)

    return ball_volume, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    dimension = mo.ui.slider(steps=[2, 6, 10], value=10, label="Dimension of single run", show_value=True)
    throws = mo.ui.slider(steps=[1000, 2500, 10000, 40000], value=10000, label="Throws n", show_value=True)
    seed = mo.ui.number(start=0, stop=99999, value=374, label="Seed")
    mo.hstack([dimension, throws, seed], wrap=True)
    return dimension, seed, throws


@app.cell
def _(dimension, np, seed, throws):
    rng = np.random.default_rng(seed.value)
    hits = 0
    for _ in range(throws.value):
        point = rng.uniform(-1, 1, size=dimension.value)
        if np.linalg.norm(point) <= 1:
            hits += 1
    volume = 2**dimension.value * hits / throws.value
    return hits, volume


@app.cell(hide_code=True)
def _(ball_volume, dimension, hits, mo, throws, volume):
    exact = ball_volume(dimension.value)
    mo.md(f"**Single run:** {hits:,} hits in {throws.value:,} throws. "
          f"Estimated volume: **{volume:.4g}** (exact: {exact:.4g}). "
          f"Relative error in this run: {abs(volume / exact - 1):.1%}.")
    return


@app.cell(hide_code=True)
def _(ball_volume, np, seed):
    # Reuse prefixes of each run at successive budgets. Different runs are independent.
    budgets = np.array([100, 250, 500, 1000, 2500, 5000, 10000, 20000, 40000])
    dims = [2, 6, 10]
    reps = 96
    def measure(d):
        draws = np.random.default_rng([seed.value, d, 1])
        p = ball_volume(d) / 2**d
        errors = []
        for _ in range(reps):
            # Same sphere test as above, processing one coordinate at a time
            # across the throws to keep the live comparison fast.
            radius_squared = np.zeros(budgets[-1])
            for _axis in range(d):
                radius_squared += draws.uniform(-1, 1, size=budgets[-1]) ** 2
            counts = np.cumsum(radius_squared <= 1)[budgets - 1]
            errors.append((counts / (budgets * p) - 1) ** 2)
        return np.sqrt(np.mean(errors, axis=0))
    rms = {d: measure(d) for d in dims}
    return budgets, dims, rms


@app.cell
def _(ball_volume, np):
    def simpson_sphere(d, m):
        """Exact tensor-product Simpson sum, grouped by squared radius."""
        r = (m - 1) // 2
        # Grid coordinate k/r; retain radii inside the sphere.
        weights = np.zeros(r*r + 1)
        for k in range(-r, r + 1):
            i = k + r
            w = 1 if i in (0, 2*r) else (4 if i % 2 else 2)
            weights[k*k] += w / (3*r)
        radial_sum = np.zeros(r*r + 1)
        radial_sum[0] = 1
        for _ in range(d):
            updated = np.zeros_like(radial_sum)
            for k in range(r + 1):
                shift = k*k
                updated[shift:] += weights[shift] * radial_sum[:len(radial_sum)-shift]
            radial_sum = updated
        return radial_sum.sum()

    tested_m = list(range(3, 66, 2)) + [97, 129, 193, 257]
    simpson_results = {
        d: [(m, abs(simpson_sphere(d, m) / ball_volume(d) - 1)) for m in tested_m]
        for d in [2, 6, 10]
    }
    return simpson_results, simpson_sphere


@app.cell(hide_code=True)
def _(budgets, dims, plt, rms, simpson_results, throws):
    def show_comparison():
        fig, err = plt.subplots(figsize=(8.0, 3.9))
        fig.subplots_adjust(left=0.12, right=0.65, bottom=0.17, top=0.94)
        keep = budgets <= throws.value
        n = budgets[keep]
        for d, color in zip(dims, ["#555555", "#ae3935", "#22659a"]):
            y = rms[d][keep]
            err.loglog(n, y, "o-", color=color, ms=4, label=f"{d}D")
            found = next(((m, e) for m, e in simpson_results[d] if e <= y[-1]), None)
            if found is None:
                label = "Beyond tested grids"
            else:
                m, _ = found
                label = f"{m**d:.2e}"
            err.annotate(label, xy=(n[-1], y[-1]),
                         xytext=(14, 0), textcoords="offset points",
                         va="center", color=color, fontsize=9,
                         annotation_clip=False)
        err.loglog(n, n**-0.5, "k--", lw=1, label="slope −½")
        err.set(xlabel="Throws per run, n", ylabel="Relative RMS error",
                xlim=(n[0]*0.85, n[-1]))
        err.legend(frameon=False, fontsize=9)
        err.text(1.04, 1.02, "Simpson Method\nGrid points",
                 transform=err.transAxes, fontsize=10, va="bottom")
        return fig

    show_comparison()
    return (show_comparison,)


if __name__ == "__main__":
    app.run()
