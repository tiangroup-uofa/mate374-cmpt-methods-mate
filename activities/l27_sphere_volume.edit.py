# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.24.0", "numpy>=2.0"]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    return mo, np


@app.cell(hide_code=True)
def _(mo):
    dimension = mo.ui.slider(2, 16, value=2, label="Dimensions", show_value=True)
    throws = mo.ui.slider(steps=[100, 1000, 10000, 100000], value=10000,
                          label="Throws", show_value=True)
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
def _(dimension, hits, mo, throws, volume):
    from math import gamma, pi
    n = dimension.value
    exact = pi**(n/2) / gamma(1 + n/2)
    mo.md(f"**Hits:** {hits:,} / {throws.value:,} · **Estimated volume:** {volume:.5g} · "
          f"**Exact volume:** {exact:.5g}")
    return


if __name__ == "__main__":
    app.run()
