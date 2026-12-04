# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "ase==3.30.0",
#     "mace-torch==0.3.17",
#     "numpy==2.5.5",
#     "plotly==7.2.0",
#     "torch==2.15.0",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def intro(mo):
    mo.md(r"""
    # L29 demo · Ag segregation at a Cu(111) surface with MACE Monte Carlo

    Ag atoms are about 13% larger than Cu atoms, and Ag has the lower surface energy. At a free
    surface, an Ag atom has room to expand outward, so a Cu–Ag alloy may enrich its top layer in Ag.
    MACE-MP-0, a machine-learned potential trained on DFT data, gives the energy of any
    arrangement. The Metropolis swaps of L27 then sample which arrangement the surface prefers.

    - **Crystal:** a random Cu–Ag alloy cut along (111) into three layers of 6 × 6 atoms, with
      vacuum above.
    - **Bulk below:** the two bottom layers stay at their positions and stand in for the crystal
      underneath.
    - **Moves:** a top-layer atom exchanges with an atom of the other element in the two layers
      below, so Ag can move to the surface or back into the bulk.
    """)
    return


@app.cell(hide_code=True)
def imports():
    import time

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import torch
    from ase.build import fcc111
    from ase.constraints import FixAtoms
    from ase.optimize import FIRE
    from mace.calculators import mace_mp
    from plotly.subplots import make_subplots

    return (
        FIRE,
        FixAtoms,
        fcc111,
        go,
        mace_mp,
        make_subplots,
        mo,
        np,
        time,
        torch,
    )


@app.cell(hide_code=True)
def md_slab(mo):
    mo.md(r"""
    ## The slab and the calculator

    `fcc111` builds the slab and labels its layers with tags: 1 for the top layer, 2 and 3 for
    the layers below. The lattice constant follows Vegard's law between the MACE values for
    pure Cu (3.635 Å) and pure Ag (4.166 Å). After placing Ag at random, we relax the top layer
    once before sampling.
    """)
    return


@app.cell(hide_code=True)
def calc(FIRE, FixAtoms, fcc111, mace_mp, np, torch):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    calc = mace_mp(model="medium", device=DEVICE, default_dtype="float32")
    K_B = 8.617333e-5  # eV/K


    def make_surface(x_ag, size=6, seed=374):
        """Random Cu-Ag alloy as a three-layer (111) slab; the two bottom layers are fixed."""
        a = (1 - x_ag) * 3.635 + x_ag * 4.166
        slab = fcc111("Cu", size=(size, size, 3), a=a, vacuum=10.0, periodic=True)
        slab.info.clear()  # fcc111 stores arrays in info, which the MACE calculator cannot compare
        rng = np.random.default_rng(seed)
        slab.numbers[rng.choice(len(slab), round(x_ag * len(slab)), replace=False)] = 47
        slab.set_constraint(FixAtoms(mask=slab.get_tags() > 1))
        slab.calc = calc
        FIRE(slab, logfile=None).run(fmax=0.05, steps=200)
        return slab

    return K_B, make_surface


@app.cell(hide_code=True)
def md_loop(mo):
    mo.md(r"""
    ## The Monte Carlo loop

    The hidden cell below runs this loop. In outline:

    ```python
    for trial in range(n_trials):
        i = random atom in the top layer
        j = random atom of the other element in the two layers below
        swap the elements on sites i and j
        relax the top layer briefly          # at most 10 steps, forces below 0.2 eV/Å
        E_new = MACE energy of the slab
        p = min(1, exp(-(E_new - E) / (k_B * T)))
        if random number in [0, 1) < p:
            E = E_new                        # accept the swap
        else:
            swap i and j back, restore the positions
        record E and the Ag fraction of the top layer
    ```

    The relaxation only has to make \(\Delta E\) accurate compared with \(k_{\mathrm B}T\), which is
    60 meV at 700 K. On 12 test swaps, the quick relaxation stayed within 31 meV of a fully
    converged one. Without relaxation, the error reached 0.34 eV.
    """)
    return


@app.cell(hide_code=True)
def loop(FIRE, K_B, mo, np):
    def surface_swap_mc(slab, T, n_trials, seed=374, n_frames=60):
        rng = np.random.default_rng(seed)
        kT = K_B * T
        top = np.flatnonzero(slab.get_tags() == 1)
        below = np.flatnonzero(slab.get_tags() > 1)
        E = slab.get_potential_energy()
        energies, top_ag, accepted = [E], [np.mean(slab.numbers[top] == 47)], 0
        frames, frame_trials = [slab.numbers[top].copy()], [0]
        for t in mo.status.progress_bar(range(1, n_trials + 1), title="MACE surface swaps"):
            i = rng.choice(top)
            partners = below[slab.numbers[below] != slab.numbers[i]]
            if len(partners) > 0:
                j = rng.choice(partners)
                old_positions = slab.positions.copy()
                slab.numbers[[i, j]] = slab.numbers[[j, i]]
                FIRE(slab, logfile=None).run(fmax=0.2, steps=10)
                E_new = slab.get_potential_energy()
                if E_new <= E or rng.random() < np.exp(-(E_new - E) / kT):
                    E, accepted = E_new, accepted + 1
                else:
                    slab.numbers[[i, j]] = slab.numbers[[j, i]]
                    slab.positions = old_positions
            energies.append(E)
            top_ag.append(np.mean(slab.numbers[top] == 47))
            if t % max(1, n_trials // n_frames) == 0:
                frames.append(slab.numbers[top].copy())
                frame_trials.append(t)
        return np.array(energies), np.array(top_ag), frames, frame_trials, accepted / n_trials

    return (surface_swap_mc,)


@app.cell(hide_code=True)
def ui(mo):
    surf_x = mo.ui.slider(0.05, 0.4, step=0.05, value=0.2, label="Ag fraction", show_value=True)
    surf_T = mo.ui.slider(300, 1200, step=100, value=700, label="T (K)", show_value=True)
    surf_trials = mo.ui.slider(100, 800, step=100, value=200, label="Swap trials", show_value=True)
    surf_run = mo.ui.run_button(label="Run surface Monte Carlo")
    mo.hstack([surf_x, surf_T, surf_trials, surf_run], justify="start", gap=1.5, wrap=True)
    return surf_T, surf_run, surf_trials, surf_x


@app.cell(hide_code=True)
def run(
    make_surface,
    mo,
    surf_T,
    surf_run,
    surf_trials,
    surf_x,
    surface_swap_mc,
    time,
):
    mo.stop(not surf_run.value)

    surf_slab = make_surface(surf_x.value)
    _t0 = time.perf_counter()
    surf_E, surf_top_ag, surf_frames, surf_frame_trials, surf_acceptance = surface_swap_mc(
        surf_slab, surf_T.value, surf_trials.value
    )
    surf_seconds = time.perf_counter() - _t0
    return (
        surf_E,
        surf_acceptance,
        surf_frame_trials,
        surf_frames,
        surf_seconds,
        surf_slab,
        surf_top_ag,
    )


@app.cell(hide_code=True)
def show(
    go,
    make_subplots,
    mo,
    np,
    surf_E,
    surf_T,
    surf_acceptance,
    surf_frame_trials,
    surf_frames,
    surf_seconds,
    surf_slab,
    surf_top_ag,
    surf_x,
):
    _xy = surf_slab.positions[surf_slab.get_tags() == 1, :2]
    _n_top = len(_xy)
    _trial = np.arange(len(surf_E))
    _dE = surf_E - surf_E[0]
    _colour = lambda numbers: np.where(numbers == 29, "#1f77b4", "#cfd2d6").tolist()


    def _atoms(k):
        return go.Scatter(
            x=_xy[:, 0], y=_xy[:, 1], mode="markers", hoverinfo="skip", showlegend=False,
            marker=dict(size=22, color=_colour(surf_frames[k]), line=dict(color="black", width=0.5)),
        )


    def _marker(y, k):
        t = surf_frame_trials[k]
        return go.Scatter(x=[t], y=[y[t]], mode="markers", marker=dict(size=11, color="#e45756", line=dict(color="white", width=1.5)), showlegend=False)


    _fig = make_subplots(
        rows=1, cols=3, column_widths=[0.36, 0.32, 0.32], horizontal_spacing=0.08,
        subplot_titles=("Top layer: Cu blue, Ag grey", "MACE energy", "Top-layer Ag fraction"),
    )
    _fig.add_trace(_atoms(0), 1, 1)                                                          # 0
    _fig.add_trace(go.Scatter(x=_trial, y=_dE, mode="lines", line=dict(color="#4c78a8", width=1.5), showlegend=False), 1, 2)       # 1
    _fig.add_trace(_marker(_dE, 0), 1, 2)                                                   # 2
    _fig.add_trace(go.Scatter(x=_trial, y=surf_top_ag, mode="lines", line=dict(color="#4c78a8", width=1.5), showlegend=False), 1, 3)  # 3
    _fig.add_trace(_marker(surf_top_ag, 0), 1, 3)                                           # 4
    _fig.add_hline(y=surf_x.value, line_dash="dash", line_width=1, row=1, col=3,
                   annotation_text="alloy average", annotation_position="bottom right")
    _fig.frames = [
        go.Frame(name=str(t), data=[_atoms(k), _marker(_dE, k), _marker(surf_top_ag, k)], traces=[0, 2, 4])
        for k, t in enumerate(surf_frame_trials)
    ]
    _fig.update_xaxes(visible=False, row=1, col=1)
    _fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1, row=1, col=1)
    _fig.update_xaxes(title_text="Swap trial", row=1, col=2)
    _fig.update_xaxes(title_text="Swap trial", row=1, col=3)
    _fig.update_yaxes(title_text="E − E(start) (eV)", row=1, col=2)
    _fig.update_yaxes(range=[0, 1], row=1, col=3)
    _fig.update_layout(
        height=420, margin=dict(l=10, r=10, t=40, b=90), template="simple_white",
        updatemenus=[dict(
            type="buttons", direction="left", x=0, y=-0.18, xanchor="left", yanchor="top",
            buttons=[
                dict(label="▶ Play", method="animate",
                     args=[None, dict(frame=dict(duration=120, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                dict(label="❚❚ Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
            ],
        )],
        sliders=[dict(
            x=0.16, y=-0.12, len=0.84, ticklen=0, minorticklen=0, font=dict(color="rgba(0,0,0,0)"),
            currentvalue=dict(prefix="Trial ", font=dict(color="#444", size=13)),
            steps=[dict(label=f.name, method="animate",
                        args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                   for f in _fig.frames],
        )],
    )
    mo.vstack([
        _fig,
        mo.md(
            f"""
    - **Slab:** {len(surf_slab)} atoms, {_n_top} in the top layer, {surf_x.value:.0%} Ag overall, {surf_T.value} K
    - **Top-layer Ag:** {round(surf_top_ag[0] * _n_top)} → {round(surf_top_ag[-1] * _n_top)} atoms ({surf_top_ag[0]:.0%} → {surf_top_ag[-1]:.0%})
    - **Energy change:** {_dE[-1]:+.2f} eV, **acceptance:** {surf_acceptance:.0%}, **wall time:** {surf_seconds:.0f} s for {len(_dE) - 1} trials
    """
        ),
    ])
    return


if __name__ == "__main__":
    app.run()
