# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.24.0", "numpy>=2.0", "matplotlib>=3.9"]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from io import StringIO
    from matplotlib.patches import Rectangle
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    def svg_output(figure):
        buffer = StringIO()
        with plt.rc_context({"svg.fonttype": "path", "font.family": "sans-serif"}):
            figure.savefig(buffer, format="svg", dpi=300, bbox_inches="tight")
        plt.close(figure)
        # Inline sizing also applies inside the carousel's shadow DOM.
        return mo.Html(buffer.getvalue().replace(
            "<svg ", '<svg class="tb-figure" style="display:block;width:100%;height:auto" ', 1,
        ))

    mo.Html("""
    <style>
    .output-area:has(.tb-figure) { max-height: none !important; }
    svg.tb-figure { display: block; max-width: 100%; height: auto; }
    </style>
    """)
    return Normalize, Rectangle, ScalarMappable, mo, np, plt, svg_output


@app.cell(hide_code=True)
def _(mo):
    size = mo.ui.dropdown([8, 16, 32, 64, 128], value=8, label=r"atoms $N$")
    arrangement = mo.ui.dropdown(["random", "alternating", "two blocks"], value="random", label="arrangement")
    seed = mo.ui.number(start=0, step=1, value=4, label="seed", debounce=True)
    d_eps = mo.ui.slider(-1.0, 1.0, step=0.1, value=0.0, label=r"$\varepsilon_{\mathrm{Ag}} - \varepsilon_{\mathrm{Cu}}$ (eV)", show_value=True)
    t_cucu = mo.ui.slider(0.5, 1.5, step=0.05, value=1.2, label=r"$t_{\mathrm{CuCu}}$ (eV)", show_value=True)
    t_agag = mo.ui.slider(0.5, 1.5, step=0.05, value=0.9, label=r"$t_{\mathrm{AgAg}}$ (eV)", show_value=True)
    t_cuag = mo.ui.slider(0.5, 1.5, step=0.05, value=0.8, label=r"$t_{\mathrm{CuAg}}$ (eV)", show_value=True)
    broadening = mo.ui.slider(0.03, 0.2, step=0.01, value=0.08, label="DOS width (eV)", show_value=True)
    return arrangement, broadening, d_eps, seed, size, t_agag, t_cuag, t_cucu


@app.cell
def _(np):
    def hamiltonian(types, eps, t_cucu, t_agag, t_cuag):
        N = len(types)
        H = np.zeros((N, N))
        for i in range(N):
            j = (i + 1) % N
            H[i, i] = eps[types[i]]
            if types[i] == "Cu" and types[j] == "Cu":
                t = t_cucu
            elif types[i] == "Ag" and types[j] == "Ag":
                t = t_agag
            else:
                t = t_cuag
            H[i, j] = H[j, i] = -t
        return H

    def solve_orbitals(H):
        levels, coefficients = np.linalg.eigh(H)
        occupations = np.zeros(len(H))
        # One electron per atom; two electrons fit in each spatial orbital.
        # eigh already orders the levels from lowest to highest.
        occupations[:len(H) // 2] = 2
        return levels, coefficients, occupations

    def orbital_dos(grid, levels, width):
        kernels = np.exp(-0.5*((grid[:, None]-levels[None, :])/width)**2)
        return kernels.mean(axis=1)/(np.sqrt(2*np.pi)*width)

    return hamiltonian, orbital_dos, solve_orbitals


@app.cell
def _(arrangement, np, seed, size):
    N = size.value
    types_before = np.array(["Cu", "Ag"] * (N // 2))
    if arrangement.value == "random":
        types_before = np.random.default_rng(int(seed.value if seed.value is not None else 4)).permutation(types_before)
    elif arrangement.value == "two blocks":
        types_before = np.array(["Cu"] * (N // 2) + ["Ag"] * (N // 2))
    theta = 2*np.pi*np.arange(N)/N
    site_positions = np.column_stack([np.cos(theta), np.sin(theta)])
    return N, site_positions, types_before


@app.cell(hide_code=True)
def _(N, mo, types_before):
    orbital = mo.ui.number(start=1, stop=N, step=1, value=1, label=r"orbital $j$", debounce=True)
    neighbouring_pairs = {
        f"{i+1} ↔ {(i+1)%N+1}": i
        for i in range(N) if types_before[i] != types_before[(i+1)%N]
    }
    pair = mo.ui.dropdown(neighbouring_pairs, value=next(iter(neighbouring_pairs)), label="swap sites")
    return orbital, pair


@app.cell
def _(N, d_eps, hamiltonian, pair, solve_orbitals, t_agag, t_cuag, t_cucu, types_before):
    eps = {"Cu": 0.0, "Ag": d_eps.value}
    swap_i = pair.value
    swap_j = (swap_i+1) % N
    types_after = types_before.copy()
    types_after[swap_i], types_after[swap_j] = types_before[swap_j], types_before[swap_i]
    H_before = hamiltonian(types_before, eps, t_cucu.value, t_agag.value, t_cuag.value)
    H_after = hamiltonian(types_after, eps, t_cucu.value, t_agag.value, t_cuag.value)
    levels_before, C_before, occ_before = solve_orbitals(H_before)
    levels_after, C_after, occ_after = solve_orbitals(H_after)
    E_before = occ_before @ levels_before
    E_after = occ_after @ levels_after
    # Put the Fermi level halfway between the highest filled and lowest empty levels.
    fermi_before = (levels_before[N // 2 - 1] + levels_before[N // 2]) / 2
    fermi_after = (levels_after[N // 2 - 1] + levels_after[N // 2]) / 2
    return fermi_after, fermi_before, C_after, C_before, E_after, E_before, H_after, H_before, levels_after, levels_before, occ_after, occ_before, swap_i, swap_j, types_after


@app.cell(hide_code=True)
def _(arrangement, mo, orbital, pair, seed, size):
    mo.vstack([
        mo.hstack([size, arrangement, seed], justify="start", gap=1),
        mo.hstack([pair, orbital], justify="start", gap=1),
    ], gap=.35)
    return


@app.cell(hide_code=True)
def _(C_after, C_before, E_after, E_before, H_after, H_before, N, Normalize, Rectangle, ScalarMappable, levels_after, levels_before, mo, np, orbital, plt, site_positions, svg_output, swap_i, swap_j, types_after, types_before):
    def swap_diagrams():
        state = int(orbital.value if orbital.value is not None else 1) - 1
        grid = np.linspace(-1.25, 1.25, 240)
        X, Y = np.meshgrid(grid, grid)
        # These illustrative shapes do not enter the Hamiltonian.
        decay = max(4.0, N / 8)
        distance = np.sqrt(
            (X[..., None] - site_positions[:, 0])**2
            + (Y[..., None] - site_positions[:, 1])**2
        )
        basis = np.exp(-decay * distance)
        waves = []
        for C in (C_before, C_after):
            v = C[:, state].copy()
            v *= 1 if v[np.argmax(abs(v))] >= 0 else -1
            waves.append(basis @ v)
        amplitude = max(abs(w).max() for w in waves)
        norm = Normalize(
            min(H_before.min(), H_after.min()),
            max(H_before.max(), H_after.max()),
        )
        cmap = plt.get_cmap("Blues_r")
        closed = np.vstack([site_positions, site_positions[0]])
        slides = []
        with plt.rc_context({"font.family": "sans-serif", "font.size": 12}):
            for species, H, wave, levels, total, name in zip(
                (types_before, types_after), (H_before, H_after), waves,
                (levels_before, levels_after), (E_before, E_after),
                ("Before swap", "After swap"),
            ):
                fig = plt.figure(figsize=(10.5, 5))
                layout = fig.add_gridspec(
                    2, 3, height_ratios=[1, .045], wspace=.08, hspace=.22,
                    left=.02, right=.99, bottom=.15, top=.9,
                )
                ring, mat, shape = [fig.add_subplot(layout[0, i]) for i in range(3)]
                matrix_bar = fig.add_subplot(layout[1, 1])
                orbital_bar = fig.add_subplot(layout[1, 2])
                colours = ["#6baed6" if sp == "Cu" else "#e4e4e4" for sp in species]
                ring.plot(*closed.T, color=".3", lw=1.3)
                ring.plot(*site_positions[[swap_i, swap_j]].T, color="#b5473a", lw=2)
                ring.scatter(
                    *site_positions.T, s=min(650, (430 / N)**2),
                    c=colours, edgecolors="#231f20", linewidths=.6, zorder=3,
                )
                if N <= 16:
                    for i, (x, y) in enumerate(site_positions):
                        if N == 8:
                            ring.text(x, y, species[i], ha="center", va="center", fontsize=11)
                        ring.text(1.25*x, 1.25*y, str(i+1), ha="center", va="center", fontsize=11)
                ring.set(aspect="equal", xlim=(-1.35, 1.35), ylim=(-1.35, 1.35), title="Atomic ring")
                ring.axis("off")

                mat.set_facecolor(cmap(1.0))
                for i, j in np.argwhere(abs(H) > 1e-12):
                    value = H[i, j]
                    mat.add_patch(Rectangle(
                        (j-.5, i-.5), 1, 1, facecolor=cmap(norm(value)), edgecolor="none",
                    ))
                    if N == 8:
                        mat.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=10,
                                 color="white" if norm(value) < .5 else "#231f20")
                if N <= 16:
                    for edge in np.arange(-.5, N, 1):
                        mat.axhline(edge, color=".65", lw=.25)
                        mat.axvline(edge, color=".65", lw=.25)
                    for i, j in np.argwhere(abs(H_after-H_before) > 1e-12):
                        mat.add_patch(Rectangle(
                            (j-.43, i-.43), .86, .86, fill=False, edgecolor="#b5473a", lw=1,
                        ))
                ticks = np.arange(N) if N <= 16 else np.array([0, N//2-1, N-1])
                mat.set(xlim=(-.5, N-.5), ylim=(N-.5, -.5), aspect="equal",
                        xticks=ticks, yticks=ticks, xticklabels=ticks+1, yticklabels=ticks+1,
                        title=r"Hamiltonian $H$")
                mat.tick_params(labelsize=10)
                fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=matrix_bar,
                             orientation="horizontal", label="eV",
                             ticks=np.linspace(norm.vmin, norm.vmax, 3))
                field = shape.contourf(
                    X, Y, wave, levels=np.linspace(-amplitude, amplitude, 31),
                    cmap="PuOr", vmin=-amplitude, vmax=amplitude,
                )
                if wave.min() < 0 < wave.max():
                    shape.contour(X, Y, wave, levels=[0], colors="#231f20", linewidths=.6)
                # Keep every site and bond visible, including where the amplitude is small.
                shape.plot(*closed.T, color=".25", lw=1.2, zorder=3)
                shape.scatter(
                    *site_positions.T, s=min(70, (260 / N)**2),
                    c=colours, edgecolors="#231f20", linewidths=.7, zorder=4,
                )
                shape.set(
                    aspect="equal", xlim=(-1.25, 1.25), ylim=(-1.25, 1.25),
                    xticks=[], yticks=[],
                    title=rf"$\psi_{{{state+1}}}$ · $E_{{{state+1}}} = {levels[state]:+.3f}$ eV",
                )
                fig.colorbar(
                    field, cax=orbital_bar, orientation="horizontal",
                    ticks=[-amplitude, 0, amplitude], format="%.2g",
                    label=rf"$\psi_{{{state+1}}}(\mathbf{{r}})$",
                )
                for bar in (matrix_bar, orbital_bar):
                    bar.get_xticklabels()[0].set_ha("left")
                    bar.get_xticklabels()[-1].set_ha("right")
                slides.append(mo.vstack([
                    mo.Html("""
                    <style>
                    .swiper:has(.tb-figure):not(:fullscreen) { height: auto !important; }
                    .swiper:has(.tb-figure) .swiper-button-prev,
                    .swiper:has(.tb-figure) .swiper-button-next {
                        opacity: 1; top: 12px; bottom: auto; height: 28px;
                        width: 28px; padding: 5px; border-radius: 50%;
                        --swiper-navigation-size: 16px;
                    }
                    .swiper:has(.tb-figure) .swiper-button-prev { left: auto; right: 48px; }
                    .swiper:has(.tb-figure) .swiper-button-next { right: 12px; }
                    </style>
                    """),
                    mo.md(
                        rf"**{name}** · $E_{{\mathrm{{el}}}} = {total:.5f}\,\mathrm{{eV}}$"
                        "\n\n"
                        "These energies are for demonstration and use illustrative Cu–Ag parameters."
                    ),
                    svg_output(fig),
                ]))
        return mo.carousel(slides)

    swap_diagrams()
    return


@app.cell(hide_code=True)
def _(E_after, E_before, N, broadening, fermi_after, fermi_before, levels_after, levels_before, mo, np, occ_after, occ_before, orbital_dos, plt, svg_output):
    def spectrum_diagram():
        low = min(levels_before.min(), levels_after.min()) - .4
        high = max(levels_before.max(), levels_after.max()) + .4
        energy = np.linspace(low, high, 1400)
        with plt.rc_context({"font.family": "sans-serif", "font.size": 12}):
            fig, axes = plt.subplots(
                1, 3, figsize=(11, 4.4), sharey=True,
                gridspec_kw={"width_ratios": [1, 1, 1.3], "wspace": .12},
            )
            for ax, levels, occ, fermi, name in zip(
                axes[:2], (levels_before, levels_after), (occ_before, occ_after),
                (fermi_before, fermi_after), ("Before swap", "After swap"),
            ):
                for E, f in zip(levels, occ):
                    ax.hlines(E, .04, .96, color="#1f77b4" if f > 0 else "#888888", lw=1.3)
                ax.axhline(fermi, color="#231f20", ls="--", lw=1.5)
                ax.text(.96, fermi + .04, r"$E_{\mathrm{F}}$",
                        ha="right", va="bottom", fontsize=12)
                ax.set(xlim=(0, 1), ylim=(low, high), xticks=[], title=name)
                ax.spines[["top", "right", "bottom"]].set_visible(False)
                ax.tick_params(axis="y", left=False)
            axes[0].tick_params(axis="y", left=True)
            axes[0].set_ylabel("Orbital energy (eV)")
            for levels, fermi, name, colour, style in [
                (levels_before, fermi_before, "before", "#231f20", "-"),
                (levels_after, fermi_after, "after", "#b5473a", "--"),
            ]:
                dos = orbital_dos(energy, levels, broadening.value)
                axes[2].plot(dos, energy, style, color=colour, lw=1.5, label=name)
                axes[2].axhline(fermi, color=colour, ls="--", lw=1.2, alpha=.7)
            axes[2].set(
                xlim=(0, None), xlabel="density of orbitals per atom per eV",
                title=f"Density of states · N = {N}",
            )
            axes[2].spines[["top", "right"]].set_visible(False)
            axes[2].legend(frameon=False, fontsize=11)
            fig.subplots_adjust(left=.07, right=.99, bottom=.16, top=.9)
        return mo.vstack([
            svg_output(fig),
            mo.md(
                rf"Blue: occupied · grey: empty · dashed: $E_{{\mathrm{{F}}}}$"
                "\n\n"
                rf"$E_{{\mathrm{{el}}}}$: before ${E_before:.4f}$ eV · after ${E_after:.4f}$ eV"
                rf" · $\Delta E = {E_after-E_before:+.5f}\,\mathrm{{eV}}$"
            ),
        ])
    spectrum_diagram()
    return


@app.cell(hide_code=True)
def _(broadening, d_eps, mo, t_agag, t_cuag, t_cucu):
    mo.accordion({
        "Model parameters (eV)": mo.vstack([d_eps, t_cucu, t_agag, t_cuag]),
        "DOS smoothing": broadening,
    })
    return


if __name__ == "__main__":
    app.run()
