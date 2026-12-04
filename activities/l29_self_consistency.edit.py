# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.24.0", "numpy>=2.0", "plotly>=6.0"]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from uuid import uuid4

    return go, make_subplots, mo, np, uuid4


@app.cell(hide_code=True)
def _(mo):
    U = mo.ui.slider(0.0, 4.0, step=0.25, value=2.0,
                     label=r"on-site repulsion $U$ (eV)", show_value=True)
    d_eps = mo.ui.slider(0.0, 2.0, step=0.1, value=1.0,
                         label=r"$\varepsilon_{\mathrm{Ag}}^0-\varepsilon_{\mathrm{Cu}}^0$ (eV)",
                         show_value=True)
    alpha = mo.ui.dropdown([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
                           value=0.3, label=r"mixing $\alpha$")
    return U, alpha, d_eps


@app.cell
def _(np):
    def ring_matrix(eps_site, t=1.0):
        H = np.diag(eps_site).astype(float)
        for i in range(len(eps_site)):
            j = (i + 1) % len(eps_site)
            H[i, j] = H[j, i] = -t
        return H

    def occupied_density(C, basis, cell_area):
        """Add the squares of the occupied spatial orbitals for the picture."""
        N = C.shape[0]
        psi = basis @ C[:, :N // 2]
        density = 2 * (psi**2).sum(axis=1)
        # Normalize the whole sketch, preserving sums over degenerate orbitals.
        return density * N / (density.sum() * cell_area)

    def self_consistent(eps0, U, alpha, basis, cell_area, max_iter=60, tol=1e-6):
        N = len(eps0)
        population = np.ones(N)
        density = (basis**2).sum(axis=1)
        density_scale = density.max()
        history = []
        for k in range(max_iter):
            H = ring_matrix(eps0 + U * (population - 1))
            levels, C = np.linalg.eigh(H)
            population_out = 2 * (C[:, :N // 2]**2).sum(axis=1)
            density_out = occupied_density(C, basis, cell_area)
            population_residual = np.max(abs(population_out - population))
            density_residual = np.max(abs(density_out - density)) / density_scale
            delta_population = alpha * (population_out - population)
            delta_density = alpha * (density_out - density)
            history.append(dict(
                H=H, population=population.copy(), population_out=population_out,
                density=density.copy(), density_out=density_out,
                delta_population=delta_population, delta_density=delta_density,
                population_residual=population_residual, density_residual=density_residual,
                converged=max(population_residual, density_residual) < tol,
            ))
            if history[-1]["converged"]:
                break
            population = population + delta_population
            density = density + delta_density
        return history

    return occupied_density, ring_matrix, self_consistent


@app.cell(hide_code=True)
def _(np):
    N = 8
    theta = 2 * np.pi * np.arange(N) / N
    xy = np.column_stack([np.cos(theta), np.sin(theta)])
    grid = np.linspace(-1.4, 1.4, 48)
    X, Y = np.meshgrid(grid, grid)
    cell_area = (grid[1] - grid[0])**2
    distance = np.sqrt((X[..., None] - xy[:, 0])**2 + (Y[..., None] - xy[:, 1])**2)
    basis = np.exp(-4 * distance).reshape(-1, N)
    basis = basis / np.sqrt((basis**2).sum(axis=0) * cell_area)
    return N, basis, cell_area, grid, xy


@app.cell(hide_code=True)
def _(N, U, alpha, basis, cell_area, d_eps, np, self_consistent):
    eps0 = np.array([0.0, d_eps.value] * (N // 2))
    history = self_consistent(eps0, U.value, alpha.value, basis, cell_area)
    return (history,)


@app.cell(hide_code=True)
def _(N, U, alpha, d_eps, go, grid, history, make_subplots, mo, np, uuid4, xy):
    def scf_animation():
        # Fresh frame names keep playback tied to the current parameter settings.
        run_key = uuid4().hex
        names = [f"{run_key}-{k}" for k in range(len(history))]
        # Use the density outside the displayed atom disks to set the colour limit.
        # The same coordinate-space radius defines both the disks and this cutoff.
        atom_radius = 0.10
        X, Y = np.meshgrid(grid, grid)
        distances = np.sqrt((X[..., None] - xy[:, 0])**2 + (Y[..., None] - xy[:, 1])**2)
        outside_atoms = (distances.min(axis=2) >= atom_radius).ravel()
        density_max = max(
            max(s["density"][outside_atoms].max(), s["density_out"][outside_atoms].max())
            for s in history
        )
        matrix_max = max(abs(s["H"]).max() for s in history)
        # Log1p maps zero density to black while resolving the low-density tails.
        # Both density panels and every frame use the same reference and limits.
        density_reference = density_max * 1e-3
        density_limit = np.log10(1 + density_max / density_reference)
        matrix_reference = 0.05  # eV: linear near zero, logarithmic away from zero
        matrix_limit = np.log10(1 + matrix_max / matrix_reference)
        density_ticks = np.array([0, density_max*.01, density_max*.1, density_max])
        matrix_ticks = np.array([-matrix_max, -matrix_max*.1, 0, matrix_max*.1, matrix_max])
        density_errors = [s["density_residual"] for s in history]
        closed = np.vstack([xy, xy[0]])

        def density_values(density):
            # Limit animation payload size; all solver calculations retain full precision.
            return np.round(np.log10(1 + density.reshape(len(grid), len(grid)) / density_reference), 5).tolist()

        def density_trace(density):
            return go.Heatmap(
                x=grid, y=grid, z=density_values(density),
                coloraxis="coloraxis", zsmooth="best",
                hovertemplate="log₁₀(1 + n/n₀): %{z:.3f}<extra></extra>",
            )

        def ring_trace():
            return go.Scatter(
                x=closed[:, 0], y=closed[:, 1], mode="lines",
                line=dict(color="#333333", width=1.5),
                text=[f"{i+1}: {'Cu' if i % 2 == 0 else 'Ag'}" for i in range(N)] + ["1: Cu"],
                hovertemplate="%{text}<extra></extra>", showlegend=False,
            )

        def matrix_values(H):
            return np.sign(H) * np.log10(1 + abs(H) / matrix_reference)

        def matrix_labels(H):
            return [[f"{H[i, j]:.1f}" if i == j or abs(H[i, j]) > 1e-10 else ""
                     for j in range(N)] for i in range(N)]

        # Native Plotly text keeps labels stable during redraws. The equations
        # above the figure remain marimo-rendered math.
        def annotations(k):
            s = history[k]
            status = "Converged" if s["converged"] else "Updating"
            if k == len(history)-1 and not s["converged"]:
                status = "Iteration limit reached"
            notes = [
                dict(x=x, y=1.04, text=text, showarrow=False, xanchor="center",
                     font=dict(size=16))
                for x, text in [(.15, "Input density <i>n</i><sub>in</sub>"),
                                (.5, "Hamiltonian <i>H</i> (eV)"),
                                (.85, "Output density <i>n</i><sub>out</sub>")]
            ]
            notes += [
                dict(x=.5, y=1.16, text=f"Iteration {k+1} · {status}", showarrow=False,
                     font=dict(size=16), xanchor="center"),
                dict(x=.325, y=.73, text="→", showarrow=False, font=dict(size=24)),
                dict(x=.675, y=.73, text="→", showarrow=False, font=dict(size=24)),
                dict(x=.675, y=.79, text="Solve<br>orbitals ψ",
                     showarrow=False, xanchor="center", yanchor="bottom", font=dict(size=12)),
                # The arrow points back from the output to the next input.
                dict(x=.03, y=.60, ax=-20, ay=0,
                     text="", showarrow=True, arrowhead=3, arrowwidth=2, arrowcolor="#b5473a"),
                dict(x=.5, y=.255, showarrow=False, xanchor="center", yanchor="middle", font=dict(size=13),
                     text=f"Mix back: max |Δn| = {abs(s['delta_density']).max():.3g}"
                          f" · max |ΔHᵢᵢ| = {U.value * abs(s['delta_population']).max():.3g} eV"),
            ]
            return [dict(note, xref="paper", yref="paper") for note in notes]

        figure = make_subplots(
            rows=2, cols=3, specs=[[{}, {}, {}], [{"colspan": 3}, None, None]],
            row_heights=[.72, .28], horizontal_spacing=.05, vertical_spacing=.25,
        )
        first = history[0]
        figure.add_trace(density_trace(first["density"]), row=1, col=1)  # 0
        figure.add_trace(ring_trace(), row=1, col=1)                    # 1
        figure.add_trace(go.Heatmap(
            z=matrix_values(first["H"]), customdata=first["H"],
            x=list(range(1, N+1)), y=list(range(1, N+1)),
            coloraxis="coloraxis2", xgap=1, ygap=1,
            text=matrix_labels(first["H"]), texttemplate="%{text}",
            textfont=dict(size=11),
            hovertemplate="H[%{y}, %{x}] = %{customdata:.4f} eV<extra></extra>",
        ), row=1, col=2)                                                # 2
        figure.add_trace(density_trace(first["density_out"]), row=1, col=3)  # 3
        figure.add_trace(ring_trace(), row=1, col=3)                    # 4
        figure.add_trace(go.Scatter(
            x=[1], y=[density_errors[0]], mode="lines+markers",
            name="Relative density residual", line=dict(color="#b5473a", width=2),
            marker=dict(size=5),
        ), row=2, col=1)                                                # 5

        figure.frames = [
            go.Frame(name=names[k], group=run_key, traces=[0, 2, 3, 5], data=[
                go.Heatmap(z=density_values(s["density"])),
                go.Heatmap(z=matrix_values(s["H"]), customdata=s["H"], text=matrix_labels(s["H"])),
                go.Heatmap(z=density_values(s["density_out"])),
                go.Scatter(x=list(range(1, k+2)), y=density_errors[:k+1]),
            ], layout=go.Layout(annotations=annotations(k)))
            for k, s in enumerate(history)
        ]
        for col, anchor in [(1, "x"), (3, "x3")]:
            figure.update_xaxes(row=1, col=col, range=[-1.4, 1.4],
                                visible=False, fixedrange=True, constrain="domain")
            figure.update_yaxes(row=1, col=col, range=[-1.4, 1.4],
                                visible=False, fixedrange=True, scaleanchor=anchor,
                                scaleratio=1, constrain="domain")
        figure.update_xaxes(row=1, col=2, range=[.5, N+.5], fixedrange=True,
                            tickmode="array", tickvals=list(range(1, N+1)), constrain="domain")
        figure.update_yaxes(row=1, col=2, range=[N+.5, .5], fixedrange=True,
                            tickmode="array", tickvals=list(range(1, N+1)), scaleanchor="x2",
                            scaleratio=1, constrain="domain")
        figure.update_xaxes(row=2, col=1, title="SCF iteration",
                            range=[.5, max(2, len(history))+.5], fixedrange=True)
        figure.update_yaxes(row=2, col=1, title="Relative density residual", type="log",
                            range=[-8, 1], fixedrange=True, tickmode="array",
                            tickvals=[1, 1e-2, 1e-4, 1e-6, 1e-8],
                            ticktext=["1", "10⁻²", "10⁻⁴", "10⁻⁶", "10⁻⁸"])
        # Fixed scales make successive iterations directly comparable.
        figure.update_layout(
            height=700, autosize=True, template="plotly_white",
            margin=dict(l=55, r=25, t=85, b=110), font=dict(family="Arial", size=12),
            annotations=annotations(0), uirevision=run_key, datarevision=run_key,
            coloraxis=dict(
                colorscale="Inferno", cmin=0, cmax=density_limit,
                colorbar=dict(orientation="h", x=.15, xanchor="center", y=.46,
                              yanchor="top", len=.29, thickness=9,
                              tickvals=np.log10(1 + density_ticks / density_reference),
                              ticktext=[f"{v:.2g}" for v in density_ticks], tickangle=0,
                              title=dict(text="Density · log shading", side="bottom")),
            ),
            coloraxis2=dict(
                colorscale="RdBu_r", cmin=-matrix_limit, cmax=matrix_limit,
                colorbar=dict(orientation="h", x=.5, xanchor="center", y=.44,
                              yanchor="top", len=.29, thickness=9,
                              tickvals=matrix_values(matrix_ticks),
                              ticktext=[f"{v:.2g}" for v in matrix_ticks]),
            ),
            showlegend=False,
            shapes=[
                dict(type="circle", xref=xaxis, yref=yaxis,
                     x0=x-atom_radius, x1=x+atom_radius,
                     y0=y-atom_radius, y1=y+atom_radius,
                     fillcolor="#6baed6" if i % 2 == 0 else "#e4e4e4",
                     line=dict(color="#231f20", width=1), layer="above")
                for xaxis, yaxis in [("x", "y"), ("x3", "y3")]
                for i, (x, y) in enumerate(xy)
            ] + [
                dict(type="path", xref="paper", yref="paper",
                     path="M .97,.60 L 1,.60 L 1,.29 L 0,.29 L 0,.60 L .03,.60",
                     line=dict(color="#b5473a", width=2)),
                dict(type="line", xref="x4", yref="y4", x0=.5, x1=len(history)+.5,
                     y0=1e-6, y1=1e-6, line=dict(color="#777777", dash="dot", width=1)),
            ],
            updatemenus=[dict(
                type="buttons", direction="left", x=0, y=-.27,
                xanchor="left", yanchor="top", showactive=False, buttons=[
                    dict(label="Play", method="animate", args=[names, dict(
                        fromcurrent=True, mode="immediate",
                        frame=dict(duration=800, redraw=True), transition=dict(duration=0))]),
                    dict(label="Pause", method="animate", args=[[None], dict(
                        mode="immediate", frame=dict(duration=0, redraw=False),
                        transition=dict(duration=0))]),
                    dict(label="Reset", method="animate", args=[[names[0]], dict(
                        mode="immediate", frame=dict(duration=0, redraw=True),
                        transition=dict(duration=0))]),
                ],
            )],
            sliders=[dict(
                x=.32, len=.68, y=-.25, active=0, currentvalue=dict(prefix="Iteration "),
                steps=[dict(label=str(k+1), method="animate", args=[[names[k]], dict(
                    mode="immediate", frame=dict(duration=0, redraw=True),
                    transition=dict(duration=0))]) for k in range(len(history))],
            )],
        )
        return figure

    scf_figure = scf_animation()
    mo.vstack([
        mo.hstack([U, d_eps, alpha], justify="start", gap=1, wrap=True),
        mo.md(r"$n_{\mathrm{out}}(\mathbf r)=2\sum_{j=1}^{N/2}|\psi_j(\mathbf r)|^2$"
              r" $\qquad \Delta n=\alpha(n_{\mathrm{out}}-n_{\mathrm{in}})$"
              r" $\qquad n_{\mathrm{next}}=n_{\mathrm{in}}+\Delta n$"),
        scf_figure,
    ], gap=.25)
    return (scf_figure,)


if __name__ == "__main__":
    app.run()
