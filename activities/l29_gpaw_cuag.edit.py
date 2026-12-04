# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "ase==3.30.0",
#     "gpaw==26.11.0",
#     "matplotlib==3.11.2",
#     "numpy==2.4.6",
# ]
# ///

import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    # Setup: GPAW must be compiled with MPI and libxc.
    # molab may preinstall a GPAW wheel without MPI, so this cell checks `gpaw info`
    # and rebuilds GPAW from source (about 2 min) when MPI is missing.
    import json
    import os
    import shutil
    import subprocess
    import sys
    import warnings
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    N_CORES = 4  # molab session: 4 CPU cores
    gpaw_bin = Path(sys.executable).parent / "gpaw"  # `gpaw python` starts GPAW under MPI
    mpi_env = {**os.environ, "OMP_NUM_THREADS": "1", "PMIX_MCA_gds": "hash"}


    def gpaw_has_mpi():
        if not gpaw_bin.exists() or shutil.which("mpiexec") is None:
            return False
        info = subprocess.run([str(gpaw_bin), "info"], capture_output=True, text=True).stdout
        return any(l.split()[-1:] == ["yes"] for l in info.splitlines() if "MPI enabled" in l)


    if not gpaw_has_mpi():
        with mo.status.spinner(title="Installing MPI and building GPAW (about 2 min)…"):
            subprocess.run(["apt-get", "update", "-qq"], check=True)
            subprocess.run(
                ["apt-get", "install", "-y", "-qq", "libxc-dev", "libopenblas-dev",
                 "libfftw3-dev", "libopenmpi-dev", "openmpi-bin"],
                check=True,
            )
            # remove any preinstalled GPAW, then compile it against MPI and libxc;
            # keep the kernel's NumPy version, which GPAW compiles against
            subprocess.run(["uv", "pip", "uninstall", "--python", sys.executable, "gpaw"])
            subprocess.run(
                ["uv", "pip", "install", "--python", sys.executable, "--no-cache",
                 "--no-binary", "gpaw", "ase", "gpaw", f"numpy=={np.__version__}"],
                check=True, env={**os.environ, "MPICC": "mpicc"},
            )
        assert gpaw_has_mpi(), "GPAW was built without MPI; check the output above"

    import ase.io
    from ase.build import bulk
    from gpaw import GPAW

    return (
        GPAW,
        N_CORES,
        ase,
        bulk,
        gpaw_bin,
        json,
        mo,
        mpi_env,
        np,
        plt,
        subprocess,
        warnings,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Cu–Ag mixing enthalpy from first principles with GPAW

    In this notebook, we use a simple demo to show how a density functional theory (DFT) calculation can be done with the open-source package [GPAW](https://gpaw.readthedocs.io/), and use it to compute the mixing enthalpy $\Delta H_{\text{mix}}$ of Cu–Ag.
    The demo has three steps:

    1. **Build and visualize** pure Cu, pure Ag, and a layered Cu–Ag cell with ASE.
    2. **Run** GPAW on 4 cores in the background, and watch the self-consistent loop converge.
    3. **Analyse** the result: mixing enthalpy, density of states, and electron density.

    The setup cell at the top installs GPAW the first time the notebook opens, which takes a few minutes.
    The calculation itself takes about one minute.
    """)
    return


@app.cell(hide_code=True)
def _(gpaw_bin, mo, subprocess):
    _info = subprocess.run([str(gpaw_bin), "info"], capture_output=True, text=True).stdout
    _keep = ("python-", "gpaw-", "ase-", "numpy-", "libxc", "MPI enabled", "PAW-datasets")
    mo.vstack([
        mo.md(r"""
    `gpaw info` reports how GPAW was installed:

    - **Versions** of Python, GPAW, ASE, and NumPy.
    - **libxc:** the library of exchange–correlation functionals, which provides PBE.
    - **MPI enabled:** GPAW can split one calculation over several cores.
    - **PAW-datasets:** the precomputed atomic data (setups) for each element.
    """),
        mo.plain_text("\n".join(l for l in _info.splitlines() if l.lstrip("| ").startswith(_keep))),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1: build and visualize the cells with ASE

    In this demo, we use the [Atomic Simulation Environment (ASE)](https://ase-lib.org/), a popular Python library, to build the structures.
    Once the lattice, the atomic coordinates, and the elements are known, creating a structure in ASE is straightforward.
    For example, `bulk("Cu", "fcc", a=3.644, cubic=True)` returns the four-atom fcc cube of Cu.
    We build three such cubes:

    - **Cu:** pure copper.
    - **Ag:** pure silver.
    - **CuAg:** a sandwich of alternating Cu and Ag layers.

    `ase.io.write` draws each structure as a 2 × 2 × 2 block of cells, with the outline of one cell, and saves the cell as an `.xyz` file for GPAW.
    Cu is drawn in orange and Ag in light grey.
    """)
    return


@app.cell(hide_code=True)
def _(bulk):
    lattice_constant = {"Cu": 3.644, "Ag": 4.146, "CuAg": 3.918}  # Å, PBE minima from L29

    def build_cell(label):
        atoms = bulk("Cu", "fcc", a=lattice_constant[label], cubic=True)
        if label == "Ag":
            atoms.set_chemical_symbols(["Ag"] * 4)
        elif label == "CuAg":  # replace the middle layer (z = a/2) by Ag
            z = atoms.get_scaled_positions()[:, 2]
            atoms.set_chemical_symbols(["Ag" if abs(zi - 0.5) < 1e-6 else "Cu" for zi in z])
        return atoms

    structures = {label: build_cell(label) for label in lattice_constant}
    return lattice_constant, structures


@app.cell(hide_code=True)
def _(ase, lattice_constant, mo, structures):
    run_dir = mo.notebook_dir() / "cuag_gpaw"
    run_dir.mkdir(exist_ok=True)

    for _label, _atoms in structures.items():
        _block = _atoms.repeat((2, 2, 2))
        _block.cell = _atoms.cell  # outline only the first cell
        ase.io.write(run_dir / f"{_label}.png", _block, rotation="-75x,25y,0z",
                     show_unit_cell=2, scale=40)
        ase.io.write(run_dir / f"{_label}.xyz", _atoms)  # input for GPAW

    mo.hstack(
        [mo.vstack([mo.md(f"**{_label}**, a = {lattice_constant[_label]} Å"),
                    mo.image(run_dir / f"{_label}.png", width=230)], align="center")
         for _label in structures],
        justify="space-around",
    )
    return (run_dir,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2: run GPAW

    In ASE, a calculation is done by attaching a *calculator* to an `Atoms` object.
    Getting the energy is then a single call, `atoms.get_potential_energy()`:
    """)
    return


@app.cell(hide_code=True)
def _(mo, structures):
    labels = list(structures)

    gpaw_core = """\
    atoms = read(f"{label}.xyz")
    atoms.calc = GPAW(mode=PW(450), xc="PBE", kpts=(10, 10, 10),
                      occupations=FermiDirac(0.1), txt=f"{label}.txt")
    energy = atoms.get_potential_energy()  # eV per cell"""

    # the same three lines, looped over the cells and saved for the analysis
    gpaw_script = f"""\
    import json
    from ase.io import read
    from gpaw import GPAW, PW, FermiDirac
    from gpaw.mpi import world

    energies = {{}}
    for label in {labels!r}:
    {"".join("    " + line + chr(10) for line in gpaw_core.splitlines())}\
        atoms.calc.write(f"{{label}}.gpw")  # converged state, for the analysis
        energies[label] = energy
    if world.rank == 0:
        with open("energies.json", "w") as f:
            json.dump(energies, f, indent=1)
    """

    mo.vstack([
        mo.md(f"```python\n{gpaw_core.replace('f\"{label}', '\"CuAg')}\n```"),
        mo.accordion({
            "Complete script `run_gpaw.py`: the three lines in a loop over Cu, Ag, and CuAg":
                mo.md(f"```python\n{gpaw_script}```")
        }),
    ])
    return gpaw_script, labels


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The calculator settings are:

    - **Exchange–correlation:** PBE.
    - **Basis:** plane waves up to 450 eV, `PW(450)`.
    - **k-points:** a 10 × 10 × 10 grid.
    - **Occupations:** Fermi–Dirac smearing of 0.1 eV, which helps metals converge.

    This is why DFT is called a *first-principles* method: once these settings are chosen, all we do is let the self-consistent loop run and check that it converges.
    **No parameters are fitted to the system.**

    **Run** starts the calculation on 4 cores in the background.
    Each line of a GPAW log records one SCF iteration: the total energy, and the change in the electron density since the previous iteration, as $\log_{10}$.
    The plot reads the logs every second, and the loop of L29 stops when the density no longer changes.
    """)
    return


@app.cell(hide_code=True)
def _(N_CORES, mo, np):
    get_finished, set_finished = mo.state(False)
    get_job, set_job = mo.state(None)
    run_button = mo.ui.run_button(label=f"Run GPAW on {N_CORES} cores")
    refresh = mo.ui.refresh(options=["1s", "3s"], default_interval="1s")

    def read_scf_log(path):
        """Iteration, energy (eV), and log10 density change from a GPAW log."""
        rows = []
        if path.exists():
            for line in path.read_text().splitlines():
                if line.startswith("|iter:"):
                    cols = [c.strip().rstrip("c") for c in line.split("|")]
                    rows.append((int(cols[1].split()[-1]), float(cols[3]),
                                 float(cols[5]) if cols[5] else np.nan))
        return np.array(rows).reshape(-1, 3)

    return (
        get_finished,
        get_job,
        read_scf_log,
        refresh,
        run_button,
        set_finished,
        set_job,
    )


@app.cell(hide_code=True)
def _(
    N_CORES,
    gpaw_bin,
    gpaw_script,
    mpi_env,
    run_button,
    run_dir,
    set_finished,
    set_job,
    subprocess,
):
    if run_button.value:
        for _old in [*run_dir.glob("*.txt"), *run_dir.glob("*.gpw"), run_dir / "energies.json"]:
            _old.unlink(missing_ok=True)
        (run_dir / "run_gpaw.py").write_text(gpaw_script)
        set_finished(False)
        set_job(subprocess.Popen(
            ["mpiexec", "--allow-run-as-root", "-n", str(N_CORES),
             str(gpaw_bin), "python", "run_gpaw.py"],
            cwd=run_dir, env=mpi_env,
            stdout=open(run_dir / "mpi.log", "w"), stderr=subprocess.STDOUT,
        ))
    return


@app.cell(hide_code=True)
def _(
    N_CORES,
    get_finished,
    get_job,
    labels,
    mo,
    plt,
    read_scf_log,
    refresh,
    run_button,
    run_dir,
    set_finished,
):
    refresh.value
    gpaw_job = get_job()

    _fig, (_ax_e, _ax_n) = plt.subplots(1, 2, figsize=(9, 3.4))
    if gpaw_job is not None:
        for _label in labels:
            _scf = read_scf_log(run_dir / f"{_label}.txt")
            if len(_scf):
                _ax_e.plot(_scf[:, 0], _scf[:, 1] / 4, "o-", ms=3, label=_label)
                _ax_n.plot(_scf[:, 0], _scf[:, 2], "o-", ms=3, label=_label)
    _ax_e.set(xlabel="SCF iteration", ylabel="energy (eV/atom)", xlim=(0.5, 15.5), ylim=(-4.7, -2.7))
    _ax_n.set(xlabel="SCF iteration", ylabel=r"$\log_{10}$ density change", xlim=(0.5, 15.5), ylim=(-7.5, 0))
    if _ax_n.get_lines():
        _ax_n.legend()
    _fig.tight_layout()

    _status = None if gpaw_job is None else gpaw_job.poll()
    _log = None
    if gpaw_job is None:
        _msg = "Press **Run** to start the calculation."
    elif _status is None:
        _msg = f"**Running** on {N_CORES} cores…"
    elif _status == 0 and (run_dir / "energies.json").exists():
        _msg = "**Finished.** The results appear in Step 3."
        if not get_finished():
            set_finished(True)
    else:
        _msg = f"**GPAW stopped with exit code {_status}.**"
        _log = mo.plain_text((run_dir / "mpi.log").read_text()[-3000:])

    mo.vstack([
        mo.hstack([run_button, refresh, mo.md(_msg)], justify="start", align="center", gap=1.5),
        _fig,
        *([_log] if _log is not None else []),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3: analyse the result

    ### Mixing enthalpy

    GPAW returns the total energy $E$ of each four-atom cell.
    Dividing by four gives the energy per atom, and the mixing enthalpy compares CuAg with the average of the pure metals at $x_{\mathrm{Ag}}=\tfrac12$:

    $$
    \Delta H_{\text{mix}} = \frac{E_{\mathrm{CuAg}}}{4} - \left[\tfrac12\,\frac{E_{\mathrm{Cu}}}{4} + \tfrac12\,\frac{E_{\mathrm{Ag}}}{4}\right].
    $$
    """)
    return


@app.cell(hide_code=True)
def _(get_finished, json, mo, run_dir):
    mo.stop(not get_finished(), mo.md("Results appear here when the calculation has finished."))

    energies = json.loads((run_dir / "energies.json").read_text())
    e_atom = {label: e / 4 for label, e in energies.items()}
    dH_mix = 1000 * (e_atom["CuAg"] - 0.5 * (e_atom["Cu"] + e_atom["Ag"]))  # meV/atom
    omega = dH_mix / 1000 / (0.5 * 0.5)  # eV, from ΔH = Ω x(1-x)

    mo.md(
        f"""
    | cell | E (eV/cell) | E (eV/atom) |
    |---|---|---|
    """
        + "\n".join(f"| {k} | {energies[k]:.4f} | {e_atom[k]:.4f} |" for k in ("Cu", "Ag", "CuAg"))
        + f"""

    - $\\Delta H_{{\\text{{mix}}}}$ = **{dH_mix:+.1f} meV/atom**, compared with +94.9 meV/atom in L29.
    - The regular-solution parameter is $\\Omega = \\Delta H_{{\\text{{mix}}}}/[x(1-x)]$ = **{omega:.2f} eV**.

    A positive value means that each Cu–Ag bond costs energy, so Cu and Ag prefer to separate, as in the Monte Carlo and phase-field models of L28.
    Absolute DFT energies depend on the PAW reference atoms, so only energy differences carry physical meaning.
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Density of states

    The density of states (DOS) counts the electron levels at each energy, the crystal version of the ring levels in L29.
    Energies are measured from the Fermi level $E_F$, so levels below zero are filled.
    The shaded areas show the part of the DOS that GPAW assigns to the d orbitals of each element, the 3d levels of Cu and the 4d levels of Ag.
    """)
    return


@app.cell(hide_code=True)
def _(GPAW, get_finished, labels, mo, np, plt, run_dir, warnings):
    mo.stop(not get_finished())

    calcs = {_label: GPAW(run_dir / f"{_label}.gpw", txt=None) for _label in labels}
    colors = {"Cu": "tab:orange", "Ag": "tab:gray"}
    _E = np.linspace(-8, 3, 1101)  # E - E_F (eV)

    _fig, _axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, sharey=True)
    for _ax, _label in zip(_axes, ("Cu", "Ag", "CuAg")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _dos = calcs[_label].dos()  # energies relative to E_F
        _symbols = calcs[_label].get_atoms().get_chemical_symbols()
        _ax.plot(_E, _dos.raw_dos(_E, width=0.15) / 4, color="k", lw=1, label="total")
        for _el in dict.fromkeys(_symbols):
            _d = sum(_dos.raw_pdos(_E, a=_i, l=2, width=0.15)
                     for _i, _s in enumerate(_symbols) if _s == _el) / 4
            _ax.fill_between(_E, _d, color=colors[_el], alpha=0.45, lw=0)
            _peak = _E[_d.argmax()]
            _shell = "3d" if _el == "Cu" else "4d"
            _ax.annotate(f"{_el} {_shell}", xy=(_peak, _d.max()), xytext=(_peak, _d.max() + 0.6),
                         ha="center", fontsize=10, weight="bold", color=colors[_el],
                         arrowprops=dict(arrowstyle="-", color=colors[_el], lw=1))
        _ax.axvline(0, color="k", ls="--", lw=0.8)
        _ax.text(0.98, 0.85, _label, transform=_ax.transAxes, ha="right", fontsize=12, weight="bold")
        _ax.set_ylabel("states/eV/atom")
    _axes[0].text(0.1, 4.6, "$E_F$", fontsize=10)
    _axes[0].annotate("s band", xy=(1.0, 0.3), xytext=(1.0, 1.4), ha="center", fontsize=10,
                      arrowprops=dict(arrowstyle="-", color="k", lw=0.8))
    _axes[-1].set_xlabel(r"$E - E_F$ (eV)")
    _axes[0].set(xlim=(-8, 3), ylim=(0, 5.5))
    _fig.tight_layout()
    _fig
    return (calcs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    How to read the plot:

    - **Tall shaded peaks below $E_F$:** the narrow, filled d bands. The Ag 4d band lies about 2 eV deeper than the Cu 3d band.
    - **CuAg:** the Cu 3d and Ag 4d peaks stay at separate energies, close to where they sit in the pure metals, so the d electrons of Cu and Ag mix only weakly. Each band is also narrower than in the pure metal, because each atom has fewer neighbours of its own kind.
    - **Low, flat part around $E_F$:** the shared s electrons, which conduct the current in all three metals.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Electron density

    GPAW stores the smooth valence (pseudo) electron density $\tilde n(\mathbf r)$ on a real-space grid.
    The map shows the plane $x=0$ of the CuAg cell, which passes through Cu at $(0,0,0)$ and Ag at $(0,\tfrac12,\tfrac12)$, repeated twice in each direction.

    GPAW 26 adds Gaussian *compensation charges* at each nucleus to `get_pseudo_density()`. These help with the electrostatics, but they hide the shape of the orbitals, so we ask for the density without them.
    """)
    return


@app.cell(hide_code=True)
def _(calcs, get_finished, mo, np, plt):
    mo.stop(not get_finished())

    _density = calcs["CuAg"].dft.densities().pseudo_densities(add_compensation_charges=False)
    _n = _density.gather(broadcast=True).data.sum(0)  # electrons/Å³, shape (Nx, Ny, Nz)
    _a = calcs["CuAg"].get_atoms().cell.lengths()[0]
    _plane = np.tile(_n[0].T, (2, 2))  # plane x = 0, (y, z) → rows z, columns y, repeated 2 × 2

    _fig, _ax = plt.subplots(figsize=(4.8, 4.2))
    _im = _ax.imshow(_plane, origin="lower", extent=(0, 2 * _a, 0, 2 * _a), cmap="magma",
                     vmax=np.percentile(_plane, 99))
    _sites = {"Cu": [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (2, 2)],
              "Ag": [(0.5, 0.5), (1.5, 0.5), (0.5, 1.5), (1.5, 1.5)]}
    for _s, _pts in _sites.items():
        for _y, _z in np.array(_pts) * _a:
            _ax.text(_y, _z, _s, color="white", ha="center", va="center", fontsize=9,
                     weight="bold", clip_on=True)
    _ax.set(xlabel="y (Å)", ylabel="z (Å)", xlim=(0, 2 * _a), ylim=(0, 2 * _a),
            title="valence electron density, CuAg (L1$_0$)")
    _fig.colorbar(_im, ax=_ax, label="electrons per Å$^3$")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    How to read the map:

    - **Bright rings around each atom:** the d electrons. Ag has the larger and brighter ring, because its 4d orbitals extend further than the Cu 3d orbitals.
    - **Dark centre of each ring:** inside the PAW sphere, the pseudo-density is smooth and small. GPAW adds the sharp core-region density back through atom-centred corrections.
    - **Low, fairly uniform density between the atoms (about 0.1–0.3 electrons/Å³):** the shared s electrons of the metal.
    """)
    return


if __name__ == "__main__":
    app.run()
