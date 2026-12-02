"""L27: plot the mean-squared displacement of Cu–Ag from the saved LAMMPS log.

    uv run python scripts/l27_md_msd.py [data/l27/run1000.log]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(log):
    rows, on = [], False
    for line in Path(log).read_text().splitlines():
        parts = line.split()
        if parts[:2] == ["Step", "Time"] and "c_msd[4]" in parts:
            on = True
            continue
        if on and len(parts) == 7:
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                on = False
        else:
            on = False
    return np.array(rows)


def main(log):
    d = read(log)
    t_ns, msd = d[:, 1] / 1000, d[:, 6]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.plot(t_ns, msd, color="#1f4e79")
    ax.axhline(6.6, color="#b5473a", ls="--")
    ax.text(0.02, 6.85, "Hopping to a neighbouring site", color="#b5473a")
    ax.text(0.85, 0.55, "During the MD run", color="#1f4e79")
    ax.set(xlim=(0, t_ns.max()), ylim=(0, 8), xlabel="Time (ns)",
           ylabel="Mean-squared displacement (Å²)", title="Cu–20 at% Ag at 1000 K")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "L27-md-msd.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/l27/run1000.log")
