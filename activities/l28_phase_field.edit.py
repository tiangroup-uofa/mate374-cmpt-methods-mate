# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.24.0", "numpy>=2.0", "matplotlib>=3.9"]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import base64
    import json
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    return base64, json, mo, np, plt


@app.cell
def _(np):
    # Reduced units: grid spacing, mobility and thermal energy are one.
    # Local mixing free energy: penalty*c*(1-c) + c*log(c) + (1-c)*log(1-c).
    def laplacian(u):
        return (np.roll(u, 1, 0) + np.roll(u, -1, 0)
                + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u)

    def free_energy(c, penalty, kappa):
        local = penalty*c*(1-c) + c*np.log(c) + (1-c)*np.log(1-c)
        gx, gy = np.roll(c, -1, 0)-c, np.roll(c, -1, 1)-c
        return np.sum(local + 0.5*kappa*(gx**2 + gy**2))

    def run(penalty, kappa, dt):
        rng = np.random.default_rng(374)
        c = 0.5 + 0.01*rng.standard_normal((128, 128))
        c += 0.5-c.mean()
        times, energies = [0.0], [free_energy(c, penalty, kappa)]
        snapshots = [c.copy()]
        unstable = False
        for step in range(1, round(60/dt)+1):
            mu = penalty*(1-2*c) + np.log(c/(1-c)) - kappa*laplacian(c)
            trial = c + dt*laplacian(mu)
            if not np.all(np.isfinite(trial)) or trial.min() <= 0 or trial.max() >= 1:
                unstable = True
                break  # Do not clip: clipping would hide failure and break conservation.
            c = trial
            if step % max(1, round(0.5/dt)) == 0:
                times.append(step*dt)
                energies.append(free_energy(c, penalty, kappa))
                snapshots.append(c.copy())
        return c, np.array(times), np.array(energies), unstable, np.array(snapshots)

    return (run,)


@app.cell(hide_code=True)
def _(mo):
    mixing = mo.ui.slider(steps=[1.5, 2.25, 2.5, 3.0], value=2.5,
                          label="Mixing penalty", show_value=True)
    interface = mo.ui.slider(steps=[0.5, 1.0, 1.5], value=1.0,
                            label="Interfacial penalty", show_value=True)
    dt = mo.ui.dropdown(options=["0.01", "0.02", "0.03"], value="0.02", label="Δt")
    return dt, interface, mixing


@app.cell(hide_code=True)
def _(base64, dt, interface, json, mixing, mo, np, plt, run):
    _c, _times, _energies, _unstable, _snapshots = run(mixing.value, interface.value, float(dt.value))
    _encoded = base64.b64encode(np.round(_snapshots * 255).astype(np.uint8).tobytes()).decode()
    _html = """<!doctype html><html><head><style>
    body {margin:0;font:14px Arial;color:#231f20}
    canvas {width:100%;max-width:384px;image-rendering:pixelated;display:block}
    .controls {display:flex;gap:8px;align-items:center;margin:8px 0}
    input {flex:1;max-width:270px}
    </style></head><body>
    <canvas id="field" width="128" height="128" aria-label="Ag composition field"></canvas>
    <div class="controls"><button id="play">Pause</button>
    <input id="frame" type="range" min="0" max="__LAST__" value="0" aria-label="Simulation frame"></div>
    <div id="time"></div><p>Silver → Ag; blue → Cu.</p>
    <script>
    const frames=Uint8Array.from(atob("__DATA__"), c=>c.charCodeAt(0));
    const times=__TIMES__, means=__MEANS__;
    const canvas=document.getElementById("field"), ctx=canvas.getContext("2d");
    const slider=document.getElementById("frame"), button=document.getElementById("play");
    const image=ctx.createImageData(128,128);
    let index=0, playing=true, last=0;
    function draw() {
      for(let i=0;i<128*128;i++) {
        const c=frames[index*128*128+i]/255, j=4*i;
        image.data[j]=Math.round(31+177*c);
        image.data[j+1]=Math.round(119+91*c);
        image.data[j+2]=Math.round(180+34*c);
        image.data[j+3]=255;
      }
      ctx.putImageData(image,0,0);
      slider.value=index;
      document.getElementById("time").textContent=
        "t = "+times[index].toFixed(2)+" (reduced units) · mean Ag fraction = "+means[index].toFixed(5);
    }
    slider.oninput=()=>{index=+slider.value;playing=false;button.textContent="Play";draw();};
    button.onclick=()=>{playing=!playing;button.textContent=playing?"Pause":"Play";};
    function animate(now) {
      if(playing && now-last>100) {index=(index+1)%times.length;draw();last=now;}
      requestAnimationFrame(animate);
    }
    draw();requestAnimationFrame(animate);
    </script></body></html>"""
    _html = (_html.replace("__LAST__", str(len(_times)-1))
             .replace("__DATA__", _encoded)
             .replace("__TIMES__", json.dumps(_times.tolist()))
             .replace("__MEANS__", json.dumps(_snapshots.mean(axis=(1, 2)).tolist())))
    _animation = mo.iframe(_html, height="475px")
    _fig, _energy_ax = plt.subplots(figsize=(4, 3.6), layout="constrained")
    _energy_ax.plot(_times, _energies-_energies[0], color="#231f20")
    _energy_ax.set(xlabel="Time (reduced units)", ylabel="Free-energy change")
    _status = ("Unstable: stopped before composition left (0, 1)." if _unstable
               else "Free energy decreased at every saved step." if np.all(np.diff(_energies) <= 1e-6)
               else "Free energy increased: reduce Δt.")
    plt.close(_fig)
    mo.vstack([
        mo.md("How does the mixing penalty change the pattern? Compare 1.5 with 2.5."),
        mo.hstack([mixing, interface, dt], wrap=True),
        mo.md("Periodic grid · finite differences · forward Euler · reduced units"),
        mo.hstack([_animation, _fig], widths=[1, 1], align="start"),
        mo.md(f"Mean Ag fraction: **{_c.mean():.5f}**. {_status}"),
    ])
    return


if __name__ == "__main__":
    app.run()
