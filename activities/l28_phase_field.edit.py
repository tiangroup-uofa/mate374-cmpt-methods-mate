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
    import io
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    return base64, io, json, mo, np, plt


@app.cell
def _(mo, np):
    # Reduced units: grid spacing, mobility and thermal energy are one.
    # Local mixing free energy: penalty*c*(1-c) + c*log(c) + (1-c)*log(1-c).
    def laplacian(u):
        return (np.roll(u, 1, 0) + np.roll(u, -1, 0)
                + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u)

    def free_energy(c, penalty, kappa):
        local = penalty*c*(1-c) + c*np.log(c) + (1-c)*np.log(1-c)
        gx, gy = np.roll(c, -1, 0)-c, np.roll(c, -1, 1)-c
        return np.sum(local + 0.5*kappa*(gx**2 + gy**2))

    def run(penalty, kappa, dt, max_time=600):
        rng = np.random.default_rng(374)
        c = 0.5 + 0.01*rng.standard_normal((128, 128))
        c += 0.5-c.mean()
        times, energies = [0.0], [free_energy(c, penalty, kappa)]
        snapshots = [c.copy()]
        unstable = False
        total_steps = round(max_time/dt)
        save_every = max(1, round(total_steps/120))
        report_every = max(1, total_steps//100)
        reported_steps = 0
        with mo.status.progress_bar(
            total=total_steps, title="Integrating Cahn–Hilliard equation",
            show_eta=True, remove_on_exit=True,
        ) as progress:
            for step in range(1, total_steps+1):
                mu = penalty*(1-2*c) + np.log(c/(1-c)) - kappa*laplacian(c)
                trial = c + dt*laplacian(mu)
                if not np.all(np.isfinite(trial)) or trial.min() <= 0 or trial.max() >= 1:
                    unstable = True
                    break  # Do not clip: clipping would hide failure and break conservation.
                c = trial
                if step % save_every == 0 or step == total_steps:
                    times.append(step*dt)
                    energies.append(free_energy(c, penalty, kappa))
                    snapshots.append(c.copy())
                if step % report_every == 0 or step == total_steps:
                    progress.update(
                        increment=step-reported_steps,
                        subtitle=f"t* = {step*dt:.1f} / {max_time:g}",
                    )
                    reported_steps = step
        return c, np.array(times), np.array(energies), unstable, np.array(snapshots)

    return (run,)


@app.cell
def _(np):
    def structure_width(snapshots, spacing_nm=1.0):
        """Half the dominant composition wavelength; undefined before separation."""
        size = snapshots.shape[-1]
        freq = np.fft.fftfreq(size)*size
        rings = np.rint(np.hypot(freq[:, None], freq[None, :])).astype(int)
        counts = np.bincount(rings.ravel())
        widths = np.full(len(snapshots), np.nan)
        for index, field in enumerate(snapshots):
            if field.std() < 0.05:
                continue  # Small initial fluctuations do not yet define domains.
            power = np.abs(np.fft.fft2(field-field.mean()))**2
            radial = np.bincount(rings.ravel(), weights=power.ravel())/counts
            peak = 1+np.argmax(radial[1:size//2])
            offset = 0.0
            if 1 < peak < size//2-1:
                left, centre, right = np.log(np.maximum(radial[peak-1:peak+2], 1e-30))
                curvature = left-2*centre+right
                if curvature < 0:
                    offset = np.clip(0.5*(left-right)/curvature, -0.5, 0.5)
            widths[index] = size*spacing_nm/(2*(peak+offset))
        return widths

    return (structure_width,)


@app.cell(hide_code=True)
def _(mo):
    mixing = mo.ui.slider(steps=[1.5, 2.25, 2.5, 3.0], value=2.5,
                          label="Mixing penalty", show_value=True)
    interface = mo.ui.slider(steps=[0.5, 1.0, 1.5], value=1.0,
                            label="Interfacial penalty", show_value=True)
    dt = mo.ui.dropdown(options=["0.01", "0.02", "0.03"], value="0.02", label="Δt")
    max_time = mo.ui.slider(60, 600, step=60, value=600,
                            label="End time t*", show_value=True)
    run_button = mo.ui.run_button(label="Run / restart simulation")
    mo.vstack([
        mo.md("How does the mixing penalty change the pattern? Compare 1.5 with 2.5."),
        mo.hstack([mixing, interface, dt], wrap=True),
        max_time,
        run_button,
        mo.md("Changing a parameter clears the result. Press **Run** to calculate."),
    ])
    return dt, interface, max_time, mixing, run_button


@app.cell(hide_code=True)
def _(dt, interface, max_time, mixing, mo, run, run_button):
    mo.stop(
        not run_button.value and mo.app_meta().mode != "script",
        mo.md("Press **Run / restart simulation**, then **Play**."),
    )
    parameters = (mixing.value, interface.value, float(dt.value), max_time.value)
    result = run(*parameters)
    return parameters, result


@app.cell(hide_code=True)
def _(base64, io, json, mo, np, parameters, plt, result, structure_width):
    _c, _times, _energies, _unstable, _snapshots = result
    _widths = structure_width(_snapshots)
    _seconds_per_unit = (1e-9)**2 / 2.3e-15
    _encoded = base64.b64encode(np.round(_snapshots * 255).astype(np.uint8).tobytes()).decode()

    # Matplotlib supplies both vector plots. Playback only moves their markers.
    with plt.rc_context({"svg.fonttype": "none", "font.family": "Arial", "font.size": 10}):
        _fig, (_energy_ax, _width_ax) = plt.subplots(
            2, 1, figsize=(4.4, 4.4), dpi=72, sharex=True,
        )
        _fig.subplots_adjust(left=0.23, right=0.97, bottom=0.14, top=0.97, hspace=0.22)
        _energy_ax.plot(_times, _energies-_energies[0], color="#231f20")
        _energy_ax.set_ylabel("Free-energy change")
        _width_ax.plot(_times, _widths, color="#231f20", label="Measured width")
        _valid = np.flatnonzero(np.isfinite(_widths))
        if len(_valid):
            _anchor = _valid[-1]
            _reference = _widths[_anchor]*np.sqrt(_times/_times[_anchor])
            _width_ax.plot(_times, _reference, color="#5e5e5e", linestyle="--",
                           label="t*¹/² reference")
            _width_ax.legend(loc="upper left", frameon=False, fontsize=9)
        else:
            _width_ax.text(0.5, 0.5, "No separated structures",
                           transform=_width_ax.transAxes, ha="center")
        _width_ax.set(xlabel="Time t* (reduced units)", ylabel="Structure width (nm)",
                      ylim=(0, None))
        _energy_ax.set_xlim(0, max(_times[-1], 1))
        _fig.canvas.draw()
        # At 72 dpi these coordinates match the SVG viewBox, in points.
        _energy_points = _energy_ax.transData.transform(
            np.column_stack([_times, _energies-_energies[0]]))
        _width_points = _width_ax.transData.transform(np.column_stack([_times, _widths]))
        _height = _fig.get_figheight()*72
        _energy_points[:, 1] = _height-_energy_points[:, 1]
        _width_points[:, 1] = _height-_width_points[:, 1]
        _buffer = io.StringIO()
        _fig.savefig(_buffer, format="svg")
    plt.close(_fig)
    _svg = _buffer.getvalue()
    _svg = _svg[_svg.index("<svg"):].replace("<svg ", '<svg id="diagnostics" ', 1)
    _width_coordinates = [
        point.tolist() if np.all(np.isfinite(point)) else None for point in _width_points
    ]

    _html = """<!doctype html><html><head><style>
    body {margin:0;font:14px Arial;color:#231f20}
    .visuals {display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:start}
    .field {position:relative;aspect-ratio:1}
    canvas {width:100%;height:100%;image-rendering:pixelated;display:block}
    .scale {position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
    .plots {aspect-ratio:1}
    .plots>svg {width:100%;height:100%;display:block}
    .controls {display:flex;gap:8px;align-items:center;margin:8px 0}
    input {flex:1;max-width:500px}
    @media(max-width:560px) {.visuals {grid-template-columns:1fr}}
    </style></head><body>
    <div class="visuals">
      <div class="field">
        <canvas id="field" width="128" height="128" aria-label="Ag composition field"></canvas>
        <svg class="scale" viewBox="0 0 128 128" role="img" aria-label="20 nanometre scale bar">
          <rect x="4" y="108" width="34" height="16" fill="white" fill-opacity="0.9"/>
          <text x="7" y="115.5" fill="#231f20" font-family="Arial" font-size="5.3">20 nm</text>
          <path id="scale-bar" d="M 7,120 H 27" fill="none" stroke="#231f20" stroke-width="1"/>
        </svg>
      </div>
      <div class="plots">__PLOTS__</div>
    </div>
    <div class="controls"><button id="play">Play</button>
    <input id="frame" type="range" min="0" max="__LAST__" value="0" aria-label="Simulation frame"></div>
    <div id="time"></div><p>Silver → Ag; blue → Cu.</p>
    <script>
    const frames=Uint8Array.from(atob("__DATA__"), c=>c.charCodeAt(0));
    const times=__TIMES__, means=__MEANS__, secondsPerUnit=__SECONDS_PER_UNIT__;
    const energyPoints=__ENERGY_POINTS__, widthPoints=__WIDTH_POINTS__;
    const canvas=document.getElementById("field"), ctx=canvas.getContext("2d");
    const slider=document.getElementById("frame"), button=document.getElementById("play");
    const image=ctx.createImageData(128,128), svg=document.getElementById("diagnostics");
    function marker(id) {
      const dot=document.createElementNS("http://www.w3.org/2000/svg","circle");
      dot.id=id;dot.setAttribute("r","3.5");dot.setAttribute("fill","#b5473a");
      dot.setAttribute("stroke","white");dot.setAttribute("stroke-width","0.8");
      svg.appendChild(dot);return dot;
    }
    const energyDot=marker("energy-current"), widthDot=marker("width-current");
    function move(dot,point) {
      dot.style.display=point?"":"none";
      if(point) {dot.setAttribute("cx",point[0]);dot.setAttribute("cy",point[1]);}
    }
    let index=0, playing=false, last=0;
    function draw() {
      for(let i=0;i<128*128;i++) {
        const c=frames[index*128*128+i]/255, j=4*i;
        image.data[j]=Math.round(31+177*c);
        image.data[j+1]=Math.round(119+91*c);
        image.data[j+2]=Math.round(180+34*c);
        image.data[j+3]=255;
      }
      ctx.putImageData(image,0,0);
      move(energyDot,energyPoints[index]);move(widthDot,widthPoints[index]);
      slider.value=index;
      document.getElementById("time").textContent=
        "t* = "+times[index].toFixed(2)+" ≈ "+(1000*secondsPerUnit*times[index]).toFixed(2)+
        " ms (illustrative) · mean Ag fraction = "+means[index].toFixed(5);
    }
    slider.oninput=()=>{index=+slider.value;playing=false;button.textContent="Play";draw();};
    button.onclick=()=>{playing=!playing;button.textContent=playing?"Pause":"Play";};
    function animate(now) {
      if(playing && now-last>100) {index=(index+1)%times.length;draw();last=now;}
      requestAnimationFrame(animate);
    }
    draw();requestAnimationFrame(animate);
    </script></body></html>"""
    _html = (_html.replace("__PLOTS__", _svg)
             .replace("__LAST__", str(len(_times)-1))
             .replace("__DATA__", _encoded)
             .replace("__TIMES__", json.dumps(_times.tolist()))
             .replace("__MEANS__", json.dumps(_snapshots.mean(axis=(1, 2)).tolist()))
             .replace("__SECONDS_PER_UNIT__", str(_seconds_per_unit))
             .replace("__ENERGY_POINTS__", json.dumps(_energy_points.tolist()))
             .replace("__WIDTH_POINTS__", json.dumps(_width_coordinates, allow_nan=False)))
    _animation = mo.iframe(_html, height="620px")
    _status = ("Unstable: stopped before composition left (0, 1)." if _unstable
               else "Free energy decreased at every saved step." if np.all(np.diff(_energies) <= 1e-6)
               else "Free energy increased: reduce Δt.")
    mo.vstack([
        mo.md(f"**Displayed run:** mixing {parameters[0]:g}, "
              f"interfacial penalty {parameters[1]:g}, Δt = {parameters[2]:g}, "
              f"end time {parameters[3]:g}."),
        mo.md("128 × 128 nm periodic field · 1 nm grid spacing · forward Euler"),
        _animation,
        mo.md(f"Mean Ag fraction: **{_c.mean():.5f}**. {_status}"),
        mo.md("The dots follow the displayed frame. Structure width estimates the "
              "main Ag/Cu features. The dashed t*¹/² reference is scaled to the final width."),
        mo.md("**Illustrative clock:** Δx = 1 nm and M kBT = 2.3 × 10⁻¹⁵ m²/s "
              "give 0.435 ms per reduced time unit; t* = 600 is about 261 ms. "
              "This borrows the MC tracer diffusion scale at 1000 K."),
        mo.md("**Free energy:** regular solution, the uncorrelated mean-field "
              "approximation to the unlike-bond lattice model."),
    ])
    return


if __name__ == "__main__":
    app.run()
