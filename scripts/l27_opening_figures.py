"""Build the Cu–Ag image tiles and the annotated phase diagram for L27."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ASSETS = Path(__file__).resolve().parents[1] / "assets"
CU_RICH = "#006b74"
AG_RICH = "#964a0d"
TIE = "#68438f"


def image_tiles():
    sem = Image.open(ASSETS / "L27-cuag-eutectic-sem.jpg").convert("RGB")
    wire = Image.open(ASSETS / "L27-cuag-wire.png").convert("RGB")
    # Keep the original panel letters and scale bars in the three SEM crops.
    crops = [(8, 8, 393, 266), (406, 8, 790, 266), (204, 288, 591, 547)]
    tiles = [sem.crop(box) for box in crops] + [wire]
    w, h, gap = 392, 268, 12
    mosaic = Image.new("RGB", (2 * w + gap, 2 * h + gap), "white")
    for i, tile in enumerate(tiles):
        tile = ImageOps.contain(tile, (w, h), Image.Resampling.LANCZOS)
        x = (i % 2) * (w + gap) + (w - tile.width) // 2
        y = (i // 2) * (h + gap) + (h - tile.height) // 2
        mosaic.paste(tile, (x, y))
    mosaic.save(ASSETS / "L27-cuag-sem-and-wire.png", dpi=(300, 300))


def phase_and_gibbs():
    """Use the original NIST diagram; all annotations and Gibbs curves are vector."""
    from base64 import b64encode
    from l27_l28_figures import BLUE, GREY, INK, layer, line, rect, svg, text, write, export_png

    a, b = 5.5, 93.6  # approximate solvus intersections at 727 °C, mass % Ag
    alloy = 100 * .2 * 107.8682 / (.8 * 63.546 + .2 * 107.8682)
    accent = "#68438f"

    def mark(x, y, kind, fill):
        if kind == "circle":
            return f'<circle cx="{x}" cy="{y}" r="1.3" fill="{fill}" stroke="white" stroke-width=".25"/>'
        if kind == "square":
            return rect(x-1.3, y-1.3, 2.6, 2.6, fill, "white", .25)
        return f'<path d="M{x},{y-1.55}l1.55,1.55 -1.55,1.55 -1.55,-1.55Z" fill="{fill}" stroke="{accent}" stroke-width=".4"/>'

    jpg = b64encode((ASSETS / "L27-ag-cu-phase-diagram.jpg").read_bytes()).decode()
    scale = .095
    phase = [text(3, 6, "(a)  Cu–Ag phase diagram", weight="bold"),
             f'<image xmlns:xlink="http://www.w3.org/1999/xlink" x="1" y="11" width="{882*scale}" height="{831*scale}" xlink:href="data:image/jpeg;base64,{jpg}"/>']
    def xp(c):
        return 1 + scale*(135.2 + (853.6-135.2)*c/100)
    y = 11 + scale*(738.7 - (738.7-19.5)*727/1200)
    phase += [line([(xp(a),y),(xp(b),y)],accent,.7),
              rect(33,y+2.8,32,4.9,"white","none"),
              text(49,y+6.9,"727 °C (1000 K)",3.75,"middle",accent)]
    for c, kind, color in [(a,"circle",BLUE),(alloy,"diamond",accent),(b,"square",INK)]:
        phase.append(mark(xp(c), y, kind, color))

    def X(c):
        return 101 + .81*c
    def tangent(c):
        return 76 - .20*c
    def Y(c, end):
        return tangent(c) - .019*(c-end)**2

    g = [text(94,6,"(b)  Gibbs energy at 727 °C",weight="bold"),
         text(94,13,"Gibbs energy per unit mass",size=3.6),
         line([(101,18),(101,80),(182,80)],INK,.4)]
    for c in range(0,101,20):
        g += [line([(X(c),80),(X(c),81)],INK,.3),text(X(c),85,str(c),3.4,"middle")]
    g.append(text(141.5,91,"Ag content (mass %)",anchor="middle"))
    for end,lo,hi,color in [(a,0,55,BLUE),(b,46,100,INK)]:
        g.append(line([(X(c),Y(c,end)) for c in np.linspace(lo,hi,160)],color,.65))
    g += [text(130,37,'g<tspan dy="1" font-size="3">α</tspan>' ,fill=BLUE,style="italic"),text(149,34,'g<tspan dy="1" font-size="3">β</tspan>' ,style="italic"),
          line([(X(a),tangent(a)),(X(b),tangent(b))],accent,.55,dash="2,1"),
          text(155,71,"Common tangent",size=3.6,anchor="middle",fill=accent)]
    for c,kind,color in [(a,"circle",BLUE),(b,"square",INK)]:
        g.append(mark(X(c),tangent(c),kind,color))
    xx, upper, lower = X(alloy),Y(alloy,a),tangent(alloy)
    g += [line([(xx,upper+2),(xx,lower-2.2)],accent,.4,marker=True),
          mark(xx,upper,"diamond","white"),mark(xx,lower,"diamond",accent),
          line([(xx-1.6,upper-1.3),(xx-5,upper-4.7)],GREY,.3),
          text(103,upper-11,"Uniform alloy",size=3.6),
          text(103,upper-6.5,"(higher energy)",size=3.6),
          text(xx+3,lower+6,"α + β",size=3.8,fill=accent)]
    out = svg(187,94,"Phase separation of the Cu–Ag alloy",
              "Open diamond: higher Gibbs energy of the uniform alloy. Filled diamond: mixture at the same composition.",
              layer("phase","Phase diagram","\n".join(phase)) + layer("gibbs","Common tangent","\n".join(g)))
    export_png(write("L27-cuag-phase-and-gibbs.svg",out),187)


if __name__ == "__main__":
    image_tiles()
    phase_and_gibbs()
