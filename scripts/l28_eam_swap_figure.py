"""Calculate full EAM swap energies and draw the three L28 trial outcomes."""
from pathlib import Path
from html import escape
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("potential", help="Williams–Mishin–Hamilton CuAg.eam.alloy file")
args = parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]
from lammps import lammps
import random, math, json
l=lammps(cmdargs=['-log','none','-screen','none'])
a=3.8525
l.commands_string(f"""
units metal
atom_style atomic
boundary p p p
lattice fcc {a}
region box block 0 4 0 4 0 4
create_box 2 box
create_atoms 1 box
mass 1 63.546
mass 2 107.8682
pair_style eam/alloy
pair_coeff * * {Path(args.potential).resolve()} Cu Ag
neighbor 2 bin
neigh_modify delay 0 every 1 check yes
""")
for i in random.Random(374).sample(range(1,257),128):l.command(f'set atom {i} type 2')
l.command('run 0')
types=list(l.gather_atoms('type',0,1)[:256])
coords=list(l.gather_atoms('x',1,3)[:768])
xyz=[coords[3*i:3*i+3] for i in range(256)]
base=l.get_thermo('pe')
layer=[i for i,p in enumerate(xyz) if abs(p[2])<1e-6]
examples=[]
for z,i in enumerate(layer):
 for j in layer[z+1:]:
  if types[i]==types[j]:continue
  distance=math.dist(xyz[i],xyz[j])
  if abs(distance-a/math.sqrt(2))>1e-5:continue
  l.command(f'set atom {i+1} type {types[j]}')
  l.command(f'set atom {j+1} type {types[i]}')
  l.command('run 0')
  energy=l.get_thermo('pe')
  examples.append({'pair_ids':[i+1,j+1],'current_eV':base,'trial_eV':energy,'delta_eV':energy-base,'probability':min(1,math.exp(-(energy-base)/(8.617333262e-5*1000)))})
  l.command(f'set atom {i+1} type {types[i]}')
  l.command(f'set atom {j+1} type {types[j]}')
l.command('run 0')
assert abs(l.get_thermo('pe')-base)<1e-9
down=min((x for x in examples if x['delta_eV']<0),key=lambda x:abs(x['delta_eV']+.05))
up=min((x for x in examples if x['delta_eV']>0),key=lambda x:abs(x['probability']-.4))
data={'potential':'Williams–Mishin–Hamilton CuAg.eam.alloy (2006), NIST setfl 2009','lattice_parameter_A':a,'temperature_K':1000,'seed':374,'atoms':256,'relaxed':False,'current_energy_eV':base,'down':down,'up':up,'layer':[{'id':i+1,'type':types[i],'xyz_A':xyz[i]} for i in layer]}
print(json.dumps({k:v for k,v in data.items() if k!='layer'},indent=2))
(ROOT / 'data/l28').mkdir(exist_ok=True)
(ROOT / 'data/l28/eam_swap_examples.json').write_text(json.dumps(data,indent=2))
l.close()

from l27_l28_figures import DEFS
b=[]
def text(x,y,s,color="#231f20",anchor="start"):
    b.append(f'<text x="{x}" y="{y}" font-family="Arial" font-size="4.4" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')
def line(x,y,X,Y,color="#555",width=.3):
    b.append(f'<path d="M {x},{y} L {X},{Y}" stroke="{color}" stroke-width="{width}" fill="none"/>')
text(102.5,6,"Cu–50 at% Ag · EAM swap energies · 1000 K",anchor="middle")
for panel,(example,r) in enumerate([(down,None),(up,.20),(up,.80)]):
    left=panel*68
    text(left+34,15,["Energy down","Energy up: accepted","Energy up: rejected"][panel],anchor="middle")
    pair=example["pair_ids"]
    atoms={atom["id"]:atom for atom in data["layer"]}
    for x,trial,name in [(left+4,False,"Current"),(left+39,True,"Trial")]:
        def xy(atom):
            return (x+atom["xyz_A"][0]*1.65,27+atom["xyz_A"][1]*1.65)
        for atom in data["layer"]:
            cx,cy=xy(atom)
            species=atom["type"]
            if trial and atom["id"] in pair:
                other=pair[1] if atom["id"]==pair[0] else pair[0]
                species=atoms[other]["type"]
            color="url(#atom-a)" if species==2 else "url(#atom-b)"
            b.append(f'<circle cx="{cx}" cy="{cy}" r="1.15" fill="{color}" stroke="#231f20" stroke-width="0.15"/>')
            if atom["id"] in pair:
                b.append(f'<circle cx="{cx}" cy="{cy}" r="1.65" fill="none" stroke="#b5473a" stroke-width=".35"/>')
        text(x+11,56,name,anchor="middle")
        energy=example["trial_eV"] if trial else example["current_eV"]
        text(x+11,62,f"{energy:.4f} eV",anchor="middle")
    line(left+28,38,left+35,38)
    line(left+33,36,left+35,38);line(left+33,40,left+35,38)
    text(left+34,71,f"ΔU = {example['delta_eV']:+.4f} eV",anchor="middle")
    text(left+34,79,f"p = {example['probability']:.3f}",anchor="middle")
    accepted=r is None or r<example["probability"]
    text(left+34,86,"Always accept" if r is None else f"r = {r:.2f} "+(" < p" if accepted else " > p"),anchor="middle")
    text(left+34,95,"Keep trial state" if accepted else "Keep current state",
         color="#1f77b4" if accepted else "#b5473a",anchor="middle")
    if panel<2:line(left+66,20,left+66,97,"#ddd")
text(102.5,105,"r: a random number drawn uniformly from 0 to 1. Accept when r < p.",anchor="middle")
(ROOT / "assets/L28-three-swap-outcomes.svg").write_text(
    '<svg xmlns="http://www.w3.org/2000/svg" width="205mm" height="111mm" viewBox="0 0 205 111">'
    '<title>Three swap decisions from full Cu–Ag EAM energy calculations</title>'
    '<desc>One 001 layer of a random 256-atom fcc Cu–50 at percent Ag cell is drawn. Total EAM energies include all atoms. A downhill swap lowers the energy by 0.05151 eV and is accepted. Another swap raises the energy by 0.06715 eV, giving probability 0.45877 at 1000 K. Random numbers 0.20 and 0.80 accept and reject that trial respectively.</desc>'
    DEFS+'<rect width="205" height="111" fill="white"/>'+''.join(b)+'</svg>')
