from lammps import lammps
import argparse
import random
import json
parser = argparse.ArgumentParser(description='Check relaxed 0 K Cu–Ag mixing energies with LAMMPS.')
parser.add_argument('potential', help='Path to Williams–Mishin–Hamilton CuAg.eam.alloy')
potential = parser.parse_args().potential
def energy(c,seed=374):
    l=lammps(cmdargs=['-log','none','-screen','none'])
    a=3.615*(1-c)+4.09*c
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
pair_coeff * * {potential} Cu Ag
neighbor 2 bin
neigh_modify delay 0 every 1 check yes
""")
    n=l.get_natoms()
    ids=random.Random(seed).sample(range(1,n+1),round(c*n))
    for i in ids:l.command(f"set atom {i} type 2")
    l.commands_string("""
fix relax all box/relax iso 0.0 vmax 0.001
min_style cg
minimize 1e-10 1e-10 5000 50000
run 0
""")
    ans={'c':c,'seed':seed,'atoms':n,'energy_eV_atom':l.get_thermo('pe')/n,'volume_A3_atom':l.get_thermo('vol')/n,'pressure_bar':l.get_thermo('press')}
    l.close()
    return ans
data=[energy(0),energy(1)]+[energy(.5,seed) for seed in [374,375,376]]
for row in data[2:]:row['mixing_eV_atom']=row['energy_eV_atom']-.5*(data[0]['energy_eV_atom']+data[1]['energy_eV_atom'])
print(json.dumps(data,indent=2))
