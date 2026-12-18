import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.style import context
from matplotlib.ticker import ScalarFormatter
import sys
import pickle

sys.path.insert(1, "/home/koen/LaTeX-setup/python-files/")
from plot_size import set_size

column = 312.98032
full = 483.69684
thesis = 455.24411
side = 455.24411 * 0.68

plt.style.use("default")
plt.style.use("tex rm")

sys.path.insert(1, "/home/koen/master-internship/")
from scripts.general_utils.plot_helpers import *
from scripts.general_utils.cache import get_star
from scripts.general_utils.m_dup import compute_m_DUP, AbundanceTables, Abundances, MonashModel
from scripts.general_utils.accretor import *
from scripts.general_utils.asplund import Element, Asplund
plt.cplot = cplot
plt.cplot = annotate_pcolormesh

redimpact = "#e3000b"
poppy = "#ff424b"	
ladybug = "#be311e"
berry = "#8f2011"
maroon = "#730e04"
mahogany = "#4a0004"
sys.path.insert(1, "/home/koen/master-internship/")
MASTER = "/home/koen/master-internship/mesa-models/"

import mesa_reader as mr
from scripts.general_utils.mesa_grid_2 import MesaGrid, SimpleBinary


import mesa_reader as mr
from scripts.general_utils.mesa_grid_2 import MesaGrid, SimpleBinary

from scripts.evolve_mesa.constants import *
from scripts.evolve_mesa.bin_input import *
from scripts.evolve_mesa.read_mist_models import *
from scripts.evolve_mesa.mrenv import *
from scripts.evolve_mesa.orbit_evol import *
from scripts.evolve_mesa.rgbf import *
from scripts.evolve_mesa.star_model import *
from scripts.evolve_mesa.grid_call import *

from matplotlib.colors import TwoSlopeNorm


def orbital_period(Mtot, a):
    """
    Orbital period [d] from Kepler's 3rd law.

        Args:
        Mtot = binary mass [Msun]
        a = semi-major axis [Rsun]
    """
    P = 2 * np.pi / omega_Kep(Mtot, a)
    P_days = P / const.day
    return P_days


# %%

bins = []


# for r in grid.filter(q=0.7, R=592):
#     plt.plot(r.age, r.rl_1)
#     plt.plot(r.age, r.star_1_mass)


qi = 0.9
R = 577
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)

qi = 0.8
R = 583
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)

qi = 0.7
R = 584.75
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)

qi = 0.6
R = 585.6
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)

qi = 0.5
R = 585.85
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)

qi = 0.4
R = 585.7
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)



plt.xlim(2272007173.3807726, 2272008432.5845537)
plt.ylim(428.78786396019234,431.53982723508716)

for bin in bins:
    plt.plot(bin.age, bin.a * roche_lobe(bin.m1/bin.m2))
plt.plot(star.age, 10**star.log_R)
plt.show()
# %%

0.3: [580.25,581.25,582.25, 583.25,584.25,]
0.5: [581.25, 582.25, 583.25, 584.25]
0.7: [580.55, 581.55,582.55,583.55]

# %%
l = [
651.34,651.84, 652.34, 652.84, 653.34, 580.25,581.25,582.25, 583.25,584.25,581.25, 582.25, 583.25, 584.25, 585.25,580.55, 581.55,582.55,583.55,584.55,
]

l_u = np.unique(l)
print(l_u)
# %%

for ll in l_u:
    print(ll,",")
# %%

bins = []


# for r in grid.filter(q=0.7, R=592):
#     plt.plot(r.age, r.rl_1)
#     plt.plot(r.age, r.star_1_mass)


qi = 0.9
R = 577
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)

qi = 0.8
R = 583
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)

qi = 0.7
R = 584.75
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)

qi = 0.6
R = 585.6
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)

qi = 0.5
R = 585.85
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)

qi = 0.4
R = 585.7
a_init = inv_roche_lobe(R, qi)
star = get_star(m=1.5)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]
bins.append(bin)



plt.xlim(2272007173.3807726, 2272008432.5845537)
# plt.ylim(428.78786396019234,431.53982723508716)

for bin in bins:
    plt.plot(bin.age, bin.m2)
plt.plot(r.age, r.star_2_mass)
plt.show()
# %%

577, 580, 583, 585, 586, 587
