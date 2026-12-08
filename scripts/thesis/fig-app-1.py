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
from scripts.general_utils.m_dup import (
    compute_m_DUP,
    AbundanceTables,
    Abundances,
    MonashModel,
)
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

qi = 0.9
R = 450
a_init = inv_roche_lobe(R, qi)
star = get_star(m=2.3)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]


# %%

fig, axs = plt.subplots(
    3, 1, sharex=True, figsize=set_size(column), constrained_layout=True
)


axs[1].plot(bin.age, bin.spin1, c="C9")
axs[1].plot(bin.age, 2 * np.pi / (orbital_period(bin.m1 + bin.m2, bin.a) * 24 * 3600))
axs[0].plot(bin.age, bin.spin1, c="C9")
axs[0].plot(bin.age, 2 * np.pi / (orbital_period(bin.m1 + bin.m2, bin.a) * 24 * 3600))
axs[2].plot(star.age, 10**star.log_R)

axs[0].set_xlim(812323125.6669409, 815657403.3214087)

# plt.plot(r.age, r.Omega_star)
# plt.plot(r.age, r.Omega_orb)

axs[1].set_ylim(3.281894523086634e-08, 4.0780814466356224e-08)
axs[0].set_ylim(3.281894523086634e-08, 4.0780814466356224e-08)


for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
plt.savefig("/home/koen/LaTeX-setup/plots/.pgf", format="pgf")
plt.show()
plt.close()

# %%
