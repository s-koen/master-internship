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

scolors = [
    "#4E79A7",
    "#F28E2B",
    "#E15759",
    "#76B7B2",
    "#59A14E",
    "#EDC949",
    "#B07AA2",
    "#FF9DA7",
    "#9C755F",
]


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

# g = MesaGrid("/home/koen/master-internship/mesa-models/grid-M-R-low-2026-11-15/")
g = MesaGrid(
    "/home/koen/master-internship/mesa-models/grid-convergence-2/offset-8-2026-12-14/"
)

# %%

for r in g.filter(m=2.3, R=450):
    print(r)

# %%
fig, axs = plt.subplots(
    3, 1, sharex=True, figsize=set_size(column, height=0.8), constrained_layout=True
)


# axs[2].plot(r.age, r.Omega_star)


axs[2].plot(r.age, r.Omega_star, c="C9", linewidth=0.75, zorder=-1)
axs[2].plot(
    r.age, 2 * np.pi / r.period_days / 24 / 3600, c=scolors[1], linewidth=1, zorder=1
)


axs[1].plot(r.age, r.Omega_star, c=scolors[0], linewidth=1, zorder=100)
axs[1].plot(
    r.age, 2 * np.pi / r.period_days / 24 / 3600, c="C9", linewidth=0.75, zorder=-1
)


axs[0].plot(r.age, r.R, c=scolors[0], linewidth=1, zorder=100)
axs[0].plot(r.age, r.rl_1, c=scolors[1], linewidth=1, zorder=-1)


axs[0].set_xlim(8.1505e8, 8.1555e8)

# plt.plot(r.age, r.Omega_star)
# plt.plot(r.age, r.Omega_orb)

axs[2].set_ylim(3.15e-08, 3.75e-08)
axs[1].set_ylim(0.2e-7, 1.1e-7)
axs[0].set_ylim(150, 450)

axs[0].set_xticks(
    [
        570 + 8.15129e8,
        44 + 8.152261e8,
        23 + 8.153182e8,
        15 + 8.154062e8,
        59 + 8.154905e8,
    ],
    [
        "0",
        f"{(44 + 8.152261e8 - (570 + 8.15129e8))/1000:.1f}",
        f"{(23 + 8.153182e8 - (570 + 8.15129e8))/1000:.1f}",
        f"{(15 + 8.154062e8 - (570 + 8.15129e8))/1000:.1f}",
        f"{(59 + 8.154905e8 - (570 + 8.15129e8))/1000:.1f}",
    ],
)

axs[2].set_xlabel("Time since 17\\textsuperscript{th} TP (kyr)")
axs[0].set_ylabel("$R$ ($R_\\odot$)")
axs[1].set_ylabel("$\\Omega_\\textrm{star}$ (rad/s)")
axs[2].set_ylabel("$\\Omega_\\textrm{orb}$ (rad/s)")

labels = ["(a)", "(b)", "(c)"]
poss = [0.25, 0.95, 0.95]
for ax, string, pos in zip(axs, labels, poss):
    ax.spines[["right", "top"]].set_visible(False)
    ax.text(0.025, pos, string, ha="left", va="top", transform=ax.transAxes)
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-app-1.pgf", format="pgf")
plt.show()
plt.close()

# %%

fig, axs = plt.subplots(
    3, 1, sharex=True, figsize=set_size(column, height=0.8), constrained_layout=True
)

# axs[2].plot(bin.age, bin.spin1, c="C9", linewidth=1, zorder=-1)
# axs[2].plot(
#     bin.age,
#     2 * np.pi / (orbital_period(bin.m1 + bin.m2, bin.a) * 24 * 3600),
#     c="k",
#     linewidth=1,
# )
# axs[1].plot(bin.age, bin.spin1, c="k", linewidth=1)
# axs[1].plot(
#     bin.age,
#     2 * np.pi / (orbital_period(bin.m1 + bin.m2, bin.a) * 24 * 3600),
#     c="C9",
#     linewidth=1,
#     zorder=-1,
# )
# axs[0].plot(star.age, 10**star.log_R, c=scolors[0], linewidth=1)
# axs[0].plot(bin.age, bin.a * roche_lobe(bin.m1 / bin.m2), c=scolors[1], linewidth=1)
# axs[0].plot(star.age, star.TP_count, c=redimpact, linewidth=1)

axs[0].plot(r.age, r.R, linewidth=1, color=scolors[0])
axs[0].plot(r.age, r.rl_1, linewidth=1, color=scolors[1])
axs[1].plot(r.age, r.Omega_star, linewidth=1, color="k", zorder=1000)
axs[1].plot(r.age, r.Omega_orb, linewidth=1, color="C9")
axs[2].plot(r.age, r.Omega_star, linewidth=1, color="C9")
axs[2].plot(r.age, r.Omega_orb, linewidth=1, color="k")

axs[0].set_xlim(8.1505e8, 8.1555e8)

# plt.plot(r.age, r.Omega_star)
# plt.plot(r.age, r.Omega_orb)

axs[2].set_ylim(3.1e-08, 3.7e-08)
axs[1].set_ylim(0.2e-7, 1.1e-7)
axs[0].set_ylim(150, 450)

axs[0].set_xticks(
    [
        7850 + 8.1512e8,
        8.15224e8 + 310,
        8.15316e8 + 490,
        8.154045e8 + 65,
        8.154891e8 + 17,
    ],
    [
        "0",
        f"{(8.15224e8 + 310 - (7850+8.1512e8))/1000:.1f}",
        f"{(8.15316e8+490 - (7850+8.1512e8))/1000:.1f}",
        f"{(8.154045e8+65 - (7850+8.1512e8))/1000:.1f}",
        f"{(8.154891e8+17 - (7850+8.1512e8))/1000:.1f}",
    ],
)

axs[2].set_xlabel("Time since TP 17 (kyr)")
axs[0].set_ylabel("$R$ ($R_\\odot$)")
axs[1].set_ylabel("$\\Omega_\\textrm{star}$ (rad/s)")
axs[2].set_ylabel("$\\Omega_\\textrm{orb}$ (rad/s)")

labels = ["(a)", "(b)", "(c)"]
poss = [0.25, 0.95, 0.95]
for ax, string, pos in zip(axs, labels, poss):
    ax.spines[["right", "top"]].set_visible(False)
    ax.text(0.025, pos, string, ha="left", va="top", transform=ax.transAxes)
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-app-1.pgf", format="pgf")
plt.show()
plt.close()
