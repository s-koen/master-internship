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

sys.path.insert(1, "/home/koen/master-internship/")
MASTER = "/home/koen/master-internship/mesa-models/"

import mesa_reader as mr
from scripts.general_utils.mesa_grid_2 import MesaGrid, SimpleBinary

# %%

g = MesaGrid("/home/koen/master-internship/mesa-models/grid-M-R-2026-11-02/")
# %%

star = get_star(m=2.8)
for r in g.filter(m=2.8, R=500):
    plt.plot(r.age, r.binary_separation)
    plt.plot(r.age, r.R)
    plt.plot(star.age, r.sb.a)
plt.show()
# %%

plt.plot(r.age, -r.jdot_ml)
plt.plot(r.age, r.beta_accretion)
plt.show()

# %%

star = get_star(m=1.5)

# %%
fig, axs = plt.subplots(
    1, 2, sharex=True, figsize=set_size(side, height=0.5), constrained_layout=True
)

m = 1.6
star = get_star(m=m)
for r in g.filter(m=m, R=350):
    axs[0].plot(r.age, r.binary_separation, c="k", zorder=1000)
    axs[0].scatter(r.age[0], r.binary_separation[0], c="k", zorder=10000)
    axs[0].plot(star.age, r.sb.a, c="C9")
    axs[1].plot(star.age, r.sb.m2 - m * 0.9, c="C9")
    axs[1].scatter(r.age[0], r.star_2_mass[0] - m * 0.9, c="k", zorder=10000)
    axs[1].plot(r.age, r.star_2_mass - m * 0.9, c="k")
    # plt.plot(star.age, r.sb.a)

axs[0].set_xlabel("TP--AGB age (yr)")
axs[1].set_xlabel("TP--AGB age (yr)")
axs[0].set_ylabel("a ($R_\\odot$)")
axs[1].set_ylabel("$\\Delta M_\\textrm{acc}$ ($M_\\odot$)")
axs[0].set_xlim(1860781676.0596232, 1861316727.1404862)
axs[0].set_ylim(848.7943316478878, 900.0819922460126)
axs[1].set_ylim(1e-6, 1e-2)
axs[1].set_yscale("log")

for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)

plt.savefig("/home/koen/LaTeX-setup/plots/thesis-app-2.pgf", format="pgf")
plt.show()
plt.close()

# %%

for r in g.filter(m=1.5, R=500):
    print(r.star_1_mass[-1])
    print(r.star_2_mass[-1])
    print(r.star_2_mass[-1] / r.star_1_mass[-1])
    print(r.rl_1[-1])
    print(r.period_days[-1])
    print(r.s)
# %%

for r in g.filter(m=1.5, R=325):
    print(r.star_1_mass[-1])
    print(r.star_2_mass[-1])
    print(r.star_2_mass[-1] / r.star_1_mass[-1])
    print(r.rl_1[-1])
    print(r.period_days[-1])
    print(r.s)
# %%

fig, axs = plt.subplots(
    1, 2, sharex=True, figsize=set_size(side, height=0.5), constrained_layout=True
)

m = 2.3
star = get_star(m=m)
for r in g.filter(m=m, R=450):
    axs[0].plot(r.age, r.binary_separation, c="k", zorder=1000)
    axs[0].scatter(r.age[0], r.binary_separation[0], c="k", zorder=10000)
    axs[0].plot(star.age, r.sb.a, c="C9")
    axs[1].plot(star.age, r.sb.m2 - m * 0.9, c="C9")
    axs[1].scatter(r.age[0], r.star_2_mass[0] - m * 0.9, c="k", zorder=10000)
    axs[1].plot(r.age, r.star_2_mass - m * 0.9, c="k")
    # plt.plot(star.age, r.sb.a)

axs[0].set_xlabel("TP--AGB age (yr)")
axs[1].set_xlabel("TP--AGB age (yr)")
axs[0].set_ylabel("a ($R_\\odot$)")
axs[1].set_ylabel("$\\Delta M_\\textrm{acc}$ ($M_\\odot$)")
axs[0].set_xlim(1860781676.0596232, 1861316727.1404862)
axs[0].set_ylim(848.7943316478878, 900.0819922460126)
axs[1].set_ylim(1e-6, 1e-2)
axs[1].set_yscale("log")

for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)

# plt.savefig("/home/koen/LaTeX-setup/plots/thesis-app-2.pgf", format="pgf")
plt.show()
plt.close()
