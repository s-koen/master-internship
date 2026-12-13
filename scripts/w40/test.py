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

sys.path.insert(1, "/home/koen/master-internship/")
MASTER = "/home/koen/master-internship/mesa-models/"

import mesa_reader as mr
from scripts.general_utils.mesa_grid_2 import MesaGrid, SimpleBinary

g1 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M1.4-2026-10-09/")
g2 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M1.8-2026-10-09/")
g3 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M2.2-2026-10-09/")
g4 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M2.6-2026-10-09/")
g5 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M3.0-2026-10-09/")

# %%

grid = MesaGrid("/home/koen/master-internship/mesa-models/grid-M1.4-2026-10-09/")
grid.merge(g2)
grid.merge(g3)
grid.merge(g4)
grid.merge(g5)

# %%
fig, axs = plt.subplots(
    1, 1, sharex=True, figsize=set_size(column), constrained_layout=True
)

for r in grid.models:

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue
    if r.envelope_mass[-1] > 0.01:
        plt.scatter(r.star_1_mass[arg2], r.star_2_mass[arg2], c="r", zorder=1000)
    else:
        plt.scatter(r.star_1_mass[arg2], r.star_2_mass[arg2], c="g")


axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("$M_1$ ($M_\\odot$)")
plt.ylabel("$M_2$ ($M_\\odot$)")
plt.savefig("/home/koen/LaTeX-setup/plots/w40-1.pgf", format="pgf")
plt.show()
plt.close()

# %%
fig, axs = plt.subplots(
    1, 1, sharex=True, figsize=set_size(column, height=0.4), constrained_layout=True
)

for r in grid.models:

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue
    if r.envelope_mass[-1] > 0.01:
        plt.scatter(
            r.star_2_mass[arg2] / r.star_1_mass[arg2],
            r.params["delta"],
            c="r",
            zorder=1000,
        )
    else:
        plt.scatter(r.star_2_mass[arg2] / r.star_1_mass[arg2], r.params["delta"], c="g")

axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("$q$ ")
plt.ylabel("$\\delta$")
plt.savefig("/home/koen/LaTeX-setup/plots/w40-2.pgf", format="pgf")
plt.show()
plt.close()
# %%
