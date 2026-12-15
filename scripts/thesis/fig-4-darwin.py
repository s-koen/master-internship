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

grid = MesaGrid("/home/koen/master-internship/mesa-models/grid-M2.6-2026-10-09/")
# %%

for r in grid.filter(q=0.4, delta=0.09, R=432.8393927913125):

    print(r.params["R"])
    plt.plot(r.age - 760, r.R)
    plt.plot(r.age - 760, r.rl_1)

star = get_star(m=2.6)
plt.plot(star.age[star.ntpagb :], star.radius[star.ntpagb :], c="C9", zorder=-1)
plt.show()


# %%

r.bulk_names

# %%
fig, axs = plt.subplots(
    2, 1, sharex=True, figsize=set_size(column), constrained_layout=True
)


for r in grid.filter(q=0.4, delta=0.1):
    if r.params["R"] not in [300.0000000000001, 624.4997998398401]:

        continue

    print(r.params["R"])
    axs[0].plot(r.star_1_mass, r.Omega_star * r.I_eff / r.J_orb)

axs[0].axhline(1 / 3, c="C9", zorder=-1, linewidth=0.75)

star = get_star(m=2.6)
# plt.plot(star.age[star.ntpagb:], star.radius[star.ntpagb:], c="C9", zorder=-1)

for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
plt.savefig("/home/koen/LaTeX-setup/plots/.pgf", format="pgf")
plt.show()
plt.close()
