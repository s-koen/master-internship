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
    3,
    1,
    sharex=True,
    figsize=set_size(side / 0.68 * 0.58, height=0.9),
    constrained_layout=True,
)

aa = 0

for r in grid.filter(m=3):
    if r.params["R"] > 500:

        continue

    print(r.params)
    if r.env_mass[-1] > 0.01:
        axs[0].plot(
            r.star_1_mass, r.Omega_star * r.I_eff / r.J_orb, c=scolors[2], linewidth=1
        )
        axs[1].plot(r.star_1_mass, r.Omega_star * r.I_eff, c=scolors[2], linewidth=1)
        axs[1].plot(
            r.star_1_mass, r.J_orb, c=scolors[2], alpha=0.5, linewidth=2, linestyle="--"
        )
        axs[2].plot(r.star_1_mass, r.R / r.binary_separation, c=scolors[2], linewidth=1)
        # axs[2].scatter(r.star_1_mass[-1], r.period_days[-1], c=scolors[2], marker="x")

    else:
        axs[0].plot(
            r.star_1_mass, r.Omega_star * r.I_eff / r.J_orb, c=scolors[0], linewidth=1
        )
        axs[1].plot(r.star_1_mass, r.Omega_star * r.I_eff, c=scolors[0], linewidth=1)
        axs[1].plot(
            r.star_1_mass, r.J_orb, c=scolors[0], linewidth=2, alpha=0.5, linestyle="--"
        )
        axs[2].plot(r.star_1_mass, r.R / r.binary_separation, c=scolors[0], linewidth=1)

    aa += 1

axs[0].set_yticks([0, 1 / 3], ["0", "1/3"])
# axs[0].axhline(1 / 3, c="C9", zorder=-1, linewidth=0.75)
axs[0].axvline(1.76, c="C9", zorder=-1, linewidth=0.75)
axs[1].axvline(1.76, c="C9", zorder=-1, linewidth=0.75)
axs[2].axvline(1.76, c="C9", zorder=-1, linewidth=0.75)

axs[0].set_ylim(0, 0.5)
axs[1].set_yscale("log")
axs[1].set_ylim(1e51, 1e54)
axs[2].set_ylim(0, 1.5)
axs[2].axhspan(1, 2, color="C9", alpha=0.25)
axs[0].axhspan(1 / 3, 1, color="C9", alpha=0.25)

axs[1].set_ylabel("$J$ ($10^{53}$ g cm$^2$ s$^{-1}$)")
axs[2].set_ylabel("$R / a$")
axs[2].set_xlabel("$M_\\textrm{TP--AGB}$ ($M_\\odot$)")
axs[0].set_ylabel("$J_\\textrm{star} / J_\\textrm{orb}$")
axs[1].tick_params(axis="y", left=False, which="minor")
# axs[2].set_yticks([10,50,100,1000], ["10", "50", "100", "1000"])

star = get_star(m=2.6)
# plt.plot(star.age[star.ntpagb:], star.radius[star.ntpagb:], c="C9", zorder=-1)

labels = ["(a)", "(b)", "(c)"]
for ax, string in zip(axs, labels):
    ax.spines[["right", "top"]].set_visible(False)
    ax.text(0.025, 0.95, string, ha="left", va="top", transform=ax.transAxes)
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-5.pgf", format="pgf")
plt.show()
plt.close()

# %%
fig, axs = plt.subplots(
    3,
    1,
    sharex=True,
    figsize=set_size(side / 0.68 * 0.58, height=0.9),
    constrained_layout=True,
)

aa = 0

for r in grid.filter(q=0.4, delta=0.09):
    print(r.params["R"])
    # if r.params["R"] not in [432.8393927913125, 624.4997998398401]:
    #     continue

    if r.env_mass[-1] > 0.01:
        axs[0].plot(r.star_1_mass, r.R / r.binary_separation, c=scolors[2], linewidth=1)
        axs[1].plot(
            r.star_1_mass, r.Omega_star * r.I_eff / 1e53, c=scolors[2], linewidth=1
        )
        axs[1].plot(
            r.star_1_mass,
            r.J_orb / 1e53,
            c=scolors[2],
            alpha=0.5,
            linewidth=2,
            linestyle="--",
        )
        axs[2].plot(r.star_1_mass, r.period_days, c=scolors[2], linewidth=1)
        axs[2].scatter(r.star_1_mass[-1], r.period_days[-1], c=scolors[2], marker="x")

    else:
        axs[0].plot(r.star_1_mass, r.R / r.binary_separation, c=scolors[0], linewidth=1)
        axs[1].plot(
            r.star_1_mass, r.Omega_star * r.I_eff / 1e53, c=scolors[0], linewidth=1
        )
        axs[1].plot(
            r.star_1_mass,
            r.J_orb / 1e53,
            c=scolors[0],
            linewidth=2,
            alpha=0.5,
            linestyle="--",
        )
        axs[2].plot(r.star_1_mass, r.period_days, c=scolors[0], linewidth=1)

    aa += 1

# axs[0].set_yticks([0, 1/3], ["0", "1/3"])
# # axs[0].axhline(1 / 3, c="C9", zorder=-1, linewidth=0.75)
# axs[0].axvline(1.785, c="C9", zorder=-1, linewidth=0.75)
# axs[1].axvline(1.785, c="C9", zorder=-1, linewidth=0.75)
# axs[2].axvline(1.785, c="C9", zorder=-1, linewidth=0.75)
#
# axs[0].set_ylim(0,0.5)
# axs[2].set_yscale("log")
# axs[2].set_ylim(10)
# axs[2].axhspan(10,50, color="C9", alpha=0.25)
# axs[0].axhspan(1/3,1, color="C9", alpha=0.25)
#
# axs[1].set_ylabel("$J$ ($10^{53}$ g cm$^2$ s$^{-1}$)")
# axs[2].set_ylabel("$P$ (days)")
# axs[0].set_ylabel("$J_\\textrm{star} / J_\\textrm{orb}$")
# axs[2].tick_params(axis="y", left=False, which="minor")
# # axs[2].set_yticks([10,50,100,1000], ["10", "50", "100", "1000"])
#
# star = get_star(m=2.6)
# # plt.plot(star.age[star.ntpagb:], star.radius[star.ntpagb:], c="C9", zorder=-1)
#
for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)
# plt.savefig("/home/koen/LaTeX-setup/plots/thesis-5.pgf", format="pgf")
plt.show()
plt.close()

# %%

grid = MesaGrid(f"{MASTER}grid-masses-2-2026-08-16-clean")

# %%

for r in grid.filter(m=3):
    if r.params["R"] > 500:
        continue
    plt.plot(r.star_1_mass, r.R / r.binary_separation)
plt.show()

# %%
