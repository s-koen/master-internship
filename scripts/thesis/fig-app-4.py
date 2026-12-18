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

sys.path.insert(1, "/home/koen/master-internship/")
MASTER = "/home/koen/master-internship/mesa-models/"

import mesa_reader as mr
from scripts.general_utils.mesa_grid_2 import MesaGrid, SimpleBinary


def roche_lobe(q):
    """
    Eggleton's (1983) formula for the relative roche-lobe radius, R_L/a.

        Args:
        q = M_star/M_companion
    """
    q13 = q ** (1.0 / 3.0)
    q23 = q13**2
    rl = 0.49 * q23 / (0.6 * q23 + np.log(1 + q13))
    return rl


g = MesaGrid("/home/koen/master-internship/mesa-models/grid-M-R-2026-11-02/")
g2 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M-R-low-2026-11-15/")
g.merge(g2)


# %%

df = AbundanceTables()

# %%

for r in g.filter(m=1.5, R=575):
    pass

plt.plot(r.age, r.rl_1)
plt.show()

# %%

ab = Abundances(r, df, save_accretor=True)
# %%

vars(ab.accretor_res)
# %%

fig, axs = plt.subplots(
    1,
    1,
    sharex=True,
    figsize=set_size(side / 0.68 * 0.58, height=0.6),
    constrained_layout=True,
)


def add_arrow(line, position=None, direction="right", size=15, color=None):
    """
    add an arrow to a line.

    line:       Line2D object
    position:   x-position of the arrow. If None, mean of xdata is taken
    direction:  'left' or 'right'
    size:       size of the arrow in fontsize points
    color:      if None, line color is taken.
    """
    if color is None:
        color = line.get_color()

    xdata = line.get_xdata()
    ydata = line.get_ydata()

    if position is None:
        position = xdata.mean()
    # find closest index
    start_ind = np.argmin(np.absolute(xdata - position))
    if direction == "right":
        end_ind = start_ind + 1
    else:
        end_ind = start_ind - 1

    line.axes.annotate(
        "",
        xytext=(xdata[start_ind], ydata[start_ind]),
        xy=(xdata[end_ind], ydata[end_ind]),
        arrowprops=dict(
            arrowstyle="-|>", color=color, capstyle="projecting", linewidth=1
        ),
        size=size,
    )


plt.plot(
    np.concatenate([[1.5], ab.accretor_res.mass_profile[ab.accretor_res.index :]]),
    np.concatenate(
        [
            [ab.accretor_res.mu_profile_original[ab.accretor_res.index]],
            ab.accretor_res.mu_profile_original[ab.accretor_res.index :],
        ]
    ),
    color=scolors[2],
    linewidth=5,
    alpha=0.25,
)

plt.plot(
    ab.accretor_res.mass_profile[1:],
    ab.accretor_res.mu_profile_original[1:],
    color=scolors[0],
    linewidth=1,
)

plt.plot(
    [1.5, ab.accretor_res.mass_profile[ab.accretor_res.index]],
    [
        ab.accretor_res.mu_profile_original[ab.accretor_res.index],
        ab.accretor_res.mu_profile_original[ab.accretor_res.index],
    ],
    color=scolors[2],
    linewidth=1,
)

(line,) = plt.plot(
    ab.accretor_res.mass_profile[: ab.accretor_res.index],
    ab.accretor_res.mu_profile_mix[: ab.accretor_res.index],
    color=scolors[1],
    linewidth=1,
)
# add_arrow(line, 0.85, size=10)
add_arrow(line, 1.01, size=10)
add_arrow(line, 1.15, size=10)
add_arrow(line, 1.275, size=10)
plt.scatter(
    ab.accretor_res.mass_profile[ab.accretor_res.index],
    ab.accretor_res.mu_profile_mix[ab.accretor_res.index],
    color=scolors[1],
    zorder=10,
    s=10,
)

plt.axvspan(
    ab.accretor_res.mass_profile[0],
    ab.accretor_res.mass_profile[1],
    color="C9",
    alpha=0.25,
)
plt.ylim(0.6025, 0.6175)
plt.xlim(0, 1.50)
# plt.axvspan(0, 0.09, color="C9", alpha=0.25)

plt.plot(
    [
        ab.accretor_res.mass_profile[ab.accretor_res.index],
        ab.accretor_res.mass_profile[ab.accretor_res.index],
    ],
    [0.608, 0.62],
    c="C9",
    linewidth=0.75,
)

# plt.annotate(
#     "",
#     xy=(ab.accretor_res.mass_profile[ab.accretor_res.index], 0.608), xycoords='data',
#     xytext=(0, 50), textcoords='offset points',
#     arrowprops=dict(arrowstyle="-", linewidth=0.75, color="C9"), fontsize=8, va="center", ha="center")

plt.annotate(
    "$\\mu$ after\nmixing",
    xy=(1.49, ab.accretor_res.mu_profile_mix[ab.accretor_res.index]),
    xycoords="data",
    xytext=(10, 0),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="-", linewidth=0, color="white", zorder=-10, alpha=0),
    fontsize=8,
    va="center",
    ha="left",
)

plt.annotate(
    "$\\mu$ during\nmixing",
    xy=(1.49, 0.61626),
    xycoords="data",
    xytext=(10, 0),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="-", linewidth=0, color="white", zorder=-10, alpha=0),
    fontsize=8,
    va="center",
    ha="left",
)

plt.annotate(
    "original $\\mu$",
    xy=(1.375, 0.604196),
    xycoords="data",
    xytext=(22, 0),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="-", linewidth=0.75, color="C9", zorder=-10),
    fontsize=8,
    va="center",
    ha="left",
)

# plt.annotate(
#     "He-core",
#     xy=(0.1, 0.61),
#     xycoords="data",
#     xytext=(30, 0),
#     textcoords="offset points",
#     arrowprops=dict(arrowstyle="-", linewidth=0.75, color="C9"),
#     fontsize=8,
#     va="center",
#     ha="center",
# )


def deg2rad(x):
    return -x + ab.accretor_res.mass_profile[1]


def rad2deg(x):
    return -x + ab.accretor_res.mass_profile[1]


secax = axs.secondary_xaxis("top", functions=(deg2rad, rad2deg))
secax.set_xlabel("Mixing mass ($M_\\odot$)")
secax.set_xticks(
    [
        -0.1495,
        0,
        ab.accretor_res.mass_profile[1]
        - ab.accretor_res.mass_profile[ab.accretor_res.index],
        1,
        1.35,
    ],
    ["$-0.15$", "0", "0.60", "1", "1.35"],
)
axs.set_xticks(
    [0, ab.accretor_res.mass_profile[ab.accretor_res.index], 1, 1.35, 1.5],
    ["0", "0.75", "1", "1.35", "1.5"],
)


# axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("Accretor mass profile ($M_\\odot$)")
plt.ylabel("$\\mu$")
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-app-4.pgf", format="pgf")
plt.show()
plt.close()
# %%
ab.accretor_res.mass_profile[ab.accretor_res.index]
# %%

print(r.star_2_mass[-1])

# %%
r.s
# %%
0.6044642023569341, 0.6654967766321616

0.6450762342316234, 0.6654967766321616
