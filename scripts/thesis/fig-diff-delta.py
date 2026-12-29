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
from cmap import Colormap

from scripts.evolve_mesa.constants import *

const = Constants()
# %%

grid = MesaGrid("/home/koen/master-internship/mesa-models/grid-delta-2026-12-22/")
grid2 = MesaGrid("/home/koen/master-internship/mesa-models/grid-q-2026-12-18/")
grid3 = MesaGrid("/home/koen/master-internship/mesa-models/grid-delta-0-2026-12-23/")
grid4 = MesaGrid("/home/koen/master-internship/mesa-models/grid-delta-low-2026-12-23/")
grid5 = MesaGrid("/home/koen/master-internship/mesa-models/grid-delta-0.25-2026-12-23/")
grid6 = MesaGrid("/home/koen/master-internship/mesa-models/grid-delta-0.3-2026-12-23/")
grid7 = MesaGrid("/home/koen/master-internship/mesa-models/grid-delta-0.4-2026-12-23/")

grid.merge(grid3)
grid.merge(grid4)
grid.merge(grid5)
grid.merge(grid6)
grid.merge(grid7)
# %%

fig = plt.figure(figsize=set_size(thesis, height=0.6), constrained_layout=True)

gs = fig.add_gridspec(4, 2, width_ratios=[1.3, 1])

ax0 = fig.add_subplot(gs[:, 0])

ax1 = fig.add_subplot(gs[0, 1])
ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
ax3 = fig.add_subplot(gs[2, 1], sharex=ax1)
ax4 = fig.add_subplot(gs[3, 1], sharex=ax1)

axs = [ax0, ax1, ax2, ax3, ax4]
norm = plt.Normalize(0.05, 0.4)
cmap = Colormap("tol:sunset_discrete").to_mpl()
# color = cmap(norm(x))


min_age = 67 + 2.2720081e9


star = get_star(m=1.5)


const = Constants()


def omega_Kep(Mtot, a):
    """
    Orbital (circular) angular velocity [1/s].

        Args:
        Mtot = binary mass [Msun]
        a = semi-major axis [Rsun]
    """
    omega = np.sqrt(const.G * (Mtot * const.Msun) / (a * const.Rsun) ** 3)
    return omega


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


delta = 0.05
offset = 312.5
for r in grid.filter(delta=delta, R=572):
    # print(r.params["R"], "a")
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.binary_separation[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].scatter(min_age + 199, 531, color=cmap(norm(delta)), s=15)


delta = 0.1
for r in grid2.filter(q=0.9, R=577):
    axs[0].plot(
        r.age[r.age > min_age],
        r.rl_1[r.age > min_age],
        c=cmap(norm(delta)),
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age], r.R[r.age > min_age], c=cmap(norm(delta)), linewidth=1
    )
    axs[0].plot(
        r.age[r.age > min_age],
        r.binary_separation[r.age > min_age],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].scatter(min_age + 173, 501.5, color=cmap(norm(delta)), s=15)


axs[0].plot(
    r.age[r.age < 65 + 2.2720081e9],
    r.rl_1[r.age < 65 + 2.2720081e9],
    c="C9",
    linestyle=(0, (1.5, 2.57)),
    dash_capstyle="round",
    zorder=-1000,
    linewidth=1,
)
axs[0].plot(
    r.age[r.age < 67 + 2.2720081e9], r.R[r.age < 65 + 2.2720081e9], c="C9", linewidth=1
)


delta = 0.15
offset = 132.5
for r in grid.filter(delta=delta, R=581):
    print(r.params["R"], "b")
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.binary_separation[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].scatter(min_age + 148.5, 473.75, color=cmap(norm(delta)), s=15)

delta = 0.2
offset = +245.5
for r in grid.filter(delta=delta, R=582):
    print(r.params["R"])
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.binary_separation[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].scatter(min_age + 123, 439.7, color=cmap(norm(delta)), s=15)

delta = 0.25
offset = +111.8
for r in grid.filter(delta=delta, R=586):
    print(r.params["R"])
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.binary_separation[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].scatter(min_age + 105, 405, color=cmap(norm(delta)), s=15)


delta = 0.30
offset = +327.2
for r in grid.filter(delta=delta, R=585):
    print(r.params["R"], "a")
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.binary_separation[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].scatter(min_age + 89.5, 365.25, color=cmap(norm(delta)), s=15)

delta = 0.35
offset = +232.5
for r in grid.filter(delta=delta, R=587.5):
    print(r.params["R"], "a")
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.binary_separation[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].scatter(min_age + 80.5, 328, color=cmap(norm(delta)), s=15)


delta = 0.4
offset = +108
for r in grid.filter(delta=delta, R=592.5):
    print(r.params["R"])
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.binary_separation[r.age > min_age - offset],
        c=cmap(norm(delta)),
        linewidth=1,
    )
    axs[0].scatter(min_age + 74.5, 295, color=cmap(norm(delta)), s=15)


axs[0].plot(
    r.age[r.age < min_age - offset] + offset,
    r.binary_separation[r.age < min_age - offset],
    c="C9",
    linewidth=1,
)


axs[0].scatter(min_age, 431.5, color="C9", s=15, zorder=1000000)
axs[0].scatter(min_age, 1228, color="C9", s=15, zorder=1000000)


# axs[0].axvline(67 + 2.2720081e9, c="C9", zorder=-1, linewidth=0.75)

axs[0].set_xlim(67 + 2.2720081e9 - 500, 67 + 2.2720081e9 + 600)
axs[0].set_xticks(
    [
        67 + 2.2720081e9 - 400,
        67 + 2.2720081e9 - 200,
        67 + 2.2720081e9 - 0,
        67 + 2.2720081e9 + 74,
        67 + 2.2720081e9 + 199,
        67 + 2.2720081e9 + 600,
    ],
    ["$-400$", "$-200$", "$0$", "$74$", "$199$", "$600$"],
)
axs[0].set_ylim(180, 1800)
axs[0].set_yscale("log")

axs[0].set_ylabel("$R$ ($R_\\odot$)")
axs[0].set_xlabel("Time since RLOF (yr)")


axs[0].annotate(
    "Donor",
    xy=(min_age - 450, 365),
    xycoords="data",
    xytext=(10, -15),
    textcoords="offset points",
    arrowprops=dict(
        arrowstyle="-",
        connectionstyle="angle,angleA=0,angleB=90,rad=0",
        color="C9",
        linewidth=0.75,
    ),
    fontsize=8,
    ha="left",
    va="center",
)

axs[0].annotate(
    "Roche lobe",
    xy=(min_age - 450, 450),
    xycoords="data",
    xytext=(10, 15),
    textcoords="offset points",
    arrowprops=dict(
        arrowstyle="-",
        connectionstyle="angle,angleA=0,angleB=90,rad=0",
        color="C9",
        linewidth=0.75,
    ),
    fontsize=8,
    ha="left",
    va="center",
)

axs[0].annotate(
    "Binary separation",
    xy=(min_age - 450, 1180),
    xycoords="data",
    xytext=(10, -15),
    textcoords="offset points",
    arrowprops=dict(
        arrowstyle="-",
        connectionstyle="angle,angleA=0,angleB=90,rad=0",
        color="C9",
        linewidth=0.75,
    ),
    fontsize=8,
    ha="left",
    va="center",
)


textx = min_age + 510

axs[0].text(textx, 1205, "$0.30$", fontsize=8, ha="center", va="center", zorder=1001)

axs[0].text(textx, 1340, "$0.25$", fontsize=8, ha="center", va="center", zorder=1001)

axs[0].text(textx, 1455, "$0.20$", fontsize=8, ha="center", va="center", zorder=1001)

axs[0].text(textx, 1555, "$0.15$", fontsize=8, ha="center", va="center", zorder=1001)

axs[0].text(textx, 1658, "$0.10$", fontsize=8, ha="center", va="center", zorder=1001)

axs[0].text(textx, 1762, "$0.05$", fontsize=8, ha="center", va="center", zorder=1001)

axs[0].text(
    textx - 250,
    965,
    "$\\delta=0.40$",
    fontsize=8,
    ha="center",
    va="center",
    zorder=1001,
)

axs[0].text(
    textx - 70,
    1075,
    "$\\delta=0.35$",
    fontsize=8,
    ha="center",
    va="center",
    zorder=1001,
)


import matplotlib.patches as mpatches

rect = mpatches.Rectangle(
    (textx - 60, 1000), 120, 2000, linewidth=1, edgecolor="w", facecolor="w", zorder=100
)
axs[0].add_patch(rect)

for i, (q, R) in enumerate(
    zip(
        [0.40, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05],
        [572, 577, 581, 582, 586, 585, 587.5, 592.5][::-1],
    )
):
    for r in grid.filter(delta=q, R=R):
        color = cmap(norm(q))
        if r.params["R"] != R:
            continue

        ind = r.envelope_mass > 0.5
        ind2 = np.argmin(r.R[ind])
        axs[1].plot(
            (r.star_2_mass / r.star_1_mass)[ind2:],
            (r.R / r.rl_1)[ind2:],
            c=color,
            linewidth=1,
        )
        axs[2].plot(
            (r.star_2_mass / r.star_1_mass), (r.period_days), c=color, linewidth=1
        )
        axs[2].plot(
            (r.sb.m2 / star.mass)[star.age <= r.age[0]],
            (orbital_period(r.sb.m2 + star.mass, r.sb.a))[star.age <= r.age[0]],
            c=color,
            linewidth=1,
        )
        # axs[3].plot((r.sb.m2 / star.mass)[star.age <= r.age[0]], r.sb.m2[star.age <= r.age[0]], c=color, linewidth=1)
        axs[4].plot(
            (r.star_2_mass / r.star_1_mass)[ind2:],
            (
                (10**r.lg_mstar_dot_1 - 10**r.lg_wind_mdot_1 / (1 - r.beta_accretion))
                / 10**r.lg_mstar_dot_1
            )[ind2:],
            c=color,
            linewidth=1,
        )

        axs[3].plot(
            (r.star_2_mass / r.star_1_mass)[ind2:],
            10 ** r.lg_mstar_dot_1[ind2:],
            c=color,
            linewidth=1,
        )

axs[3].set_ylim(-0.0001, 0.02)
# axs[4].set_yscale("log")


axs[1].set_ylabel("$R_\\textrm{d} / R_\\textrm{RL}$")
axs[2].set_ylabel("$P_\\textrm{orb}$ (days)")
axs[2].set_ylim(1700, 6400)
axs[2].set_yticks([2400, 4000, 6300])
axs[4].set_yticks([0, 0.5, 1])
axs[4].set_ylabel("$\dot{M}_\\textrm{RLOF} / \dot{M}_\\textrm{tot}$")
axs[3].set_yticks([0, 0.003, 0.01, 0.018], ["0", "0.003", "0.01", "0.018"])
axs[3].set_ylim(-0.001, 0.02)
axs[3].set_ylabel("$\dot{M}_\\textrm{tot}$ ($M_\\odot$/yr)")

for ax in axs[1:-1]:
    ax.tick_params(labelbottom=False)

labels = ["(a)", "(b)", "(c)", "(d)", "(e)"]
for label, ax in zip(labels, axs):
    ax.spines[["right", "top"]].set_visible(False)
    if label != "(a)":
        ax.text(0.025, 0.95, label, transform=ax.transAxes, ha="left", va="top")

axs[0].text(0.025, 0.985, "(a)", transform=axs[0].transAxes, ha="left", va="top")
axs[4].set_xlabel("$q$ ($M_\\textrm{a} / M_\\textrm{d}$)")

plt.savefig("/home/koen/LaTeX-setup/plots/thesis-delta.pgf", format="pgf")
plt.show()
# %%


delta = 0.30
offset = +237
for r in grid.filter(delta=delta, R=585):
    print(r.params["R"], "a")
    plt.plot(r.rl_1, c=cmap(norm(delta)))
    plt.plot(r.R, c=cmap(norm(delta)))
    plt.plot(r.binary_separation, c=cmap(norm(delta)))

plt.show()
# %%

(r.bulk_names)
# %%

plt.plot(r.age, r.he_core_lgT)
plt.plot(r.age, r.he_core_lgRho)
plt.plot(r.age, r.central_degeneracy)
plt.show()
