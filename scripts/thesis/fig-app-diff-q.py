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

grid = MesaGrid("/home/koen/master-internship/mesa-models/grid-M-R-2026-11-02/")

for r in grid.filter(m=1.5, R=575):
    print(r)
    pass

r_org = r

# %%

grid = MesaGrid("/home/koen/master-internship/mesa-models/grid-q-2026-12-18/")
grid2 = MesaGrid("/home/koen/master-internship/mesa-models/grid-q-2026-12-19/")
grid3 = MesaGrid("/home/koen/master-internship/mesa-models/grid-q-2-2026-12-20/")
grid4 = MesaGrid("/home/koen/master-internship/mesa-models/grid-q-2026-12-20/")

# %%

grid.merge(grid2)
grid.merge(grid3)
grid.merge(grid4)
# %%
fig = plt.figure(figsize=set_size(thesis, height=0.6), constrained_layout=True)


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


gs = fig.add_gridspec(4, 2, width_ratios=[1.3, 1])

ax0 = fig.add_subplot(gs[:, 0])

ax1 = fig.add_subplot(gs[0, 1])
ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
ax3 = fig.add_subplot(gs[2, 1], sharex=ax1)
ax4 = fig.add_subplot(gs[3, 1], sharex=ax1)

axs = [ax0, ax1, ax2, ax3, ax4]


star = get_star(m=1.5)

# plt.plot(r_org.age - 92, r_org.rl_1, c="k", linewidth=3)
# plt.plot(r_org.age - 92, r_org.binary_separation, c="k", linewidth=3)
# plt.plot(r_org.age - 92, r_org.R, c="k", linewidth=3)

# for r in grid.filter(q=0.9):
#     print(r.params["R"])
#     plt.plot(r.age + 145, r.rl_1)
#     plt.plot(r.age + 145, r.binary_separation)
#     plt.plot(r.age + 145, r.R)
#

norm = plt.Normalize(0.4, 0.9)
# cmap=Colormap("colorcet:CET_R1").to_mpl()
cmap = Colormap("tol:sunset_discrete_r").to_mpl()
# cmap=Colormap("cmocean:phase").to_mpl()

# color = cmap(norm(x))

min_age = 2.2720078e9 + 29

q = 0.9
for r in grid.filter(q=q, R=577):
    # print(r.params["R"])
    offset = -335
    color = cmap(norm(q))
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=color,
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(
        r.age[r.age < min_age - offset] + offset,
        r.rl_1[r.age < min_age - offset],
        c="C9",
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(r.age + offset, r.binary_separation, c=color, linewidth=1)
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=color,
        linewidth=1,
    )
    axs[0].scatter(2.272008e9 + 4.8, 501.5, c=color, zorder=1e6, s=15)


q = 0.8
for r in grid.filter(q=q, R=587):
    # print(r.params["R"])
    offset = -246
    color = cmap(norm(q))
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=color,
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(r.age + offset, r.binary_separation, c=color, linewidth=1)
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=color,
        linewidth=1,
    )
    axs[0].scatter(2.2720079e9 + 89.2, 483.6, c=color, zorder=1e6, s=15)


q = 0.7
for r in grid.filter(q=q, R=587):
    # print(r.params["R"])
    offset = 10
    color = cmap(norm(q))
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=color,
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(r.age + offset, r.binary_separation, c=color, linewidth=1)
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=color,
        linewidth=1,
    )
    axs[0].scatter(2.272007961e9 + 0.89, 453.855, c=color, zorder=1e6, s=15)

q = 0.6
for r in grid.filter(q=q, R=590):
    # print(r.params["R"])
    offset = -26
    color = cmap(norm(q))
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=color,
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(r.age + offset, r.binary_separation, c=color, linewidth=1)
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=color,
        linewidth=1,
    )
    axs[0].scatter(2.27200794e9 - 1.2, 413.8, c=color, zorder=1e6, s=15)

q = 0.55
for r in grid.filter(q=q, R=593):
    # print(r.params["R"])
    offset = -105
    color = cmap(norm(q))
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=color,
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(r.age + offset, r.binary_separation, c=color, linewidth=1)
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=color,
        linewidth=1,
    )
    axs[0].scatter(2.27200793e9, 388.9, c=color, zorder=1e6, s=15)

q = 0.5
for r in grid.filter(q=q, R=592):
    # print(r.params["R"])
    offset = 58
    color = cmap(norm(q))
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=color,
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(r.age + offset, r.binary_separation, c=color, linewidth=1)
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=color,
        linewidth=1,
    )
    axs[0].scatter(2.27200792e9 - 3.2, 354.8, c=color, zorder=1e6, s=15)

R = 593.75
minn = len(r.age) - 15
maxx = len(r.age) - 10
q = 0.45
for r in grid.filter(q=q, R=R):
    if r.params["R"] != R:
        continue
    # print(r.params["R"], "BBBB")
    offset = -148
    color = cmap(norm(q))
    axs[0].plot(
        np.concatenate((r.age[:minn], r.age[maxx:]))[
            np.concatenate((r.age[:minn], r.age[maxx:])) > min_age - offset
        ]
        + offset,
        np.concatenate((r.rl_1[:minn], r.rl_1[maxx:]))[
            np.concatenate((r.age[:minn], r.age[maxx:])) > min_age - offset
        ],
        c=color,
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(
        np.concatenate((r.age[:minn], r.age[maxx:])) + offset,
        np.concatenate((r.binary_separation[:minn], r.binary_separation[maxx:])),
        c=color,
        linewidth=1,
    )
    axs[0].plot(
        np.concatenate((r.age[:minn], r.age[maxx:]))[
            np.concatenate((r.age[:minn], r.age[maxx:])) > min_age - offset
        ]
        + offset,
        np.concatenate((r.R[:minn], r.R[maxx:]))[
            np.concatenate((r.age[:minn], r.age[maxx:])) > min_age - offset
        ],
        c=color,
        linewidth=1,
    )
    axs[0].scatter(2.2720079e9 + 7.75, 317.7, c=color, zorder=1e6, s=15)

R = 595.5
q = 0.4
for r in grid.filter(q=q, R=R):
    color = cmap(norm(q))
    if r.params["R"] != R:
        continue
    offset = -233
    # print(r.params["R"], "AAAAA")
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.rl_1[r.age > min_age - offset],
        c=color,
        linestyle=(0, (1.5, 2.57)),
        dash_capstyle="round",
        zorder=-1000,
        linewidth=1,
    )
    axs[0].plot(r.age + offset, r.binary_separation, c=color, linewidth=1)
    axs[0].plot(
        r.age[r.age > min_age - offset] + offset,
        r.R[r.age > min_age - offset],
        c=color,
        linewidth=1,
    )
    axs[0].scatter(2.2720079e9 - 1.6, 274.16, c=color, zorder=1e6, s=15)


axs[0].scatter(2.2720078e9 + 30, 430, c="C9", zorder=1e6, s=15)
axs[0].set_xlim(2.2720078e9 + 30 - 500, 2.2720078e9 + 30 + 600)
axs[0].set_ylim(180, 1800)
# plt.xlim(2272007726.4529924, 2272008004.4578485)
# plt.ylim(281.51111770082645, 545.4733514403979)
axs[0].set_yscale("log")

axs[0].plot(
    star.age[star.ntpagb :][star.age[star.ntpagb :] < min_age + 5] - 5,
    10 ** star.log_R[star.ntpagb :][star.age[star.ntpagb :] < min_age + 5],
    c="C9",
    zorder=-10,
    linewidth=1,
)


for i, (q, R) in enumerate(
    zip(
        [0.40, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9][::-1],
        [595.5, 593.75, 592, 593, 590, 587, 587, 577][::-1],
    )
):
    for r in grid.filter(q=q, R=R):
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

axs[4].set_ylim(-0.001, 0.022)

axs[1].set_ylabel("$R_\\textrm{d} / R_\\textrm{RL}$")
axs[2].set_ylabel("$P_\\textrm{orb}$ (days)")
axs[2].set_ylim(1700, 6000)
axs[4].set_ylabel("$\dot{M}_\\textrm{RLOF} / \dot{M}_\\textrm{tot}$")
axs[4].set_yticks([0, 0.5, 1])
axs[3].set_ylabel("$\dot{M}_\\textrm{tot}$ ($M_\\odot$/yr)")
axs[3].set_yticks([0, 0.004, 0.01, 0.020], ["0", "0.004", "0.01", "0.02"])
axs[2].set_yticks([1900, 4000, 5800], ["1900", "4000", "5800"])
axs[1].set_yticks([0.5, 1, 1.6], ["0.5", "1", "1.6"])

textx = 2.2720082e9 - 45 + 190

axs[0].text(
    textx,
    1022,
    "$\phantom{0.90}$",
    fontsize=8,
    bbox=dict(boxstyle="square", ec="w", fc="w", pad=0.3),
    ha="center",
    va="center",
    zorder=1000,
)

axs[0].text(textx, 1022, "$0.50$", fontsize=8, ha="center", va="center", zorder=1001)

axs[0].text(textx, 1140, "$0.55$", fontsize=8, ha="center", va="center", zorder=1001)
axs[0].text(
    textx,
    1140,
    "$\phantom{0.90}$",
    fontsize=8,
    bbox=dict(boxstyle="square", ec="w", fc="w", pad=0.3),
    ha="center",
    va="center",
    zorder=1000,
)

axs[0].text(textx, 1260, "$0.60$", fontsize=8, ha="center", va="center", zorder=1001)
axs[0].text(
    textx,
    1260,
    "$\phantom{0.90}$",
    fontsize=8,
    bbox=dict(boxstyle="square", ec="w", fc="w", pad=0.3),
    ha="center",
    va="center",
    zorder=1000,
)

axs[0].text(textx, 1410, "$0.70$", fontsize=8, ha="center", va="center", zorder=1001)
axs[0].text(
    textx,
    1410,
    "$\phantom{0.90}$",
    fontsize=8,
    bbox=dict(boxstyle="square", ec="w", fc="w", pad=0.3),
    ha="center",
    va="center",
    zorder=1000,
)

axs[0].text(textx, 1540, "$0.80$", fontsize=8, ha="center", va="center", zorder=1001)
axs[0].text(
    textx,
    1540,
    "$\phantom{0.90}$",
    fontsize=8,
    bbox=dict(boxstyle="square", ec="w", fc="w", pad=0.3),
    ha="center",
    va="center",
    zorder=1000,
)

axs[0].text(textx, 1680, "$0.90$", fontsize=8, ha="center", va="center", zorder=1001)
axs[0].text(
    textx,
    1680,
    "$\phantom{0.90}$",
    fontsize=8,
    bbox=dict(boxstyle="square", ec="w", fc="w", pad=0.3),
    ha="center",
    va="center",
    zorder=1000,
)


axs[0].text(
    8050 + 2.272e9, 738, "$q=0.40$", fontsize=8, ha="center", va="center", zorder=1001
)

axs[0].text(
    textx - 130, 890, "$q=0.45$", fontsize=8, ha="center", va="center", zorder=1001
)


for ax in axs[1:-1]:
    ax.tick_params(labelbottom=False)

labels = ["(a)", "(b)", "(c)", "(d)", "(e)"]
for label, ax in zip(labels, axs):
    ax.spines[["right", "top"]].set_visible(False)
    if label != "(a)":
        ax.text(0.025, 0.95, label, transform=ax.transAxes, ha="left", va="top")


axs[0].text(0.025, 0.985, "(a)", transform=axs[0].transAxes, ha="left", va="top")


ref = 2.2720078e9 + 30


axs[0].annotate(
    "Donor",
    xy=(ref - 450, 365),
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
    xy=(ref - 450, 450),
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
    xy=(ref - 450, 950),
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


axs[1].axhline(1, c="C9", linewidth=0.75, zorder=-10000)
axs[1].set_xlim(0.25)

axs[0].set_ylabel("$R$ ($R_\\odot$)")
axs[0].set_xticks(
    [ref - 400, ref - 200, ref, ref + 68, ref + 175, ref + 400, ref + 600],
    ["$-400$", "$-200$", "0", "68", "175", "400", "600"],
)
axs[0].set_xlabel("Time since RLOF (yr)")
axs[4].set_xlabel("$q$ ($M_\\textrm{a} / M_\\textrm{d}$)")


plt.savefig("/home/koen/LaTeX-setup/plots/thesis-q.pgf", format="pgf")
plt.show()
plt.close()
# %%

star = get_star(m=1.5)

for r in g.filter(m=1.5, R=575):
    pass

plt.plot(r.star_2_mass / r.star_1_mass, r.rl_1, c="k", linewidth=3)
plt.plot(r.star_2_mass / r.star_1_mass, r.R, c="k", linewidth=3)

for r in grid.filter(q=0.5, R=585.25):
    print(r.params["R"])
    plt.plot(r.star_2_mass / r.star_1_mass, r.rl_1)
    plt.plot(r.star_2_mass / r.star_1_mass, r.R)

for r in grid.filter(q=0.5, R=584.25):
    print(r.params["R"])
    plt.plot(r.star_2_mass / r.star_1_mass, r.rl_1)
    plt.plot(r.star_2_mass / r.star_1_mass, r.R)
plt.show()

# %%

star = get_star(m=1.5)

for r in g.filter(m=1.5, R=575):
    pass

plt.plot(r.age, r.rl_1, c="k", linewidth=1)
plt.plot(r.age, r.R, c="k", linewidth=1)
plt.plot(r.age, r.binary_separation, c="k", linewidth=1)

for r in grid.filter(q=0.7, R=584.55):
    print(r.params["R"])
    plt.plot(r.age - 185, r.rl_1, c="C2")
    plt.plot(r.age - 185, r.binary_separation, c="C2")
    plt.plot(r.age - 185, r.R, c="C2")

for r in grid.filter(q=0.5, R=584.25):
    print(r.params["R"])
    plt.plot(r.age - 185 + 432, r.rl_1, c="C1")
    plt.plot(r.age - 185 + 432, r.binary_separation, c="C1")
    plt.plot(r.age - 185 + 432, r.R, c="C1")


plt.plot(
    star.age[star.ntpagb :] + 100, 10 ** star.log_R[star.ntpagb :], c="C9", zorder=-10
)
plt.show()

# %%

star = get_star(m=1.5)

for r in g.filter(m=1.5, R=575):
    pass

plt.plot(r.age, r.rl_1, c="k", linewidth=1)
plt.plot(r.age, r.R, c="k", linewidth=1)

for r in grid.filter(q=0.5):
    print(r.params["R"])
    plt.plot(r.age - 185, r.rl_1)
    plt.plot(r.age - 185, r.R)


plt.plot(
    star.age[star.ntpagb :] + 100, 10 ** star.log_R[star.ntpagb :], c="C9", zorder=-10
)
plt.show()
# %%

586, 588, 590, 592, 594, 596, 598, 600

# %%

r.bulk_names
# %%


for r in grid.filter(q=0.5, R=586):
    print(r.params["R"])
    plt.plot(r.age - 101, r.rl_1, c=scolors[4])
    plt.plot(star.age, r.sb.a)
    plt.plot(star.age, r.sb.a * roche_lobe(star.mass / r.sb.m2), c="k")
    plt.plot(r.age - 101, r.binary_separation, c=scolors[4])
    plt.plot(r.age - 101, r.R, c=scolors[4])

for r in grid.filter(q=0.4, R=586):
    print(r.params["R"])
    plt.plot(r.age + 225, r.rl_1, c=scolors[5])
    plt.plot(r.age + 225, r.binary_separation, c=scolors[5])
    plt.plot(r.age + 225, r.R, c=scolors[5])

plt.xlim(2272007370.292999, 2272008444.528776)
plt.ylim(180, 1700)
plt.yscale("log")


plt.show()

# %%

star = get_star(m=1.5)

# plt.plot(r_org.age - 92, r_org.rl_1, c="k", linewidth=3)
# plt.plot(r_org.age - 92, r_org.binary_separation, c="k", linewidth=3)
# plt.plot(r_org.age - 92, r_org.R, c="k", linewidth=3)

# for r in grid.filter(q=0.9):
#     print(r.params["R"])
#     plt.plot(r.age + 145, r.rl_1)
#     plt.plot(r.age + 145, r.binary_separation)
#     plt.plot(r.age + 145, r.R)
#

for r in grid.filter(q=0.9, R=577):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.rl_1[ind2:], c=scolors[0], alpha=0.5
    )
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.binary_separation[ind2:], c=scolors[0]
    )
    plt.plot((r.star_2_mass / r.star_1_mass)[ind2:], r.R[ind2:], c=scolors[0])

for r in grid.filter(q=0.7, R=587):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.rl_1[ind2:], c=scolors[1], alpha=0.5
    )
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.binary_separation[ind2:], c=scolors[1]
    )
    plt.plot((r.star_2_mass / r.star_1_mass)[ind2:], r.R[ind2:], c=scolors[1])

for r in grid.filter(q=0.8, R=587):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.rl_1[ind2:], c=scolors[2], alpha=0.5
    )
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.binary_separation[ind2:], c=scolors[2]
    )
    plt.plot((r.star_2_mass / r.star_1_mass)[ind2:], r.R[ind2:], c=scolors[2])

for r in grid.filter(q=0.6, R=587):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.rl_1[ind2:], c=scolors[3], alpha=0.5
    )
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.binary_separation[ind2:], c=scolors[3]
    )
    plt.plot((r.star_2_mass / r.star_1_mass)[ind2:], r.R[ind2:], c=scolors[3])

for r in grid.filter(q=0.5, R=586):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.rl_1[ind2:], c=scolors[4], alpha=0.5
    )
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.binary_separation[ind2:], c=scolors[4]
    )
    plt.plot((r.star_2_mass / r.star_1_mass)[ind2:], r.R[ind2:], c=scolors[4])

for r in grid.filter(q=0.4, R=586):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.rl_1[ind2:], c=scolors[5], alpha=0.5
    )
    plt.plot(
        (r.star_2_mass / r.star_1_mass)[ind2:], r.binary_separation[ind2:], c=scolors[5]
    )
    plt.plot((r.star_2_mass / r.star_1_mass)[ind2:], r.R[ind2:], c=scolors[5])

# plt.xlim(2272007370.292999, 2272008444.528776)
plt.ylim(180, 1700)
plt.yscale("log")

# plt.plot(star.age[star.ntpagb :], 10 ** star.log_R[star.ntpagb :], c="C9", zorder=-10)
plt.show()


# %%

star = get_star(m=1.5)

# plt.plot(r_org.age - 92, r_org.rl_1, c="k", linewidth=3)
# plt.plot(r_org.age - 92, r_org.binary_separation, c="k", linewidth=3)
# plt.plot(r_org.age - 92, r_org.R, c="k", linewidth=3)

# for r in grid.filter(q=0.9):
#     print(r.params["R"])
#     plt.plot(r.age + 145, r.rl_1)
#     plt.plot(r.age + 145, r.binary_separation)
#     plt.plot(r.age + 145, r.R)
#

for r in grid.filter(q=0.9, R=577):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(r.star_1_mass, r.rl_1, c=scolors[0], alpha=0.5)
    plt.plot(r.star_1_mass, r.binary_separation, c=scolors[0])
    plt.plot(r.star_1_mass, r.R, c=scolors[0])

for r in grid.filter(q=0.7, R=587):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(r.star_1_mass, r.rl_1, c=scolors[1], alpha=0.5)
    plt.plot(r.star_1_mass, r.binary_separation, c=scolors[1])
    plt.plot(r.star_1_mass, r.R, c=scolors[1])

for r in grid.filter(q=0.8, R=587):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(r.star_1_mass, r.rl_1, c=scolors[2], alpha=0.5)
    plt.plot(r.star_1_mass, r.binary_separation, c=scolors[2])
    plt.plot(r.star_1_mass, r.R, c=scolors[2])

for r in grid.filter(q=0.6, R=587):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(r.star_1_mass, r.rl_1 + 10, c=scolors[3], alpha=0.5)
    plt.plot(r.star_1_mass, r.binary_separation, c=scolors[3])
    plt.plot(r.star_1_mass, r.R, c=scolors[3])

for r in grid.filter(q=0.5, R=586):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(
        r.star_1_mass[r.envelope_mass > 0.025],
        r.rl_1[r.envelope_mass > 0.025] + 45,
        c=scolors[4],
        alpha=0.5,
    )
    plt.plot(
        r.star_1_mass[r.envelope_mass > 0.025],
        r.binary_separation[r.envelope_mass > 0.025],
        c=scolors[4],
    )
    plt.plot(
        r.star_1_mass[r.envelope_mass > 0.025],
        r.R[r.envelope_mass > 0.025],
        c=scolors[4],
    )

for r in grid.filter(q=0.4, R=586):
    print(r.params["R"])
    ind = r.envelope_mass > 0.5
    ind2 = np.argmin(r.R[ind])
    plt.plot(r.star_1_mass, r.rl_1 + 25, c=scolors[5], alpha=0.5)
    plt.plot(r.star_1_mass, r.binary_separation, c=scolors[5])
    plt.plot(r.star_1_mass, r.R, c=scolors[5])

# plt.xlim(2272007370.292999, 2272008444.528776)
plt.ylim(180, 1700)
plt.yscale("log")

# plt.plot(star.age[star.ntpagb :], 10 ** star.log_R[star.ntpagb :], c="C9", zorder=-10)
plt.show()


# %%

ind = r.envelope_mass > 0.5
ind2 = np.argmin(r.R[ind])
plt.plot((r.star_2_mass / r.star_1_mass)[ind2:], r.R[ind2:], c=scolors[0])
plt.plot((r.star_2_mass / r.star_1_mass)[ind2:], r.R[ind2:], c=scolors[0])
plt.show()
# %%


for r in grid.filter(q=0.5, R=592):
    print(r.params["R"])
    plt.plot(r.dt, c=scolors[4], alpha=0.5)
    plt.plot(r.rl_1, c=scolors[4], alpha=0.5)
    plt.plot(r.binary_separation, c=scolors[4])
    plt.plot(r.R, c=scolors[4])

for r in grid.filter(q=0.4, R=586):
    plt.plot(r.rl_1 + 25, c=scolors[5], alpha=0.5)
    plt.plot(r.dt, c=scolors[5], alpha=0.5)
    plt.plot(r.binary_separation, c=scolors[5])
    plt.plot(r.R, c=scolors[5])
plt.show()

# %%

hh = mr.MesaData(
    "/home/koen/master-internship/mesa-models/R593.75_q0.450_eps0.100_delta0.100_M1.5/LOGS/history.data"
)

# %%

R = 593.75
for r in grid.filter(q=0.45, R=R):
    if r.params["R"] != R:
        continue
    plt.plot(r.age, r.dt, alpha=0.5)
    # plt.plot( r.age, r.R)
    plt.plot(r.age, r.R)

plt.plot(hh.age + r.age[0], hh.R)
plt.plot(hh.age + r.age[0], hh.dt)

plt.xlim(2272006866.0677795, 2272008935.370652)
plt.ylim(0.008000096601750951, 1154.1398743282723)
plt.yscale("log")
plt.show()
# %%
plt.plot(
    r.star_2_mass / r.star_1_mass,
    (10**r.lg_mstar_dot_1 - 10**r.lg_wind_mdot_1 / (1 - r.beta_accretion))
    / 10**r.lg_mstar_dot_1,
)
# plt.plot(r.star_2_mass / r.star_1_mass,  )
plt.show()
# %%
r.bulk_names
# %%
