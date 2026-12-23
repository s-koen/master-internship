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
# g = MesaGrid("/home/koen/master-internship/mesa-models/grid-different-q-2026-12-13/")
# g2 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M-R-low-2026-11-15/")
# g.merge(g2)
#
#
data = mr.MesaData(
    "/home/koen/master-internship/mesa-models/single-stars/z0.00557/wd/M1.500/LOGS/postAGB/history.data"
)


# %%

for r in g.filter(R=575, q=0.9):
    pass


star = get_star(m=1.5)

fig, axs = plt.subplots(
    3,
    1,
    sharex="col",
    figsize=set_size(side, height=1),
    constrained_layout=True,
    sharey="row",
)


# axs 0 -- r
axs[0].plot(
    (-star.age[star.ntpagb] + r.age) / 1e6, r.R, c="k", zorder=1000, linewidth=1
)
axs[0].plot(
    (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6,
    10 ** star.log_R[star.age < r.age[0]],
    c="k",
    zorder=1000,
    linewidth=1,
)


# rl
axs[0].plot(
    (-star.age[star.ntpagb] + r.age) / 1e6,
    r.rl_1,
    c=redimpact,
    zorder=1000,
    linewidth=1,
)
# axs[0].plot(
#     (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6,
#     roche_lobe(star.mass[star.age < r.age[0]] / r.sb.m2[star.age < r.age[0]])
#     * r.sb.a[star.age < r.age[0]],
#     c=redimpact,
#     zorder=1000,
#     linewidth=1,
# )

# axs 1 -- mdot

L_sun = 3.828e26  # W
c = 2.99792458e8  # m/s
v_exp = 15e3  # m/s
M_sun = 1.98847e30  # kg
year = 3.15576e7  # s

constant = L_sun / (c * v_exp) * year / M_sun

axs[1].plot(
    (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6,
    constant * 10 ** star.log_L[star.age < r.age[0]],
    c=redimpact,
    linewidth=1,
)

axs[1].plot(
    (-star.age[star.ntpagb] + r.age) / 1e6,
    constant * 10**r.log_L,
    c=redimpact,
    linewidth=1,
)

axs[1].plot(
    (-star.age[star.ntpagb] + r.age) / 1e6,
    10**r.quasi_adiabatic_Mdot,
    c=ladybug,
    linewidth=1,
)

axs[1].plot(
    (-star.age[star.ntpagb] + r.age) / 1e6,
    10**r.quasi_adiabatic_Mdot,
    c=redimpact,
    linewidth=1,
)

axs[1].plot(
    (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6,
    10 ** star.log_Mdot_crit[star.age < r.age[0]],
    c=redimpact,
    linewidth=1,
)

axs[1].set_yscale("log")

axs[1].plot(
    (-star.age[star.ntpagb] + r.age) / 1e6,
    10**r.log_abs_mdot,
    c="k",
    zorder=1000,
    linewidth=1,
)

axs[1].plot(
    (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6,
    star.Mdot[star.age < r.age[0]],
    c="k",
    zorder=1000,
    linewidth=1,
)

# axs 2 -- m1
axs[2].plot(
    (-star.age[star.ntpagb] + r.age) / 1e6,
    r.star_1_mass,
    c="k",
    zorder=1000,
    linewidth=1,
)
axs[2].plot(
    (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6,
    star.mass[star.age < r.age[0]],
    c="k",
    zorder=1000,
    linewidth=1,
)

# m2
axs[2].plot(
    (-star.age[star.ntpagb] + r.age) / 1e6,
    r.star_2_mass,
    c=redimpact,
    zorder=1000,
    linewidth=1,
)
# axs[2].plot(
#     (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6,
#     r.sb.m2[star.age < r.age[0]],
#     c=redimpact,
#     zorder=1000,
#     linewidth=1,
# )

# background

axs[0].plot(
    (-star.age[star.ntpagb] + star.age[-1] + data.star_age) / 1e6,
    data.R,
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[0].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6,
    10 ** star.log_R[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1].plot(
    (-star.age[star.ntpagb] + star.age[-1] + data.star_age) / 1e6,
    constant * 10**data.log_L,
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1].plot(
    (-star.age[star.ntpagb] + star.age[-1] + data.star_age) / 1e6,
    10**data.log_abs_mdot,
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1].plot(
    (-star.age[star.ntpagb] + star.age[-1] + data.star_age) / 1e6,
    10**data.quasi_adiabatic_Mdot,
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6,
    10 ** star.log_Mdot_crit[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6,
    star.Mdot[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[2].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6,
    star.mass[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[2].plot(
    (-star.age[star.ntpagb] + star.age[-1] + data.star_age) / 1e6,
    data.star_mass,
    c="C9",
    zorder=-1,
    linewidth=1,
)

axs[0].set_xlim(-0.1, 1.31)
axs[0].set_yticks([0, 200, 400, 575])
axs[2].set_yticks([0.61, 1, 1.35, 1.50])
axs[0].set_ylim(0, 600)

axs[1].set_ylim(1e-12, 1e1)

axs[0].axvline(1.192019, c="C9", linewidth=0.75, zorder=-10)
axs[0].axvline(1.21865, c="C9", linewidth=0.75, zorder=-10)
axs[1].axvline(1.192019, c="C9", linewidth=0.75, zorder=-10)
axs[1].axvline(1.21865, c="C9", linewidth=0.75, zorder=-10)
axs[2].axvline(1.192019, c="C9", linewidth=0.75, zorder=-10)
axs[2].axvline(1.21865, c="C9", linewidth=0.75, zorder=-10)

axs[0].annotate(
    "RLOF",
    xy=(1.21865, axs[0].get_ylim()[-1]),
    xycoords="data",
    xytext=(15, 15),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="-", linewidth=0.75, color="C9", shrinkB=0),
    fontsize=8,
    va="center",
    ha="center",
)

axs[0].annotate(
    "Superwind",
    xy=(1.192019, axs[0].get_ylim()[-1]),
    xycoords="data",
    xytext=(-15, 15),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="-", linewidth=0.75, color="C9", shrinkB=0),
    fontsize=8,
    va="center",
    ha="center",
)

axs[1].annotate(
    "Radiation-pressure",
    xy=(1, 1e-5),
    xycoords="data",
    xytext=(-20, 10),
    textcoords="offset points",
    arrowprops=dict(
        arrowstyle="-",
        connectionstyle="angle,angleA=0,angleB=90,rad=0",
        color="C9",
        linewidth=0.75,
    ),
    fontsize=8,
    ha="right",
    va="center",
)
axs[1].annotate(
    "Quasi-adiabatic",
    xy=(0.1, 1),
    xycoords="data",
    xytext=(20, -10),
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

for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)

axs[0].set_ylabel("$R$ ($R_\\odot$)")
axs[1].set_ylabel("$\\dot{M}$ ($M_\\odot$ yr$^{-1}$)")
axs[2].set_ylabel("$M$ ($M_\\odot$)")
axs[2].set_xlabel("TP--AGB age (Myr)")
# plt.savefig("/home/koen/LaTeX-setup/plots/thesis-1.pgf", format="pgf")
plt.show()
plt.close()

# %%


q = 0.9
for r in grid.filter(q=q, R=577):
    pass

star = get_star(m=1.5)

fig, axs = plt.subplots(
    3,
    2,
    sharex="col",
    figsize=set_size(thesis, height=0.8),
    constrained_layout=True,
    sharey="row",
    width_ratios=[1, 0.55],
    height_ratios=[1.5, 1, 1],
)

for i in range(2):
    # axs 0 -- r
    axs[0, i].plot(
        (-star.age[star.ntpagb] + r.age) / 1e6 - 0.00024,
        r.R,
        c=scolors[0],
        zorder=1000,
        linewidth=1,
    )

    axs[0, i].plot(
        (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6 - 0.00024,
        10 ** star.log_R[star.age < r.age[0]],
        c=scolors[0],
        zorder=1000,
        linewidth=1,
    )

    # rl
    axs[0, i].plot(
        (-star.age[star.ntpagb] + r.age) / 1e6 - 0.00024,
        r.rl_1,
        c=scolors[1],
        zorder=1000,
        linewidth=1,
    )
    axs[0, i].plot(
        (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6 - 0.00024,
        roche_lobe(star.mass[star.age < r.age[0]] / r.sb.m2[star.age < r.age[0]])
        * r.sb.a[star.age < r.age[0]],
        c=scolors[1],
        zorder=1000,
        linewidth=1,
    )

    # binary separation

    axs[0, i].plot(
        (-star.age[star.ntpagb] + r.age) / 1e6 - 0.00024,
        r.binary_separation,
        c=scolors[2],
        zorder=1000,
        linewidth=1,
    )

    axs[0, i].plot(
        (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6 - 0.00024,
        r.sb.a[star.age < r.age[0]],
        c=scolors[2],
        zorder=1000,
        linewidth=1,
    )

    # axs 1 -- mdot

    L_sun = 3.828e26  # W
    c = 2.99792458e8  # m/s
    v_exp = 15e3  # m/s
    M_sun = 1.98847e30  # kg
    year = 3.15576e7  # s

    constant = L_sun / (c * v_exp) * year / M_sun

    axs[1, i].plot(
        (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6 - 0.00024,
        constant * 10 ** star.log_L[star.age < r.age[0]],
        c=scolors[2],
        linewidth=1,
    )

    axs[1, i].plot(
        (-star.age[star.ntpagb] + r.age) / 1e6 - 0.00024,
        constant * 10**r.log_L,
        c=scolors[2],
        linewidth=1,
    )

    axs[1, i].plot(
        (-star.age[star.ntpagb] + r.age) / 1e6 - 0.00024,
        10**r.quasi_adiabatic_Mdot,
        c=scolors[3],
        linewidth=1,
    )

    axs[1, i].plot(
        (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6 - 0.00024,
        10 ** star.log_Mdot_crit[star.age < r.age[0]],
        c=scolors[3],
        linewidth=1,
    )

    axs[1, i].set_yscale("log")

    axs[1, i].plot(
        (-star.age[star.ntpagb] + r.age) / 1e6 - 0.00024,
        10**r.log_abs_mdot,
        c=scolors[0],
        zorder=1000,
        linewidth=1,
    )

    axs[1, i].plot(
        (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6 - 0.00024,
        star.Mdot[star.age < r.age[0]],
        c=scolors[0],
        zorder=1000,
        linewidth=1,
    )

    # axs 2 -- m1
    axs[2, i].plot(
        (-star.age[star.ntpagb] + r.age) / 1e6 - 0.00024,
        r.star_1_mass,
        c=scolors[0],
        zorder=1000,
        linewidth=1,
    )
    axs[2, i].plot(
        (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6 - 0.00024,
        star.mass[star.age < r.age[0]],
        c=scolors[0],
        zorder=1000,
        linewidth=1,
    )

    # m2
    axs[2, i].plot(
        (-star.age[star.ntpagb] + r.age) / 1e6 - 0.00024,
        r.star_2_mass,
        c=scolors[1],
        zorder=1000,
        linewidth=1,
    )
    axs[2, i].plot(
        (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6 - 0.00024,
        r.sb.m2[star.age < r.age[0]],
        c="w",
        zorder=0,
        linewidth=5,
    )
    axs[2, i].plot(
        (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6 - 0.00024,
        r.sb.m2[star.age < r.age[0]],
        c="w",
        zorder=10,
        linewidth=3,
    )

    axs[2, i].plot(
        (-star.age[star.ntpagb] + star.age[star.age < r.age[0]]) / 1e6 - 0.00024,
        r.sb.m2[star.age < r.age[0]],
        c=scolors[1],
        zorder=1000,
        linewidth=1,
    )


axs[1, 1].plot(
    (r.age - star.age[star.ntpagb]) / 1e6 - 0.00024,
    10**r.lg_mtransfer_rate,
    linestyle=(0, (4, 4.5)),
    linewidth=1,
    dash_capstyle="round",
    c=scolors[1],
    zorder=1000,
)
# axs[1,0].plot((r.age - star.age[star.ntpagb]) / 1e6, 10**r.lg_mtransfer_rate)

# background

axs[0, 1].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6 + 0.000093,
    10 ** star.log_R[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[0, 0].plot(
    (-star.age[star.ntpagb] + star.age[-1] + data.star_age) / 1e6,
    data.R,
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[0, 0].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6,
    10 ** star.log_R[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1, 0].plot(
    (-star.age[star.ntpagb] + star.age[-1] + data.star_age) / 1e6,
    constant * 10**data.log_L,
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1, 0].plot(
    (-star.age[star.ntpagb] + star.age[-1] + data.star_age) / 1e6,
    10**data.log_abs_mdot,
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1, 0].plot(
    (-star.age[star.ntpagb] + star.age[-1] + data.star_age) / 1e6,
    10**data.quasi_adiabatic_Mdot,
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1, 1].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6 + 0.000093,
    10 ** star.log_Mdot_crit[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1, 0].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6,
    10 ** star.log_Mdot_crit[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1, 0].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6,
    star.Mdot[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[1, 1].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6 + 0.000093,
    star.Mdot[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[2, 0].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6,
    star.mass[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[2, 1].plot(
    (-star.age[star.ntpagb] + star.age[star.ntpagb :]) / 1e6 + 0.000093,
    star.mass[star.ntpagb :],
    c="C9",
    zorder=-1,
    linewidth=1,
)
axs[2, 0].plot(
    (-star.age[star.ntpagb] + star.age[-1] + data.star_age) / 1e6,
    data.star_mass,
    c="C9",
    zorder=-1,
    linewidth=1,
)

axs[0, 0].set_xlim(-0.1, 1.31)
axs[0, 1].set_xlim(1.2182, 1.218 + 0.00065 + 500 / 1e6)
axs[0, 0].set_yscale("log")
axs[0, 0].set_ylim(70, 2000)

import matplotlib

axs[0, 0].set_yscale("log")
axs[0, 0].set_yticks([100, 575, 1000, 1481])
axs[0, 0].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
axs[0, 1].set_yticks([100, 575, 1000, 1481])


def deg2rad(x):
    return x


def rad2deg(x):
    return x


secax = axs[0, 1].secondary_yaxis("right", functions=(deg2rad, rad2deg))
secax.set_yticks(
    [100, 391, 530, 1000, 1679],
    ["$100$", "391", "530", "1000", "1679"],
)

secax = axs[1, 1].secondary_yaxis("right", functions=(deg2rad, rad2deg))
secax.set_yticks(
    [1e-12, 1e-9, 1e-6, 1e-3, 1e0],
)

secax = axs[2, 1].secondary_yaxis("right", functions=(deg2rad, rad2deg))
secax.set_yticks(
    [0.69, 1.09, 1.48],
)


axs[2, 0].set_yticks([0.61, 1, 1.35, 1.50])


axs[0, 1].set_xticks(
    [
        1.218 + 0.00065 - 750 / 1e6,
        1.218 + 0.00065,
        1.2188 + 0.00002,
        1.218 + 0.00065 + 750 / 1e6,
    ],
    [
        "$-750$",
        "$0$",
        f"$175$",
        "$750$",
    ],
)


axs[1, 0].set_ylim(1e-12, 1.7e1)

axs[0, 0].axvline(1.192019, c="C9", linewidth=0.75, zorder=-10)
axs[0, 0].axvline(1.21865, c="C9", linewidth=0.75, zorder=-10)
axs[1, 0].axvline(1.192019, c="C9", linewidth=0.75, zorder=-10)
axs[1, 0].axvline(1.21865, c="C9", linewidth=0.75, zorder=-10)
axs[2, 0].axvline(1.192019, c="C9", linewidth=0.75, zorder=-10)
axs[2, 0].axvline(1.21865, c="C9", linewidth=0.75, zorder=-10)


axs[0, 1].axvline(1.21865, c="C9", linewidth=0.75, zorder=-10)
axs[0, 1].axvline(1.21882, c="C9", linewidth=0.75, zorder=-10)
axs[1, 1].axvline(1.21865, c="C9", linewidth=0.75, zorder=-10)
axs[1, 1].axvline(1.21882, c="C9", linewidth=0.75, zorder=-10)
axs[2, 1].axvline(1.21865, c="C9", linewidth=0.75, zorder=-10)
axs[2, 1].axvline(1.21882, c="C9", linewidth=0.75, zorder=-10)

axs[0, 0].annotate(
    "RLOF",
    xy=(1.21865, axs[0, 0].get_ylim()[-1]),
    xycoords="data",
    xytext=(15, 15),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="-", linewidth=0.75, color="C9", shrinkB=0),
    fontsize=8,
    va="center",
    ha="center",
)

axs[0, 0].annotate(
    "Superwind",
    xy=(1.192019, axs[0, 0].get_ylim()[-1]),
    xycoords="data",
    xytext=(-15, 15),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="-", linewidth=0.75, color="C9", shrinkB=0),
    fontsize=8,
    va="center",
    ha="center",
)
axs[0, 1].annotate(
    "Start RLOF",
    xy=(1.21865, axs[0, 0].get_ylim()[-1]),
    xycoords="data",
    xytext=(-15, 15),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="-", linewidth=0.75, color="C9", shrinkB=0),
    fontsize=8,
    va="center",
    ha="center",
)


axs[0, 1].annotate(
    "End RLOF",
    xy=(1.21882, axs[0, 0].get_ylim()[-1]),
    xycoords="data",
    xytext=(15, 15),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="-", linewidth=0.75, color="C9", shrinkB=0),
    fontsize=8,
    va="center",
    ha="center",
)

axs[0, 0].annotate(
    "Donor",
    xy=(0.12, 280),
    xycoords="data",
    xytext=(20, 10),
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

axs[0, 0].annotate(
    "Roche lobe",
    xy=(1.0, 600),
    xycoords="data",
    xytext=(-20, 10),
    textcoords="offset points",
    arrowprops=dict(
        arrowstyle="-",
        connectionstyle="angle,angleA=0,angleB=90,rad=0",
        color="C9",
        linewidth=0.75,
    ),
    fontsize=8,
    ha="right",
    va="center",
)

axs[0, 0].annotate(
    "Binary separation",
    xy=(0.1, 1400),
    xycoords="data",
    xytext=(20, -10),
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

axs[1, 0].annotate(
    "Star",
    xy=(-0.05, 3e-11),
    xycoords="data",
    xytext=(10, 22),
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

axs[1, 0].annotate(
    "Radiation--pressure",
    xy=(1, 1e-5),
    xycoords="data",
    xytext=(-20, 10),
    textcoords="offset points",
    arrowprops=dict(
        arrowstyle="-",
        connectionstyle="angle,angleA=0,angleB=90,rad=0",
        color="C9",
        linewidth=0.75,
    ),
    fontsize=8,
    ha="right",
    va="center",
)

axs[1, 0].annotate(
    "Quasi--adiabatic",
    xy=(0.1, 1),
    xycoords="data",
    xytext=(20, -10),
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

axs[2, 0].annotate(
    "Donor",
    xy=(0.5, 1.475),
    xycoords="data",
    xytext=(10, -22),
    textcoords="offset points",
    arrowprops=dict(
        arrowstyle="-",
        connectionstyle="angle,angleA=0,angleB=90,rad=0",
        color="C9",
        linewidth=0.75,
        zorder=-100000,
    ),
    fontsize=8,
    ha="left",
    va="center",
)

axs[2, 0].annotate(
    "Accretor",
    xy=(0.43, 1.325),
    xycoords="data",
    xytext=(21, -20),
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

axs[1, 1].annotate(
    "RLOF",
    xy=(1.21845, 0.2e-9),
    xycoords="data",
    xytext=(-15, 0),
    textcoords="offset points",
    arrowprops=dict(
        arrowstyle="-",
        color="C9",
        linewidth=0.75,
    ),
    fontsize=8,
    ha="right",
    va="center",
)

for ax in axs[:, 0]:
    ax.spines[["right", "top"]].set_visible(False)

for ax in axs[:, 1]:
    ax.spines[["left", "top"]].set_visible(False)
    ax.tick_params(which="minor", left=False)
    ax.tick_params(which="major", left=False)
    # ax.yaxis.set_label_position("right")
    ax.tick_params(axis="y", labelleft=False)

axs[0, 0].set_ylabel("$R$ ($R_\\odot$)")
axs[1, 0].set_ylabel("$|\\dot{M}|_\\textrm{donor}$ ($M_\\odot$ yr$^{-1}$)")
axs[2, 0].set_ylabel("$M$ ($M_\\odot$)")
axs[2, 0].set_xlabel("TP--AGB age (Myr)")
axs[2, 1].set_xlabel("Time since RLOF (yr)")
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-2-2.pgf", format="pgf")
plt.show()
plt.close()
# %%

a = r.sb.a[~np.isnan(r.sb.a)][1000]
roche_lobe(star.mass[1000] / r.sb.m2[1000]) * a
# %%

r.star_1_mass[0]
# %%
plt.plot(star.age[star.ntpagb :], star.m_env[star.ntpagb :])
plt.show()

# %%

r.sb.a[star.ntpagb]
# %%

r.s
# %%
