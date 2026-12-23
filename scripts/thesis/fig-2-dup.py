import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.style import context
from matplotlib.ticker import ScalarFormatter
import periodictable as pt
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
import scripts.general_utils.asplund as asp

plt.cplot = cplot
plt.cplot = annotate_pcolormesh

redimpact = "#e3000b"
poppy = "#ff424b"
ladybug = "#be311e"
berry = "#8f2011"
maroon = "#730e04"
mahogany = "#4a0004"
blue = "#008acb"
green = "#4aa943"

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


data = mr.MesaData(
    "/home/koen/master-internship/mesa-models/single-stars/z0.00557/wd/M1.500/LOGS/postAGB/history.data"
)

# %%

for r in g.filter(m=1.5, R=575):
    pass

# %%


def compute_spectroscopic(ab, mass_frac):
    N_i = mass_frac / ab.atomic_weight
    N_H = N_i[:, 0, None]
    eps = np.log10(N_i / N_H) + 12

    return eps


def compute_iron_abundance(spectroscopic, ab):
    asplund = asp.Asplund(he_method="karakas")

    fe_star = spectroscopic[:, 22]
    fe_sun = asplund.elements[26].abundance

    fe_abundance_sun = np.array(
        [
            (
                asplund.elements[mass].abundance - fe_sun
                if mass in asplund.elements
                else -100 - fe_sun
            )
            for mass in ab.elements_mass
        ]
    )

    fe_abundance_star = spectroscopic - fe_star[:, None]

    return fe_abundance_star - fe_abundance_sun[None, :]


def get_s(ab, iron):
    fe = iron[:, 0] * 0
    for i, name in enumerate(ab.elements_name):

        if name in ["ba", "la", "ce", "nd", "sr", "y", "zr"]:
            fe += iron[:, i]

    return fe / 7


# %%

df = AbundanceTables()
ab = Abundances(r, df, sampling=1, save_full=True, save_accretor=True)

ab_single = Abundances(
    None,
    df,
    mass=1.5,
    save_full=True,
    m_acc=1.35,
    sampling=1,
    mass_transfer_efficiency=0.1,
)
# %%

vars(ab)

# %%
for r in g.filter(m=1.5, R=575):
    pass

fig, axs = plt.subplots(
    3, 1, sharex=True, figsize=set_size(side, height=0.8), constrained_layout=True
)

ab = Abundances(r, df, sampling=1, save_full=True, save_accretor=True)
star = get_star(m=r.params["m"])

axs[0].plot(
    (star.age[star.age < r.age[0]] - star.age[star.ntpagb]) / 1e6,
    star.m_core[star.age < r.age[0]],
    c=scolors[1],
    linewidth=1,
)
axs[0].plot(
    (star.age[star.age < r.age[0]] - star.age[star.ntpagb]) / 1e6,
    star.m_core_CO[star.age < r.age[0]],
    c=scolors[0],
    linewidth=1,
)
axs[0].plot(
    (r.age - star.age[star.ntpagb]) / 1e6,
    r.he_core_mass,
    c=scolors[1],
    linewidth=1,
    zorder=100000,
)
axs[0].plot(
    (r.age - star.age[star.ntpagb]) / 1e6,
    r.co_core_mass,
    c=scolors[0],
    linewidth=1,
    zorder=100000,
)
axs[0].plot(
    (star.age - star.age[star.ntpagb]) / 1e6,
    star.m_core_CO,
    c="C9",
    linewidth=1,
    zorder=-1,
)
axs[0].plot(
    (star.age - star.age[star.ntpagb]) / 1e6,
    star.m_core,
    c="C9",
    linewidth=1,
    zorder=-1,
)
axs[0].plot(
    (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
    data.he_core_mass,
    c="C9",
    linewidth=1,
    zorder=-1,
)
axs[0].plot(
    (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
    data.co_core_mass,
    c="C9",
    linewidth=1,
    zorder=-1,
)


axs[1].plot(
    (ab.time - star.age[star.ntpagb]) / 1e6, np.cumsum(ab.m_dup), c="k", linewidth=1
)

axs[1].plot(
    (ab_single.time - star.age[star.ntpagb]) / 1e6,
    np.cumsum(ab_single.m_dup),
    c="C9",
    linewidth=1,
    zorder=-1,
)
# axs[1].plot(
#     (star.age - star.age[star.ntpagb]) / 1e6,
#     star.m_DUP_time[0],
#     c="C9",
#     linewidth=1,
#     zorder=-1,
# )
axs[1].plot(
    (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
    star.m_DUP_time[0][-1] + 0 * data.star_age,
    c="C9",
    linewidth=1,
    zorder=-1,
)

eps = compute_spectroscopic(ab, ab.envelope)
res = compute_iron_abundance(eps, ab)


axs[2].plot(
    (ab.time - star.age[star.ntpagb]) / 1e6, get_s(ab, res), c=scolors[0], linewidth=1
)
# axs[3].plot(
#     (ab.time - star.age[star.ntpagb]) / 1e6,
#     10 ** (eps[:, 2] - eps[:, 4]),
#     linewidth=1,
#     c="k",
# )

eps = compute_spectroscopic(ab_single, ab_single.envelope)
res = compute_iron_abundance(eps, ab)


axs[2].plot(
    (ab_single.time - star.age[star.ntpagb]) / 1e6,
    get_s(ab_single, res),
    c="C9",
    linewidth=1,
    zorder=-1,
)
axs[2].plot(
    (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
    get_s(ab_single, res)[-1] + 0 * data.star_age,
    linewidth=1,
    zorder=-1,
    c="C9",
)
# axs[3].plot(
#     (ab_single.time - star.age[star.ntpagb]) / 1e6,
#     10 ** (eps[:, 2] - eps[:, 4]),
#     linewidth=1,
#     zorder=-1,
#     c="C9",
# )
# axs[3].plot(
#     (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
#     10 ** (eps[-1, 2] - eps[-1, 4]) + 0 * data.star_age,
#     linewidth=1,
#     zorder=-1,
#     c="C9",
# )


# eps = compute_spectroscopic(ab, ab.intershell)
# res = compute_iron_abundance(eps, ab)
#
# axs[2].plot(
#     (ab.time - star.age[star.ntpagb]) / 1e6,
#     get_s(ab, res),
#     c=redimpact,
#     linewidth=1,
#     zorder=100,
# )
# # axs[3].plot(
# #     (ab.time - star.age[star.ntpagb]) / 1e6,
# #     10 ** (eps[:, 2] - eps[:, 4]),
# #     linewidth=1,
# #     c=redimpact,
# # )
#
#
# eps = compute_spectroscopic(ab_single, ab_single.intershell)
# res = compute_iron_abundance(eps, ab_single)
#
# axs[2].plot(
#     (ab_single.time - star.age[star.ntpagb]) / 1e6,
#     get_s(ab_single, res),
#     linewidth=1,
#     zorder=-1,
#     c="C9",
# )
# axs[2].plot(
#     (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
#     get_s(ab_single, res)[-1] + 0 * data.star_age,
#     linewidth=1,
#     zorder=-1,
#     c="C9",
# )

# axs[3].plot(
#     (ab_single.time - star.age[star.ntpagb]) / 1e6,
#     10 ** (eps[:, 2] - eps[:, 4]),
#     linewidth=1,
#     zorder=-1,
#     c="C9",
# )
# axs[3].plot(
#     (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
#     10 ** (eps[-1, 2] - eps[-1, 4]) + 0 * data.star_age,
#     linewidth=1,
#     zorder=-1,
#     c="C9",
# )


plt.xlim(-0.1, 1.45)
axs[0].set_ylim(0.5, 0.61)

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
axs[0].axvline(1.192019, c="C9", linewidth=0.75, zorder=-1)
axs[1].axvline(1.192019, c="C9", linewidth=0.75, zorder=-1)
axs[2].axvline(1.192019, c="C9", linewidth=0.75, zorder=-1)
# axs[3].axvline(1.192019, c="C9", linewidth=0.75,zorder=-1)

axs[0].axvline(1.21865, c="C9", linewidth=0.75, zorder=-1)
axs[1].axvline(1.21865, c="C9", linewidth=0.75, zorder=-1)
axs[2].axvline(1.21865, c="C9", linewidth=0.75, zorder=-1)
# axs[3].axvline(1.21865, c="C9", linewidth=0.75,zorder=-1)


axs[0].set_ylabel("$M_\\textrm{core}$ ($M_\\odot$)")
axs[1].set_ylabel("$\\sum M_\\textrm{DU}$ ($M_\\odot$)")
axs[2].set_ylabel("$[\\textrm{s} / \\textrm{Fe}]$")
# axs[3].set_ylabel("C/O-ratio")

axs[1].set_yticks([0, 0.008, 0.013, 0.016])
axs[2].set_yticks([0, 0.68, 1, 1.28])
axs[0].set_yticks([0.5, 0.55, 0.6])

axs[2].scatter(
    [(r.age[-1] - star.age[star.ntpagb]) / 1e6],
    [0.6824],
    c=scolors[1],
    linewidth=0.75,
    s=15,
)
axs[2].plot(
    [(r.age[-1] - star.age[star.ntpagb]) / 1e6, 2],
    [0.6824, 0.6824],
    zorder=-1,
    linewidth=1,
    c=scolors[1],
)
axs[2].axhline(
    0.6824,
    zorder=-1,
    linewidth=1,
    c=scolors[1],
    linestyle=(0, (0, 2.5)),
    dash_capstyle="round",
)

# axs[3].set_yscale("log")
# axs[3].axhline(
#     1,
#     c="C9",
#     linewidth=1.5,
#     zorder=-1,
#     linestyle=(0, (0, 2.57)),
#     dash_capstyle="round"
# )


axs[2].set_xlabel("TP--AGB Age (Myr)")
# axs[3].set_xlabel("TP--AGB Age (Myr)")

labels = ["(a)", "(b)", "(c)"]
for ax, string in zip(axs, labels):
    ax.spines[["right", "top"]].set_visible(False)
    ax.text(0.025, 0.95, string, ha="left", va="top", transform=ax.transAxes)
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-3.pgf", format="pgf")
plt.show()
plt.close()

# %%

for r in g.filter(m=1.5, R=350):
    pass

fig, axs = plt.subplots(
    3, 1, sharex=True, figsize=set_size(side, height=0.8), constrained_layout=True
)

ab = Abundances(r, df, sampling=1, save_full=True, save_accretor=True)

ab_single = Abundances(
    None,
    df,
    mass=r.params["m"],
    save_full=True,
    m_acc=r.params["m"],
    sampling=1,
    mass_transfer_efficiency=0.1,
)
star = get_star(m=r.params["m"])

axs[0].plot(
    (star.age[star.age < r.age[0]] - star.age[star.ntpagb]) / 1e6,
    star.m_core[star.age < r.age[0]],
    c=scolors[1],
    linewidth=1,
)
axs[0].plot(
    (star.age[star.age < r.age[0]] - star.age[star.ntpagb]) / 1e6,
    star.m_core_CO[star.age < r.age[0]],
    c="k",
    linewidth=1,
)
axs[0].plot(
    (r.age - star.age[star.ntpagb]) / 1e6,
    r.he_core_mass,
    c=redimpact,
    linewidth=1,
    zorder=100000,
)
axs[0].plot(
    (r.age - star.age[star.ntpagb]) / 1e6,
    r.co_core_mass,
    c="k",
    linewidth=1,
    zorder=100000,
)
axs[0].plot(
    (star.age - star.age[star.ntpagb]) / 1e6,
    star.m_core_CO,
    c="C9",
    linewidth=1,
    zorder=-1,
)
axs[0].plot(
    (star.age - star.age[star.ntpagb]) / 1e6,
    star.m_core,
    c="C9",
    linewidth=1,
    zorder=-1,
)
axs[0].plot(
    (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
    data.he_core_mass,
    c="C9",
    linewidth=1,
    zorder=-1,
)
axs[0].plot(
    (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
    data.co_core_mass,
    c="C9",
    linewidth=1,
    zorder=-1,
)


axs[1].plot(
    (ab.time - star.age[star.ntpagb]) / 1e6, np.cumsum(ab.m_dup), c="k", linewidth=1
)

axs[1].plot(
    (ab_single.time - star.age[star.ntpagb]) / 1e6,
    np.cumsum(ab_single.m_dup),
    c="C9",
    linewidth=1,
    zorder=-1,
)
# axs[1].plot(
#     (star.age - star.age[star.ntpagb]) / 1e6,
#     star.m_DUP_time[0],
#     c="C9",
#     linewidth=1,
#     zorder=-1,
# )
axs[1].plot(
    (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
    star.m_DUP_time[0][-1] + 0 * data.star_age,
    c="C9",
    linewidth=1,
    zorder=-1,
)

eps = compute_spectroscopic(ab, ab.envelope)
res = compute_iron_abundance(eps, ab)


axs[2].plot((ab.time - star.age[star.ntpagb]) / 1e6, get_s(ab, res), c="k", linewidth=1)
# axs[3].plot(
#     (ab.time - star.age[star.ntpagb]) / 1e6,
#     10 ** (eps[:, 2] - eps[:, 4]),
#     linewidth=1,
#     c="k",
# )

eps = compute_spectroscopic(ab_single, ab_single.envelope)
res = compute_iron_abundance(eps, ab)


axs[2].plot(
    (ab_single.time - star.age[star.ntpagb]) / 1e6,
    get_s(ab_single, res),
    c="C9",
    linewidth=1,
    zorder=-1,
)
axs[2].plot(
    (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
    get_s(ab_single, res)[-1] + 0 * data.star_age,
    linewidth=1,
    zorder=-1,
    c="C9",
)
# axs[3].plot(
#     (ab_single.time - star.age[star.ntpagb]) / 1e6,
#     10 ** (eps[:, 2] - eps[:, 4]),
#     linewidth=1,
#     zorder=-1,
#     c="C9",
# )
# axs[3].plot(
#     (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
#     10 ** (eps[-1, 2] - eps[-1, 4]) + 0 * data.star_age,
#     linewidth=1,
#     zorder=-1,
#     c="C9",
# )


eps = compute_spectroscopic(ab, ab.intershell)
res = compute_iron_abundance(eps, ab)

axs[2].plot(
    (ab.time - star.age[star.ntpagb]) / 1e6,
    get_s(ab, res),
    c=redimpact,
    linewidth=1,
    zorder=100,
)
# axs[3].plot(
#     (ab.time - star.age[star.ntpagb]) / 1e6,
#     10 ** (eps[:, 2] - eps[:, 4]),
#     linewidth=1,
#     c=redimpact,
# )


eps = compute_spectroscopic(ab_single, ab_single.intershell)
res = compute_iron_abundance(eps, ab_single)

axs[2].plot(
    (ab_single.time - star.age[star.ntpagb]) / 1e6,
    get_s(ab_single, res),
    linewidth=1,
    zorder=-1,
    c="C9",
)
axs[2].plot(
    (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
    get_s(ab_single, res)[-1] + 0 * data.star_age,
    linewidth=1,
    zorder=-1,
    c="C9",
)
# axs[3].plot(
#     (ab_single.time - star.age[star.ntpagb]) / 1e6,
#     10 ** (eps[:, 2] - eps[:, 4]),
#     linewidth=1,
#     zorder=-1,
#     c="C9",
# )
# axs[3].plot(
#     (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
#     10 ** (eps[-1, 2] - eps[-1, 4]) + 0 * data.star_age,
#     linewidth=1,
#     zorder=-1,
#     c="C9",
# )


plt.xlim(-0.1, 1.35)
axs[0].set_ylim(0.5, 0.61)

# axs[0].annotate(
#     "Superwind",
#     xy=(1.192019, axs[0].get_ylim()[-1]),
#     xycoords="data",
#     xytext=(-15, 15),
#     textcoords="offset points",
#     arrowprops=dict(arrowstyle="-", linewidth=0.75, color="C9", shrinkB=0),
#     fontsize=8,
#     va="center",
#     ha="center",
# )
axs[0].annotate(
    "RLOF",
    xy=(0.78792, axs[0].get_ylim()[-1]),
    xycoords="data",
    xytext=(0, 15),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="-", linewidth=0.75, color="C9", shrinkB=0),
    fontsize=8,
    va="center",
    ha="center",
)
# axs[0].axvline(1.192019, c="C9", linewidth=0.75, zorder=-1)
# axs[1].axvline(1.192019, c="C9", linewidth=0.75, zorder=-1)
# axs[2].axvline(1.192019, c="C9", linewidth=0.75, zorder=-1)
# axs[3].axvline(1.192019, c="C9", linewidth=0.75,zorder=-1)

axs[0].axvline(0.78792, c="C9", linewidth=0.75, zorder=-1)
axs[1].axvline(0.78792, c="C9", linewidth=0.75, zorder=-1)
axs[2].axvline(0.78792, c="C9", linewidth=0.75, zorder=-1)
# axs[3].axvline(1.21865, c="C9", linewidth=0.75,zorder=-1)


axs[0].set_ylabel("$M_\\textrm{core}$ ($M_\\odot$)")
axs[1].set_ylabel("$\\sum M_\\textrm{DU}$ ($M_\\odot$)")
axs[2].set_ylabel("$[\\textrm{s} / \\textrm{Fe}]$")
# axs[3].set_ylabel("C/O-ratio")

axs[2].scatter([(r.age[-1] - star.age[star.ntpagb]) / 1e6], [0.6824])

axs[1].set_yticks([0, 0.008, 0.013, 0.016])
axs[2].set_yticks([0, 0.68, 1.25, 3.25])
axs[0].set_yticks([0.5, 0.55, 0.6])

# axs[3].set_yscale("log")
# axs[3].axhline(
#     1,
#     c="C9",
#     linewidth=1.5,
#     zorder=-1,
#     linestyle=(0, (0, 2.57)),
#     dash_capstyle="round"
# )


axs[2].set_xlabel("TP--AGB Age (Myr)")
# axs[3].set_xlabel("TP--AGB Age (Myr)")

labels = ["(a)", "(b)", "(c)"]
for ax, string in zip(axs, labels):
    ax.spines[["right", "top"]].set_visible(False)
    ax.text(0.025, 0.95, string, ha="left", va="top", transform=ax.transAxes)
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-4.pgf", format="pgf")
plt.show()
plt.close()


# %%

plt.plot((r.age - star.age[star.ntpagb]) / 1e6, r.rl_1)
plt.plot((r.age - star.age[star.ntpagb]) / 1e6, r.R)
plt.show()

# %%
