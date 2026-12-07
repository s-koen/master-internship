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
# %%

vars(ab)

# %%

fig, axs = plt.subplots(
    4, 1, sharex=True, figsize=set_size(column), constrained_layout=True
)

star = get_star(m=r.params["m"])

axs[0].plot(
    (star.age[star.age < r.age[0]] - star.age[star.ntpagb]) / 1e6,
    star.m_core[star.age < r.age[0]],
    c="k",
    linewidth=1,
)
axs[0].plot(
    (star.age[star.age < r.age[0]] - star.age[star.ntpagb]) / 1e6,
    star.m_core_CO[star.age < r.age[0]],
    c="k",
    linewidth=1,
)
axs[0].plot((r.age - star.age[star.ntpagb]) / 1e6, r.he_core_mass, c="k", linewidth=1)
axs[0].plot((r.age - star.age[star.ntpagb]) / 1e6, r.co_core_mass, c="k", linewidth=1)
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
    (star.age - star.age[star.ntpagb]) / 1e6,
    star.m_DUP_time[0],
    c="C9",
    linewidth=1,
    zorder=-1,
)
axs[1].plot(
    (data.star_age - star.age[star.ntpagb] + star.age[-1]) / 1e6,
    star.m_DUP_time[0][-1] + 0 * data.star_age,
    c="C9",
    linewidth=1,
    zorder=-1,
)

eps = compute_spectroscopic(ab, ab.envelope)
res = compute_iron_abundance(eps, ab)


axs[2].plot((ab.time - star.age[star.ntpagb]) / 1e6, get_s(ab, res))

eps = compute_spectroscopic(ab, ab.intershell)
res = compute_iron_abundance(eps, ab)

axs[2].plot((ab.time - star.age[star.ntpagb]) / 1e6, get_s(ab, res))

# axs[3].plot((ab.time - star.age[star.ntpagb]) / 1e6, get_s(ab, res))

plt.xlim(-0.1, 1.35)
axs[0].set_ylim(0.5, 0.61)

for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
plt.savefig("/home/koen/LaTeX-setup/plots/.pgf", format="pgf")
plt.show()
plt.close()

# %%

# %%
plt.plot(ab.time, ab.mu)
plt.show()
# %%

mu_inv = 0
for i, abb in enumerate(ab.envelope.T):
    X_i = abb
    Z_i = ab.elements_mass[i]
    A_i = pt.elements[Z_i].mass
    mu_inv += X_i * (1 + Z_i) / A_i

print(mu_inv)
# %%

plt.plot(ab.time, get_s(ab, res))
plt.show()
