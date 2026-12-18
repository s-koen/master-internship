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
from scripts.general_utils.m_dup import compute_m_DUP, AbundanceTables, Abundances, MonashModel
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


import mesa_reader as mr
from scripts.general_utils.mesa_grid_2 import MesaGrid, SimpleBinary

from scripts.evolve_mesa.constants import *
from scripts.evolve_mesa.bin_input import *
from scripts.evolve_mesa.read_mist_models import *
from scripts.evolve_mesa.mrenv import *
from scripts.evolve_mesa.orbit_evol import *
from scripts.evolve_mesa.rgbf import *
from scripts.evolve_mesa.star_model import *
from scripts.evolve_mesa.grid_call import *

from matplotlib.colors import TwoSlopeNorm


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


# %%

gs = []

for i in range(1,9):
    gs.append(MesaGrid(f"/home/koen/master-internship/mesa-models/grid-convergence-2/offset-{i}-2026-12-14/"))


# %%
qi = 0.9
R = 450.25
a_init = inv_roche_lobe(R, qi)
star = get_star(m=2.3)

star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True
)
bin = Bins[0]

# %%
fig, axs = plt.subplots(1, 1, sharex=True, figsize=set_size(column), constrained_layout=True)

for i, g in enumerate(gs):
    for r in g.models:
        if i in [0,6]:
            plt.plot(r.age, r.binary_separation, zorder=100)
            plt.scatter(r.age[0], r.binary_separation[0], zorder=100)

plt.plot(star.age[star.ntpagb:], r.sb.a[star.ntpagb:], linewidth=3, alpha=0.5, c="C9")

# for r in g2.models:
#     plt.plot(r.age, r.binary_separation, c="r", zorder=100)
#     plt.scatter(r.age[0], r.binary_separation[0], c="r", zorder=100)
#     plt.plot(star.age[star.ntpagb:], r.sb.a[star.ntpagb:], alpha=0.5, linewidth=3)

# star = get_star(m=2.3)
# plt.plot(bin.age[star.ntpagb:], bin.a[star.ntpagb:], c="k")
plt.ylim(1145,1165)
plt.xlim(813680593.3254501, 814853383.8256304)
plt.ylim(1133.4481765716869, 1154.1173865789174)



axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("Age (yr)")
plt.ylabel("$a$ ($R_\\odot$)")
plt.savefig("/home/koen/LaTeX-setup/plots/w41-1.pgf", format="pgf")
plt.show()
plt.close()

# %%

for g in gs:
    for r in g.models:
        plt.plot(r.age, r.log_abs_mdot)

plt.plot(star.age[star.ntpagb:], np.log10(star.Mdot[star.ntpagb:]))
plt.show()
# %%

plt.plot(r.age, r.eta_accretion, linewidth=5, alpha=0.5)
plt.plot(bin.age[:-1], bin.eta)

plt.show()
# %%

plt.plot(r.age, -*r.jdot_ml / (1.989e33 *  (695508*1e5)**2 / (365.25*3600*24)) *r.dt, linewidth=1, alpha=1)
plt.plot(bin.age[1:], -np.diff(bin.amloss))

plt.show()
# %%
msun = 1.3271244e26 / 6.67430e-8
print(msun)

Jdot_ml = -r.jdot_ml / (msun * (6.957e10)**2 / (365.25 * 86400)) * r.dt
Jloss_bin = -np.diff(bin.amloss/10)

Jcum_ml = np.cumsum(Jdot_ml)
Jcum_bin = np.cumsum(Jloss_bin)

# latest starting age
t0 = max(r.age[0], bin.age[1])

# shift both cumulative curves to zero at t0
Jcum_ml -= np.interp(t0, r.age, Jcum_ml)
Jcum_bin -= np.interp(t0, bin.age[1:], Jcum_bin)

print(f"MESA:   {Jcum_ml[-1]:.6e}")
print(f"Binary: {Jcum_bin[-1]:.6e}")
print(f"Relative difference: {(Jcum_ml[-1] / Jcum_bin[-1] - 1) * 100:.3f}%")
fig, ax = plt.subplots()

ax.plot(r.age, Jcum_ml)
ax.plot(bin.age[1:], Jcum_bin)

ax.set_xlabel("Age")
ax.set_ylabel(r"Cumulative angular momentum loss [$J_\odot$]")
plt.show()
# %%

plt.plot(r.age, r.Omega_star)
plt.plot(r.age, r.Omega_orb)
plt.plot(r.age, 2*np.pi / orbital_period(r.star_1_mass + r.star_2_mass, r.binary_separation) / 86400)

plt.plot(bin.age, bin.spin1)
plt.plot(bin.age, 2*np.pi / orbital_period(bin.m2 + bin.m1, bin.a) / (86400))
plt.show()
# %%
r.bulk_names

# %%

plt.plot(r.age, r.star_1_mass + r.star_2_mass)

plt.plot(bin.age, bin.m1 + bin.m2)
plt.show()
# %%
Rg2 = star.rg2_func(bin.age) * 10 ** (2 * star.logR_func(bin.age))

plt.plot(bin.age[star.ntpagb:], bin.m1[star.ntpagb:] * bin.spin1[star.ntpagb:] * Rg2[star.ntpagb:])
plt.plot(r.age, r.star_1_mass * r.rg2 * r.Omega_star)
# plt.plot(bin.age, bin.m1 * bin.spin1 * star.rg2[:77110])
plt.show()
# %%

plt.plot(bin.age, Rg2)
plt.plot(r.age, r.rg2)
plt.show()


# %%

plt.plot(star.Ieff)

# %%






dt = np.diff(star.age)

dln_Rg2_dt = np.diff(
    np.log(star.rg2 * star.radius**2)
) / dt


Rg = np.sqrt(star.rg2) * star.radius

dRg_over_Rg = np.diff(Rg) / Rg[:-1]
dln_Rg2_step_dt = (1 - (1 + dRg_over_Rg) ** (-2)) / np.maximum(dt, 1e-30)


dln_M_dt = np.diff(np.log(star.mass)) / dt

dln_I_dt = np.diff(
    np.log(star.mass * star.rg2 * star.radius**2)
) / dt

# check the identity
print(np.nanmax(np.abs(dln_I_dt - dln_Rg2_dt - dln_M_dt)))

plt.plot(star.age[1:], dln_Rg2_step_dt, zorder=-1, linewidth=4,alpha=0.5)
plt.plot(star.age[1:], dln_Rg2_dt - dln_M_dt, zorder=-1, linewidth=4,alpha=0.5)
plt.plot(star.age[1:], dln_Rg2_dt, zorder=-1, linewidth=4,alpha=0.5)
plt.plot(star.age[1:], dln_I_dt)
plt.show()

# %%

# %%
fig, axs = plt.subplots(
    1, 2, sharex=True, figsize=set_size(side, height=0.5), constrained_layout=True
)

m = 2.3
star = get_star(m=m)
# for r in g2.models:
#     axs[0].plot(r.age, r.binary_separation, c="k", zorder=1000)
#     axs[0].scatter(r.age[0], r.binary_separation[0], c="k", zorder=10000)
#     axs[0].plot(star.age, r.sb.a, c="C9")
#     axs[1].plot(star.age, r.sb.m2 - m * 0.9, c="C9")
#     axs[1].scatter(r.age[0], r.star_2_mass[0] - m * 0.9, c="k", zorder=10000)
#     axs[1].plot(r.age, r.star_2_mass - m * 0.9, c="k")
#     # plt.plot(star.age, r.sb.a)


for i, g in enumerate(gs):
    for r in g.models:
        if i in [0,6]:
            axs[1].plot(r.age, r.star_2_mass - m * 0.9, zorder=100)
            axs[0].plot(r.age, r.binary_separation, zorder=100)
            # axs[1].scatter(r.age[0], r.binary_separation[0], zorder=100)

axs[0].plot(star.age[star.ntpagb:], r.sb.a[star.ntpagb:], linewidth=3, alpha=0.5, c="C9")
axs[1].plot(star.age[star.ntpagb:], r.sb.m2[star.ntpagb:] - m * 0.9, linewidth=3, alpha=0.5, c="C9")



axs[0].set_xlabel("TP--AGB age (yr)")
axs[1].set_xlabel("TP--AGB age (yr)")
axs[0].set_ylabel("a ($R_\\odot$)")
axs[1].set_ylabel("$\\Delta M_\\textrm{acc}$ ($M_\\odot$)")
axs[0].set_xlim(814230719.732537, 815643684.1518719)
axs[0].set_ylim(1070, 1150)
axs[1].set_ylim(1e-5, 0.25)
axs[1].set_yscale("log")

for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)

# plt.savefig("/home/koen/LaTeX-setup/plots/thesis-app-2.pgf", format="pgf")
plt.show()
plt.close()

# %%
fig, axs = plt.subplots(1, 1, sharex=True, figsize=set_size(thesis, height=0.8), constrained_layout=True)

norm = plt.Normalize(1, 12)
cmap = plt.cm.viridis
# color = cmap(norm(x))



for i, g in enumerate(gs):
    for r in g.models:
        
        plt.plot(r.age, r.binary_separation, zorder=100, color=cmap(norm(i)))
        plt.scatter(r.age[0], r.binary_separation[0], zorder=1000, color=cmap(norm(i)))

plt.plot(star.age[star.ntpagb:], r.sb.a[star.ntpagb:], linewidth=1, c="k")

# for r in g2.models:
#     plt.plot(r.age, r.binary_separation, c="k", zorder=100)
#     plt.scatter(r.age[0], r.binary_separation[0], c="k", zorder=100)
#     plt.plot(star.age[star.ntpagb:], r.sb.a[star.ntpagb:], alpha=0.5, linewidth=3, c="C9")


sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

# cbar = plt.colorbar(sm, ax=plt.gca())
# cbar.set_label(r"label")

# star = get_star(m=2.3)
# plt.plot(bin.age[star.ntpagb:], bin.a[star.ntpagb:], c="k")
plt.ylim(1145,1165)
plt.xlim(814743622.3934373, 815602939.9758942)
plt.ylim(1057.5704799225753, 1141.879880331694)



axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("Age (yr)")
plt.ylabel("$a$ ($R_\\odot$)")
plt.savefig("/home/koen/LaTeX-setup/plots/w41-3.pgf", format="pgf")
plt.show()
plt.close()

# %%

fig, axs = plt.subplots(1, 1, sharex=True, figsize=set_size(thesis, height=0.8), constrained_layout=True)

norm = plt.Normalize(1, 12)
cmap = plt.cm.viridis
# color = cmap(norm(x))



for i, g in enumerate(gs):
    for r in g.models:
        
        plt.plot(r.age, r.binary_separation, zorder=100, color=cmap(norm(i)))
        plt.scatter(r.age[0], r.binary_separation[0], zorder=1000, color=cmap(norm(i)))

plt.plot(star.age[star.ntpagb:], r.sb.a[star.ntpagb:], linewidth=1, c="k")

# for r in g2.models:
#     plt.plot(r.age, r.binary_separation, c="k", zorder=100)
#     plt.scatter(r.age[0], r.binary_separation[0], c="k", zorder=100)
#     plt.plot(star.age[star.ntpagb:], r.sb.a[star.ntpagb:], alpha=0.5, linewidth=3, c="C9")


sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

# cbar = plt.colorbar(sm, ax=plt.gca())
# cbar.set_label(r"label")

# star = get_star(m=2.3)
# plt.plot(bin.age[star.ntpagb:], bin.a[star.ntpagb:], c="k")
plt.ylim(1145,1165)
plt.xlim(813685517.5670736, 814598207.8674501)
plt.ylim(1133.4481765716869, 1158)



axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("Age (yr)")
plt.ylabel("$a$ ($R_\\odot$)")
plt.savefig("/home/koen/LaTeX-setup/plots/w41-2.pgf", format="pgf")
plt.show()
plt.close()


