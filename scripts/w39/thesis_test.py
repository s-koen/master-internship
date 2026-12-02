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


# %%
fig, axs = plt.subplots(
    1, 1, sharex=True, figsize=set_size(thesis), constrained_layout=True
)


def f1(x):
    return np.sin(x)


def f2(x):
    return x**3


xs = np.linspace(-1, 1, 100)

plt.plot(xs, f1(xs))
plt.plot(xs, f2(xs))

axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("$x$")
plt.ylabel("$f(x)$")
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-test.pgf", format="pgf")
plt.show()
plt.close()

# %%
fig, axs = plt.subplots(
    1, 1, sharex=True, figsize=set_size(side), constrained_layout=True
)


def f1(x):
    return np.sin(x)


def f2(x):
    return x**3


xs = np.linspace(-1, 1, 100)

plt.plot(xs, f1(xs))
plt.plot(xs, f2(xs))

axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("$x$")
plt.ylabel("$f(x)$")
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-test-side.pgf", format="pgf")
plt.show()
plt.close()

# %%

fig, axs = plt.subplots(
    3, 1, figsize=set_size(side, height=0.9), constrained_layout=True
)


for i, m in enumerate([1, 2, 3]):
    star = get_star(m=m)
    axs[i].plot(
        (star.age[star.ntacheb : star.ntpagb] - star.age[star.ntpagb]) / 1e6,
        10 ** star.log_R[star.ntacheb : star.ntpagb],
        c="C9",
        linewidth=1,
    )
    axs[i].plot(
        (star.age[star.ntpagb :] - star.age[star.ntpagb]) / 1e6,
        10 ** star.log_R[star.ntpagb :],
        c="k",
        linewidth=1,
    )
    mask = star.Mdot[star.ntpagb :] > 3e-6

    x = star.age[star.ntpagb :] / 1e6 - star.age[star.ntpagb] / 1e6
    y = 10 ** star.log_R[star.ntpagb :]

    y[~mask] = np.nan

    axs[i].plot(x, y, c=redimpact, linewidth=1)
    axs[i].set_xlim(
        -0.2 * (star.age[-1] - star.age[star.ntpagb]) / 1e6,
        star.age[-1] / 1e6
        + 0.05 * (star.age[-1] - star.age[star.ntpagb]) / 1e6
        - star.age[star.ntpagb] / 1e6,
    )
    axs[i].text(
        0.05,
        0.95,
        f"$M_\\textrm{{i}} = {m}\; M_\\odot$",
        transform=axs[i].transAxes,
        ha="left",
        va="top",
    )
    axs[i].set_yticks(
        [0, np.nanmax(10**star.log_R)],
        ["0", f"{np.round(np.nanmax(10**star.log_R)):.0f}"],
    )
    axs[i].set_ylim(0, np.nanmax(10**star.log_R))

for ax in axs:
    # if ax != axs[-1]:
    #     ax.spines[["right", "top", "bottom"]].set_visible(False)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_ylabel("$R_\\textrm{star}$ ($R_\\odot$)")

axs[0].set_xticks([0, 0.6, 1.2])
axs[1].set_xticks([0, 1.2, 2.4])
axs[2].set_xticks([0, 0.6, 1.2])
axs[-1].set_xlabel("TP--AGB age (Myr)")
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-radius-1.pgf", format="pgf")
plt.show()
plt.close()

# %%
fig, axs = plt.subplots(
    1, 2, sharex=True, figsize=set_size(thesis, height=0.5), constrained_layout=True
)

ms = np.arange(1, 3.1, 0.001)
ms_real = []
ms_real_high = []
ms_real_low = []
rmaxs = []
rmaxs_high = []
rmaxs_low = []
m_env_tp = []
m_env_tp_high = []
m_env_tp_low = []

for m in ms:
    try:
        star = get_star(m=m)
    except:
        continue
    m_env = star.m_env[star.ntpagb :][
        star.TP_count[star.ntpagb :] == np.nanmax(star.TP_count[star.ntpagb :])
    ][0]
    if m_env < 0.2:
        m_env_tp_low.append(m_env)
        rmaxs_low.append(np.nanmax(10**star.log_R))
        ms_real_low.append(m)
    elif m_env > 0.7:
        m_env_tp_high.append(m_env)
        rmaxs_high.append(np.nanmax(10**star.log_R))
        ms_real_high.append(m)
    else:
        m_env_tp.append(m_env)
        rmaxs.append(np.nanmax(10**star.log_R))
        ms_real.append(m)

print(len(ms_real), len(rmaxs))
axs[0].scatter(ms_real, rmaxs, c="k", s=5)
axs[0].scatter(ms_real_low, rmaxs_low, c=redimpact, s=5)
axs[0].scatter(ms_real_high, rmaxs_high, c="b", s=5)
axs[1].scatter(ms_real, m_env_tp, c="k", s=5)
axs[1].scatter(ms_real_low, m_env_tp_low, c=redimpact, s=5)
axs[1].scatter(ms_real_high, m_env_tp_high, c="b", s=5)


for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)

axs[0].set_xlabel("$M_\\textrm{i}$ ($M_\\odot$)")
axs[0].set_ylabel("$\\textrm{max}(R_\\textrm{star} / R_\\odot)$")
axs[1].set_xlabel("$M_\\textrm{i}$ ($M_\\odot$)")
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-radius-2.pgf", format="pgf")
plt.show()
plt.close()

# %%
fig, axs = plt.subplots(
    1, 3, sharex=False, figsize=set_size(thesis, height=0.3), constrained_layout=True
)

ms = np.arange(1, 3.1, 0.001)
ms_real = []
ms_real_high = []
ms_real_low = []
rmaxs = []
rmaxs_high = []
rmaxs_low = []
m_env_tp = []
m_env_tp_high = []
m_env_tp_low = []

for m in ms:
    try:
        star = get_star(m=m)
    except:
        continue
    m_env = star.m_env[star.ntpagb :][
        star.TP_count[star.ntpagb :] == np.nanmax(star.TP_count[star.ntpagb :])
    ][0]
    m_env_tp.append(m_env)
    rmaxs.append(np.nanmax(10**star.log_R))
    ms_real.append(m)

print(len(ms_real), len(rmaxs))
axs[0].scatter(ms_real, rmaxs, c="k", s=3)
axs[1].scatter(ms_real, m_env_tp, c="k", s=3)
axs[2].scatter(rmaxs, m_env_tp, c="k", s=3)


text = ["(a)", "(b)", "(c)"]
for t, ax in zip(text, axs):
    ax.spines[["right", "top"]].set_visible(False)
    ax.text(0.05, 0.95, t, ha="left", va="top", transform=ax.transAxes)

axs[0].set_xlabel("$M_\\textrm{i}$ ($M_\\odot$)")
axs[0].set_ylabel("$\\textrm{max}(R_\\textrm{star} / R_\\odot)$")
axs[1].set_xlabel("$M_\\textrm{i}$ ($M_\\odot$)")
axs[2].set_xlabel("$\\textrm{max}(R_\\textrm{star} / R_\\odot)$")
axs[1].set_ylabel("$M_\\textrm{env;last TP}$ ($M_\\odot$)")
axs[2].set_ylabel("$M_\\textrm{env;last TP}$ ($M_\\odot$)")
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-radius-2.pgf", format="pgf")
plt.show()
plt.close()

# %%

fig, axs = plt.subplots(
    1, 2, sharex=True, figsize=set_size(side, height=0.4), constrained_layout=True
)

ms = np.arange(1, 3.1, 0.001)
ms_real = []
dup = []
lambda_max = []
for m in ms:
    try:
        star = get_star(m=m)
    except:
        continue
    dup.append(star.m_DUP_time[0][-1])
    ms_real.append(m)
    lambda_max.append(np.nanmax(star.lambda_DUP))

axs[0].scatter(ms_real, dup, c="k", s=3)
axs[1].scatter(ms_real, lambda_max, c="k", s=3)

text = ["(a)", "(b)"]
for t, ax in zip(text, axs):
    ax.spines[["right", "top"]].set_visible(False)
    ax.text(0.05, 0.95, t, ha="left", va="top", transform=ax.transAxes)
axs[0].set_xlabel("$M_\\textrm{i}$ ($M_\\odot$)")
axs[1].set_xlabel("$M_\\textrm{i}$ ($M_\\odot$)")
axs[0].set_ylabel("$M_\\textrm{DU}$ ($M_\\odot$)")
axs[1].set_ylabel("$\\textrm{max}(\\lambda_\\textrm{DU})$")
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-mdu-1.pgf", format="pgf")
plt.show()
plt.close()
