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

# %%

with open("data/tp_info_pd_df.pkl", "rb") as f:
    tp_info = pickle.load(f)

with open("data/intershell_pd_df.pkl", "rb") as f:
    intershell = pickle.load(f)

# %%
fig, axs = plt.subplots(
    1, 1, sharex=True, figsize=set_size(column), constrained_layout=True
)

z = 0.007
intershell_metal = intershell.query(
    f"Z == {z} and pmz == 2e-3 and last == 1"
).sort_values("ntp")

ms = np.unique(intershell_metal.M1tp)
print(ms)

norm = plt.Normalize(1.5, 3.0)
cmap = plt.cm.viridis
# color = cmap(norm(x))


for m_i, m in enumerate(ms[::-1]):

    i1 = intershell_metal.query(
        f"M1tp == {m} and Z == {z} and pmz == 2e-3 and last == 1"
    )
    tp1 = tp_info.query(f"initial_mass == {m} and z == {z}")
    (l1,) = plt.plot(tp1.pulse, tp1.Ddredge, c=cmap(norm(m)), label="Monash")


for m in np.arange(1.5, 3.1, 0.2)[::-1]:
    star = get_star(m=m)
    (l2,) = plt.plot(
        range(1, len(star.m_DUP) + 1),
        star.m_DUP,
        c=cmap(norm(m)),
        linestyle="--",
        zorder=-10,
        label="MESA",
    )
    # plt.plot(star.TP_count, star.lambda_DUP,linewidth=3, alpha=0.5, c=cmap(norm(m)), linestyle="--", zorder=-10)

fig.legend(loc="outside upper center", handles=[l1, l2], ncols=2)

sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

cbar = plt.colorbar(sm, ax=plt.gca())
cbar.set_label(r"Initial star mass ($M_\odot$)")

axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("Thermal pulse count")
plt.ylabel("$M_\\textrm{DUP}$ ($M_\\odot$)")
plt.savefig(
    "/home/koen/LaTeX-setup/plots/w27-compare-m-dup-per-pulse.pgf", format="pgf"
)
plt.show()
plt.close()

# %%

df = AbundanceTables()

# %%
ab = Abundances(None, df, mass=1.5, sampling=1, m_acc=1, save_full=True)


# %%
def set_share_axes(axs, target=None, sharex=False, sharey=False):
    if target is None:
        target = axs.flat[0]
    # Manage share using grouper objects
    for ax in axs.flat:
        if sharex:
            target._shared_axes["x"].join(target, ax)
        if sharey:
            target._shared_axes["y"].join(target, ax)
    # Turn off x tick labels and offset text for all but the bottom row
    if sharex and axs.ndim > 1:
        for ax in axs[:-1, :].flat:
            ax.xaxis.set_tick_params(which="both", labelbottom=False, labeltop=False)
            ax.xaxis.offsetText.set_visible(False)
    # Turn off y tick labels and offset text for all but the left most column
    if sharey and axs.ndim > 1:
        for ax in axs[:, 1:].flat:
            ax.yaxis.set_tick_params(which="both", labelleft=False, labelright=False)
            ax.yaxis.offsetText.set_visible(False)


fig, axs = plt.subplots(
    1, 4, sharex=False, figsize=set_size(thesis, height=0.25), constrained_layout=True
)

set_share_axes(axs[:2], sharey=True)
set_share_axes(axs[2:], sharey=True)


star = get_star(m=1.5)

axs[0].plot(np.unique(star.TP_count)[1:], star.m_DUP, zorder=10, linewidth=1)
axs[0].scatter(np.unique(star.TP_count)[1:], star.m_DUP, zorder=10, marker=".")

axs[1].plot(np.unique(star.TP_count)[1:] - 5, star.m_DUP, zorder=10, linewidth=1)
axs[1].scatter(np.unique(star.TP_count)[1:] - 5, star.m_DUP, zorder=10, marker=".")

offset = [-10, -13]
for i, z in enumerate([0.0028, 0.007]):
    dataa = tp_info[tp_info["z"] == z]
    dataa2 = intershell[(intershell["Z"] == z) & (intershell["last"] == True)]

    for mass in [1.5]:
        if i == 0:
            data = dataa[dataa["initial_mass"] == mass]
            data2 = dataa2[dataa2["M1tp"] == mass]
            axs[1].plot(
                data["pulse"] + offset[i],
                data["Ddredge"],
                c=f"C{i+1}",
                marker=".",
                linewidth=1,
            )
            a = data2["ba138"] * 0
            for j, col in enumerate(data2.columns):

                if j < 8:
                    print(col)
                    continue

                try:
                    name, number = re.match(r"([a-zA-Z]+)(\d+)", col).groups()
                except:
                    continue
                if name not in ["ba", "la", "ce", "nd", "sr", "y", "zr"]:
                    continue

                a += data2[col] * int(number)

            axs[2].plot(
                data2["ntp"] + offset[i],
                a,
                c=f"C{i+1}",
                marker=".",
                linewidth=1,
            )
            axs[0].plot(
                data["pulse"], data["Ddredge"], c=f"C{i+1}", marker=".", linewidth=1
            )
            axs[1].scatter(
                data["pulse"] + offset[i], data["Ddredge"], c=f"C{i+1}", marker="."
            )
            axs[0].scatter(data["pulse"], data["Ddredge"], c=f"C{i+1}", marker=".")

        if i == 1:
            data = dataa[dataa["initial_mass"] == mass]
            data2 = dataa2[dataa2["M1tp"] == mass]
            axs[1].plot(
                list(data["pulse"] + offset[i])[:-1],
                list(data["Ddredge"])[:-1],
                c=f"C{i+1}",
                marker=".",
                linewidth=1,
            )

            a = data2["ba138"] * 0
            print(a)
            for j, col in enumerate(data2.columns):

                if j < 8:
                    print(col)
                    continue

                try:
                    name, number = re.match(r"([a-zA-Z]+)(\d+)", col).groups()
                except:
                    continue
                if name not in ["ba", "la", "ce", "nd", "sr", "y", "zr"]:
                    continue

                a += data2[col] * int(number)

            axs[2].plot(
                data2["ntp"] + offset[i],
                a,
                c=f"C{i+1}",
                marker=".",
                linewidth=1,
            )
            axs[0].plot(
                list(data["pulse"])[:-1],
                list(data["Ddredge"])[:-1],
                c=f"C{i+1}",
                marker=".",
                linewidth=1,
            )
            axs[1].scatter(
                list(data["pulse"] + offset[i])[:-1],
                list(data["Ddredge"])[:-1],
                c=f"C{i+1}",
                marker=".",
            )
            axs[0].scatter(
                list(data["pulse"])[:-1],
                list(data["Ddredge"])[:-1],
                c=f"C{i+1}",
                marker=".",
            )


axs[2].plot(
    star.TP_count - 5,
    ab.intershell[:, 38]
    + ab.intershell[:, 39]
    + ab.intershell[:, 40]
    + ab.intershell[:, 56]
    + ab.intershell[:, 57]
    + ab.intershell[:, 58]
    + ab.intershell[:, 60],
)


# 38
# 39
# 40
# 56
# 57
# 58
# 60


axs[0].set_xlim(0, 20)
axs[1].set_xlim(-5, 7)
axs[0].set_yscale("log")
axs[1].set_yscale("log")
axs[2].set_yscale("log")
axs[0].set_ylim(1e-6, 1e-2)
axs[1].set_ylim(1e-6, 1e-2)
axs[0].axhspan(0, 10**-4.5, color="C9", linewidth=0.75, zorder=-1, alpha=0.25)
axs[1].axhspan(0, 10**-4.5, color="C9", linewidth=0.75, zorder=-1, alpha=0.25)

axs[1].axvline(0, c="C9", zorder=-1, linewidth=0.75)

axs[1].tick_params(axis="y", labelleft=False)
axs[3].tick_params(axis="y", labelleft=False)

axs[0].set_ylabel("$M_\\textrm{DU}$ ($M_\\odot$)")
axs[2].set_ylabel("$X(\\textrm{s})$")


labels = ["(a)", "(b)", "(c)", "(d)"]
for ax, label in zip(axs, labels):
    ax.spines[["right", "top"]].set_visible(False)
    ax.text(0.05, 0.95, label, transform=ax.transAxes, va="top", ha="left")
axs[0].set_xlabel("TP count")
axs[1].set_xlabel("Shifted TP count")
axs[2].set_xlabel("Shifted TP count")
plt.savefig("/home/koen/LaTeX-setup/plots/thesis-app-3.pgf", format="pgf")
plt.show()
plt.close()

# %%

vars(ab)
# %%


for i, name in enumerate(ab.elements_name):

    if name in ["ba", "la", "ce", "nd", "sr", "y", "zr"]:
        print(ab.elements_mass[i], name)

# %%
import re

sum = 0
for i, col in enumerate(intershell.columns):
    if i < 8:
        print(col)
        continue

    print(col)
    try:
        name, number = re.match(r"([a-zA-Z]+)(\d+)", col).groups()
    except:
        number = 1
    print(name, number)
    a = intershell[col][5179]
    sum += a * int(number)

print(sum)


# %%


def set_share_axes(axs, target=None, sharex=False, sharey=False):
    if target is None:
        target = axs.flat[0]
    # Manage share using grouper objects
    for ax in axs.flat:
        if sharex:
            target._shared_axes["x"].join(target, ax)
        if sharey:
            target._shared_axes["y"].join(target, ax)
    # Turn off x tick labels and offset text for all but the bottom row
    if sharex and axs.ndim > 1:
        for ax in axs[:-1, :].flat:
            ax.xaxis.set_tick_params(which="both", labelbottom=False, labeltop=False)
            ax.xaxis.offsetText.set_visible(False)
    # Turn off y tick labels and offset text for all but the left most column
    if sharey and axs.ndim > 1:
        for ax in axs[:, 1:].flat:
            ax.yaxis.set_tick_params(which="both", labelleft=False, labelright=False)
            ax.yaxis.offsetText.set_visible(False)


fig, axs = plt.subplots(
    1,
    5,
    sharex=False,
    figsize=set_size(thesis, height=0.3),
    constrained_layout=True,
    width_ratios=[1, 1, 0.2, 1, 1],
)

axs[2].axis("off")

set_share_axes(axs[:2], sharey=True)
set_share_axes(axs[3:], sharey=True)


star = get_star(m=1.5)

axs[0].plot(
    np.unique(star.TP_count)[1:],
    star.m_DUP,
    zorder=10,
    linewidth=1,
    color=scolors[0],
)
axs[0].scatter(
    np.unique(star.TP_count)[1:],
    star.m_DUP,
    zorder=10,
    marker=".",
    s=10,
    color=scolors[0],
)

s1 = axs[1].plot(
    np.unique(star.TP_count)[1:] - 5,
    star.m_DUP,
    zorder=10,
    linewidth=1,
    color=scolors[0],
    label="\\texttt{MESA}",
)
axs[1].scatter(
    np.unique(star.TP_count)[1:] - 5,
    star.m_DUP,
    zorder=10,
    marker=".",
    s=10,
    color=scolors[0],
)

labels = ["\\texttt{Monash}, Z=0.0028", "\\texttt{Monash}, Z=0.007"]

offset = [-10, -13]
for i, z in enumerate([0.0028, 0.007]):
    dataa = tp_info[tp_info["z"] == z]
    dataa2 = intershell[(intershell["Z"] == z) & (intershell["last"] == True)]

    for mass in [1.5]:
        if i == 0:
            data = dataa[dataa["initial_mass"] == mass]
            data2 = dataa2[dataa2["M1tp"] == mass]
            axs[1].plot(
                data["pulse"] + offset[i],
                data["Ddredge"],
                c=scolors[i + 1],
                linewidth=1,
            )
            a = data2["ba138"] * 0
            for j, col in enumerate(data2.columns):

                if j < 8:
                    print(col)
                    continue

                try:
                    name, number = re.match(r"([a-zA-Z]+)(\d+)", col).groups()
                except:
                    continue
                if name not in ["ba", "la", "ce", "nd", "sr", "y", "zr"]:
                    continue

                a += data2[col] * int(number)

            axs[3].plot(
                data2["ntp"] + offset[i],
                a,
                c=scolors[i + 1],
                linewidth=1,
            )

            axs[3].scatter(
                data2["ntp"] + offset[i],
                a,
                c=scolors[i + 1],
                marker=".",
                s=10,
            )
            s2 = axs[0].plot(
                data["pulse"],
                data["Ddredge"],
                c=scolors[i + 1],
                linewidth=1,
                label=labels[i],
            )
            axs[1].scatter(
                data["pulse"] + offset[i],
                data["Ddredge"],
                c=scolors[i + 1],
                marker=".",
                s=10,
            )
            axs[0].scatter(
                data["pulse"],
                data["Ddredge"],
                c=scolors[i + 1],
                marker=".",
                s=10,
            )

        if i == 1:
            data = dataa[dataa["initial_mass"] == mass]
            data2 = dataa2[dataa2["M1tp"] == mass]
            axs[1].plot(
                list(data["pulse"] + offset[i])[:-1],
                list(data["Ddredge"])[:-1],
                c=scolors[i + 1],
                linewidth=1,
            )

            a = data2["ba138"] * 0
            print(a)
            for j, col in enumerate(data2.columns):

                if j < 8:
                    print(col)
                    continue

                try:
                    name, number = re.match(r"([a-zA-Z]+)(\d+)", col).groups()
                except:
                    continue
                if name not in ["ba", "la", "ce", "nd", "sr", "y", "zr"]:
                    continue

                a += data2[col] * int(number)

            axs[3].scatter(
                data2["ntp"] + offset[i], a, c=scolors[i + 1], marker=".", s=10
            )
            axs[3].plot(
                data2["ntp"] + offset[i],
                a,
                c=scolors[i + 1],
                linewidth=1,
            )
            s3 = axs[0].plot(
                list(data["pulse"])[:-1],
                list(data["Ddredge"])[:-1],
                c=scolors[i + 1],
                linewidth=1,
                label=labels[i],
            )
            axs[1].scatter(
                list(data["pulse"] + offset[i])[:-1],
                list(data["Ddredge"])[:-1],
                c=scolors[i + 1],
                marker=".",
                s=10,
            )
            axs[0].scatter(
                list(data["pulse"])[:-1],
                list(data["Ddredge"])[:-1],
                c=scolors[i + 1],
                marker=".",
                s=10,
            )


axs[4].plot(
    (star.age - star.age[star.ntpagb]) / 1e6,
    ab.intershell[:, 34]
    + ab.intershell[:, 35]
    + ab.intershell[:, 36]
    + ab.intershell[:, 52]
    + ab.intershell[:, 53]
    + ab.intershell[:, 54]
    + ab.intershell[:, 56],
    linewidth=1,
    c=scolors[3],
)

axs[3].scatter(
    np.unique(star.TP_count - 5),
    np.unique(
        ab.intershell[:, 34]
        + ab.intershell[:, 35]
        + ab.intershell[:, 36]
        + ab.intershell[:, 52]
        + ab.intershell[:, 53]
        + ab.intershell[:, 54]
        + ab.intershell[:, 56]
    ),
    marker=".",
    s=10,
    c=scolors[3],
)


s4 = axs[3].plot(
    star.TP_count - 5,
    ab.intershell[:, 34]
    + ab.intershell[:, 35]
    + ab.intershell[:, 36]
    + ab.intershell[:, 52]
    + ab.intershell[:, 53]
    + ab.intershell[:, 54]
    + ab.intershell[:, 56],
    linewidth=1,
    c=scolors[3],
    label="Interpolated data",
)


axs[0].set_xlim(0, 20)
axs[1].set_xlim(-5, 7.25)
axs[3].set_xlim(-5, 7.25)
axs[0].set_yscale("log")
axs[1].set_yscale("log")
axs[3].set_yscale("log")
axs[0].set_ylim(1e-6, 1e-2)
axs[1].set_ylim(1e-6, 1e-2)
axs[3].set_ylim(1e-8, 1e-4)

axs[3].set_yticks(
    [1e-8, 1e-7, 1e-6, 1e-5, 1e-4],
    ["$10^{-8}$", "$10^{-7}$", "$10^{-6}$", "$10^{-5}$", "$10^{-4}$"],
)
axs[4].set_yticks(
    [1e-8, 1e-7, 1e-6, 1e-5, 1e-4],
    ["$10^{-8}$", "$10^{-7}$", "$10^{-6}$", "$10^{-5}$", "$10^{-4}$"],
)
# axs[2].get_yaxis().set_major_formatter()


axs[0].tick_params(which="minor", left=False)
axs[1].tick_params(which="minor", left=False)
axs[4].set_xlim(0, 1.4)
# axs[0].axhspan(0, 10**-4.5, color="C9", linewidth=1, zorder=-1, alpha=0.25)
axs[1].axhspan(0, 10**-4.5, color="C9", linewidth=1, zorder=-1, alpha=0.25)

axs[1].axvline(0, c="C9", zorder=-1, linewidth=1)
axs[3].axvline(0, c="C9", zorder=-1, linewidth=1)

axs[1].tick_params(axis="y", labelleft=False)
axs[4].tick_params(axis="y", labelleft=False)

axs[0].set_ylabel("$M_\\textrm{DU}$ ($M_\\odot$)")
axs[3].set_ylabel("Intershell $X(\\textrm{s})$")


labels = ["(a)", "(b)", "", "(c)", "(d)"]
for ax, label in zip(axs, labels):
    ax.spines[["right", "top"]].set_visible(False)
    ax.text(0.05, 0.95, label, transform=ax.transAxes, va="top", ha="left")
axs[0].set_xlabel("TP count")
axs[1].set_xlabel("Shifted TP count")
axs[3].set_xlabel("Shifted TP count")
axs[4].set_xlabel("TP--AGB age (Myr)")

print(s2[0].get_label())
fig.legend(
    loc="outside upper left",
    ncols=4,
    handles=[s1[0], s2[0], s3[0], s4[0]],
    frameon=False,
)

plt.savefig("/home/koen/LaTeX-setup/plots/thesis-app-3.pgf", format="pgf")
plt.show()
plt.close()


# %%

for i, name in enumerate(ab.elements_name):

    if name in ["ba", "la", "ce", "nd", "sr", "y", "zr"]:
        print(i, name)
# %%
