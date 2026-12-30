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

# %%

star = get_star(m=1.5)
# %%

import os
import re
import numpy as np
import mesa_reader as mr

from pathlib import Path
from scripts.evolve_mesa.star_model import read_stellar_models


def get_model_dict(single_star_dir):

    models_dir = Path(single_star_dir) / "models"
    models = list(os.listdir(models_dir))

    pattern = re.compile(r"([0-9.]+)Rsun_TP([0-9]+)")

    models_dict = {}

    for model in models:
        p = mr.MesaData(str(models_dir / model))
        match = pattern.search(model)

        R = float(match.group(1))
        TP = int(match.group(2))

        models_dict[model] = {
            "R": R,
            "TP": TP,
            "age": p.star_age,
        }

    # Read the combined single-star evolution
    star = read_stellar_models(single_star_dir)[0]

    # Determine the evolutionary phase and corresponding age offset
    for model in models_dict.values():

        R = model["R"]

        naive_arg = np.where(np.abs(10**star.log_R - R) <= 1e-2)[0][0]
        phase = int(star.phase[naive_arg])

        match phase:
            case 0:
                offset = 0
            case 1:
                offset = star.age[star.ntams]
            case 2:
                offset = star.age[star.nzacheb]
            case 3:
                offset = star.age[star.ntacheb]
            case 4:
                offset = star.age[star.ntpagb]
            case _:
                raise ValueError(f"Invalid evolutionary phase: {phase}")

        # Correct the checkpoint age
        real_age = model["age"] + offset

        # Find the corresponding location in the combined evolution
        arg = np.argmin(np.abs(star.age - real_age))

        model["age"] = star.age[arg]
        model["real_R"] = 10 ** star.log_R[arg]
        model["M"] = star.mass[arg]
        model["phase"] = phase

    models_dict = dict(sorted(models_dict.items(), key=lambda item: item[1]["age"]))
    return models_dict


# %%
star = get_star(m=1.8)

single_star_dir = (
    "/home/koen/master-internship/mesa-models/single-stars/z0.00557/completed/M1.800/"
)

models = get_model_dict(single_star_dir)

for name, model in models.items():
    print(
        name,
        f"age = {model['age']:.4f} yr",
        f"R = {model['real_R']:.2f} Rsun",
        f"TP = {model['TP']}",
    )


# %%
import matplotlib
from matplotlib.patches import ConnectionPatch

width_ratios = [0.75, 0.75, 1.5, 0.75, 0.75, 2.25]
fig, axs = plt.subplots(
    1,
    6,
    sharey=True,
    figsize=set_size(thesis, height=0.35),
    constrained_layout=True,
    width_ratios=width_ratios,
)

phases = [0, star.nzams, star.ntams, star.nzacheb, star.ntacheb, star.ntpagb, -1]
for i in range(len(phases) - 1):
    axs[i].plot(
        (star.age[phases[i] : phases[i + 1]] - star.age[phases[i]]) / 1e6,
        star.log_R[phases[i] : phases[i + 1]],
        c="C9",
        linewidth=1,
        zorder=-1,
    )
    print((star.age[phases[i + 1]] - star.age[phases[i]]) / 1e6)
    axs[i].set_xlim(
        -0.05 / width_ratios[i] * (star.age[phases[i + 1]] - star.age[phases[i]]) / 1e6,
        (1 + 0.05 / width_ratios[i])
        * (star.age[phases[i + 1]] - star.age[phases[i]])
        / 1e6,
    )
    # axs[i].set_xlim(star.age[phases[i]], star.age[phases[i+1]])
    axs[i].axhline(1, c="C9", zorder=-100, linewidth=0.75)
    axs[i].axhline(2, c="C9", zorder=-100, linewidth=0.75)
    for name, model in models.items():
        if model["age"] > 100:
            if (
                model["age"] / 1e6 - (star.age[phases[i]]) / 1e6 > 0
                and model["age"] / 1e6 - (star.age[phases[i]]) / 1e6
                <= (star.age[phases[i + 1]] - star.age[phases[i]]) / 1e6
            ):
                axs[i].scatter(
                    model["age"] / 1e6 - (star.age[phases[i]]) / 1e6,
                    np.log10(model["real_R"]),
                    c="k",
                    s=10,
                    zorder=100,
                    edgecolor="w",
                    linewidth=0.75 / 2,
                )


axs[0].set_xticks([0, 11.4], ["0", "11.4"])
axs[1].set_xticks([0, 1084])
axs[2].set_xticks([0, 60, 120])
axs[3].set_xticks([0, 102])
axs[4].set_xticks([0, 9.6], ["0", "9.6"])
axs[5].set_xticks([0, 0.8, 1.6], ["0", "0.8", "1.6"])

for i, ax in enumerate(axs):
    if i != 0:
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", left=False, labelleft=False)
    else:
        ax.spines[["right", "top"]].set_visible(False)

axs[0].set_ylim(0)

axs[0].set_ylabel("$\log (R/R_\\odot)$")
axs[0].text(0.5, 1, "pre--MS", ha="center", va="top", transform=axs[0].transAxes)
axs[1].text(0.5, 1, "MS", ha="center", va="top", transform=axs[1].transAxes)
axs[2].text(0.5, 1, "RGB", ha="center", va="top", transform=axs[2].transAxes)
axs[3].text(0.5, 1, "CHeB", ha="center", va="top", transform=axs[3].transAxes)
axs[4].text(0.5, 1, "E--AGB", ha="center", va="top", transform=axs[4].transAxes)
axs[5].text(0.5, 1, "TP--AGB", ha="center", va="top", transform=axs[5].transAxes)

fig.supxlabel("Stellar phase age (Myr)", fontsize=10)


from matplotlib.patches import ConnectionPatch

con = ConnectionPatch(
    xyA=(axs[0].get_xlim()[0], 1),
    xyB=(axs[5].get_xlim()[1], 1),
    coordsA="data",
    coordsB="data",
    axesA=axs[0],
    axesB=axs[5],
    color="C9",
    linestyle=(0, (1, 2.57)),
    clip_on=False,
    linewidth=0.75,
    zorder=-1000,
)

con2 = ConnectionPatch(
    xyA=(axs[0].get_xlim()[0], 2),
    xyB=(axs[5].get_xlim()[1], 2),
    coordsA="data",
    coordsB="data",
    axesA=axs[0],
    axesB=axs[5],
    color="C9",
    linestyle=(0, (1, 2.57)),
    clip_on=False,
    linewidth=0.75,
    zorder=-1000,
)

con3 = ConnectionPatch(
    xyA=(axs[0].get_xlim()[0], 0),
    xyB=(axs[5].get_xlim()[1], 0),
    coordsA="data",
    coordsB="data",
    axesA=axs[0],
    axesB=axs[5],
    color="C9",
    linestyle=(0, (1, 2.57)),
    clip_on=False,
    linewidth=0.75,
    zorder=-1000,
)

fig.add_artist(con)
fig.add_artist(con2)
fig.add_artist(con3)

plt.savefig("/home/koen/LaTeX-setup/plots/thesis-app-6.pgf", format="pgf")
plt.show()
plt.close()
# %%
