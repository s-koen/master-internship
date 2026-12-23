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

# %%


grid = MesaGrid("/home/koen/master-internship/mesa-models/grid-delta-2026-12-22/")
grid2 = MesaGrid("/home/koen/master-internship/mesa-models/grid-q-2026-12-18/")

# %%

fig, axs = plt.subplots(
    1, 2, sharex=True, figsize=set_size(thesis, height=0.5), constrained_layout=True
)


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
    axs[0].scatter(2.272008e9 + 2.5, 501.5, c=color, zorder=1e6, s=15)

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
    axs[0].scatter(2.27200794e9 + 1.6, 413.8, c=color, zorder=1e6, s=15)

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
    axs[0].scatter(2.27200793e9 + 1.6, 388.9, c=color, zorder=1e6, s=15)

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
    axs[0].scatter(2.27200792e9 + 0.9, 354.8, c=color, zorder=1e6, s=15)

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
    axs[0].scatter(2.2720079e9 + 2.4, 274.16, c=color, zorder=1e6, s=15)


axs[0].scatter(2.2720078e9 + 30, 430, c="C9", zorder=1e6, s=15)
axs[0].set_xlim(2272007577.0286903, 2272008488.1528425)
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

axs[0].text(
    2.2720082e9 + 30,
    1000,
    "test",
    fontsize=8,
    bbox=dict(boxstyle="square", ec="w", fc="w", pad=0),
    ha="center",
    va="center",
)

for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
# plt.savefig("/home/koen/LaTeX-setup/plots/thesis-q.pgf", format="pgf")
plt.show()
plt.close()


# %%

norm = plt.Normalize(0.05, 0.4)
cmap = Colormap("tol:sunset_discrete_r").to_mpl()
# color = cmap(norm(x))


delta = 0.05
offset = 130
for r in grid.filter(delta=delta, R=576):
    plt.plot(r.age + offset, r.rl_1, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.R, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.binary_separation, c=cmap(norm(delta)))

delta = 0.15
offset = 240
for r in grid.filter(delta=delta, R=578):
    print(r.params["R"])
    plt.plot(r.age + offset, r.rl_1, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.R, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.binary_separation, c=cmap(norm(delta)))

delta = 0.2
offset = +305
for r in grid.filter(delta=delta, R=578):
    print(r.params["R"])
    plt.plot(r.age + offset, r.rl_1, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.R, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.binary_separation, c=cmap(norm(delta)))

delta = 0.25
offset = +302
for r in grid.filter(delta=delta, R=578):
    print(r.params["R"])
    plt.plot(r.age + offset, r.rl_1, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.R, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.binary_separation, c=cmap(norm(delta)))

delta = 0.30
offset = +302
for r in grid.filter(delta=delta):
    print(r.params["R"], "a")
    plt.plot(r.age + offset, r.rl_1, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.R, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.binary_separation, c=cmap(norm(delta)))

delta = 0.35
offset = +302
for r in grid.filter(delta=delta):
    print(r.params["R"], "a")
    plt.plot(r.age + offset, r.rl_1, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.R, c=cmap(norm(delta)))
    plt.plot(r.age + offset, r.binary_separation, c=cmap(norm(delta)))


# delta = 0.4
# offset=+58
# for r in grid.filter(delta=delta, R=579):
#     print(r.params["R"])
#     plt.plot(r.age+offset, r.rl_1, c=cmap(norm(delta)))
#     plt.plot(r.age+offset, r.R, c=cmap(norm(delta)))
#     plt.plot(r.age+offset, r.binary_separation, c=cmap(norm(delta)))

# delta = 0.25
# for r in grid.filter(delta=delta):
#     plt.plot(r.age, r.rl_1, c=cmap(norm(delta)))
#
# delta = 0.3
# for r in grid.filter(delta=delta):
#     plt.plot(r.age, r.rl_1, c=cmap(norm(delta)))
#
# delta = 0.4
# for r in grid.filter(delta=delta):
#     plt.plot(r.age, r.rl_1, c=cmap(norm(delta)))


for r in grid2.filter(q=0.9, R=577):
    plt.plot(r.age, r.rl_1, c="k")
    plt.plot(r.age, r.R, c="k")
    plt.plot(r.age, r.binary_separation, c="k")

plt.axvline(67 + 2.2720081e9, c="C9", zorder=-1, linewidth=0.75)

plt.xlim(2272007448.565794, 2272009488.902237)
plt.ylim(156.2122320152524, 1800.396237528162)
plt.yscale("log")
plt.show()
# %%
