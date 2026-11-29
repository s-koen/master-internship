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

sys.path.insert(1, "/home/koen/master-internship/")
MASTER = "/home/koen/master-internship/mesa-models/"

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

from scipy.interpolate import griddata
# %%

with open(
    f"/home/koen/master-internship/scripts/w39/cache/df2.pkl",
    "rb",
) as f:
    df_results = pickle.load(f)


import numpy as np
import pandas as pd

# %%


subset = df_results[
    (np.abs(df_results["eps"] - 0.1) < 0.01) & (df_results["wind"] == "Saladino") & (np.isclose(df_results["qi"], 0.8))
]

print(subset)

norm = TwoSlopeNorm(
    vcenter=0.25,
    vmin=np.min(subset["s"]),
    vmax=np.max(subset["s"]),
)


fig, axs = plt.subplots(
    1,
    1,
    sharex=True,
    sharey=True,
    figsize=set_size(column, height=1.5),
    constrained_layout=True,
)


s_grid = subset.pivot(
    index="m1i",
    columns="p_init",
    values="s",
)

im = axs.pcolormesh(
    s_grid.columns,
    s_grid.index,
    s_grid.values,
    norm=norm,
    cmap="coolwarm",
    rasterized=True,
)

axs.set_xscale("log")
# ax.set_yscale("log")

cb = fig.colorbar(
    im,
    ax=axs,
    label=r"$[\mathrm{s}/\mathrm{Fe}]$",
    orientation="horizontal",
    location="top",
)
cb.ax.set_xscale("linear")


axs.spines[["right", "top"]].set_visible(False)

fig.supxlabel("$R_\\textrm{RL}$ ($R_\\odot$)", fontsize=10)
fig.supylabel("$M_\\textrm{TPAGB,i}$ ($M_\\odot$)", fontsize=10)
# plt.savefig(
#     "/home/koen/LaTeX-setup/plots/w36-R-M-s-q-panels.pgf", format="pgf", dpi=600
# )
plt.show()
plt.close()

# %%

print(np.unique(df_results["qi"]))
levels = 30
subset = df_results[
    (np.abs(df_results["eps"] - 0.1) < 0.01) & (df_results["wind"] == "Saladino") & (np.isclose(df_results["qi"], 0.8))
]


fig, axs = plt.subplots(
    1,
    1,
    sharex=True,
    sharey=True,
    figsize=set_size(column, height=1.5),
    constrained_layout=True,
)


# extract scattered data points
x = np.log10(subset["p_init"].to_numpy())
y = subset["m1i"].to_numpy()
# z = subset["a_final"].to_numpy() / subset["a_init"].to_numpy() * subset["rlof_tpagb"].to_numpy()
z = subset["a_init"].to_numpy()
z = np.concatenate(z).astype(float)
z = subset["a_final"]

stars = {}
for mi in np.arange(1,3.1,0.1):
    stars[f"{mi:.1f}"] = get_star(m = mi)


zz = []
for i,zi in enumerate(z):
    max_R = 10**np.nanmax(stars[f"{y[i]:.1f}"].log_R)
    zz.append(zi / max_R)

z = zz
z = np.array(z)> 1

z = subset["s"] * z

z = subset["rlof_tpagb"] * z

# interpolation grid
xi = np.linspace(x.min(), x.max(), 1000)
yi = np.linspace(y.min(), y.max(), 1000)
X, Y = np.meshgrid(xi, yi)

# interpolate
Z = griddata(
    (x, y),
    z,
    (X, Y),
    method="linear",
)

# plt.scatter(
#     x,
#     y,
#     c=z,
#     cmap="viridis",
#     zorder=1000,
#     edgecolor="w",
#     linewidth=0.75 / 2,
#     s=15,
#     marker="s",
# )

c = axs.contourf(
    X,
    Y,
    Z,
    levels=levels,
    cmap="viridis",
    # norm=norm,
    zorder=-20,
    vmin=min(z),
    vmax=max(z),
)
axs.set_rasterization_zorder(-10)
axs.contour(X, Y, Z, levels=levels, colors="w", linewidths=0.75 / 2, zorder=-11)

plt.colorbar(c)
# for x in [1.4,1.8,2.2,2.6,3.0]:
#     plt.axhline(x, c="w", alpha=0.5, linewidth=0.75/2, zorder=100)

axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="x", which="minor")
axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="y", which="major")



axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
# plt.savefig("/home/koen/LaTeX-setup/plots/.pgf", format="pgf")
plt.show()
plt.close()
# %%

    qss = np.linspace(0.1, 1.0, 19)
    print(qss)
# %%

levels = 30
subset = df_results[
    (np.abs(df_results["eps"] - 0.1) < 0.01) & (df_results["wind"] == "Saladino") & (np.isclose(df_results["qi"], 0.8))
]


fig, axs = plt.subplots(
    1,
    1,
    sharex=True,
    sharey=True,
    figsize=set_size(column, height=1.5),
    constrained_layout=True,
)


# extract scattered data points
x = np.log10(subset["p_init"].to_numpy())
y = subset["m1i"].to_numpy()
z = subset["delta_m_rlof"].to_numpy()

# interpolation grid
xi = np.linspace(x.min(), x.max(), 1000)
yi = np.linspace(y.min(), y.max(), 1000)
X, Y = np.meshgrid(xi, yi)

# interpolate
Z = griddata(
    (x, y),
    z,
    (X, Y),
    method="linear",
)

plt.scatter(
    x,
    y,
    c=z,
    cmap="viridis",
    zorder=1000,
    edgecolor="w",
    linewidth=0.75 / 2,
    s=15,
    marker="s",
)

c = axs.contourf(
    X,
    Y,
    Z,
    levels=levels,
    cmap="viridis",
    # norm=norm,
    zorder=-20,
    extend="both"
)
axs.set_rasterization_zorder(-10)
axs.contour(X, Y, Z, levels=levels, colors="w", linewidths=0.75 / 2, zorder=-11)

# for x in [1.4,1.8,2.2,2.6,3.0]:
#     plt.axhline(x, c="w", alpha=0.5, linewidth=0.75/2, zorder=100)

axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="x", which="minor")
axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="y", which="major")



axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
# plt.savefig("/home/koen/LaTeX-setup/plots/.pgf", format="pgf")
plt.show()
plt.close()

# %%

levels = 20
subset = df_results[
    (np.abs(df_results["eps"] - 0.1) < 0.01) & (df_results["wind"] == "Saladino") & (np.isclose(df_results["qi"], 0.8))
]


fig, axs = plt.subplots(
    1,
    1,
    sharex=True,
    sharey=True,
    figsize=set_size(column, height=1.5),
    constrained_layout=True,
)


# extract scattered data points
x = np.log10(subset["p_init"].to_numpy())
y = subset["m1i"].to_numpy()
z = subset["m2f"].to_numpy() - subset["m2_rlof"].to_numpy()

# interpolation grid
xi = np.linspace(x.min(), x.max(), 1000)
yi = np.linspace(y.min(), y.max(), 1000)
X, Y = np.meshgrid(xi, yi)

# interpolate
Z = griddata(
    (x, y),
    z,
    (X, Y),
    method="linear",
)

plt.scatter(
    x,
    y,
    c=z,
    cmap="viridis",
    zorder=1000,
    edgecolor="w",
    linewidth=0.75 / 2,
    s=15,
    marker="s",
)

c = axs.contourf(
    X,
    Y,
    Z,
    levels=levels,
    cmap="viridis",
    # norm=norm,
    zorder=-20,
    extend="both"
)
axs.set_rasterization_zorder(-10)
axs.contour(X, Y, Z, levels=levels, colors="w", linewidths=0.75 / 2, zorder=-11)

# for x in [1.4,1.8,2.2,2.6,3.0]:
#     plt.axhline(x, c="w", alpha=0.5, linewidth=0.75/2, zorder=100)

axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="x", which="minor")
axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="y", which="major")



axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
# plt.savefig("/home/koen/LaTeX-setup/plots/.pgf", format="pgf")
plt.show()
plt.close()
# %%

levels = 20
subset = df_results[
    (np.abs(df_results["eps"] - 0.1) < 0.01) & (df_results["wind"] == "Saladino") & (np.isclose(df_results["qi"], 0.8))
]


fig, axs = plt.subplots(
    1,
    1,
    sharex=True,
    sharey=True,
    figsize=set_size(column, height=1.5),
    constrained_layout=True,
)


# extract scattered data points
x = np.log10(subset["p_init"].to_numpy())
y = subset["m1i"].to_numpy()
z = subset["eps_actual"].to_numpy()

# interpolation grid
xi = np.linspace(x.min(), x.max(), 1000)
yi = np.linspace(y.min(), y.max(), 1000)
X, Y = np.meshgrid(xi, yi)

# interpolate
Z = griddata(
    (x, y),
    z,
    (X, Y),
    method="linear",
)

plt.scatter(
    x,
    y,
    c=z,
    cmap="viridis",
    zorder=1000,
    edgecolor="w",
    linewidth=0.75 / 2,
    s=15,
    marker="s",
)

c = axs.contourf(
    X,
    Y,
    Z,
    levels=levels,
    cmap="viridis",
    # norm=norm,
    zorder=-20,
    extend="both"
)
axs.set_rasterization_zorder(-10)
axs.contour(X, Y, Z, levels=levels, colors="w", linewidths=0.75 / 2, zorder=-11)

plt.colorbar()
# for x in [1.4,1.8,2.2,2.6,3.0]:
#     plt.axhline(x, c="w", alpha=0.5, linewidth=0.75/2, zorder=100)

axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="x", which="minor")
axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="y", which="major")



axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
# plt.savefig("/home/koen/LaTeX-setup/plots/.pgf", format="pgf")
plt.show()
plt.close()
# %%

levels = 20
subset = df_results[
    (np.abs(df_results["eps"] - 0.1) < 0.01) & (df_results["wind"] == "Saladino") & (np.isclose(df_results["qi"], 0.8))
]


fig, axs = plt.subplots(
    1,
    1,
    sharex=True,
    sharey=True,
    figsize=set_size(column, height=1.5),
    constrained_layout=True,
)


# extract scattered data points
x = np.log10(subset["p_init"].to_numpy())
y = subset["m1i"].to_numpy()
z = subset["beta"].to_numpy()

# interpolation grid
xi = np.linspace(x.min(), x.max(), 1000)
yi = np.linspace(y.min(), y.max(), 1000)
X, Y = np.meshgrid(xi, yi)

# interpolate
Z = griddata(
    (x, y),
    z,
    (X, Y),
    method="linear",
)

plt.scatter(
    x,
    y,
    c=z,
    cmap="viridis",
    zorder=1000,
    edgecolor="w",
    linewidth=0.75 / 2,
    s=15,
    marker="s",
)

c = axs.contourf(
    X,
    Y,
    Z,
    levels=levels,
    cmap="viridis",
    # norm=norm,
    zorder=-20,
    extend="both"
)
axs.set_rasterization_zorder(-10)
axs.contour(X, Y, Z, levels=levels, colors="w", linewidths=0.75 / 2, zorder=-11)

plt.colorbar()
# for x in [1.4,1.8,2.2,2.6,3.0]:
#     plt.axhline(x, c="w", alpha=0.5, linewidth=0.75/2, zorder=100)

axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="x", which="minor")
axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="y", which="major")



axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
# plt.savefig("/home/koen/LaTeX-setup/plots/.pgf", format="pgf")
plt.show()
plt.close()
# %%

df_results.columns
# %%

levels = 30
subset = df_results[
    (np.abs(df_results["eps"] - 0.1) < 0.01) & (df_results["wind"] == "Saladino") & (np.isclose(df_results["qi"], 0.8))
]


fig, axs = plt.subplots(
    1,
    1,
    sharex=True,
    sharey=True,
    figsize=set_size(column, height=1.5),
    constrained_layout=True,
)


# extract scattered data points
x = np.log10(subset["p_init"].to_numpy())
y = subset["m1i"].to_numpy()
z = subset["m2f"].to_numpy() / subset["m1f"].to_numpy()

# interpolation grid
xi = np.linspace(x.min(), x.max(), 1000)
yi = np.linspace(y.min(), y.max(), 1000)
X, Y = np.meshgrid(xi, yi)

for zi in z:
    print(zi)

# interpolate
Z = griddata(
    (x, y),
    z,
    (X, Y),
    method="linear",
)

plt.scatter(
    x,
    y,
    c=z,
    cmap="viridis",
    zorder=1000,
    edgecolor="w",
    linewidth=0.75 / 2,
    s=15,
    marker="s",
)

c = axs.contourf(
    X,
    Y,
    Z,
    levels=levels,
    cmap="viridis",
    # norm=norm,
    zorder=-20,
    vmin=min(z),
    vmax=max(z),
)

plt.colorbar()
axs.set_rasterization_zorder(-10)
axs.contour(X, Y, Z, levels=levels, colors="w", linewidths=0.75 / 2, zorder=-11)

# for x in [1.4,1.8,2.2,2.6,3.0]:
#     plt.axhline(x, c="w", alpha=0.5, linewidth=0.75/2, zorder=100)

axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="x", which="minor")
axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="y", which="major")



axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
# plt.savefig("/home/koen/LaTeX-setup/plots/.pgf", format="pgf")
plt.show()
plt.close()
# %%
print(np.unique(df_results["qi"]))
# %%

levels = 30
subset = df_results[
    (np.abs(df_results["eps"] - 0.1) < 0.01) & (df_results["wind"] == "Saladino") & (np.isclose(df_results["qi"], 0.8))
]


fig, axs = plt.subplots(
    1,
    1,
    sharex=True,
    sharey=True,
    figsize=set_size(column, height=1.5),
    constrained_layout=True,
)


# extract scattered data points
x = np.log10(subset["p_init"].to_numpy())
y = subset["m1i"].to_numpy()
z = np.log10(subset["a_min"].to_numpy()  / subset["r_max_star"].to_numpy())

# interpolation grid
xi = np.linspace(x.min(), x.max(), 1000)
yi = np.linspace(y.min(), y.max(), 1000)
X, Y = np.meshgrid(xi, yi)

for zi in z:
    print(zi)

# interpolate
Z = griddata(
    (x, y),
    z,
    (X, Y),
    method="linear",
)

plt.scatter(
    x,
    y,
    c=z,
    cmap="viridis",
    zorder=1000,
    edgecolor="w",
    linewidth=0.75 / 2,
    s=15,
    marker="s",
)

c = axs.contourf(
    X,
    Y,
    Z,
    levels=levels,
    cmap="viridis",
    # norm=norm,
    zorder=-20,
    vmin=min(z),
    vmax=max(z),
)

plt.colorbar()
axs.set_rasterization_zorder(-10)
axs.contour(X, Y, Z, levels=levels, colors="w", linewidths=0.75 / 2, zorder=-11)

# for x in [1.4,1.8,2.2,2.6,3.0]:
#     plt.axhline(x, c="w", alpha=0.5, linewidth=0.75/2, zorder=100)

axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="x", which="minor")
axs.grid(c="w", alpha=0.5, linewidth=0.75 / 2, axis="y", which="major")



axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
# plt.savefig("/home/koen/LaTeX-setup/plots/.pgf", format="pgf")
plt.show()
plt.close()
