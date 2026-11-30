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
from matplotlib.colors import LogNorm

# %%

from pathlib import Path
import pandas as pd


def load_grid(file):
    return pd.read_pickle(file)


df_results = load_grid("/home/koen/master-internship/scripts/w39/cache/df2.pkl")


import numpy as np
import pandas as pd

from scipy.interpolate import RegularGridInterpolator


def _sample_power_law(n, m_min, m_max, alpha, rng):
    """Sample from p(m) proportional to m**(-alpha)."""
    u = rng.random(n)

    if np.isclose(alpha, 1.0):
        return m_min * (m_max / m_min) ** u

    exponent = 1.0 - alpha
    return (m_min**exponent + u * (m_max**exponent - m_min**exponent)) ** (
        1.0 / exponent
    )


def sample_salpeter(n, m_min: float = 0.08, m_max: float = 100, rng=None):
    """
    Sample stellar masses from the Salpeter (1955) IMF.
    """
    if rng is None:
        rng = np.random.default_rng()

    return _sample_power_law(n, m_min, m_max, alpha=2.35, rng=rng)


def build_interpolator(df, eps, wind, quantity):
    """
    Build a trilinear interpolator for one outcome quantity
    at a fixed mass-transfer efficiency.

    Values outside the grid are evaluated at the nearest grid boundary.
    """

    data = df[np.isclose(df["eps"], eps) & (df["wind"] == wind)].copy()

    data["logP"] = np.log10(data["p_init"])

    axes = (
        np.sort(data["m1i"].unique()),
        np.sort(data["qi"].unique()),
        np.sort(data["logP"].unique()),
    )

    index = pd.MultiIndex.from_product(
        axes,
        names=["m1i", "qi", "logP"],
    )

    values = (
        data.set_index(["m1i", "qi", "logP"])[quantity]
        .reindex(index)
        .to_numpy()
        .reshape(tuple(len(axis) for axis in axes))
    )

    interpolator = RegularGridInterpolator(
        axes,
        values,
        method="linear",
        bounds_error=False,
        fill_value=None,
    )

    def interpolate(points):
        points = np.asarray(points)
        points = np.clip(
            points,
            [axis[0] for axis in axes],
            [axis[-1] for axis in axes],
        )
        return interpolator(points)

    return interpolate


df = df_results
interpolators = {
    eps: {
        wind: {
            quantity: build_interpolator(df, eps, wind, quantity)
            for quantity in [
                "ba",
                "hs",
                "ls",
                "s",
                "m_env_rlof",
                "m_star_rlof",
                "rlof_tpagb",
                # "m1i",
                # "p_init",
                "m2f",
                "p_final",
                "a_min",
                "r_max_star",
                "r_max_thus_far",
                "r_star_rlof",
            ]
        }
        for wind in ["fast", "BHL", "Saladino"]
    }
    for eps in [0, 0.1, 0.2, 0.3, 0.4]
}

n_repeat = 1000
chunk_size = 1_000_000

bins = 30


H_bins = np.zeros((bins, bins), dtype=np.int64)
H_trips = np.zeros((bins, bins), dtype=np.int64)
H_quads = np.zeros((bins, bins), dtype=np.int64)


with open(
    f"/home/koen/master-internship/scripts/w36/cache/q-dump.pkl",
    "rb",
) as f:
    qq_bins = np.array(pickle.load(f)).flatten()

with open(
    f"/home/koen/master-internship/scripts/w36/cache/q-trips-dump.pkl",
    "rb",
) as f:
    qq_trips = np.array(pickle.load(f)).flatten()

with open(
    f"/home/koen/master-internship/scripts/w36/cache/q-quads-dump.pkl",
    "rb",
) as f:
    qq_quads = np.array(pickle.load(f)).flatten()


with open(
    f"/home/koen/master-internship/scripts/w36/cache/m-p-dump.pkl",
    "rb",
) as f:
    mp = pickle.load(f)

mm_bins = np.array(mp["m_bins"])
pp_bins = np.array(mp["p_bins"])
mm_trips = np.array(mp["m_trips"])
pp_trips = np.array(mp["p_trips"])
mm_quads = np.array(mp["m_quads"])
pp_quads = np.array(mp["p_quads"])

# %%
import matplotlib.pyplot as plt
from cmap import Colormap

cmap = Colormap("colorcet:CET_L17").to_mpl()
# cmap = Colormap("bids:fake_parula").to_mpl()
fig, axs = plt.subplots(
    3, 3, sharex="col", figsize=set_size(column, height=0.85), constrained_layout=True
)


axs[0, 0].hist(
    mm_bins,
    bins=50,
    histtype="stepfilled",
    density=True,
    edgecolor="k",
    alpha=0.5,
    color="C9",
)
axs[1, 0].hist2d(
    np.repeat(mm_bins, 1000),
    qq_bins,
    bins=200,
    cmap=cmap,
    density=True,
    rasterized=True,
)
axs[2, 0].hist2d(
    mm_bins, np.log10(pp_bins), bins=50, rasterized=True, cmap=cmap, density=True
)
axs[2, 1].hist2d(
    qq_bins,
    np.repeat(np.log10(pp_bins), 1000),
    bins=200,
    rasterized=True,
    cmap=cmap,
    density=True,
)
axs[1, 1].hist(
    qq_bins,
    bins=200,
    histtype="stepfilled",
    density=True,
    edgecolor="k",
    alpha=0.5,
    color="C9",
)
axs[2, 2].hist(
    np.log10(pp_bins),
    bins=50,
    histtype="stepfilled",
    density=True,
    edgecolor="k",
    alpha=0.5,
    color="C9",
)

axs[0, 1].axis("off")
axs[0, 2].axis("off")
axs[1, 2].axis("off")


m_salpeter = sample_salpeter(1000000, 1, 3)
axs[0, 0].hist(m_salpeter, 100, density=True, color="k", histtype="step")
axs[0, 0].annotate(
    "Salpeter IMF",
    xy=(1.15, 1.5),
    xycoords="data",
    xytext=(15, 0),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->"),
    ha="left",
    va="center",
    fontsize=10,
)

axs[0, 0].tick_params(labelbottom=False)
axs[0, 0].set_yticks([])
axs[1, 0].tick_params(labelbottom=False)
axs[1, 1].tick_params(labelbottom=False)
axs[1, 1].set_yticks([])
axs[2, 1].tick_params(labelleft=False)
axs[2, 2].set_yticks([])

axs[1, 0].set_ylabel("$q$ ($M_2 / M_1$)")
axs[2, 0].set_ylabel("$\\textrm{log}(P / \\textrm{days})$")
axs[2, 0].set_xlabel("$M_1$ ($M_\\odot$)")
axs[2, 1].set_xlabel("$q$ ($M_2 / M_1$)")
for ax in axs.flatten():
    ax.spines[["right", "top"]].set_visible(False)
plt.xlabel("")
plt.ylabel("")
plt.savefig("/home/koen/LaTeX-setup/plots/w39-population-1.pgf", format="pgf")
plt.show()
plt.close()
# %%

s = []
pf = []
m = []
q = []
m_env = []
p = []
N = len(mm_bins)
a_min = []
r_star_rlof = []
r_max_star = []
r_max_thus_far = []
m2f = []

for i in range(0, N * n_repeat, chunk_size):

    mm = mm_bins
    pp = pp_bins
    qq = qq_bins

    print(f"{100*i / (N * n_repeat):.1f}%")
    idx = np.arange(i, min(i + chunk_size, N * n_repeat))
    j = idx // n_repeat

    points = np.column_stack(
        (
            mm[j],
            qq[idx],
            np.log10(pp[j]),
        )
    ).astype(np.float32)

    args = np.where(qq[idx] > 0.1)

    mask1 = interpolators[0.1]["Saladino"]["rlof_tpagb"](points[args]) > 0.5

    ss = interpolators[0.1]["Saladino"]["s"](points[args])
    pff = interpolators[0.1]["Saladino"]["p_final"](points[args])
    a_mins = interpolators[0.1]["Saladino"]["a_min"](points[args])
    r_star_rlofs = interpolators[0.1]["Saladino"]["r_star_rlof"](points[args])
    r_max_stars = interpolators[0.1]["Saladino"]["r_max_star"](points[args])
    r_max_thus_fars = interpolators[0.1]["Saladino"]["r_max_thus_far"](points[args])
    m2fs = interpolators[0.1]["Saladino"]["m2f"](points[args])
    s.append(np.array(ss[mask1]))
    pf.append(np.array(pff[mask1]))
    a_min.append(np.array(a_mins[mask1]))
    r_star_rlof.append(np.array(r_star_rlofs[mask1]))
    r_max_star.append(np.array(r_max_stars[mask1]))
    r_max_thus_far.append(np.array(r_max_thus_fars[mask1]))
    m2f.append(np.array(m2fs[mask1]))
    m.append(np.array(mm[j][args][mask1]))
    q.append(np.array(qq[idx][args][mask1]))
    p.append(np.array(np.log10(pp[j])[args][mask1]))
    mm_env = interpolators[0.1]["Saladino"]["m_env_rlof"](points[args])
    m_env.append(np.array(mm_env[mask1]))


s_bins = np.concatenate(s)
m_bins = np.concatenate(m)
q_bins = np.concatenate(q)
p_bins = np.concatenate(p)
pf_bins = np.log10(np.concatenate(pf))
m_env_bins = np.concatenate(m_env)
a_min_bins = np.concatenate(a_min)
r_star_rlof_bins = np.concatenate(r_star_rlof)
r_max_star_bins = np.concatenate(r_max_star)
r_max_thus_far_bins = np.concatenate(r_max_thus_far)
m2f_bins = np.concatenate(m2f)


# %%

fig, axs = plt.subplots(
    1,
    3,
    sharex=True,
    figsize=set_size(full, height=0.4),
    constrained_layout=True,
    sharey=True,
)


cmap = Colormap("colorcet:CET_L17").to_mpl()

pppp = p_bins[a_min_bins > r_max_thus_far_bins]
ss = s_bins[a_min_bins > r_max_thus_far_bins]
pfpf = pf_bins[a_min_bins > r_max_thus_far_bins]

bins = [np.linspace(2, 4.35, 150), np.linspace(-2, 4.35, 150)]
axs[0].hist2d(
    p_bins,
    pf_bins,
    bins=bins,
    norm=LogNorm(vmin=100, vmax=50000),
    cmap=cmap,
    rasterized=True,
)

axs[1].hist2d(
    pppp,
    pfpf,
    bins=bins,
    norm=LogNorm(vmin=100, vmax=50000),
    cmap=cmap,
    rasterized=True,
)

c = axs[2].hist2d(
    pppp[ss > 0.25],
    pfpf[ss > 0.25],
    bins=bins,
    norm=LogNorm(vmin=100, vmax=50000),
    cmap=cmap,
    rasterized=True,
)

# axs[2].hist2d(
#     pppp[ss > 0.25],
#     pfpf[ss > 0.25],
#     bins=150,
#     norm=LogNorm(vmin=100, vmax=5000),
#     cmap=cmap,
#     rasterized=True,
# )

axs[2].plot([0.0001, 100000], [0.0001, 100000], c="k", linewidth=0.75, alpha=0.25)
axs[1].plot([0.0001, 100000], [0.0001, 100000], c="k", linewidth=0.75, alpha=0.25)
axs[0].plot([0.0001, 100000], [0.0001, 100000], c="k", linewidth=0.75, alpha=0.25)

plt.xlim(2, 4.35)
plt.ylim(-2, 4.35)

axs[0].set_title("All RLOF binaries")
axs[1].set_title("Contact binaries removed")
axs[2].set_title("[s/Fe] $> 0.25$\nContact binaries removed")
plt.colorbar(c[-1], ax=axs, label="Counts")

for ax in axs:
    ax.grid(c="k", alpha=0.25, linewidth=0.75)
axs[1].set_xlabel("$\\textrm{log}(P_\\textrm{i} / \\textrm{days})$")
axs[0].set_ylabel("$\\textrm{log}(P_\\textrm{f} / \\textrm{days})$")
plt.savefig("/home/koen/LaTeX-setup/plots/w39-pipf.pgf", format="pgf")
plt.show()
plt.close()

# %%

ss = s_bins[a_min_bins > r_star_rlof_bins]
pfpf = pf_bins[a_min_bins > r_star_rlof_bins]

plt.hist2d(
    pfpf[np.isfinite(pfpf)],
    ss[np.isfinite(ss)],
    bins=150,
    norm=LogNorm(vmin=1, vmax=20000),
    cmap=cmap,
    rasterized=True,
)
plt.show()


# %%

pppp = p_bins[a_min_bins > r_star_rlof_bins]

bins = np.linspace(-4, 5, 200)

plt.hist(p_bins[s_bins > 0.25], bins=bins, histtype="step")
plt.hist(pf_bins[s_bins > 0.25], bins=bins, histtype="step", zorder=1000)


pfpf = pf_bins[a_min_bins > r_star_rlof_bins]
ss = s_bins[a_min_bins > r_star_rlof_bins]
pfpfpf = pfpf[ss > 0.25]
plt.hist(pfpfpf, bins=bins, histtype="step")

pfpf = pf_bins[a_min_bins > r_max_thus_far_bins]
ss = s_bins[a_min_bins > r_max_thus_far_bins]
pfpfpf = pfpf[ss > 0.25]
plt.hist(pfpfpf, bins=bins, histtype="step")

pfpf = pf_bins[a_min_bins > r_max_star_bins]
ss = s_bins[a_min_bins > r_max_star_bins]
pfpfpf = pfpf[ss > 0.25]
plt.hist(pfpfpf, bins=bins, histtype="step")

plt.xlim(0, 5)

plt.show()

# %%

bins = np.linspace(0, 1000, 100)
print(len(r_star_rlof_bins[s_bins > 0.25]))
print(len(r_max_thus_far_bins[s_bins > 0.25]))
plt.hist(r_star_rlof_bins[s_bins > 0.25], bins=bins, histtype="step")
plt.hist(r_max_thus_far_bins[s_bins > 0.25], bins=bins, histtype="step")
plt.hist(r_max_star_bins[s_bins > 0.25], bins=bins, histtype="step")

plt.show()
# %%

bins = np.linspace(0, 3, 200)
plt.hist(r_star_rlof_bins / r_max_thus_far_bins, bins=bins, histtype="step")
plt.hist(r_star_rlof_bins / r_max_star_bins, bins=bins, histtype="step")

plt.show()

# %%

bins = np.linspace(0, 5000, 100)
plt.hist(a_min_bins[s_bins > 0.25], bins=bins, histtype="step")
plt.hist(r_star_rlof_bins[s_bins > 0.25], bins=bins, histtype="step")
plt.hist(r_max_thus_far_bins[s_bins > 0.25], bins=bins, histtype="step")
plt.show()
# %%

plt.hist2d(q_bins[s_bins > 0.25], pf_bins[s_bins > 0.25], bins=150, cmap="magma")
plt.show()
# %%

plt.gca().set_facecolor("k")
plt.hist2d(
    q_bins[s_bins > 0.25],
    a_min_bins[s_bins > 0.25] / r_star_rlof_bins[s_bins > 0.25],
    bins=150,
    cmap="magma",
    range=[[0, 1], [0, 4]],
    norm=LogNorm(vmin=1000, vmax=100000),
)
plt.show()
# %%

plt.gca().set_facecolor("k")
plt.hist2d(
    q_bins[s_bins > 0.25],
    a_min_bins[s_bins > 0.25] / r_max_star_bins[s_bins > 0.25],
    bins=150,
    cmap="magma",
    range=[[0, 1], [0, 4]],
    norm=LogNorm(vmin=1000, vmax=100000),
)
plt.show()

# %%

cmap = Colormap("colorcet:CET_L17").to_mpl()

fig, axs = plt.subplots(
    1, 3, sharey=True, figsize=set_size(full), constrained_layout=True
)

# for ax in axs:
#     ax.set_facecolor("k")

axs[0].hist2d(
    q_bins[s_bins > 0.25],
    a_min_bins[s_bins > 0.25] / r_star_rlof_bins[s_bins > 0.25],
    bins=150,
    cmap=cmap,
    range=[[0, 1], [0, 4]],
    norm=LogNorm(vmin=100, vmax=100000),
    rasterized=True,
)

axs[0].axhline(1, c="k", alpha=0.25, linewidth=0.75)
axs[0].axvline(0.4365, c="k", alpha=0.25, linewidth=0.75)
axs[0].set_xticks([0.1, 0.4365, 1], ["0.1", "0.44", "1"])
axs[0].set_title("$R_\\textrm{star}$ = $R_\\textrm{star}$ at RLOF")


c = axs[1].hist2d(
    q_bins[s_bins > 0.25],
    a_min_bins[s_bins > 0.25] / r_max_thus_far_bins[s_bins > 0.25],
    bins=150,
    cmap=cmap,
    range=[[0, 1], [0, 4]],
    norm=LogNorm(vmin=1000, vmax=100000),
    rasterized=True,
    edgecolor="k",
    linewidth=0,
)

axs[1].axhline(1, c="k", alpha=0.25, linewidth=0.75)
axs[1].axvline(0.4365, c="k", alpha=0.25, linewidth=0.75)
axs[1].set_xticks([0.1, 0.4365, 1], ["0.1", "0.44", "1"])
axs[1].set_title("$R_\\textrm{star}$ = $\\textrm{max} (R_\\textrm{star})$ up to RLOF")


axs[2].hist2d(
    q_bins[s_bins > 0.25],
    a_min_bins[s_bins > 0.25] / r_max_star_bins[s_bins > 0.25],
    bins=150,
    cmap=cmap,
    range=[[0, 1], [0, 4]],
    norm=LogNorm(vmin=1000, vmax=100000),
    rasterized=True,
)

axs[2].axhline(1, c="k", alpha=0.25, linewidth=0.75)
axs[2].set_xticks([0.1, 0.5, 1], ["0.1", "0.5", "1"])
axs[2].set_title("$R_\\textrm{star}$ = $\\textrm{max} (R_\\textrm{star})$")

fig.colorbar(
    c[-1],
    extend="both",
    location="top",
    orientation="horizontal",
    ax=axs[1],
    label="Counts",
)


axs[1].set_xlabel("$q$")
axs[0].set_ylabel("$\\textrm{min}(a) / R_\\textrm{star}$")
plt.savefig("/home/koen/LaTeX-setup/plots/w40-a_min-R.pgf", format="pgf", dpi=600)
plt.show()
plt.close()
# %%

cmap = Colormap("colorcet:CET_L17").to_mpl()

fig, axs = plt.subplots(
    1, 3, sharey=True, figsize=set_size(full), constrained_layout=True
)

# for ax in axs:
#     ax.set_facecolor("k")

axs[0].hist2d(
    pf_bins[s_bins > 0.25],
    a_min_bins[s_bins > 0.25] / r_star_rlof_bins[s_bins > 0.25],
    bins=150,
    cmap=cmap,
    range=[[2, 5], [0, 4]],
    norm=LogNorm(vmin=1000, vmax=100000),
    rasterized=True,
)

# axs[0].axhline(1, c="k", alpha=0.25, linewidth=0.75)
# axs[0].axvline(0.4365, c="k", alpha=0.25, linewidth=0.75)
# axs[0].set_xticks([0.1, 0.4365, 1], ["0.1", "0.44", "1"])
axs[0].set_title("$R_\\textrm{star}$ = $R_\\textrm{star}$ at RLOF")


c = axs[1].hist2d(
    pf_bins[s_bins > 0.25],
    a_min_bins[s_bins > 0.25] / r_max_thus_far_bins[s_bins > 0.25],
    bins=150,
    cmap=cmap,
    range=[[2, 5], [0, 4]],
    norm=LogNorm(vmin=1000, vmax=100000),
    rasterized=True,
    edgecolor="k",
    linewidth=0,
)

# axs[1].axhline(1, c="k", alpha=0.25, linewidth=0.75)
# axs[1].axvline(0.4365, c="k", alpha=0.25, linewidth=0.75)
# axs[1].set_xticks([0.1, 0.4365, 1], ["0.1", "0.44", "1"])
axs[1].set_title("$R_\\textrm{star}$ = $\\textrm{max} (R_\\textrm{star})$ up to RLOF")


axs[2].hist2d(
    pf_bins[s_bins > 0.25],
    a_min_bins[s_bins > 0.25] / r_max_star_bins[s_bins > 0.25],
    bins=150,
    cmap=cmap,
    range=[[2, 5], [0, 4]],
    norm=LogNorm(vmin=1000, vmax=100000),
    rasterized=True,
)

# axs[2].axhline(1, c="k", alpha=0.25, linewidth=0.75)
# axs[2].set_xticks([0.1, 0.5, 1], ["0.1", "0.5", "1"])
axs[2].set_title("$R_\\textrm{star}$ = $\\textrm{max} (R_\\textrm{star})$")

fig.colorbar(
    c[-1],
    extend="both",
    location="top",
    orientation="horizontal",
    ax=axs[1],
    label="Counts",
)


axs[1].set_xlabel("$q$")
axs[0].set_ylabel("$\\textrm{min}(a) / R_\\textrm{star}$")
# plt.savefig("/home/koen/LaTeX-setup/plots/w40-a_min-R.pgf", format="pgf", dpi=600)
plt.show()
plt.close()

# %%


pfpf = pf_bins[a_min_bins > r_star_rlof_bins]
ss = s_bins[a_min_bins > r_star_rlof_bins]
pfpfpf = pfpf[ss > 0.25]
print(len(pfpfpf))

pfpf = pf_bins[a_min_bins > r_max_thus_far_bins]
ss = s_bins[a_min_bins > r_max_thus_far_bins]
pfpfpf = pfpf[ss > 0.25]
print(len(pfpfpf))
# %%
print(np.all(r_max_thus_far_bins >= r_star_rlof_bins))
print(np.sum(r_max_thus_far_bins < r_star_rlof_bins))

# %%
diff = r_max_thus_far_bins - r_star_rlof_bins

print("min difference:", np.nanmin(diff))
print("max difference:", np.nanmax(diff))
print("mean difference:", np.nanmean(diff))
print("fraction violating:", np.mean(diff < 0))
# %%
from scipy.interpolate import make_interp_spline

fig, axs = plt.subplots(
    1, 1, sharex=True, figsize=set_size(full), constrained_layout=True
)

bins = np.linspace(-4, 5, 200)
x = (bins[:-1] + bins[1:]) / 2

datasets = [
    p_bins[s_bins > 0.25],
    pf_bins[s_bins > 0.25],
    pf_bins[(a_min_bins > r_star_rlof_bins) & (s_bins > 0.25)],
    pf_bins[(a_min_bins > r_max_thus_far_bins) & (s_bins > 0.25)],
    pf_bins[(a_min_bins > r_max_star_bins) & (s_bins > 0.25)],
]

paramss = [
    {"zorder": 0},
    {"zorder": -10, "linewidth": 4, "alpha": 0.5},
    {"zorder": 1},
    {"zorder": 2},
    {"zorder": 4},
]
for data, params in zip(datasets, paramss):
    hist, _ = np.histogram(data, bins=bins)

    axs.plot(x, hist, **params)

axs.set_xlim(0, 5)

plt.yscale("log")
plt.ylim(10000)

plt.annotate(
    "Initial period",
    xy=(3.2, 1e6),
    xycoords="data",
    xytext=(-50, 0),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->", linewidth=0.75, color="C0"),
    fontsize=8,
    va="center",
    ha="center",
)

plt.annotate(
    "$R_\\textrm{star}$ = max($R_\\textrm{star}$)",
    xy=(2.8, 19000),
    xycoords="data",
    xytext=(-30, 0),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->", linewidth=0.75, color="C4"),
    fontsize=8,
    va="center",
    ha="right",
)

plt.annotate(
    "$R_\\textrm{star}$ = max($R_\\textrm{star}$) up to RLOF",
    xy=(2.8, 25000),
    xycoords="data",
    xytext=(-30, 0),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->", linewidth=0.75, color="C3"),
    fontsize=8,
    va="center",
    ha="right",
)

plt.annotate(
    "Final period w/o\ncontact binaries\n$R_\\textrm{star}$ = $R_\\textrm{star}$ at RLOF",
    xy=(2.8, 40000),
    xycoords="data",
    xytext=(-30, 0),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->", linewidth=0.75, color="C2"),
    fontsize=8,
    va="center",
    ha="right",
)

plt.annotate(
    "Final period",
    xy=(1, 50000),
    xycoords="data",
    xytext=(0, 30),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->", linewidth=0.75, color="C1"),
    fontsize=8,
    va="center",
    ha="center",
)

axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("$\\textrm{log}(P / \\textrm{days})$")
plt.ylabel("Counts")
plt.savefig("/home/koen/LaTeX-setup/plots/w40-periods.pgf", format="pgf")
plt.show()
plt.close()
# %%

fig, axs = plt.subplots(
    1, 1, sharex=True, figsize=set_size(column), constrained_layout=True
)

pfpf = pf_bins[a_min_bins > r_star_rlof_bins]
ss = s_bins[a_min_bins > r_star_rlof_bins]
pfpfpf = pfpf[ss > 0.25]

plt.hist2d(
    pfpf,
    ss,
    bins=150,
    cmap=cmap,
    # range=[[2, 5], [0, 4]],
    norm=LogNorm(vmin=10, vmax=20000),
    rasterized=True,
    edgecolor="k",
    linewidth=0,
)

plt.colorbar(label="Counts")

axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("$\\log(P / \\textrm{days})$")
plt.ylabel("[s/Fe]")
plt.savefig("/home/koen/LaTeX-setup/plots/w39-pf-s.pgf", format="pgf")
plt.show()
plt.close()

# %%
cmap = Colormap("colorcet:CET_L17").to_mpl()

# ss = s_bins[a_min_bins > r_star_rlof_bins]
# pfpf = pf_bins[a_min_bins > r_star_rlof_bins]
fig, axs = plt.subplots(
    1, 2, sharey=True, figsize=set_size(full, height=0.4), constrained_layout=True
)

axs[0].hist2d(
    q_bins[s_bins > 0.25],
    m2f_bins[s_bins > 0.25],
    bins=150,
    norm=LogNorm(vmin=1, vmax=8000),
    cmap=cmap,
    rasterized=True,
)


qqbins = q_bins[a_min_bins > r_star_rlof_bins]
ss = s_bins[a_min_bins > r_star_rlof_bins]
m2fm2f = m2f_bins[a_min_bins > r_star_rlof_bins]

c = axs[1].hist2d(
    qqbins[ss > 0.25],
    m2fm2f[ss > 0.25],
    bins=150,
    norm=LogNorm(vmin=1, vmax=8000),
    cmap=cmap,
    rasterized=True,
)


for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)
axs[0].set_xlabel("$q$")
axs[1].set_xlabel("$q$")
axs[0].set_ylabel("$M_\\textrm{2;f}$")
axs[0].set_title("[s/Fe] $>$ 0.25 -- RLOF")
axs[1].set_title("[s/Fe] $>$ 0.25 -- RLOF -- No contact binaries")
plt.colorbar(c[-1], ax=axs, label="Counts")
plt.savefig("/home/koen/LaTeX-setup/plots/w39-q-m2.pgf", format="pgf")
plt.show()
plt.close()
