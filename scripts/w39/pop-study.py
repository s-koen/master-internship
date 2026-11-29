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


df_results = load_grid("/home/koen/master-internship/scripts/w39/cache/df.pkl")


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

cmap = Colormap("bids:fake_parula").to_mpl()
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
m_env = []
p = []
N = len(mm_bins)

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
    s.append(np.array(ss[mask1]))
    pf.append(np.array(pff[mask1]))

    m.append(np.array(mm[j][args][mask1]))
    p.append(np.array(np.log10(pp[j])[args][mask1]))
    mm_env = interpolators[0.1]["Saladino"]["m_env_rlof"](points[args])
    m_env.append(np.array(mm_env[mask1]))


s_bins = np.concatenate(s)
m_bins = np.concatenate(m)
p_bins = np.concatenate(p)
pf_bins = np.log10(np.concatenate(pf))
m_env_bins = np.concatenate(m_env)
# %%

plt.hist2d(
    p_bins[np.isfinite(pf_bins)],
    pf_bins[np.isfinite(pf_bins)],
    bins=150,
    norm=LogNorm(vmin=1, vmax=20000),
    cmap=cmap,
    rasterized=True,
)
plt.show()

# %%
print(pf)

plt.hist2d(
    pf_bins[np.isfinite(pf_bins)],
    s_bins[np.isfinite(pf_bins)],
    bins=150,
    norm=LogNorm(vmin=1, vmax=20000),
    cmap=cmap,
    rasterized=True,
)
plt.show()


# %%
