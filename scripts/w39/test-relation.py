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


from scipy.ndimage import uniform_filter1d

from scipy.optimize import curve_fit

# %%

g1 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M1.4-2026-10-09/")
g2 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M1.8-2026-10-09/")
g3 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M2.2-2026-10-09/")
g4 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M2.6-2026-10-09/")
g5 = MesaGrid("/home/koen/master-internship/mesa-models/grid-M3.0-2026-10-09/")

# %%

grid = g1
grid.merge(g2)
grid.merge(g3)
grid.merge(g4)
grid.merge(g5)

# %%

grid_dense = MesaGrid("/home/koen/master-internship/mesa-models/grid-M-R-2026-11-02/")
gridshort_dense = MesaGrid(
    "/home/koen/master-internship/mesa-models/grid-M-R-low-2026-11-15/"
)

grid_dense.merge(gridshort_dense)

# %%

fig, axs = plt.subplots(
    1, 1, sharex=True, figsize=set_size(column), constrained_layout=True
)


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable

# collect data
x = []
y = []
z = []

for r in grid.filter(f_delta=0.3):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env = r.envelope_mass[arg2]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    x.append(q)
    y.append(m_env)
    z.append(m_rlof_tot)


x = np.asarray(x)
y = np.asarray(y)
z = np.asarray(z)

print(f"Number of models: {len(z)}")
print(f"Minimum: {z.min():.4f}")
print(f"Maximum: {z.max():.4f}")

# --------------------------------------------------
# fit plane: z = a*x + b*y + c
# --------------------------------------------------

from scipy.optimize import least_squares


def model(params, x, y):
    a, b, c = params
    return np.clip(a * x + b * y + c, 0, None)


def residuals(params, x, y, z):
    return model(params, x, y) - z


# initial guess from ordinary linear least squares
A = np.column_stack([x, y, np.ones(len(x))])
p0 = np.linalg.lstsq(A, z, rcond=None)[0]

# nonlinear least-squares fit
result = least_squares(
    residuals,
    p0,
    args=(x, y, z),
)

a, b, c = result.x

z_pred = model(result.x, x, y)

rmse = np.sqrt(np.mean((z - z_pred) ** 2))

ss_res = np.sum((z - z_pred) ** 2)
ss_tot = np.sum((z - z.mean()) ** 2)
r2 = 1 - ss_res / ss_tot

print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"RMSE = {rmse:.6f}")
print(f"R² = {r2:.6f}")

# --------------------------------------------------
# generate fitted plane
# --------------------------------------------------

xi = np.linspace(x.min(), x.max(), 100)
yi = np.linspace(y.min(), y.max(), 100)

X, Y = np.meshgrid(xi, yi)
Z = np.clip(a * X + b * Y + c, 0, 1e99)

# --------------------------------------------------
# plot
# --------------------------------------------------

norm = TwoSlopeNorm(
    vcenter=1,
    vmin=z.min(),
    vmax=z.max(),
)

fig = plt.figure(
    figsize=set_size(full, height=0.8),
    constrained_layout=True,
)

axs = fig.add_subplot(111, projection="3d")

# # fitted plane
# surf = axs.plot_surface(
#     X,
#     Y,
#     Z,
#     color="C0",
#     alpha=0.7,
#     edgecolor="none",
#     antialiased=True,
# )

# original MESA points

sc = axs.scatter(
    x,
    y,
    z,
    c="C0",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    depthshade=False,
    label="$\\delta=0.3$",
)


# collect data
x = []
y = []
z = []

for r in grid.filter(f_delta=0.2):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env = r.envelope_mass[arg2]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    x.append(q)
    y.append(m_env)
    z.append(m_rlof_tot)


x = np.asarray(x)
y = np.asarray(y)
z = np.asarray(z)

print(f"Number of models: {len(z)}")
print(f"Minimum: {z.min():.4f}")
print(f"Maximum: {z.max():.4f}")

# --------------------------------------------------
# fit plane: z = a*x + b*y + c
# --------------------------------------------------

from scipy.optimize import least_squares


def model(params, x, y):
    a, b, c = params
    return np.clip(a * x + b * y + c, 0, None)


def residuals(params, x, y, z):
    return model(params, x, y) - z


# initial guess from ordinary linear least squares
A = np.column_stack([x, y, np.ones(len(x))])
p0 = np.linalg.lstsq(A, z, rcond=None)[0]

# nonlinear least-squares fit
result = least_squares(
    residuals,
    p0,
    args=(x, y, z),
)

a, b, c = result.x

z_pred = model(result.x, x, y)

rmse = np.sqrt(np.mean((z - z_pred) ** 2))

ss_res = np.sum((z - z_pred) ** 2)
ss_tot = np.sum((z - z.mean()) ** 2)
r2 = 1 - ss_res / ss_tot

print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"RMSE = {rmse:.6f}")
print(f"R² = {r2:.6f}")

# # --------------------------------------------------
# # generate fitted plane
# # --------------------------------------------------
#
# xi = np.linspace(x.min(), x.max(), 100)
# yi = np.linspace(y.min(), y.max(), 100)
#
# X, Y = np.meshgrid(xi, yi)
# Z = np.clip(a * X + b * Y + c, 0, 1e99)
#
# # --------------------------------------------------
# # plot
# # --------------------------------------------------
#
# norm = TwoSlopeNorm(
#     vcenter=1,
#     vmin=z.min(),
#     vmax=z.max(),
# )
#
#
# # fitted plane
# surf = axs.plot_surface(
#     X,
#     Y,
#     Z,
#     color="C1",
#     alpha=0.7,
#     edgecolor="none",
#     antialiased=True,
# )

# original MESA points

sc = axs.scatter(
    x,
    y,
    z,
    c="C1",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    depthshade=False,
    label="$\\delta=0.2$",
)


# collect data
x = []
y = []
z = []

for r in grid.filter(f_delta=0.1):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env = r.envelope_mass[arg2]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    x.append(q)
    y.append(m_env)
    z.append(m_rlof_tot)


x = np.asarray(x)
y = np.asarray(y)
z = np.asarray(z)

print(f"Number of models: {len(z)}")
print(f"Minimum: {z.min():.4f}")
print(f"Maximum: {z.max():.4f}")

# --------------------------------------------------
# fit plane: z = a*x + b*y + c
# --------------------------------------------------

from scipy.optimize import least_squares


def model(params, x, y):
    a, b, c = params
    return np.clip(a * x + b * y + c, 0, None)


def residuals(params, x, y, z):
    return model(params, x, y) - z


# initial guess from ordinary linear least squares
A = np.column_stack([x, y, np.ones(len(x))])
p0 = np.linalg.lstsq(A, z, rcond=None)[0]

# nonlinear least-squares fit
result = least_squares(
    residuals,
    p0,
    args=(x, y, z),
)

a, b, c = result.x

z_pred = model(result.x, x, y)

rmse = np.sqrt(np.mean((z - z_pred) ** 2))

ss_res = np.sum((z - z_pred) ** 2)
ss_tot = np.sum((z - z.mean()) ** 2)
r2 = 1 - ss_res / ss_tot

print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"RMSE = {rmse:.6f}")
print(f"R² = {r2:.6f}")

# # --------------------------------------------------
# # generate fitted plane
# # --------------------------------------------------
#
# xi = np.linspace(x.min(), x.max(), 100)
# yi = np.linspace(y.min(), y.max(), 100)
#
# X, Y = np.meshgrid(xi, yi)
# Z = np.clip(a * X + b * Y + c, 0, 1e99)
#
# # --------------------------------------------------
# # plot
# # --------------------------------------------------
#
# norm = TwoSlopeNorm(
#     vcenter=1,
#     vmin=z.min(),
#     vmax=z.max(),
# )
#
#
# # fitted plane
# surf = axs.plot_surface(
#     X,
#     Y,
#     Z,
#     color="C2",
#     alpha=0.7,
#     edgecolor="none",
#     antialiased=True,
# )

# original MESA points

sc = axs.scatter(
    x,
    y,
    z,
    c="C2",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    depthshade=False,
    label="$\\delta=0.1$",
)


# labels
axs.set_xlabel("$q$", labelpad=10)
axs.set_ylabel("$m_{\\rm env}$ ($M_\\odot$)", labelpad=10)
axs.set_zlabel("$\\Delta M_{\\rm RLOF}$ ($M_\\odot$)", labelpad=10)

# viewing angle

axs.set_box_aspect((1.3, 1, 0.8))

axs.grid(True, alpha=0.3)

line_x = np.linspace(0.9, 3, 300)
line_y = np.linspace(2.4, 0, 300)
line_z = np.clip(a * line_x + b * line_y + c, 0, 1e99)
plt.plot(line_x, line_y, line_z, c="k", zorder=1000, linewidth=1)

axs.view_init(elev=-2.30, azim=-152.62)


def print_view(event):
    if event.inaxes == axs:
        print(
            f"\relev = {axs.elev:.2f}, azim = {axs.azim:.2f}",
            end="",
            flush=True,
        )


plt.legend()

fig.canvas.mpl_connect("motion_notify_event", print_view)


plt.savefig("/home/koen/LaTeX-setup/plots/w39-3d-fit-2.pgf", format="pgf")

plt.show()
plt.close()


# %%
fig, axs = plt.subplots(
    1, 1, sharex=True, figsize=set_size(column), constrained_layout=True
)


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable

cmap = plt.get_cmap("viridis")

# collect data
x = []
y = []
z = []

for r in grid.models:
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env = r.envelope_mass[arg2]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    x.append(q)
    y.append(m_env)
    z.append(m_rlof_tot)


x = np.asarray(x)
y = np.asarray(y)
z = np.asarray(z)

print(f"Number of models: {len(z)}")
print(f"Minimum: {z.min():.4f}")
print(f"Maximum: {z.max():.4f}")

# --------------------------------------------------
# fit plane: z = a*x + b*y + c
# --------------------------------------------------

from scipy.optimize import least_squares


def model(params, x, y):
    a, b, c = params
    return np.clip(a * x + b * y + c, 0, None)


def residuals(params, x, y, z):
    return model(params, x, y) - z


# initial guess from ordinary linear least squares
A = np.column_stack([x, y, np.ones(len(x))])
p0 = np.linalg.lstsq(A, z, rcond=None)[0]

# nonlinear least-squares fit
result = least_squares(
    residuals,
    p0,
    args=(x, y, z),
)

a, b, c = result.x

z_pred = model(result.x, x, y)

rmse = np.sqrt(np.mean((z - z_pred) ** 2))

ss_res = np.sum((z - z_pred) ** 2)
ss_tot = np.sum((z - z.mean()) ** 2)
r2 = 1 - ss_res / ss_tot

print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"RMSE = {rmse:.6f}")
print(f"R² = {r2:.6f}")

# --------------------------------------------------
# generate fitted plane
# --------------------------------------------------

xi = np.linspace(x.min(), x.max(), 100)
yi = np.linspace(y.min(), y.max(), 100)

X, Y = np.meshgrid(xi, yi)
Z = np.clip(a * X + b * Y + c, 0, 1e99)

# --------------------------------------------------
# plot
# --------------------------------------------------

norm = TwoSlopeNorm(
    vcenter=1,
    vmin=z.min(),
    vmax=z.max(),
)

fig = plt.figure(
    figsize=set_size(full, height=0.8),
    constrained_layout=True,
)

axs = fig.add_subplot(111, projection="3d")

# fitted plane
surf = axs.plot_surface(
    X,
    Y,
    Z,
    cmap=cmap,
    alpha=0.7,
    edgecolor="none",
    antialiased=True,
)

# original MESA points
sc = axs.scatter(
    x,
    y,
    z,
    c=z,
    cmap=cmap,
    edgecolor="w",
    linewidth=0.5,
    s=25,
    depthshade=False,
)

# colorbar
sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

fig.colorbar(
    sm,
    ax=axs,
    label="$\\Delta M_{\\rm RLOF}$ ($M_\\odot$)",
    shrink=0.5,
    pad=0.02,
)

# labels
axs.set_xlabel("$q$", labelpad=10)
axs.set_ylabel("$m_{\\rm env}$ ($M_\\odot$)", labelpad=10)
axs.set_zlabel("$\\Delta M_{\\rm RLOF}$ ($M_\\odot$)", labelpad=10)

# viewing angle

axs.set_box_aspect((1.3, 1, 0.8))

axs.grid(True, alpha=0.3)

line_x = np.linspace(0.9, 3, 300)
line_y = np.linspace(2.4, 0, 300)
line_z = np.clip(a * line_x + b * line_y + c, 0, 1e99)
plt.plot(line_x, line_y, line_z, c="k", zorder=1000, linewidth=1)

axs.view_init(elev=-1.94, azim=-154.47)


def print_view(event):
    if event.inaxes == axs:
        print(
            f"\relev = {axs.elev:.2f}, azim = {axs.azim:.2f}",
            end="",
            flush=True,
        )


fig.canvas.mpl_connect("motion_notify_event", print_view)


# plt.savefig("/home/koen/LaTeX-setup/plots/w38-3d-fit.pgf", format="pgf")

plt.show()
plt.close()

# %%

from iminuit import Minuit


def model(q, m_env, delta, a0, a1, b0, b1, c0, c1):
    return np.clip(
        (a0 + a1 * delta) * q + (b0 + b1 * delta) * m_env + (c0 + c1 * delta),
        0,
        None,
    )


def chi2(a0, a1, b0, b1, c0, c1):
    z_pred = model(
        q,
        m_env,
        delta,
        a0,
        a1,
        b0,
        b1,
        c0,
        c1,
    )
    return np.sum((z - z_pred) ** 2)


# %%

q = []
m_env = []
delta = []
z = []

for r in grid.models:
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q_val = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env_val = r.envelope_mass[arg2]
    delta_val = r.params["delta"]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    q.append(q_val)
    m_env.append(m_env_val)
    z.append(m_rlof_tot)
    delta.append(delta_val)

q = np.array(q)
m_env = np.array(m_env)
delta = np.array(delta)
z = np.array(z)

m = Minuit(
    chi2,
    a0=-0.3,
    a1=0,
    b0=1.0,
    b1=0,
    c0=0.2,
    c1=0,
)

m.errordef = Minuit.LEAST_SQUARES

m.migrad()
m.hesse()

print(m)

m.draw_mnmatrix()
plt.show()
# %%

params = m.values

z_pred = model(
    q,
    m_env,
    delta,
    *params,
)

residuals = z - z_pred

rmse = np.sqrt(np.mean(residuals**2))

ss_res = np.sum(residuals**2)
ss_tot = np.sum((z - z.mean()) ** 2)

r2 = 1 - ss_res / ss_tot

print(f"RMSE = {rmse:.6f}")
print(f"R² = {r2:.6f}")


# %%
def chi2_simple(a0, a1, b, c0, c1):
    z_pred = np.clip(
        (a0 + a1 * delta) * q + b * m_env + c0 + c1 * delta,
        0,
        None,
    )
    return np.sum((z - z_pred) ** 2)


m_simple = Minuit(
    chi2_simple,
    a0=-0.3,
    a1=0,
    b=1.0,
    c0=0.2,
    c1=0,
)

m_simple.errordef = Minuit.LEAST_SQUARES
m_simple.migrad()
m_simple.hesse()

print(m_simple)

m_simple.draw_mnmatrix()
plt.show()
# %%

params = m_simple.values

z_pred = model(
    q,
    m_env,
    delta,
    *params,
)

residuals = z - z_pred

rmse = np.sqrt(np.mean(residuals**2))

ss_res = np.sum(residuals**2)
ss_tot = np.sum((z - z.mean()) ** 2)

r2 = 1 - ss_res / ss_tot

print(f"RMSE = {rmse:.6f}")
print(f"R² = {r2:.6f}")
# %%


fig = plt.figure(
    figsize=set_size(full, height=0.8),
    constrained_layout=True,
)

axs = fig.add_subplot(111, projection="3d")


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable

cmap = plt.get_cmap("viridis")

# collect data
x = []
y = []
z = []

for r in grid.filter(f_delta=0.1):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env = r.envelope_mass[arg2]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    x.append(q)
    y.append(m_env)
    z.append(m_rlof_tot)


sc = axs.scatter(
    x,
    y,
    z,
    color="C0",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    depthshade=False,
    zorder=1000000,
)


x2 = []
y2 = []
z2 = []

for r in grid_dense.models:
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q_val = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env_val = r.envelope_mass[arg2]
    delta_val = r.params["delta"]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    x2.append(q_val)
    x.append(q_val)
    y2.append(m_env_val)
    y.append(m_env_val)
    z2.append(m_rlof_tot)
    z.append(m_rlof_tot)

x = np.asarray(x)
y = np.asarray(y)
z = np.asarray(z)

print(f"Number of models: {len(z)}")
print(f"Minimum: {z.min():.4f}")
print(f"Maximum: {z.max():.4f}")

# --------------------------------------------------
# fit plane: z = a*x + b*y + c
# --------------------------------------------------

from scipy.optimize import least_squares


def model(params, x, y):
    a, b, c = params
    return np.clip(a * x + b * y + c, 0, None)


def residuals(params, x, y, z):
    return model(params, x, y) - z


# initial guess from ordinary linear least squares
A = np.column_stack([x, y, np.ones(len(x))])
p0 = np.linalg.lstsq(A, z, rcond=None)[0]

# nonlinear least-squares fit
result = least_squares(
    residuals,
    p0,
    args=(x, y, z),
)

a, b, c = result.x

z_pred = model(result.x, x, y)

rmse = np.sqrt(np.mean((z - z_pred) ** 2))

ss_res = np.sum((z - z_pred) ** 2)
ss_tot = np.sum((z - z.mean()) ** 2)
r2 = 1 - ss_res / ss_tot

print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"RMSE = {rmse:.6f}")
print(f"R² = {r2:.6f}")

# --------------------------------------------------
# generate fitted plane
# --------------------------------------------------

xi = np.linspace(x.min(), x.max(), 100)
yi = np.linspace(y.min(), y.max(), 100)

X, Y = np.meshgrid(xi, yi)
Z = np.clip(a * X + b * Y + c, 0, 1e99)

# --------------------------------------------------
# plot
# --------------------------------------------------

norm = TwoSlopeNorm(
    vcenter=1,
    vmin=z.min(),
    vmax=z.max(),
)

# fitted plane
surf = axs.plot_surface(
    X, Y, Z, color="C9", alpha=0.2, edgecolor="none", antialiased=True, zorder=-10
)

# original MESA points
sc = axs.scatter(
    x2, y2, z2, c="C1", edgecolor="w", linewidth=0.5, s=25, depthshade=False, zorder=-1
)

# colorbar
sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

fig.colorbar(
    sm,
    ax=axs,
    label="$\\Delta M_{\\rm RLOF}$ ($M_\\odot$)",
    shrink=0.5,
    pad=0.02,
)

# labels
axs.set_xlabel("$q$", labelpad=10)
axs.set_ylabel("$m_{\\rm env}$ ($M_\\odot$)", labelpad=10)
axs.set_zlabel("$\\Delta M_{\\rm RLOF}$ ($M_\\odot$)", labelpad=10)

# viewing angle

axs.set_box_aspect((1.3, 1, 0.8))

axs.grid(True, alpha=0.3)

line_x = np.linspace(0.9, 3, 300)
line_y = np.linspace(2.4, 0, 300)
line_z = np.clip(a * line_x + b * line_y + c, 0, 1e99)
plt.plot(line_x, line_y, line_z, c="k", zorder=1000, linewidth=1)

axs.view_init(elev=-1.94, azim=-154.47)


def print_view(event):
    if event.inaxes == axs:
        print(
            f"\relev = {axs.elev:.2f}, azim = {axs.azim:.2f}",
            end="",
            flush=True,
        )


fig.canvas.mpl_connect("motion_notify_event", print_view)


# plt.savefig("/home/koen/LaTeX-setup/plots/w38-3d-fit.pgf", format="pgf")

plt.show()
plt.close()


# %%


def model(q, m_env, a, b, c):
    return np.clip(
        a * q + b * m_env + c,
        0,
        None,
    )


def chi2(a, b, c):
    z_pred = model(q, m_env, a, b, c)
    return np.sum((z - z_pred) ** 2)


q = []
m_env = []
z = []

for r in grid.filter(f_delta=0.1):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q_val = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env_val = r.envelope_mass[arg2]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    q.append(q_val)
    m_env.append(m_env_val)
    z.append(m_rlof_tot)


for r in grid_dense.models:
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q_val = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env_val = r.envelope_mass[arg2]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    q.append(q_val)
    m_env.append(m_env_val)
    z.append(m_rlof_tot)

print(len(q))

q = np.array(q)
m_env = np.array(m_env)
delta = np.array(delta)
z = np.array(z)

m = Minuit(chi2, a=0, b=0, c=0)

m.errordef = Minuit.LEAST_SQUARES

m.migrad()
m.hesse()

print(m)


fig, axs = m.draw_mnmatrix(cl=[1, 2, 3])

axs = axs.flatten()

for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)

plt.savefig("/home/koen/LaTeX-setup/plots/w39-fit-params.pgf", format="pgf")
plt.show()


# %%
from scripts.evolve_mesa.constants import *
from scripts.evolve_mesa.bin_input import *
from scripts.evolve_mesa.read_mist_models import *
from scripts.evolve_mesa.mrenv import *
from scripts.evolve_mesa.orbit_evol import *
from scripts.evolve_mesa.rgbf import *
from scripts.evolve_mesa.star_model import *
from scripts.evolve_mesa.grid_call import *

from matplotlib.colors import TwoSlopeNorm

from tqdm import tqdm
import pandas as pd


def rl(a, q):
    return a * 0.49 * q ** (-2 / 3) / (0.6 * q ** (-2 / 3) + np.log(1 + q ** (-1 / 3)))


def period_to_RL(P, q, m1):

    q_donor = 1 / q
    r_L = (
        0.49
        * q_donor ** (2 / 3)
        / (0.6 * q_donor ** (2 / 3) + np.log1p(q_donor ** (1 / 3)))
    )

    G = 6.67430e-11
    M_total = m1 * (1 + q) * 1.989e30
    R_sun = 695508000

    P = np.asarray(P) * 86400  # days -> seconds

    a = (G * M_total * P**2 / (4 * np.pi**2)) ** (1 / 3)

    return a * r_L / R_sun


def period_to_a(P, q, m1):

    q_donor = 1 / q

    G = 6.67430e-11
    M_total = m1 * (1 + q) * 1.989e30
    R_sun = 695508000

    P = np.asarray(P) * 86400  # days -> seconds

    a = (G * M_total * P**2 / (4 * np.pi**2)) ** (1 / 3)

    return a / R_sun


pi = 10**3.4875
qi = 0.28
mi = 1.2
star = get_star(m=mi)
method = "Saladino"
a_init = period_to_a(pi, qi, mi)
ri = period_to_RL(pi, qi, mi)
star, Options, q_init, a_init, e_init, Bins = call_evolution(
    star, qi, a_init, simple_only=True, wind_model=method
)
bin = Bins[0]
# %%

# plt.plot(bin.m2)
plt.plot(bin.age, rl(bin.a, bin.m2 / bin.m1))
# plt.plot(bin.age, bin.m1)
plt.plot(star.age, 10**star.log_R)
plt.show()
# %%
# plt.plot(bin.m2)
plt.plot(bin.age[1:], bin.beta)
# plt.plot(bin.age, bin.m1)
plt.plot(star.age, 10**star.log_R)
plt.show()
# %%
print(bin.beta[-3])
# %%

Rsun = 6.957e10
Msun = 1.3271244e26 / 6.67430e-8
G = 6.67430e-8


def q_f(q_i, M_i, M_f, alpha, beta, delta):
    eps = 1 - alpha - beta - delta
    deltaM_d = M_i - M_f
    deltaM_a = deltaM_d * eps

    M_a_i = q_i * M_i
    M_a_f = M_a_i + deltaM_a

    return M_a_f / M_f


class CombineEvolve:
    def __init__(self, alpha, beta, delta, gamma, qs, A=1, M_1_i=2):
        self.alpha = alpha  # fraction lost from donor as wind
        self.beta = beta  # fraction lost from accretor as wind
        self.delta = delta  # fraction transferred to CCT
        self.gamma = gamma  # measure for CCT distance
        self.epsilon = 1 - self.alpha - self.beta - self.delta
        self.qs = 1 / qs
        self.q0 = 1 / qs[0]

        self.A = A  # enhancement factor
        self.M_1_i = M_1_i  # initial mass of donor

        self.curA = self._comp_curA()
        self.curB = self._comp_curB()
        self.curC = self._comp_curC()

    def _comp_curA(self):
        # equation B8 soberman1997
        return self.A * self.alpha + self.gamma * self.delta

    def _comp_curB(self):
        # equation B9 soberman1997
        return (self.A * self.alpha + self.beta) / (1 - self.epsilon)

    def _comp_curC(self):
        # equation B10 soberman1997
        term_1 = (self.gamma * self.delta * (1 - self.epsilon)) / self.epsilon
        term_2 = (self.A * self.alpha * self.epsilon) / (1 - self.epsilon)
        term_3 = (self.beta) / (self.epsilon * (1 - self.epsilon))
        return term_1 + term_2 + term_3

    @property
    def L_over_L0(self):
        # table 5 soberman1997
        term_1 = (self.qs / self.q0) ** (self.curA)
        term_2 = ((1 + self.qs) / (1 + self.q0)) ** (-1 * self.curB)
        term_3 = ((1 + self.epsilon * self.qs) / (1 + self.epsilon * self.q0)) ** (
            self.curC
        )
        return term_1 * term_2 * term_3

    @property
    def a_over_a0(self):
        # table 5 soberman1997
        term_1 = (self.qs / self.q0) ** (2 * self.curA - 2)
        term_2 = ((1 + self.qs) / (1 + self.q0)) ** (1 - 2 * self.curB)
        term_3 = ((1 + self.epsilon * self.qs) / (1 + self.epsilon * self.q0)) ** (
            2 * self.curC + 3
        )
        return term_1 * term_2 * term_3

    @property
    def M_tot_over_M_tot0(self):
        # table 5 soberman1997
        term_1 = (1 + self.qs) / (1 + self.q0)
        term_2 = ((1 + self.epsilon * self.qs) / (1 + self.epsilon * self.q0)) ** (-1)
        return term_1 * term_2

    @property
    def P_over_P0(self):
        # table 5 soberman1997
        term_1 = (self.qs / self.q0) ** (3 * self.curA - 3)
        term_2 = ((1 + self.qs) / (1 + self.q0)) ** (1 - 3 * self.curB)
        term_3 = ((1 + self.epsilon * self.qs) / (1 + self.epsilon * self.q0)) ** (
            3 * self.curC + 5
        )
        return term_1 * term_2 * term_3

    @property
    def M_tot(self):
        return self.M_1_i * (1 + 1 / self.q0) * self.M_tot_over_M_tot0

    @property
    def M_d(self):
        return self.M_tot / (1 + 1 / self.qs)

    @property
    def M_a(self):
        return 1 / self.qs * self.M_d


def a_ratio(q, q0, beta, eta):
    A = 2 * beta**2 * eta - 4 * beta * eta + 3 * beta + 2 * eta
    D = 1 + eta * (beta - 1)

    if beta == 0:
        return np.exp(2 * eta * (q - q0)) * (1 + q) / (1 + q0) * (q / q0) ** (-2 * D)

    return (
        ((1 + beta * q) / (1 + beta * q0)) ** (A / beta)
        * (1 + q)
        / (1 + q0)
        * (q / q0) ** (-2 * D)
    )


def rl(a, q):
    return a * 0.49 * q ** (-2 / 3) / (0.6 * q ** (-2 / 3) + np.log(1 + q ** (-1 / 3)))


def period_days(q, M1, R_L):
    """Compute the orbital period from the mass ratio and donor Roche lobe radius.

    Parameters
    ----------
    q : float or array-like
        Mass ratio M2 / M1.
    M1 : float
        Donor mass in solar masses.
    R_L : float or array-like
        Donor Roche lobe radius in solar radii.

    Returns
    -------
    float or ndarray
        Orbital period in days.
    """
    q_donor = 1 / q
    r_L = (
        0.49
        * q_donor ** (2 / 3)
        / (0.6 * q_donor ** (2 / 3) + np.log1p(q_donor ** (1 / 3)))
    )

    a = R_L / r_L * 695508000  # orbital separation in solar radii
    M_total = M1 * (1 + q) * 1.989e30
    G = 6.67430e-11
    T = np.sqrt(a**3 * 4 * np.pi**2 / (G * (M_total))) / (3600 * 24)

    return T


def get_rlof_properties(star, bin):
    """
    Get stellar properties at the moment of RLOF.

    Returns
    -------
    m_env_rlof : float
        Envelope mass at RLOF, or nan if no RLOF occurred.
    m_star_rlof : float
        Stellar mass at RLOF, or nan if no RLOF occurred.
    rlof_tpagb : bool
        Whether RLOF occurred during the TP-AGB.
    """

    t_rlof = bin.age[-1]

    # Check whether the binary evolved to the end without RLOF
    if t_rlof == star.age[-1]:
        return np.nan, np.nan, False

    # Interpolate stellar properties onto the binary time
    m_env_rlof = np.interp(t_rlof, star.age, star.m_env)
    m_star_rlof = np.interp(t_rlof, star.age, star.mass)

    # Check whether RLOF happened during the TP-AGB
    t_tpagb = star.age[star.ntpagb]
    rlof_tpagb = t_rlof >= t_tpagb

    return m_env_rlof, m_star_rlof, rlof_tpagb


m_env_rlof, m_star_rlof, rlof_tpagb = get_rlof_properties(star, bin)

if not bin.age[-1] == star.age[-1]:
    q_start_rlof = bin.m2[-1] / bin.m1[-2]
    delta_m_rlof = np.clip(
        -0.502843 * q_start_rlof + 0.865599 * m_env_rlof + 0.435089,
        0,
        None,
    )

    alpha = 0
    beta = 0.8
    delta = 0.1
    mi_rlof = bin.m1[-1]
    qi_rlof = q_start_rlof
    m_core_final = m_star_rlof - m_env_rlof
    mf = np.clip(bin.m1[-1] - delta_m_rlof, m_core_final, None)
    qf = q_f(qi_rlof, mi_rlof, mf, alpha, beta, delta)
    qs = np.linspace(qi_rlof, qf, 2)
    wind = CombineEvolve(
        alpha=alpha,
        beta=beta,
        delta=delta,
        gamma=1.44,
        qs=qs,
        M_1_i=mi_rlof,
    )
    a_over_a0 = wind.a_over_a0[-1]

    alpha = bin.beta[-1]
    beta = 0
    delta = 0
    qs = 1 / np.linspace(qf, q_f(qf, mf, m_core_final, alpha, beta, delta), 2)
    final_a = np.array([a_ratio(q, qs[0], alpha, 0.6) for q in qs])[-1]
    a_final = bin.a[-1] * final_a * a_over_a0
    p_final = period_days(1 / qs[-1], m_core_final, rl(a_final, 1 / qs[-1]))
    delta_m_wind_after_rlof = mf - m_core_final

else:
    delta_m_rlof = 0
    qi_rlof = bin.m2[-1] / bin.m1[-1]
    a_final = bin.a[-1]
    p_final = period_days(
        bin.m2[-1] / bin.m1[-1],
        star.mass[-1],
        rl(a_final, bin.m2[-1] / bin.m1[-1]),
    )
    delta_m_wind_after_rlof = 0

print(delta_m_rlof, delta_m_wind_after_rlof)
print(1 / qs[-1])
print(a_final, bin.a[-1])
# %%

x = []
y = []
z = []

for r in grid.filter(f_delta=0.1):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    x.append((r.star_2_mass / r.star_1_mass)[arg2])
    y.append(
        (r.envelope_mass)[arg2] / np.max(get_star(m=r.params["m"]).m_env[star.ntpagb :])
    )
    z.append(np.nanmin(r.binary_separation / r.R))

fig = plt.figure(
    figsize=set_size(full, height=0.8),
    constrained_layout=True,
)

axs = fig.add_subplot(111, projection="3d")

sc = axs.scatter(
    x,
    y,
    z,
    c="C0",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    depthshade=False,
)

x = []
y = []
z = []

for r in grid_dense.models:
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    x.append((r.star_2_mass / r.star_1_mass)[arg2])
    y.append(
        (r.envelope_mass)[arg2] / np.max(get_star(m=r.params["m"]).m_env[star.ntpagb :])
    )
    z.append(np.nanmin(r.binary_separation / r.R))

sc = axs.scatter(
    x,
    y,
    z,
    c="C1",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    depthshade=False,
)

axs.set_xlabel("$q$", labelpad=10)
axs.set_ylabel("$m_{\\rm env}$ ($M_\\odot$)", labelpad=10)
axs.set_zlabel("$\\Delta M_{\\rm RLOF}$ ($M_\\odot$)", labelpad=10)
plt.show()

# %%

x1 = []
y1 = []

for r in grid.filter(f_delta=0.1):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    x1.append((r.star_2_mass / r.star_1_mass)[arg2])
    y1.append(np.nanmin(r.binary_separation / r.R))

fig, axs = plt.subplots(
    1, 1, sharex=True, figsize=set_size(column), constrained_layout=True
)


sc = axs.scatter(
    x1,
    y1,
    c="C0",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    label="$q_\\textrm{i}$ in [0.4,0.55,0.7,0.85,1]",
)

x2 = []
y2 = []

for r in grid_dense.models:
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    x2.append((r.star_2_mass / r.star_1_mass)[arg2])
    y2.append(np.nanmin(r.binary_separation / r.R))

sc = axs.scatter(
    x2,
    y2,
    c="C1",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    label="$q_\\textrm{i} = 0.9$ only",
)

x = x1 + x2
y = y1 + y2


def f(x, a, b, c, d):
    return a * x**b + c * x**d


res, cov = curve_fit(f, x, y)
print(np.sqrt(np.diag(cov)))
print(res)

xs = np.linspace(0, 4, 100)
plt.plot(xs, f(xs, *res), c="k", label="$y=aq^{b} + cq^{d}$", linewidth=0.75)

plt.plot([0, 0.45362], [1, 1], c="C9", linewidth=0.75, zorder=-10)
plt.plot([0.45362, 0.45362], [1, 0], c="C9", linewidth=0.75, zorder=-10)
plt.scatter(0.45362, 1, c="k", zorder=10000)

plt.legend()

# def f(x, a, b):
#     return a *np.log10(x) + b
#
# res, cov = curve_fit(f, x,y)
# print(res)
#
# xs = np.linspace(0,4,100)
# plt.plot(xs, f(xs,*res))

plt.ylim(0, 4)
plt.xticks([0, 0.45362, 1, 2, 3], ["0", "0.45", "1", "2", "3"])
plt.xlim(0, 3)

axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("$q$")
plt.ylabel("$\\textrm{min}(a/R_\\textrm{star})$")
plt.savefig("/home/koen/LaTeX-setup/plots/w39-aminq_fit.pgf", format="pgf")
plt.show()
plt.close()
# %%

x = []
y = []
z = []

for r in grid.filter(delta=0.1):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    x.append((r.star_2_mass / r.star_1_mass)[arg2])
    y.append(r.R[arg2])
    z.append(np.nanmax(r.R) - r.R[arg2])

fig = plt.figure(
    figsize=set_size(full, height=0.8),
    constrained_layout=True,
)

axs = fig.add_subplot(111, projection="3d")

sc = axs.scatter(
    x,
    y,
    z,
    c="C0",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    depthshade=False,
)

x = []
y = []
z = []

axs.set_xlabel("$q$", labelpad=10)
axs.set_ylabel("$m_{\\rm env}$ ($M_\\odot$)", labelpad=10)
axs.set_zlabel("$\\Delta M_{\\rm RLOF}$ ($M_\\odot$)", labelpad=10)
plt.show()

# %%

grid.axes
# %%

x = []
y = []
z = []

stars = {}
for m_i in np.arange(1, 3.1, 0.1):
    stars[f"{m_i:.1f}"] = get_star(m=m_i)

print(stars)
for r in grid.filter(delta=0.1):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    star = stars[f"{r.params["m"]}"]

    x.append((r.star_2_mass / r.star_1_mass)[arg2])
    y.append(np.nanmax(r.R[:arg2]))
    z.append(np.nanmax(r.R) / np.nanmax(r.R[:arg2]))

fig = plt.figure(
    figsize=set_size(full, height=0.8),
    constrained_layout=True,
)

axs = fig.add_subplot(111, projection="3d")

sc = axs.scatter(
    x,
    y,
    z,
    c="C0",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    depthshade=False,
)

x = []
y = []
z = []

axs.set_xlabel("$q$", labelpad=10)
axs.set_ylabel("$m_{\\rm env}$ ($M_\\odot$)", labelpad=10)
axs.set_zlabel("$\\Delta M_{\\rm RLOF}$ ($M_\\odot$)", labelpad=10)
plt.show()


# %%


fig = plt.figure(
    figsize=set_size(full, height=0.8),
    constrained_layout=True,
)

axs = fig.add_subplot(111, projection="3d")


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable

cmap = plt.get_cmap("viridis")

# collect data
x = []
y = []
z = []

for r in grid.filter(f_delta=0.1):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env = r.envelope_mass[arg2]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    x.append(q)
    y.append(m_env)
    z.append(m_rlof_tot)


sc = axs.scatter(
    x,
    y,
    z,
    color="C0",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    depthshade=False,
    zorder=1000000,
    label="$q_\\textrm{i} $ in [0.4,0.55,0.7,0.85,1]",
)


x2 = []
y2 = []
z2 = []

for r in grid_dense.models:
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q_val = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env_val = r.envelope_mass[arg2]
    delta_val = r.params["delta"]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    x2.append(q_val)
    x.append(q_val)
    y2.append(m_env_val)
    y.append(m_env_val)
    z2.append(m_rlof_tot)
    z.append(m_rlof_tot)

x = np.asarray(x)
y = np.asarray(y)
z = np.asarray(z)

print(f"Number of models: {len(z)}")
print(f"Minimum: {z.min():.4f}")
print(f"Maximum: {z.max():.4f}")

# --------------------------------------------------
# fit plane: z = a*x + b*y + c
# --------------------------------------------------

from scipy.optimize import least_squares


def model(params, x, y):
    a, b, c = params
    return np.clip(a * x + b * y + c, 0, None)


def residuals(params, x, y, z):
    return model(params, x, y) - z


# initial guess from ordinary linear least squares
A = np.column_stack([x, y, np.ones(len(x))])
p0 = np.linalg.lstsq(A, z, rcond=None)[0]

# nonlinear least-squares fit
result = least_squares(
    residuals,
    p0,
    args=(x, y, z),
)

a, b, c = result.x

z_pred = model(result.x, x, y)

rmse = np.sqrt(np.mean((z - z_pred) ** 2))

ss_res = np.sum((z - z_pred) ** 2)
ss_tot = np.sum((z - z.mean()) ** 2)
r2 = 1 - ss_res / ss_tot

print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"RMSE = {rmse:.6f}")
print(f"R² = {r2:.6f}")

# --------------------------------------------------
# generate fitted plane
# --------------------------------------------------

xi = np.linspace(x.min(), x.max(), 100)
yi = np.linspace(y.min(), y.max(), 100)

X, Y = np.meshgrid(xi, yi)
Z = np.clip(a * X + b * Y + c, 0, 1e99)

# --------------------------------------------------
# plot
# --------------------------------------------------

norm = TwoSlopeNorm(
    vcenter=1,
    vmin=z.min(),
    vmax=z.max(),
)

# fitted plane
surf = axs.plot_surface(
    X, Y, Z, color="C9", alpha=0.2, edgecolor="none", antialiased=True, zorder=-10
)

# original MESA points
sc = axs.scatter(
    x2,
    y2,
    z2,
    c="C1",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    depthshade=False,
    zorder=-1,
    label="Dense -- $q_\\textrm{i} = 0.9$ only",
)

# colorbar
sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

# fig.colorbar(
#     sm,
#     ax=axs,
#     label="$\\Delta M_{\\rm RLOF}$ ($M_\\odot$)",
#     shrink=0.5,
#     pad=0.02,
# )
#
# labels
axs.set_xlabel("$q$", labelpad=10)
axs.set_ylabel("$m_{\\rm env}$ ($M_\\odot$)", labelpad=10)
axs.set_zlabel("$\\Delta M_{\\rm RLOF}$ ($M_\\odot$)", labelpad=10)

# viewing angle

axs.set_box_aspect((1.3, 1, 0.8))

axs.grid(True, alpha=0.3)

line_x = np.linspace(0.9, 3, 300)
line_y = np.linspace(2.4, 0, 300)
line_z = np.clip(a * line_x + b * line_y + c, 0, 1e99)
plt.plot(line_x, line_y, line_z, c="k", zorder=1000, linewidth=1)

axs.view_init(elev=-2.30, azim=-152.62)


def print_view(event):
    if event.inaxes == axs:
        print(
            f"\relev = {axs.elev:.2f}, azim = {axs.azim:.2f}",
            end="",
            flush=True,
        )


plt.legend()

fig.canvas.mpl_connect("motion_notify_event", print_view)


plt.savefig("/home/koen/LaTeX-setup/plots/w39-3d-fit.pgf", format="pgf")

plt.show()
plt.close()


# %%

from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio

pio.templates.default = "simple_white"

colors = px.colors.qualitative.D3

fig = make_subplots(rows=2, cols=1, shared_xaxes=False)

fig.update_layout(
    autosize=True,
    title="",
)

fig.update_xaxes(title_text="envelope mass", row=1, col=1)
fig.update_yaxes(title_text="radius", row=1, col=1)

fig.update_xaxes(title_text="time since rlof", row=2, col=1)
fig.update_yaxes(title_text="radius", row=2, col=1)


fig.write_html(
    "/home/koen/figures/plots/master-internship/w/.html",
    include_plotlyjs="cdn",
    include_mathjax="cdn",
    config={"responsive": True},
)

fig.show()


# %%

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from scipy.optimize import least_squares

pio.templates.default = "simple_white"

# ==================================================
# collect original grid data (delta = 0.1)
# ==================================================

x = []
y = []
z = []

for r in grid.filter(f_delta=0.1):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except IndexError:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env = r.envelope_mass[arg2]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    x.append(q)
    y.append(m_env)
    z.append(m_rlof_tot)


x = np.asarray(x)
y = np.asarray(y)
z = np.asarray(z)


# ==================================================
# collect dense grid data
# ==================================================

x2 = []
y2 = []
z2 = []

for r in grid_dense.models:
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except IndexError:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    # coordinates
    q_val = r.star_2_mass[arg2] / r.star_1_mass[arg2]
    m_env_val = r.envelope_mass[arg2]

    # mass transfer calculations
    dt = np.diff(r.age[arg2:])

    mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
    beta_wind = r.beta_accretion[arg2:][1:]
    mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

    dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

    dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

    dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

    dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
    dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

    m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

    x2.append(q_val)
    y2.append(m_env_val)
    z2.append(m_rlof_tot)


x2 = np.asarray(x2)
y2 = np.asarray(y2)
z2 = np.asarray(z2)


# ==================================================
# combine datasets for fitting
# ==================================================

x_all = np.concatenate([x, x2])
y_all = np.concatenate([y, y2])
z_all = np.concatenate([z, z2])

print(f"Original grid models: {len(x)}")
print(f"Dense grid models: {len(x2)}")
print(f"Total models: {len(z_all)}")
print(f"Minimum: {z_all.min():.4f}")
print(f"Maximum: {z_all.max():.4f}")


# ==================================================
# fit plane: z = a*x + b*y + c
# ==================================================


def model(params, x, y):
    a, b, c = params
    return np.clip(a * x + b * y + c, 0, None)


def residuals(params, x, y, z):
    return model(params, x, y) - z


# initial guess from ordinary linear least squares
A = np.column_stack(
    [
        x_all,
        y_all,
        np.ones(len(x_all)),
    ]
)

p0 = np.linalg.lstsq(A, z_all, rcond=None)[0]

# nonlinear least-squares fit
result = least_squares(
    residuals,
    p0,
    args=(x_all, y_all, z_all),
)

a, b, c = result.x

z_pred = model(result.x, x_all, y_all)

rmse = np.sqrt(np.mean((z_all - z_pred) ** 2))

ss_res = np.sum((z_all - z_pred) ** 2)
ss_tot = np.sum((z_all - z_all.mean()) ** 2)

r2 = 1 - ss_res / ss_tot

print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"RMSE = {rmse:.6f}")
print(f"R² = {r2:.6f}")


# ==================================================
# generate fitted plane
# ==================================================

xi = np.linspace(x_all.min(), x_all.max(), 100)
yi = np.linspace(y_all.min(), y_all.max(), 100)

X, Y = np.meshgrid(xi, yi)
Z = np.clip(a * X + b * Y + c, 0, None)


# ==================================================
# plotly visualization
# ==================================================

fig = go.Figure()

# fitted plane
fig.add_trace(
    go.Surface(
        x=X,
        y=Y,
        z=Z,
        colorscale=[
            [0, "rgb(180,180,180)"],
            [1, "rgb(180,180,180)"],
        ],
        opacity=0.25,
        showscale=False,
        name="fitted plane",
        # surface grid lines
        contours=dict(
            x=dict(
                show=True,
                color="black",
                width=2,
                start=X.min(),
                end=X.max(),
                size=(X.max() - X.min()) / 15,
            ),
            y=dict(
                show=True,
                color="black",
                width=2,
                start=Y.min(),
                end=Y.max(),
                size=(Y.max() - Y.min()) / 15,
            ),
        ),
        hovertemplate=(
            "q: %{x:.3f}<br>"
            "envelope mass: %{y:.3f}<br>"
            "RLOF mass: %{z:.3f}"
            "<extra>fitted plane</extra>"
        ),
    )
)

# original grid points
fig.add_trace(
    go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode="markers",
        name="original grid",
        marker=dict(
            size=5,
            line=dict(color="white", width=0.5),
            opacity=1,
        ),
        hovertemplate=(
            "q: %{x:.3f}<br>"
            "envelope mass: %{y:.3f}<br>"
            "RLOF mass: %{z:.3f}"
            "<extra>original grid</extra>"
        ),
    )
)

# dense grid points
fig.add_trace(
    go.Scatter3d(
        x=x2,
        y=y2,
        z=z2,
        mode="markers",
        name="dense grid",
        marker=dict(
            size=5,
            line=dict(color="white", width=0.5),
            opacity=1,
        ),
        hovertemplate=(
            "q: %{x:.3f}<br>"
            "envelope mass: %{y:.3f}<br>"
            "RLOF mass: %{z:.3f}"
            "<extra>dense grid</extra>"
        ),
    )
)


# ==================================================
# layout
# ==================================================

fig.update_layout(
    autosize=True,
    title=(f"RLOF mass fit: " f"RMSE = {rmse:.4f}, R² = {r2:.4f}"),
    scene=dict(
        xaxis_title="q",
        yaxis_title="envelope mass (M☉)",
        zaxis_title="ΔM_RLOF (M☉)",
        aspectmode="manual",
        aspectratio=dict(
            x=1.3,
            y=1,
            z=0.8,
        ),
        camera=dict(
            eye=dict(
                x=-1.8,
                y=-1.8,
                z=0.5,
            ),
        ),
    ),
    legend=dict(
        x=0.02,
        y=0.98,
    ),
    margin=dict(
        l=0,
        r=0,
        b=0,
        t=50,
    ),
)

# save and display
fig.write_html(
    "/home/koen/figures/plots/master-internship/w39/3d-fit.html",
    include_plotlyjs="cdn",
    config={"responsive": True},
)

fig.show()

# %%


import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from scipy.optimize import least_squares

pio.templates.default = "simple_white"


# ==================================================
# data collection
# ==================================================


def collect_data(grid, delta):

    x, y, z = [], [], []

    for r in grid.filter(f_delta=delta):

        if r.envelope_mass[-1] > 0.01:
            continue

        try:
            arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
        except IndexError:
            continue

        valid = ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (
            r.log_LHe[:arg] - r.log_LH[:arg] < 4
        )

        if not np.any(valid):
            continue

        arg2 = np.argwhere(valid)[-1][-1]

        if arg2 == 0:
            continue

        # coordinates
        q = r.star_2_mass[arg2] / r.star_1_mass[arg2]
        m_env = r.envelope_mass[arg2]

        # mass transfer calculations
        dt = np.diff(r.age[arg2:])

        mdot_wind = 10 ** r.lg_wind_mdot_1[arg2:][1:]
        beta_wind = r.beta_accretion[arg2:][1:]
        mdot_rlof = 10 ** r.lg_mtransfer_rate[arg2:][1:]

        dm1 = np.cumsum(10 ** r.lg_mstar_dot_1[arg2:][1:] * dt)

        dm_wind_acc = np.cumsum(mdot_wind / (1 - beta_wind) * beta_wind * dt)

        dm_wind_lost = np.cumsum(mdot_wind / (1 - beta_wind) * (1 - beta_wind) * dt)

        dm_rlof_acc = np.cumsum(0.1 * mdot_rlof * dt)
        dm_rlof_lost = np.cumsum(0.9 * mdot_rlof * dt)

        m_rlof_tot = dm_rlof_acc[-1] + dm_rlof_lost[-1]

        x.append(q)
        y.append(m_env)
        z.append(m_rlof_tot)

    return np.asarray(x), np.asarray(y), np.asarray(z)


# ==================================================
# plane fitting
# ==================================================


def model(params, x, y):
    a, b, c = params
    return np.clip(a * x + b * y + c, 0, None)


def residuals(params, x, y, z):
    return model(params, x, y) - z


def fit_plane(x, y, z):

    A = np.column_stack([x, y, np.ones(len(x))])
    p0 = np.linalg.lstsq(A, z, rcond=None)[0]

    result = least_squares(
        residuals,
        p0,
        args=(x, y, z),
    )

    a, b, c = result.x

    z_pred = model(result.x, x, y)

    rmse = np.sqrt(np.mean((z - z_pred) ** 2))

    ss_res = np.sum((z - z_pred) ** 2)
    ss_tot = np.sum((z - z.mean()) ** 2)

    r2 = 1 - ss_res / ss_tot

    return a, b, c, rmse, r2


# ==================================================
# collect and fit all datasets
# ==================================================

deltas = [0.3, 0.2, 0.1]

colors = {
    0.3: "#1f77b4",
    0.2: "#ff7f0e",
    0.1: "#2ca02c",
}

datasets = {}

for delta in deltas:

    x, y, z = collect_data(grid, delta)

    a, b, c, rmse, r2 = fit_plane(x, y, z)

    datasets[delta] = {
        "x": x,
        "y": y,
        "z": z,
        "a": a,
        "b": b,
        "c": c,
        "rmse": rmse,
        "r2": r2,
    }

    print(f"\nδ = {delta}")
    print(f"Number of models: {len(z)}")
    print(f"Minimum: {z.min():.4f}")
    print(f"Maximum: {z.max():.4f}")
    print(f"a = {a:.6f}")
    print(f"b = {b:.6f}")
    print(f"c = {c:.6f}")
    print(f"RMSE = {rmse:.6f}")
    print(f"R² = {r2:.6f}")


# ==================================================
# plotly visualization
# ==================================================

fig = go.Figure()

for delta in deltas:

    d = datasets[delta]

    x = d["x"]
    y = d["y"]
    z = d["z"]

    a = d["a"]
    b = d["b"]
    c = d["c"]

    color = colors[delta]

    # --------------------------------------------------
    # fitted surface
    # --------------------------------------------------

    xi = np.linspace(x.min(), x.max(), 100)
    yi = np.linspace(y.min(), y.max(), 100)

    X, Y = np.meshgrid(xi, yi)
    Z = np.clip(a * X + b * Y + c, 0, None)

    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            colorscale=[
                [0, color],
                [1, color],
            ],
            opacity=0.22,
            showscale=False,
            name=rf"fit δ={delta}",
            # surface grid lines
            contours=dict(
                x=dict(
                    show=True,
                    color=color,
                    width=2,
                    start=X.min(),
                    end=X.max(),
                    size=(X.max() - X.min()) / 15,
                ),
                y=dict(
                    show=True,
                    color=color,
                    width=2,
                    start=Y.min(),
                    end=Y.max(),
                    size=(Y.max() - Y.min()) / 15,
                ),
            ),
            hovertemplate=(
                "q: %{x:.3f}<br>"
                "envelope mass: %{y:.3f}<br>"
                "RLOF mass: %{z:.3f}"
                f"<extra>fit δ={delta}</extra>"
            ),
        )
    )

    # --------------------------------------------------
    # MESA points
    # --------------------------------------------------

    fig.add_trace(
        go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="markers",
            name=rf"MESA δ={delta}",
            marker=dict(
                size=5,
                color=color,
                line=dict(
                    color="white",
                    width=0.5,
                ),
                opacity=1,
            ),
            hovertemplate=(
                "q: %{x:.3f}<br>"
                "envelope mass: %{y:.3f}<br>"
                "RLOF mass: %{z:.3f}"
                f"<extra>MESA δ={delta}</extra>"
            ),
        )
    )


# ==================================================
# reference line (delta = 0.1 fit)
# ==================================================

d = datasets[0.1]

line_x = np.linspace(0.9, 3, 300)
line_y = np.linspace(2.4, 0, 300)

line_z = np.clip(
    d["a"] * line_x + d["b"] * line_y + d["c"],
    0,
    None,
)

# fig.add_trace(
#     go.Scatter3d(
#         x=line_x,
#         y=line_y,
#         z=line_z,
#         mode="lines",
#         name="reference line",
#         line=dict(
#             color="black",
#             width=3,
#         ),
#         hoverinfo="skip",
#     )
# )


# ==================================================
# layout
# ==================================================

fig.update_layout(
    autosize=True,
    title="",
    scene=dict(
        xaxis_title="q",
        yaxis_title="envelope mass (M☉)",
        zaxis_title="ΔM_RLOF (M☉)",
        aspectmode="manual",
        aspectratio=dict(
            x=1.3,
            y=1,
            z=0.8,
        ),
        camera=dict(
            eye=dict(
                x=-1.8,
                y=-1.8,
                z=0.5,
            ),
        ),
    ),
    legend=dict(
        x=0.02,
        y=0.98,
    ),
    margin=dict(
        l=0,
        r=0,
        b=0,
        t=30,
    ),
)


# ==================================================
# save and display
# ==================================================

fig.write_html(
    "/home/koen/figures/plots/master-internship/w39/3d-fit-delta.html",
    include_plotlyjs="cdn",
    config={"responsive": True},
)

fig.show()

# %%
import numpy as np
import matplotlib.pyplot as plt

from iminuit import Minuit

# ------------------------------------------------------------
# collect data: original grid
# ------------------------------------------------------------

x1 = []
y1 = []

for r in grid.filter(f_delta=0.1):
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except IndexError:
        continue

    valid = (r.R[:arg] / r.rl_1[:arg] < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)

    if not np.any(valid):
        continue

    arg2 = np.argwhere(valid)[-1][-1]

    if arg2 == 0:
        continue

    x1.append((r.star_2_mass / r.star_1_mass)[arg2])
    y1.append(np.nanmin(r.binary_separation / r.R))


# ------------------------------------------------------------
# collect data: dense grid
# ------------------------------------------------------------

x2 = []
y2 = []

for r in grid_dense.models:
    if r.envelope_mass[-1] > 0.01:
        continue

    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except IndexError:
        continue

    valid = (r.R[:arg] / r.rl_1[:arg] < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)

    if not np.any(valid):
        continue

    arg2 = np.argwhere(valid)[-1][-1]

    if arg2 == 0:
        continue

    x2.append((r.star_2_mass / r.star_1_mass)[arg2])
    y2.append(np.nanmin(r.binary_separation / r.R))


x1 = np.asarray(x1)
y1 = np.asarray(y1)
x2 = np.asarray(x2)
y2 = np.asarray(y2)

x = np.concatenate((x1, x2))
y = np.concatenate((y1, y2))


# ------------------------------------------------------------
# fit with iminuit
# ------------------------------------------------------------


def f(x, a, b, c, delta):
    d = b + np.exp(delta)
    return a * x**b + c * x**d


def chi2(a, b, c, delta):
    return np.sum((y - f(x, a, b, c, delta)) ** 2)


m = Minuit(
    chi2,
    a=1.5,
    b=0.4,
    c=0.5,
    delta=np.log(0.5),
)

m.errordef = Minuit.LEAST_SQUARES

# parameter limits
m.limits["a"] = (0, None)
m.limits["b"] = (0, 3)
m.limits["c"] = (0, None)
m.limits["delta"] = (-5, 2)

m.migrad()
m.hesse()

# derived exponent
a = m.values["a"]
b = m.values["b"]
c = m.values["c"]
d = b + np.exp(m.values["delta"])

print(m)
print(f"\nDerived exponent d = {d:.6f}")
print(f"Exponent separation d - b = {d - b:.6f}")

print("\nCorrelation matrix:")
print(m.covariance.correlation())

ndof = len(x) - m.nfit

print(f"\nchi2 / dof = {m.fval:.4f} / {ndof}")
print(f"reduced chi2 = {m.fval / ndof:.4f}")


# ------------------------------------------------------------
# main figure
# ------------------------------------------------------------

column = 312.98032

fig, axs = plt.subplots(
    1,
    1,
    figsize=set_size(column),
    constrained_layout=True,
)

axs.scatter(
    x1,
    y1,
    c="C0",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    label=r"$q_\textrm{i}$ in [0.4, 0.55, 0.7, 0.85, 1]",
)

axs.scatter(
    x2,
    y2,
    c="C1",
    edgecolor="w",
    linewidth=0.5,
    s=25,
    label=r"$q_\textrm{i} = 0.9$ only",
)

xs = np.linspace(0, 4, 300)

axs.plot(
    xs,
    f(xs, *m.values),
    c="k",
    label=r"$y=aq^b+cq^d$",
    linewidth=0.75,
)

# reference lines
axs.plot([0, 0.45362], [1, 1], c="C9", linewidth=0.75, zorder=-10)
axs.plot([0.45362, 0.45362], [1, 0], c="C9", linewidth=0.75, zorder=-10)
axs.scatter(0.45362, 1, c="k", zorder=10000)

axs.set_ylim(0, 4)
axs.set_xlim(0, 3)
axs.set_xticks(
    [0, 0.45362, 1, 2, 3],
    ["0", "0.45", "1", "2", "3"],
)

axs.spines[["right", "top"]].set_visible(False)

axs.set_xlabel(r"$q$")
axs.set_ylabel(r"$\textrm{min}(a/R_\textrm{star})$")

axs.legend()

# fig.savefig(
#     "/home/koen/LaTeX-setup/plots/w39-aminq_fit.pgf",
#     format="pgf",
# )

plt.show()
plt.close(fig)


# ------------------------------------------------------------
# MINOS matrix
# ------------------------------------------------------------

fig_matrix, ax_matrix = m.draw_mnmatrix(
    cl=[1, 2],
    size=60,
)

# match the main figure width
width = set_size(column)[0]
fig_matrix.set_size_inches(width, width * 0.8)

fig_matrix.tight_layout()

fig_matrix.savefig(
    "/home/koen/LaTeX-setup/plots/w39-aminq_mnmatrix.pgf",
    format="pgf",
)

plt.show()
plt.close(fig_matrix)
# %%

fig, axs = plt.subplots(1, 1, sharex=True, figsize=set_size(column), constrained_layout=True)

norm = plt.Normalize(0.3, 1)
cmap = plt.cm.viridis
# color = cmap(norm(x))


pi = []
s = []
for r in grid_dense.models:
    pi.append(r.period_days[-1])
    s.append(r.s)

pi = np.log10(pi)
plt.scatter(pi,s, color=cmap(norm(0.9)), s=15)

for q in [0.4,0.55,0.7,0.85,1]:
    pi = []
    s = []
    for r in grid.filter(q=q):
        if r.envelope_mass[-1] > 0.01:
            continue
        pi.append(r.period_days[-1])
        s.append(r.s)

    pi = np.log10(pi)
    plt.scatter(pi,s,color=cmap(norm(q)), s=15)

sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

cbar = plt.colorbar(sm, ax=plt.gca())
cbar.set_label("$q_\\textrm{i}$")


plt.xlim(2.15)

axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("$\\textrm{log}(P_\\textrm{f} / \\textrm{days})$")
plt.ylabel("[s/Fe]")
plt.savefig("/home/koen/LaTeX-setup/plots/w39-scatter-qi.pgf", format="pgf")
plt.show()
plt.close()

# %%
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri

pi = []
s = []

for r in grid_dense.models:
    pi.append(r.period_days[-1])
    s.append(r.s)

for r in grid.models:
    if r.envelope_mass[-1] > 0.01:
        continue

    pi.append(r.period_days[-1])
    s.append(r.s)

pi = np.log10(pi)
s = np.asarray(s)

# triangulation
triang = tri.Triangulation(pi, s)

fig, ax = plt.subplots(
    figsize=set_size(column),
    constrained_layout=True,
)

# filled contours
contours = ax.tricontourf(
    triang,
    np.ones_like(pi),
    levels=15,
    cmap="viridis",
)

# alternatively, plot the triangulation itself
ax.triplot(triang, color="k", alpha=0.15, linewidth=0.3)

ax.set_xlabel(r"$\log_{10}(P_\textrm{orb}/\textrm{days})$")
ax.set_ylabel(r"$s$")

plt.show()
# %%
from scipy.stats import gaussian_kde

data = np.vstack([pi, s])
kde = gaussian_kde(data)

s = np.array(s)

xi = np.linspace(pi.min(), pi.max(), 200)
yi = np.linspace(s.min(), s.max(), 200)

X, Y = np.meshgrid(xi, yi)
Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)

fig, ax = plt.subplots(
    figsize=set_size(column),
    constrained_layout=True,
)

contours = ax.contourf(
    X, Y, Z,
    levels=30,
    cmap="viridis",
)

ax.contour(
    X, Y, Z,
    levels=contours.levels,
    colors="k",
    linewidths=0.3,
    alpha=0.4,
)

ax.set_xlabel(r"$\log_{10}(P_\textrm{orb}/\textrm{days})$")
ax.set_ylabel(r"$s$")

plt.show()
# %%

fig, axs = plt.subplots(1, 1, sharex=True, figsize=set_size(column), constrained_layout=True)

norm = plt.Normalize(0.3, 2)
cmap = plt.cm.viridis
# color = cmap(norm(x))


pi = []
s = []
q = []
for r in grid_dense.models:
    try:
        arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
    except:
        continue

    arg2 = np.argwhere(
        ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
    )[-1][-1]

    if arg2 == 0:
        continue

    pi.append(r.period_days[-1])
    s.append(r.s)
    q.append(r.star_2_mass[arg2] / r.star_1_mass[arg2])

pi = np.log10(pi)
plt.scatter(pi,s, c=cmap(norm(q)), s=15)

for q in [0.4,0.55,0.7,0.85,1]:
    pi = []
    s = []
    qa = []
    for r in grid.filter(q=q):
        try:
            arg = np.argwhere(r.R / r.rl_1 > 1)[0][0]
        except:
            continue

        arg2 = np.argwhere(
            ((r.R[:arg] / r.rl_1[:arg]) < 0.9) & (r.log_LHe[:arg] - r.log_LH[:arg] < 4)
        )[-1][-1]

        if arg2 == 0:
            continue

        if r.envelope_mass[-1] > 0.01:
            continue
        pi.append(r.period_days[-1])
        s.append(r.s)
        qa.append(r.star_2_mass[arg2] / r.star_1_mass[arg2])

    pi = np.log10(pi)
    plt.scatter(pi,s,c=cmap(norm(qa)), s=15)

sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

cbar = plt.colorbar(sm, ax=plt.gca())
cbar.set_label("$q_\\textrm{f}$")


plt.xlim(2.15)

axs.spines[["right", "top"]].set_visible(False)
plt.xlabel("$\\textrm{log}(P_\\textrm{f} / \\textrm{days})$")
plt.ylabel("[s/Fe]")
plt.savefig("/home/koen/LaTeX-setup/plots/w39-scatter-qf.pgf", format="pgf")
plt.show()
plt.close()


# %%

