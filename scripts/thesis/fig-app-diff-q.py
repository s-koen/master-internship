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

import mesa_reader as mr
from scripts.general_utils.mesa_grid_2 import MesaGrid, SimpleBinary

# %%

grid = MesaGrid("/home/koen/master-internship/mesa-models/grid-M-R-2026-11-02/")

for r in grid.filter(m=1.5, R=575):
    print(r)
    pass

r_org = r

grid = MesaGrid("/home/koen/master-internship/mesa-models/grid-different-q-2026-12-13/")

# %%

star = get_star(m=1.5)

plt.plot(r_org.age - 92, r_org.rl_1, c="k", linewidth=3)
plt.plot(r_org.age - 92, r_org.binary_separation, c="k", linewidth=3)
plt.plot(r_org.age - 92, r_org.R, c="k", linewidth=3)

for r in grid.filter(q=0.5, R=596):
    print(r.params["R"])
    plt.plot(r.age + 145, r.rl_1)
    plt.plot(r.age + 145, r.binary_separation)
    plt.plot(r.age + 145, r.R)

for r in grid.filter(q=0.5, R=594):
    print(r.params["R"])
    plt.plot(r.age + 145 - 428, r.rl_1)
    plt.plot(r.age + 145 - 428, r.binary_separation)
    plt.plot(r.age + 145 - 428, r.R)

for r in grid.filter(q=0.7, R=592):
    print(r.params["R"])
    plt.plot(r.age - 335, r.rl_1)
    plt.plot(r.age + 145, r.binary_separation)
    plt.plot(r.age - 335, r.R)

plt.xlim(2272007370.292999, 2272008444.528776)
plt.ylim(180, 1700)
plt.yscale("log")

plt.plot(star.age[star.ntpagb :], 10 ** star.log_R[star.ntpagb :], c="C9", zorder=-10)
plt.show()

# %%

star = get_star(m=1.5)

for r in g.filter(m=1.5, R=575):
    pass

plt.plot(r.star_2_mass / r.star_1_mass, r.rl_1, c="k", linewidth=3)
plt.plot(r.star_2_mass / r.star_1_mass, r.R, c="k", linewidth=3)

for r in grid.filter(q=0.5, R=585.25):
    print(r.params["R"])
    plt.plot(r.star_2_mass / r.star_1_mass, r.rl_1)
    plt.plot(r.star_2_mass / r.star_1_mass, r.R)

for r in grid.filter(q=0.5, R=584.25):
    print(r.params["R"])
    plt.plot(r.star_2_mass / r.star_1_mass, r.rl_1)
    plt.plot(r.star_2_mass / r.star_1_mass, r.R)
plt.show()

# %%

star = get_star(m=1.5)

for r in g.filter(m=1.5, R=575):
    pass

plt.plot(r.age, r.rl_1, c="k", linewidth=1)
plt.plot(r.age, r.R, c="k", linewidth=1)
plt.plot(r.age, r.binary_separation, c="k", linewidth=1)

for r in grid.filter(q=0.7, R=584.55):
    print(r.params["R"])
    plt.plot(r.age - 185, r.rl_1, c="C2")
    plt.plot(r.age - 185, r.binary_separation, c="C2")
    plt.plot(r.age - 185, r.R, c="C2")

for r in grid.filter(q=0.5, R=584.25):
    print(r.params["R"])
    plt.plot(r.age - 185 + 432, r.rl_1, c="C1")
    plt.plot(r.age - 185 + 432, r.binary_separation, c="C1")
    plt.plot(r.age - 185 + 432, r.R, c="C1")


plt.plot(
    star.age[star.ntpagb :] + 100, 10 ** star.log_R[star.ntpagb :], c="C9", zorder=-10
)
plt.show()

# %%

star = get_star(m=1.5)

for r in g.filter(m=1.5, R=575):
    pass

plt.plot(r.age, r.rl_1, c="k", linewidth=1)
plt.plot(r.age, r.R, c="k", linewidth=1)

for r in grid.filter(q=0.5):
    print(r.params["R"])
    plt.plot(r.age - 185, r.rl_1)
    plt.plot(r.age - 185, r.R)


plt.plot(
    star.age[star.ntpagb :] + 100, 10 ** star.log_R[star.ntpagb :], c="C9", zorder=-10
)
plt.show()
# %%

586, 588, 590, 592, 594, 596, 598, 600

# %%

r.bulk_names
# %%
