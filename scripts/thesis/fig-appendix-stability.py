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

model_fail = mr.MesaData(
    "/home/koen/master-internship/mesa-models/single-stars/z0.00557/first-try/M2.5/LOGS/TPAGB/history.data"
)
model_succes = mr.MesaData(
    "/home/koen/master-internship/mesa-models/single-stars/z0.00557/completed/M2.500/LOGS/TPAGB/history.data"
)

# %%
m = 2.5
star_fail = get_star(
    full_path=f"/home/koen/master-internship/mesa-models/single-stars/z0.00557/first-try/M{m}"
)
star_succes = get_star(m=m)

plt.plot(
    star_succes.age[star_succes.ntpagb :], star_succes.radius[star_succes.ntpagb :]
)
plt.plot(star_fail.age[star_fail.ntpagb :], star_fail.radius[star_fail.ntpagb :])
plt.show()

# %%

m = 2.5
star_fail = get_star(
    full_path=f"/home/koen/master-internship/mesa-models/single-stars/z0.00557/first-try/M{m}"
)
star_succes = get_star(m=m)

plt.plot(star_succes.age[star_succes.ntpagb :], star_succes.zones[star_succes.ntpagb :])
plt.plot(star_fail.age[star_fail.ntpagb :], star_fail.radius[star_fail.ntpagb :])
plt.show()

# %%

plt.plot(model_succes.star_age, model_succes.num_zones)
plt.plot(model_fail.star_age, model_fail.num_zones)
plt.show()

# %%
