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

from tqdm import tqdm
import pandas as pd

df = AbundanceTables()


def get_ls(ab):
    fe = 0
    for i, name in enumerate(ab.elements_name):

        if name in ["sr", "y", "zr"]:
            fe += ab.iron_abundance[i]

    return fe / 3


def get_hs(ab):
    fe = 0
    for i, name in enumerate(ab.elements_name):

        if name in [
            "ba",
            "la",
            "ce",
            "nd",
        ]:
            fe += ab.iron_abundance[i]

    return fe / 4


def get_s(ab):
    fe = 0
    for i, name in enumerate(ab.elements_name):

        if name in ["ba", "la", "ce", "nd", "sr", "y", "zr"]:
            fe += ab.iron_abundance[i]

    return fe / 7


def get_ba(ab):
    fe = 0
    for i, name in enumerate(ab.elements_name):

        if name in ["ba"]:
            fe += ab.iron_abundance[i]

    return fe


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
        return np.nan, np.nan, False, np.nan

    # Interpolate stellar properties onto the binary time
    m_env_rlof = np.interp(t_rlof, star.age, star.m_env)
    m_star_rlof = np.interp(t_rlof, star.age, star.mass)
    r_star_rlof = np.interp(t_rlof, star.age, 10**star.log_R)

    # Check whether RLOF happened during the TP-AGB
    t_tpagb = star.age[star.ntpagb]
    rlof_tpagb = t_rlof >= t_tpagb

    return m_env_rlof, m_star_rlof, rlof_tpagb, r_star_rlof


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


from concurrent.futures import ProcessPoolExecutor

df = AbundanceTables()

Ps = np.logspace(np.log10(100), np.log10(1000000), 200)


def run_model(pi):

    ms = np.arange(1, 3.01, 0.1)
    qss = np.linspace(0.1, 1.0, 19)
    epss = [0.1]

    wind_methods = ["Saladino"]

    results = []

    for mi in ms:
        star = get_star(m=mi)

        for qi in qss:

            for method in wind_methods:
                a_init = period_to_a(pi, qi, mi)
                ri = period_to_RL(pi, qi, mi)
                star, Options, q_init, a_init, e_init, Bins = call_evolution(
                    star, qi, a_init, simple_only=True, wind_model=method
                )
                bin = Bins[0]
                m_env_rlof, m_star_rlof, rlof_tpagb, r_star_rlof = get_rlof_properties(
                    star, bin
                )

                rlof_arg = np.argwhere(star.age >= bin.age[-1])[0][0]
                r_max_thus_far = np.nanmax(10 ** star.log_R[:rlof_arg])
                r_max_star = np.nanmax(10**star.log_R)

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
                    qs = np.linspace(qi_rlof, qf, 100)
                    wind = CombineEvolve(
                        alpha=alpha,
                        beta=beta,
                        delta=delta,
                        gamma=1.44,
                        qs=qs,
                        M_1_i=mi_rlof,
                    )
                    a_over_a0 = wind.a_over_a0[-1]

                    alpha = bin.beta[-2]
                    beta = 0
                    delta = 0
                    qs = 1 / np.linspace(
                        qf, q_f(qf, mf, m_core_final, alpha, beta, delta), 100
                    )
                    a_array_pre_min = np.nanmin(bin.a)
                    a_array_rlof_min = np.nanmin(bin.a[-1] * wind.a_over_a0)
                    a_array_wind_min = np.nanmin(
                        bin.a[-1]
                        * wind.a_over_a0[-1]
                        * np.array([a_ratio(q, qs[0], alpha, 0.6) for q in qs])
                    )
                    a_min = min([a_array_pre_min, a_array_rlof_min, a_array_wind_min])
                    final_a = np.array([a_ratio(q, qs[0], alpha, 0.6) for q in qs])[-1]
                    a_final = bin.a[-1] * final_a * a_over_a0
                    p_final = period_days(
                        1 / qs[-1], m_core_final, rl(a_final, 1 / qs[-1])
                    )
                    delta_m_wind_after_rlof = mf - m_core_final

                else:
                    delta_m_rlof = 0
                    qi_rlof = bin.m2[-1] / bin.m1[-1]
                    a_final = bin.a[-1]
                    a_min = np.nanmin(bin.a)
                    p_final = period_days(
                        bin.m2[-1] / bin.m1[-1],
                        star.mass[-1],
                        rl(a_final, bin.m2[-1] / bin.m1[-1]),
                    )
                    delta_m_wind_after_rlof = 0

                for eps in epss:
                    eps_actual = (
                        eps * delta_m_rlof + bin.beta[-2] * delta_m_wind_after_rlof
                    ) / (delta_m_wind_after_rlof + delta_m_rlof + 1e-20)
                    ab = Abundances(
                        None,
                        df,
                        mass=mi,
                        sb=bin,
                        sampling=33,
                        mass_transfer_efficiency=eps,
                    )
                    if ab.m_env[-1] > 0.04:
                        m2f = bin.m2[-1] + ab.m_env[-1] * eps_actual
                    else:
                        m2f = bin.m2[-1]

                    results.append(
                        {
                            "p_init": pi,
                            "r_init": ri,
                            "a_init": a_init,
                            "m1i": mi,
                            "m1f": star.mass[-1],
                            "m_env_rlof": m_env_rlof,
                            "m_star_rlof": m_star_rlof,
                            "r_star_rlof": r_star_rlof,
                            "r_max_thus_far": r_max_thus_far,
                            "r_max_star": r_max_star,
                            "rlof_tpagb": rlof_tpagb,
                            "a_final": a_final,
                            "a_min": a_min,
                            "p_final": p_final,
                            "delta_m_rlof": delta_m_rlof,
                            "q_rlof": qi_rlof,
                            "m2_rlof": bin.m2[-1],
                            "m1_rlof": bin.m1[-1],
                            "qi": qi,
                            "eps": eps,
                            "eps_actual": eps_actual,
                            "m2f": m2f,
                            "s": get_s(ab),
                            "hs": get_hs(ab),
                            "ls": get_ls(ab),
                            "ba": get_ba(ab),
                            "wind": method,
                            "beta": bin.beta[-2],
                        }
                    )

    with open(
        f"/home/koen/master-internship/scripts/w39/cache/df2_{pi:.1f}.pkl",
        "wb",
    ) as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    return results


from concurrent.futures import ProcessPoolExecutor, as_completed

if __name__ == "__main__":

    np.random.shuffle(Ps)
    print(Ps)
    with ProcessPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(run_model, pi) for pi in Ps]

        results = [
            future.result()
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
            )
        ]

    results = [result for r_results in results for result in r_results]

df_results = pd.DataFrame(results)
print(df_results)

with open(
    f"/home/koen/master-internship/scripts/w39/cache/df2.pkl",
    "wb",
) as f:
    pickle.dump(df_results, f, protocol=pickle.HIGHEST_PROTOCOL)
