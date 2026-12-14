import numpy as np
import mesa_reader as mr
import pickle
from numpy.typing import NDArray


def compute_mu_profile(profile) -> NDArray[np.float64]:
    names = ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"]
    z_s = [1, 2, 2, 6, 7, 8, 10, 12]
    # atomic weights from https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl
    a_s = [
        1.00782503224,
        3.0160293201,
        4.00260325413,
        12,
        14.00307400443,
        15.99491461957,
        19.9924401762,
        23.985041697,
    ]

    mu_inv = 0
    X_tot = np.zeros(len(profile.mass))
    for n, Z_i, A_i in zip(names, z_s, a_s):
        X_i = profile.data(n)
        mu_inv += X_i * (1 + Z_i) / A_i
        X_tot += X_i
        print(n, X_i[0], (X_i * (1 + Z_i) / A_i)[0])
    mu = 1 / mu_inv
    mu = np.array(mu, dtype=np.float64)
    return mu


class AccretionResult:
    def __init__(self, index, mixing_mass, final_mu) -> None:
        self.index = index
        self.mixing_mass = mixing_mass
        self.final_mu = final_mu
        self.mass_profile: None | NDArray[np.float64] = None
        self.mu_profile_mix: None | NDArray[np.float64] = None
        self.mu_profile_original: None | NDArray[np.float64] = None

    def add_integration_result(
        self,
        mass: NDArray[np.float64],
        mu_profile: NDArray[np.float64],
        mu_profile_original: NDArray[np.float64],
    ) -> None:
        self.mass_profile = mass
        self.mu_profile_mix = mu_profile
        self.mu_profile_original = mu_profile_original


class AccretorProfile:
    def __init__(self, profile: mr.MesaData) -> None:
        self.center_h1 = float(profile.center_h1)
        self.age = float(profile.star_age)
        self.profile = profile
        self.mass = np.array(profile.mass, dtype=np.float64)
        self.mu = compute_mu_profile(profile)


class AccretorProfiles:
    def __init__(self) -> None:
        self.profiles = self.__get_profiles()
        self.profiles_old = self.__get_profiles(new=False)

    def __get_profiles(
        self, fresh=False, new=True
    ) -> dict[float, list[AccretorProfile]]:
        if new:
            dir = "single-ms-stars-3"
            name = "profiles_new"
        else:
            dir = "single-ms-stars"
            name = "profiles_old"
        if fresh:
            print("In Accretor.__get_profiles:\n\tloading profiles")
            profiles_dict: dict[float, list[AccretorProfile]] = {}
            for i, _ in enumerate(range(37)):
                profiles: list[AccretorProfile] = []
                mass = np.round(0.8 + 0.1 * i, 1)
                print(f"\tloading mass {mass}")
                for j in range(1, 41):
                    profile = mr.MesaData(
                        f"/home/koen/master-internship/mesa-models/{dir}/M{mass}/LOGS/MS/profile{j}.data"
                    )
                    profiles.append(AccretorProfile(profile))
                profiles_dict[mass] = profiles

            with open(
                f"/home/koen/master-internship/data/accretor-cache/{name}.pkl",
                "wb",
            ) as f:
                pickle.dump(profiles_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

            return profiles_dict

        else:
            try:
                with open(
                    f"/home/koen/master-internship/data/accretor-cache/{name}.pkl",
                    "rb",
                ) as f:
                    return pickle.load(f)

            except FileNotFoundError:
                return self.__get_profiles(fresh=True, new=new)


class Accretor:
    def __init__(
        self, profiles: AccretorProfiles, age: float, mass: float, new=True
    ) -> None:
        self.mass = mass
        print(self.mass)
        self.age = age

        if new:
            self.profiles = profiles.profiles
        else:
            self.profiles = profiles.profiles_old
        self.masses = self.__determine_profile_masses()
        print(self.masses)
        self.central_h1 = self.__get_center_h1()
        self.mu_curve, self.mass_curve = self.__get_mu_mass_curve()

    def __get_center_h1(self) -> float:
        interp_ages: list[float] = []
        for mass in self.masses:
            mass_profiles: list[AccretorProfile] = self.profiles[mass]
            h1s: list[float] = []
            ages: list[float] = []
            for profile in mass_profiles:
                h1s.append(profile.center_h1)
                ages.append(profile.age)

            interp_ages.append(np.interp(self.age, ages, h1s))

        return np.interp(self.mass, self.masses, interp_ages)

    def __determine_profile_masses(self) -> list[float]:
        masses: list[float] = []

        profile_masses: list[float] = list(self.profiles.keys())

        x: float = self.mass
        i: np.intp = np.searchsorted(profile_masses, x)

        lower: None | float
        upper: None | float

        if i == 0:
            lower = None
            upper = profile_masses[0]
        elif i == len(profile_masses):
            lower = profile_masses[-1]
            upper = None
        else:
            lower = profile_masses[i - 1]
            upper = profile_masses[i]

        if lower != None:
            masses.append(lower)
        if upper != None:
            masses.append(upper)

        return masses

    def __get_mu_mass_curve(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:

        if len(self.masses) == 1:
            mu, mass = self.__get_mu_mass_curve_per_mass(self.masses[0])
            mu = mu[::-1]
            # arg = np.argmin(mu)
            # mu[:arg] = mu[arg]
            return mu, mass[::-1]

        mu_lower, mass_lower = self.__get_mu_mass_curve_per_mass(self.masses[0])
        mu_upper, mass_upper = self.__get_mu_mass_curve_per_mass(self.masses[1])

        mass = np.unique(np.concatenate([mass_lower, mass_upper]))
        mass = np.concatenate([mass[mass < self.mass], [self.mass]])
        mu_lower = np.interp(mass, mass_lower, mu_lower)
        mu_upper = np.interp(mass, mass_upper, mu_upper)

        # Interpolation fraction in central H
        f = (self.mass - self.masses[0]) / (self.masses[1] - self.masses[0])

        # Interpolate evolutionary state
        mu = (1 - f) * mu_lower + f * mu_upper
        mu = mu[::-1]
        # arg = np.argmin(mu)
        # mu[:arg] = mu[arg]
        return mu, mass[::-1]

    def __get_mu_mass_curve_per_mass(
        self, mass
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        surrounding_profiles: list[AccretorProfile] = []

        profiles = self.profiles[mass][::-1]
        all_center_h1s: list[float] = []
        for profile in profiles:
            all_center_h1s.append(profile.center_h1)

        x: float = self.central_h1
        i: np.intp = np.searchsorted(all_center_h1s, x)

        lower: None | AccretorProfile
        upper: None | AccretorProfile

        if i == 0:
            lower = None
            upper = profiles[0]
        elif i == len(all_center_h1s):
            lower = profiles[-1]
            upper = None
        else:
            lower = profiles[i - 1]
            upper = profiles[i]

        if lower != None:
            surrounding_profiles.append(lower)
        if upper != None:
            surrounding_profiles.append(upper)

        if len(surrounding_profiles) == 1:
            profile = surrounding_profiles[0]
            return np.array(profile.mu[::-1]), np.array(profile.mass[::-1])

        mass_lower = np.array(surrounding_profiles[0].mass)[::-1]
        mu_lower = np.array(surrounding_profiles[0].mu)[::-1]
        mass_upper = np.array(surrounding_profiles[1].mass)[::-1]
        mu_upper = np.array(surrounding_profiles[1].mu)[::-1]
        mass = np.unique(np.concatenate([mass_lower, mass_upper]))

        mu_lower = np.interp(mass, mass_lower, mu_lower)
        mu_upper = np.interp(mass, mass_upper, mu_upper)

        # Interpolation fraction in central H
        f = (self.central_h1 - surrounding_profiles[0].center_h1) / (
            surrounding_profiles[1].center_h1 - surrounding_profiles[0].center_h1
        )

        # Interpolate evolutionary state
        mu = (1 - f) * mu_lower + f * mu_upper

        return mu, mass

    def effective_mu_vs_depth(
        self, M_acc: float, mu_acc: float, save_profile: bool = False
    ):
        ms = self.mass_curve

        ms = -np.diff(self.mass_curve)
        mus = (self.mu_curve[1:] + self.mu_curve[:-1]) / 2
        mu_current = mu_acc
        m_current = M_acc

        mu_profile = [mu_acc]

        crossing_index: int = 0
        for i, (m, mu) in enumerate(zip(ms, mus)):
            mu_last = mu_current
            mu_current = (m + m_current) / ((m / mu) + (m_current / mu_current))
            m_current = m + m_current
            mu_profile.append(mu_current)
            if mu < mu_current:
                crossing_index = np.min([i + 3, len(mus)])
        mu_profile = np.array(mu_profile, dtype=np.float64)

        mu_start = np.array([mus[0], mus[0]], dtype=np.float64)
        mu_profile_original = np.concatenate([mu_start, mus])
        mu_profile = np.concatenate([[mu_acc], mu_profile])
        mass = np.concatenate([[self.mass_curve[0] + M_acc], self.mass_curve])
        result = AccretionResult(
            crossing_index,
            self.mass_curve[0] - mass[crossing_index],
            mu_profile[crossing_index],
        )

        if save_profile:
            result.add_integration_result(mass, mu_profile, mu_profile_original)

        return result
