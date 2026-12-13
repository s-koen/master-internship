for r in g.filter(m=1.5, R=500):
    pass

# %%

plt.plot(r.age, r.rl_1)
plt.plot(r.age, r.R)
plt.show()

# %%
vars(r.history)
# %%

fig, axs = plt.subplots(
    1, 2, sharex=False, figsize=set_size(side, height=0.5), constrained_layout=True
)

L_sun = 3.828e26  # W
c = 2.99792458e8  # m/s
v_exp = 15e3  # m/s
M_sun = 1.98847e30  # kg
year = 3.15576e7  # s

constant = L_sun / (c * v_exp) * year / M_sun
star = get_star(m=1.5)

axs[0].plot(star.age - star.age[star.ntpagb], 10**star.log_R, c="C9", linewidth=1)
axs[0].plot(r.age - star.age[star.ntpagb], r.R, c="k", linewidth=1)
axs[0].plot(r.age - star.age[star.ntpagb], r.rl_1, c=redimpact, linewidth=1)

axs[1].plot(r.age - star.age[star.ntpagb], 10**r.log_abs_mdot, c="k", linewidth=1)
axs[1].plot(
    r.age - star.age[star.ntpagb], 10**r.lg_mtransfer_rate, c=redimpact, linewidth=1
)
axs[1].plot(
    r.age - star.age[star.ntpagb],
    constant * 10**r.log_L,
    c="C9",
    zorder=-1,
    linewidth=1,
)

axs[1].set_ylim(1.8790093188144678e-06, 0.0002902673745778652)
axs[0].set_ylim(66.29647217698962, 616.4702877529446)
axs[1].set_xlim(
    2271965065.000496 - star.age[star.ntpagb], 2272003696.35812 - star.age[star.ntpagb]
)
axs[0].set_xlim(
    2271860877.427606 - star.age[star.ntpagb],
    2272036338.6911187 - star.age[star.ntpagb],
)
axs[1].set_yscale("log")


axs[0].set_ylabel("$R$ ($R_\\odot$)")
axs[0].set_xlabel("TP--AGB age (yr)")
axs[1].set_xlabel("TP--AGB age (yr)")
axs[1].set_ylabel("$\\dot{M}$ ($M_\\odot \\textrm{ yr}^{-1}$)")

for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)

plt.savefig("/home/koen/LaTeX-setup/plots/thesis-results-3.pgf", format="pgf")
plt.show()
plt.close()
# %%

fig, axs = plt.subplots(
    1, 2, sharex=False, figsize=set_size(side, height=0.5), constrained_layout=True
)

L_sun = 3.828e26  # W
c = 2.99792458e8  # m/s
v_exp = 15e3  # m/s
M_sun = 1.98847e30  # kg
year = 3.15576e7  # s

constant = L_sun / (c * v_exp) * year / M_sun
star = get_star(m=1.5)

axs[0].plot(star.age - star.age[star.ntpagb], 10**star.log_R, c="C9", linewidth=1)
axs[0].plot(r.age - star.age[star.ntpagb], r.R, c="k", linewidth=1)
axs[0].plot(r.age - star.age[star.ntpagb], r.rl_1, c=redimpact, linewidth=1)

axs[1].plot(r.age - star.age[star.ntpagb], 10**r.log_abs_mdot, c="k", linewidth=1)
axs[1].plot(
    r.age - star.age[star.ntpagb], 10**r.lg_mtransfer_rate, c=redimpact, linewidth=1
)
axs[1].plot(
    r.age - star.age[star.ntpagb],
    constant * 10**r.log_L,
    c="C9",
    zorder=-1,
    linewidth=1,
)

axs[1].set_ylim(1.8790093188144678e-06, 0.0002902673745778652)
axs[0].set_ylim(66.29647217698962, 616.4702877529446)
axs[1].set_xlim(
    2271965065.000496 - star.age[star.ntpagb], 2272003696.35812 - star.age[star.ntpagb]
)
axs[0].set_xlim(
    2271860877.427606 - star.age[star.ntpagb],
    2272036338.6911187 - star.age[star.ntpagb],
)
axs[1].set_yscale("log")


axs[0].set_ylabel("$R$ ($R_\\odot$)")
axs[0].set_xlabel("TP--AGB age (yr)")
axs[1].set_xlabel("TP--AGB age (yr)")
axs[1].set_ylabel("$\\dot{M}$ ($M_\\odot \\textrm{ yr}^{-1}$)")

for ax in axs:
    ax.spines[["right", "top"]].set_visible(False)

# plt.savefig("/home/koen/LaTeX-setup/plots/thesis-results-3.pgf", format="pgf")
plt.show()
plt.close()
# %%
