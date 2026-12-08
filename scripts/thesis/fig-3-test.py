for r in g.filter(m=1.5, R=500):
    pass

# %%

plt.plot(r.age, r.rl_1)
plt.plot(r.age, r.R)
plt.show()

# %%
vars(r.history)
# %%


L_sun = 3.828e26  # W
c = 2.99792458e8  # m/s
v_exp = 15e3  # m/s
M_sun = 1.98847e30  # kg
year = 3.15576e7  # s

constant = L_sun / (c * v_exp) * year / M_sun


plt.plot(r.age, 10**r.log_abs_mdot)
plt.plot(r.age, 10**r.lg_mtransfer_rate)
plt.plot(r.age, 10**r.lg_wind_mdot_1 / (1 - r.beta_accretion), c="C9", zorder=-1)
plt.plot(r.age, constant * 10**r.log_L, c="C9", zorder=-1)

plt.yscale("log")
plt.show()
# %%
