for r in g.filter(m=1.5, R=500):
    pass

# %%

plt.plot(r.age, r.rl_1)
plt.plot(r.age, r.R)
plt.show()

# %%
vars(r.history)
# %%
plt.plot(r.age, r.log_abs_mdot)
plt.plot(r.age, 10**r.lg_wind_mdot_1 / (1 - r.beta_accretion))
plt.show()
# %%
