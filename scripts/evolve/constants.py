class Constants:
    """
    Physical and astronomical connstants in cgs units.
    """

    Msun = 1.3271244e26 / 6.67430e-8
    Rsun = 6.957e10
    Lsun = 3.828e33
    AU = 1.49597870700e13
    pi = 3.1415926535897932384626433832795028841971693993751e0
    rad2a = 180.0e0 / pi
    pc = 3.600e3 * rad2a
    km = 1.0e5
    yr = 365.25 * 24 * 60 * 60
    day = 24 * 60 * 60

    G = 6.67430e-8
    h = 6.62607015e-27
    kB = 1.380649e-16
    mp = 1.6726219e-24
    me = 9.1093837015e-28
    c = 2.99792458e10
    q = (c / 10) * 1.602176634e-19
    eV = 1.602176634e-12
    sigma_Th = 6.6524e-25

    # derived quantities, calculate from fundamental constants?
    a_rad = 7.5647e-15
    sigma_SB = 5.67051e-5
    R_gas = 8.3145e7
