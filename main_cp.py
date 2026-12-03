import numpy as np
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP
import os

#reactor_type = int(input("Enter the type of reactor (1 for PWR, 2 for BWR): "))
reactor_type = 1 #REMOVE IN FINAL SUBMISSION

#Directory for generated figures
FIG_DIR = 'figures'

#Creating figure directory for you (if you need)
os.makedirs(FIG_DIR, exist_ok=True)

"""
PWR
"""
if reactor_type == 1:
    reactor_name = 'PWR'
    reactor_color = 'blue'
    H = 4.1 # m
    d_rod = 0.94e-2 # m
    pitch = 1.25e-2 # m
    d_fuel = 0.81e-2 # m
    t_gap = 0.005e-2 # m
    k_gap = 0.25 # W/m-K
    k_fuel = 3.6 # W/m-K
    k_clad = 21.5 # W/m-K

    G = 3800 # kg/m^2-s
    q0 = 38000 # W/m
    p0 = 15e6 # Pa
    T_f0 = 277 + 273.15 # K

"""
BWR
"""
if reactor_type == 2:
    reactor_name = 'BWR'
    reactor_color = 'red'
    H = 4.0 # m
    d_rod = 1.228e-2 # m
    pitch = 1.621e-2 # m
    d_fuel = 1.041e-2 # m
    t_gap = 0.011e-2 # m
    k_gap = 0.25 # W/m-K
    k_fuel = 3.6 # W/m-K
    k_clad = 21.5 # W/m-K

    G = 2350 # kg/m^2-s
    q0 = 55000 # W/m
    p0 = 7.5e6 # Pa
    T_f0 = 272 + 273.15 # K

#initial constant properties
A_f = (pitch)**2-0.25*np.pi*d_rod**2
perimeter = np.pi*d_rod
d_h = 4*A_f/perimeter
mdot = G*A_f
g = 9.81
c_p = CP.PropsSI('C', 'P', p0, 'T', T_f0, 'Water') # J/kg-K
k = CP.PropsSI('L', 'P', p0, 'T', T_f0, 'Water') # W/m-K
rho = CP.PropsSI('D', 'P', p0, 'T', T_f0, 'Water') # kg/m^3
h0 = CP.PropsSI('H', 'P', p0, 'T', T_f0, 'Water') # J/kg
mu = CP.PropsSI('V', 'P', p0, 'T', T_f0, 'Water') # Pa-s
v_f = 1/CP.PropsSI('D', 'P', p0, 'Q', 0, 'Water') # m^3/kg
v_g = 1/CP.PropsSI('D', 'P', p0, 'Q', 1, 'Water') # m^3/kg
mu_f = CP.PropsSI('V', 'P', p0, 'Q', 0, 'Water') # Pa-s
mu_g = CP.PropsSI('V', 'P', p0, 'Q', 1, 'Water') # Pa-s

# heat fluxes
def q_lin(z):
    return q0 * np.sin(np.pi*z/H)

def q_flux(z):
    return q_lin(z)/perimeter

def mesh_space(N, height=H):
    z_space = np.linspace(0, height, N+1)
    dz = height/N
    return z_space, dz

def enthalpy_finder(N):
    z_space, dz = mesh_space(N)
    h_space = np.zeros(N+1)
    h_space[0] = h0 #initial condition
    for i in range(N):
        h_space[i+1] = h_space[i] + q_lin(z_space[i])/mdot*dz
    return z_space, h_space

def enthalpy_exact(z):
    #Analytical sol, just using to check for enthalpy finder
    return h0 + q0*H/(np.pi*mdot)*(1 - np.cos(np.pi*z/H))

def dimensionless_groups():
    Re = G*d_h/mu
    Pr = c_p*mu/k
    return Re, Pr

# non-constant sat properties
def T_sat(P):
    return CP.PropsSI('T', 'P', P, 'Q', 0, 'Water') # K

def h_f(P):
    return CP.PropsSI('H', 'P', P, 'Q', 0, 'Water') # J/kg

def h_g(P):
    return CP.PropsSI('H', 'P', P, 'Q', 1, 'Water') # J/kg

def h_fg(P):
    return h_g(P)-h_f(P)

def plot_heat(N):
    z_space, h_space = enthalpy_finder(N)
    Re, Pr = dimensionless_groups()

    print(f"{reactor_name}")
    print(f"A_f = {A_f:.4e} m^2, d_h = {d_h*100:.4f} cm, mdot = {mdot:.4f} kg/s")
    print(f"c_p = {c_p:.0f} J/kg-K, k = {k:.4f} W/m-K, mu = {mu:.4e} Pa-s, rho = {rho:.1f} kg/m^3")
    print(f"Re = {Re:.3e}, Pr = {Pr:.3f}")
    print(f"T_sat = {T_sat(p0)-273.15:.2f} C, h_in = {h0/1e3:.1f}, h_f = {h_f(p0)/1e3:.1f}, h_g = {h_g(p0)/1e3:.1f} kJ/kg")
    print(f"Channel power = {mdot*(h_space[-1]-h_space[0])/1e3:.2f} kW")
    print(f"Outlet enthalpy = {h_space[-1]/1e3:.2f} kJ/kg")
    print(f"Outlet x_e (using inlet pressure) = {(h_space[-1]-h_f(p0))/(h_g(p0)-h_f(p0)):.4f}")
    err = np.max(np.abs(h_space - enthalpy_exact(z_space)))
    print(f"Max error vs analytic = {err:.3f} J/kg")

    #Heat gen plot
    plt.figure()
    plt.plot(q_lin(z_space)/1e3, z_space, color=reactor_color)
    plt.xlabel('$q\'$ (kW/m)')
    plt.ylabel('$z$ (m)')
    plt.grid()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-lin-heat-gen-vs-z'))
    plt.close()

    #Enthalpy vs z plot
    plt.figure()
    plt.plot(h_space/1e3, z_space, label='Coolant Enthalpy', color=reactor_color)
    plt.axvline(h_f(p0)/1e3, ls='--', color='black', label='inlet $h_f$')
    plt.xlabel('Enthalpy (kJ/kg)')
    plt.ylabel('$z$ (m)')
    plt.grid()
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-enthalpy-vs-z'))
    plt.close()

def eq_quality(h, P):
    return (h-h_f(P))/h_fg(P)

def determine_pressure_props(x_e):
    '''
    returns specific volume and friction factor for `pressure_finder()`
    '''
    Re = dimensionless_groups()[0]
    #friction factor correlation (Blasius for one-phase and Darcy for two-phase)
    f_1p = 0.316*Re**(-0.25) # Blasius
    if x_e <= 0:
        #subcooled
        v = 1/rho
        f = f_1p
        return v, f
    if x_e > 1:
        x=1
    else:
        x=x_e #same in vapor dome
    v_m = v_f + x*(v_g-v_f)
    mu_m = (x/mu_g + (1-x)/mu_f)**(-1)
    f_2p = f_1p * (mu_m/mu)**0.25
    return v_m, f_2p

def pressure_finder(N):
    '''
    looking kinda wrong atm
    '''
    z_space, h_space = enthalpy_finder(N)
    dz = H/N

    P = np.zeros(N+1)
    x_e = np.zeros(N+1)
    v_m = np.zeros(N+1)
    dP_fric = np.zeros(N+1)
    dP_grav = np.zeros(N+1)
    dP_acc = np.zeros(N+1)

    P[0] = p0
    x_e[0] = eq_quality(h_space[0], P[0])

    v_m[0], f = determine_pressure_props(x_e=x_e[0])

    for i in range(N):
        tau_f = 0.5*f*G**2*v_m[i] #may need to comeback, darcy friction factor is 4 times fanning friction factor. That is not accounted for here.
        #tau_f = 2*f*G**2*v_m
        friction = tau_f * (4/d_h)
        gravity = g/v_m[i]

        x_e[i+1] = eq_quality(h_space[i+1], P[i]-(friction+gravity)*dz)
        v_m[i+1], f = determine_pressure_props(x_e[i+1])

        acceleration = G**2 * (v_m[i+1] - v_m[i])
        P[i+1] = P[i]-(friction+gravity)*dz - acceleration
        dP_fric[i+1] = dP_fric[i] + friction*dz
        dP_grav[i+1] = dP_grav[i] + gravity*dz
        dP_acc[i+1] = dP_acc[i] + acceleration

    return z_space, P, x_e, v_m, dP_fric, dP_grav, dP_acc

def pressure_plotter(N):
    z_space, P, x_e, v_m, dP_fric, dP_grav, dP_acc = pressure_finder(N)

    plt.figure()
    plt.plot(P/1e6, z_space, color=reactor_color)
    plt.xlabel("Pressure (MPa)")
    plt.ylabel("$z$ (m)")
    plt.grid()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-pressure-vs-z'))
    plt.close()

def diddy_boelter():
    Re, Pr = dimensionless_groups()
    Nu = 0.023 * Re**0.8 * Pr**0.4
    h = Nu*k/d_h
    return h

def heat_constants(T_w):
    '''
    in-progress
    '''
    #HT at the boundary
    if T_w <= T_sat(p0):
        pass
        #single phase



    
plot_heat(100)
pressure_plotter(1000)