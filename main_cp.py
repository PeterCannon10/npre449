"""
Peter Cannon
Github: PeterCannon10
Date: 120926
Class: NPRE 449
Project: Final Computer Project

Description
-----------
Solves for properties in a BWR and PWR hot channel for analysis in accompanying report (see GitHub repo for pdf)
"""

import numpy as np
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP
import os

reactor_type = int(input("Enter the type of reactor (1 for PWR, 2 for BWR): "))
#reactor_type = 2
debug_output = False # change to TRUE to see numerical values like maximum temperature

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
rho_f = CP.PropsSI('D', 'P', p0, 'Q', 0, 'Water') # kg/m^3
rho_g = CP.PropsSI('D', 'P', p0, 'Q', 1, 'Water') # kg/m^3
P_c = 22.064e6 # Pa
MM_w = 18.015 # g/mol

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
        tau_f = 0.5*f*G**2*v_m[i]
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
    '''
    Finds single phase HTC h
    '''
    Re, Pr = dimensionless_groups()
    Nu = 0.023 * Re**0.8 * Pr**0.4
    h = Nu*k/d_h
    return h

def h_NB_finder(P, q_flux):
    '''
    Finds HTC in 2 phase, accounts for nucleate boiling
    '''
    h_NB = 55*(P/P_c)**0.12*q_flux**(2/3)*(-np.log10(P/P_c))**(-0.55)*MM_w**(-0.5)
    return h_NB

def liu_winterton_consts(x_e):
    Re, Pr = dimensionless_groups()
    if x_e >= 0:
        x = x_e
    elif x_e < 0:
        x = 0
    F = (1 + x*Pr*(rho_f/rho_g-1))**0.35
    S = (1 + 0.055*F**0.1*Re**0.16)**(-1)
    return F, S

def T_wall_finder(q_flux, T_m, T_s, P, x_e):
    F, S = liu_winterton_consts(x_e)
    A = F*diddy_boelter()
    B = S*h_NB_finder(P, q_flux)
    return (A**2*T_m + B**2*T_s + ((A**2+B**2)*q_flux**2 - A**2*B**2*(T_m-T_s)**2)**(0.5))/(A**2 + B**2)

def temperature_finder1(N):
    z_space, P, x_e, v_m, dP_fric, dP_grav, dP_acc = pressure_finder(N)
    h_space = enthalpy_finder(N)[-1]
    h_1p = diddy_boelter()

    T_s = np.zeros(N+1) # saturation temperature
    T_m = np.zeros(N+1) # mean coolant temperature
    T_co = np.zeros(N+1) # clad outer temperature
    onb_check = np.full(N+1, False) # checks for ONB

    z_onb = None
    z_sat = None
    for i in range(N+1):
        T_s[i] = T_sat(P[i])

        if x_e[i] < 0:
            # subcooled liquid
            T_m_i = (h_space[i] - h0)/c_p + T_f0
            if T_m_i < T_s[i]:
                # checks under saturation
                T_m[i] = T_m_i
            else:
                # if over satuarion
                T_m[i] = T_s[i]
        else:
            T_m[i] = T_s[i] # saturation temperature

        T_co[i] = T_m[i] + q_flux(z_space[i])/h_1p
        if T_co[i] >= T_s[i]:
            # ONB
            onb_check[i] = True
            T_co[i] = T_wall_finder(q_flux(z_space[i]), T_m[i], T_s[i], P[i], x_e[i])

        if True in onb_check:
            onb_idx = np.argwhere(onb_check == True)[0][0]
            z_onb = z_space[onb_idx]
        for j in range(len(x_e)):
            if x_e[j] >= 0:
                z_sat = z_space[j]
                break
    return z_space, T_m, T_s, T_co, z_onb, z_sat

def temperature_plotter1(N):
    z_space, T_m, T_s, T_co, z_onb, z_sat = temperature_finder1(N)

    # Coolant Temperature
    plt.figure()
    plt.plot(T_m-273.15, z_space, color=reactor_color, label='Fluid Temperature')
    plt.plot(T_s-273.15, z_space, ls='--', color = 'black', label='Saturation Temperature')
    if z_onb is not None:
        plt.axhline(z_onb, color='gray', ls='--', label='ONB')
    if z_sat is not None:
        plt.axhline(z_sat, color='gray', ls='-.', label='Saturated Boiling')
    plt.xlabel('Temperature (°C)')
    plt.ylabel('$z$ (m)')
    plt.grid()
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-fluid-temperature-vs-z.png'))
    plt.close()

    # Clad Outer Surface Temperature
    plt.figure()
    plt.plot(T_co-273.15, z_space, color=reactor_color, label='Clad Outer Temperature')
    plt.plot(T_s-273.15, z_space, ls='--', color = 'black', label='Saturation Temperature')
    if z_onb is not None:
        plt.axhline(z_onb, color='gray', ls='--', label='ONB')
    if z_sat is not None:
        plt.axhline(z_sat, color='gray', ls='-.', label='Saturated Boiling')
    plt.xlabel('Temperature (°C)')
    plt.ylabel('$z$ (m)')
    plt.grid()
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-clad-outer-temperature-vs-z.png'))
    plt.close()

def dT_clad(q_lin):
    r_fuel = d_fuel/2
    r_ci = r_fuel + t_gap
    r_co = d_rod/2
    return q_lin/(2*np.pi*k_clad)*np.log(r_co/r_ci)

def dT_gap(q_lin):
    r_fuel = d_fuel/2
    r_ci = r_fuel + t_gap
    r_co = d_rod/2
    return q_lin/(2*np.pi*k_gap)*np.log(r_ci/r_fuel)

def dT_fuel(q_lin):
    r_fuel = d_fuel/2
    r_ci = r_fuel + t_gap
    r_co = d_rod/2
    return q_lin/(4*np.pi*k_fuel)

def temperature_finder2(N):
    z_space, T_m, T_s, T_co, z_onb, z_sat = temperature_finder1(N)

    T_ci = T_co + dT_clad(q_lin(z_space))
    T_fo = T_ci + dT_gap(q_lin(z_space))
    T_cl = T_fo + dT_fuel(q_lin(z_space))

    return z_space, T_m, T_s, T_co, T_ci, T_fo, T_cl, z_onb, z_sat

def temperature_plotter2(N):
    z_space, T_m, T_s, T_co, T_ci, T_fo, T_cl, z_onb, z_sat = temperature_finder2(N)

    # Max Temperatures
    if debug_output:
        print(f'Max Centerline Temperature: {str(np.max(T_cl)-273.15)}°C')
        print(f'Max Fuel Surface Temperature: {str(np.max(T_fo)-273.15)}°C')
        print(f'Max Coolant Temperature: {str(np.max(T_m)-273.15)}°C')
        print(f'Max Clad Inner Surface Temperature: {str(np.max(T_ci)-273.15)}°C')
        print(f'Max Clad Outer Surface Temperature: {str(np.max(T_co)-273.15)}°C')

    # Clad Inner Surface Temperature
    plt.figure()
    plt.plot(T_ci-273.15, z_space, color=reactor_color, label="Clad Inner Temperature")
    plt.plot(T_s-273.15, z_space, ls='--', color = 'black', label='Saturation Temperature')
    plt.xlabel('Temperature (°C)')
    plt.ylabel('$z$ (m)')
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-clad-inner-temperature-vs-z'))
    plt.close()

    # Fuel Surface Temperature
    plt.figure()
    plt.plot(T_fo-273.15, z_space, color=reactor_color, label="Fuel Surface Temperature")
    plt.plot(T_s-273.15, z_space, ls='--', color = 'black', label='Saturation Temperature')
    plt.xlabel('Temperature (°C)')
    plt.ylabel('$z$ (m)')
    plt.grid()
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-fuel-surface-temperature-vs-z'))
    plt.close()

    # Centerline Temperature
    plt.figure()
    plt.plot(T_cl-273.15, z_space, color=reactor_color, label="Centerline Temperature")
    plt.plot(T_s-273.15, z_space, ls='--', color = 'black', label='Saturation Temperature')
    plt.xlabel('Temperature (°C)')
    plt.ylabel('$z$ (m)')
    plt.grid()
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-centerline-temperature-vs-z'))
    plt.close()

def void_fraction(x_e):
    x = x_e.copy()
    x[x < 0] = 0
    x[x > 1] = 1

    rho_m = (x*v_g + (1-x)*v_f)**(-1)
    alpha = (rho_m-rho_f)/(rho_g-rho_f)
    return alpha

def critical_quality(P, L_cr):
    d_e = d_h
    G_star = 3375*(1-P/P_c)**3
    a = np.zeros_like(G_star)
    for i in range(len(G_star)):
        if G <= G_star[i]:
            a[i] = (1+1.481e-4*(1-P[i]/P_c)**(-3)*G)**(-1)
        elif G > G_star[i]:
            a[i] = (1-P[i]/P_c)/(G/1000)**(1/3)
    b = 0.199*(P_c/P - 1)**(0.4)*G*d_e**(1.4)
    return d_h/d_e * (a*(L_cr)/(L_cr+b))

def two_phase_prop_finder(N):
    z_space, P, x_e, v_m, dP_fric, dP_grav, dP_acc = pressure_finder(N)
    alpha = void_fraction(x_e)
    rho_m = 1/v_m
    x_cr = np.zeros(N+1)
    z_sat = None
    for i in range(len(x_e)):
        if x_e[i] >= 0:
            z_sat = z_space[i]
            L_cr = z_space[i:] - z_sat # boiling length
            x_cr[i:] = critical_quality(P[i:], L_cr) # isolates boiling region for x_cr
            break
    return z_space, rho_m, x_e, x_cr, alpha, z_sat

def two_phase_plotter(N):
    '''
    Two phase property plotter only relevant to BWR
    '''
    z_space, rho_m, x_e, x_cr, alpha, z_sat = two_phase_prop_finder(N)
    x = x_e.copy()
    x[x < 0] = 0
    x[x > 1] = 1

    # Density
    plt.figure()
    plt.plot(rho_m, z_space, color=reactor_color, label='Mean Density')
    if z_sat is not None:
        plt.axhline(z_sat, color='gray', ls='--', label='Saturated Boiling')
    plt.xlabel('Density (kg/m$^3$)')
    plt.ylabel('$z$ (m)')
    plt.grid()
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-density-vs-z.png'))
    plt.close()

    # Quality and critical quality
    if reactor_color == "blue":
        reactor_colors = ['#070157', '#1200ff', '#00a2e8']
    elif reactor_color == "red":
        reactor_colors = ['#63001e', '#ff004c', '#ff4fb6']
    plt.figure()
    plt.plot(x_cr, z_space, color=reactor_colors[2], label='Critical Quality')
    plt.plot(x, z_space, color=reactor_colors[0], label='Quality')
    plt.plot(x_e, z_space, color=reactor_colors[1], ls='--', label='Equilibrium Quality')
    if z_sat is not None:
        plt.axhline(z_sat, color='gray', ls='-.', label='Saturated Boiling')
    plt.xlabel('Quality')
    plt.ylabel('$z$ (m)')
    plt.grid()
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-quality-vs-z.png'))
    plt.close()

    # Void fraction
    plt.figure()
    plt.plot(alpha, z_space, color=reactor_color, label='Void Fraction')
    if z_sat is not None:
        plt.axhline(z_sat, color='gray', ls='--', label='Saturated Boiling')
    plt.xlabel('Void Fraction')
    plt.ylabel('$z$ (m)')
    plt.grid()
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-void-fraction-vs-z.png'))
    plt.close()

def w3_crit_heat_flux(P, x_e): # remove h0 parameter, hope nothing messes up
    '''
    Units
    q''_cr: BTU/hr-ft^2
    P: psia
    G: lb/hr-ft^2
    h: BTU/lb
    D_h: in
    L: in
    '''
    P_us = P/6894.757 # psia
    G_us = G*737.34 # lb/hr-ft^2
    h_f_us = h_f(P)/2326 # BTU/lb
    h0_us = h0/2326 # BTU/lb
    D_h_us = d_h/0.0254 # in

    part1 = (2.022 - 0.0004302*P_us) + (0.1722-0.0000984*P_us)*np.exp((18.177-0.004129*P_us)*x_e)
    part2 = ((0.1484-1.596*x_e + 0.1729*x_e*np.abs(x_e))*G_us/1e6+1.037)
    part3 = (1.157-0.869*x_e)
    part4 = (0.2664 + 0.8357*np.exp(-3.151*D_h_us))
    part5 = (0.8258 + 0.000794*(h_f_us-h0_us))

    q_cr_SI = part1*part2*part3*part4*part5*1e6*3.15459 # W/m^2
    return q_cr_SI

def bwr_critical_flux(P, x_e):
    G_us = G*737.34/1e6 # lb/hr-ft^2
    P_us = P/6894.757 # psia
    D_us = d_h/0.0254 # in

    if x_e < (0.197-0.108*G_us):
        q = 0.705+0.237*G_us
    elif x_e < (0.254-0.026*G_us):
        q = 1.634-0.270*G_us-4.71*x_e
    else:
        q = 0.605-0.164*G_us-0.653*x_e

    if D_us > 0.60: #correction Eq 12-67 T-K
        q = q - 2.19*(D_us**2 - 0.36)*(x_e-0.0714*(G_us-0.22))

    q1000 = q*1e6
    q_cr_us = q1000 + 400*(1000-P_us)
    q_cr = q_cr_us*3.15459 # W/m^2
    return q_cr

def dnbr_finder(N):
    z_space, P, x_e, v_m, dP_fric, dP_grav, dP_acc = pressure_finder(N)
    dz = H/N
    q_1p = q_flux(z_space)

    q_cr_PWR = np.zeros(N+1)
    dnbr = np.full(N+1, np.nan) # this form avoids infinite behavior near z=0 (NaN pt instead of 0)
    Fs = np.zeros(N+1)
    q_cr_BWR = np.zeros(N+1)
    cpr = np.zeros(N+1)

    for i in range(N+1):
        q_cr_PWR[i] = w3_crit_heat_flux(P[i], x_e[i])
        q_cr_BWR[i] = bwr_critical_flux(P[i], x_e[i])

        if i != 0:
            C = 4.23e6*(1-x_e[i])**7.9/(G**1.72) # 1/m
            integral_term = q_1p[:(i+1)]*np.exp(-C*(z_space[i]-z_space[:(i+1)]))
            F_num = C * np.trapezoid(integral_term, z_space[:(i+1)], dx=dz) # trapezoidal rule chosen for integral approx P.S. why doesnt np.trapz() work anymore? 
            F_denom = q_1p[i]*(1-np.exp(-C*z_space[i]))
            Fs[i] = F_num/F_denom

            if reactor_type == 1:
                dnbr[i] = q_cr_PWR[i]/(Fs[i]*q_1p[i])
            elif reactor_type == 2:
                dnbr[i] = q_cr_BWR[i]/(Fs[i]*q_1p[i])

    return z_space, dnbr, q_cr_PWR, q_cr_BWR, q_1p, Fs, x_e

def dnbr_plotter(N):
    z_space, dnbr, q_cr_PWR, q_cr_BWR, q_1p, Fs, x_e = dnbr_finder(N)

    min_idx = np.argwhere(dnbr[1:] == np.min(dnbr[1:]))[0][0] + 1 # Avoiding the 0 at idx 0
    mdnbr = dnbr[min_idx]
    if debug_output:
        print(f'{reactor_name}: MDNBR = {mdnbr}') #BWR fails criteria, PWR passes criteria.

    # DNBR
    plt.figure()
    if reactor_type == 1:
        plt.plot(dnbr, z_space, color=reactor_color, label='DNBR')
        plt.axvline(1.3, color='black', ls='--', label='MDNBR limit 1.3')
    elif reactor_type == 2:
        plt.plot(dnbr, z_space, color=reactor_color, label='DNBR')
        plt.axvline(1.9, color='black', ls='--', label='MDNBR limit 1.9')
    plt.xlim(0,20)
    plt.xlabel('DNBR')
    plt.ylabel('$z$ (m)')
    plt.grid()
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-dnbr-vs-z'))
    plt.close()

def temperature_deliverable(N):
    z_space, T_m, T_s, T_co, T_ci, T_fo, T_cl, z_onb, z_sat = temperature_finder2(N)

    z_max_cl = z_space[np.argmax(T_cl)]
    print(f"z_max_cl = {z_max_cl}")
    z_values = [H/4, H/2, z_max_cl]
    z_names = ['z_quarter', 'z_half', 'z_max']
    r_f = d_fuel/2
    r_ci = r_f + t_gap
    r_co = d_rod/2
    r_fuel = np.linspace(0, r_f, len(z_space))
    r_gap = np.linspace(r_f, r_ci, len(z_space))
    r_clad = np.linspace(r_ci, r_co, len(z_space))
    r = np.hstack([r_fuel, r_gap, r_clad])

    i = 0
    for z in z_values:
        z_idx = np.argwhere(z_space > z)[0][0]
        qp = q_lin(z_space[z_idx])

        T_clad = T_co[z_idx] + qp/(2*np.pi*k_clad)*np.log(r_co/r_clad)
        T_gap = T_ci[z_idx] + qp/(2*np.pi*k_gap)*np.log(r_ci/r_gap)
        T_fuel = T_fo[z_idx] + qp/(4*np.pi*k_fuel)*(1-(r_fuel**2/r_f**2))
        temperature = np.hstack([T_fuel, T_gap, T_clad])

        plt.figure()
        plt.plot(r*1e3, temperature-273.15, color=reactor_color, label="Temperature")
        plt.axvline(r_f*1e3, color='gray', ls='--', label="Fuel-Gap Boundary")
        plt.axvline(r_ci*1e3, color="#474747", ls='--', label="Gap-Clad Boundary")
        plt.axvline(r_co*1e3, color='black', ls='--', label="Clad Surface")
        plt.xlabel('Radius (mm)')
        plt.ylabel('Temperature (°C)')
        plt.grid()
        plt.legend()
        plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-radial-temperature-{z_names[i]}.png'))
        plt.close()
        i+=1

def cpr_finder(N):
    h_out = enthalpy_finder(N)[-1][-1]
    G_star = 3375*(1-p0/P_c)**3
    if G <= G_star:
        a = (1+1.481e-4*(1-p0/P_c)**(-3)*G)**(-1)
    elif G > G_star:
        a = (1-p0/P_c)/(G/1000)**(1/3)
    b = 0.199*(P_c/p0 - 1)**(0.4)*G*d_h**(1.4)

    Q_cr = G*A_f*(H/(H+b)) * (a*h_fg(p0)+(h_f(p0)-h0))
    Q_sys = G*A_f*(h_out-h0)
    return Q_cr/Q_sys

def mesh_convergence():
    '''
    demonstrates mesh convergence, the parameter chosen to change with N was max centerline temperature
    '''
    N_values = [50, 100, 200, 400, 800, 1600]

    T_cl_max = []
    plt.figure()
    for N in N_values:
        z_space, T_m, T_s, T_co, T_ci, T_fo, T_cl, z_onb, z_sat = temperature_finder2(N)
        T_cl_max_i = np.max(T_cl)-273.15
        T_cl_max.append(T_cl_max_i)
        plt.scatter(N, T_cl_max_i, label=f'N={N}')
    plt.plot(N_values, T_cl_max, color=reactor_color, label="Trend", zorder=0)
    plt.xlabel("Number of Nodes $N$")
    plt.ylabel("Maximum Centerline Temperature (°C)")
    plt.grid()
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, f'{reactor_name}-mesh-convergence.png'))
    plt.close()

def refresh_properties():
    '''
    updating properties for sensitivty study when other params change
    '''
    global mdot, c_p, k, rho, h0, mu, v_f, v_g, mu_f, mu_g, rho_f, rho_g #accesses globally pre-defined vars
    mdot = G*A_f
    c_p = CP.PropsSI('C', 'P', p0, 'T', T_f0, 'Water') # J/kg-K
    k = CP.PropsSI('L', 'P', p0, 'T', T_f0, 'Water') # W/m-K
    rho = CP.PropsSI('D', 'P', p0, 'T', T_f0, 'Water') # kg/m^3
    h0 = CP.PropsSI('H', 'P', p0, 'T', T_f0, 'Water') # J/kg
    mu = CP.PropsSI('V', 'P', p0, 'T', T_f0, 'Water') # Pa-s
    v_f = 1/CP.PropsSI('D', 'P', p0, 'Q', 0, 'Water') # m^3/kg
    v_g = 1/CP.PropsSI('D', 'P', p0, 'Q', 1, 'Water') # m^3/kg
    mu_f = CP.PropsSI('V', 'P', p0, 'Q', 0, 'Water') # Pa-s
    mu_g = CP.PropsSI('V', 'P', p0, 'Q', 1, 'Water') # Pa-s
    rho_f = CP.PropsSI('D', 'P', p0, 'Q', 0, 'Water') # kg/m^3
    rho_g = CP.PropsSI('D', 'P', p0, 'Q', 1, 'Water') # kg/m^3

def sensitivity_study(N):
    global q0, G, T_f0, p0
    q0_local = q0
    G_local = G
    T_f0_local = T_f0
    p0_local = p0

    percent_difference = np.array([-30, -20, -10, 0, 10, 20, 30]) #-30% to 30%

    T_q0 = []
    T_G = []
    T_T_f0 = []
    T_p0 = []

    # q0
    for p in percent_difference:
        q0 = q0_local + q0_local*(p/100)
        refresh_properties()
        max_cl_T = np.max(temperature_finder2(N)[6])-273.15
        T_q0.append(max_cl_T)
    q0 = q0_local

    # G
    for p in percent_difference:
        G = G_local + G_local*(p/100)
        refresh_properties()
        max_cl_T = np.max(temperature_finder2(N)[6])-273.15
        T_G.append(max_cl_T)
    G = G_local

    # T_f0
    for p in percent_difference:
        T_f0 = T_f0_local + T_f0_local*(p/100)
        refresh_properties()
        max_cl_T = np.max(temperature_finder2(N)[6])-273.15
        T_T_f0.append(max_cl_T)
    T_f0 = T_f0_local

    # p0
    for p in percent_difference:
        p0 = p0_local + p0_local*(p/100)
        refresh_properties()
        max_cl_T = np.max(temperature_finder2(N)[6])-273.15
        T_p0.append(max_cl_T)
    p0 = p0_local

    refresh_properties() # Resets to original vars to avoid messing up functions called later

    T_q0 = np.array(T_q0)
    T_G = np.array(T_G)
    T_T_f0 = np.array(T_T_f0)
    T_p0 = np.array(T_p0)

    # 2x2 plot
    fig, ax = plt.subplots(2,2)
    ax[0,0].plot((q0 + q0*(percent_difference/100))/1e3, T_q0, color=reactor_color)
    ax[0,0].scatter((q0 + q0*(percent_difference/100))/1e3, T_q0, color=reactor_color)
    ax[0,0].set_xlabel("$q'_0$ (kW/m)")
    ax[0,0].set_ylabel("Max $T_{CL}$ (°C)")
    ax[0,0].set_title("$q'_0$ Sensitivity")
    ax[0,0].grid()

    ax[0,1].plot((G + G*(percent_difference/100)), T_G, color=reactor_color)
    ax[0,1].scatter((G + G*(percent_difference/100)), T_G, color=reactor_color)
    ax[0,1].set_xlabel("$G$ (kg/m$^2$-s)")
    ax[0,1].set_ylabel("Max $T_{CL}$ (°C)")
    ax[0,1].set_title("$G$ Sensitivity")
    ax[0,1].grid()

    ax[1,0].plot((T_f0 + T_f0*(percent_difference/100)), T_T_f0, color=reactor_color)
    ax[0,1].scatter((G + G*(percent_difference/100)), T_G, color=reactor_color)
    ax[1,0].set_xlabel("$T_{f,0}$ (°C)")
    ax[1,0].set_ylabel("Max $T_{CL}$ (°C)")
    ax[1,0].set_title("$T_{f,0}$ Sensitivity")
    ax[1,0].grid()

    ax[1,1].plot((p0 + p0*(percent_difference/100))/1e6, T_p0, color=reactor_color)
    ax[0,1].scatter((G + G*(percent_difference/100)), T_G, color=reactor_color)
    ax[1,1].set_xlabel("$P_0$ (MPa)")
    ax[1,1].set_ylabel("Max $T_{CL}$ (°C)")
    ax[1,1].set_title("$P_0$ Sensitivity")
    ax[1,1].grid()

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f'{reactor_name}-sensitivity.png'))
    plt.close(fig)
    
def main():
    N=1000
    plot_heat(N)
    pressure_plotter(N)
    temperature_plotter1(N)
    temperature_plotter2(N)
    dnbr_plotter(N)
    temperature_deliverable(N)
    mesh_convergence()
    sensitivity_study(N)

    if reactor_type == 2:
        two_phase_plotter(N)
        if debug_output:
            print(f'BWR CPR: {cpr_finder(N)}')

    print(f"Successfully ran {reactor_name} channel. Check the {FIG_DIR} folder in the directory where the python source file is located for figures.")

main()