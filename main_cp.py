import numpy as np
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP
import os

#reactor_type = int(input("Enter the type of reactor (1 for PWR, 2 for BWR): "))
reactor_type = 1 #REMOVE IN FINAL SUBMISSION

"""
PWR
"""
if reactor_type == 1:
    h = 4.1 # m
    d_rod = 0.94e-2 # m
    pitch = 1.25e-2 # m
    d_fuel = 0.81e-2 # m
    t_gap = 0.005e-2 # m
    k_gap = 0.25 # W/m-C
    k_fuel = 3.6 # W/m-C
    k_clad = 21.5 # W/m-C

    G = 3800 # kg/m^2-s
    q0 = 38000 # W/m
    p0 = 15e6 # Pa
    T_f0 = 277 # C

"""
BWR
"""
if reactor_type == 2:
    h = 4.0 # m
    d_rod = 1.228e-2 # m
    pitch = 1.621e-2 # m
    d_fuel = 1.041e-2 # m
    t_gap = 0.011e-2 # m
    k_gap = 0.25 # W/m-C
    k_fuel = 3.6 # W/m-C
    k_clad = 21.5 # W/m-C

    G = 2350 # kg/m^2-s
    q0 = 55000 # W/m
    p0 = 7.5e6 # Pa
    T_f0 = 272 # C

#initial constant properties
A_f = (pitch)**2-0.25*np.pi*d_rod**2
x0 = np.pi*d_rod
d_h = 4*A_f/x0
c_p = CP.PropsSI('C', 'P', p0, 'T', T_f0, 'Water') # J/kg-K
k = CP.PropsSI('L', 'P', p0, 'T', T_f0, 'Water') # W/m-K

# heat fluxes
def qp(z):
    return q0 * np.sin(np.pi*z/h)

def qpp(z):
    return qp(z)/x0

# non-constant sat properties
def h_f(P):
    pass