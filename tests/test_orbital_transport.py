import sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from sidm.occupation.occupation import *

EPS=-1/(2*.7); J=np.sqrt(.7*(1-.9**2)); T=period(EPS)

def test_gain_amplitude_and_speed_independence():
    for v in [0.,.8,2.97]:
        assert abs(reverse_gain_numeric(v,h=9.,order=384)*np.pi**2-1)<1e-9

def test_density_of_states_from_radial_measure():
    for e in [.1,.6,.98]:
        j=np.sqrt(.7*(1-e*e))
        numeric=16*np.pi**2*j*radial_time_numeric(EPS,j)
        assert abs(numeric/density_of_states(EPS,j)-1)<1e-10

def test_source_boundaries_and_circular_orbits():
    assert duty(-1/(2*.3),np.sqrt(.3*(1-.3**2)))==1
    assert duty(-1/(2*2.),np.sqrt(2*(1-.2**2)))==0
    assert duty(-1/(2*.05),np.sqrt(.05))==0
    assert duty(-1/(2*.5),np.sqrt(.5))==1
    assert 0<duty(EPS,J)<1

def test_characteristic_solution_satisfies_transport():
    for th in [.2,1.,2.4,4.]:
        t=.237*T;dt=1e-6*T;dtheta=1e-6
        ft=(finite_f(th,t+dt,EPS,J)-finite_f(th,t-dt,EPS,J))/(2*dt)
        fx=(finite_f(th+dtheta,t,EPS,J)-finite_f(th-dtheta,t,EPS,J))/(2*dtheta)
        r=float(radius_at_phase(np.array(th),EPS,J))
        assert abs(ft+TWOPI/T*fx-float(.1<=r<=1))<1e-7

def test_finite_time_empty_phase_and_integer_period():
    assert abs(finite_f(np.pi,.01*T,EPS,J))<1e-14
    theta=np.linspace(0,TWOPI,101)
    for n in [1,10,100]:
        assert np.max(abs(finite_f(theta,n*T,EPS,J)/(n*T)-duty(EPS,J)))<1e-13

def test_phase_mean_without_mixing():
    th0,th1=source_angles(EPS,J)
    for tau in [.1,.37,1.37]:
        t=tau*T
        base=np.array([th0,th1,TWOPI-th1,TWOPI-th0],float)
        points=np.unique(np.mod(np.r_[base,base+TWOPI*tau],TWOPI))
        avg=quad(lambda th:finite_f(th,t,EPS,J)/t,0,TWOPI,points=points,epsabs=1e-11)[0]/TWOPI
        assert abs(avg-duty(EPS,J))<1e-11

def test_oscillation_bound():
    D=float(duty(EPS,J));th=np.linspace(0,TWOPI,321)
    for tau in np.linspace(.03,3.7,67):
        dev=abs(finite_f(th,tau*T,EPS,J)-tau*T*D)
        assert max(dev)<=T*D*(1-D)+1e-13

def test_weak_binding_finite_limit():
    j=.5;E=1e-7
    limit=16*np.pi**2*j*parabolic_time(j)
    assert abs(source_spectrum(-E,j)/limit-1)<2e-6
