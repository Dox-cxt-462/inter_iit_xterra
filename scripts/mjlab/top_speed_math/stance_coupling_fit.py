#!/usr/bin/env python3
"""Per-leg knee torque gain c2, thigh-calf coupling kappa = -Jz1/Jz2 and levers in stance.

    python scripts/mjlab/top_speed_math/stance_coupling_fit.py <analyze_dir> [...]
"""
import sys, numpy as np
L1,L2,R=0.25,0.2209,0.086
def load(p):
    with open(p) as f: h=f.readline().strip().split(",")
    a=np.loadtxt(p,delimiter=",",skiprows=1); return {k:a[:,i] for i,k in enumerate(h)}
def J(q1,q2):
    q12=q1+q2
    return np.array([[-L1*np.cos(q1)-L2*np.cos(q12), -L2*np.cos(q12)],[L1*np.sin(q1)+L2*np.sin(q12), L2*np.sin(q12)]])
for run in sys.argv[1:]:
    c=load(run+"/timeseries_sim.csv"); t=c["t"]
    for leg in ["FL","FR","RL","RR"]:
        cn=c[f"cn_{leg}_wheel_collision"]; st=(cn>30)&(t>3)
        q1=c[f"q_{leg}_thigh_joint"][st]; q2=c[f"q_{leg}_calf_joint"][st]; d1=c[f"dq_{leg}_thigh_joint"][st]; d2=c[f"dq_{leg}_calf_joint"][st]
        N=cn[st]; t2=c[f"tau_app_{leg}_calf_joint"][st]; t1=c[f"tau_app_{leg}_thigh_joint"][st]
        Jz1=L1*np.sin(q1)+L2*np.sin(q1+q2); Jz2=L2*np.sin(q1+q2)
        kappa=-Jz1/Jz2  # calf rate per thigh rate needed for zdot=0
        zdot=Jz1*d1+Jz2*d2
        tmax=c[f"tau_max_{leg}_calf_joint"][st]
        print(f"{run.split('/')[-1]} {leg}: c2={np.sum(t2*(-Jz2*N))/np.sum((-Jz2*N)**2):.2f}  kappa={kappa.mean():.2f} (meas dq2/dq1 {d2.mean()/d1.mean():.2f})  mean zdot_rel {zdot.mean():+.2f} m/s  calf lever {(-Jz2).mean()*100:.1f}cm  thigh-z-lever {Jz1.mean()*100:.1f}cm  tau2 {t2.mean():.1f}/tau2max {tmax.mean():.1f}")
