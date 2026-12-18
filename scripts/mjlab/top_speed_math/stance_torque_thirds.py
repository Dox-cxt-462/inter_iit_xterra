#!/usr/bin/env python3
"""Thigh / calf / wheel torque by third of stance, from a sim2sim --analyze dir.

    python scripts/mjlab/top_speed_math/stance_torque_thirds.py <analyze_dir>

Changelog 25: a negative thigh torque in the LATE third while the wheel is
still loaded is the leg braking the body before liftoff.
"""
import sys
import numpy as np
d=sys.argv[1]
def load(p):
    h=open(p).readline().strip().split(","); a=np.loadtxt(p,delimiter=",",skiprows=1); return {k:a[:,i] for i,k in enumerate(h)}
c=load(d+"/timeseries_sim.csv"); t=c["t"]; m=t>3
print("leg | phase  | thigh tau_app / tau_max / tau_des |  calf app/max | wheel app/max  | ct(N) mean | cn mean")
for leg in ["FL","FR","RL","RR"]:
    cn=c[f"cn_{leg}_wheel_collision"]; st=(cn>30)&m
    e=np.diff(np.concatenate([[0],st.astype(int),[0]])); a=np.nonzero(e==1)[0]; b=np.nonzero(e==-1)[0]
    parts={"early":[], "mid":[], "late":[]}
    for i,j in zip(a,b):
        if j-i<9: continue
        n=j-i; k=n//3
        parts["early"].append(np.arange(i,i+k)); parts["mid"].append(np.arange(i+k,j-k)); parts["late"].append(np.arange(j-k,j))
    for ph,idx in parts.items():
        idx=np.concatenate(idx)
        g=lambda s: c[s][idx].mean()
        print(f"{leg} | {ph:5s} | {g(f'tau_app_{leg}_thigh_joint'):+6.1f} / {g(f'tau_max_{leg}_thigh_joint'):5.1f} / {g(f'tau_des_{leg}_thigh_joint'):+6.1f} | {g(f'tau_app_{leg}_calf_joint'):+6.1f}/{g(f'tau_max_{leg}_calf_joint'):5.1f} | {g(f'tau_app_{leg}_wheel_joint'):+5.2f}/{g(f'tau_max_{leg}_wheel_joint'):5.2f} | {g(f'ct_{leg}_wheel_collision'):+7.1f} | {g(f'cn_{leg}_wheel_collision'):6.0f}  dq_th {g(f'dq_{leg}_thigh_joint'):+5.1f} w {g(f'dq_{leg}_wheel_joint'):5.1f}")
