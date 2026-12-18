#!/usr/bin/env python3
"""Stance-window placement vs leg speed, per stance, from sim2sim --analyze dirs.

    python scripts/mjlab/top_speed_math/stance_placement_check.py <analyze_dir> [...]
"""
import sys, glob, numpy as np
L1,L2,R=0.25,0.2209,0.086
def load(p):
    with open(p) as f: h=f.readline().strip().split(",")
    a=np.loadtxt(p,delimiter=",",skiprows=1); return {k:a[:,i] for i,k in enumerate(h)}
rows=[]
for d in sys.argv[1:]:
    c=load(d+"/timeseries_sim.csv"); t=c["t"]
    for leg in ["RL","RR","FL","FR"]:
        cn=c[f"cn_{leg}_wheel_collision"]; st=((cn>30)&(t>3)).astype(int)
        e=np.diff(np.concatenate([[0],st,[0]])); a=np.nonzero(e==1)[0]; b=np.nonzero(e==-1)[0]
        q1=c[f"q_{leg}_thigh_joint"]; q2=c[f"q_{leg}_calf_joint"]; d1=c[f"dq_{leg}_thigh_joint"]; d2=c[f"dq_{leg}_calf_joint"]
        x=-L1*np.sin(q1)-L2*np.sin(q1+q2); z=-L1*np.cos(q1)-L2*np.cos(q1+q2)
        xd=-(L1*np.cos(q1)+L2*np.cos(q1+q2))*d1-L2*np.cos(q1+q2)*d2
        oc=(c[f"tau_app_{leg}_calf_joint"]>=c[f"tau_max_{leg}_calf_joint"]-0.05)
        for i,j in zip(a,b):
            if j-i<10: continue
            sl=slice(i,j)
            rows.append((leg[0],x[sl].mean(),-xd[sl].mean()+R*(d1[sl]+d2[sl]).mean(),d1[sl].mean(),oc[sl].mean(),-z[sl].mean(),cn[sl].mean()))
r=np.array([x[1:] for x in rows],float); end=np.array([x[0] for x in rows])
for E in ["R","F"]:
    m=end==E; X=r[m]
    print(f"{E}: {m.sum()} stances | corr(x_center, leg speed G) = {np.corrcoef(X[:,0],X[:,1])[0,1]:+.2f} | corr(x_center, thigh rate) = {np.corrcoef(X[:,0],X[:,2])[0,1]:+.2f} | corr(x_center, calf on-curve) = {np.corrcoef(X[:,0],X[:,3])[0,1]:+.2f} | corr(depth, G) = {np.corrcoef(X[:,4],X[:,1])[0,1]:+.2f}")
    q=np.quantile(X[:,0],[0,1/3,2/3,1])
    for k in range(3):
        mm=(X[:,0]>=q[k])&(X[:,0]<=q[k+1])
        print(f"   x_center in [{q[k]:+.3f},{q[k+1]:+.3f}]: G {X[mm,1].mean():.2f} m/s, thigh {X[mm,2].mean():.1f} rad/s, calf on-curve {X[mm,3].mean()*100:.0f}%, load {X[mm,5].mean():.0f} N  (n={mm.sum()})")
    # slope
    A=np.vstack([X[:,0],np.ones(len(X))]).T; sl=np.linalg.lstsq(A,X[:,1],rcond=None)[0][0]
    print(f"   regression: dG/dx_center = {sl:+.1f} m/s per m  (= {sl*0.05:+.2f} m/s per 5 cm forward)")
