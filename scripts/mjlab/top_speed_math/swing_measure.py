import sys, numpy as np
def load(p):
    with open(p) as f: h=f.readline().strip().split(",")
    a=np.loadtxt(p,delimiter=",",skiprows=1); return {k:a[:,i] for i,k in enumerate(h)}
for run in sys.argv[1:]:
    c=load(run+"/timeseries_sim.csv"); t=c["t"]; dt=np.median(np.diff(t))
    print("=====",run.split("/")[-1])
    for leg in ["FL","FR","RL","RR"]:
        cn=c[f"cn_{leg}_wheel_collision"]; st=(cn>30).astype(int)
        e=np.diff(np.concatenate([[0],st,[0]])); on=np.nonzero(e==1)[0]; off=np.nonzero(e==-1)[0]
        q1=c[f"q_{leg}_thigh_joint"]; d1=c[f"dq_{leg}_thigh_joint"]; q2=c[f"q_{leg}_calf_joint"]; d2=c[f"dq_{leg}_calf_joint"]
        tau=c[f"tau_app_{leg}_thigh_joint"]; oc=(tau>=c[f"tau_max_{leg}_thigh_joint"]-0.05)|(tau<=c[f"tau_min_{leg}_thigh_joint"]+0.05)
        tc=c[f"tau_app_{leg}_calf_joint"]; occ=(tc>=c[f"tau_max_{leg}_calf_joint"]-0.05)|(tc<=c[f"tau_min_{leg}_calf_joint"]+0.05)
        rows=[]
        for lo in off:                       # liftoff index
            nxt=on[on>lo]
            if len(nxt)==0 or t[lo]<3: continue
            td=nxt[0]
            if (td-lo)*dt<0.06: continue      # contact chatter, not a real swing
            sl=slice(lo,td)
            rows.append(((td-lo)*dt, q1[lo], q1[td], d1[lo], d1[td], q2[sl].min(), np.abs(tau[sl]).max(), oc[sl].mean(), occ[sl].mean(), np.abs(d2[sl]).max()))
        r=np.array(rows)
        if len(r)==0: continue
        print(f"{leg}: n={len(r)} T_swing={r[:,0].mean()*1e3:.0f}ms  thigh LO {r[:,1].mean():+.2f} rad @ {r[:,3].mean():+.1f} rad/s -> TD {r[:,2].mean():+.2f} @ {r[:,4].mean():+.1f} | net dq1 {np.mean(r[:,2]-r[:,1]):+.2f} rad | knee fold min {r[:,5].mean():.2f} | peak |tau_thigh| {r[:,6].mean():.0f} Nm | thigh on DC curve {r[:,7].mean()*100:.0f}% of swing | calf on curve {r[:,8].mean()*100:.0f}% | peak |dq_calf| {r[:,9].mean():.1f}")
