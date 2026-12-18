import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); from swing_model import *
# param6 measured swings (evaluator): (leg, T_meas, dq1 net, w_LO, w_TD, knee fold min, q2 at LO/TD approx)
meas=[("FL",0.213,-0.57,3.6,6.3,-2.11,-1.55),("FR",0.230,-0.44,4.2,6.9,-2.09,-1.45),
      ("RL",0.243,-0.26,2.9,4.0,-1.77,-1.40),("RR",0.237,-0.19,1.5,1.7,-1.79,-1.38)]
Iq2=lambda q2: float(np.interp(q2,[-2.6,-2.2,-1.8,-1.45,-1.0],[0.0639,0.0919,0.1300,0.1669,0.2116]))
for leg,T,dq,w0,w1,fold,q2s in meas:
    Iavg=Iq2((fold+q2s)/2)
    tt=t_opt(Iavg,dq,w0,w1,40.,19.0315)
    A=q2s-fold; tc=fold_time(A)
    print(f"{leg}: measured swing {T*1e3:.0f} ms | thigh time-optimal {tt*1e3 if tt else float('nan'):.0f} ms (eta_thigh {tt/T if tt else 0:.2f}) | knee fold {A:.2f} rad out+back time-optimal {tc*1e3:.0f} ms (eta_knee {tc/T:.2f})")
