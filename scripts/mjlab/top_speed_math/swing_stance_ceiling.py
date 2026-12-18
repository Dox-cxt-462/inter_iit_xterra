import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); from swing_model import *
from multiprocessing import Pool
RHO_R=0.446; RIM=3.0; Q2S=-1.30          # centred stance at h~0.446: hip-axle 0.36 m, knee ~-1.30
Iq2=lambda q2: float(np.interp(q2,[-2.6,-2.2,-1.8,-1.45,-1.0],[0.0639,0.0919,0.1300,0.1669,0.2116]))
LO,TD=0.45,0.77                            # thigh rate at liftoff / touchdown as fraction of stance mean (param6 front, measured)
WBAR_MAX=13.0                              # stance thigh DC limit with ~7-10 N.m of torque (stance model)
STROKE_MAX=0.20                            # same-side wheel gap
def feasible(wbar,f,D,A,eta):
    Tst=D/f; Tsw=(1-D)/f; dq=wbar*Tst
    if 0.36*dq>STROKE_MAX or wbar>WBAR_MAX: return False
    tth=t_opt(Iq2(Q2S-A/2), -dq, LO*wbar, TD*wbar, 40., 19.0315)
    tkn=fold_time(A)
    return tth is not None and tkn is not None and max(tth,tkn)<=eta*Tsw
def best_for(args):
    f,D,A,eta=args
    lo,hi=0.0,WBAR_MAX
    if not feasible(0.5,f,D,A,eta): return (f,D,A,eta,None)
    for _ in range(14):
        mid=(lo+hi)/2
        if feasible(mid,f,D,A,eta): lo=mid
        else: hi=mid
    return (f,D,A,eta,lo)
if __name__=="__main__":
    jobs=[(f,D,A,eta) for eta in (0.65,0.8) for f in (3.0,3.5,3.8,4.2,4.6,5.0,5.5) for D in (0.12,0.15,0.20,0.25) for A in (0.25,0.4,0.6,0.8,1.0)]
    with Pool(18) as p: res=p.map(best_for,jobs)
    import json; json.dump(res,open("ceiling.json","w")) if len(sys.argv)<2 else json.dump(res,open(sys.argv[1],"w"))
    for eta in (0.65,0.8):
        r=[x for x in res if x[3]==eta and x[4]]
        r.sort(key=lambda x:-x[4])
        print(f"--- swing efficiency eta={eta}: top gaits")
        for f,D,A,_,w in r[:6]:
            print(f"  f={f} Hz D={D} knee fold={A} rad: stance thigh {w:.1f} rad/s ({w/19.03*100:.0f}%), stroke {0.36*w*D/f:.3f} m -> v = {RIM+RHO_R*w:.2f} m/s")
        for f in (3.8,4.6):
            rr=[x for x in r if x[0]==f]
            if rr: x=max(rr,key=lambda x:x[4]); print(f"  best at f={f}: D={x[1]} fold={x[2]} -> v={RIM+RHO_R*x[4]:.2f}")
        # effect of fold depth at the best f,D
        f0,D0=r[0][0],r[0][1]
        print("  fold sweep at best f,D: "+", ".join(f"A={x[2]}: {RIM+RHO_R*x[4]:.2f}" for x in sorted([x for x in res if x[3]==eta and x[0]==f0 and x[1]==D0 and x[4]],key=lambda x:x[2])))
