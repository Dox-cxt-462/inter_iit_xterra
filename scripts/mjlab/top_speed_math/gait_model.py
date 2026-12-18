"""Semi-empirical top-speed model of the DHAV-1W flying trot (planar, per leg pair).
v = r*w_wheel + G,  G = mean_stance[ s + r*(dq1+dq2) ]   (exact rolling kinematics)
Stance: axle moves backward rel. hip at s, vertical rel. velocity follows the body bob.
Loads: N(t) = pi/2 * Nbar * sin(pi t/T), Nbar = m g beta / (2 D)    (impulse balance, trot)
Torques: tau2 = c2 * N * (-Jz2), tau1 = tau1_0 + c1 * N * |Jz1|    (c's fitted to evaluator logs)
Limits: DC curves (motoring) tau <= sat*(1-|w|/wnl); swing min-jerk peak 1.875*dq/T <= 0.95 wnl;
        joint ranges; fore-aft wheel gap >= 0.25 m (same side, front vs rear wheel).
"""
import numpy as np, itertools, sys
L1,L2,R=0.25,0.2209,0.086; M=22.914; G0=9.81; HIP=0.2235
WNL1,SAT1,WNL2,SAT2=19.0315,40.,9.51575,80.
C2={"F":0.65,"R":0.80}; BETA={"F":0.47,"R":0.53}; C1=0.15; TAU1_0=7.0
RIM=3.0          # r*w_wheel in stance, measured 2.9-3.1 (wheel on its curve, ~35 N thrust)
LAMBDA=1.0      # load shape: 0 = flat, 1 = half-sine
MARGIN=1.0      # multiplier on DC-curve torque (on-curve yielding tolerance)
CLEAR=0.20       # calf fold [rad] each way in swing for wheel clearance
def ik(x,z):
    D2=x*x+z*z; c=(D2-L1*L1-L2*L2)/(2*L1*L2)
    if abs(c)>1: return None
    q2=-np.arccos(c)                     # knee flexed (q2<0)
    # x=-L1 s1 - L2 s12, z=-L1 c1 - L2 c12
    k1=L1+L2*np.cos(q2); k2=L2*np.sin(q2)
    q1=np.arctan2(-x,-z)-np.arctan2(k2,k1)
    return q1,q2
def jac(q1,q2):
    q12=q1+q2
    return np.array([[-L1*np.cos(q1)-L2*np.cos(q12),-L2*np.cos(q12)],[L1*np.sin(q1)+L2*np.sin(q12),L2*np.sin(q12)]])
def dc_ok(tau,w,sat,wnl,margin=1.0):
    if tau*w>0: return abs(tau)<=margin*sat*max(0.0,1-abs(w)/wnl)
    return abs(tau)<=sat
WHY=[]
def leg(end,d,xc,Delta,D,f,detail=False):
    Tst=D/f; Tsw=(1-D)/f; s=Delta/Tst
    Tfl=max(0.0,(0.5-D)/f); v0=G0*Tfl/2
    Nbar=M*G0*BETA[end]/(2*D)
    Gs=[]; out=[]
    poses=[]
    for u in np.linspace(0.02,0.98,13):
        x=xc+Delta*(0.5-u); z=-d+(v0*Tst/np.pi)*np.sin(np.pi*u)
        p=ik(x,z)
        if p is None: WHY.append('reach'); return None
        q1,q2=p
        if not(-2.75<=q2<=-0.90 and -1.6<=q1<=2.5): WHY.append('joint range'); return None
        Jm=jac(q1,q2)
        try: dq=np.linalg.solve(Jm,[-s, v0*np.cos(np.pi*u)])
        except np.linalg.LinAlgError: return None
        N=Nbar*((1-LAMBDA)+LAMBDA*np.pi/2*np.sin(np.pi*u))
        tau2=C2[end]*N*(-Jm[1,1]); tau1=np.sign(dq[0])*TAU1_0+C1*N*abs(Jm[1,0])*np.sign(dq[0])
        if not dc_ok(tau2,dq[1],SAT2,WNL2,MARGIN): WHY.append(f'calf DC u={u:.2f} tau={tau2:.0f} w={dq[1]:.1f}'); return None
        if not dc_ok(tau1,dq[0],SAT1,WNL1,MARGIN): WHY.append(f'thigh DC u={u:.2f} tau={tau1:.0f} w={dq[0]:.1f}'); return None
        Gs.append(s+R*(dq[0]+dq[1])); poses.append((q1,q2)); out.append((u,q1,q2,dq[0],dq[1],tau1,tau2,N))
    (a1,a2),(b1,b2)=poses[0],poses[-1]
    if 1.875*abs(a1-b1)/Tsw>0.95*WNL1: WHY.append('thigh swing'); return None
    if 1.875*(abs(a2-b2)/2+CLEAR)/(Tsw/2)>0.95*WNL2: WHY.append('calf swing'); return None
    r=dict(G=float(np.mean(Gs)),s=s,Tst=Tst,v0=v0,Nbar=Nbar,dq1=np.mean([o[3] for o in out]),dq2=np.mean([o[4] for o in out]),
           tau2=np.mean([o[6] for o in out]),q2=np.mean([o[2] for o in out]),q1=np.mean([o[1] for o in out]))
    if detail: r["trace"]=out
    return r
def best_stroke(end,d,xc,D,f):
    best=None
    for Delta in np.arange(0.02,0.40,0.005):
        r=leg(end,d,xc,Delta,D,f)
        if r is not None and (best is None or r["G"]>best[1]["G"]): best=(Delta,r)
    return best
def solve(D,f,d=None,xcF=None,xcR=None):
    ds=[d] if d else np.arange(0.28,0.425,0.01)
    xs=np.arange(-0.16,0.121,0.02)
    best=None
    for dd in ds:
        F=[(x,best_stroke("F",dd,x,D,f)) for x in ([xcF] if xcF is not None else xs)]
        Rr=[(x,best_stroke("R",dd,x,D,f)) for x in ([xcR] if xcR is not None else xs)]
        for (xf,bf),(xr,br) in itertools.product(F,Rr):
            if bf is None or br is None: continue
            # fore-aft gap between same-side wheels, Delta limited jointly
            if 2*HIP+(xf-bf[0]/2)-(xr+br[0]/2)<0.25: continue
            v=RIM+min(bf[1]["G"],br[1]["G"])
            if best is None or v>best[0]: best=(v,dd,xf,bf,xr,br)
    return best
def show(tag,b,D,f):
    if b is None: print(f"{tag:34s} D={D:.2f} f={f:.1f}: infeasible"); return
    v,d,xf,bf,xr,br=b
    print(f"{tag:34s} D={D:.2f} f={f:.1f}Hz -> v={v:.2f} | h={d+R:.3f} | F: xc={xf:+.2f} stroke={bf[0]:.3f} G={bf[1]['G']:.2f} dq1={bf[1]['dq1']:.1f} dq2={bf[1]['dq2']:+.1f} tau2={bf[1]['tau2']:.0f} N={bf[1]['Nbar']:.0f}"
          f" | R: xc={xr:+.2f} stroke={br[0]:.3f} G={br[1]['G']:.2f} dq1={br[1]['dq1']:.1f} dq2={br[1]['dq2']:+.1f} tau2={br[1]['tau2']:.0f} q2={br[1]['q2']:.2f} | Tst={bf[1]['Tst']*1e3:.0f}ms bob v0={bf[1]['v0']:.2f}")
if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else "all"
    if mode in("calib","all"):
        # param6 measured: h 0.434 (d .348), rear window x -0.04..-0.157 (xc -0.10), front -0.02..-0.08 (xc -0.05), D .15, f 3.8
        show("CALIB p6 pose (xc,d fixed)",solve(0.15,3.8,d=0.34,xcF=-0.04,xcR=-0.10),0.15,3.8)
        show("p6 duty/freq, free pose",solve(0.15,3.8),0.15,3.8)
    if mode in("duty","all"):
        for D in [0.15,0.2,0.25,0.3,0.35,0.4,0.5]:
            bb=None
            for f in [3.0,3.5,4.0,4.5,5.0,6.0]:
                b=solve(D,f)
                if b and (bb is None or b[0]>bb[0][0]): bb=(b,f)
            if bb: show("free pose, best f",bb[0],D,bb[1])
            show("p6 pose fixed (only duty changes)",solve(D,3.8,d=0.34,xcF=-0.04,xcR=-0.10),D,3.8)
