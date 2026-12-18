"""Time-optimal 1-DOF joint moves under the DC torque-speed curve (bang-bang, one switch).
Motoring (tau*w>0): |tau| <= sat*(1-|w|/wnl); braking: |tau| <= sat."""
import numpy as np
def tau_cap(u_sign, w, sat, wnl):
    if u_sign*w > 0: return sat*max(0.0, 1-abs(w)/wnl)
    return sat
def shoot(I, w0, ts, s1, w1, sat, wnl, dt=2e-4, tmax=1.0):
    """phase 1: torque sign s1 for ts; phase 2: sign -s1 until w reaches w1. Returns (T, displacement) or None."""
    q=0.0; w=w0; t=0.0
    while t<ts:
        a=s1*tau_cap(s1,w,sat,wnl)/I; w+=a*dt; q+=w*dt; t+=dt
    s2=-s1; prev=w
    while t<tmax:
        if (w-w1)*(prev-w1)<=0 and t>ts+dt: return t,q
        prev=w; a=s2*tau_cap(s2,w,sat,wnl)/I
        if a==0: return None
        w+=a*dt; q+=w*dt; t+=dt
        if s2>0 and w>=w1: return t,q
        if s2<0 and w<=w1: return t,q
    return None
def t_opt(I, dq, w0, w1, sat, wnl):
    """min time to move dq (signed) starting at w0 and ending at w1."""
    best=None
    for s1 in (+1,-1):
        lo,hi=0.0,0.6
        def disp(ts):
            r=shoot(I,w0,ts,s1,w1,sat,wnl); return r
        # scan then bisect on displacement
        ts_grid=np.linspace(0,0.6,121); vals=[]
        for ts in ts_grid:
            r=disp(ts); vals.append(r)
        for i in range(len(ts_grid)-1):
            a,b=vals[i],vals[i+1]
            if a is None or b is None: continue
            if (a[1]-dq)*(b[1]-dq)<=0:
                l,h=ts_grid[i],ts_grid[i+1]
                for _ in range(30):
                    mid=(l+h)/2; rm=disp(mid)
                    if rm is None: break
                    if (a[1]-dq)*(rm[1]-dq)<=0: h=mid
                    else: l,a=mid,rm
                r=disp((l+h)/2)
                if r and (best is None or r[0]<best): best=r[0]
                break
    return best
def fold_time(A, sat=80., wnl=9.51575, I=0.0577*1.6):
    """calf out-and-back fold of amplitude A [rad], rest-to-rest twice (out, back)."""
    t=t_opt(I, A, 0.0, 0.0, sat, wnl)
    return None if t is None else 2*t
