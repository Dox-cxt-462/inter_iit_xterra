"""Marginal reward per second per m/s of steady forward speed, from the exact term
formulas in mdp/rewards.py with the curriculum's values at cap 9.5 (stdk 0.45)."""
import numpy as np
CAP=9.5; STDK=0.45; FLOOR=3.1
def terms(v,c):
    e=c-v
    sx=np.clip(STDK*abs(c),0.1,0.4*CAP)          # track_lin_vel_x std_max = 0.4*cap
    sa=np.clip(STDK*abs(c),0.1,0.27*CAP)         # track_avg_lin_vel_xy std_max = 0.27*cap
    return {
     "directional_progress": 1.0*min(v,CAP),
     "speed_surplus": 1.0*max(0,min(v-FLOOR,c-FLOOR))/2.0,
     "speed_bonus": 0.45*(max(0,min(v,c)-FLOOR)/2.0)**2,
     "track_lin_vel_x": 1.0*np.exp(-e*e/sx**2),
     "track_lin_vel_x_lin": 0.3*np.clip(1-abs(e)/max(5,CAP-2),0,1),
     "track_avg_lin_vel_xy": 0.5*np.exp(-e*e/sa**2),
    }
def marginal(v,T,acs,dv=1.0):
    h=1e-3
    if acs:
        f=lambda vv: terms(vv, min(T, vv+dv))
    else:
        f=lambda vv: terms(vv, T)
    a,b=f(v-h),f(v+h)
    return {k:(b[k]-a[k])/(2*h) for k in a}
for v in [5.0,6.2,7.0,8.0]:
    for T in [9.0,9.5]:
        m0=marginal(v,T,False); m1=marginal(v,T,True,1.0); m2=marginal(v,T,True,min(2.7,max(1,0.47*v)))
        print(f"v={v} target={T}: no-ACS {sum(m0.values()):.2f}  ACS dv=1 {sum(m1.values()):.2f}  ACS dv=0.47v {sum(m2.values()):.2f}   | no-ACS parts "+" ".join(f"{k[:12]}={x:.2f}" for k,x in m0.items()))
# income gained by moving 6.2 -> v_new (target 9.5, no ACS), per second
for vn in [6.5,7.0,7.5,8.0]:
    a=sum(terms(6.2,9.5).values()); b=sum(terms(vn,9.5).values())
    print(f"speed income 6.2 -> {vn}: +{b-a:.2f} /s   (total {a:.2f} -> {b:.2f})")
# ACS acceleration-gradient factor 2e/s^2 exp(-e^2/s^2) for dv choices
print("ACS accel-gradient factor (per unit a*dt):")
for v in [2,4,6,8]:
    row=[]
    for dv in [1.0,1.5,2.0,2.7, min(2.7,max(1,0.47*v))]:
        s=np.clip(STDK*(v+dv),0.1,0.4*CAP); row.append(f"dv={dv:.2f}:{2*dv/s**2*np.exp(-dv*dv/s**2):.3f}")
    print(f"  v={v}: "+"  ".join(row))
# fall-price break-even
inc=11.4; horizon=1/(1-0.99)*0.02
for name,price in [("by command 9.5",6*(1+4*1.0)),("by reached v+1 at 6.2",6*(1+4*np.clip((7.2-3.3)/(9.5-3.3),0,1)))]:
    lost=price+inc*horizon
    print(f"fall price {name}: {price:.1f} + lost value {inc*horizon:.1f} = {lost:.1f}; break-even extra fall rate for +1 m/s gait = {2.6/lost:.3f}/s (1 fall per {lost/2.6:.0f} s)")
