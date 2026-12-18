import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); import gait_model as g
from multiprocessing import Pool
g.LAMBDA=1.0; g.MARGIN=1.3
BIAS=6.21-(3.0+2.67)
cases=[
 ("0 param6 gait (calibration)",                 0.15,3.8,0.34,-0.04,-0.10),
 ("1 rear window -> -0.05",                     0.15,3.8,0.34,-0.04,-0.05),
 ("2 rear window -> 0 (under hip)",             0.15,3.8,0.34,-0.04, 0.00),
 ("3 + front window -> 0",                      0.15,3.8,0.34, 0.00, 0.00),
 ("4 + ride height 0.45 m",                     0.15,3.8,0.36, 0.00, 0.00),
 ("5 + ride height 0.466 m",                    0.15,3.8,0.38, 0.00, 0.00),
 ("6 case 4 + duty 0.20",                       0.20,3.8,0.36, 0.00, 0.00),
 ("7 case 4 + stride 4.5 Hz",                   0.15,4.5,0.36, 0.00, 0.00),
 ("8 case 6 + stride 4.5 Hz",                   0.20,4.5,0.36, 0.00, 0.00),
 ("9 param6 window + duty 0.20",                0.20,3.8,0.34,-0.04,-0.10),
]
def job(c):
    name,D,f,d,xf,xr=c
    r=g.solve(D,f,d=d,xcF=xf,xcR=xr)
    if r is None: return (name,None)
    v,dd,xf,bf,xr,br=r
    return (name,(v,bf[0],bf[1]["G"],bf[1]["dq1"],br[0],br[1]["G"],br[1]["dq1"],br[1]["dq2"],br[1]["tau2"],D,f,d))
with Pool(10) as p:
    for name,r in p.map(job,cases):
        if r is None: print(f"{name:34s} infeasible"); continue
        v,sf,Gf,t1f,sr,Gr,t1r,c2r,tau2r,D,f,d=r
        print(f"{name:34s} D={D:.2f} f={f} h={d+0.086:.3f}: v_model {v:.2f}  v_cal {v+BIAS:.2f}  | front G {Gf:.2f} thigh {t1f:.1f} rad/s ({t1f/19.03*100:.0f}%) | rear G {Gr:.2f} thigh {t1r:.1f} ({t1r/19.03*100:.0f}%) calf {c2r:+.1f} tau2 {tau2r:.0f}")
