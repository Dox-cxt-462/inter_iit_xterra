import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import gait_model as g
from multiprocessing import Pool

g.LAMBDA = 1.0
g.MARGIN = 1.3


def job(a):
    D, f, fixed = a
    r = g.solve(D, f, d=0.34, xcF=-0.04, xcR=-0.10) if fixed else g.solve(D, f)
    if r is None:
        return (D, f, fixed, None)
    v, d, xf, bf, xr, br = r
    kf = ("G", "dq1", "dq2", "tau2", "Nbar", "Tst", "v0", "s")
    kr = ("G", "dq1", "dq2", "tau2", "q2", "q1", "s")
    return (D, f, fixed, (v, d, xf, bf[0], {k: float(bf[1][k]) for k in kf},
                          xr, br[0], {k: float(br[1][k]) for k in kr}))


if __name__ == "__main__":
    jobs = []
    for D in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        jobs.append((D, 3.8, True))
        for f in [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]:
            jobs.append((D, f, False))
    with Pool(int(sys.argv[2])) as p:
        res = p.map(job, jobs, chunksize=1)
    json.dump(res, open(sys.argv[1], "w"))
    print("done", len(res))
