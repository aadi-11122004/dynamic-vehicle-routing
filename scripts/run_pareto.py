import sys, json, os, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("DVR_RESULTS", ROOT + "/results")
sys.path.insert(0, ROOT)
from dvr.scenario import Scenario
from dvr.pareto import sweep, metrics
from dvr.verify import check_solution

sc = Scenario(n_customers=90, seed=7)
lams = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
t = time.time()
best = sweep(sc, lams, log=lambda m: print(m, flush=True))
out = []
for lam, s in best.items():
    m = metrics(s); chk = check_solution(s.P, s)
    m.update(lam=lam, feasible=chk["ok"], routes_detail=[dict(vt=r.vt, depot=r.depot, mid=r.mid) for r in s.routes if r.mid])
    out.append(m)
    print(f"lam {lam}: cost {m['cost']:.0f} co2 {m['co2']:.0f} diesel/ev {m['diesel']}/{m['ev']} hubs {m['hubs']} feasible {chk['ok']}", flush=True)
# single echelon comparison
cmp = []
from dvr.engine import alns
for lam in (0.0, 0.5, 2.0):
    P = sc.problem(lam=lam, use_satellites=False)
    s = min((alns(P, None, iters=3000, seed=k)[0] for k in (1, 2)), key=lambda x: x.obj())
    m = metrics(s); m.update(lam=lam, mode="single-echelon", feasible=check_solution(P, s)["ok"])
    cmp.append(m)
    print("1E", lam, round(m["cost"]), round(m["co2"]), m["unassigned"], flush=True)
json.dump(dict(pareto=out, single_echelon=cmp, wall=time.time() - t), open(f"{RES}/pareto.json", "w"), indent=1)
print("done", time.time() - t)
