import sys, json, os, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("DVR_RESULTS", ROOT + "/results")
sys.path.insert(0, ROOT)
from dvr.scenario import Scenario
from dvr.pareto import sweep, metrics
from dvr.verify import check_solution
sc = Scenario(n_customers=90, seed=7)
def pack(best, mode):
    out = []
    for lam, s in best.items():
        m = metrics(s); chk = check_solution(s.P, s)
        m.update(lam=lam, mode=mode, feasible=chk["ok"], routes_detail=[dict(vt=r.vt, depot=r.depot, mid=r.mid) for r in s.routes if r.mid])
        out.append(m); print(mode, lam, round(m["cost"]), round(m["co2"]), m["diesel"], m["ev"], m["unassigned"], chk["ok"], flush=True)
    return out
lams = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]
one = pack(sweep(sc, lams, iters_cold=3000, iters_warm=1500, use_satellites=False, log=lambda m: None), "single-echelon")
json.dump(one, open(f"{RES}/pareto_1e.json", "w"), indent=1)
two = pack(sweep(sc, [5.0, 8.0, 12.0, 20.0], iters_cold=3000, iters_warm=1500, log=lambda m: None), "two-echelon")
json.dump(two, open(f"{RES}/pareto_2e_extra.json", "w"), indent=1)
print("done")
