"""Benchmark ALNS / Tabu / OR-Tools on Solomon VRPTW instances vs best-known solutions."""
import sys, json, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dvr.instances import load_solomon, summarize
from dvr.engine import construct, alns, tabu_search
from dvr.baseline import solve_ortools
from dvr.verify import check_solution

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bks = json.load(open(f"{ROOT}/data/bks_solomon.json"))
names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["c101", "c201", "r101", "r102", "r201", "rc101", "rc102", "rc201"]
BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 20
res = []
for nm in names:
    P = load_solomon(f"{ROOT}/data/solomon/{nm}.txt")
    row = dict(instance=nm, bks_veh=bks[nm][0], bks_dist=bks[nm][1])
    t = time.time()
    s0 = construct(P, 3)
    row["construct"] = dict(zip(("veh", "dist"), summarize(s0)))
    t = time.time(); best, tr = alns(P, s0, iters=int(BUDGET * 700), time_limit=BUDGET * 1.3, seed=1)
    v, d = summarize(best); chk = check_solution(P, best)
    row["alns"] = dict(veh=v, dist=d, wall=time.time() - t, feasible=chk["ok"], trace=[(a, b) for a, b in zip(tr.it, tr.best)][::5])
    t = time.time(); tb, ttr = tabu_search(P, s0, iters=100000, time_limit=BUDGET, seed=1)
    v, d = summarize(tb); chk = check_solution(P, tb)
    row["tabu"] = dict(veh=v, dist=d, wall=time.time() - t, feasible=chk["ok"])
    o = solve_ortools(P, time_limit=BUDGET)
    row["ortools"] = dict(veh=o["vehicles"], dist=o["distance"], wall=o["wall"]) if o else None
    res.append(row)
    print(nm, "BKS", bks[nm], "| ALNS", row["alns"]["veh"], round(row["alns"]["dist"], 2), "| Tabu", row["tabu"]["veh"], round(row["tabu"]["dist"], 2),
          "| OR-Tools", (row["ortools"]["veh"], round(row["ortools"]["dist"], 2)) if o else None, "| feas", row["alns"]["feasible"], row["tabu"]["feasible"], flush=True)
    json.dump(res, open(f"{ROOT}/results/benchmark.json", "w"), indent=1)
