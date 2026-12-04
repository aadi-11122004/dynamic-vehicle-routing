import sys, json, os, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("DVR_RESULTS", ROOT + "/results")
sys.path.insert(0, ROOT)
from dvr.scenario import Scenario, SURGE_CITIES
from dvr.dynamic import Simulator
from dvr.verify import check_solution

def run(seed, lam=0.5, export=False):
    sc = Scenario(n_customers=90, seed=seed)
    ev1 = sc.add_surge(24, 150, SURGE_CITIES)
    ev2 = sc.add_surge(10, 300, None)
    base = Simulator(sc, lam=lam)
    base.plan_static(iters=3000, seed=1)
    out = {}
    for strat in ("insert", "reopt"):
        sim = base.fork()
        infos = [sim.event(150, ev1, strat, iters=1500, seed=2), sim.event(300, ev2, strat, iters=1500, seed=3)]
        k = sim.finish()
        # re-check time windows and range on the executed trips
        G = sim.G; viol = 0
        for rec, stops in sim.done:
            for (c, a, d) in stops[1:-1]:
                if a > G["due"][c] + 1e-6: viol += 1
            vt = G["vtypes"][rec["vt"]]
            dist = sum(G["D"][stops[i][0]][stops[i + 1][0]] for i in range(len(stops) - 1))
            if dist > vt.rng + 1e-6: viol += 1
            if any(s[0] in sc.ze for s in stops[1:-1]) and not vt.zev: viol += 1
        k["violations"] = viol
        out[strat] = dict(kpis=k, sim=sim, infos=infos)
        print(seed, strat, {a: round(float(b), 1) for a, b in k.items()}, flush=True)
    return sc, base, out

if __name__ == "__main__":
    rows = []
    for seed in (11, 12, 13):
        sc, base, out = run(seed)
        rows.append(dict(seed=seed, **{s: out[s]["kpis"] for s in out}))
    sc, base, out = run(7)
    rows.insert(0, dict(seed=7, **{s: out[s]["kpis"] for s in out}))
    json.dump(rows, open(f"{RES}/dynamic_kpis.json", "w"), indent=1, default=float)
    show = dict(coords=sc._coords, names=sc.names, dem=sc.dem, ready=sc.ready, due=sc.due, ze=sorted(sc.ze),
                arrival=[0.0] * (1 + sc.n_sat) + sc.arrival, n_sat=sc.n_sat, initial=sc.initial)
    res = {}
    for s in out:
        sim = out[s]["sim"]
        res[s] = dict(kpis=out[s]["kpis"],
                      trips=[dict(vid=r["vid"], vt=r["vt"], depot=r["depot"], stops=[list(map(float, x)) for x in st]) for r, st in sim.done],
                      events=[dict(t=i["t"], new=i["new"], rejected=i["rejected"], obj_after_insertion=i["obj_after_insertion"],
                                   obj_after=i["obj_after"], before=i["before"], after=i["after"]) for i in out[s]["infos"]])
    static = [dict(vid=r["vid"], vt=r["vt"], depot=r["depot"], stops=r["prefix"] + __import__("dvr.dynamic", fromlist=["x"]).timeline(r, base.G)) for r in base.recs]
    json.dump(dict(scenario=show, static=static, strategies=res), open(f"{RES}/dynamic_show.json", "w"), default=float)
    print("done")
