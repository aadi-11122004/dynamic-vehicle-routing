"""Cost vs carbon trade-off: sweep the carbon price lambda (EUR/kg CO2e)."""
from __future__ import annotations
from .engine import Route, Solution, alns


def rescore(sol, P):
    routes = []
    for i, r in enumerate(sol.routes):
        R = Route(P, P.slots[i], r.mid)
        R._apply(list(r.mid), r.vt)
        routes.append(R)
    return Solution(P, routes, list(sol.unassigned))


def metrics(sol):
    P = sol.P
    used = [r for r in sol.routes if r.mid]
    van_money = sum(r.vt_fixed if False else (P.vtypes[r.vt].fixed + P.vtypes[r.vt].ckm * r.dist) for r in used)
    van_co2 = sum(r.carb for r in used)
    tr_money = tr_co2 = 0.0
    trucks = 0
    if P.first:
        for s, l in sol.sat_load.items():
            m, c, _, n = P.first.parts(s, l)
            tr_money += m; tr_co2 += c; trucks += n
    return dict(cost=van_money + tr_money, co2=van_co2 + tr_co2, van_cost=van_money, trunk_cost=tr_money,
                van_co2=van_co2, trunk_co2=tr_co2, km=sum(r.dist for r in used), routes=len(used),
                diesel=sum(1 for r in used if r.vt == 0), ev=sum(1 for r in used if r.vt == 1),
                trucks=trucks, unassigned=len(sol.unassigned),
                hubs=sorted(s for s, l in sol.sat_load.items() if l > 0))


def sweep(sc, lams, iters_cold=3000, iters_warm=2000, seeds=(1, 2), log=print, use_satellites=True):
    """For every lambda: cold multi-start runs + warm starts from neighbouring lambdas
    (up then down), keeping the best solution *under that lambda's objective*."""
    best = {}
    for lam in lams:
        P = sc.problem(lam=lam, use_satellites=use_satellites)
        cands = []
        for sd in seeds:
            s, _ = alns(P, None, iters=iters_cold, seed=sd)
            cands.append(s)
        best[lam] = min(cands, key=lambda x: x.obj())
        log(f"cold lam={lam}: {best[lam].obj():.1f}")
    for order in (list(lams), list(reversed(lams))):
        for prev, lam in zip(order[:-1], order[1:]):
            P = sc.problem(lam=lam, use_satellites=use_satellites)
            start = rescore(best[prev], P)
            s, _ = alns(P, start, iters=iters_warm, seed=11)
            if s.obj() < best[lam].obj() - 1e-9:
                log(f"warm improved lam={lam}: {best[lam].obj():.1f} -> {s.obj():.1f}")
                best[lam] = s
    return best
