"""Independent solution checker: recomputes everything from raw data, sharing no
code with the optimiser's incremental formulas."""
from __future__ import annotations
import math


def check_routes(P, routes, tol=1e-6):
    """routes: list of (vehicle type index, depot, [customers]). Returns dict of
    violations (empty lists == feasible) and recomputed metrics."""
    out = dict(tw=[], cap=[], range=[], dup=[], missing=[], zone=[])
    seen = []
    dist_tot = carb_tot = cost_tot = 0.0
    for vti, depot, mid in routes:
        if not mid:
            continue
        vt = P.vtypes[vti]
        seq = [depot] + list(mid) + [depot]
        # start time: release of the depot (first echelon) -> taken from slot of that depot
        t = min(s.t0 for s in P.slots if s.depot == depot)
        d = 0.0
        load = sum(P.dem[c] for c in mid)
        if load > vt.cap + tol:
            out["cap"].append((depot, mid, load))
        rem = load
        carb = 0.0
        for a, b in zip(seq[:-1], seq[1:]):
            leg = P.D[a][b]
            d += leg
            carb += leg * (vt.e0 + (vt.e1 - vt.e0) * rem / vt.cap)
            t += (P.serv[a] if a != depot else 0.0) + P.T[a][b]
            t = max(t, P.ready[b])
            if t > P.due[b] + tol:
                out["tw"].append((b, t, P.due[b]))
            rem -= P.dem[b] if b != depot else 0.0
        if d > vt.rng + tol:
            out["range"].append((depot, d))
        for c in mid:
            if c in P.ze and not vt.zev:
                out["zone"].append(c)
        seen += list(mid)
        dist_tot += d
        carb_tot += carb
        cost_tot += vt.fixed + vt.ckm * d
    from collections import Counter
    out["dup"] = [c for c, k in Counter(seen).items() if k > 1]
    out["missing"] = sorted(set(P.customers) - set(seen))
    out["distance"] = dist_tot
    out["carbon"] = carb_tot
    out["van_cost"] = cost_tot
    out["ok"] = not any(out[k] for k in ("tw", "cap", "range", "dup", "missing", "zone"))
    return out


def check_solution(P, sol):
    return check_routes(P, [(r.vt, r.depot, r.mid) for r in sol.routes])
