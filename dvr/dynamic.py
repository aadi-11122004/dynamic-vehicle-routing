"""Rolling-horizon dynamic re-optimisation with demand surges.

At each event time t the simulator
  1. freezes everything already executed (served stops, and the next stop a
     vehicle is physically committed to - the "anchor"),
  2. builds a sub-problem whose routes start at those anchors with the vehicle's
     remaining range and on-board load, plus fresh vehicles from the satellites,
  3. inserts the newly arrived orders (regret-3) and, for the `reopt` strategy,
     improves the whole remaining plan with warm-started ALNS.

Assumptions (documented in the README): surge orders are for items that can be
replenished at the satellites by express trunk trips, whose cost is charged;
vehicles already on the road can serve them from on-board buffer stock subject
to their capacity; planned customers keep their satellite (stock is already
dispatched); a vehicle cannot be diverted away from the stop it is travelling to.
"""
from __future__ import annotations
import copy
import random
import time
import numpy as np

from .engine import Solution, Route, alns, repair
from .problem import Problem, Slot, FirstEchelon, VehicleType
from . import scenario as scn

RELOAD = 30.0


def timeline(rec, G):
    """Future stops of a route record: list of (gnode, arrival, departure)."""
    D, T, dem, ready, serv = G["D"], G["T"], G["dem"], G["ready"], G["serv"]
    out = []
    cur, tdep = rec["start_g"], rec["t0"]
    for c in rec["mid"] + [rec["depot"]]:
        a = max(tdep + T[cur][c], ready[c] if c != rec["depot"] else 0.0)
        d = a + (serv[c] if c != rec["depot"] else 0.0)
        out.append((c, a, d))
        cur, tdep = c, d
    return out


def trip_metrics(stops, rec, G, lam):
    """Distance / money / carbon of a finished trip (stops incl. depot start & end)."""
    D, dem = G["D"], G["dem"]
    vt = G["vtypes"][rec["vt"]]
    seq = [s[0] for s in stops]
    dist = carb = 0.0
    rem = sum(dem[c] for c in seq[1:-1])
    for k in range(len(seq) - 1):
        d = D[seq[k]][seq[k + 1]]
        dist += d
        carb += d * (vt.e0 + vt.sl * rem)
        rem -= dem[seq[k + 1]]
    return dist, carb


class Simulator:
    def __init__(self, sc: scn.Scenario, lam: float, seed=0):
        self.sc = sc
        self.lam = lam
        self.seed = seed
        D, T = sc.matrices()
        self.G = dict(D=D.tolist(), T=T.tolist(), Dn=D, Tn=T, dem=sc.dem, ready=sc.ready,
                      due=sc.due, serv=sc.serv, vtypes=scn.vehicle_types(),
                      coords=sc._coords)
        self.sats = list(range(1, 1 + sc.n_sat))
        self.first = scn.trunk_trucks({s: D[0, s] for s in self.sats})
        self.recs = []        # active route records
        self.done = []        # finished trips: (rec, stops)
        self.sat_total = {s: 0.0 for s in self.sats}
        self.rejected = []
        self.log = []

    # static plan
    def plan_static(self, iters=4000, seed=0):
        P = self.sc.problem(lam=self.lam)
        sol, tr = alns(P, None, iters=iters, seed=seed)
        self.static_solution = sol
        self.static_trace = tr
        for r in sol.routes:
            if r.mid:
                self.recs.append(dict(vid=r.slot.vid, vt=r.vt, depot=r.depot, prefix=[(r.depot, r.slot.t0, r.slot.t0)],
                                      mid=list(r.mid), start_g=r.depot, t0=r.slot.t0, base=0.0,
                                      rng=None, committed=False))
        self.sat_total = {s: sol.sat_load[s] for s in self.sats}
        self.paid = {s: sol.sat_load[s] for s in self.sats}
        self.used_vids = {rec["vid"] for rec in self.recs}
        return sol

    def fork(self):
        sol, tr = getattr(self, "static_solution", None), getattr(self, "static_trace", None)
        self.static_solution = self.static_trace = None
        other = copy.deepcopy(self)
        self.static_solution, self.static_trace = sol, tr
        other.static_solution, other.static_trace = sol, tr
        return other

    def snapshot(self, t=None):
        out = []
        for rec in self.recs:
            st = timeline(rec, self.G)
            out.append(dict(vid=rec["vid"], vt=rec["vt"], depot=rec["depot"],
                            stops=list(rec["prefix"]) + st))
        return out

    # event handling
    def event(self, t, new_ids, strategy="reopt", iters=1500, seed=0):
        G, sc = self.G, self.sc
        lam = self.lam
        t_wall = time.time()
        before = self.snapshot()
        # 1. freeze executed part
        keep, planned_unserved = [], []
        for rec in self.recs:
            st = timeline(rec, G)
            mid = rec["mid"]
            ks = sum(1 for (c, a, d) in st[:-1] if a <= t)      # customers whose service started
            if ks == len(mid):
                self.done.append((rec, rec["prefix"] + st))      # finished (returning)
                continue
            in_service = ks >= 1 and st[ks - 1][2] > t
            if in_service:
                c, a, d = st[ks - 1]
                rec2 = dict(rec, prefix=rec["prefix"] + st[:ks], mid=mid[ks:], start_g=c, t0=d, base=0.0)
            else:
                c, a, d = st[ks]
                rec2 = dict(rec, prefix=rec["prefix"] + st[:ks + 1], mid=mid[ks + 1:], start_g=c, t0=d,
                            base=G["dem"][c])
            # remaining range
            vt = G["vtypes"][rec["vt"]]
            driven = 0.0
            seq = [p[0] for p in rec2["prefix"]]
            for k in range(len(seq) - 1):
                driven += G["D"][seq[k]][seq[k + 1]]
            rec2["rng"] = (vt.rng - driven) if vt.rng < float("inf") else None
            rec2["committed"] = True
            keep.append(rec2)
        self.recs = keep
        # 2. sub-problem
        unserved = [c for rec in self.recs for c in rec["mid"]]
        cust_g = unserved + list(new_ids)
        anchors = [rec["start_g"] for rec in self.recs]
        nodes_g = self.sats + cust_g + anchors
        n_s, n_c = len(self.sats), len(cust_g)
        Dn, Tn = G["Dn"], G["Tn"]
        ix = np.array(nodes_g)
        Dsub, Tsub = Dn[np.ix_(ix, ix)], Tn[np.ix_(ix, ix)]
        INF = 1e9
        dem = [0.0] * n_s + [G["dem"][c] for c in cust_g] + [0.0] * len(anchors)
        ready = [0.0] * n_s + [G["ready"][c] for c in cust_g] + [0.0] * len(anchors)
        due = [sc_h for sc_h in [scn.HORIZON] * n_s] + [G["due"][c] for c in cust_g] + [INF] * len(anchors)
        serv = [0.0] * n_s + [G["serv"][c] for c in cust_g] + [0.0] * len(anchors)
        sub_of = {c: n_s + i for i, c in enumerate(cust_g)}
        dep_sub = {s: i for i, s in enumerate(self.sats)}
        slots, routes_mid = [], []
        for i, rec in enumerate(self.recs):
            slots.append(Slot(depot=dep_sub[rec["depot"]], vt=rec["vt"], start=n_s + n_c + i,
                              end=dep_sub[rec["depot"]], t0=rec["t0"], base=rec["base"],
                              rng=rec["rng"] if rec["rng"] is not None else float("inf"),
                              committed=True, vid=rec["vid"]))
            routes_mid.append([sub_of[c] for c in rec["mid"]])
        # fresh vehicles at satellites (never dispatched)
        used = {rec["vid"] for rec in self.recs} | {r["vid"] for r, _ in self.done}
        spare = [s for s in self.sc.problem(lam=lam).slots if s.vid not in used]
        for s in spare:
            slots.append(Slot(depot=dep_sub[s.depot], vt=s.vt, start=dep_sub[s.depot], end=dep_sub[s.depot],
                              t0=t + RELOAD, vid=s.vid))
        first = FirstEchelon(self.first.cap, self.first.fixed, self.first.ckm, self.first.e0,
                             self.first.e1, {dep_sub[s]: Dn[0, s] for s in self.sats})
        base_sat = {dep_sub[s]: self.paid[s] - sum(G["dem"][c] for rec in self.recs if rec["depot"] == s
                                                     for c in rec["mid"]) for s in self.sats}
        P = Problem(Dsub, Tsub, dem, ready, due, serv, list(range(n_s, n_s + n_c)),
                    G["vtypes"], slots, depots=list(range(n_s)), first=first, base_sat=base_sat,
                    horizon=scn.HORIZON, lam=lam)
        if self.sc.ze_enabled:
            P.ze = {sub_of[c] for c in cust_g if c in self.sc.ze}
        # planned customers keep their satellite
        for rec in self.recs:
            for c in rec["mid"]:
                P.lock[sub_of[c]] = dep_sub[rec["depot"]]
        routes = []
        for i, sl in enumerate(slots):
            routes.append(Route(P, sl, routes_mid[i] if i < len(routes_mid) else []))
        sol = Solution(P, routes, [sub_of[c] for c in new_ids])
        rng = random.Random(seed)
        repair(sol, 3, rng)                              # insertion of the new orders
        obj_insert = sol.obj()
        if strategy == "reopt":
            sol, tr = alns(P, sol, iters=iters, seed=seed)
        else:
            tr = None
        after_cost = sol.obj()
        # 3. back to global records
        sub2g = {v: k for k, v in sub_of.items()}
        newrecs = []
        for i, r in enumerate(sol.routes):
            sl = slots[i]
            if i < len(self.recs):
                rec = dict(self.recs[i])
                rec["mid"] = [sub2g[c] for c in r.mid]
                rec["vt"] = r.vt
                newrecs.append(rec)
            elif r.mid:
                dg = self.sats[sl.depot]
                newrecs.append(dict(vid=sl.vid, vt=r.vt, depot=dg, prefix=[(dg, t + RELOAD, t + RELOAD)],
                                    mid=[sub2g[c] for c in r.mid], start_g=dg, t0=t + RELOAD, base=0.0,
                                    rng=None, committed=False))
        # trunk accounting: new load beyond what is already paid for
        for s in self.sats:
            self.paid[s] = max(self.paid[s], sol.sat_load[dep_sub[s]])
        self.rejected += [sub2g[c] for c in sol.unassigned]
        self.recs = newrecs
        after = self.snapshot()
        info = dict(t=t, strategy=strategy, new=list(new_ids), rejected=[sub2g[c] for c in sol.unassigned],
                    obj_after_insertion=obj_insert, obj_after=after_cost, wall=time.time() - t_wall,
                    before=before, after=after, trace=tr)
        self.log.append(info)
        return info

    # finish
    def finish(self):
        for rec in self.recs:
            self.done.append((rec, rec["prefix"] + timeline(rec, self.G)))
        self.recs = []
        return self.kpis()

    def kpis(self):
        G, lam = self.G, self.lam
        dist = carb = money = 0.0
        veh = set()
        per_type = {0: 0, 1: 0}
        served = set()
        for rec, stops in self.done:
            vt = G["vtypes"][rec["vt"]]
            d, c = trip_metrics(stops, rec, G, lam)
            dist += d; carb += c
            money += vt.fixed + vt.ckm * d
            veh.add(rec["vid"])
            per_type[rec["vt"]] = per_type.get(rec["vt"], 0) + 1
            served.update(s[0] for s in stops[1:-1])
        tot = {s: 0.0 for s in self.sats}
        for rec, stops in self.done:
            for s in stops[1:-1]:
                tot[rec["depot"]] += G["dem"][s[0]]
        f_money = f_carb = 0.0
        trucks = 0
        for s in self.sats:
            m, c, d, n = self.first.parts(s, self.paid.get(s, tot[s]))
            f_money += m; f_carb += c; trucks += n
        return dict(van_km=dist, van_co2=carb, van_cost=money, trunk_cost=f_money, trunk_co2=f_carb,
                    total_cost=money + f_money, total_co2=carb + f_carb, trucks=trucks,
                    vans_diesel=per_type.get(0, 0), vans_ev=per_type.get(1, 0),
                    served=len(served), rejected=len(set(self.rejected)),
                    objective=money + f_money + lam * (carb + f_carb))
