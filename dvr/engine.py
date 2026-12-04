"""Routes, solutions, O(1) insertion evaluation, destroy/repair operators,
ALNS with simulated-annealing acceptance, and Tabu Search.

Key implementation idea (Solomon 1987 / Savelsbergh 1992): every route keeps
forward arrival times A, latest feasible arrival times L, suffix loads S and
prefix distances Pf.  With these, the feasibility *and* the cost change of
inserting a customer at any position - including the load-dependent CO2 term -
is an O(1) computation.
"""
from __future__ import annotations
import math
import random
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .problem import Problem, Slot, EPS, INF


# Route
class Route:
    __slots__ = ("P", "slot", "vt", "depot", "committed", "mid", "nodes", "A",
                 "L", "S", "Pf", "dist", "load", "carb", "cost", "ver")

    def __init__(self, P: Problem, slot: Slot, mid=None):
        self.P = P
        self.slot = slot
        self.vt = slot.vt
        self.depot = slot.depot
        self.committed = slot.committed
        self.ver = 0
        self.mid = []
        self._apply(list(mid or []), self.vt)

    # evaluation
    def _calc(self, mid, vti, check=True):
        P = self.P
        Dl, Tl, ready, due, serv, dem = P.Dl, P.Tl, P.ready, P.due, P.serv, P.dem
        slot = self.slot
        vt = P.vtypes[vti]
        if P.ze and not vt.zev and any(c in P.ze for c in mid):
            return None if check else self._calc_unchecked(mid, vti)
        nodes = [slot.start] + mid + [slot.end]
        m = len(nodes) - 1
        A = [0.0] * (m + 1)
        Pf = [0.0] * (m + 1)
        A[0] = slot.t0
        for k in range(1, m + 1):
            i = nodes[k - 1]
            j = nodes[k]
            a = A[k - 1] + (serv[i] if k > 1 else 0.0) + Tl[i][j]
            if a < ready[j]:
                a = ready[j]
            if check and a > due[j] + EPS:
                return None
            A[k] = a
            Pf[k] = Pf[k - 1] + Dl[i][j]
        dist = Pf[m]
        limit = slot.rng if slot.rng is not None else vt.rng
        if check and dist > limit + EPS:
            return None
        S = [0.0] * (m + 2)
        for k in range(m - 1, 0, -1):
            S[k] = S[k + 1] + dem[nodes[k]]
        S[0] = S[1]
        load = slot.base + S[1]
        if check and load > vt.cap + EPS:
            return None
        L = [0.0] * (m + 1)
        L[m] = due[nodes[m]]
        for k in range(m - 1, -1, -1):
            i = nodes[k]
            v = L[k + 1] - Tl[i][nodes[k + 1]] - (serv[i] if k > 0 else 0.0)
            L[k] = v if k == 0 else (due[i] if due[i] < v else v)
        e0, sl = vt.e0, vt.sl
        carb = 0.0
        for k in range(m):
            carb += Dl[nodes[k]][nodes[k + 1]] * (e0 + sl * S[k + 1])
        active = bool(mid) or self.committed
        if not active:
            cost = 0.0
        else:
            cost = (0.0 if self.committed else vt.fixed) + vt.ckm * dist + P.lam * carb
        return nodes, A, L, S, Pf, dist, load, carb, cost

    def _calc_unchecked(self, mid, vti):
        ze = self.P.ze
        self.P.ze = set()
        try:
            return self._calc(mid, vti, check=False)
        finally:
            self.P.ze = ze

    def _apply(self, mid, vti):
        res = self._calc(mid, vti, check=False)
        (self.nodes, self.A, self.L, self.S, self.Pf, self.dist, self.load,
         self.carb, self.cost) = res
        self.mid = mid
        self.vt = vti
        self.ver += 1

    def try_cost(self, mid, vti):
        """Cost of a candidate customer list, or None if infeasible."""
        res = self._calc(mid, vti, check=True)
        return None if res is None else res[8]

    def copy(self):
        r = Route.__new__(Route)
        for a in Route.__slots__:
            setattr(r, a, getattr(self, a))
        r.mid = list(self.mid)
        return r

    # O(1) moves
    def best_ins(self, u):
        """Cheapest feasible insertion of customer u: (delta_cost, mid_pos) or None."""
        P = self.P
        vt = P.vtypes[self.vt]
        q = P.dem[u]
        if self.load + q > vt.cap + EPS:
            return None
        if u in P.ze and not vt.zev:
            return None
        Dl, Tl, ready, serv = P.Dl, P.Tl, P.ready, P.serv
        nodes, A, L, S, Pf = self.nodes, self.A, self.L, self.S, self.Pf
        eu, du, su = ready[u], P.due[u], serv[u]
        ckm, e0, sl, lam = vt.ckm, vt.e0, vt.sl, P.lam
        slot = self.slot
        limit = slot.rng if slot.rng is not None else vt.rng
        room = limit - self.dist + EPS
        best = INF
        bpos = -1
        Dlu = Dl[u]
        for k in range(len(nodes) - 1):
            i = nodes[k]
            j = nodes[k + 1]
            arr = A[k] + (serv[i] if k else 0.0) + Tl[i][u]
            if arr < eu:
                arr = eu
            if arr > du:
                continue
            aj = arr + su + Tl[u][j]
            if aj < ready[j]:
                aj = ready[j]
            if aj > L[k + 1] + EPS:
                continue
            dku = Dl[i][u]
            dud = Dlu[j]
            dkj = Dl[i][j]
            dd = dku + dud - dkj
            if dd > room:
                continue
            s1 = S[k + 1]
            dc = dku * (e0 + sl * (s1 + q)) + (dud - dkj) * (e0 + sl * s1) + sl * q * Pf[k]
            delta = ckm * dd + lam * dc
            if delta < best:
                best = delta
                bpos = k
        if bpos < 0:
            return None
        if not self.mid and not self.committed:
            best += vt.fixed
        return best, bpos

    def removal_gain(self, pos):
        """Cost saved by removing mid[pos]."""
        P = self.P
        vt = P.vtypes[self.vt]
        Dl = P.Dl
        nodes, S, Pf = self.nodes, self.S, self.Pf
        k = pos
        u = nodes[pos + 1]
        i, j = nodes[k], nodes[pos + 2]
        q = P.dem[u]
        s2 = S[pos + 2]
        dku, dud, dkj = Dl[i][u], Dl[u][j], Dl[i][j]
        e0, sl = vt.e0, vt.sl
        gain = vt.ckm * (dku + dud - dkj)
        gain += P.lam * (dku * (e0 + sl * (s2 + q)) + (dud - dkj) * (e0 + sl * s2)
                         + sl * q * Pf[k])
        if len(self.mid) == 1 and not self.committed:
            gain += vt.fixed
        return gain


# Solution
class Solution:
    forced = None

    def __init__(self, P: Problem, routes=None, unassigned=None, sat_load=None):
        self.P = P
        self.routes = routes if routes is not None else [Route(P, s) for s in P.slots]
        self.unassigned = list(P.customers) if unassigned is None and routes is None \
            else list(unassigned or [])
        if sat_load is None:
            sat_load = {d: P.base_sat.get(d, 0.0) for d in P.depots}
            for r in self.routes:
                sat_load[r.depot] += sum(P.dem[c] for c in r.mid)
        self.sat_load = sat_load

    def copy(self):
        return Solution(self.P, [r.copy() for r in self.routes], list(self.unassigned),
                        dict(self.sat_load))

    # objective
    def first_cost(self):
        P = self.P
        if P.first is None:
            return 0.0
        return sum(P.first.cost(s, l, P.lam) for s, l in self.sat_load.items())

    def obj(self):
        return (sum(r.cost for r in self.routes) + self.first_cost()
                + self.P.big_m * len(self.unassigned))

    def df1(self, depot, u):
        P = self.P
        if P.first is None:
            return 0.0
        l = self.sat_load[depot]
        return P.first.cost(depot, l + P.dem[u], P.lam) - P.first.cost(depot, l, P.lam)

    # mutation
    def insert(self, u, ri, pos):
        r = self.routes[ri]
        mid = list(r.mid)
        mid.insert(pos, u)
        r._apply(mid, r.vt)
        self.sat_load[r.depot] += self.P.dem[u]
        self.unassigned.remove(u)

    def remove(self, ri, pos):
        r = self.routes[ri]
        mid = list(r.mid)
        u = mid.pop(pos)
        r._apply(mid, r.vt)
        self.sat_load[r.depot] -= self.P.dem[u]
        self.unassigned.append(u)
        return u

    def candidate_routes(self):
        seen = set()
        out = []
        for ri, r in enumerate(self.routes):
            if r.mid or r.committed:
                out.append(ri)
            else:
                key = (r.depot, r.vt)
                if key not in seen:
                    seen.add(key)
                    out.append(ri)
        return out

    def locate(self):
        w = {}
        for ri, r in enumerate(self.routes):
            for p, c in enumerate(r.mid):
                w[c] = (ri, p)
        return w

    # vehicle-type assignment (Hungarian)
    def retype(self):
        """Optimally permute vehicle types among the free routes of each depot."""
        P = self.P
        if len(P.vtypes) < 2:
            return
        by_depot = {}
        for ri, r in enumerate(self.routes):
            if r.slot.retypable:
                by_depot.setdefault(r.depot, []).append(ri)
        for d, idxs in by_depot.items():
            used = [ri for ri in idxs if self.routes[ri].mid]
            if not used:
                continue
            types = [self.routes[ri].vt for ri in idxs]
            if len(set(types)) < 2:
                continue
            C = np.full((len(used), len(idxs)), 1e9)
            for a, ri in enumerate(used):
                r = self.routes[ri]
                for b, rj in enumerate(idxs):
                    c = r.try_cost(r.mid, self.routes[rj].vt)
                    if c is not None:
                        C[a, b] = c
            rows, cols = linear_sum_assignment(C)
            if C[rows, cols].max() >= 1e9:
                continue
            old = {ri: self.routes[ri].vt for ri in idxs}
            newt = {}
            taken = set()
            for a, b in zip(rows, cols):
                newt[used[a]] = old[idxs[b]]
                taken.add(idxs[b])
            rest = [old[idxs[b]] for b in range(len(idxs)) if b not in taken]
            for ri in idxs:
                if ri not in newt:
                    newt[ri] = rest.pop()
            for ri, vti in newt.items():
                r = self.routes[ri]
                if r.vt != vti:
                    r._apply(list(r.mid), vti)


# Repair (greedy / regret-k)
def repair(sol: Solution, k: int, rng: random.Random, noise: float = 0.0, forced=None):
    """Insert all unassigned customers. k=1 greedy, k>=2 regret-k.
    Insertion costs are cached per (customer, route) and invalidated by the
    route version counter, so only the modified route is re-scanned."""
    cache = {}
    BIG = 1e7
    while sol.unassigned:
        cand = sol.candidate_routes()
        best_key = None
        best = None
        for u in sol.unassigned:
            opts = []
            fd = forced.get(u) if forced else None
            if fd is None:
                fd = sol.P.lock.get(u)
            for ri in cand:
                r = sol.routes[ri]
                if fd is not None and r.depot != fd:
                    continue
                ent = cache.get((u, ri))
                if ent is None or ent[0] != r.ver:
                    ent = (r.ver, r.best_ins(u))
                    cache[(u, ri)] = ent
                res = ent[1]
                if res is not None:
                    c = res[0] + sol.df1(r.depot, u)
                    if noise:
                        c *= 1.0 + noise * (2 * rng.random() - 1)
                    opts.append((c, ri, res[1]))
            if not opts:
                continue
            opts.sort()
            if k <= 1:
                score = -opts[0][0]
            else:
                score = 0.0
                for j in range(1, k):
                    score += (opts[j][0] if j < len(opts) else BIG) - opts[0][0]
                score = (score, -opts[0][0])
            key = score if k > 1 else (score,)
            if best_key is None or key > best_key:
                best_key = key
                best = (u, opts[0][1], opts[0][2])
        if best is None:
            break  # remaining customers cannot be inserted anywhere
        sol.insert(*best)
    return sol


def nearest_depot(P: Problem, u):
    return min(P.depots, key=lambda d: P.Dl[d][u])


def construct(P: Problem, k=3, seed=0, nearest=False, subset=None):
    """Regret-k insertion. With nearest=True each customer is first bound to its
    closest satellite (cluster-first, route-second), which opens all satellites."""
    sol = Solution(P)
    forced = None
    if nearest or subset:
        deps = list(subset) if subset else P.depots
        forced = {u: min(deps, key=lambda d: P.Dl[d][u]) for u in P.customers}
    return repair(sol, k, random.Random(seed), forced=forced)


# Destroy operators
def d_random(sol, q, rng):
    loc = sol.locate()
    cs = list(loc)
    rng.shuffle(cs)
    _remove_set(sol, cs[:q])


def d_worst(sol, q, rng, p=4.0):
    removed = 0
    while removed < q:
        items = []
        for ri, r in enumerate(sol.routes):
            if r.committed and not r.mid:
                continue
            for pos in range(len(r.mid)):
                items.append((r.removal_gain(pos), ri, pos))
        if not items:
            return
        items.sort(reverse=True)
        idx = int((rng.random() ** p) * len(items))
        _, ri, pos = items[idx]
        sol.remove(ri, pos)
        removed += 1


def d_shaw(sol, q, rng, p=6.0):
    P = sol.P
    loc = sol.locate()
    if not loc:
        return
    cs = list(loc)
    seed = rng.choice(cs)
    chosen = [seed]
    rest = set(cs) - {seed}
    while len(chosen) < q and rest:
        r = rng.choice(chosen)
        ir = P.rel[r]
        lst = sorted(rest, key=lambda c: P.R[ir, P.rel[c]] + (0.0 if loc[c][0] == loc[r][0] else 0.15))
        idx = int((rng.random() ** p) * len(lst))
        c = lst[idx]
        chosen.append(c)
        rest.discard(c)
    _remove_set(sol, chosen)


def d_route(sol, q, rng):
    cand = [(len(r.mid), ri) for ri, r in enumerate(sol.routes) if r.mid]
    if not cand:
        return
    cand.sort()
    ri = cand[rng.randrange(min(3, len(cand)))][1]
    _remove_set(sol, list(sol.routes[ri].mid))


def d_depot(sol, q, rng):
    """Strategic move for multi-echelon problems: empty one satellite (or one
    satellite's most loaded routes) so the repair step can re-assign its customers."""
    by = {}
    for ri, r in enumerate(sol.routes):
        if r.mid and not r.committed:
            by.setdefault(r.depot, []).append(ri)
    if len(by) < 2:
        return d_route(sol, q, rng)
    d = rng.choice(list(by))
    _remove_set(sol, [c for ri in by[d] for c in sol.routes[ri].mid if c not in sol.P.lock])


def d_recluster(sol, q, rng):
    """Remove every customer whose nearest satellite is a random satellite and
    mark them as forced into that satellite (consumed by `repair`)."""
    P = sol.P
    if len(P.depots) < 2:
        return d_random(sol, q, rng)
    d = rng.choice(P.depots)
    loc = sol.locate()
    mine = [u for u in loc if u not in P.lock and nearest_depot(P, u) == d]
    if not mine:
        return d_random(sol, q, rng)
    _remove_set(sol, mine)
    sol.forced = {u: d for u in mine}


def _remove_set(sol, customers):
    loc = sol.locate()
    # remove from the back of each route so positions stay valid
    items = sorted(((loc[c][0], loc[c][1]) for c in customers if c in loc), reverse=True)
    for ri, pos in items:
        sol.remove(ri, pos)


DESTROY = [("random", d_random), ("worst", d_worst), ("shaw", d_shaw), ("route", d_route),
           ("depot", d_depot), ("recluster", d_recluster)]
REPAIR = [("greedy", 1), ("regret2", 2), ("regret3", 3)]


# ALNS with simulated annealing acceptance
@dataclass
class Trace:
    it: list = field(default_factory=list)
    cur: list = field(default_factory=list)
    best: list = field(default_factory=list)
    temp: list = field(default_factory=list)
    d_w: list = field(default_factory=list)
    r_w: list = field(default_factory=list)
    d_names: list = field(default_factory=list)
    r_names: list = field(default_factory=list)
    time: list = field(default_factory=list)


def alns(P: Problem, init: Solution | None = None, iters: int = 3000,
         time_limit: float | None = None, seed: int = 0, q_range=(0.08, 0.30),
         t_start_pct: float = 0.03, t_end_pct: float = 0.0005, verbose=False,
         portfolio: bool = True):
    rng = random.Random(seed)
    if init is not None:
        cur = init.copy()
    else:
        cur = construct(P, 3, seed)
        if len(P.depots) > 1 and portfolio:
            # multi-start over satellite subsets: the choice of which satellites to
            # open is a discrete structural decision that local moves rarely change
            import itertools
            starts = [cur]
            for k in range(1, len(P.depots) + 1):
                for sub in itertools.combinations(P.depots, k):
                    c = construct(P, 3, seed, subset=sub)
                    if not c.unassigned:
                        starts.append(c)
            polished = []
            for c in starts:
                b, _ = alns(P, c, iters=250, seed=seed, portfolio=False)
                polished.append(b)
            cur = min(polished, key=lambda x: x.obj())
    if P.customers and any(len(r.mid) for r in cur.routes):
        cur.retype()
    best = cur.copy()
    f_cur = f_best = cur.obj()
    n = len(P.customers)
    T0 = max(1e-9, t_start_pct * f_cur)
    T1 = max(1e-12, t_end_pct * f_cur)
    cool = (T1 / T0) ** (1.0 / max(1, iters))
    T = T0
    nd, nr = len(DESTROY), len(REPAIR)
    wd, wr = [1.0] * nd, [1.0] * nr
    sd, sr = [0.0] * nd, [0.0] * nr
    ud, ur = [0] * nd, [0] * nr
    tr = Trace(d_names=[d[0] for d in DESTROY], r_names=[r[0] for r in REPAIR])
    seen = set()
    t_begin = time.time()
    SEG = 100
    for it in range(1, iters + 1):
        if time_limit and time.time() - t_begin > time_limit:
            break
        cand = cur.copy()
        di = rng.choices(range(nd), weights=wd)[0]
        ri_ = rng.choices(range(nr), weights=wr)[0]
        q = max(2, int(n * rng.uniform(*q_range)))
        q = min(q, 45)
        DESTROY[di][1](cand, q, rng)
        frc = getattr(cand, "forced", None)
        cand.forced = None
        repair(cand, REPAIR[ri_][1], rng, noise=0.0 if rng.random() < 0.7 else 0.05, forced=frc)
        f_c = cand.obj()
        if f_c < f_best * 1.02:
            cand.retype()
            f_c = cand.obj()
        score = 0.0
        if f_c < f_best - 1e-9:
            best = cand.copy()
            f_best = f_c
            score = 33.0
        if f_c < f_cur - 1e-9 or rng.random() < math.exp(-(f_c - f_cur) / T):
            if score == 0.0:
                sig = tuple(tuple(r.mid) for r in cand.routes)
                if sig not in seen:
                    score = 13.0 if f_c >= f_cur else 9.0
            seen.add(tuple(tuple(r.mid) for r in cand.routes)) if len(seen) < 200000 else None
            cur, f_cur = cand, f_c
        sd[di] += score; sr[ri_] += score
        ud[di] += 1; ur[ri_] += 1
        if it % SEG == 0:
            for i in range(nd):
                if ud[i]:
                    wd[i] = 0.9 * wd[i] + 0.1 * sd[i] / ud[i]
                sd[i] = 0.0; ud[i] = 0
            for i in range(nr):
                if ur[i]:
                    wr[i] = 0.9 * wr[i] + 0.1 * sr[i] / ur[i]
                sr[i] = 0.0; ur[i] = 0
            tr.it.append(it); tr.cur.append(f_cur); tr.best.append(f_best)
            tr.temp.append(T); tr.d_w.append(list(wd)); tr.r_w.append(list(wr))
            tr.time.append(time.time() - t_begin)
            if verbose:
                print(f"  it {it:5d} cur {f_cur:10.2f} best {f_best:10.2f} T {T:8.3f}")
        T *= cool
    best.retype()
    return best, tr


# Tabu Search (relocate + swap, attribute-based tabu list, aspiration)
def tabu_search(P: Problem, init: Solution | None = None, iters: int = 400,
                time_limit: float | None = None, seed: int = 0, nbr_k: int = 8,
                tenure=(6, 14), verbose=False):
    rng = random.Random(seed)
    cur = init.copy() if init is not None else construct(P, 1, seed)
    cur.retype()
    best = cur.copy()
    f_best = cur.obj()
    tabu = {}            # (customer, route index) -> iteration until which it is tabu
    t_begin = time.time()
    # nearest neighbours among customers for swap candidates
    cs = P.customers
    nn = {}
    for u in cs:
        order = sorted(cs, key=lambda v: P.Dl[u][v])
        nn[u] = [v for v in order if v != u][:nbr_k]
    trace = []
    for it in range(1, iters + 1):
        if time_limit and time.time() - t_begin > time_limit:
            break
        f_cur = cur.obj()
        loc = cur.locate()
        best_move = None
        best_f = INF
        # relocate
        cand = cur.candidate_routes()
        for u, (r1, p1) in loc.items():
            R1 = cur.routes[r1]
            gain = R1.removal_gain(p1)
            f1_rem = cur.P.first.cost(R1.depot, cur.sat_load[R1.depot], P.lam) - \
                cur.P.first.cost(R1.depot, cur.sat_load[R1.depot] - P.dem[u], P.lam) if P.first else 0.0
            for r2 in cand:
                R2 = cur.routes[r2]
                if r2 == r1:
                    mid2 = [c for c in R1.mid if c != u]
                    tmp = R1.copy(); tmp._apply(mid2, R1.vt)
                    res = tmp.best_ins(u)
                    if res is None:
                        continue
                    delta = res[0] - gain
                    if res[1] == p1:
                        continue
                else:
                    res = R2.best_ins(u)
                    if res is None:
                        continue
                    delta = res[0] - gain
                    if R1.depot != R2.depot and P.first:
                        delta += cur.df1(R2.depot, u) - f1_rem
                f_new = f_cur + delta
                is_tabu = tabu.get((u, r2), 0) > it
                if is_tabu and f_new >= f_best - 1e-9:
                    continue
                if f_new < best_f - 1e-12:
                    best_f = f_new
                    best_move = ("rel", u, r1, r2, res[1])
        # swap (u in r1, v in r2 among neighbours)
        for u, (r1, p1) in loc.items():
            R1 = cur.routes[r1]
            for v in nn[u]:
                if v not in loc:
                    continue
                r2, p2 = loc[v]
                if r2 == r1:
                    continue
                R2 = cur.routes[r2]
                m1 = list(R1.mid); m1[p1] = v
                m2 = list(R2.mid); m2[p2] = u
                c1 = R1.try_cost(m1, R1.vt)
                if c1 is None:
                    continue
                c2 = R2.try_cost(m2, R2.vt)
                if c2 is None:
                    continue
                delta = c1 + c2 - R1.cost - R2.cost
                if P.first and R1.depot != R2.depot:
                    dem_u, dem_v = P.dem[u], P.dem[v]
                    f_old = P.first.cost(R1.depot, cur.sat_load[R1.depot], P.lam) + \
                        P.first.cost(R2.depot, cur.sat_load[R2.depot], P.lam)
                    f_nw = P.first.cost(R1.depot, cur.sat_load[R1.depot] - dem_u + dem_v, P.lam) + \
                        P.first.cost(R2.depot, cur.sat_load[R2.depot] - dem_v + dem_u, P.lam)
                    delta += f_nw - f_old
                f_new = f_cur + delta
                is_tabu = tabu.get((u, r2), 0) > it or tabu.get((v, r1), 0) > it
                if is_tabu and f_new >= f_best - 1e-9:
                    continue
                if f_new < best_f - 1e-12:
                    best_f = f_new
                    best_move = ("swp", u, v, r1, r2, p1, p2)
        if best_move is None:
            break
        # apply
        if best_move[0] == "rel":
            _, u, r1, r2, pos = best_move
            p1 = cur.locate()[u][1]
            cur.remove(r1, p1)
            if r1 == r2:
                pass
            cur.insert(u, r2, pos)
            tabu[(u, r1)] = it + rng.randint(*tenure)
        else:
            _, u, v, r1, r2, p1, p2 = best_move
            R1, R2 = cur.routes[r1], cur.routes[r2]
            m1 = list(R1.mid); m1[p1] = v
            m2 = list(R2.mid); m2[p2] = u
            cur.sat_load[R1.depot] += P.dem[v] - P.dem[u]
            cur.sat_load[R2.depot] += P.dem[u] - P.dem[v]
            R1._apply(m1, R1.vt); R2._apply(m2, R2.vt)
            tabu[(u, r1)] = it + rng.randint(*tenure)
            tabu[(v, r2)] = it + rng.randint(*tenure)
        if it % 10 == 0:
            cur.retype()
        f_now = cur.obj()
        if f_now < f_best - 1e-9:
            f_best = f_now
            best = cur.copy()
        # periodic diversification: empty the smallest route and reinsert
        if it % 60 == 0 and rng.random() < 0.5:
            d_route(cur, 0, rng)
            repair(cur, 2, rng)
        if it % 20 == 0:
            trace.append((it, f_now, f_best))
            if verbose:
                print(f"  tabu it {it:4d} cur {f_now:10.2f} best {f_best:10.2f}")
    best.retype()
    return best, trace
