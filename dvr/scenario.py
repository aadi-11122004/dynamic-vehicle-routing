"""Synthetic but geographically realistic two-echelon city-logistics scenario
for a metropolitan region (Dutch Randstad or Milan): one regional DC, three urban
hubs, ~90 customers. Select with the DVR_REGION environment variable.

The data are *synthetic* (coordinates are drawn around real city centres; costs
and emission factors are illustrative orders of magnitude) - there is no
confidential or customer data. The model code is data-agnostic.
"""
from __future__ import annotations
import math
import numpy as np
from .problem import Problem, VehicleType, FirstEchelon, Slot

import os

REGIONS = {
    "randstad": dict(
        title="Dutch Randstad (Netherlands)",
        DC=(52.060, 5.040),
        SATELLITES=[("Amsterdam hub", 52.385, 4.800), ("Rotterdam hub", 51.930, 4.430), ("The Hague hub", 52.050, 4.330)],
        ZE_CITIES={"Amsterdam": 5.0, "Rotterdam": 5.0, "Utrecht": 4.0},
        CITIES=[("Amsterdam", 52.370, 4.895, 0.22, 0.030), ("Rotterdam", 51.922, 4.479, 0.22, 0.030),
                ("The Hague", 52.078, 4.310, 0.16, 0.025), ("Utrecht", 52.091, 5.122, 0.12, 0.025),
                ("Haarlem", 52.381, 4.636, 0.07, 0.018), ("Leiden", 52.160, 4.493, 0.07, 0.018),
                ("Delft", 52.012, 4.358, 0.07, 0.015), ("Gouda", 52.012, 4.710, 0.07, 0.015)],
        SPEED=40.0, bounds=[[51.85, 4.2], [52.45, 5.25]], surge=["Rotterdam", "Delft", "The Hague"]),
    "milan": dict(
        title="Milan metropolitan area (Lombardy, Italy)",
        DC=(45.080, 9.600),
        SATELLITES=[("Milano Nord hub", 45.540, 9.215), ("Milano Sud hub", 45.390, 9.150), ("Milano Est hub", 45.470, 9.340)],
        ZE_CITIES={"Milano": 4.5},
        CITIES=[("Milano", 45.464, 9.190, 0.34, 0.032), ("Monza", 45.584, 9.274, 0.11, 0.018),
                ("Sesto San Giovanni", 45.535, 9.230, 0.09, 0.012), ("Rho", 45.530, 9.040, 0.08, 0.014),
                ("Legnano", 45.595, 8.915, 0.06, 0.014), ("Pavia", 45.185, 9.155, 0.08, 0.016),
                ("Lodi", 45.313, 9.503, 0.06, 0.014), ("San Donato", 45.410, 9.270, 0.10, 0.013),
                ("Segrate", 45.490, 9.295, 0.08, 0.012)],
        SPEED=30.0, bounds=[[45.03, 8.85], [45.66, 9.70]], surge=["Milano", "San Donato", "Segrate"]),
}
REGION = os.environ.get("DVR_REGION", "randstad")
_R = REGIONS[REGION]
DC = _R["DC"]
SATELLITES = _R["SATELLITES"]
ZE_CITIES = _R["ZE_CITIES"]
CITIES = _R["CITIES"]
SPEED_KMH = _R["SPEED"]
REGION_TITLE = _R["title"]
REGION_BOUNDS = _R["bounds"]
SURGE_CITIES = _R["surge"]
DETOUR = 1.30             # road distance = detour * great-circle
SERVICE_MIN = 6.0
UNLOAD_MIN = 20.0         # transfer time at a satellite
HORIZON = 600.0           # 07:00 -> 17:00
CLOCK0 = 7 * 60


def haversine_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def vehicle_types():
    return [
        VehicleType("Diesel van", cap=100, fixed=200.0, ckm=0.34, e0=0.22, e1=0.30),
        VehicleType("Electric van", cap=70, fixed=232.0, ckm=0.13, e0=0.045, e1=0.055, rng=120.0, zev=True),
    ]


def trunk_trucks(dist):
    return FirstEchelon(cap=250, fixed=260.0, ckm=0.95, e0=0.60, e1=0.90, dist=dist)


class Scenario:
    def __init__(self, n_customers=90, seed=7, per_sat=(4, 4)):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.names = ["Regional DC"] + [s[0] for s in SATELLITES]
        coords = [DC] + [(s[1], s[2]) for s in SATELLITES]
        self.n_sat = len(SATELLITES)
        self.dem = [0.0] * (1 + self.n_sat)
        self.ready = [0.0] * (1 + self.n_sat)
        self.due = [HORIZON] * (1 + self.n_sat)
        self.serv = [0.0] * (1 + self.n_sat)
        self.cust_city = []
        self.arrival = [0.0] * 0          # order arrival time per customer (0 = known at start)
        self.cust_ids = []
        self.ze = set()
        self.ze_enabled = True
        self.per_sat = per_sat
        self._coords = coords
        self._add(n_customers, t_known=0.0, window=(90, 420))
        self.initial = list(self.cust_ids)

    def _add(self, n, t_known, window, cities=None, weights=None, wdth=(90, 120, 180, 240)):
        rng = self.rng
        cs = CITIES if cities is None else [c for c in CITIES if c[0] in cities]
        w = np.array([c[3] for c in cs], float) if weights is None else np.array(weights, float)
        w /= w.sum()
        new = []
        for _ in range(n):
            c = cs[rng.choice(len(cs), p=w)]
            lat = c[1] + rng.normal(0, c[4])
            lon = c[2] + rng.normal(0, c[4] * 1.6)
            idx = len(self._coords)
            self._coords.append((lat, lon))
            self.dem.append(float(rng.integers(1, 10)))
            r = float(rng.integers(window[0], window[1]))
            r = max(r, t_known + 30.0)
            width = float(rng.choice(wdth))
            self.ready.append(r)
            self.due.append(min(r + width, HORIZON - 20.0))
            self.serv.append(SERVICE_MIN)
            self.names.append(f"C{idx - self.n_sat:03d}")
            self.cust_city.append(c[0])
            for cn, rad in ZE_CITIES.items():
                cc = next(x for x in CITIES if x[0] == cn)
                if haversine_km((lat, lon), (cc[1], cc[2])) <= rad:
                    self.ze.add(idx)
            self.arrival.append(t_known)
            self.cust_ids.append(idx)
            new.append(idx)
        return new

    def add_surge(self, n, t, cities, window_ahead=(40, 200)):
        return self._add(n, t_known=t, window=(int(t + window_ahead[0]), int(t + window_ahead[1])),
                         cities=cities, wdth=(90, 120, 150))

    def matrices(self):
        N = len(self._coords)
        D = np.zeros((N, N))
        for i in range(N):
            for j in range(i + 1, N):
                D[i, j] = D[j, i] = DETOUR * haversine_km(self._coords[i], self._coords[j])
        T = D / SPEED_KMH * 60.0
        return D, T

    def release(self, D, T):
        return {s: T[0, s] + UNLOAD_MIN for s in range(1, 1 + self.n_sat)}

    def problem(self, customers=None, lam=0.0, use_satellites=True):
        """Static two-echelon problem (or a single-echelon baseline where vans leave
        directly from the DC)."""
        D, T = self.matrices()
        customers = self.initial if customers is None else customers
        vts = vehicle_types()
        slots = []
        if use_satellites:
            depots = list(range(1, 1 + self.n_sat))
            rel = self.release(D, T)
            first = trunk_trucks({s: D[0, s] for s in depots})
            vid = 0
            for s in depots:
                for t_i, cnt in enumerate(self.per_sat):
                    for _ in range(cnt):
                        slots.append(Slot(depot=s, vt=t_i, start=s, end=s, t0=rel[s], vid=vid))
                        vid += 1
        else:
            depots = [0]
            first = None
            vid = 0
            for t_i, cnt in enumerate((self.n_sat * self.per_sat[0], self.n_sat * self.per_sat[1])):
                for _ in range(cnt):
                    slots.append(Slot(depot=0, vt=t_i, start=0, end=0, t0=0.0, vid=vid))
                    vid += 1
        P = Problem(D, T, self.dem, self.ready, self.due, self.serv, customers, vts, slots,
                    depots=depots, first=first, horizon=HORIZON, coords=self._coords,
                    names=self.names, lam=lam)
        if self.ze_enabled:
            P.ze = {c for c in self.ze if c in set(customers)}
        return P
