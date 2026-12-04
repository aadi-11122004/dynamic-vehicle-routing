"""Problem data structures.

One model covers every variant used in the project:

* classic single-depot VRPTW (Solomon benchmark)
* multi-depot / two-echelon city logistics (DC -> satellites -> customers)
* heterogeneous fleet (diesel / electric vans) with range limits
* load-dependent CO2 emissions and a carbon price ``lam`` (EUR per kg)
* mid-day re-planning: routes may start at an "anchor" (the stop a vehicle
  is already committed to), with a start time and remaining range.

Times are minutes, distances km, money EUR, emissions kg CO2e.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np

INF = float("inf")
EPS = 1e-7


@dataclass(frozen=True)
class VehicleType:
    name: str
    cap: float
    fixed: float      # EUR per vehicle-day used (driver + vehicle)
    ckm: float        # EUR per km
    e0: float         # kg CO2e / km, empty
    e1: float         # kg CO2e / km, fully loaded
    rng: float = INF  # max route length (km), e.g. battery range
    zev: bool = False  # zero-emission vehicle: may enter zero-emission zones

    @property
    def sl(self) -> float:  # emission increase per km per unit of load
        return (self.e1 - self.e0) / self.cap


@dataclass
class FirstEchelon:
    """Trunk trucks DC -> satellite. n = ceil(load / cap) trucks per satellite,
    loads split evenly; emissions are load dependent on the loaded leg."""
    cap: float
    fixed: float
    ckm: float
    e0: float
    e1: float
    dist: dict          # satellite node -> km from DC

    def cost(self, s: int, load: float, lam: float) -> float:
        if load <= 1e-9:
            return 0.0
        n = math.ceil(load / self.cap - 1e-9)
        d = self.dist[s]
        money = n * (self.fixed + 2 * d * self.ckm)
        carbon = d * (2 * n * self.e0 + (self.e1 - self.e0) * load / self.cap)
        return money + lam * carbon

    def parts(self, s: int, load: float):
        if load <= 1e-9:
            return 0, 0.0, 0.0, 0
        n = math.ceil(load / self.cap - 1e-9)
        d = self.dist[s]
        return (n * (self.fixed + 2 * d * self.ckm),
                d * (2 * n * self.e0 + (self.e1 - self.e0) * load / self.cap),
                2 * n * d, n)


@dataclass
class Slot:
    """A vehicle (possibly mid-route) that may carry a route."""
    depot: int
    vt: int
    start: int
    end: int
    t0: float                 # departure time from `start`
    base: float = 0.0         # load on board that is not in the route list
    rng: float | None = None  # remaining range (None -> vehicle type range)
    committed: bool = False   # vehicle already on the road (fixed cost sunk)
    vid: int = -1

    @property
    def retypable(self) -> bool:
        return not self.committed and self.rng is None


class Problem:
    def __init__(self, D, T, dem, ready, due, serv, customers, vtypes, slots,
                 depots, first: FirstEchelon | None = None, base_sat=None,
                 horizon=None, coords=None, names=None, lam=0.0, big_m=1e6):
        self.D = np.asarray(D, float)
        self.T = np.asarray(T, float)
        self.Dl = self.D.tolist()
        self.Tl = self.T.tolist()
        self.dem = list(map(float, dem))
        self.ready = list(map(float, ready))
        self.due = list(map(float, due))
        self.serv = list(map(float, serv))
        self.customers = list(customers)
        self.vtypes = list(vtypes)
        self.slots = list(slots)
        self.depots = list(depots)
        self.first = first
        self.base_sat = dict(base_sat or {})
        self.horizon = horizon
        self.coords = coords
        self.names = names
        self.lam = lam
        self.big_m = big_m
        self.n = len(self.dem)
        self.lock = {}      # customer -> depot it must be served from (re-planning)
        self.ze = set()     # customers inside a zero-emission zone (EV-only)
        # relatedness for Shaw removal
        c = np.array(self.customers)
        if len(c):
            d = self.D[np.ix_(c, c)]
            rd = np.array([self.ready[i] for i in c])
            dm = np.array([self.dem[i] for i in c])
            R = (d / (d.max() + 1e-9)
                 + 0.7 * np.abs(rd[:, None] - rd[None, :]) / (np.ptp(rd) + 1.0)
                 + 0.3 * np.abs(dm[:, None] - dm[None, :]) / (np.ptp(dm) + 1.0))
            self.rel = {int(ci): i for i, ci in enumerate(c)}
            self.R = R
