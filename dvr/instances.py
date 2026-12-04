"""Instance loaders: Solomon VRPTW benchmark files."""
from __future__ import annotations
import numpy as np
from .problem import Problem, VehicleType, Slot


def load_solomon(path, n=None, fixed=1000.0, n_vehicles=None):
    """Load a Solomon instance. Distance = Euclidean (float), travel time = distance.
    ``fixed`` makes the objective (nearly) hierarchical: vehicles first, then distance."""
    rows = []
    cap = veh = None
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    name = lines[0]
    for i, l in enumerate(lines):
        if l.upper().startswith("NUMBER"):
            veh, cap = map(float, lines[i + 1].split()[:2])
        if l.upper().startswith("CUST"):
            for r in lines[i + 1:]:
                tok = r.split()
                if tok and tok[0].isdigit():
                    rows.append(list(map(float, tok)))
            break
    a = np.array(rows)
    if n is not None:
        a = a[: n + 1]
    xy = a[:, 1:3]
    dem, ready, due, serv = a[:, 3], a[:, 4], a[:, 5], a[:, 6]
    D = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    vt = VehicleType("truck", cap, fixed, 1.0, 0.0, 0.0)
    nv = n_vehicles or int(veh)
    slots = [Slot(depot=0, vt=0, start=0, end=0, t0=0.0, vid=i) for i in range(nv)]
    P = Problem(D, D, dem, ready, due, serv, list(range(1, len(a))), [vt], slots,
                depots=[0], horizon=due[0], coords=xy, names=[name], lam=0.0)
    return P


def summarize(sol):
    """(vehicles used, total distance) of a solution."""
    used = [r for r in sol.routes if r.mid]
    return len(used), sum(r.dist for r in used)
