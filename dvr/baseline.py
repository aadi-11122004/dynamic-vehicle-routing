"""Google OR-Tools routing baseline for the single-depot homogeneous VRPTW."""
from __future__ import annotations
import time
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

SCALE = 100


def solve_ortools(P, time_limit=20, metaheuristic="GLS", seed=0):
    n = P.n
    D = [[int(round(P.Dl[i][j] * SCALE)) for j in range(n)] for i in range(n)]
    nv = len(P.slots)
    depot = P.depots[0]
    mgr = pywrapcp.RoutingIndexManager(n, nv, depot)
    rt = pywrapcp.RoutingModel(mgr)

    def dist_cb(i, j):
        return D[mgr.IndexToNode(i)][mgr.IndexToNode(j)]
    cb = rt.RegisterTransitCallback(dist_cb)
    rt.SetArcCostEvaluatorOfAllVehicles(cb)
    rt.SetFixedCostOfAllVehicles(int(P.vtypes[0].fixed * SCALE))

    def time_cb(i, j):
        a, b = mgr.IndexToNode(i), mgr.IndexToNode(j)
        return int(round((P.Tl[a][b] + P.serv[a]) * SCALE))
    tcb = rt.RegisterTransitCallback(time_cb)
    H = int(P.horizon * SCALE)
    rt.AddDimension(tcb, H, H, False, "Time")
    td = rt.GetDimensionOrDie("Time")
    for node in range(n):
        if node == depot:
            continue
        td.CumulVar(mgr.NodeToIndex(node)).SetRange(int(P.ready[node] * SCALE), int(P.due[node] * SCALE))
    for v in range(nv):
        td.CumulVar(rt.Start(v)).SetRange(0, H)
        td.CumulVar(rt.End(v)).SetRange(0, H)

    def dem_cb(i):
        return int(P.dem[mgr.IndexToNode(i)])
    dcb = rt.RegisterUnaryTransitCallback(dem_cb)
    rt.AddDimensionWithVehicleCapacity(dcb, 0, [int(P.vtypes[0].cap)] * nv, True, "Cap")
    prm = pywrapcp.DefaultRoutingSearchParameters()
    prm.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    prm.local_search_metaheuristic = (routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
                                      if metaheuristic == "GLS" else
                                      routing_enums_pb2.LocalSearchMetaheuristic.SIMULATED_ANNEALING)
    prm.time_limit.seconds = int(time_limit)
    t0 = time.time()
    sol = rt.SolveWithParameters(prm)
    wall = time.time() - t0
    if sol is None:
        return None
    routes = []
    for v in range(nv):
        idx = rt.Start(v)
        r = []
        while not rt.IsEnd(idx):
            node = mgr.IndexToNode(idx)
            if node != depot:
                r.append(node)
            idx = sol.Value(rt.NextVar(idx))
        if r:
            routes.append(r)
    dist = 0.0
    for r in routes:
        seq = [depot] + r + [depot]
        dist += sum(P.Dl[seq[k]][seq[k + 1]] for k in range(len(seq) - 1))
    return dict(vehicles=len(routes), distance=dist, routes=routes, wall=wall)
