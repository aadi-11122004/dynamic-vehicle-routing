import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dvr.instances import load_solomon
from dvr.scenario import Scenario
from dvr.engine import construct, alns, Route
from dvr.verify import check_solution

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_solomon_feasible_and_near_optimal():
    P = load_solomon(f"{ROOT}/data/solomon/c101.txt")
    s, _ = alns(P, construct(P, 3), iters=1500, seed=1)
    assert check_solution(P, s)["ok"]
    assert sum(1 for r in s.routes if r.mid) <= 11


def test_insertion_delta_matches_full_recompute():
    """The O(1) insertion formula (incl. load-dependent CO2) must equal a full recompute."""
    sc = Scenario(n_customers=40, seed=3)
    P = sc.problem(lam=0.7)
    s = construct(P, 3)
    rng = random.Random(0)
    checked = 0
    for r in s.routes:
        if not r.mid:
            continue
        for u in P.customers:
            if u in r.mid:
                continue
            res = r.best_ins(u)
            if res is None:
                continue
            delta, pos = res
            new = r.try_cost(r.mid[:pos] + [u] + r.mid[pos:], r.vt)
            assert new is not None
            assert abs((new - r.cost) - delta) < 1e-6
            checked += 1
    assert checked > 10


def test_removal_gain_matches_recompute():
    sc = Scenario(n_customers=40, seed=3)
    P = sc.problem(lam=0.7)
    s = construct(P, 3)
    for r in s.routes:
        for pos in range(len(r.mid)):
            new = r.try_cost(r.mid[:pos] + r.mid[pos + 1:], r.vt)
            assert abs((r.cost - new) - r.removal_gain(pos)) < 1e-6


def test_scenario_solution_respects_zero_emission_zones():
    sc = Scenario(n_customers=50, seed=5)
    P = sc.problem(lam=0.5)
    s, _ = alns(P, None, iters=600, seed=1)
    c = check_solution(P, s)
    assert c["ok"] and not c["zone"]
