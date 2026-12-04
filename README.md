# Dynamic vehicle routing and multi-echelon optimizer

A routing solver written in Python for a small city-logistics problem: a regional DC feeds urban hubs by
trunk truck, and vans (diesel and electric) deliver from the hubs inside customer time windows. It handles
VRPTW, zero-emission zones, load-dependent CO2 with a carbon price, and re-planning when new orders arrive
during the day. Results are shown on a Leaflet dashboard (`web/dashboard_randstad.html`, `web/dashboard_milan.html`).

Live demo: [Milan](https://aadi-11122004.github.io/dynamic-vehicle-routing/) | [Randstad](https://aadi-11122004.github.io/dynamic-vehicle-routing/randstad.html)

All scenario data is synthetic. Customers are scattered around real city centres, and the costs and emission
factors are rough orders of magnitude. The solver itself is checked against the public Solomon benchmark.

## Results

### Solver on Solomon instances

100 customers, 20 s per method, one core. Best-known values are from SINTEF.

| Instance | Best known (veh / dist) | ALNS | Tabu Search | OR-Tools GLS |
|---|---|---|---|---|
| C101 | 10 / 828.94 | 10 / 828.94 (0.00%) | 10 / 828.94 | 10 / 828.94 |
| C201 | 3 / 591.56 | 3 / 591.56 (0.00%) | 3 / 591.56 | 3 / 591.56 |
| R101 | 19 / 1650.80 | 19 / 1655.58 (+0.29%) | 19 / 1718.90 | no solution in 20 s |
| R102 | 17 / 1486.12 | 17 / 1488.91 (+0.19%) | 18 / 1489.64 | no solution in 20 s |
| R201 | 4 / 1252.37 | 4 / 1253.26 (+0.07%) | 4 / 1291.65 | 4 / 1313.03 |
| RC101 | 14 / 1696.95 | 15 / 1637.50 | 16 / 1902.18 | no solution in 20 s |
| RC102 | 12 / 1554.75 | 13 / 1510.85 | 14 / 1537.59 | 14 / 1513.64 |
| RC201 | 4 / 1406.94 | 4 / 1423.25 (+1.16%) | 4 / 1537.28 | 4 / 1551.93 |

On RC101 and RC102 the ALNS uses one vehicle more than the best-known fleet but covers less distance, since
it minimises 1000 x vehicles + distance rather than the fleet size alone. "No solution" only means that my
OR-Tools setup (PATH_CHEAPEST_ARC, guided local search, default parameters) found nothing feasible within the
time limit. It says nothing about OR-Tools in general. Every solution is re-checked by a separate verifier
(`dvr/verify.py`).

### Cost vs carbon (Randstad scenario)

90 customers, 3 hubs, zero-emission zones around three city centres. The plans stay the same over wide ranges
of the carbon price lambda, so the frontier only has a few distinct points.

| Design | lambda (EUR/kg) | Cost | CO2 | Fleet |
|---|---|---|---|---|
| Two-echelon | 0 - 3 | 2,215 | 289 kg | 3 diesel + 3 EV, 2 trunk trucks |
| Two-echelon | 5 - 12 | 2,423 | 237 kg | 2 diesel + 5 EV |
| Two-echelon | 20 | 2,886 | 204 kg | 1 diesel + 8 EV |
| Direct from DC | 0 - 12 | 2,270 | 173 kg | 3 diesel + 6 EV |
| Direct from DC | 20 | 2,482 | 156 kg | 3 diesel + 7 EV |

With these parameters the two-echelon design is about 2.5% cheaper, but direct delivery with electric vans
emits roughly 40% less CO2 because the trunk-truck legs are carbon heavy. That depends on the emission factors
and EV range I assumed, so read it as an example of what the tool can compare.

### Dynamic re-planning

Two surges per day, +24 orders at 09:30 and +10 at 12:00, with hard time windows and no rejected orders. I
compared warm-started ALNS against plain regret-3 insertion of the new orders. The objective changed by
-18.7%, -3.4%, -21.4% and -14.1% over four random days. On the showcase day cost went from 3,978 to 3,278 EUR
and CO2 from 512 to 325 kg. The insertion baseline is deliberately simple.

### Milan version

| Milan (synthetic data) | |
|---|---|
| Two-echelon, lambda 0 - 0.25 | EUR 2,177, 293 kg CO2, 4 diesel + 2 EV |
| Two-echelon, lambda 0.5 - 5 | EUR 2,198, 250 kg CO2, 2 diesel + 4 EV |
| Two-echelon, lambda 8 - 20 | EUR 2,459, 217 kg CO2, 7 EV |
| Direct from DC (any lambda) | about EUR 1,310, but 13 low-emission-zone orders cannot be served because electric range is too short from a DC ~58 km away |
| Dynamic surges (4 random days) | -17.9%, -1.8%, -22.1%, -18.9% vs insertion only; no rejected orders, no time-window violations |

Here the hubs are the only feasible design for the zone customers, not just the cheaper or greener one.

To run it, set `DVR_REGION=milan` and `DVR_RESULTS=results_milan` (on Windows use `set`) before the scripts. The DC
sits in the Lodi-Piacenza corridor, there are three hubs around Milan, and customers are spread over Milan,
Monza, Sesto San Giovanni, Rho, Legnano, Pavia, Lodi, San Donato and Segrate. The 4.5 km zone around the centre
is modelled as EV-only, which is a deliberate stress test: the real Area B / Area C rules restrict some
vehicles rather than banning every non-electric one. Average speed is 30 km/h. Results are in `results_milan/`
and the dashboard is `web/dashboard_milan.html`.

## Method

The objective is `sum over routes [F_k + c_k*dist + lambda*CO2] + sum over hubs trunk(load_h)`, subject to
capacity, hard time windows, EV range, zero-emission zones and a return deadline. Emissions depend on load:
`CO2 = sum over arcs d_ij * (e0 + (e1 - e0) * load_ij / Q_k)`. The number of trunk trucks per hub is
ceil(load / Q).

- ALNS (Ropke and Pisinger 2006) with simulated-annealing acceptance and adaptive operator weights. Destroy
  operators: random, worst, Shaw, route, hub, re-cluster by nearest hub. Repair: greedy, regret-2, regret-3.
- Insertions are evaluated in O(1) with forward arrival times, latest-arrival slack (Savelsbergh 1992), suffix
  loads and prefix distances. That gives exact feasibility and the exact cost change, including the CO2 term.
  The tests compare these deltas with a full recompute.
- Vehicle types are assigned to routes with the Hungarian algorithm. Which hubs to open is handled by a
  multi-start over hub subsets, because local moves alone kept getting stuck with a single hub.
- Tabu Search (relocate and swap, attribute tabu list, aspiration) and OR-Tools are included as baselines.
- The dynamic simulator (`dvr/dynamic.py`) freezes what has been executed plus each van's next committed stop,
  rebuilds a sub-problem with vans starting from those points (remaining battery, on-board load), inserts the
  new orders and re-optimises.

## Assumptions and limits

- Road distance is 1.3 x the great-circle distance at 40 km/h. Lines on the map are straight, not road geometry.
- Surge items can be replenished at the hubs by express trunk trips, which are charged. Vans already on the
  road serve surge orders from buffer stock within capacity.
- Planned customers keep their hub, and a van cannot be diverted from the stop it is driving to.
- No recharging, fixed fleet, single-day horizon.
- Pure Python. It is fast enough for about 100 customers; much larger instances would need the core ported
  to something compiled.

## Running it

```
pip install -r requirements.txt
python -m pytest -q tests
python scripts/run_benchmark.py
python scripts/run_pareto.py
python scripts/run_pareto2.py
python scripts/run_dynamic.py
python scripts/build_dashboard.py
```

`build_dashboard.py` writes `dashboard.html` into the results folder. It needs an internet connection for the map tiles.
`run_benchmark.py` expects the Solomon files in `data/solomon`.

## Possible extensions

Stochastic travel times or demand, recharging stops and time-of-use tariffs, a MILP formulation with
branch-and-price bounds for small instances, order rejection in the rolling horizon, and real road geometry
through OSRM.

## References

- Solomon (1987), Operations Research 35(2)
- Ropke and Pisinger (2006), Transportation Science 40(4)
- Shaw (1998), CP'98
- Savelsbergh (1992), ORSA Journal on Computing
- Glover (1989), ORSA Journal on Computing
- Pillac et al. (2013), EJOR 225(1), "A review of dynamic vehicle routing problems"
- Crainic et al. (2009), two-echelon distribution systems

Solomon instance files come from github.com/dietmarwo/VRPTW (MIT). Leaflet 1.9.4 (BSD-2) is bundled in `web/`.
