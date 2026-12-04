import sys, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("DVR_RESULTS", ROOT + "/results")
sys.path.insert(0, ROOT)
from dvr.scenario import CITIES, ZE_CITIES, REGION_TITLE, REGION_BOUNDS, REGION, SPEED_KMH
R = RES
par = json.load(open(f"{R}/pareto.json"))["pareto"]
extra = json.load(open(f"{R}/pareto_2e_extra.json")) if os.path.exists(f"{R}/pareto_2e_extra.json") else []
two = {p["lam"]: p for p in par}
for p in extra:   # keep, per lambda, the plan with the lower priced objective
    q = two.get(p["lam"])
    if q is None or p["cost"] + p["lam"] * p["co2"] < q["cost"] + q["lam"] * q["co2"] - 1e-9:
        two[p["lam"]] = p
for p in two.values():
    p["mode"] = "two-echelon"
two = sorted(two.values(), key=lambda p: p["lam"])
# keep one point per distinct plan (collapse identical consecutive lambdas into the first, remember range)
def dedupe(ps):
    out = []
    for p in ps:
        if out and abs(out[-1]["cost"] - p["cost"]) < 2 and abs(out[-1]["co2"] - p["co2"]) < 2:
            out[-1].setdefault("lam_to", p["lam"]); out[-1]["lam_to"] = p["lam"]; continue
        out.append(p)
    return out
two = dedupe(two)
one = dedupe(sorted(json.load(open(f"{R}/pareto_1e.json")), key=lambda p: p["lam"]))
for p in two + one:
    p.setdefault("hubs", [])
show = json.load(open(f"{R}/dynamic_show.json"))
data = dict(
    region=dict(name=REGION_TITLE, bounds=REGION_BOUNDS, key=REGION, speed=SPEED_KMH,
        note=('Milan Area B / Area C restrict some vehicles rather than banning all non-electric ones; modelling them as EV-only is a deliberate stress test.' if REGION == 'milan' else '')),
    scen=show["scenario"], pareto2e=two, pareto1e=one,
    dyn=dict(strategies=show["strategies"], static=show["static"]),
    dynKpis=json.load(open(f"{R}/dynamic_kpis.json")),
    bench=json.load(open(f"{R}/benchmark.json")),
    cities=[dict(n=c[0], lat=c[1], lon=c[2], r=c[4] * 111, ze=ZE_CITIES.get(c[0])) for c in CITIES])
# strip heavy fields not used by the page
for s in data["dyn"]["strategies"].values():
    for e in s["events"]:
        e.pop("before", None); e.pop("after", None)
data["dyn"].pop("static")
js = json.dumps(data, separators=(",", ":"), default=float)
tpl = open(f"{ROOT}/web/template.html").read()
css = open(f"{ROOT}/web/leaflet.css").read()
lj = open(f"{ROOT}/web/leaflet.js").read()
def build(tiles):
    return (tpl.replace("/*LEAFLET_CSS*/", css).replace("/*LEAFLET_JS*/", lj.replace("</script>", "<\\/script>"))
            .replace("/*DATA*/", js).replace("/*TILES*/", "true" if tiles else "false"))
open(f"{RES}/dashboard.html", "w").write(build(True))
open(f"{RES}/dashboard_artifact.html", "w").write(build(False))
print(len(js) // 1024, "KB data;", len(two), "2E pts;", len(one), "1E pts")
