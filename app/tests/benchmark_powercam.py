"""Offline checks of the STEP files used by PowerCAM. No live session or STEP writes."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import re
import time

from semiface import load_params
from semiface.model_cache import PreparedModels
from semiface.session import Session
from semiface.insert_pocket import find_insert_seeds
from semiface.slide_search import find_slide_seeds
from semiface.seed_search import find_runner_start, find_runner_seeds

ROOT = Path(__file__).resolve().parents[4]
M = ROOT / "模具"
CASES = {
    "CC54": ROOT / "gu/CC54-CO1上色.step",
    "CB82": M / "塑胶模具-CB82-CA2/塑胶模具-CB82-CA2-全部上色.step",
    "CC08": M / "塑胶模具-CC08-CO1/塑胶模具-CC08-CO1-全部上色.step",
    "Battery": ROOT / "gu/1201/featrec_v0.8.2/featrec_pkg/model/color/Battery_Original_715_PowerMill.step",
    "CB74": M / "塑胶模具-CB74-CA2/倒角测试/CB74-CA2-倒角待识别.step",
    "CB78": M / "塑胶模具-CB78-CA1/塑胶模具-CB78-CA1-全部上色.step",
    "CX004": M / "工艺库/分模图/流道/CX-004-A1C1.step",
}
RGB = {(255,128,128): "流道", (51,51,102): "避空面", (255,128,0): "排气口",
       (0,255,153): "虎口", (0,200,200): "行位槽", (0,128,0): "镶件位",
       (255,190,71): "倒角", (255,200,128): "水口"}


def style_labels(path):
    data = path.read_bytes()
    rgb = {}
    links = {}
    for ent, kind, text in re.findall(rb"#(\d+)\s*=\s*(COLOUR_RGB|PRESENTATION_STYLE_ASSIGNMENT|SURFACE_STYLE_\w+|SURFACE_SIDE_STYLE|FILL_AREA_STYLE(?:_COLOUR)?)\s*\(([^;]*)\);", data):
        if kind == b"COLOUR_RGB":
            rgb[ent] = tuple(round(float(x)*255) for x in text.rsplit(b",",3)[-3:])
        else:
            links[ent] = re.findall(rb"#(\d+)", text)
    def color(k, depth=0):
        if k in rgb:
            return rgb[k]
        if depth < 10:
            for j in links.get(k, []):
                c = color(j, depth+1)
                if c:
                    rgb[k] = c
                    return c
    for k, ent in re.findall(rb"STYLED_ITEM\('[^']*',\(#(\d+)\),#(\d+)\);", data):
        if color(k) in RGB:
            yield int(ent), RGB[color(k)]


def reference(case, m):
    path = CASES[case]
    gold = defaultdict(set)
    if case == "Battery":
        src = Path(__file__).parent / "battery_box"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == json.loads((src/"face_id_mapping.json").read_text("utf8"))["current_step"]["sha256"]
        with (src/"evaluation/battery_faces.csv").open(encoding="utf-8-sig") as f:
            for row in list(csv.reader(f))[1:]:
                gold[row[1]].add(int(row[0]))
        return gold
    if case == "CB74":
        ctx = json.loads(path.with_suffix(".chamfer-context.json").read_text("utf8"))
        assert ctx["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        entries = [(ent,k) for k, group in ctx["labels"].items() for ent in group]
    elif path.with_suffix(".csv").exists():
        with path.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            entries = [(int(r[1]), k) for r in list(csv.reader(f))[1:] for k in r[-1].split("、") if k and r[1].isdigit()]
    else:
        entries = style_labels(path)
    by_step = defaultdict(list)
    for i, f in m.faces.items():
        by_step[f.step_face_id].append(i)
    for ent, k in entries:
        gold[{"避空位":"避空面","倒角面":"倒角"}.get(k,k)].update(by_step[ent])
    return gold


def seeds_for_runner(m, gold, case):
    if case == "CC54":
        return [1073, 343, 3409, 2914, 3518]
    if case == "Battery":
        return [516]
    unseen = set(gold)
    seeds = []
    while unseen:
        queue = [unseen.pop()]
        for i in queue:
            for n in m.neighbors(i):
                if n in unseen:
                    queue.append(n)
                    unseen.remove(n)
        seeds.append(max(queue,key=lambda i:(m.faces[i].area,-i)))
    return sorted(seeds,key=lambda i:(-m.faces[i].area,i))[:8]


def run(case, folder, focus):
    params = load_params()
    start = time.perf_counter()
    m = PreparedModels(disk_cache=True,max_disk=12).get(str(CASES[case]),params)
    elapsed = time.perf_counter()-start
    gold = reference(case,m)
    rows = []
    print(case,len(m.faces),round(elapsed,2),{k:len(gold[k]) for k in RGB.values()},flush=True)
    report = dict(version=params["rule_version"],case=case,faces=len(m.faces),load=elapsed,
                  gold={k:sorted(v) for k,v in gold.items() if k in RGB.values()},runs=rows)
    def trial(feature, mode, fn):
        session = Session(m,params)
        t = time.perf_counter()
        row = dict(feature=feature,mode=mode)
        try:
            selected, got, extras = fn(session)
            row.update(seeds=selected,got=sorted(set(got)),**extras)
        except ValueError as e:
            row.update(error=str(e),got=[])
        row["ms"] = round(1000*(time.perf_counter()-t),1)
        target = gold[feature]
        got = set(row["got"])
        if target:
            row.update(tp=len(target & got),fp=len(got-target),fn=len(target-got))
        rows.append(row)
        print(case,feature,mode,row["ms"],len(got),row.get("tp"),row.get("fp"),row.get("error",""),flush=True)
        (folder/(case+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=1),"utf8")

    def runner(s):
        seed = find_runner_start(m,params)
        found = find_runner_seeds(m,seed,params)
        seeds = [seed]+[x["face"] for x in found["candidates"] if x["face"]!=seed]
        v=s.expand_global_runners(seed,seeds)
        return seeds,set(v["paint_faces"])-set(v["passed_faces"]),dict(errors=v["errors"], groups=len(v["groups"]))
    def click(s):
        v=s.grow(i,"流道",True)
        return [i],set(v["paint_faces"])-set(v["passed_faces"]),dict(warnings=v["gate_warnings"],follow=len(v["followups"]))
    def clearance(s):
        found=s.find_clearance_seeds()
        v=s.grow_clearances(found["seeds"])
        return found["seeds"],v["paint_faces"],dict(primary=v["attributes"].get("primary_vent_candidates"),follow=v["followups"])
    def seats(s):
        search, expand = {"行位槽":(find_slide_seeds,s.expand_global_slides),
                          "镶件位":(find_insert_seeds,s.expand_global_inserts)}[k]
        r=search(m,None,params,{})
        start=r["reference"]["face"]
        seeds=[start]+[c["face"] for c in r["candidates"] if c.get("confidence","high")=="high" and c["face"]!=start]
        v=expand(start,seeds)
        return seeds,v["paint_faces"],dict(errors=v["errors"])
    if not focus or focus=="流道":
        trial("流道","auto",runner)
        for i in seeds_for_runner(m,gold["流道"],case):
            trial("流道",str(i),click)
    if not focus or focus=="避空面":
        trial("避空面","auto",clearance)
        if rows[-1].get("follow"):
            def vents(s):
                found=s.find_clearance_seeds()
                source=s.grow_clearances(found["seeds"])
                assert s.confirm()["status"] == "saved"
                batch=s.grow_followups_batch("排气口")
                saved=s.confirm_batch_all()
                faces={i for r in saved["records"] for i in r["paint_face_ids"]}
                assert faces.isdisjoint(source["paint_faces"])
                return [v["seed_face"] for v in source["followups"]],faces,dict(
                    groups=saved["count"],errors=batch["errors"],skipped=saved.get("skipped",[]))
            trial("排气口","linked",vents)
    if not focus:
        for k in ("行位槽","镶件位"):
            trial(k,"auto",seats)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("cases",nargs="*")
    ap.add_argument("--focus")
    args=ap.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    for case in args.cases or CASES:
        run(case,args.folder,args.focus)
