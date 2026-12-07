"""Reproduce the face-by-face growth benchmark on the registered STEP fixtures."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from semiface import load_params
from semiface.features import FEATURE_TYPES
from semiface.geometry import load_model
from semiface.session import Session


HERE = Path(__file__).resolve().parent
MAPPING = json.loads((HERE / "face_id_mapping.json").read_text(encoding="utf-8"))["current_step"]
STEP = HERE.parents[4] / MAPPING["path"]
WORKBOOK = HERE / "电池盒_面颜色分类_当前面号.xlsx"
UNKNOWN = {"类别待确认", "未上色", "垂直面／避空面", "浅滩面／水口"}
COLOR_CLASSES = {"虎口": "虎口", "分型面": "分型面", "胶位面": "胶位面", "枕位面": "枕位面",
                 "流道": "流道", "水口": "圆形水口", "行位槽": "行位槽",
                 "碰穿面": "碰穿面", "平面排气口": "排气口"}


def read_labels(workbook):
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(workbook) as xlsx:
        sheet = ElementTree.fromstring(xlsx.read("xl/worksheets/sheet1.xml"))
        strings = []
        if "xl/sharedStrings.xml" in xlsx.namelist():
            root = ElementTree.fromstring(xlsx.read("xl/sharedStrings.xml"))
            strings = ["".join(t.text or "" for t in item.findall(".//x:t", ns)) for item in root]
    labels = {}
    for row in sheet.findall(".//x:sheetData/x:row", ns)[1:]:
        values = {}
        for cell in row:
            col = cell.attrib["r"].rstrip("0123456789")
            value = cell.findtext("x:v", namespaces=ns)
            kind = cell.get("t")
            if kind == "s":
                value = strings[int(value)]
            elif kind == "inlineStr":
                value = "".join(t.text or "" for t in cell.findall(".//x:t", ns))
            values[col] = value
        if "A" in values and "B" in values:
            face = int(values["B"])
            if face in labels:
                raise ValueError(f"Excel 重复面号 {face}")
            labels[face] = values["A"]
    return labels


def evaluate_case(model, params, feature, seed, *, labels=None, runner=False):
    s = Session(model, params)
    s.labels.update(labels or {})
    s.face_feature.update({n: "评估前置" for n in s.labels})
    result = {"type": feature, "seed": seed, "draft": [], "saved": [], "bridged_holes": [], "errors": []}
    try:
        if runner:
            s.grow(516, "流道")
            if s.confirm()["status"] != "saved":
                raise ValueError("前置流道未通过质量门")
        view = s.grow(seed, feature)
        result["draft"] = sorted((set(view["paint_faces"]) if feature == "虎口" else set(view["faces"])))
        result["errors"] = view["gate_errors"]
        confirmation = s.confirm()
        if confirmation["status"] == "saved":
            record = confirmation["record"]
            result["saved"] = sorted(record["paint_face_ids"] if feature == "虎口" else record["face_ids"])
            result["bridged_holes"] = sorted(record.get("bridged_hole_face_ids", []))
    except ValueError as error:
        result["errors"] = [str(error)]
    return result


def score(expected, predictions, eligible):
    expected, predictions = set(expected), set(predictions)
    predicted = predictions & eligible
    hit = expected & predicted
    extra = predicted - expected
    missed = expected - predicted
    return {"expected": len(expected), "scored": len(eligible), "hit": len(hit),
            "missing": sorted(missed), "extra": sorted(extra), "unscored": sorted(predictions - eligible),
            "precision": len(hit) / len(predicted) if predicted else None, "recall": len(hit) / len(expected),
            "accuracy": (len(eligible) - len(extra) - len(missed)) / len(eligible)}


def run(battery, labels, params):
    glue = {n: name for n, name in labels.items() if name == "胶位面"}
    vent = deepcopy(params)
    vent["features"]["排气口"]["depth_range"] = [0.02, 0.04]
    cases = []

    def add(feature, seeds, options=None, **kwargs):
        cases.extend(evaluate_case(battery, options or params, feature, seed, **kwargs) for seed in seeds)

    add("虎口", (537, 249))
    add("胶位面", (505, 441))
    add("分型面", (574,), labels=glue)
    add("枕位面", (117,), labels=glue)
    add("流道", (516,))
    add("孔", (373, 430))
    add("水口", (35, 30, 74, 100), runner=True)
    add("行位槽", (86,))
    add("碰穿面", (142,), labels=glue)
    add("平面排气口", (159, 198), vent, labels=glue)
    add("刻字", (3,))
    predictions = defaultdict(set)
    confirmed = defaultdict(set)
    for case in cases:
        predictions[case["type"]].update(case["draft"])
        confirmed[case["type"]].update(case["saved"])
        confirmed["孔"].update(case["bridged_holes"])
    scores = {}
    for feature, label in COLOR_CLASSES.items():
        expected = {n for n, name in labels.items() if name == label}
        # The top of a tiger mouth is painted by slope in this model.
        excluded = UNKNOWN | ({"平坦面"} if feature == "虎口" else set())
        eligible = {n for n, name in labels.items() if name not in excluded}
        scores[feature] = {stage: score(expected, groups[feature], eligible)
                           for stage, groups in (("draft", predictions), ("saved", confirmed))}
    holes = {213, 312, 373, 430}
    scores["孔"] = {"saved": score(holes, confirmed["孔"], set(labels))}
    return cases, predictions, confirmed, scores


def supplemental_cases(params):
    legacy = load_model(str(HERE.parent / "legacy" / "test_part.step"), params)
    small = load_model(str(HERE / "补充种子测试件.step"), params)
    trial = deepcopy(params)
    trial["features"]["排气口"]["depth_range"] = [0.08, 0.14]
    trial["features"]["避空面"]["offset_range"] = [0.08, 0.12]
    cases = []
    for model, feature, seed, expected, options, labels in (
        (legacy, "坑位", 14, {13, 14}, params, {}),
        (legacy, "镶件位", 74, set(range(73, 78)), params, {}),
        (small, "曲面排气口", 3, {2, 3}, trial, {4: "胶位面"}),
        (small, "避空面", 5, {5, 6}, trial, {}),
        (small, "配合位", 7, {7, 8}, params, {}),
    ):
        case = evaluate_case(model, options, feature, seed, labels=labels)
        case["model"] = Path(model.path).name
        case["face_count"] = len(model.faces)
        case["score"] = score(expected, case["saved"], set(model.faces))
        cases.append(case)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=Path, default=STEP)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.step.read_bytes()).hexdigest() != MAPPING["sha256"]:
        parser.error("STEP 校验值与当前面号的 Excel 版本不一致")
    labels, params = read_labels(args.workbook), load_params()
    model = load_model(str(args.step), params)
    if set(labels) != set(model.faces):
        parser.error("Excel 与 STEP 的面号集合不一致")
    cases, predictions, confirmed, scores = run(model, labels, params)
    supplemental = supplemental_cases(params)
    assert {c["type"] for c in cases + supplemental} == set(FEATURE_TYPES)
    shells = getattr(model, "small_shells", {})
    results = {"rule_version": params["rule_version"], "step_sha256": MAPPING["sha256"],
               "face_count": len(labels), "labels": dict(Counter(labels.values())),
               "shells": dict(Counter(k for s in shells.values() for k in s.kinds)),
               "cases": cases, "scores": scores, "supplemental": supplemental}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    with (args.output / "battery_faces.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("面号", "Excel 原色分类", "草稿特征", "确认特征", "小壳编号"))
        for face, label in sorted(labels.items()):
            writer.writerow((face, label, "、".join(f for f in FEATURE_TYPES if face in predictions[f]),
                             "、".join(f for f in FEATURE_TYPES if face in confirmed[f]),
                             "、".join(map(str, getattr(model.faces[face], "shell_ids", ())))))
    print(f"{params['rule_version']} · {len(labels)} faces · {len(cases) + len(supplemental)} cases")


if __name__ == "__main__":
    main()
