"""SemiFace 半自动面标注引擎。"""
from pathlib import Path

import yaml

PARAMS_PATH = Path(__file__).with_name("params.yaml")


def load_params(path: str | None = None) -> dict:
    with open(path or PARAMS_PATH, encoding="utf-8") as fh:
        params = yaml.safe_load(fh)
    if path:
        features = params.get("features", {})
        defaults = load_params()["features"]
        features["虎口"] = {**defaults["虎口"], **(features.get("虎口") or {})}
        features["刻字"] = {**defaults["刻字"], **(features.get("刻字") or {})}
        features["分型面"] = {**defaults["分型面"], **(features.get("分型面") or {})}
        side = defaults["分型面"]["runner_side"]
        custom = features["分型面"]["runner_side"]
        weights = custom.get("weights", {})
        # 旧版含胶位加分，整组切到新版量表，避免混入旧的 30 分连续性和 15 分面积。
        if "glue" in weights and "tangent" not in weights:
            weights = {}
        features["分型面"]["runner_side"] = {
            **side, **custom, "weights": {k: weights.get(k, v) for k, v in side["weights"].items()}}
        runner = features.setdefault("流道", {})
        for key in ("fragment_channel", "round_flow", "terminal_cap"):
            runner[key] = {**defaults["流道"][key], **(runner.get(key) or {})}
        runner["terminal_cap"]["weights"] = {
            **defaults["流道"]["terminal_cap"]["weights"],
            **(runner["terminal_cap"].get("weights") or {})}
        for key in ("flow_junction_reach", "junction_axis_gap_radius_ratio"):
            runner.setdefault(key, defaults["流道"][key])
        params.setdefault("layer_colors", {}).setdefault("排气口", [255, 128, 0])
        priority = params.setdefault("label_priority", [])
        if "排气口" not in priority:
            priority.insert(priority.index("避空面") if "避空面" in priority else len(priority), "排气口")
        # 外部旧参数文件可能没有局部试扩散和独立配对的参数。
        features["镶件位"] = {**defaults["镶件位"], **(features.get("镶件位") or {})}
        for name in ("weights", "tiger_weights", "open_seat", "through_seat", "retention",
                     "levels", "side_support", "insertability"):
            features["镶件位"][name] = {**defaults["镶件位"][name], **features["镶件位"][name]}
        retention = features["镶件位"]["retention"]
        retention["pusher_weights"] = {**defaults["镶件位"]["retention"]["pusher_weights"],
                                       **retention["pusher_weights"]}
        through = features["镶件位"]["through_seat"]
        through["weights"] = {**defaults["镶件位"]["through_seat"]["weights"], **through["weights"]}
        opening = features["镶件位"]["open_seat"]
        for key in ("slide_weights", "side_weights", "corner_weights"):
            opening[key] = {**defaults["镶件位"]["open_seat"][key], **opening[key]}
        clearance = features.setdefault("避空面", {})
        for key, value in defaults["避空面"].items():
            if isinstance(value, dict):
                clearance[key] = {**value, **(clearance.get(key) or {})}
            else:
                clearance.setdefault(key, value)
        defaults_chamfer = load_params().get("chamfer", {})
        if defaults_chamfer:
            params["chamfer"] = {**defaults_chamfer, **(params.get("chamfer") or {})}
        if "虎口" in features:
            tiger = features["虎口"]
            for key in ("lock_edge_dist", "lock_h_min", "lock_draft_min", "lock_draft_max"):
                tiger.setdefault(key, defaults["虎口"][key])
            scoring = tiger.setdefault("seed_scoring", {})
            for key, value in defaults["虎口"]["seed_scoring"].items():
                if isinstance(value, dict):
                    scoring[key] = {**value, **scoring.get(key, {})}
                else:
                    scoring.setdefault(key, value)
        for name, key in (("流道", "hole_to_runner_radius_ratio"),
                          ("流道", "profile_support_fraction"),
                          ("流道", "seed_min_wrap_deg"),
                          ("流道", "seed_profile_support_fraction"),
                          ("流道", "seed_min_lips"),
                          ("流道", "junction_axis_gap_radius_ratio"),
                          ("流道", "junction_group_max_faces"),
                          ("流道", "junction_max_path_radius"),
                          ("流道", "junction_wrap_tolerance_deg"),
                          ("流道", "junction_bridge_axis_gap_radius_ratio"),
                          ("流道", "seam_longitudinal_deg"),
                          ("流道", "seam_min_arc_deg"),
                          ("流道", "seam_open_nz"),
                          ("流道", "seam_bottom_tolerance_radius_ratio"),
                          ("流道", "seam_bend_tolerance_deg"),
                          ("流道", "attachment_lip_radius_ratio"),
                          ("流道", "attachment_inside_fraction"),
                          ("流道", "end_cap_arc_tolerance_ratio"),
                          ("流道", "end_cap_sphere_radius_ratio"),
                          ("水口", "product_area_ratio")):
            if name in features:
                features[name].setdefault(key, defaults[name][key])
    return params
