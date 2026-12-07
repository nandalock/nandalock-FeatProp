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
