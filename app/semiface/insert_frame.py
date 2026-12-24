"""斜底安装座的临时测量坐标。只转换访问到的面，保留原始面号和拓扑。"""
from collections.abc import Mapping
from dataclasses import replace
from itertools import product
import math

import numpy as np

from .geometry import classify_slope
from .slide_groove import points_of, unit


def inclined_axis(f, params, reference=None):
    """只接受近似共面的安装底，排除近竖直侧壁和法向变化的曲面。"""
    if f.outer_wall or not len(f.tris) or not len(f.sample_normals):
        return None
    gp = params["geometry"]
    cfg = params["features"]["镶件位"]
    axis = unit(f.normal)
    if axis[2] < 0:
        axis = -axis
    if axis[2] <= math.sin(math.radians(cfg["wall_draft_deg"])):
        return None
    angle = inclination(axis)
    if angle <= 1e-8 or (reference is not None and abs(angle - reference) > cfg["tilt_similarity_deg"]):
        return None
    if (np.min(np.abs(f.sample_normals @ axis)) < math.cos(math.radians(gp["shell_angle_tol_deg"]))
            or np.ptp(points_of(f) @ axis) > gp["shell_distance_tol"]):
        return None
    return tuple(axis.tolist())


def inclination(axis):
    return math.degrees(math.acos(min(1., abs(axis[2]))))


class _Projected(Mapping):
    def __init__(self, source, project):
        self.source, self.project = source, project
        self.cache = {}

    def __iter__(self):
        return iter(self.source)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, key):
        if key not in self.cache:
            self.cache[key] = self.project(self.source[key])
        return self.cache[key]


def local_model(m, seed, axis, params):
    origin = m.faces[seed].centroid
    helper = (1., 0., 0.) if abs(axis[0]) < 1. else (0., 1., 0.)
    y = unit(np.cross(axis, helper))
    basis = np.column_stack((np.cross(y, axis), y, axis))

    def position(points):
        return (np.asarray(points) - origin) @ basis

    def face(f):
        tris, samples = position(f.tris), position(f.samples)
        pts = tris.reshape(-1, 3) if len(tris) else samples
        if not len(pts):
            pts = position(f.centroid)[None, :]
        normals = f.sample_normals @ basis
        nz = normals[:, 2] if len(normals) else np.array([f.normal @ basis[:, 2]])
        alpha = np.degrees(np.arcsin(np.clip(np.abs(nz), 0., 1.)))
        classes = [classify_slope(a, params["slope"]) for a in alpha]
        return replace(f, centroid=position(f.centroid), normal=f.normal @ basis,
                       samples=samples, sample_normals=normals, tris=tris,
                       bbox_min=pts.min(axis=0), bbox_max=pts.max(axis=0),
                       axis_dir=None if f.axis_dir is None else f.axis_dir @ basis,
                       axis_loc=None if f.axis_loc is None else position(f.axis_loc),
                       slope_alpha=alpha, slope_class=max(classes, key=classes.count),
                       slope_mixed=len(set(classes)) > 1,
                       facing_down=bool(nz.mean() < params["geometry"]["down_facing_nz"]))

    def edge(e):
        return replace(e, endpoints=tuple(tuple(position(p)) for p in e.endpoints))

    corners = position(list(product(*zip(m.bbox_min, m.bbox_max))))
    return replace(m, faces=_Projected(m.faces, face), topology_edges=_Projected(m.topology_edges, edge),
                   bbox_min=corners.min(axis=0), bbox_max=corners.max(axis=0))
