"""几何预处理（L0）：读取 STEP → 面属性 → 带边类型的邻接图 → 分组。

面编号约定：TopExp.MapShapes(shape, FACE) 的 1 起始索引。
PowerCAM 侧如果用的是别的编号，请用 /faces 接口返回的质心与采样点做对照。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import OCP.collections as C
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing, BRepBuilderAPI_Transform
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.Bnd import Bnd_Box
from OCP.GeomAbs import (GeomAbs_BSplineSurface, GeomAbs_Circle, GeomAbs_Cone,
                         GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus)
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec
from OCP.ShapeFix import ShapeFix_Face

from .hole_topology import HoleOpening, find_hole_openings
from .patches import COPLANAR, SmallShell, build_small_shells

_STYPE = {GeomAbs_Plane: "plane", GeomAbs_Cylinder: "cylinder", GeomAbs_Cone: "cone",
          GeomAbs_Sphere: "sphere", GeomAbs_Torus: "torus", GeomAbs_BSplineSurface: "bspline"}


@dataclass
class Face:
    id: int
    stype: str
    area: float
    centroid: np.ndarray
    normal: np.ndarray            # 面积加权平均外法向（指向空气侧）
    samples: np.ndarray           # (k,3) 采样点
    sample_normals: np.ndarray    # (k,3)
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    tris: np.ndarray              # (m,3,3) 三角网格（世界坐标）
    name: str = ""                # PowerMILL/STEP 曲面名（用于面身份匹配）
    step_face_id: int | None = None  # STEP ADVANCED_FACE 实体号（#134420）
    axis_dir: np.ndarray | None = None
    axis_loc: np.ndarray | None = None
    radius: float | None = None   # 圆柱半径 / 圆锥参考半径 / 圆环小半径 / 球半径
    major_radius: float | None = None
    semi_angle_deg: float | None = None
    wrap_deg: float | None = None
    concave: bool | None = None   # 回转面是否凹（法向指向轴线一侧，如孔、内圆角）
    fillet: bool = False
    slope_alpha: np.ndarray | None = None  # 每个采样点的“面与 Z 轴夹角”
    slope_class: str = ""
    slope_mixed: bool = False
    chamfer: bool = False
    facing_down: bool = False
    outer_wall: bool = False
    shell_ids: tuple[int, ...] = ()

    @property
    def nz(self) -> float:
        """采样法向 Z 分量的平均（不归一化：整圈回转面的水平分量相互抵消，不会被误判为朝上）。"""
        return float(np.mean(self.sample_normals[:, 2]))

    @property
    def zmin(self) -> float:
        return float(self.bbox_min[2])

    @property
    def zmax(self) -> float:
        return float(self.bbox_max[2])


@dataclass
class Edge:
    a: int
    b: int
    etype: str        # convex / concave / tangent
    bend_deg: float   # 两侧法向夹角，0 = 光顺
    length: float
    edge_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class TopologyEdge:
    faces: tuple[int, ...]
    vertex_ids: tuple[int, ...]
    endpoints: tuple[tuple[float, ...], ...]
    length: float
    etype: str | None
    bend_deg: float | None
    circle_radius: float | None = None
    closed: bool = False


@dataclass
class Model:
    path: str
    faces: dict[int, Face]
    edges: dict[tuple[int, int], Edge]
    adj: dict[int, list[int]]
    coaxial: dict[int, int] = field(default_factory=dict)        # face -> 同轴组号
    coaxial_groups: dict[int, list[int]] = field(default_factory=dict)
    bbox_min: np.ndarray | None = None
    bbox_max: np.ndarray | None = None
    total_area: float = 0.0
    shape: object = None
    sew_info: dict = field(default_factory=dict)
    name_info: dict = field(default_factory=dict)
    step_face_map: dict[int, int] = field(default_factory=dict)  # 仅唯一对应的实体
    step_face_groups: dict[int, tuple[int, ...]] = field(default_factory=dict)
    hole_openings: tuple[HoleOpening, ...] = ()
    hole_support_faces: frozenset[int] = frozenset()
    topology_edges: dict[int, TopologyEdge] = field(default_factory=dict)
    topology_edge_zmin: dict[int, float] = field(default_factory=dict)
    face_boundary_edges: dict[int, tuple[int, ...]] = field(default_factory=dict)
    small_shells: dict[int, SmallShell] = field(default_factory=dict)
    topo_faces: dict[int, object] = field(default_factory=dict, repr=False)
    orientation: dict = field(default_factory=dict)

    def edge(self, a: int, b: int) -> Edge:
        return self.edges[(min(a, b), max(a, b))]

    def neighbors(self, f: int) -> list[int]:
        return self.adj.get(f, [])

    def face_for_step(self, step_face_id: int) -> int | None:
        """仅返回唯一面。拆分面请用 faces_for_step。"""
        return self.step_face_map.get(int(step_face_id))

    def faces_for_step(self, step_face_id: int) -> tuple[int, ...]:
        return self.step_face_groups.get(int(step_face_id), ())

    def shells_for(self, f: int, kind: str | None = None) -> tuple[SmallShell, ...]:
        return tuple(self.small_shells[i] for i in self.faces[f].shell_ids
                     if kind is None or kind in self.small_shells[i].kinds)

    def area_of(self, f: int) -> float:
        shells = self.shells_for(f, COPLANAR)
        return shells[0].area if shells else self.faces[f].area

    def shell_component(self, f: int, kind: str, allowed=None) -> tuple[int, ...]:
        """Members reachable through eligible faces, including the entry face."""
        shells = self.shells_for(f, kind)
        if not shells:
            return (f,)
        members = set(shells[0].faces)
        seen, pending = {f}, [f]
        for face in pending:
            for neighbor in self.neighbors(face):
                if neighbor in members and neighbor not in seen and (allowed is None or allowed(neighbor)):
                    seen.add(neighbor)
                    pending.append(neighbor)
        return (f, *sorted(seen - {f}))

    def same_shell(self, a: int, b: int, kind: str) -> bool:
        return any(b in shell.faces for shell in self.shells_for(a, kind))


# ------------------------------------------------------------------ 工具函数
def _v(p) -> np.ndarray:
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _face_normal(face, u, v) -> tuple[np.ndarray, np.ndarray]:
    g = BRepGProp_Face(face)
    p, n = gp_Pnt(), gp_Vec()
    g.Normal(u, v, p, n)          # 已计入面方向（指向材料外）
    return _v(p), _unit(_v(n))


def slope_alpha_deg(n: np.ndarray, pull=np.array([0, 0, 1.0])) -> float:
    """面与 Z 轴夹角：90° − 法向与 Z 轴夹角（取绝对值，0=垂直，90=水平）。"""
    c = abs(float(np.dot(_unit(n), pull)))
    return 90.0 - math.degrees(math.acos(min(1.0, c)))


def classify_slope(alpha: float, sp: dict) -> str:
    # v0.2 区间：垂直 [0,0.1)、陡峭 [0.1,20)、浅滩 [20,89)、平坦 [89,90]。
    if alpha < sp["vertical_max"]:
        return "垂直面"
    if alpha < sp["steep_max"]:
        return "陡峭面"
    if alpha < sp["shallow_max"]:
        return "浅滩面"
    return "平坦面"


def _read_step(path: str):
    reader = STEPControl_Reader()
    if reader.ReadFile(path) != IFSelect_RetDone:
        raise ValueError(f"无法读取 STEP：{path}")
    reader.TransferRoots()
    return reader


def load_step(path: str):
    return _read_step(path).OneShape()


# ------------------------------------------------------------------ 主流程
def build_model(shape, params: dict, path: str = "") -> Model:
    gp = params["geometry"]
    pull = _unit(np.array(params.get("pull_direction", [0, 0, 1]), dtype=float))
    shape, fmap, sew_info = _sew(shape, gp)
    BRepMesh_IncrementalMesh(shape, gp["mesh_deflection"], False, 0.3, True)
    faces: dict[int, Face] = {}
    topo_faces = {}
    for i in range(1, fmap.Size() + 1):
        f = TopoDS.Face(fmap.FindKey(i))
        topo_faces[i] = f
        faces[i] = _face_info(i, f, gp, pull, params["slope"])

    # 邻接与边类型
    emap = C.IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, emap)
    edge_ori, face_edge_counts = _face_edges(topo_faces, emap)
    vertices = C.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    topology_edges = {}
    topology_edge_zmin = {}
    edges: dict[tuple[int, int], Edge] = {}
    for ei in range(1, emap.Size() + 1):
        e = TopoDS.Edge(emap.FindKey(ei))
        if BRep_Tool.Degenerated_s(e):
            continue
        anc = tuple(sorted({fmap.FindIndex(x) for x in emap.FindFromIndex(ei)} - {0}))
        ends = tuple(v for v in (TopExp.FirstVertex_s(e), TopExp.LastVertex_s(e)) if not v.IsNull())
        info = None
        if len(anc) == 2:
            a, b = anc
            info = _edge_info(e, topo_faces[a], topo_faces[b], edge_ori.get((ei, a)), gp)
        zmin = None
        circle_radius = None
        closed = len(ends) == 2 and ends[0].IsSame(ends[1])
        try:
            curve = BRepAdaptor_Curve(e)
            if curve.GetType() == GeomAbs_Circle:
                circle_radius = float(curve.Circle().Radius())
            if len(anc) == 2:
                zmin = _edge_min_z(curve)
            length = info[2] if info else _edge_length(curve)
        except (RuntimeError, ValueError):
            length = info[2] if info else 0.0
        if zmin is not None:
            topology_edge_zmin[ei] = zmin
        topology_edges[ei] = TopologyEdge(
            anc, tuple(vertices.Add(v) for v in ends),
            tuple(tuple(_v(BRep_Tool.Pnt_s(v))) for v in ends),
            length, info[0] if info else None, info[1] if info else None,
            circle_radius, closed,
        )
        if info is None:
            continue
        key = (a, b)
        if key in edges:                  # 两面多条边：取更“尖”的类型，累计长度
            old = edges[key]
            if old.etype == "tangent" and info[0] != "tangent":
                old.etype, old.bend_deg = info[0], info[1]
            old.length += info[2]
            old.edge_ids += (ei,)
        else:
            edges[key] = Edge(a, b, info[0], info[1], info[2], (ei,))
    adj: dict[int, list[int]] = {i: [] for i in faces}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    m = Model(path=path, faces=faces, edges=edges, adj=adj, shape=shape, topo_faces=topo_faces)
    m.topology_edges = topology_edges
    m.topology_edge_zmin = topology_edge_zmin
    m.face_boundary_edges = {
        f: tuple(sorted(i for i, count in face_edge_counts[f].items() if i in topology_edges and count == 1))
        for f in faces
    }
    m.sew_info = sew_info
    allmin = np.min([f.bbox_min for f in faces.values()], axis=0)
    allmax = np.max([f.bbox_max for f in faces.values()], axis=0)
    m.bbox_min, m.bbox_max = allmin, allmax
    m.total_area = float(sum(f.area for f in faces.values()))
    _mark_fillets(m, gp)
    _mark_outer(m, gp)
    _coaxial_groups(m, gp)
    m.hole_openings = find_hole_openings(m, topo_faces, emap, params)
    m.hole_support_faces = frozenset(f for h in m.hole_openings for f in h.support_faces)
    build_small_shells(m, topo_faces, emap, params, pull)
    return m


def _auto_orient(shape, params: dict):
    """按两侧支撑面积、近水平整面和局部细节判定加工侧。仅变换内存中的几何。"""
    gp = params.get("geometry", {})
    info = {"enabled": bool(gp.get("auto_orient", True)), "flipped": False}
    if not info["enabled"]:
        return shape, info
    flat_nz = float(gp.get("auto_orient_flat_nz", 0.98))
    z_tol = float(gp.get("auto_orient_z_tol", 0.5))
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box, False)
    if box.IsVoid():
        info["reason"] = "empty_shape"
        return shape, info
    zmin = float(box.CornerMin().Z())
    zmax = float(box.CornerMax().Z())
    center_z = 0.5 * (zmin + zmax)
    thickness = zmax - zmin
    if thickness <= 2 * z_tol:
        info["reason"] = "thin_or_ambiguous"
        return shape, info
    band = max(z_tol, thickness * float(gp.get("auto_orient_band", 0.08)))
    support = [0., 0.]
    largest = [0., 0.]
    detail = [0., 0.]
    best = None
    index = 0
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        index += 1
        face = TopoDS.Face(explorer.Current())
        surf = BRepAdaptor_Surface(face)
        # 每张面只算一次。跨越上下两侧的模框立壁几乎不参与投票。
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area = abs(float(props.Mass()))
        z = float(props.CentreOfMass().Z())
        side = int(z > center_z)
        horizontal = (surf.GetType() == GeomAbs_Plane and
                      abs(surf.Plane().Axis().Direction().Z()) >= flat_nz)
        if horizontal:
            if best is None or area > best["area"]:
                best = {"face": index, "area": area, "z": z}
            if abs(z - (zmax if side else zmin)) <= band:
                support[side] += area
                largest[side] = max(largest[side], area)
        if not horizontal or abs(z - (zmax if side else zmin)) > band:
            detail[side] += math.sqrt(area) * abs(z - center_z) / thickness
        explorer.Next()
    info["model_center_z"] = center_z
    if best:
        info.update(flat_face=best["face"], flat_area=best["area"], flat_z=best["z"])
    def balance(values):
        return (values[1] - values[0]) / sum(values) if sum(values) else 0.
    # 上侧支撑面越宽、下侧几何越丰富，越可能需要翻转。按投影外框归一，
    # 防止单个小孔底成为唯一大平面，把整件模型翻过来。
    span = box.CornerMax().X() - box.CornerMin().X()
    footprint = span * (box.CornerMax().Y() - box.CornerMin().Y())
    coverage = min(1., sum(support) / footprint) if footprint > 0 else 0.
    score = coverage * (0.45 * balance(support) + 0.20 * balance(largest)) - 0.35 * balance(detail)
    margin = float(gp.get("auto_orient_margin", 0.12))
    info.update(support_areas=support, detail_scores=detail, flip_score=score)
    if score > margin:
        transform = gp_Trsf()
        transform.SetRotation(
            gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0)), math.pi)
        shape = BRepBuilderAPI_Transform(shape, transform, True).Shape()
        info["flipped"] = True
        info["reason"] = "back_on_positive_z"
    else:
        info["reason"] = "back_on_negative_z" if score < -margin else "ambiguous_keep_original"
    return shape, info


def load_model(path: str, params: dict) -> Model:
    # Local import: step_names uses Face/Model only for type checking.
    from .step_names import attach_step_face_names, read_transferred_step_faces

    reader = _read_step(path)
    shape = reader.OneShape()
    original_faces = C.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapes_s(shape, TopAbs_FACE, original_faces)
    transferred = None
    transfer_error = ""
    try:
        transferred = read_transferred_step_faces(path, reader, original_faces)
    except Exception as exc:
        transfer_error = f"{type(exc).__name__}: {exc}"
    # _sew preserves the imported face indexes, including when it falls back.
    del reader
    shape, orientation = _auto_orient(shape, params)
    m = build_model(shape, params, path)
    m.orientation = orientation
    name_info = attach_step_face_names(m, path, transferred=transferred)
    name_info["orientation"] = orientation
    if transfer_error:
        name_info["transfer_error"] = transfer_error
    return m


def _repair_sewn_faces(sewn, fmap):
    """repair faces whose wire was broken by sewing tiny edges.

    Some STEP faces contain sub-tolerance edges; BRepBuilderAPI_Sewing can leave
    an edge without curve geometry in the sewn wire, which makes BRepGProp report
    zero area and prevents meshing. ShapeFix_Face removes the broken edge.
    """
    fixed = {}
    for i in range(1, fmap.Size() + 1):
        face = TopoDS.Face(fmap.FindKey(i))
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        if float(props.Mass()) > 1e-8:
            continue
        fix = ShapeFix_Face(face)
        fix.Perform()
        repaired = fix.Face()
        if repaired.Orientation() != face.Orientation():
            repaired = repaired.Reversed()
        props2 = GProp_GProps()
        BRepGProp.SurfaceProperties_s(repaired, props2)
        if float(props2.Mass()) > 1e-8:
            fixed[i] = TopoDS.Face(repaired)
    if not fixed:
        return sewn, fmap, []
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    newmap = C.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    for i in range(1, fmap.Size() + 1):
        face = fixed[i] if i in fixed else TopoDS.Face(fmap.FindKey(i))
        builder.Add(compound, face)
        if newmap.Add(face) != i:
            return sewn, fmap, []
    return compound, newmap, sorted(fixed)


def _sew(shape, gp):
    """缝合独立曲面（PowerMill/Autodesk 导出的 STEP 常见），面号保持原始顺序。

    返回 (缝合后的形状, 面索引表, 统计)。面索引表按原始面顺序登记缝合后的面，
    因此 FindIndex(新面) == 原始面号。
    """
    orig = C.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapes_s(shape, TopAbs_FACE, orig)
    tol = gp.get("sew_tolerance", 0)
    if not tol:
        return shape, orig, {"sewn": False, "faces": orig.Size()}
    sew = BRepBuilderAPI_Sewing(tol)
    sew.Add(shape)
    sew.Perform()
    sewn = sew.SewedShape()
    fmap = C.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    for i in range(1, orig.Size() + 1):
        f = orig.FindKey(i)
        nf = sew.ModifiedSubShape(f) if sew.IsModifiedSubShape(f) else f
        if fmap.Add(nf) != i:
            return shape, orig, {"sewn": False, "faces": orig.Size(), "reason": "缝合后面号无法一一对应，已回退"}
    chk = C.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapes_s(sewn, TopAbs_FACE, chk)
    if chk.Size() != fmap.Size() or any(chk.FindIndex(fmap.FindKey(i)) == 0 for i in range(1, fmap.Size() + 1)):
        return shape, orig, {"sewn": False, "faces": orig.Size(), "reason": "缝合后面集合变化，已回退"}
    sewn, fmap, repaired = _repair_sewn_faces(sewn, fmap)
    info = {"sewn": True, "faces": fmap.Size(), "tolerance": tol,
            "free_edges": sew.NbFreeEdges(), "multiple_edges": sew.NbMultipleEdges()}
    if repaired:
        info["repaired_faces"] = len(repaired)
    return sewn, fmap, info


def _face_info(i, f, gp, pull, sp) -> Face:
    ad = BRepAdaptor_Surface(f)
    stype = _STYPE.get(ad.GetType(), "other")
    pr = GProp_GProps()
    BRepGProp.SurfaceProperties_s(f, pr)
    area = float(pr.Mass())
    cen = _v(pr.CentreOfMass())

    # UV 采样（只取裁剪边界内的点）
    u0, u1, v0, v1 = BRepTools.UVBounds_s(f)
    n = gp["uv_samples"]
    pts, nrm = [], []
    for iu in range(n):
        for iv in range(n):
            u = u0 + (u1 - u0) * (iu + 0.5) / n
            v = v0 + (v1 - v0) * (iv + 0.5) / n
            st = BRepClass_FaceClassifier(f, gp_Pnt2d(u, v), 1e-7).State()
            if st in (TopAbs_IN, TopAbs_ON):
                p, nn = _face_normal(f, u, v)
                pts.append(p)
                nrm.append(nn)
    if not pts:
        p, nn = _face_normal(f, (u0 + u1) / 2, (v0 + v1) / 2)
        pts, nrm = [p], [nn]
    pts, nrm = np.array(pts), np.array(nrm)
    normal = _unit(nrm.mean(axis=0)) if np.linalg.norm(nrm.mean(axis=0)) > 1e-6 else nrm[0]

    # 网格
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(f, loc)
    tris = np.zeros((0, 3, 3))
    if tri is not None:
        tr = loc.Transformation()
        nodes = np.array([_v(tri.Node(k).Transformed(tr)) for k in range(1, tri.NbNodes() + 1)])
        idx = np.array([tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)]) - 1
        if f.Orientation() == TopAbs_REVERSED:
            idx = idx[:, [0, 2, 1]]
        tris = nodes[idx]
    allp = tris.reshape(-1, 3) if len(tris) else pts
    face = Face(i, stype, area, cen, normal, pts, nrm, allp.min(axis=0), allp.max(axis=0), tris)

    # 回转面参数
    if stype in ("cylinder", "cone", "torus", "sphere"):
        if stype == "cylinder":
            g = ad.Cylinder()
            ax = g.Axis()
            face.radius = float(g.Radius())
        elif stype == "cone":
            g = ad.Cone()
            ax = g.Axis()
            face.radius = float(g.RefRadius())
            face.semi_angle_deg = abs(math.degrees(g.SemiAngle()))
        elif stype == "torus":
            g = ad.Torus()
            ax = g.Axis()
            face.radius = float(g.MinorRadius())
            face.major_radius = float(g.MajorRadius())
        else:
            g = ad.Sphere()
            ax = g.Position().Axis()
            face.radius = float(g.Radius())
        d = _unit(_v(ax.Direction()))
        loc_ = _v(ax.Location())
        face.axis_dir, face.axis_loc = d, loc_
        face.wrap_deg = math.degrees(u1 - u0)
        face.concave = _revolution_concave(face)

    # 坡度
    alphas = np.array([slope_alpha_deg(nn, pull) for nn in nrm])
    face.slope_alpha = alphas
    classes = [classify_slope(a, sp) for a in alphas]
    face.slope_class = max(set(classes), key=classes.count)
    face.slope_mixed = len(set(classes)) > 1
    face.facing_down = float(np.mean(nrm @ pull)) < gp["down_facing_nz"]
    return face


def _revolution_concave(face: Face) -> bool:
    votes = []
    for p, n in zip(face.samples, face.sample_normals):
        rel = p - face.axis_loc
        if face.stype == "sphere":
            radial = rel
        else:
            radial = rel - np.dot(rel, face.axis_dir) * face.axis_dir
            if face.stype == "torus" and np.linalg.norm(radial) > 1e-9:
                center = face.axis_loc + _unit(radial) * face.major_radius
                radial = p - center
        votes.append(np.dot(n, radial) < 0)
    return sum(votes) * 2 > len(votes)


def _face_edges(topo_faces, emap):
    """Edge orientation and multiplicity per face, including periodic seams."""
    out = {}
    counts = defaultdict(Counter)
    for fi, f in topo_faces.items():
        ex = TopExp_Explorer(f, TopAbs_EDGE)
        while ex.More():
            e = ex.Current()
            ei = emap.FindIndex(e)
            if ei > 0:
                out.setdefault((ei, fi), e.Orientation())
                counts[fi][ei] += 1
            ex.Next()
    return out, counts


def _edge_info(e, fa, fb, ori_a, gp):
    """返回 (类型, 法向夹角, 边长)。凸凹判定：s=(n1×n2)·T，T 为边在面1中的方向；s>0 为凸。"""
    try:
        c = BRepAdaptor_Curve(e)
        ca = BRepAdaptor_Curve2d(e, fa)
        cb = BRepAdaptor_Curve2d(e, fb)
    except Exception:
        return None
    t0, t1 = c.FirstParameter(), c.LastParameter()
    k = gp["edge_samples"]
    bends, signs = [], []
    for j in range(k):
        t = t0 + (t1 - t0) * (j + 1) / (k + 1)
        p, d1 = gp_Pnt(), gp_Vec()
        c.D1(t, p, d1)
        T = _unit(_v(d1))
        if ori_a == TopAbs_REVERSED:
            T = -T
        uva, uvb = ca.Value(t), cb.Value(t)
        _, n1 = _face_normal(fa, uva.X(), uva.Y())
        _, n2 = _face_normal(fb, uvb.X(), uvb.Y())
        bends.append(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(n1, n2)))))))
        signs.append(float(np.dot(np.cross(n1, n2), T)))
    length = _edge_length(c)
    bend = float(np.mean(bends))
    if bend < gp["tangent_tol_deg"]:
        return "tangent", bend, length
    s = float(np.mean(signs))
    return ("convex" if s > 0 else "concave"), bend, length


def _edge_min_z(c, samples: int = 16) -> float | None:
    """按整条边采样最低 Z；圆弧的两个端点不一定在最低点。"""
    try:
        t0, t1 = float(c.FirstParameter()), float(c.LastParameter())
    except Exception:
        return None
    values = []
    for j in range(samples + 1):
        t = t0 + (t1 - t0) * j / samples
        point = gp_Pnt()
        try:
            c.D0(t, point)
        except Exception:
            continue
        values.append(float(point.Z()))
    return min(values) if values else None


def _edge_length(c) -> float:
    from OCP.GCPnts import GCPnts_AbscissaPoint
    try:
        return float(GCPnts_AbscissaPoint.Length_s(c))
    except Exception:
        return 0.0


def _mark_fillets(m: Model, gp):
    for f in m.faces.values():
        if f.stype in ("cylinder", "torus", "sphere") and f.radius is not None and f.radius <= gp["fillet_max_radius"]:
            tang = sum(1 for nb in m.neighbors(f.id) if m.edge(f.id, nb).etype == "tangent")
            f.fillet = tang >= 2


def _mark_outer(m: Model, gp):
    tol = gp["outer_wall_tol"]
    lo, hi = m.bbox_min, m.bbox_max
    for f in m.faces.values():
        if abs(f.nz) < 0.05:
            for ax in (0, 1):
                if (abs(f.bbox_max[ax] - lo[ax]) < tol) or (abs(f.bbox_min[ax] - hi[ax]) < tol):
                    f.outer_wall = True
        if f.facing_down and abs(f.zmax - lo[2]) < tol:
            f.outer_wall = True          # 底面也视为外壁


def _coaxial_groups(m: Model, gp):
    cand = [f for f in m.faces.values() if f.stype in ("cylinder", "cone") and f.concave]
    parent = {f.id: f.id for f in cand}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    atol = math.radians(gp["coaxial_angle_tol_deg"])
    for i, a in enumerate(cand):
        for b in cand[i + 1:]:
            if abs(abs(float(np.dot(a.axis_dir, b.axis_dir))) - 1.0) > 1 - math.cos(atol):
                continue
            rel = b.axis_loc - a.axis_loc
            dist = np.linalg.norm(rel - np.dot(rel, a.axis_dir) * a.axis_dir)
            if dist <= gp["coaxial_dist_tol"]:
                parent[find(a.id)] = find(b.id)
    groups: dict[int, list[int]] = {}
    for f in cand:
        groups.setdefault(find(f.id), []).append(f.id)
    for gi, (root, ids) in enumerate(sorted(groups.items()), start=1):
        m.coaxial_groups[gi] = sorted(ids)
        for fid in ids:
            m.coaxial[fid] = gi
