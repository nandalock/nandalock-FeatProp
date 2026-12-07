"""在缝合后的 STEP 拓扑上识别单面和跨面的孔口。"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import OCP.collections as C
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepTools import BRepTools
from OCP.TopAbs import TopAbs_EDGE, TopAbs_WIRE
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS
from shapely.geometry import Point, Polygon


@dataclass(frozen=True)
class HoleOpening:
    support_faces: frozenset[int]
    wall_faces: frozenset[int]


def _subshapes(shape, kind):
    explorer = TopExp_Explorer(shape, kind)
    while explorer.More():
        yield explorer.Current()
        explorer.Next()


def _closed_loops(edge_ids, emap):
    """按共享拓扑顶点串边，保留闭合且没有分叉的环。"""
    endpoints, incident = {}, defaultdict(list)
    vertices = C.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    for index in sorted(edge_ids):
        edge = TopoDS.Edge(emap.FindKey(index))
        first, last = TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge)
        if first.IsNull() or last.IsNull():
            continue
        a, b = vertices.Add(first), vertices.Add(last)
        endpoints[index] = a, b
        incident[a].append(index)
        incident[b].append(index)
    unseen = set(endpoints)
    while unseen:
        index = min(unseen)
        root, _ = endpoints[index]
        current = root
        path = []
        while index in unseen and len(incident[current]) == 2:
            unseen.remove(index)
            a, b = endpoints[index]
            path.append((index, current == a))
            current = b if current == a else a
            if current == root:
                if len(incident[root]) == 2:
                    yield path
                break
            index = next((n for n in incident[current] if n in unseen), -1)
        if not path:
            unseen.remove(index)


def _loop_polygon(loop, emap, normal):
    # 在垂直于参考法向的平面上判断环的包含关系。
    helper = np.eye(3)[int(np.argmin(abs(normal)))]
    x = np.cross(normal, helper)
    length = np.linalg.norm(x)
    if length < 1e-8:
        return None
    x /= length
    axes = np.stack((x, np.cross(normal, x)), axis=1)
    points = []
    for index, forward in loop:
        edge = TopoDS.Edge(emap.FindKey(index))
        try:
            curve = BRepAdaptor_Curve(edge)
            limits = (curve.FirstParameter(), curve.LastParameter())
            if not all(np.isfinite(limits)):
                return None
            first = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge))
            last = BRep_Tool.Pnt_s(TopExp.LastVertex_s(edge))
            point = curve.Value(limits[0])
            along_edge = point.Distance(first) <= point.Distance(last)
            params = np.linspace(*limits, num=17)
            values = [curve.Value(float(u)) for u in (params if along_edge == forward else params[::-1])]
        except (RuntimeError, ValueError):
            # STEP 可以包含只有参数曲线的边。该环仍保留在原始面拓扑里。
            return None
        points.extend((p.X(), p.Y(), p.Z()) for p in values)
    if len(points) < 3:
        return None
    polygon = Polygon(np.asarray(points) @ axes)
    return (polygon, axes) if polygon.is_valid and polygon.area > 1e-8 else None


def find_hole_openings(model, topo_faces, emap, params):
    owners = defaultdict(set)
    boundaries = {}
    inner_wires = []
    for face_id, face in topo_faces.items():
        outer = BRepTools.OuterWire_s(face)
        counts = Counter()
        for item in _subshapes(face, TopAbs_WIRE):
            wire = TopoDS.Wire(item)
            edge_ids = set()
            for item_edge in _subshapes(wire, TopAbs_EDGE):
                edge = TopoDS.Edge(item_edge)
                index = emap.FindIndex(edge)
                if index > 0 and not BRep_Tool.Degenerated_s(edge):
                    counts[index] += 1
                    owners[index].add(face_id)
                    edge_ids.add(index)
            if edge_ids and not wire.IsSame(outer):
                inner_wires.append((face_id, frozenset(edge_ids)))
        # 周期曲面的接缝在同一面上出现两次，不属于面片边界。
        boundaries[face_id] = {index for index, count in counts.items() if count == 1}

    def opening(edge_ids, support):
        walls = {face for index in edge_ids for face in owners[index]} - support
        return HoleOpening(frozenset(support), frozenset(walls))

    found = {edges: opening(edges, {face}) for face, edges in inner_wires}
    # 连通的平滑支承面合并共边。合并后的内环可能由多个 Outer Wire 的片段组成。
    max_bend = params["slope"]["steep_max"]
    unseen = set(topo_faces)
    while unseen:
        root = min(unseen)
        unseen.remove(root)
        support, pending = {root}, [root]
        normal = model.faces[root].normal
        while pending:
            current = pending.pop()
            for neighbor in model.neighbors(current):
                if (neighbor in unseen and model.edge(current, neighbor).bend_deg <= max_bend
                        and np.dot(normal, model.faces[neighbor].normal) > 0.5):
                    unseen.remove(neighbor)
                    support.add(neighbor)
                    pending.append(neighbor)
        if len(support) < 2:
            continue
        perimeter = {i for i, count in Counter(i for face in support for i in boundaries[face]).items()
                     if count == 1}
        loops = [(frozenset(i for i, _ in loop), _loop_polygon(loop, emap, normal))
                 for loop in _closed_loops(perimeter, emap)]
        loops = [(edges, projected[0]) for edges, projected in loops if projected is not None]
        for edges, polygon in loops:
            carriers = {face for i in edges for face in owners[i] if face in support}
            if (len(carriers) > 1 and edges not in found
                    and any(other.area > polygon.area and other.contains(polygon) for _, other in loops)):
                found[edges] = opening(edges, carriers)

    # 支承面有折角时，用同轴孔壁周围的闭合孔口补足跨面识别。
    for group in model.coaxial_groups.values():
        walls = {n for n in group if model.faces[n].stype == "cylinder" and model.faces[n].concave}
        if not walls:
            continue
        bore = model.faces[min(walls)]
        rim = {i for n in walls for i in boundaries[n] if owners[i] - walls}
        for loop in _closed_loops(rim, emap):
            edges = frozenset(i for i, _ in loop)
            carriers = {n for i in edges for n in owners[i]} - walls
            if len(carriers) < 2 or edges in found:
                continue
            projected = _loop_polygon(loop, emap, bore.axis_dir)
            if projected is not None:
                polygon, axes = projected
                if polygon.contains(Point(bore.axis_loc @ axes)):
                    found[edges] = HoleOpening(frozenset(carriers), frozenset(walls))
    return tuple(found.values())
