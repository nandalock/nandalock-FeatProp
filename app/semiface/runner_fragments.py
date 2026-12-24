"""按相切拓扑拼合分片 U 槽，用跨多面的横截面核验槽壁和槽底。"""
from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

from .geometry import _unit
from .runner_groove import _cut_points, _points


@dataclass(frozen=True)
class Channel:
    seed: int
    faces: frozenset
    width: float
    depth: float
    axis: tuple
    sections: int
    advances: int = 0
    stops: frozenset = frozenset()
    ends: frozenset = frozenset()


def _mouth_patches(m, channel, labels, fringe, cfg, tol):
    """槽口和下沉端台只附加本圈。即使紧贴分型面也不能把整个分型面带入。"""
    body = channel.faces
    width = channel.width
    out = {}
    for i in sorted(fringe - labels.keys()):
        a = m.faces[i]
        if a.outer_wall or a.stype == "cone":
            continue
        support = [j for j in m.neighbors(i) if j in body]
        outside = [j for j in m.neighbors(i) if j not in body]
        if not support or not outside:
            continue
        span = max(a.bbox_max - a.bbox_min)
        shared = sum(m.edge(i,j).length for j in support)
        # 端部流道接竖孔时，槽底可能只剩一圈窄环。孔壁到此为止。
        if i in m.hole_support_faces:
            if (abs(a.nz) >= cfg["floor_nz"] and shared > 0
                    and a.area <= shared * width * cfg["flow_rim_ratio"]
                    and span <= cfg["patch_span_ratio"] * width
                    and all(m.edge(i,j).etype == "concave" and m.faces[j].zmin >= a.zmin-tol for j in support)
                    and all(m.faces[j].stype in ("cylinder", "cone")
                            and m.faces[j].zmax <= a.zmax+tol
                            and m.edge(i,j).etype == "convex" for j in outside)):
                out[i] = {"role": "runner_end_rim", "from": min(support)}
            continue
        parting_lip = all(labels.get(j) == "分型面" for j in outside)
        sliver = cfg["flow_rim_ratio"] if parting_lip else cfg["sliver_width_ratio"]
        if (span <= width * sliver
                and all(m.edge(i,j).etype == "tangent" for j in outside)
                and all(m.edge(i,j).etype != "tangent" for j in support)
                and (len(support) >= 2 or parting_lip)
                and a.zmax <= max(m.faces[j].zmax for j in support)+tol
                and a.zmin >= min(m.faces[j].zmin for j in support)-tol):
            out[i] = {"role": "wall_transition", "from": min(support)}
    # 夹在一张槽壁和一张外沿之间的短凹角，可能是圆柱、圆环和小平面拼成的。
    small = {i for i in fringe - labels.keys() - out.keys() - m.hole_support_faces
             if not m.faces[i].outer_wall and m.faces[i].stype != "cone"
             and max(m.faces[i].bbox_max - m.faces[i].bbox_min) <= cfg["patch_height_ratio"] * channel.depth}
    for patch in _components(m, small, tangent=False):
        if not 2 <= len(patch) <= cfg["max_section_faces"]:
            continue
        edges = [(i,j) for i in patch for j in m.neighbors(i) if j not in patch]
        support = {j for _,j in edges if j in body}
        outside = {j for _,j in edges if j not in body}
        if len(outside) != 1 or len(support) != 1:
            continue
        wall = next(iter(support))
        shared = sum(m.edge(i,j).length for i,j in edges if j == wall)
        if (not any(m.faces[i].stype in ("torus","bspline") for i in patch)
                or max(m.faces[i].zmax for i in patch) > m.faces[wall].zmax + tol
                or min(m.faces[i].zmin for i in patch) < m.faces[wall].zmin - tol
                or shared < cfg["patch_contact_share"] * sum(m.edge(i,j).length for i,j in edges)):
            continue
        for i in patch:
            out[i] = {"role": "wall_transition", "from": wall}
    return out


def edge_patches(m, channel, labels, params):
    """核实多段槽壁共同围住的短过渡带。只检查第一圈，不经补面进入邻区。"""
    cfg = params["features"]["流道"]["fragment_channel"]
    body = channel.faces
    width = channel.width
    fringe = {n for i in body for n in m.neighbors(i)
              if n not in body and n not in channel.stops and n not in channel.ends}
    tol = params["geometry"]["mesh_deflection"]
    out = _mouth_patches(m, channel, labels, fringe, cfg, tol)
    # 陡降尽头只保留从主体仍可达的截面。标注屏障不能穿过。
    queue = [i for i in sorted(body) if not channel.ends.isdisjoint(m.neighbors(i))]
    for i in queue:
        for j in m.neighbors(i):
            if j in channel.ends and j not in labels and j not in out and m.edge(i,j).etype == "tangent":
                out[j] = {"role": "runner_drop_end", "from": i}
                queue.append(j)
    for patch in _components(m, fringe - labels.keys() - out.keys()):
        if (not patch.isdisjoint(labels) or len(patch) > cfg["max_section_faces"]
                or not patch.isdisjoint(m.hole_support_faces)
                or any(m.faces[i].outer_wall or m.faces[i].stype == "cone" for i in patch)):
            continue
        edges = [(i,n) for i in patch for n in m.neighbors(i) if n not in patch]
        support = {n for _, n in edges if n in body}
        if not support:
            continue
        # 一侧整段槽壁可能只有一张面。检查浅台、圆弧、端壁构成的完整收尾。
        if len(support) == 1:
            if (not any(abs(m.faces[i].nz) >= cfg["floor_nz"] for i in patch)
                    or not any(abs(m.faces[i].nz) <= cfg["wall_nz"] for i in patch)
                    or not any(m.faces[i].stype in ("torus","bspline") for i in patch)):
                continue
        lo = np.min([m.faces[i].bbox_min for i in patch], axis=0)
        hi = np.max([m.faces[i].bbox_max for i in patch], axis=0)
        span = hi-lo
        if (span[2] > cfg["patch_height_ratio"] * channel.depth
                or max(span) > cfg["patch_span_ratio"] * width):
            continue
        if (hi[2] > max(m.faces[i].zmax for i in support)+tol
                or lo[2] < min(m.faces[i].zmin for i in support)-tol):
            continue
        # 单张面仅允许相对槽宽很小的残片，不能把槽口平台整张并入。
        if len(patch) == 1:
            if max(span) > cfg["sliver_width_ratio"] * width:
                continue
        else:
            if len({n for _,n in edges if n not in body}) > 1:
                continue
            shared = sum(m.edge(i,n).length for i,n in edges if n in body)
            if shared < cfg["patch_contact_share"] * sum(m.edge(i,n).length for i,n in edges):
                continue
        for i in patch:
            out[i] = {"role":"wall_transition", "from":min(support.intersection(m.neighbors(i)))}
    return out


def _components(m, allowed, *, tangent=True):
    left = set(allowed)
    while left:
        seed = left.pop()
        queue = [seed]
        for i in queue:
            for j in m.neighbors(i):
                if j in left and (not tangent or m.edge(i, j).etype == "tangent"):
                    left.remove(j)
                    queue.append(j)
        yield frozenset(queue)


def _touches(a, b, tol):
    """分块比较两侧截点，避免密网格一次分配全部点对。"""
    for i in range(0, len(a), 64):
        for j in range(0, len(b), 64):
            delta = a[i:i+64, None] - b[j:j+64]
            if np.any(np.einsum("ijk,ijk->ij", delta, delta) <= tol * tol):
                return True
    return False


def _section(m, members, wall, station, axis, side, up, cfg, width_range, tol):
    """只沿横截面实际切到的共边走，避免把前后两条不同槽的侧壁配成一对。"""
    cuts = {}
    def cut(i):
        if i not in cuts:
            tri = m.faces[i].tris
            cuts[i] = _cut_points(tri, axis, station) if len(tri) else np.empty((0, 3))
        return cuts[i]
    first = cut(wall)
    if len(first) < 2:
        return
    start = float((first @ side).mean())
    top = float((first @ up).max())
    seen = {wall}
    q = deque([(wall, [wall])])
    while q:
        i, path = q.popleft()
        if len(path) >= cfg["max_section_faces"]:
            continue
        for j in m.neighbors(i):
            if j in seen or j not in members or m.edge(i,j).etype != "tangent":
                continue
            pts = cut(j)
            if len(pts) < 2:
                continue
            x = float((pts @ side).mean()) - start
            if x < -tol or x > width_range[1]:
                continue
            if not _touches(cut(i), pts, tol):
                continue
            seen.add(j)
            chain = path + [j]
            f = m.faces[j]
            if float(f.normal @ side) * float(m.faces[wall].normal @ side) > -cfg["opposite_dot"]:
                q.append((j, chain))
                continue
            if x < width_range[0] or len(chain) < 3:
                continue
            if not any(m.faces[k].stype in ("cylinder","torus","bspline","sphere")
                       and cfg["wall_nz"] < abs(m.faces[k].nz) < cfg["floor_nz"]
                       for k in path[1:]):
                continue
            if not any(abs(m.faces[k].nz) >= cfg["floor_nz"] for k in path[1:]):
                continue
            all_pts = np.vstack([cut(k) for k in chain])
            z = all_pts @ up
            other = float((pts @ up).max())
            depth = min(top,other) - float(z.min())
            if not cfg["depth_ratio"][0] <= depth/x <= cfg["depth_ratio"][1]:
                continue
            if abs(top-other) > cfg["rim_offset_ratio"] * x:
                continue
            # 谷底应在两壁之间，向两边逐渐升高。法向翻转只影响左右，不改变槽深。
            u = (all_pts @ side - start)/x
            if not 0 < u[z.argmin()] < 1:
                continue
            if min((first @ up).min(), (pts @ up).min()) - z.min() < x * cfg["min_round_drop"]:
                continue
            center = axis * station + side * (start + x/2) + up * z.min()
            return _Slice(tuple(chain), center, x, depth, axis, side)


@dataclass
class _Slice:
    path: tuple
    center: np.ndarray  # 横截面两壁之间、槽底所在高度的中心
    width: float
    depth: float
    axis: np.ndarray
    across: np.ndarray


def _advance(m, members, previous, direction, up, cfg, widths, tol, parting, rejected, ends):
    """从左右壁向前找下一站。只查同一片槽的局部相切邻居，不能跳入平行槽。"""
    width = previous.width
    side = np.cross(direction, up)
    target = previous.center + direction * (cfg["flow_step_ratio"] * width)
    station = float(target @ direction)
    start = previous.path[0] if previous.across @ side > 0 else previous.path[-1]
    other = previous.path[-1] if start == previous.path[0] else previous.path[0]
    candidates = []
    for wall, across in ((start, side), (other, -side)):
        near = {wall}
        horizon = [wall]
        for i in horizon:
            a = m.faces[i]
            if abs(a.nz) <= cfg["wall_nz"] and a.normal @ m.faces[wall].normal >= cfg["flow_turn_cos"]:
                candidates.append((i, across))
            for j in m.neighbors(i):
                if j in near or j not in members or m.edge(i, j).etype != "tangent":
                    continue
                near.add(j)
                b = m.faces[j]
                delta = np.maximum(np.maximum(b.bbox_min - target, target - b.bbox_max), 0.)
                if (abs(b.nz) <= cfg["wall_nz"] and np.linalg.norm(delta) <= max(width, previous.depth)):
                    horizon.append(j)
    def key(item):
        i, _ = item
        return (not any(n in parting for n in m.neighbors(i)) if parting else False,
                i not in previous.path, i)
    for wall, across in sorted(candidates, key=key):
        hit = _section(m, members, wall, station, direction, across, up, cfg, widths, tol)
        if hit is None:
            continue
        depth = max(hit.depth, previous.depth)
        limit = cfg["flow_depth_change"] * depth
        dz = float((hit.center - target) @ up)
        if (abs(hit.width - width) > cfg["width_variation"] * width
                or abs((hit.center - target) @ side) > cfg["flow_drift_ratio"] * width):
            rejected.update(hit.path)
            continue
        if abs(hit.depth - previous.depth) > limit or abs(dz) > limit:
            # 同一侧壁延伸到深坑，槽口仍连续而底部突降。只收最后一截，不沿坑继续走。
            common_wall = wall in (start, other) or hit.path[-1] in (start, other)
            rim_change = dz + hit.depth - previous.depth
            if (common_wall and dz < 0 and hit.depth > previous.depth
                    and abs(rim_change) <= cfg["rim_offset_ratio"] * width):
                ends.update(hit.path)
            else:
                rejected.update(hit.path)
            continue
        # 两壁局部法向给出下一站的切向，遇到弯道逐站转向。
        normal = m.faces[hit.path[0]].normal - m.faces[hit.path[-1]].normal
        tangent = _unit(np.cross(up, normal))
        if tangent @ direction < 0:
            tangent = -tangent
        if tangent @ direction >= cfg["flow_turn_cos"]:
            return hit, tangent
        rejected.update(hit.path)


def _trace(m, members, starts, up, cfg, widths, tol, parting):
    """从已验证的截面向两端推进，避免在同一站反复折返。"""
    queue = deque()
    origin = starts[0].center
    spacing = starts[0].width * cfg["flow_step_ratio"]
    for hit in starts:
        queue.extend(((hit, hit.axis), (hit, -hit.axis)))
    seen = set()
    body = set()
    rejected = set()
    ends = set()
    count = 0
    while queue:
        hit, direction = queue.popleft()
        key = (hit.path[0], hit.path[-1], tuple(np.rint((hit.center - origin) / spacing).astype(int)),
               direction @ hit.axis > 0)
        if key in seen:
            continue
        seen.add(key)
        body.update(hit.path)
        if count >= cfg["flow_max_stations"]:
            continue
        next_step = _advance(m, members, hit, direction, up, cfg, widths, tol, parting, rejected, ends)
        if next_step:
            count += 1
            queue.append(next_step)
    return body, count, rejected - body, ends - body - rejected


def _fill_gaps(m, members, body, limit, cfg):
    """两站之间的碎片、接头或端帽可缺失完整槽截面，但沿面累计距离不能无限增长。"""
    distances = dict.fromkeys(body, 0.)
    heap = [(0., i) for i in sorted(body)]
    while heap:
        cost, i = heappop(heap)
        if cost > distances[i]:
            continue
        for j in m.neighbors(i):
            if j in body or j not in members or m.edge(i,j).etype != "tangent":
                continue
            a, b = m.faces[i], m.faces[j]
            if (abs(b.nz) >= cfg["floor_nz"] and max(b.bbox_max-b.bbox_min) > limit
                    and b.area > limit * limit / cfg["flow_gap_ratio"]**2):
                continue
            # 用共边到面心距离计量，不以被拆成几张面计量。
            points = [pt for k in m.edge(i,j).edge_ids for pt in m.topology_edges[k].endpoints]
            if points:
                mid = np.mean(points, axis=0)
                center = b.centroid if b.area > 0 else (b.bbox_min + b.bbox_max) / 2
                step = np.linalg.norm(mid - center)
                if i not in body:
                    step += np.linalg.norm(mid - a.centroid)
            else:
                step = np.linalg.norm(a.centroid - b.centroid)
            value = float(cost + step)
            if value <= limit and value < distances.get(j, float("inf")):
                distances[j] = value
                heappush(heap, (value, j))
    return frozenset(distances)


def _verify(m, members, params, parting=frozenset()):
    rp = params["features"]["流道"]
    cfg = rp["fragment_channel"]
    if not cfg["min_faces"] <= len(members) <= cfg["max_faces"]:
        return
    area = sum(m.faces[i].area for i in members)
    if not area or area > m.total_area * cfg["max_area_ratio"]:
        return
    walls = [i for i in members if abs(m.faces[i].nz) <= cfg["wall_nz"]]
    if sum(m.faces[i].area for i in walls) < cfg["min_wall_share"] * area:
        return
    if sum(m.faces[i].area for i in members if abs(m.faces[i].nz) >= cfg["floor_nz"]) > cfg["max_floor_share"] * area:
        return
    up = _unit(np.asarray(params["pull_direction"], float))
    sign = 1 if sum(m.faces[i].area * m.faces[i].nz for i in members)>0 else -1
    # 朝向突变、贯穿孔和模具外壁不能当成槽内拼片。
    if any(sign*m.faces[i].nz < -cfg["wall_nz"] for i in members):
        return
    widths = [2*r for r in rp["radius_range"]]
    tol = max(params["geometry"]["shell_distance_tol"], params["geometry"]["mesh_deflection"])
    accepted = []
    used = set()
    starts = []
    def priority(i):
        return (not any(j in parting for j in m.neighbors(i)) if parting else False, -m.faces[i].area, i)
    probes = sorted(walls, key=lambda i: (-m.faces[i].area, i))[:cfg["probe_walls"]]
    for i in sorted(probes, key=priority):
        if i in used:
            continue
        f = m.faces[i]
        axis = _unit(np.cross(up, f.normal))
        if np.linalg.norm(axis)<0.5 or not len(f.tris):
            continue
        side = sign * np.cross(axis,up)
        t = _points(f) @ axis
        if np.ptp(t) < widths[0]:
            continue
        hits = []
        for fraction in cfg["stations"]:
            st = float(t.min()+np.ptp(t)*fraction)
            res = _section(m,members,i,st,axis,side,up,cfg,widths,tol)
            if res is not None:
                hits.append(res)
        if len(hits) < cfg["min_stations"]:
            continue
        width,depth = np.median([(a.width, a.depth) for a in hits],axis=0)
        if (np.ptp([a.width for a in hits]) > cfg["width_variation"]*width
                or np.ptp(t) < width*cfg["min_run_ratio"]):
            continue
        accepted.append((i,float(width),float(depth),tuple(axis.tolist()),len(hits)))
        used.update([i,*[a.path[-1] for a in hits]])
        starts.extend(hits)
    if len(accepted)<cfg["required_pairs"]:
        return
    seed, width, depth, axis, _ = accepted[0]
    if max(m.faces[i].area for i in members) > cfg["max_face_area_ratio"] * width**2:
        return
    body, advances, stops, ends = _trace(m, members, starts, up, cfg, widths, tol, parting)
    region = _fill_gaps(m, members - stops - ends, body, (width + depth) * cfg["flow_gap_ratio"], cfg)
    return Channel(seed, region, width, depth, axis, len(starts) + advances, advances,
                   frozenset(stops), frozenset(ends))


def _verified_channels(m, faces, params, parting):
    """去掉失去截面支撑的长带后，断开的两段不能共用一个种子。"""
    queue = list(_components(m, faces))
    while queue:
        part = queue.pop()
        channel = _verify(m, part, params, parting)
        if channel is None:
            continue
        segments = list(_components(m, channel.faces))
        if len(segments) == 1:
            yield channel
        else:
            queue.extend(segments)


def channels(m, params, labels):
    """分型面优先划界，其他标注只重算被切断的槽。每个模型仅留一份几何索引。"""
    rp = params["features"]["流道"]
    cfg = rp.get("fragment_channel")
    if not cfg or not cfg.get("enabled") or not getattr(m, "topology_edges", None):
        return []
    parting = frozenset(i for i, label in labels.items() if label == "分型面")
    key = (repr(cfg), tuple(rp["radius_range"]), tuple(params["pull_direction"]),
           params["geometry"]["up_facing_nz"], params["geometry"]["shell_distance_tol"],
           params["geometry"]["mesh_deflection"], params["features"]["孔"]["min_group_wrap_deg"],
           parting)
    cache = getattr(m, "_fragment_channels", None)
    if cache is None or cache[0] != key:
        allowed = [i for i, f in m.faces.items() if not f.outer_wall and i not in parting
                   and not (f.stype in ("cylinder", "cone") and f.axis_dir is not None
                            and abs(f.axis_dir[2]) >= params["geometry"]["up_facing_nz"]
                            and (f.wrap_deg or 0) >= params["features"]["孔"]["min_group_wrap_deg"])]
        found = list(_verified_channels(m, allowed, params, parting))
        cache = (key, found)
        m._fragment_channels = cache
    out = []
    for c in cache[1]:
        if c.faces.isdisjoint(labels):
            out.append(c)
        else:
            out.extend(_verified_channels(m, c.faces.difference(labels), params, parting))
    return sorted(out, key=lambda c: (-m.faces[c.seed].area, c.seed))
