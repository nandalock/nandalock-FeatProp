"""按相切拓扑拼合分片 U 槽，用跨多面的横截面核验槽壁和槽底。"""
from collections import deque
from dataclasses import dataclass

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


def edge_patches(m, channel, labels, params):
    """核实多段槽壁共同围住的短过渡带。只检查第一圈，不经补面进入邻区。"""
    cfg = params["features"]["流道"]["fragment_channel"]
    body = channel.faces
    width = channel.width
    fringe = {n for i in body for n in m.neighbors(i) if n not in body}
    out = {}
    for patch in _components(m, fringe):
        if (not patch.isdisjoint(labels) or len(patch) > cfg["max_section_faces"]
                or not patch.isdisjoint(m.hole_support_faces)
                or any(m.faces[i].outer_wall or m.faces[i].stype == "cone" for i in patch)):
            continue
        edges = [(i,n) for i in patch for n in m.neighbors(i) if n not in patch]
        support = {n for _, n in edges if n in body}
        if len(support) < 2:
            continue
        lo = np.min([m.faces[i].bbox_min for i in patch], axis=0)
        hi = np.max([m.faces[i].bbox_max for i in patch], axis=0)
        span = hi-lo
        if (span[2] > cfg["patch_height_ratio"] * channel.depth
                or max(span) > cfg["patch_span_ratio"] * width):
            continue
        tol = params["geometry"]["mesh_deflection"]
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


def _components(m, allowed):
    left = set(allowed)
    while left:
        seed = left.pop()
        queue = [seed]
        for i in queue:
            for j in m.neighbors(i):
                if j in left and m.edge(i, j).etype == "tangent":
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
            return x, depth, j


def _verify(m, members, params):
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
    for i in sorted(walls, key=lambda i:(-m.faces[i].area,i))[:cfg["probe_walls"]]:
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
        width,depth = np.median(np.asarray(hits)[:,:2],axis=0)
        if (np.ptp([a[0] for a in hits]) > cfg["width_variation"]*width
                or np.ptp(t) < width*cfg["min_run_ratio"]):
            continue
        accepted.append((i,float(width),float(depth),tuple(axis.tolist()),len(hits)))
        used.update([i,*[a[2] for a in hits]])
        if len(accepted) >= cfg["required_pairs"]:
            break
    if len(accepted)<cfg["required_pairs"]:
        return
    seed, width, depth, axis, _ = accepted[0]
    if max(m.faces[i].area for i in members) > cfg["max_face_area_ratio"] * width**2:
        return
    return Channel(seed,members,width,depth,axis,sum(x[4] for x in accepted))


def channels(m, params, labels):
    """缓存只存几何结果。局部标注变化时裁掉屏障并重新验证剩余连通段。"""
    rp = params["features"]["流道"]
    cfg = rp.get("fragment_channel")
    if not cfg or not cfg.get("enabled") or not getattr(m,"topology_edges",None):
        return []
    key = (repr(cfg), tuple(rp["radius_range"]), tuple(params["pull_direction"]),
           params["geometry"]["up_facing_nz"], params["geometry"]["shell_distance_tol"],
           params["geometry"]["mesh_deflection"], params["features"]["孔"]["min_group_wrap_deg"])
    cache = getattr(m,"_fragment_channels",None)
    if cache is None or cache[0] != key:
        allowed = [i for i,f in m.faces.items() if not f.outer_wall
                   and not (f.stype in ("cylinder", "cone") and f.axis_dir is not None
                            and abs(f.axis_dir[2]) >= params["geometry"]["up_facing_nz"]
                            and (f.wrap_deg or 0) >= params["features"]["孔"]["min_group_wrap_deg"])]
        found = [c for part in _components(m,allowed) if (c:=_verify(m,part,params))]
        cache = (key,found)
        m._fragment_channels = cache
    out = []
    for c in cache[1]:
        if c.faces.isdisjoint(labels):
            out.append(c)
        else:
            out.extend(v for part in _components(m,c.faces.difference(labels)) if (v:=_verify(m,part,params)))
    return sorted(out,key=lambda c:(-m.faces[c.seed].area,c.seed))
