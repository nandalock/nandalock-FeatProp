"""Reuse prepared geometry across sessions and backend restarts.

The in-memory cache is per process.  An optional disk cache stores the sewn
BREP plus the picklable derived data (faces, edges, adjacency, topology, small
shells), so a restarted service can recover the model without reading and
sewing the STEP again.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from threading import Lock

import numpy as np
import OCP.collections as C
import yaml
from OCP.BRep import BRep_Builder
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Shape

from .geometry import Model, load_model

_CACHE_FORMAT = 1
_GEOMETRY_FILES = ("geometry.py", "patches.py", "hole_topology.py", "step_names.py")


def _geometry_code_version() -> str:
    """Bump the on-disk cache when model construction code changes."""
    digest = hashlib.sha256()
    base = Path(__file__).resolve().parent
    for name in _GEOMETRY_FILES:
        try:
            digest.update((base / name).read_bytes())
        except OSError:
            digest.update(name.encode("utf-8"))
    return digest.hexdigest()[:16]


_GEOMETRY_CODE_VERSION = _geometry_code_version()


def _file_stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def geometry_key(params: dict) -> str:
    """只保留会影响 Model 构建结果的参数，规则阈值变化不触发几何重载。"""
    return yaml.safe_dump({
        "pull_direction": params.get("pull_direction"),
        "geometry": params.get("geometry", {}),
        "slope": params.get("slope", {}),
    }, sort_keys=True)


def default_cache_dir() -> Path:
    configured = os.environ.get("SEMIFACE_GEOMETRY_CACHE")
    if configured:
        return Path(configured)
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or tempfile.gettempdir()
    return Path(base) / "SemiFace" / "geometry_cache"


def _cache_digest(path: Path, stamp: tuple[int, ...], params: dict) -> str:
    raw = "\0".join((
        str(_CACHE_FORMAT),
        _GEOMETRY_CODE_VERSION,
        str(path),
        repr(stamp),
        geometry_key(params),
    ))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _shape_brep_bytes(shape) -> bytes | None:
    handle, name = tempfile.mkstemp(suffix=".brep")
    os.close(handle)
    try:
        if not BRepTools.Write_s(shape, name):
            return None
        return Path(name).read_bytes()
    except Exception:
        return None
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass


def _shape_from_brep_bytes(data: bytes):
    handle, name = tempfile.mkstemp(suffix=".brep")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        shape = TopoDS_Shape()
        if not BRepTools.Read_s(shape, name, BRep_Builder()):
            return None
        return None if shape.IsNull() else shape
    except Exception:
        return None
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass


def _topo_faces(model: Model, shape) -> dict[int, object]:
    indexes = C.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapes_s(shape, TopAbs_FACE, indexes)
    ids = sorted(model.faces)
    if indexes.Size() != len(ids):
        raise ValueError("BREP 面数与缓存模型不一致")

    def signature(centroid, area):
        return (round(float(centroid[0]), 4), round(float(centroid[1]), 4),
                round(float(centroid[2]), 4), round(float(area), 4))

    positions = {fid: i for i, fid in enumerate(ids)}
    centroids = np.asarray([model.faces[fid].centroid for fid in ids], dtype=float)
    areas = np.asarray([model.faces[fid].area for fid in ids], dtype=float)
    cached = {}
    for fid in ids:
        cached.setdefault(signature(model.faces[fid].centroid, model.faces[fid].area), []).append(fid)

    topo: dict[int, object] = {}
    used: set[int] = set()
    unmatched = []
    for index in range(1, indexes.Size() + 1):
        brep_face = TopoDS.Face(indexes.FindKey(index))
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(brep_face, props)
        centre = props.CentreOfMass()
        point = np.array([centre.X(), centre.Y(), centre.Z()], dtype=float)
        area = float(props.Mass())
        candidates = [fid for fid in cached.get(signature(point, area), ()) if fid not in used]
        if not candidates:
            unmatched.append((brep_face, point, area))
            continue
        fid = min(candidates, key=lambda item: float(
            np.linalg.norm(centroids[positions[item]] - point)))
        topo[fid] = brep_face
        used.add(fid)

    if unmatched:
        available = [fid for fid in ids if fid not in used]
        for brep_face, point, area in unmatched:
            if not available:
                raise ValueError("BREP 面无法匹配缓存模型")
            distances = np.asarray([np.linalg.norm(centroids[positions[fid]] - point)
                                    for fid in available])
            nearest = int(np.argmin(distances))
            fid = available[nearest]
            if (float(distances[nearest]) > 1.0
                    or abs(float(areas[positions[fid]]) - area) > max(0.01, area * 0.01)):
                raise ValueError("BREP 面无法匹配缓存模型")
            topo[fid] = brep_face
            used.add(fid)
            available.pop(nearest)

    if len(topo) != len(ids):
        raise ValueError("BREP 面匹配不完整")
    return topo


def _read_disk(path: Path) -> Model | None:
    try:
        with path.open("rb") as stream:
            payload = pickle.load(stream)
        if payload.get("format") != _CACHE_FORMAT:
            raise ValueError("缓存格式不匹配")
        model = payload["model"]
        shape = _shape_from_brep_bytes(payload["brep"])
        if shape is None:
            raise ValueError("BREP 缓存读取失败")
        model.shape = shape
        model.topo_faces = _topo_faces(model, shape)
        return model
    except Exception:
        if os.environ.get("SEMIFACE_CACHE_DEBUG"):
            raise
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def _write_disk(path: Path, model: Model) -> None:
    if model.shape is None:
        return
    brep = _shape_brep_bytes(model.shape)
    if not brep:
        return
    payload = {
        "format": _CACHE_FORMAT,
        "brep": brep,
        "model": replace(model, shape=None, topo_faces={}),
    }
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


class PreparedModels:
    def __init__(self, max_recent: int = 8, *, disk_cache: bool = False,
                 cache_dir: Path | str | None = None, max_disk: int = 4) -> None:
        self._lock = Lock()
        self._recent: OrderedDict[tuple, Model] = OrderedDict()
        self._loading: dict[tuple, Future[Model]] = {}
        self._max_recent = max(1, int(max_recent))
        self._max_disk = max(1, int(max_disk))
        self._disk_cache = bool(disk_cache)
        self._cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        if self._disk_cache:
            try:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                self._disk_cache = False

    def _disk_path(self, path: Path, stamp: tuple[int, ...], params: dict) -> Path:
        return self._cache_dir / f"{_cache_digest(path, stamp, params)}.sgc"

    def _trim_disk(self, keep: Path) -> None:
        try:
            files = sorted(self._cache_dir.glob("*.sgc"), key=lambda item: item.stat().st_mtime)
            while len(files) > self._max_disk:
                candidate = files.pop(0)
                if candidate != keep:
                    candidate.unlink(missing_ok=True)
        except OSError:
            pass

    def get(self, source: str, params: dict) -> Model:
        path = Path(source).resolve(strict=True)
        stamp = _file_stamp(path)
        key = path, stamp, geometry_key(params), _GEOMETRY_CODE_VERSION

        with self._lock:
            model = self._recent.get(key)
            if model is not None:
                self._recent.move_to_end(key)
                return replace(model, path=source)

            pending = self._loading.get(key)
            owns_load = pending is None
            if owns_load:
                pending = self._loading[key] = Future()

        if not owns_load:
            return replace(pending.result(), path=source)

        disk_path = self._disk_path(path, stamp, params) if self._disk_cache else None
        try:
            model = _read_disk(disk_path) if disk_path is not None else None
            if model is not None and _file_stamp(path) != stamp:
                model = None
            if model is None:
                model = load_model(str(path), params)
                if disk_path is not None:
                    try:
                        _write_disk(disk_path, model)
                        self._trim_disk(disk_path)
                    except Exception:
                        pass
            if _file_stamp(path) != stamp:
                raise ValueError("STEP 在加载期间已更新，请重新加载。")
            with self._lock:
                self._recent[key] = model
                while len(self._recent) > self._max_recent:
                    self._recent.popitem(last=False)
            pending.set_result(model)
        except BaseException as error:
            pending.set_exception(error)
            raise
        finally:
            with self._lock:
                del self._loading[key]

        # Only prepared geometry is shared. Session creates its own annotation state.
        return replace(model, path=source)
