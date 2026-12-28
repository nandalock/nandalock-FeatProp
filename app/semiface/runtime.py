"""共享业务操作。HTTP 与进程内调用使用相同的请求模型、缓存和会话语义。"""
import json
import logging
import uuid
from time import perf_counter
from dataclasses import asdict

from pydantic import BaseModel

from . import load_params
from .model_cache import PreparedModels
from .feature_parameters import feature_parameters
from .seed_search import find_runner_seeds, find_runner_start
from .session import Session, _jsonable
from .insert_pocket import find_insert_seeds
from .slide_search import find_slide_seeds
from .tiger_search import find_tiger_seeds

OPERATIONS = {}


def operation(method, path):
    def register(fn):
        key = method, path
        if key in OPERATIONS:
            raise ValueError(f"重复的操作 {key}")
        OPERATIONS[key] = fn
        return fn
    return register


class OperationError(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status
        self.detail = detail


SESSIONS: dict[str, Session] = {}
# Keep only a few OCC shapes resident. Older projects use the binary disk cache.
PREPARED_MODELS = PreparedModels(max_recent=3, disk_cache=True)
logging.getLogger(__name__).info("SemiFace default rule_version=%s",
                                 load_params()["rule_version"])


class LoadReq(BaseModel):
    path: str
    operator: str = ""
    params_path: str | None = None


class GrowReq(BaseModel):
    seed_face: int
    feature_type: str | None = None
    manual: bool = False


class TypeReq(BaseModel):
    feature_type: str


class EditReq(BaseModel):
    add: list[int] = []
    remove: list[int] = []


class FacesReq(BaseModel):
    face_ids: list[int]


class ExcludeReq(BaseModel):
    exclude: list[int] = []


class BatchGrowReq(BaseModel):
    feature_type: str | None = None


class DiscardFollowupsReq(BaseModel):
    followup_ids: list[str]


class TigerSearchReq(BaseModel):
    seed_face: int
    seed_faces: list[int] = []


class SeedSearchReq(BaseModel):
    seed_face: int
    include_labeled: bool = False


class InsertSeedReq(BaseModel):
    seed_face: int | None = None


class PartingExpandReq(BaseModel):
    seeds: list[int]
    removed_seeds: list[int] = []
    manual_seeds: list[int] = []


class ClearanceSeedsReq(BaseModel):
    seed_face: int | None = None


class ClearanceExpandReq(BaseModel):
    seeds: list[int]
    include_local_relief: bool = True
    removed_seeds: list[int] = []


class GlobalRunnerExpandReq(BaseModel):
    seed_face: int
    seeds: list[int] = []
    manual: bool = False
    manual_seeds: list[int] | None = None


class InsertExpandReq(GlobalRunnerExpandReq):
    expected_faces: list[int] | None = None


class TigerExpandReq(GlobalRunnerExpandReq):
    removed_seeds: list[int] = []


class GlobalGateExpandReq(BaseModel):
    seed_faces: list[int] = []


class AutoSeedReq(BaseModel):
    feature_type: str


class ChamferRecognizeReq(BaseModel):
    mode: str = "whole"
    seed_face: int | None = None
    include_glue: bool = False
    types: list[str] = ["斜倒角", "圆倒角"]


class ChamferEditReq(BaseModel):
    group_id: str | None = None
    add: list[int] = []
    remove: list[int] = []
    select_groups: list[str] = []
    deselect_groups: list[str] = []
    reset: bool = False


class ExportReq(BaseModel):
    path: str | None = None


def _s(mid: str) -> Session:
    if mid not in SESSIONS:
        raise OperationError(404, f"模型会话不存在：{mid}")
    return SESSIONS[mid]


def _ok(x):
    return _jsonable(x)


def _call(fn, *a, **k):
    try:
        return _ok(fn(*a, **k))
    except ValueError as e:
        raise OperationError(400, str(e))


@operation("POST", "/models/load")
def load(req: LoadReq):
    try:
        params = load_params(req.params_path)
        started = perf_counter()
        model, origin = PREPARED_MODELS.get_with_source(req.path, params)
        prepared = perf_counter()
        s = Session(model, params, req.operator)
    except (ValueError, OSError) as e:
        raise OperationError(400, str(e))
    mid = uuid.uuid4().hex[:12]
    SESSIONS[mid] = s
    return _ok({"model_id": mid, "face_count": len(s.m.faces), "slope_auto": s.slope,
                "geometry_cache": origin, "geometry_ms": round((prepared - started) * 1000),
                "session_ms": round((perf_counter() - prepared) * 1000),
                "text_groups": s.text_groups, "params_version": params["params_version"], "rule_version": params["rule_version"],
                "name_mapping": s.m.name_info})


@operation("POST", "/models/{mid}/reset")
def reset(mid: str):
    """丢弃当前选面和记录，复用已准备的几何，返回新的空白会话号。"""
    old = _s(mid)
    new = old.fresh()
    new_mid = uuid.uuid4().hex[:12]
    SESSIONS[new_mid] = new
    del SESSIONS[mid]
    return _ok({"model_id": new_mid, "closed_model_id": mid,
                "face_count": len(new.m.faces),
                "params_version": new.params["params_version"],
                "name_mapping": new.m.name_info})


@operation("GET", "/models/{mid}/faces")
def faces(mid: str):
    return _ok(_s(mid).face_table())


@operation("POST", "/models/{mid}/runner/seeds")
def runner_seeds(mid: str, req: SeedSearchReq):
    s = _s(mid)
    return _call(find_runner_seeds, s.m, req.seed_face, s.params, s.labels,
                 req.include_labeled)


@operation("POST", "/models/{mid}/tiger/groups")
def tiger_groups(mid: str, req: FacesReq):
    from .tiger_cap import connected_seeds
    return _call(lambda: {"groups": connected_seeds(_s(mid).m, req.face_ids)})


@operation("POST", "/models/{mid}/tiger/seeds")
def tiger_seeds(mid: str, req: TigerSearchReq):
    s = _s(mid)
    return _call(find_tiger_seeds, s.m, req.seed_face, s.params, s.labels,
                 s.text_groups, req.seed_faces)


@operation("POST", "/models/{mid}/insert/seeds")
def insert_seeds(mid: str, req: InsertSeedReq):
    s = _s(mid)
    return _call(find_insert_seeds, s.m, req.seed_face, s.params, s.labels)


@operation("POST", "/models/{mid}/parting/seeds")
def parting_seeds(mid: str, req: SeedSearchReq):
    return _call(_s(mid).find_parting_seeds, req.seed_face)


@operation("POST", "/models/{mid}/parting/expand")
def parting_expand(mid: str, req: PartingExpandReq):
    return _call(_s(mid).grow_parting, req.seeds, req.removed_seeds, req.manual_seeds)


@operation("GET", "/models/{mid}/clearance/status")
def clearance_status(mid: str):
    return _ok(_s(mid).clearance_status())


@operation("POST", "/models/{mid}/clearance/seeds")
def clearance_seeds(mid: str, req: ClearanceSeedsReq):
    return _call(_s(mid).find_clearance_seeds, req.seed_face)


@operation("POST", "/models/{mid}/clearance/expand")
def clearance_expand(mid: str, req: ClearanceExpandReq):
    return _call(_s(mid).grow_clearances, req.seeds, req.removed_seeds, req.include_local_relief)


@operation("POST", "/models/{mid}/slide/seeds")
def slide_seeds(mid: str, req: SeedSearchReq):
    s = _s(mid)
    return _call(find_slide_seeds, s.m, req.seed_face, s.params, s.labels)


@operation("POST", "/models/{mid}/seeds/auto")
def auto_seeds(mid: str, req: AutoSeedReq):
    s = _s(mid)
    if req.feature_type == "流道":
        seed = find_runner_start(s.m, s.params, s.labels)
        result = find_runner_seeds(s.m, seed, s.params, s.labels)
    elif req.feature_type == "虎口":
        raise OperationError(400, "请先在 PowerMill 点选凸虎口台顶或凹虎口底面，再找虎口种子。")
    elif req.feature_type in ("行位槽", "镶件位"):
        search = find_insert_seeds if req.feature_type == "镶件位" else find_slide_seeds
        try:
            result = search(s.m, None, s.params, s.labels)
        except ValueError as exc:
            raise OperationError(400, str(exc)) from exc
        seed = result["reference"]["face"] if result.get("reference") else None
    else:
        raise OperationError(400, f"不支持自动定位起始面的类型：{req.feature_type}")
    result["auto_seed"] = seed
    result["feature_type"] = req.feature_type
    return _ok(result)


@operation("POST", "/models/{mid}/chamfer/recognize")
def chamfer_recognize(mid: str, req: ChamferRecognizeReq):
    return _call(_s(mid).recognize_chamfers, req.mode, req.seed_face,
                 req.include_glue, req.types)


@operation("GET", "/models/{mid}/chamfer")
def chamfer_state(mid: str):
    return _ok(_s(mid).chamfer_view())


@operation("POST", "/models/{mid}/chamfer/edit")
def chamfer_edit(mid: str, req: ChamferEditReq):
    return _call(_s(mid).edit_chamfers, req.group_id, req.add, req.remove,
                 req.select_groups, req.deselect_groups, req.reset)


@operation("POST", "/models/{mid}/chamfer/confirm")
def chamfer_confirm(mid: str):
    return _call(_s(mid).confirm_chamfers)


@operation("POST", "/models/{mid}/chamfer/discard")
def chamfer_discard(mid: str):
    return _call(_s(mid).discard_chamfers)


@operation("POST", "/models/{mid}/chamfer/restore")
def chamfer_restore(mid: str):
    return _call(_s(mid).restore_last_chamfer_confirm)


@operation("GET", "/models/{mid}/global")
def global_state(mid: str):
    return _ok(_s(mid).global_state())


@operation("POST", "/models/{mid}/global/{kind}/edit")
def edit_global(mid: str, kind: str, req: EditReq):
    """调整未确认的扩散预览，保留原分组和附属面的角色。"""
    return _call(_s(mid).edit_global, kind, req.add, req.remove)


@operation("POST", "/models/{mid}/global/runners/expand")
def expand_global_runners(mid: str, req: GlobalRunnerExpandReq):
    return _call(_s(mid).expand_global_runners, req.seed_face, req.seeds)


@operation("POST", "/models/{mid}/global/runners/confirm")
def confirm_global_runners(mid: str):
    return _call(_s(mid).confirm_global_runners)


@operation("POST", "/models/{mid}/global/runners/discard")
def discard_global_runners(mid: str):
    return _call(_s(mid).discard_global_runners)


@operation("POST", "/models/{mid}/global/tigers/expand")
def expand_global_tigers(mid: str, req: TigerExpandReq):
    return _call(_s(mid).expand_global_tigers, req.seed_face, req.seeds, req.manual, req.removed_seeds)


@operation("POST", "/models/{mid}/global/tigers/confirm")
def confirm_global_tigers(mid: str):
    return _call(_s(mid).confirm_global_tigers)


@operation("POST", "/models/{mid}/global/tigers/discard")
def discard_global_tigers(mid: str):
    return _call(_s(mid).discard_global_tigers)


@operation("POST", "/models/{mid}/global/inserts/expand")
def expand_global_inserts(mid: str, req: InsertExpandReq):
    return _call(_s(mid).expand_global_inserts, req.seed_face, req.seeds, req.manual,
                 req.manual_seeds, req.expected_faces)


@operation("POST", "/models/{mid}/global/inserts/confirm")
def confirm_global_inserts(mid: str):
    return _call(_s(mid).confirm_global_inserts)


@operation("POST", "/models/{mid}/global/inserts/discard")
def discard_global_inserts(mid: str):
    return _call(_s(mid).discard_global_inserts)


@operation("POST", "/models/{mid}/global/slides/expand")
def expand_global_slides(mid: str, req: GlobalRunnerExpandReq):
    return _call(_s(mid).expand_global_slides, req.seed_face, req.seeds, req.manual)


@operation("POST", "/models/{mid}/global/slides/confirm")
def confirm_global_slides(mid: str):
    return _call(_s(mid).confirm_global_slides)


@operation("POST", "/models/{mid}/global/slides/discard")
def discard_global_slides(mid: str):
    return _call(_s(mid).discard_global_slides)


@operation("POST", "/models/{mid}/global/gates/search")
def search_global_gates(mid: str):
    return _call(_s(mid).search_global_gates)


@operation("POST", "/models/{mid}/global/gates/expand")
def expand_global_gates(mid: str, req: GlobalGateExpandReq):
    return _call(_s(mid).expand_global_gates, req.seed_faces)


@operation("POST", "/models/{mid}/global/gates/confirm")
def confirm_global_gates(mid: str):
    return _call(_s(mid).confirm_global_gates)


@operation("POST", "/models/{mid}/global/gates/discard")
def discard_global_gates(mid: str):
    return _call(_s(mid).discard_global_gates)


@operation("GET", "/models/{mid}/small_shells")
def small_shells(mid: str):
    model = _s(mid).m
    return _ok([asdict(shell) for shell in model.small_shells.values()])


@operation("GET", "/models/{mid}/topology_edges")
def topology_edges(mid: str):
    model = _s(mid).m
    return _ok([{"id": edge_id, **asdict(edge)} for edge_id, edge in model.topology_edges.items()])


@operation("GET", "/models/{mid}/preview")
def preview(mid: str, seed_face: int, feature_type: str | None = None):
    return _call(_s(mid).preview, seed_face, feature_type)


@operation("POST", "/models/{mid}/grow")
def grow(mid: str, req: GrowReq):
    """点击种子面（若有草稿则先隐式确认）。"""
    return _call(_s(mid).grow, req.seed_face, req.feature_type, req.manual)


@operation("GET", "/models/{mid}/draft")
def draft(mid: str):
    return _call(_s(mid).view)


@operation("POST", "/models/{mid}/draft/type")
def set_type(mid: str, req: TypeReq):
    return _call(_s(mid).set_type, req.feature_type)


@operation("POST", "/models/{mid}/draft/edit")
def edit(mid: str, req: EditReq):
    """调整当前单个草稿的面集。"""
    return _call(_s(mid).edit, req.add, req.remove)


@operation("POST", "/models/{mid}/draft/confirm")
def confirm(mid: str):
    return _call(_s(mid).confirm)


@operation("POST", "/models/{mid}/draft/discard")
def discard(mid: str):
    return _call(_s(mid).discard)


@operation("GET", "/models/{mid}/followups")
def followups(mid: str):
    return _ok(_s(mid).get_followups())


@operation("POST", "/models/{mid}/followups/discard")
def discard_followups(mid: str, req: DiscardFollowupsReq):
    return _call(_s(mid).discard_followups, req.followup_ids)


@operation("POST", "/models/{mid}/followups/{index}/grow")
def grow_followup(mid: str, index: int):
    return _call(_s(mid).start_followup, index)


@operation("POST", "/models/{mid}/followups/{index}/preview")
def preview_followup(mid: str, index: int):
    """Preview a followup without confirming the current draft."""
    return _call(_s(mid).preview_followup, index)


@operation("POST", "/models/{mid}/followups/grow_all")
def grow_followups_batch(mid: str, req: BatchGrowReq):
    """一次性把待处理后续特征生成为批量草稿，不占用单个 draft。"""
    return _call(_s(mid).grow_followups_batch, req.feature_type)


@operation("GET", "/models/{mid}/batch")
def batch(mid: str):
    return _ok(_s(mid).get_batch())


@operation("POST", "/models/{mid}/batch/confirm_all")
def batch_confirm_all(mid: str):
    return _call(_s(mid).confirm_batch_all)


@operation("POST", "/models/{mid}/batch/{batch_id}/confirm")
def batch_confirm(mid: str, batch_id: str):
    return _call(_s(mid).confirm_batch_item, batch_id)


@operation("POST", "/models/{mid}/batch/{batch_id}/discard")
def batch_discard(mid: str, batch_id: str):
    return _call(_s(mid).discard_batch_item, batch_id)


@operation("POST", "/models/{mid}/similar")
def similar(mid: str):
    """F：查找相似，默认全选。"""
    return _call(_s(mid).find_similar)


@operation("POST", "/models/{mid}/similar/confirm")
def similar_confirm(mid: str, req: ExcludeReq):
    return _call(_s(mid).confirm_similar, req.exclude)


@operation("POST", "/models/{mid}/complement/parting")
def complement(mid: str):
    """P：胶位标完后，按胶位轮廓生成分型面草稿。"""
    return _call(_s(mid).complement_parting)


@operation("POST", "/models/{mid}/text/box")
def text_box(mid: str, req: FacesReq):
    return _call(_s(mid).text_box, req.face_ids)


@operation("GET", "/models/{mid}/feature_parameters")
def model_feature_parameters(mid: str):
    return _ok(feature_parameters(_s(mid)))


@operation("GET", "/models/{mid}/records")
def records(mid: str):
    return _ok(list(_s(mid).records.values()))


@operation("GET", "/models/{mid}/coverage")
def coverage(mid: str, top: int = 20):
    return _ok(_s(mid).coverage(top))


@operation("GET", "/models/{mid}/click_report")
def click_report(mid: str):
    return _ok(_s(mid).click_report())


@operation("POST", "/models/{mid}/export")
def export(mid: str, req: ExportReq):
    data = _jsonable(_s(mid).export())
    if req.path:
        with open(req.path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
    return data


@operation("DELETE", "/models/{mid}")
def close(mid: str):
    SESSIONS.pop(mid, None)
    return {"status": "closed"}
