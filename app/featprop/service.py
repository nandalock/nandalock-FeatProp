"""HTTP 服务：PowerCAM（C#）在 PowerMill 中点选面后调用。

启动：uvicorn featprop.service:app --host 127.0.0.1 --port 8765
所有面编号均为引擎面号（见 /faces 返回的质心、采样点，用于与 PowerMill 曲面对照）。
"""
from __future__ import annotations

import json
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from . import load_params
from .session import Session, _jsonable

app = FastAPI(title="半自动标注 · 特征传播服务", version="0.1.0")
SESSIONS: dict[str, Session] = {}


class LoadReq(BaseModel):
    path: str
    operator: str = ""
    params_path: str | None = None


class GrowReq(BaseModel):
    seed_face: int
    feature_type: str | None = None


class TypeReq(BaseModel):
    feature_type: str


class StepReq(BaseModel):
    direction: int = 1


class TauReq(BaseModel):
    tau: float
    counted: bool = False


class PatchReq(BaseModel):
    index: int


class EditReq(BaseModel):
    add: list[int] = []
    remove: list[int] = []


class FacesReq(BaseModel):
    face_ids: list[int]


class ExcludeReq(BaseModel):
    exclude: list[int] = []


class ExportReq(BaseModel):
    path: str | None = None


def _s(mid: str) -> Session:
    if mid not in SESSIONS:
        raise HTTPException(404, f"模型会话不存在：{mid}")
    return SESSIONS[mid]


def _ok(x):
    return JSONResponse(_jsonable(x))


def _call(fn, *a, **k):
    try:
        return _ok(fn(*a, **k))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/models/load")
def load(req: LoadReq):
    try:
        params = load_params(req.params_path)
        s = Session.open(req.path, params, req.operator)
    except (ValueError, OSError) as e:
        raise HTTPException(400, str(e))
    mid = uuid.uuid4().hex[:12]
    SESSIONS[mid] = s
    return _ok({"model_id": mid, "face_count": len(s.m.faces), "slope_auto": s.slope,
                "text_groups": s.text_groups, "params_version": params["params_version"]})


@app.get("/models/{mid}/faces")
def faces(mid: str):
    return _ok(_s(mid).face_table())


@app.get("/models/{mid}/preview")
def preview(mid: str, seed_face: int, feature_type: str | None = None):
    return _call(_s(mid).preview, seed_face, feature_type)


@app.post("/models/{mid}/grow")
def grow(mid: str, req: GrowReq):
    """点击种子面（若有草稿则先隐式确认）。"""
    return _call(_s(mid).grow, req.seed_face, req.feature_type)


@app.get("/models/{mid}/draft")
def draft(mid: str):
    return _call(_s(mid).view)


@app.post("/models/{mid}/draft/type")
def set_type(mid: str, req: TypeReq):
    return _call(_s(mid).set_type, req.feature_type)


@app.post("/models/{mid}/draft/alternative")
def alternative(mid: str):
    """Tab：切换候选解。"""
    return _call(_s(mid).next_alternative)


@app.post("/models/{mid}/draft/step")
def step(mid: str, req: StepReq):
    """+/- 键：逐档调阈值。"""
    return _call(_s(mid).step_threshold, req.direction)


@app.post("/models/{mid}/draft/threshold")
def threshold(mid: str, req: TauReq):
    return _call(_s(mid).set_threshold, req.tau, req.counted)


@app.post("/models/{mid}/draft/include_patch")
def include_patch(mid: str, req: PatchReq):
    return _call(_s(mid).include_patch, req.index)


@app.post("/models/{mid}/draft/edit")
def edit(mid: str, req: EditReq):
    """兜底：Ctrl/Alt 逐面加减。"""
    return _call(_s(mid).edit, req.add, req.remove)


@app.post("/models/{mid}/draft/confirm")
def confirm(mid: str):
    return _call(_s(mid).confirm)


@app.post("/models/{mid}/draft/discard")
def discard(mid: str):
    return _call(_s(mid).discard)


@app.post("/models/{mid}/similar")
def similar(mid: str):
    """F：查找相似，默认全选。"""
    return _call(_s(mid).find_similar)


@app.post("/models/{mid}/similar/confirm")
def similar_confirm(mid: str, req: ExcludeReq):
    return _call(_s(mid).confirm_similar, req.exclude)


@app.post("/models/{mid}/complement/parting")
def complement(mid: str):
    """P：胶位标完后，按补集生成分型面草稿。"""
    return _call(_s(mid).complement_parting)


@app.post("/models/{mid}/text/box")
def text_box(mid: str, req: FacesReq):
    return _call(_s(mid).text_box, req.face_ids)


@app.get("/models/{mid}/records")
def records(mid: str):
    return _ok(list(_s(mid).records.values()))


@app.get("/models/{mid}/coverage")
def coverage(mid: str, top: int = 20):
    return _ok(_s(mid).coverage(top))


@app.get("/models/{mid}/click_report")
def click_report(mid: str):
    return _ok(_s(mid).click_report())


@app.post("/models/{mid}/export")
def export(mid: str, req: ExportReq):
    data = _jsonable(_s(mid).export())
    if req.path:
        with open(req.path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
    return JSONResponse(data)


@app.delete("/models/{mid}")
def close(mid: str):
    SESSIONS.pop(mid, None)
    return {"status": "closed"}
