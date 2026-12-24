"""CC54：行位槽边界圆倒角种子、分型面避让与避空面二次扩散联动。"""
from pathlib import Path

import pytest

from semiface import load_params
from semiface.model_cache import PreparedModels
from semiface.session import Session

STEP = Path(r"D:\jk\Code\work\dekangkeji\gu\CC54-CO1上色.step")
pytestmark = pytest.mark.skipif(not STEP.exists(), reason="CC54 STEP 不在本机")

# 槽口外侧的锣空过渡面：16 圆倒角 + 1 斜倒角。
ROUND_OR_SLANT = {
    11, 213, 453, 716, 946, 1086, 1986, 2049, 2661, 2664,
    3267, 3456, 3612, 3734, 3844, 4006, 4229,
}
SLANT = {3612}


def test_slide_chamfers_reserved_for_clearance_and_included_after_parting():
    params = load_params()
    m = PreparedModels(disk_cache=True).get(str(STEP), params)
    s = Session(m, params, "test")
    queue = s.expand_global_slides(169, [781, 4773], manual=True)
    assert queue["group_count"] == 3 and len(queue["faces"]) == 44
    assert s.confirm_global_slides()["status"] == "saved"

    reliable, details = set(), {}
    for rec in s.records.values():
        if rec.get("feature_type") != "行位槽":
            continue
        reliable.update(rec.get("clearance_reliable_seed_faces") or ())
        details.update({int(k): v for k, v in
                        (rec.get("clearance_chamfer_details") or {}).items()})
    assert ROUND_OR_SLANT <= reliable
    assert {f for f in ROUND_OR_SLANT if details[f]["type"] == "圆倒角"} == (
        ROUND_OR_SLANT - SLANT)
    assert all(details[f]["category"] == "reliable" for f in ROUND_OR_SLANT)

    found = s.find_parting_seeds(1607)
    view = s.grow_parting(found["seeds"])
    assert not (set(view["faces"]) & ROUND_OR_SLANT)
    assert {1607, 1111} <= set(view["faces"])
    assert set(s.draft.result.ctx.get("parting_slide_chamfers") or ()) >= ROUND_OR_SLANT
    assert s.confirm()["status"] == "saved"
    assert not any(f in s.labels for f in ROUND_OR_SLANT)

    clearance = s.find_clearance_seeds()
    out = s.grow_clearances(clearance["seeds"], include_local_relief=False)
    paint = set(out["paint_faces"])
    assert ROUND_OR_SLANT <= paint
    basis = out["attributes"]["slide_face_basis"]
    assert all((basis.get(str(f)) or {}).get("category") == "reliable_seed"
               for f in ROUND_OR_SLANT)
    assert all((basis.get(str(f)) or {}).get("type") ==
               ("斜倒角" if f in SLANT else "圆倒角") for f in ROUND_OR_SLANT)
