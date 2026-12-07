"""真实模具回归（需要已上色的 STEP）。设置环境变量 FEATPROP_REAL_MOLD=文件路径 后运行，否则跳过。

以《多产品电池盒后模已上色》为准：虎口颜色 0/153/255。
"""
import os

import pytest

from semiface import load_params
from semiface.geometry import build_model
from semiface.session import Session

PATH = os.environ.get("FEATPROP_REAL_MOLD")
pytestmark = pytest.mark.skipif(not PATH or not os.path.exists(PATH), reason="未提供 FEATPROP_REAL_MOLD")
TIGER = (0, 153, 255)
FLAT = (0, 102, 0)


@pytest.fixture(scope="module")
def mold():
    from step_colors import read_colored_step
    shape, cols = read_colored_step(PATH)
    params = load_params()
    m = build_model(shape, params, PATH)
    return m, cols, params


def _groups(m, faces):
    out, seen = [], set()
    for f in sorted(faces):
        if f in seen:
            continue
        st, comp = [f], []
        seen.add(f)
        while st:
            x = st.pop()
            comp.append(x)
            for n in m.neighbors(x):
                if n in faces and n not in seen:
                    seen.add(n)
                    st.append(n)
        out.append(sorted(comp))
    return out


def test_tiger_from_top_collects_all_colored_walls(mold):
    m, cols, params = mold
    groups = _groups(m, {f for f, c in cols.items() if c == TIGER})
    assert groups
    for g in groups:
        ring = {n for f in g for n in m.neighbors(f)}
        tops = {n2 for n in ring for n2 in m.neighbors(n) if cols.get(n2) == FLAT and m.faces[n2].nz > 0.98
                and m.faces[n2].area < 0.08 * m.total_area}
        assert tops, f"虎口 {g} 找不到台顶"
        for t in tops:
            s = Session(m, params)
            v = s.grow(t)
            assert v["feature_type"] == "虎口", (t, v["recommended"])
            assert set(g) <= set(v["faces"]), f"台顶 {t}：缺 {sorted(set(g) - set(v['faces']))}"
            extra = set(v["faces"]) - set(g) - {t}
            assert not extra, f"台顶 {t}：多收 {sorted(extra)}"
            assert v["gate_errors"] == []
