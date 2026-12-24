"""缝合后短边塌缩成无曲线退化边的回归测试。"""
from pathlib import Path

import numpy as np
import pytest

from semiface import load_params
from semiface.geometry import _sew, load_step

STEP = Path(r"D:\jk\Code\work\dekangkeji\模具\塑胶模具-CC08-CO1\塑胶模具-CC08-CO1-全部上色.step")


@pytest.mark.skipif(not STEP.exists(), reason="本机没有 CC08 测试模型")
def test_sewing_repairs_degenerate_face_wire():
    """CC08 面 968 的细碎短边被缝合塌缩后，应恢复真实面积、质心和面号。"""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopExp import TopExp
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS
    import OCP.collections as C

    params = load_params()
    sewn, fmap, info = _sew(load_step(str(STEP)), params["geometry"])
    assert info["sewn"]
    assert info.get("repaired_faces", 0) >= 1
    assert fmap.Size() == 4035
    face = TopoDS.Face(fmap.FindKey(968))
    assert BRepCheck_Analyzer(face).IsValid()
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    centroid = props.CentreOfMass()
    assert props.Mass() == pytest.approx(64.23, abs=0.1)
    assert np.allclose([centroid.X(), centroid.Y(), centroid.Z()],
                       [233.633, 89.807, -72.861], atol=0.05)
    check = C.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapes_s(sewn, TopAbs_FACE, check)
    assert check.Size() == fmap.Size()
