"""读取 STEP 面颜色（XCAF）。返回 (形状, {面号: (r,g,b)})，面号与 build_model(形状) 一致。"""
import OCP.collections as C
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_DocumentTool


def read_colored_step(path):
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    r = STEPCAFControl_Reader()
    r.SetColorMode(True)
    assert r.ReadFile(path) == IFSelect_RetDone
    r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    labs = C.Sequence_TDF_Label()
    st.GetFreeShapes(labs)
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    if labs.Length() == 1:
        shape = st.GetShape_s(labs.Value(1))
    else:
        shape, b = TopoDS_Compound(), BRep_Builder()
        b.MakeCompound(shape)
        for i in range(1, labs.Length() + 1):
            b.Add(shape, st.GetShape_s(labs.Value(i)))
    fm = C.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fm)
    cols = {}
    for i in range(1, fm.Size() + 1):
        c = Quantity_Color()
        if ct.GetColor(fm.FindKey(i), XCAFDoc_ColorSurf, c) or ct.GetColor(fm.FindKey(i), XCAFDoc_ColorGen, c):
            rr, gg, bb = c.Values(Quantity_TOC_sRGB)
            cols[i] = (round(rr * 255), round(gg * 255), round(bb * 255))
    return shape, cols
