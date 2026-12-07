"""生成测试件：一块 120×80×40 的模板，上面放各类特征。顶面 z=40。

特征坐标表（测试用例按这里断言）：
  盲孔×3   Ø4 深10   (10,10) (10,20) (10,30)
  通孔     Ø6        (10,60)
  镶件位   20×15 深8 直壁直角      x25–45 y5–20
  圆角坑   20×14 深6 圆角 r1.5     x55–75 y5–19
  锥坑     底 r4 → 顶 r7 深8       中心 (110,65)
  行位槽   40×6 深5                x25–65 y30–36
  虎口     底16×12 → 顶12×8 高6   x85–101 y5–17（凸台，台顶倒角0.8；朝模具中心的是 -X、+Y 两面）
  流道     半圆 R3 沿 X，y=50，x0–80；被 Ø8 通孔 (40,50) 切断
  水口     锥形 R3→R1.5 沿 X，y=50，x80–85（流道末端）
  刻字     深0.3 的笔画簇          x85–106 y40–48
"""
from __future__ import annotations

import sys

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
from OCP.IFSelect import IFSelect_RetDone
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt


def box(x0, y0, z0, x1, y1, z1):
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape()


def cyl_z(x, y, r, z0, z1):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z0), gp_Dir(0, 0, 1)), r, z1 - z0).Shape()


def filleted_box(x0, y0, z0, x1, y1, z1, r):
    s = box(x0, y0, z0, x1, y1, z1)
    mk = BRepFilletAPI_MakeFillet(s)
    ex = TopExp_Explorer(s, TopAbs_EDGE)
    while ex.More():
        mk.Add(r, TopoDS.Edge(ex.Current()))
        ex.Next()
    return mk.Shape()


def frustum(x0, y0, x1, y1, z0, inset, h):
    def rect(a, b, c, d, z):
        p = BRepBuilderAPI_MakePolygon()
        for x, y in ((a, b), (c, b), (c, d), (a, d)):
            p.Add(gp_Pnt(x, y, z))
        p.Close()
        return p.Wire()
    ts = BRepOffsetAPI_ThruSections(True, True)
    ts.AddWire(rect(x0, y0, x1, y1, z0))
    ts.AddWire(rect(x0 + inset, y0 + inset, x1 - inset, y1 - inset, z0 + h))
    ts.Build()
    return ts.Shape()


def chamfer_top_edges(shape, z_top, d):
    """给 z=z_top 处的所有边倒角（模拟虎口台顶的倒角环）。"""
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    mk = BRepFilletAPI_MakeChamfer(shape)
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge(ex.Current())
        b = Bnd_Box()
        BRepBndLib.Add_s(e, b)
        if abs(b.CornerMin().Z() - z_top) < 1e-3 and abs(b.CornerMax().Z() - z_top) < 1e-3:
            mk.Add(d, e)
        ex.Next()
    return mk.Shape()


def cut(a, b):
    return BRepAlgoAPI_Cut(a, b).Shape()


def fuse(a, b):
    return BRepAlgoAPI_Fuse(a, b).Shape()


def build_test_part():
    s = box(0, 0, 0, 120, 80, 40)
    for y in (10, 20, 30):
        s = cut(s, cyl_z(10, y, 2.0, 30, 45))              # 盲孔 Ø4 深10
    s = cut(s, cyl_z(10, 60, 3.0, -5, 45))                  # 通孔 Ø6
    s = cut(s, box(25, 5, 32, 45, 20, 45))                  # 镶件位
    s = cut(s, filleted_box(55, 5, 34, 75, 19, 46, 1.5))    # 圆角坑
    cone = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(110, 65, 32), gp_Dir(0, 0, 1)), 4.0, 4.0 + 3.0 * 9 / 8, 9.0).Shape()
    s = cut(s, cone)                                        # 锥坑（深8，顶面以上多出1）
    s = cut(s, box(25, 30, 35, 65, 36, 45))                 # 行位槽
    s = fuse(s, chamfer_top_edges(frustum(85, 5, 101, 17, 40, 2.0, 6.0), 46.0, 0.8))  # 虎口凸台（台顶倒角 0.8）
    runner = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-1, 50, 40), gp_Dir(1, 0, 0)), 3.0, 81).Shape()
    s = cut(s, runner)                                      # 半圆流道
    s = cut(s, cyl_z(40, 50, 4.0, -5, 45))                  # 切断流道的 Ø8 通孔
    gate = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(80, 50, 40), gp_Dir(1, 0, 0)), 3.0, 1.5, 5.0).Shape()
    s = cut(s, gate)                                        # 流道末端锥形水口
    for (x0, y0, x1, y1) in [(85, 40, 86, 48), (85, 47, 89, 48),          # “7”
                             (91, 40, 95, 41), (94, 40, 95, 48), (91, 47, 95, 48),  # “3”
                             (99, 40, 100, 48), (99, 40, 103, 41), (99, 47, 103, 48)]:  # “B”(简化)
        s = cut(s, box(x0, y0, 39.7, x1, y1, 41))
    u = ShapeUpgrade_UnifySameDomain(s, True, True, True)
    u.Build()
    return u.Shape()


def write_step(shape, path):
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    assert w.Write(path) == IFSelect_RetDone


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "test_part.step"
    write_step(build_test_part(), out)
    print("written", out)
