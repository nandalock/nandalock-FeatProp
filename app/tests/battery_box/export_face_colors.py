"""Export the battery-box STEP face colors in FeatProp face-number order."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_DocumentTool


HERE = Path(__file__).resolve().parent
MODEL_NAME = "Battery_Original_715_PowerMill"
DEFAULT_STEP = HERE.parents[4] / "多产品电池盒后模已上色" / MODEL_NAME / f"{MODEL_NAME}.step"
DEFAULT_OUTPUT = HERE / "电池盒_面颜色分类_当前面号.xlsx"
BATTERY_COLORS = {
    (221, 218, 201): "流道",
    (0, 153, 255): "虎口",
    (0, 255, 255): "圆形水口",
    (102, 102, 204): "胶位面",
    (255, 153, 0): "分型面",
    (0, 255, 0): "枕位面",
    (0, 102, 0): "平坦面",
    (255, 255, 0): "陡峭面",
    (255, 0, 255): "排气口",
    (204, 51, 51): "碰穿面",
    (177, 177, 177): "行位槽",
    (255, 242, 131): "浅滩面／水口",
    (204, 204, 204): "垂直面／避空面",
}


def read_face_colors(path: Path) -> dict[int, tuple[int, int, int] | None]:
    doc = TDocStd_Document(TCollection_ExtendedString("battery-box-colors"))
    reader = STEPCAFControl_Reader()
    reader.SetColorMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.Transfer(doc):
        raise ValueError(f"无法读取 STEP：{path}")

    # FeatProp 从 STEPControl_Reader.OneShape() 编号，缝合时保留该顺序。
    # 使用 XCAF 内部同一个 STEP reader 的形状，避免按颜色文档的标签顺序编号。
    faces = IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapes_s(reader.Reader().OneShape(), TopAbs_FACE, faces)
    if not faces.Size():
        raise ValueError(f"STEP 中没有可编号的面：{path}")

    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    result = {}
    for face_id in range(1, faces.Size() + 1):
        face = faces.FindKey(face_id)
        color = Quantity_Color()
        if (color_tool.GetColor(face, XCAFDoc_ColorSurf, color)
                or color_tool.GetColor(face, XCAFDoc_ColorGen, color)):
            result[face_id] = tuple(round(255 * value) for value in color.Values(Quantity_TOC_sRGB))
        else:
            result[face_id] = None
    return result


def group_by_color(face_colors: dict) -> list[dict]:
    groups = {}
    for face_id, rgb in face_colors.items():
        groups.setdefault(rgb, []).append(face_id)

    ordered_colors = [rgb for rgb in BATTERY_COLORS if rgb in groups]
    ordered_colors.extend(sorted(rgb for rgb in groups if rgb is not None and rgb not in BATTERY_COLORS))
    if None in groups:
        ordered_colors.append(None)
    return [
        {
            "name": "未上色" if rgb is None else BATTERY_COLORS.get(rgb, "类别待确认"),
            "rgb": rgb,
            "face_ids": groups[rgb],
        }
        for rgb in ordered_colors
    ]


def main():
    parser = argparse.ArgumentParser(description="按 FeatProp 面号导出电池盒 STEP 的原色分类")
    parser.add_argument("--step", type=Path, default=DEFAULT_STEP, help="用于 FeatProp 的原色 STEP")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出 XLSX 路径")
    parser.add_argument("--node", help="指定 Node.js 可执行文件")
    args = parser.parse_args()

    runtime_node = (
        Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin"
        / ("node.exe" if os.name == "nt" else "node")
    )
    node = args.node or (str(runtime_node) if runtime_node.is_file() else shutil.which("node"))
    if not node:
        parser.error("找不到 Node.js，请指定 --node")
    if args.output.suffix.lower() != ".xlsx":
        parser.error("--output 必须是 .xlsx 路径")

    try:
        face_colors = read_face_colors(args.step.resolve())
        groups = group_by_color(face_colors)
        subprocess.run(
            [node, str(HERE / "write_workbook.mjs"), str(args.output.resolve())],
            input=json.dumps(groups, ensure_ascii=False).encode("utf-8"),
            stdout=subprocess.DEVNULL,
            check=True,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"导出失败：{error}\n")

    print(f"已导出 {len(face_colors)} 个面，{len(groups)} 组：{args.output.resolve()}")


if __name__ == "__main__":
    main()
