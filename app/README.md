# semiface · 半自动面标注引擎 v0.1

机器只做两件事：**传播**（点一个种子面，按几何规则把整个特征长出来）和**测量**（自动填属性卡）。
特征类型由人判断。PowerCAM（VB.NET）读取 PowerMILL 选面，默认通过 Python.NET 调用内置版，也支持独立 HTTP 服务。详见[集成说明](../docs/PowerCAM集成FeatProp-PythonNET与PYD方案.md)。

## 目录

```
semiface/
  params.yaml     参数字典（所有阈值，带版本号）
  geometry.py     L0 预处理：STEP→面属性、带边类型的邻接图（凹/凸/相切）、同轴组
  grow.py         按规则动作扩散（in/pass/reject/stop）：不用数值代价；已标注面作屏障
  features.py     各特征规则包（种子归一化＋吸收/穿越/拒绝/停止动作）、坡度四类自动、刻字簇、类型推荐
  measure.py      属性卡自动测量＋结构完整性质量门
  session.py      草稿／隐式确认／改类型／逐面加减／查找相似／补集／埋点／覆盖率／导出
  service.py      HTTP 接口（FastAPI）
tests/
  legacy/         原有测试、测试件和生成脚本
  battery_box/    电池盒 STEP 颜色分类基准与 XLSX 导出
```

## 安装与运行

```bash
pip install -r requirements.txt
python -m pytest -q tests                                 # 自动化测试
uvicorn semiface.service:app --host 127.0.0.1 --port 8765
```

几何内核为 OCP（cadquery-ocp，OpenCascade 7.8+）。

几何准备结果按 STEP、几何参数和几何代码版本缓存。服务进程内直接复用内存缓存；进程重启后从磁盘缓存恢复，默认目录 `%LOCALAPPDATA%\SemiFace\geometry_cache`，可用环境变量 `SEMIFACE_GEOMETRY_CACHE` 指定。只改水口、流道等规则参数不会使几何缓存失效。

## 面编号

引擎面号 = `TopExp.MapShapes(shape, FACE)` 的 1 起始索引。
如果 PowerMill 里的曲面编号对不上，用 `GET /models/{id}/faces` 返回的 `centroid` / `sample_point` 按位置匹配
（建议在 PowerCAM 里做一次“面号 ↔ PowerMill 曲面”映射表并缓存）。

## 接口

| 方法 | 路径 | 用途 | 对应操作 |
|---|---|---|---|
| POST | `/models/load` `{path, operator}` | 加载 STEP，返回模型号、坡度四类自动结果、刻字簇 | 打开模具 |
| POST | `/models/{id}/reset` | 丢弃选面和记录，复用几何，返回新的空白会话号 | 重新选面 |
| POST | `/models/{id}/runner/seeds` | 以一个圆柱流道面为参考，返回其他流道种子候选 | 批量找流道 |
| POST | `/models/{id}/tiger/seeds` | 以一个平坦台面为参考，返回其他虎口候选种子 | 批量找虎口 |
| POST | `/models/{id}/seeds/auto` | 按类型自动定位起始面并搜索对应种子 | 自动定位起始面 |
| POST | `/models/{id}/global/runners/expand` | 人工种子加自动候选，一次扩展并预览全部流道 | 扩展流道 |
| POST | `/models/{id}/global/runners/confirm` | 保存全部流道组 | 确认流道 |
| POST | `/models/{id}/global/gates/search` | 从最终流道网络重新扫描水口种子 | 预览水口 |
| POST | `/models/{id}/global/gates/expand` | 一次扩散全部水口种子 | 扩散水口 |
| POST | `/models/{id}/global/gates/confirm` | 保存全部水口组 | 确认水口 |
| POST | `/models/{id}/global/tigers/expand` | 人工种子加自动候选，逐个排队扩展虎口并预览 | 扩散虎口 |
| POST | `/models/{id}/global/tigers/confirm` | 保存全部虎口组 | 确认虎口 |
| GET | `/models/{id}/global` | 当前全局流道 / 水口状态 | 流程刷新 |
| GET | `/models/{id}/faces` | 面表（类型、面积、质心、采样点、坡度类、标签） | 面号对照 |
| GET | `/models/{id}/preview?seed_face=` | 只预览、不改草稿 | 选中未确认时 |
| POST | `/models/{id}/grow` `{seed_face, feature_type?}` | 点击种子：先隐式确认上一个草稿，再按 Top-1 推荐生长 | 左键 |
| POST | `/models/{id}/draft/type` `{feature_type}` | 改类型 | 数字键 1/2/3 |
| POST | `/models/{id}/draft/edit` `{add, remove}` | 逐面加减（兜底） | Ctrl/Alt＋单击 |
| POST | `/models/{id}/draft/confirm` / `discard` | 显式确认 / 放弃 | Enter / Esc |
| POST | `/models/{id}/similar` | 查找相似，默认全选 | F |
| POST | `/models/{id}/similar/confirm` `{exclude}` | 批量保存（只传剔除的编号） | 确认 |
| POST | `/models/{id}/complement/parting` | 胶位面标完后按补集生成分型面 | P |
| POST | `/models/{id}/text/box` `{face_ids}` | 框选刻字 | 框选 |
| GET | `/models/{id}/records` / `coverage` / `click_report` | 记录 / 覆盖率 / 按类型的点击报表 | 仪表盘 |
| POST | `/models/{id}/export` `{path?}` | 导出：层（层名=特征名）、颜色、记录、坡度、埋点 | 落层 |

草稿返回字段：`faces`、`passed_faces`（穿越但不计入，如流道跨过的孔）、
`attributes`、`gate_errors`、`recommended`、`click_count`、`color`。
质量门不通过时，`confirm` 或下一次 `grow` 返回 `status: "blocked"`，草稿保留。

## PowerCAM 侧调用示意（C#）

```csharp
var http = new HttpClient { BaseAddress = new Uri("http://127.0.0.1:8765") };
var body = new StringContent("{\"seed_face\":" + faceId + "}", Encoding.UTF8, "application/json");
var json = await (await http.PostAsync($"/models/{modelId}/grow", body)).Content.ReadAsStringAsync();
// 解析 faces → 在 PowerMill 中高亮；attributes → 属性卡
```

## 已在测试件上验证

- 种子不变性：镶件位、圆角坑（含 8 个圆角面）、锥坑、虎口，点哪个面结果都一样；
- 孔：一次点击收全孔身＋孔底，量出 Ø4、深 10、盲孔、孔口坐标；F 找到另外两个同规格孔，3 个孔共 2 次操作；
- 凹陷类：按你确认的坑位规则判定（围壁全垂直→不是坑位；底不平、Ø3 刀够不到底、开口/底面积比 >1→坑位），并给出坑位／镶件位／行位槽建议；
- 流道：被 Ø8 孔切断的两段流道一次长全，孔只穿越、不计入；
- 刻字：“73 B” 合并为一个刻字特征，深 0.3；
- 屏障与补集：已标注的面不会被再次吞掉；分型面按补集生成；
- 质量门：围壁不足时拦截保存。

## 限制与待办

1. **胶位面、虎口、分型面是第一版启发式**，必须在真实模具上调参（`params.yaml`）。测试件不能代表真实胶位面的复杂度。
2. 流道目前支持圆/半圆（圆柱、圆环）和梯形（平面壁）截面；自由曲面截面流道只能靠相切边延伸。
3. 坑位内切圆按底面 XY 投影计算，适用于朝上的底面。
4. 拔模方向固定为 `pull_direction`（默认 +Z）。侧向（行位方向）特征暂不单独处理。
5. 胶位面颜色在两份资料里不一致（102/102/204 与 255/128/255），目前取图例的值，请确认。
6. 图例中没有给出孔、坑位、镶件位、刻字的颜色，导出时为 null，由 PowerCAM 填写。
