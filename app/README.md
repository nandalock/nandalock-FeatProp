# featprop · 半自动标注特征传播引擎 v0.1

机器只做两件事：**传播**（点一个种子面，按几何规则把整个特征长出来）和**测量**（自动填属性卡）。
特征类型由人判断。前端方案 B：PowerCAM（C#）在 PowerMill 里点选面，再调用本服务。

## 目录

```
featprop/
  params.yaml     参数字典（所有阈值，带版本号）
  geometry.py     L0 预处理：STEP→面属性、带边类型的邻接图（凹/凸/相切）、同轴组
  grow.py         按代价从低到高生长（瓶颈代价）：调阈值不用重新生长；挂起面按片分组；已标注面作屏障
  features.py     各特征规则包（种子归一化＋吸收/穿越/停止代价）、坡度四类自动、刻字簇、类型推荐
  measure.py      属性卡自动测量＋结构完整性质量门
  session.py      草稿／隐式确认／Tab／±阈值／收挂起片／查找相似／补集／埋点／覆盖率／导出
  service.py      HTTP 接口（FastAPI）
tests/
  make_parts.py   生成测试件（孔、镶件位、圆角坑、锥坑、行位槽、虎口、被孔切断的流道、刻字）
  test_engine.py  种子不变性＋各特征生长与测量
  test_service.py 模拟 PowerCAM 一轮标注
```

## 安装与运行

```bash
pip install -r requirements.txt
python -m pytest -q tests                                 # 16 项测试
uvicorn featprop.service:app --host 127.0.0.1 --port 8765
```

几何内核为 OCP（cadquery-ocp，OpenCascade 7.8+）。

## 面编号

引擎面号 = `TopExp.MapShapes(shape, FACE)` 的 1 起始索引。
如果 PowerMill 里的曲面编号对不上，用 `GET /models/{id}/faces` 返回的 `centroid` / `sample_point` 按位置匹配
（建议在 PowerCAM 里做一次“面号 ↔ PowerMill 曲面”映射表并缓存）。

## 接口

| 方法 | 路径 | 用途 | 对应操作 |
|---|---|---|---|
| POST | `/models/load` `{path, operator}` | 加载 STEP，返回模型号、坡度四类自动结果、刻字簇 | 打开模具 |
| GET | `/models/{id}/faces` | 面表（类型、面积、质心、采样点、坡度类、标签） | 面号对照 |
| GET | `/models/{id}/preview?seed_face=` | 只预览、不改草稿 | 选中未确认时 |
| POST | `/models/{id}/grow` `{seed_face, feature_type?}` | 点击种子：先隐式确认上一个草稿，再按 Top-1 推荐生长 | 左键 |
| POST | `/models/{id}/draft/type` `{feature_type}` | 改类型 | 数字键 1/2/3 |
| POST | `/models/{id}/draft/alternative` | 切换候选解 | Tab |
| POST | `/models/{id}/draft/step` `{direction:±1}` | 逐档调阈值（只停在结果会变化的档位） | +/- |
| POST | `/models/{id}/draft/threshold` `{tau}` | 直接设阈值（不计点击） | 预留给滑条 |
| POST | `/models/{id}/draft/include_patch` `{index}` | 收一整片挂起面 | 点灰色片 |
| POST | `/models/{id}/draft/edit` `{add, remove}` | 逐面加减（兜底） | Ctrl/Alt＋单击 |
| POST | `/models/{id}/draft/confirm` / `discard` | 显式确认 / 放弃 | Enter / Esc |
| POST | `/models/{id}/similar` | 查找相似，默认全选 | F |
| POST | `/models/{id}/similar/confirm` `{exclude}` | 批量保存（只传剔除的编号） | 确认 |
| POST | `/models/{id}/complement/parting` | 胶位面标完后按补集生成分型面 | P |
| POST | `/models/{id}/text/box` `{face_ids}` | 框选刻字 | 框选 |
| GET | `/models/{id}/records` / `coverage` / `click_report` | 记录 / 覆盖率 / 按类型的点击报表 | 仪表盘 |
| POST | `/models/{id}/export` `{path?}` | 导出：层（层名=特征名）、颜色、记录、坡度、埋点 | 落层 |

草稿返回字段：`faces`、`passed_faces`（穿越但不计入，如流道跨过的孔）、`pending_patches`、
`attributes`、`gate_errors`、`recommended`、`tau`、`presets`、`click_count`、`color`。
质量门不通过时，`confirm` 或下一次 `grow` 返回 `status: "blocked"`，草稿保留。

## PowerCAM 侧调用示意（C#）

```csharp
var http = new HttpClient { BaseAddress = new Uri("http://127.0.0.1:8765") };
var body = new StringContent("{\"seed_face\":" + faceId + "}", Encoding.UTF8, "application/json");
var json = await (await http.PostAsync($"/models/{modelId}/grow", body)).Content.ReadAsStringAsync();
// 解析 faces → 在 PowerMill 中高亮；pending_patches → 灰显；attributes → 属性卡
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
