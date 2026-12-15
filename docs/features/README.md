# 特征实现文档索引

本目录描述 SemiFace 当前的功能和实现：

- 种子面要求；
- 扩散规则、纳入/停止条件；
- 台面、侧壁、属性测量；
- 质量门和失败原因。

## 文档列表

| 主题 | 文档 |
|---|---|
| 虎口 | [虎口.md](虎口.md) |
| 流道 | [流道.md](流道.md) |
| 水口 | [水口.md](水口.md) |
| 孔 | [孔.md](孔.md) |
| 坑位 | [坑位.md](坑位.md) |
| 行位槽 | [规则摘要](行位槽.md) · [种子搜索与扩散指南](../README-行位槽种子搜索与扩散.md) |
| 镶件位 | [规则摘要](镶件位.md) · [种子搜索与扩散指南](../README-镶件位种子搜索与扩散.md) |
| 胶位面 | [胶位面.md](胶位面.md) |
| 碰穿面 | [碰穿面.md](碰穿面.md) |
| 枕位面 | [枕位面.md](枕位面.md) |
| 平面排气口 | [平面排气口.md](平面排气口.md) |
| 曲面排气口 | [曲面排气口.md](曲面排气口.md) |
| 避空面 | [避空面.md](避空面.md) |
| 配合位 | [配合位.md](配合位.md) |
| 分型面 | [分型面.md](分型面.md) |
| 刻字 | [刻字.md](刻字.md) |
| 面 ID / PowerMILL 名称 | [面ID与PowerMILL名称.md](面ID与PowerMILL名称.md) |
| 拓扑封闭 | [拓扑封闭.md](拓扑封闭.md) |
| 模型方向 | [模型方向.md](模型方向.md) |

新增特征时，在本表追加一行，并新建 `docs/features/<特征名>.md`。

## 维护规则

1. **一个特征一个文档**：文件名用特征中文名，例如 `虎口.md`、`坑位.md`。
2. **只写当前版本**：MD 只描述当前功能、实现和当前限制；不要写新增、修改、测试、验证、版本历史、“最新版”、“本次改动”等内容。
3. **代码与文档同改**：修改 `normalize()`、`step()`、`measure()`、`quality_gate()` 或 `params.yaml` 阈值时，同步更新对应文档。
4. **新增特征**：新建 `docs/features/<特征名>.md`，并在本表登记。

## 相关代码入口

| 文件 | 作用 |
|---|---|
| `app/semiface/features.py` | 各特征 `Rule.normalize()` / `Rule.step()` |
| `app/semiface/grow.py` | 按规则动作扩散（in/pass/reject/stop） |
| `app/semiface/patches.py` | 原始面共面组、连续曲面组、围壁环及口沿 |
| `app/semiface/slide_groove.py` | 行位槽坐标系、包络、扩散判定、截面/滑动空间分析 |
| `app/semiface/slide_search.py` | 行位槽全局相似搜索与自动起始面 |
| `app/semiface/insert_pocket.py` | 镶件位支撑面、固定孔、分层轮廓、候选评分和虎口冲突处理 |
| `app/semiface/measure.py` | 属性测量与 `quality_gate()` |
| `app/semiface/session.py` | 草稿、确认、视图、推荐、全局队列 |
| `app/semiface/step_names.py` | STEP 壳体名 → SemiFace 面 |
| `app/semiface/params.yaml` | 所有阈值与预设 |
