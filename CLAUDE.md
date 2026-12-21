# CLAUDE.md

**项目长期记忆**　涉及模具特征定义、种子搜索、扩散、加工归层或误收分析时，先读[模具特征判定准则](docs/模具特征判定准则.md)。以其中的工程师业务定义为依据，区分典型尺寸和硬性条件。若现有实现与定义冲突，指出差异并保留原文。

本文件是 SemiFace 后端仓库的 Claude Code 指引。

## 项目概况

SemiFace 是一个本地 FastAPI 服务，读取 STEP、建立面邻接、按特征规则做半自动拓扑扩散，供 PowerCAM / PowerMill 前端调用。

- 服务入口：`app/semiface/service.py`
- 几何/面属性：`app/semiface/geometry.py`
- STEP 面名 / PowerMILL 名称：`app/semiface/step_names.py`
- 通用拓扑封闭：`app/semiface/enclosure.py`
- 规则与动作：`app/semiface/features.py`
- 扩散引擎：`app/semiface/grow.py`
- 属性测量/质量门：`app/semiface/measure.py`
- 会话/草稿/确认：`app/semiface/session.py`
- 参数：`app/semiface/params.yaml`
- 测试：`app/tests/`

启动服务：

```powershell
$env:PYTHONPATH = "app"
.\python\python.exe -m uvicorn semiface.service:app --host 127.0.0.1 --port 8765
```

运行测试：

```powershell
$env:PYTHONPATH = "app"
.\python\python.exe -m pytest app/tests -q
```

## 特征文档约定（重要）

每个特征的实现说明放在：

```text
docs/features/<特征名>.md
```

索引在：

```text
docs/features/README.md
```

规则：

1. **MD 只写当前版本**：只描述当前功能、实现和当前限制；不要写新增、修改、测试、验证、版本历史、“最新版”、“本次改动”等内容，不要用变更日志口吻。
2. **一个特征一个文档**，文件名用中文特征名，例如 `docs/features/虎口.md`。
3. **代码与文档同改**。修改以下任一内容时，必须同步更新对应的特征文档：
   - 该特征的 `normalize()`（种子面契约）；
   - 该特征的 `step()`（扩散/穿越/拒绝/停止动作）；
   - `measure.py` 中该特征的属性测量；
   - `quality_gate()` 中该特征的检查；
   - `params.yaml` 中该特征的阈值。
4. **新增特征**：新建 `docs/features/<特征名>.md`，并在 `docs/features/README.md` 的表格中登记。
5. **文档内容**：
   - 种子面要求；
   - 台面/关键面的判定方式；
   - 扩散怎么走、哪些面纳入、哪些面停止；
   - 通过/不通过（质量门）规则；
   - 失败原因与日志字段；
   - 当前限制。
6. **版本**：改阈值时递增 `params.yaml` 的 `params_version`；改规则逻辑时递增 `rule_version`。版本号不写进特征文档。

当前已建文档：

- [虎口](docs/features/虎口.md)
- [行位槽](docs/features/行位槽.md)
- [面 ID 与 PowerMILL 名称](docs/features/面ID与PowerMILL名称.md)
- [拓扑封闭](docs/features/拓扑封闭.md)
- [特征文档索引](docs/features/README.md)

`虎口.md` 作为后续其它特征文档的模板。

**面名/映射同改**：修改 `step_names.py`、`Face.name`、`Model.name_info`、`session.face_table()` 的 `name/bbox` 字段，或 PowerCAM 的 `SurfaceMap.BuildByName()` 时，必须同步更新《面 ID 与 PowerMILL 名称》。

**拓扑模块同改**：修改 `enclosure.py` 或某个特征对封闭面的使用方式时，必须同步更新《拓扑封闭》；拓扑判断保持与特征类型无关，由调用方决定封闭面的用途。

## 当前约束

- 虎口种子面必须直接点击台顶（凸虎口）或底面（凹虎口），`nz >= 0.98`。
- 不允许从侧壁/倒角自动回找台顶；点到侧壁/倒角直接返回 400。
- PowerCAM 不调用 `/preview`，不显示推荐类型；类型由工程师手动选择。
- `/preview` 接口保留，但前端不使用。
- 面身份以 `Face.name`（STEP `SHELL_BASED_SURFACE_MODEL` / `OPEN_SHELL` 名称）为准；PowerCAM 不再按列表顺序映射。名称不可用时才回退顺序映射并提示。
- 虎口穿越面（`pass`）记录在 `passed_faces`，计入 `paint_faces`/导出层，但不进入 `faces`，也不参与质量门。
- 被虎口轮廓围住的未标注面由 `enclosure.py` 找出来，放入 `context_faces`/`paint_faces`，同样不进入 `faces` 和质量门。
- 流道确认后，水口候选进入 `pending_followups`；`POST /models/{id}/followups/grow_all` 一次性生成独立批量草稿，不占用单个 `draft`。批量结果通过 `/batch/{batch_id}/confirm`、`/batch/{batch_id}/discard`、`/batch/confirm_all` 处理；`discard` 永久跳过。
- 行位槽种子可以是槽底、侧壁、台阶、端壁、圆角或槽底孔口锥面；归一化先找槽底，再以槽底为锚点重算，保证同一槽不同种子得到相同结果。
- 行位槽队列通过 `/global/slides/expand|edit|confirm|discard` 处理；`manual=true` 时质量门只提示。确认后 `paint_face_ids` 追加到 PowerMill 组合 `行位槽`。

## 开发过程汇报（重要）

面向本项目开发者汇报时，必须使用中文，按下面的节奏说明工作，不要只给命令和英文思考碎片。

### 执行前

1. 当前要完成什么任务；
2. 准备检查或修改哪些文件；
3. 为什么需要这一步；
4. 预计会得到什么结果。

### 执行中

- 每完成一个阶段，立即用中文汇报进度；
- 执行重要 Python 脚本、测试、数据库或服务操作前，先解释命令的用途；
- 修改算法前，先说明原来的问题和准备修改的逻辑；
- 任务较长时拆成多个可观察的小步骤，不要连续执行大量命令而不汇报进度。

### 测试时

运行任何测试、Python 脚本、服务启动/重启或数据库操作前，必须先在输出中用中文说明：

1. 正在验证什么功能或问题；
2. 运行哪个测试文件、脚本或命令；
3. 使用哪个 STEP/模型、种子面、关键参数；
4. 预计耗时，以及可能慢的原因；
5. 成功和失败分别看什么结果。

测试过程中如果超过约 1 分钟，或需要连续运行多条命令，先说明当前进行到哪一步。不要只让界面停在 `Thinking…`，也不要只给命令让用户猜。测试结束后立即说明实际结果。

### 执行后

1. 实际做了什么；
2. 哪些文件发生了修改；
3. 测试结果是什么；
4. 是否达到预期；
5. 下一步准备做什么。

### 语言与解释

- 所有解释、进度和结论使用中文；专业术语和变量可以保留英文，但必须附中文解释。
- 不要只输出 `True`、`False`、`None`，要说明它们在当前业务中的含义。
- 不要直接倾倒大量原始日志；提取关键结果并翻译。
- 涉及流道、浇口、孔、槽口弧长、拓扑扩散、面识别时，结合实际模具几何解释，帮助非专业程序员理解。
- 不需要内部思维链，需要清晰、持续、可核验的工作汇报。

## 注意事项

- 该仓库可能同时存在用户未提交的改动。不要擅自 `git commit` 或回滚用户改动；如确需提交，先确认范围。
- 修改扩散逻辑后，至少运行 `app/tests/legacy/test_engine.py` 中相关特征的测试。
- 修改后如果服务正在运行，需要重启 uvicorn 才会生效（当前启动命令没有 `--reload`）。
