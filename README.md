# SemiFace 半自动面标注服务

[特征传播与阻断规则表](./FeatProp-特征传播与阻断规则.xlsx) 汇总 PowerCAM 的选面顺序、种子要求、扩散边界、加工归层和默认阈值。业务定义见[模具特征判定准则](docs/模具特征判定准则.md)。

版本：0.1.1（见 `VERSION.txt`）

SemiFace 是一个本地运行的半自动特征标注引擎。人在 PowerMill 里点一个种子面，服务按几何规则把整个特征“长”出来并自动填写属性卡；特征类型由人判断，必要时微调。

- 几何内核：OCP（OpenCascade 7.8+，cadquery-ocp）
- 接口：FastAPI，HTTP + JSON，默认 `http://127.0.0.1:8765`
- 运行时：自带内嵌 Python 3.12（`python/`），目标机器无需另装 Python
- 特征类型：孔、坑位、镶件位、行位槽、虎口、流道、刻字、分型面、胶位面等，并自动给出坡度四类结果

## 当前状态

- 引擎与 HTTP 服务可用；测试件上 17 项自动化测试全部通过。
- **PowerCAM / PowerMill 侧尚未接入**：本仓库只包含服务端，PowerCAM（VB.NET）源码中还没有调用本服务的代码。目前只能通过浏览器 `/docs` 或 HTTP 客户端测试。
- 服务不直接操作 PowerMill：点选、高亮、灰显、建层都由 PowerCAM 侧实现。将来 PowerCAM 通过 REST 调用本服务，本服务只负责几何计算。

## 目录结构

```
SemiFace\
├─ app\                    服务源码（Python 包 + 测试）
│  ├─ semiface\            引擎与服务实现
│  │  ├─ params.yaml       参数字典（全部阈值、颜色、版本号）
│  │  ├─ geometry.py       STEP → 面属性、带边类型的邻接图、同轴组
│  │  ├─ step_names.py     STEP 壳体名称 → SemiFace 面（对齐 PowerMILL 组件名）
│  │  ├─ enclosure.py      通用拓扑封闭：找被特征面围住的未标注面
│  │  ├─ grow.py           按规则动作扩散（in/pass/reject/stop）
│  │  ├─ features.py       各特征规则包、坡度四类、刻字簇、类型推荐
│  │  ├─ measure.py        属性卡自动测量 + 结构完整性质量门
│  │  ├─ session.py        草稿/隐式确认/相似/补集/记录/导出
│  │  └─ service.py        HTTP 接口（FastAPI）
│  ├─ tests\               自动化测试（含 test_part.step 测试件）
│  ├─ README.md            引擎设计、完整接口表、面编号说明
│  └─ requirements.txt
├─ installer\
│  └─ SemiFace.iss         Inno Setup 6 打包脚本
├─ python\                 内嵌 Python 3.12 运行时与依赖（约 303MB，交付产物）
├─ install.bat             安装到 %LOCALAPPDATA%\SemiFace，创建桌面快捷方式
├─ uninstall.bat           卸载
├─ start_service.bat       启动服务（默认 127.0.0.1:8765）
├─ selftest.bat            自检：跑全部自动化测试并写 selftest_report.txt
└─ VERSION.txt             版本号
```

## 特征实现文档

各特征的实际实现、扩散规则、质量门与修改约定见：

- 索引：`docs/features/README.md`
- [行位槽种子识别、相似搜索与扩散](docs/README-行位槽种子搜索与扩散.md)
- [镶件位种子识别、分层扩散与凹虎口区分](docs/README-镶件位种子搜索与扩散.md)
- [倒角面识别与加工归层](docs/README-倒角面识别与扩散.md)
- [虎口种子搜索、独立配对与扩散](docs/features/虎口.md)
- 面 ID / PowerMILL 名称：`docs/features/面ID与PowerMILL名称.md`
- 拓扑封闭：`docs/features/拓扑封闭.md`

修改某个特征的 `normalize()`、`step()`、`measure()`、`quality_gate()` 或 `params.yaml` 阈值时，必须同步更新对应特征文档；修改 `step_names.py` 或面名映射时更新《面 ID 与 PowerMILL 名称》；修改 `enclosure.py` 或封闭面用法时更新《拓扑封闭》。

## 快速开始（使用）

1. 把压缩包完整解压到任意目录（不要在压缩包里直接运行）。
2. 双击 `install.bat`，默认安装到 `%LOCALAPPDATA%\SemiFace`，无需管理员权限，并在桌面创建快捷方式。
   也可指定目录：`install.bat D:\SemiFace`。
3. 运行安装目录里的 `selftest.bat`，看到 `[通过]` 即可使用。
4. 双击桌面「SemiFace 半自动面标注服务」，或运行 `start_service.bat`。
5. 浏览器打开 `http://127.0.0.1:8765/docs` 查看并试用接口。

不想安装也可以直接双击 `start_service.bat` 绿色运行。换端口：`start_service.bat 8766`；换监听地址：`start_service.bat <端口> <地址>`。关闭窗口即停止服务。

## 开发与调试

依赖安装（使用内嵌运行时则跳过）：

```bash
pip install -r app/requirements.txt
```

跑测试：

```bash
cd app
python -m pytest -q tests
```

不装 Python 时用自带运行时：

```bat
cd app
set PYTHONPATH=%CD%
..\python\python.exe -m pytest -q -p no:cacheprovider tests
```

启动服务（开发模式）：

```bat
set PYTHONPATH=<仓库根>\app
set PYTHONUTF8=1
python\python.exe -m uvicorn semiface.service:app --host 127.0.0.1 --port 8765
```

所有阈值、颜色、缝合容差在 `app/semiface/params.yaml`，修改后重启服务生效；`POST /models/load` 返回的 `params_version` 可用于客户端校验参数版本。

## 接口概览

完整接口表、草稿字段说明与调用示例见 [`app/README.md`](app/README.md)。核心接口：

| 方法 | 路径 | 用途 |
|---|---|---|
| POST | `/models/load` `{path, operator}` | 加载 STEP，返回 `model_id`、面数、坡度四类、刻字簇 |
| GET | `/models/{id}/faces` | 面表（编号、类型、面积、质心、采样点、标签） |
| POST | `/models/{id}/grow` `{seed_face, feature_type?}` | 点种子面生长 |
| POST | `/models/{id}/similar` | 查找相似特征 |
| POST | `/models/{id}/export` `{path?}` | 导出层（层名 = 特征名）、颜色、记录、埋点 |

`/docs` 交互文档由 FastAPI 自带；`/openapi.json` 可直接取接口元数据。

## 面编号

- 引擎面号 = `TopExp.MapShapes(shape, FACE)` 的 1 起始索引，是服务加载 STEP 后内部枚举出的序号。
- **它不是 PowerMill 的曲面编号**，两者没有直接对应关系。
- 获取方式：`GET /models/{id}/faces` 返回每行的 `face` 编号和 `centroid` / `sample_point`。用位置与 PowerMill 中选中的曲面做匹配，即可得到引擎面号。
- 不要硬编码面号：重新导出或修复模型后拓扑顺序可能变化。将来由 PowerCAM 侧做一次“曲面号 ↔ 引擎面号”映射表并缓存。

## 测试

- **自检**：`selftest.bat`，跑完整测试（17 项），不占用 8765 端口，服务开着也能跑。
- **接口冒烟**：启动服务后用 `/docs` 调一轮 `load → faces → grow → similar → export`；测试件为 `app/tests/legacy/test_part.step`。
- **注意**：每次 `load` 生成新的 `model_id`；已标注的面再次 `grow` 会返回 400「已标注」；质量门不通过时 `confirm` 返回 `status:"blocked"`，草稿保留。

## 打包

在 Windows 上安装 Inno Setup 6，打开 `installer/SemiFace.iss` 编译，输出 `installer/Output/SemiFace-Setup-0.1.1.exe`。打包脚本会收录 `python/` 运行时，编译前必须保证它存在。

## 已知限制

- 胶位面、虎口、分型面是第一版启发式，需要在真实模具上调参（`params.yaml`）。
- 流道支持圆/半圆和梯形截面；自由曲面截面只能靠相切边延伸。
- 坑位内切圆按底面 XY 投影计算，适用于朝上的底面；拔模方向固定为 +Z。
- 图例中没有给出孔、坑位、镶件位、刻字的颜色，导出时为 `null`，由 PowerCAM 填写。
- 服务会话只存在内存中，重启即丢，客户端应及时调用 `/export` 落盘。
- 服务无鉴权，设计上只监听本机；不要用 `0.0.0.0` 暴露到局域网。
- `/docs` 的 Swagger UI 资源来自 jsdelivr CDN，离线/受限网络下可能白屏；接口本身不受影响，可用 `/openapi.json` 或任意 HTTP 客户端。
- `python/` 是交付产物（约 303MB），建议不纳入版本库，但运行和打包必须保留。

## 相关文档

- [`app/README.md`](app/README.md)：引擎设计、完整接口表、PowerCAM 调用示例
- [`docs/几何内核与读取内容.md`](docs/几何内核与读取内容.md)：OCP 在 SemiFace 中如何读 STEP，以及 featrec 的 SMLib/usd-brep 读取内容
- `installer/SemiFace.iss`：安装包脚本
