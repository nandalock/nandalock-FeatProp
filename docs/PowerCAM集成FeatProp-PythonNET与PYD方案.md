# PowerCAM 内置 FeatProp 的构建与使用

工程师启动 PowerCAM 和 PowerMILL 后，进入「智能体编程 → 特征标注」。看到「内置 Python」即表示几何计算在 PowerCAM 进程内完成。此模式无需启动 start_service.bat，无需监听 8765，也无需安装系统 Python。

## 安装更新包

更新包适用于本项目已有的 64 位 PowerCAM 和 .NET Framework 4.8 环境。它只包含改动的程序和识别环境，其余 PowerCAM 组件、配置、项目与刀具库继续使用原安装目录中的文件。

1. 退出 PowerCAM，保留原有项目。若已装过内置版，将原 FeatProp 目录移出运行目录，避免旧模块混入。
2. 解压到原 PowerCAM.exe 所在目录，检查下面三项在同一级。
3. 打开原项目，进入「特征标注」，核对界面显示的引擎、STEP 文件名、面数和映射比例。

```text
PowerCAM.exe
Python.Runtime.dll
FeatProp/
  manifest.json
  Python.NET-LICENSE.txt
  app/semiface/       全部业务模块的 .pyd、params.yaml、build_info.json
  runtime/            私有 CPython 3.12 x64、OCP、NumPy 等依赖
```

本次发布的 35 个业务模块全部编译，包含包入口、几何、缓存、规则、会话、调用桥和 HTTP 适配器。业务目录不带 .py。开发仓库仍保留 Python 源码。运行库中的标准库、第三方包可以包含 .py，不能直接删除。测试与编译工具不参与业务模块发布。

本次更新包约 106.4 MiB，包含替换用的 PowerCAM.exe。新增的 FeatProp 目录和 Python.Runtime.dll 共约 287.1 MiB，其中业务目录约 19 MiB。磁盘几何缓存按模型另外计算。

## 运行原理

- PowerCAM 继续负责 PowerMILL 选面、SurfaceMap、组合写入及刀具库查询。FeatPropClient 的异步方法保留原调用方式。
- FeatPropTransport 选择调用方式。FeatPropPythonHost 首次请求时在专用后台线程初始化 Python.NET，串行处理请求，持有 GIL 时调用 semiface.bridge.dispatch。退出时释放会话并关闭解释器。
- bridge 和 service 分别处理进程内 JSON 与 HTTP。两者共用 runtime 注册的业务函数和请求模型。内置模式不会启动 FastAPI 服务器。两个进程之间不共享未确认的草稿。
- 编译版使用构建时记录的几何代码摘要，几何版本和模型内容相同时可复用磁盘缓存。切换项目后，前端按原会话释放逻辑处理旧模型。
- 解释器和 OCC 与 PowerCAM 共用进程。普通请求错误会返回错误信息，原生库崩溃可能影响整个前端。替换运行库或 .pyd 前须退出 PowerCAM。

## 开发与构建

### 本机一键编译

双击 [Build-PowerCAM.cmd](../scripts/Build-PowerCAM.cmd)，或在 FeatProp 仓库根目录执行下面一行。两种方式都调用同一个脚本，默认同时编译两个模块。

```powershell
.\scripts\Publish-PowerCAM.ps1
```

脚本按自身位置查找工作区，不需要设置路径变量。本机默认使用以下位置。

| 用途 | 相对于 dekangkeji 的路径 |
| --- | --- |
| 前端工程 | agent_design\PowerCAM 2019.3.1.0F\PowerCAM 2019.3.1.0F\PowerCAM\PowerCAM.vbproj |
| 编译工具 | gu\1201\_fp_embed_work\tools |
| 唯一发布目录 | gu\1201\_fp_embed_work\PowerCAM-FeatProp-x64 |

看到 `PowerCAM overlay ready` 表示成功。每次构建都使用同一个发布目录，编译和导入校验成功后才替换旧版。不要在发布目录里存放个人文件。旁边的 .msbuild 和 cython-build 是可复用的中间文件。构建不会修改正在运行的 PowerCAM，启用新版请按上面的安装步骤操作。

### 在其他目录构建

需要项目自带的 python 目录，包括 include 和 libs，以及可构建现有 PowerCAM.vbproj 的 VS 2022 MSBuild、.NET Framework 4.8 和项目依赖。若目录布局不同，可单独指定任意参数。准备工具时使用有 pip 的 64 位 Python 3.12。

```powershell
python -m pip install --no-deps --only-binary=:all: --target D:\Build\tools -r scripts\build-requirements.txt
.\scripts\Publish-PowerCAM.ps1 -PowerCAMProject 'D:\项目\PowerCAM\PowerCAM.vbproj' -Tools D:\Build\tools -Output D:\Build\PowerCAM-FeatProp-x64
```

自定义输出路径需使用新目录，脚本只自动替换默认发布目录。脚本使用 Cython 和 Zig 编译 app/semiface 中的全部 Python 文件，逐个导入并核对 .pyd 后缀和所在目录，再构建 PowerCAM。若新增子包，脚本将停止，须先扩展目录处理。更换编译器版本时使用新的输出父目录，避免复用旧缓存。

发布时只打包输出目录中的 PowerCAM.exe、Python.Runtime.dll 和完整 FeatProp 目录。保留 .pdb 和 .xml 用于开发排查。仅重新编译 VB 工程不会更新 .pyd。

## 切换与排查

默认模式 auto 在发现 FeatProp/manifest.json 后选择内置引擎。缺少清单时使用 HTTP。指定服务地址的客户端仍走 HTTP。若已选择内置引擎但初始化失败，先检查包完整性，程序不会自动把同一请求重发给另一套会话。

需要对照时，先启动原服务，在 PowerCAM 运行目录的 PowerShell 中执行以下命令。切换模式前先退出原 PowerCAM。

```powershell
$env:POWERCAM_FEATPROP_MODE = 'http'
.\PowerCAM.exe
```

同一终端改为 embedded 可强制使用内置版，改为 auto 可恢复默认。初始化和识别异常日志位于 %LOCALAPPDATA%\SemiFace 下的 PowerCAM-embedded.log 和 PowerCAM-python.log。

## 本次验收

- 35 个模块逐个导入通过。实际 PowerCAM 窗口显示「内置 Python」，CC08 从磁盘缓存加载 4035 面，映射 100%，未匹配 0 面。
- 实际客户端对照得到 4 组虎口，32 张主体面、28 张过渡面。已检查放弃、确认、参数刷新、重置与释放。此项为客户端调用验证，未在用户的 PowerMILL 项目写入测试组合。
- 发布版完整回归 202 项通过、1 项跳过、2 项失败。原提交 1c2e32c 同样复现两项镶件位差异。CB74 的手选结果为 12 面，测试预期 35 面。CB82 自动队列包含 490，测试预期未包含。保留原测试与业务规则，单独跟进。
