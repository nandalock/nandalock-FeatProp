"""PowerCAM 进程内入口。只匹配已登记的操作，不解析或执行任意 Python 表达式。"""
import inspect
import json
import logging
from pathlib import Path
import sys
import re
from typing import get_type_hints
from urllib.parse import parse_qs, unquote, urlsplit

from pydantic import TypeAdapter, ValidationError

from . import runtime
from .runtime import OPERATIONS, OperationError, SESSIONS

LOG = logging.getLogger(__name__)


def initialize(log_folder, bundle):
    """仅供 .NET 宿主调用，避免绑定到机器上其它同名包。"""
    root = Path(bundle).resolve()
    package = root / "app" / "semiface"
    if Path(__file__).resolve().parent != package:
        raise RuntimeError("加载了错误位置的 semiface")
    release = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if release != json.loads((package / "build_info.json").read_text(encoding="utf-8")):
        raise RuntimeError("内置识别版本清单不一致")
    if release["python"] != sys.version.split()[0]:
        raise RuntimeError("Python 解释器版本不匹配")
    for name in release["modules"]:
        if not (package / (name + ".cp312-win_amd64.pyd")).is_file():
            raise RuntimeError("缺少编译模块 " + name)
    for name in ("OCP", "numpy", "pydantic"):
        if not Path(sys.modules[name].__file__).resolve().is_relative_to(root / "runtime"):
            raise RuntimeError("加载了非内置依赖 " + name)
    try:
        folder = Path(log_folder)
        folder.mkdir(parents=True, exist_ok=True)
        LOG.addHandler(logging.FileHandler(folder / "PowerCAM-python.log", encoding="utf-8"))
    except OSError:
        pass
    return release["rule_version"]


def _route(method, path, handler):
    pattern = re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", path)
    params = inspect.signature(handler).parameters
    # Cython 保留字符串形式的类型注解，不能依赖调用栈推断请求类。
    hints = get_type_hints(handler, vars(runtime))
    validators = {name: TypeAdapter(hints[name]) for name in params}
    return method, re.compile(pattern), handler, params, validators


_ROUTES = [_route(method, path, fn) for (method, path), fn in OPERATIONS.items()]


def _request(method, target, body):
    url = urlsplit(target)
    path = "/" + url.path.lstrip("/")
    for verb, pattern, handler, params, validators in _ROUTES:
        if verb != method:
            continue
        match = pattern.fullmatch(path)
        if not match:
            continue
        values = {k: unquote(v) for k, v in match.groupdict().items()}
        query = parse_qs(url.query, keep_blank_values=True)
        args = {}
        for key, param in params.items():
            validator = validators[key]
            if key == "req":
                args[key] = validator.validate_json(body)
            elif key in values:
                args[key] = validator.validate_python(values[key])
            elif key in query:
                args[key] = validator.validate_python(query[key][-1])
            elif param.default is inspect.Parameter.empty:
                raise OperationError(422, f"缺少参数 {key}")
        return handler(**args)
    raise OperationError(404, "未注册的 FeatProp 操作")


def dispatch(method, target, body_json="{}"):
    try:
        data = _request(method, target, body_json)
        return json.dumps({"ok": True, "data": data}, ensure_ascii=False,
                          allow_nan=False, separators=(",", ":"))
    except OperationError as exc:
        status, message = exc.status, exc.detail
    except ValidationError as exc:
        status, message = 422, "请求参数无效：" + exc.errors()[0]["msg"]
    except (ValueError, OSError) as exc:
        status, message = 400, str(exc)
    except Exception:
        LOG.exception("FeatProp %s %s", method, target)
        status, message = 500, "特征计算失败，请查看本机 FeatProp 日志"
    return json.dumps({"ok": False, "status": status, "message": message}, ensure_ascii=False)


def close_all():
    """由专用线程在应用退出、所有任务完成后调用。"""
    SESSIONS.clear()
