"""Compile every SemiFace module for the private CPython x64 runtime. Output is separate from sources."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.metadata as meta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "app" / "semiface"
RUNTIME = ROOT / "python"
PYTHON = RUNTIME / "python.exe"


def compile_module(src, tools, cache, dest):
    stem = src.stem
    name = "semiface" if stem == "__init__" else "semiface." + stem
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    key = hashlib.sha256(src.read_bytes() + Path(__file__).read_bytes() +
                         sys.version.encode()).hexdigest()[:20]
    work = cache / (stem + "-" + key)
    work.mkdir(parents=True, exist_ok=True)
    cfile = work / (stem + ".c")
    dll = work / (stem + suffix)
    if not dll.exists():
        env = dict(os.environ, PYTHONPATH=str(tools), PYTHONNOUSERSITE="1", PYTHONUTF8="1")
        subprocess.run([PYTHON, "-B", "-m", "cython", "-3", "-X", "annotation_typing=False",
                        "-X", "infer_types=False", "--module-name", name,
                        src, "-o", cfile], env=env, check=True)
        temp = work / ("tmp" + suffix)
        subprocess.run([tools / "ziglang/zig.exe", "cc", "-shared", "-O1", "-g0", "-DNDEBUG",
                        "-I" + str(RUNTIME / "include"), cfile, RUNTIME / "libs/python312.lib",
                        "-o", temp], cwd=work, check=True)
        temp.replace(dll)
    shutil.copy2(dll, dest / dll.name)
    print("OK", dll.name, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tools", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new staging directory")
    parser.add_argument("--jobs", type=int, default=2)
    opts = parser.parse_args()
    tools = opts.tools.resolve()
    out = opts.out.resolve()
    if not Path(sys.executable).samefile(PYTHON) or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise SystemExit("Run with FeatProp/python/python.exe (CPython 3.12 x64).")
    if out.exists() and any(out.iterdir()):
        raise SystemExit("Use an empty staging directory.")
    dest = out / "FeatProp/app/semiface"
    dest.mkdir(parents=True)
    sources = sorted(PACKAGE.glob("*.py"), key=lambda p: p.stat().st_size, reverse=True)
    if list(PACKAGE.glob("*/**/*.py")):
        raise SystemExit("Unexpected nested package, update the build layout.")
    cache = out.parent / "cython-build"
    with concurrent.futures.ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        list(pool.map(lambda p: compile_module(p, tools, cache, dest), sources))

    sys.path.insert(0, str(ROOT / "app"))
    from semiface.model_cache import _GEOMETRY_CODE_VERSION
    from semiface import load_params
    params = load_params()
    manifest = dict(api=1, python=sys.version.split()[0], geometry_version=_GEOMETRY_CODE_VERSION,
                    rule_version=params["rule_version"], params_version=params["params_version"],
                    modules=sorted(p.stem for p in sources),
                    dependencies={name: meta.version(name) for name in
                                  ("numpy", "cadquery-ocp-novtk", "PyYAML", "shapely", "pydantic")})
    (dest / "build_info.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copy2(PACKAGE / "params.yaml", dest)
    shutil.copy2(tools / "pythonnet/runtime/Python.Runtime.dll", out)
    shutil.copy2(tools / "pythonnet-3.2.1.dist-info/licenses/LICENSE", out / "FeatProp/Python.NET-LICENSE.txt")

    def ignore(path, names):
        skipped = {"__pycache__"}
        folder = Path(path)
        if folder == RUNTIME:
            skipped.update(("Scripts", "include", "libs", "tcl", "pythonw.exe"))
        if folder == RUNTIME / "Lib/site-packages":
            skipped.update(("pip", "pytest", "_pytest", "py.py"))
        return skipped
    runtime = out / "FeatProp/runtime"
    shutil.copytree(RUNTIME, runtime, ignore=ignore)
    check = """import sys, importlib, json, pathlib
sys.path.insert(0, sys.argv[1])
from semiface import model_cache
base = pathlib.Path(model_cache.__file__).parent
manifest = json.loads((base / 'build_info.json').read_text())
for stem in manifest['modules']:
    mod = importlib.import_module('semiface' if stem == '__init__' else 'semiface.'+stem)
    path = pathlib.Path(mod.__file__)
    assert path.parent == base and path.suffix == '.pyd', path
assert not list(base.rglob('*.py'))
print('Verified', len(manifest['modules']), 'compiled modules in', base)
"""
    subprocess.run([runtime / "python.exe", "-I", "-B", "-c", check, dest.parent], cwd=out, check=True)
    (out / "FeatProp/manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
