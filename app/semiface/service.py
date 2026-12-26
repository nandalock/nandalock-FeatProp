"""SemiFace 的 HTTP 适配器。进程内调用只导入 runtime，不启动 Web 服务。"""
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .runtime import OPERATIONS, PREPARED_MODELS, SESSIONS, OperationError

app = FastAPI(title="SemiFace 半自动面标注服务", version="0.1.0")


@app.exception_handler(OperationError)
async def operation_error(request, exc):
    return JSONResponse({"detail": exc.detail}, status_code=exc.status)


for (method, path), handler in OPERATIONS.items():
    app.add_api_route(path, handler, methods=[method])
