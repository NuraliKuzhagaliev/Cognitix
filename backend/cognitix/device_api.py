"""The device gateway: the only part of Cognitix that devices in the field talk to.

It is a separate app on its own port, so the main API (the single-user UI, no accounts) can stay bound to this
computer while cameras on the network reach just these few routes, each behind a device token:

  POST /device/v1/frames                    an uncertain frame for review (feedback.py)
  GET  /device/v1/package                   the package version this device must run
  GET  /device/v1/package/{version}/download that package
  POST /device/v1/status                    what the device runs now, and whether it rolled back (device.py)

Run:  python -m cognitix.device_api        (COGNITIX_DEVICE_HOST, default 127.0.0.1; COGNITIX_DEVICE_PORT, 8010)
Set COGNITIX_DEVICE_HOST=0.0.0.0 to let devices on the network in; put it behind HTTPS (a reverse proxy) when the
network is not your own, since tokens travel in a header.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from . import db, devices, service

MAX_BODY = devices.MAX_FRAME_BYTES * 4 // 3 + 256 * 1024  # base64 JPEG + the JSON around it


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not db.is_initialized():
        db.init()
    yield


app = FastAPI(title="Cognitix device gateway", version="1", lifespan=lifespan, docs_url=None, redoc_url=None,
              openapi_url=None)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"detail": message}, status_code=status)


@app.exception_handler(service.Invalid)
async def _invalid(_: Request, exc: service.Invalid) -> JSONResponse:
    return _error(422, str(exc))


@app.exception_handler(service.NotFound)
async def _not_found(_: Request, exc: service.NotFound) -> JSONResponse:
    return _error(404, "not found")


@app.exception_handler(devices.NotAllowed)
async def _not_allowed(_: Request, exc: devices.NotAllowed) -> JSONResponse:
    return _error(401, str(exc))


@app.exception_handler(devices.TooMany)
async def _too_many(_: Request, exc: devices.TooMany) -> JSONResponse:
    return _error(429, str(exc))


async def _json_body(request: Request) -> Any:
    length = request.headers.get("content-length")
    if length is None or not length.isdigit():
        raise service.Invalid("Content-Length is required")
    if int(length) > MAX_BODY:
        return None
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_BODY:
            return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise service.Invalid("the body must be JSON") from None


@app.get("/device/v1/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/device/v1/frames")
async def frames(request: Request) -> Any:
    device = devices.authenticate(request.headers.get("authorization"))
    devices.count_request(device["id"])  # every request, stored or not: a looser limit than stored frames
    body = await _json_body(request)
    if body is None:
        return _error(413, f"a frame may be at most {devices.MAX_FRAME_BYTES // 2**20} MB")
    return await run_in_threadpool(devices.receive_frame, device, body)  # decoding must not hold up other devices


@app.get("/device/v1/package")
def package(request: Request) -> Any:
    device = devices.authenticate(request.headers.get("authorization"))
    target = devices.target_for(device)
    if target is None:
        return {"version": None}
    return {"version": target["version"], "sha256": target["sha256"], "size_bytes": target["size_bytes"],
            "pinned": target["pinned"], "download": f"/device/v1/package/{target['version']}/download"}


@app.get("/device/v1/package/{version}/download")
def download(version: str, request: Request) -> Any:
    device = devices.authenticate(request.headers.get("authorization"))
    path = devices.package_path(device, version)
    return FileResponse(path, media_type="application/zip", filename=f"cognitix-{version}.zip")


@app.post("/device/v1/status")
async def status(request: Request) -> Any:
    device = devices.authenticate(request.headers.get("authorization"))
    devices.count_request(device["id"], kind="status")
    body = await _json_body(request)
    if body is None:
        return _error(413, "status too large")
    return await run_in_threadpool(devices.record_status, device, body)


def main() -> None:
    import uvicorn

    host = os.environ.get("COGNITIX_DEVICE_HOST", "127.0.0.1")
    port = int(os.environ.get("COGNITIX_DEVICE_PORT", "8010"))
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
