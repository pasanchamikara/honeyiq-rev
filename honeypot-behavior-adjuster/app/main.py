"""
honeypot-behavior-adjuster FastAPI service.

Endpoints:
  POST /adjust    - Apply an action decision and reload OpenCanary
  GET  /config    - Return current OpenCanary config
  GET  /health    - Liveness check
"""
import subprocess
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from .config_writer import OpenCanaryConfigWriter

app = FastAPI(title="HoneyIQ Behavior Adjuster", version="0.1.0")
_writer = OpenCanaryConfigWriter()


class AdjustRequest(BaseModel):
    action: str               # "block" | "troll" | "log"
    source_ip: Optional[str] = None
    session_id: Optional[str] = None
    reload: bool = True       # Whether to reload OpenCanary after writing


class AdjustResponse(BaseModel):
    success: bool
    action: str
    config_path: str
    reload_stdout: str = ""
    reload_stderr: str = ""
    reload_returncode: int = 0


@app.post("/adjust", response_model=AdjustResponse)
def adjust(req: AdjustRequest):
    if req.action not in ("block", "troll", "log"):
        raise HTTPException(400, f"Invalid action: {req.action!r}. Must be block/troll/log")

    try:
        _writer.apply_action(
            action=req.action,
            source_ip=req.source_ip,
            session_id=req.session_id,
        )
    except Exception as e:
        raise HTTPException(500, f"Failed to write config: {e}")

    reload_result = subprocess.CompletedProcess("", 0, "", "")
    if req.reload:
        try:
            reload_result = _writer.reload_daemon()
        except Exception as e:
            raise HTTPException(500, f"Failed to reload daemon: {e}")

    return AdjustResponse(
        success=True,
        action=req.action,
        config_path=_writer.config_path,
        reload_stdout=reload_result.stdout,
        reload_stderr=reload_result.stderr,
        reload_returncode=reload_result.returncode,
    )


@app.get("/config")
def get_config():
    try:
        return _writer.read_config()
    except FileNotFoundError:
        return _writer._default_config()


@app.get("/health")
def health():
    import os
    return {
        "config_exists": os.path.exists(_writer.config_path),
        "config_path": _writer.config_path,
    }
