"""Static development server plus an asynchronous DreamPlace bridge.

Set DREAMPLACE_COMMAND to a command accepting two placeholders, for example:
  python scripts/dreamplace_runner.py --input {input} --output {output}
The input and output contract is documented in README.md.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import threading
import time
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
COMMAND = os.environ.get("DREAMPLACE_COMMAND", "").strip()
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()


def public_job(job: dict) -> dict:
    return {key: value for key, value in job.items() if key not in {"process", "request"}}


def run_job(job_id: str) -> None:
    with LOCK:
        job = JOBS[job_id]
        job["status"] = "running"
        job["startedAt"] = time.time()
    try:
        if not COMMAND:
            raise RuntimeError("未配置 DREAMPLACE_COMMAND；请按 README 启动 DreamPlace runner。")
        with tempfile.TemporaryDirectory(prefix="pcb-dreamplace-") as tmp:
            input_path = Path(tmp, "input.json")
            output_path = Path(tmp, "output.json")
            input_path.write_text(json.dumps(job["request"], ensure_ascii=False), encoding="utf-8")
            argv = [part.format(input=str(input_path), output=str(output_path)) for part in shlex.split(COMMAND, posix=os.name != "nt")]
            process = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            with LOCK:
                job["process"] = process
            output, _ = process.communicate()
            if process.returncode:
                raise RuntimeError(f"DreamPlace 退出码 {process.returncode}\n{output[-6000:]}")
            if not output_path.is_file():
                raise RuntimeError("DreamPlace runner 未生成 output.json。")
            result = json.loads(output_path.read_text(encoding="utf-8"))
            placement = result.get("placement")
            if not isinstance(placement, list):
                raise RuntimeError("DreamPlace 输出缺少 placement 数组。")
            with LOCK:
                job.update(status="completed", result=result, log=output[-6000:], finishedAt=time.time())
    except Exception as exc:
        with LOCK:
            job.update(status="failed", error=str(exc), finishedAt=time.time())
    finally:
        with LOCK:
            job.pop("process", None)


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        # A detached Windows development server may not have a writable stderr.
        # Request logging must never be able to abort an API response.
        return

    def translate_path(self, path: str) -> str:
        relative = urlparse(path).path.lstrip("/") or "index.html"
        target = (ROOT / relative).resolve()
        if ROOT not in target.parents and target != ROOT:
            return str(ROOT / "__not_found__")
        return str(target)

    def send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/dreamplace/status":
            return self.send_json(200, {"configured": bool(COMMAND), "running": sum(j["status"] == "running" for j in JOBS.values())})
        if path.startswith("/api/dreamplace/jobs/"):
            job_id = path.rsplit("/", 1)[-1]
            with LOCK:
                job = JOBS.get(job_id)
                payload = public_job(job) if job else None
            return self.send_json(200, payload) if payload else self.send_json(404, {"error": "任务不存在"})
        return super().do_GET()

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/dreamplace/jobs":
            return self.send_json(404, {"error": "not found"})
        try:
            length = int(self.headers.get("content-length", "0"))
            if length <= 0 or length > 128 * 1024 * 1024:
                raise ValueError("请求体大小无效")
            request = json.loads(self.rfile.read(length))
            design = request.get("design", {})
            if not isinstance(design.get("footprints"), list) or not isinstance(design.get("pads"), list):
                raise ValueError("请求缺少有效 design")
            job_id = uuid.uuid4().hex
            job = {"id": job_id, "status": "queued", "createdAt": time.time(), "request": request}
            with LOCK:
                JOBS[job_id] = job
            threading.Thread(target=run_job, args=(job_id,), daemon=True).start()
            self.send_json(202, public_job(job))
        except Exception as exc:
            self.send_json(400, {"error": str(exc)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"PCB placer: http://127.0.0.1:{port}")
    print("DreamPlace backend:", "configured" if COMMAND else "not configured")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
