"""One lazy SIFTA subprocess per API instance, serialised like the CPU job queue."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import threading
from uuid import uuid4

from ml.config import REPO_ROOT


class SiftaWorker:
    def __init__(self, *, idle: float = 120, timeout: float = 600) -> None:
        self.idle = idle
        self.timeout = timeout
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._timer: threading.Timer | None = None

    def _start(self) -> subprocess.Popen[bytes]:
        from ml.standalone import WORKER
        return subprocess.Popen(
            [str(WORKER), "-u", "-m", "ml.sifta_service"],
            cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def _stop(self) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None
        proc, self._proc = self._proc, None
        if proc is None:
            return
        # The worker exits on EOF. Bound shutdown even on a broken pipe.
        try:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        finally:
            if proc.stdout:
                proc.stdout.close()

    def close(self) -> None:
        with self._lock:
            self._stop()

    def _expire(self) -> None:
        with self._lock:
            if self._timer is threading.current_thread():
                self._stop()

    def __call__(self, path: Path) -> dict:
        from ml.standalone import Stop
        with self._lock:
            if self._timer:
                self._timer.cancel()
                self._timer = None
            try:
                if self._proc is None or self._proc.poll() is not None:
                    self._stop()
                    self._proc = self._start()
                reply = self._request(self._proc, path)
                self._timer = threading.Timer(self.idle, self._expire)
                self._timer.daemon = True
                self._timer.start()
                return reply
            except Stop:
                self._stop()
                raise
            except (OSError, ValueError, subprocess.SubprocessError):
                self._stop()
                raise Stop("sifta_worker_failed") from None

    def _request(self, proc: subprocess.Popen[bytes], path: Path) -> dict:
        from ml.standalone import Stop
        token = uuid4().hex
        payload = json.dumps([token, str(path)]).encode("ascii") + b"\n"
        expired = threading.Event()

        def abort() -> None:
            expired.set()
            proc.kill()

        deadline = threading.Timer(self.timeout, abort)
        deadline.daemon = True
        deadline.start()
        try:
            assert proc.stdin and proc.stdout
            proc.stdin.write(payload)
            proc.stdin.flush()
            line = proc.stdout.readline(131072)
        finally:
            deadline.cancel()
            deadline.join()
        if expired.is_set():
            raise Stop("sifta_timeout")
        if not line.endswith(b"\n"):
            raise Stop("sifta_worker_failed")
        packet = json.loads(line)
        if not isinstance(packet, list) or len(packet) != 2 or packet[0] != token:
            raise Stop("sifta_worker_failed")
        reply = packet[1]
        if not isinstance(reply, dict):
            raise Stop("sifta_worker_failed")
        if "error" in reply:
            code = reply["error"]
            raise Stop(code if code in ("sifta_load_failed", "sifta_device_error",
                                        "sifta_extraction_failed") else "sifta_worker_failed")
        return reply