"""Cognitix device agent: keeps the cameras running on the package version Cognitix says, and rolls back on its own.

    python device.py --root /opt/cognitix --server http://COGNITIX:8010 -- --stream rtsp://... --alerts alerts.json

Everything after `--` goes to run.py. The device token is read from COGNITIX_DEVICE_TOKEN. The agent:
  1. asks the device gateway which package version to run (the newest, or the one pinned in Cognitix);
  2. downloads a version it does not have, checks its SHA-256, unpacks it into <root>/versions/<version>/ and runs
     its self-check (the model loads and runs on a frame) before switching;
  3. starts run.py --stream from that version, with uncertain frames going to <root>/outbox and on to Cognitix;
  4. watches the new version for --health-window seconds: if run.py exits or no camera frame gets processed, the
     version is marked failed, the previous one starts again and Cognitix is told (state rolled_back);
  5. reports its state to Cognitix and checks for a new version every --check-every seconds.
A pinned older version is a roll back by hand: the agent switches to it (from disk if it still has it).
A version that crashed or failed its self-check is not tried again by this device (remove it from "failed" in
<root>/state.json to retry). One that processed no camera frame is retried after an hour: the camera may have been
down. A damaged download is retried only when Cognitix offers a package with another SHA-256; a network error is
retried with a growing pause. If the agent stops while a new version is on trial (power loss, a crash), it watches
that version again when it starts, and rolls back if it fails.
Classification and segmentation packages run too, without uncertain frames (those are for detection packages).

Standard library only, Python 3.10+. Each version's own requirements (numpy, OpenCV, ONNX Runtime) are the same
as for run.py.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import ipaddress
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import urllib.parse
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

TOKEN_ENV = "COGNITIX_DEVICE_TOKEN"
API = "/device/v1"
MAX_PACKAGE_BYTES = 2 * 1024**3
KEEP_VERSIONS = 3  # versions kept on disk: the current one, the previous one (for a roll back) and one more
WIN = sys.platform == "win32"
VERSION_RE = re.compile(r"\d{1,6}\.\d{1,6}\.\d{1,6}", re.ASCII)
SHA_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
NO_FRAMES_RETRY_S = 3600.0  # a version that processed no camera frame is tried again after this long
NO_FRAMES = "no camera frame"
INTERRUPTED = "interrupted"  # the agent was stopped during a health window: the trial is not over
MAX_TRIAL_ATTEMPTS = 2  # a version still on trial after this many agent starts is rolled back


def log(msg: str) -> None:
    print(f"[device {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


class Gateway:
    """The device gateway's four routes, with the token in the header."""

    def __init__(self, server: str, token: str, timeout: float = 30.0) -> None:
        self.server, self.token, self.timeout = server.rstrip("/"), token, timeout

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Authorization": f"Bearer {self.token}"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.server + API + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - the user's own server
                return json.loads(resp.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = json.loads(exc.read().decode("utf-8")).get("detail", "")
            except (ValueError, AttributeError):
                pass
            raise GatewayError(f"HTTP {exc.code}: {detail or exc.reason}", exc.code) from None
        except (OSError, ValueError, http.client.HTTPException) as exc:  # HTTPException: a cut or garbled reply
            raise GatewayError(f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}", None) from None

    def target(self) -> dict[str, Any]:
        return self._request("GET", "/package")

    def status(self, body: dict[str, Any]) -> Any:
        return self._request("POST", "/status", body)

    def download(self, version: str, dst: Path) -> None:
        req = urllib.request.Request(f"{self.server}{API}/package/{version}/download",
                                     headers={"Authorization": f"Bearer {self.token}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp, dst.open("wb") as out:  # noqa: S310
                size = 0
                while chunk := resp.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_PACKAGE_BYTES:
                        raise GatewayError("the package is larger than 2 GB", None)
                    out.write(chunk)
                expected = resp.headers.get("Content-Length")
                if expected is not None and expected.isdigit() and int(expected) != size:
                    # The server closed the connection early (e.g. it restarted): a network error, not a bad package.
                    raise GatewayError(f"download of {version} cut short: {size} of {expected} bytes", None)
        except urllib.error.HTTPError as exc:
            raise GatewayError(f"HTTP {exc.code} downloading {version}", exc.code) from None
        except (OSError, http.client.HTTPException) as exc:
            raise GatewayError(f"{type(exc).__name__} downloading {version}: {exc}", None) from None


class GatewayError(Exception):
    def __init__(self, message: str, status: int | None) -> None:
        super().__init__(message)
        self.status = status


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(zip_path: Path, dst: Path) -> None:
    """Unzip, refusing absolute paths and '..' (a package is checked by its hash, but be strict anyway)."""
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = PurePosixPath(info.filename.replace("\\", "/"))
            if name.is_absolute() or ".." in name.parts or (name.parts and ":" in name.parts[0]):
                raise ValueError(f"unsafe path in the package: {info.filename}")
        zf.extractall(dst)


class State:
    """<root>/state.json: the current and previous version, a version on trial (switched to, not yet proven) and the
    versions that failed on this device ({version: {"reason", "at", "sha256"?}})."""

    def __init__(self, root: Path) -> None:
        self.path = root / "state.json"
        data: Any = {}
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("not a JSON object")
            except (OSError, ValueError) as exc:  # e.g. an empty file after a power loss
                bad = self.path.with_name("state.json.bad")
                log(f"{self.path} is damaged ({exc}); kept as {bad.name}, starting from the versions on disk")
                os.replace(self.path, bad)
                data = {"current": _newest_checked(root / "versions"), "trial": False}
        self.current: str | None = _version_or_none(data.get("current"))
        self.previous: str | None = _version_or_none(data.get("previous"))
        # Older agents wrote no "trial": a "previous" may then be a switch that never finished, so check it again.
        trial = data["trial"] if "trial" in data else self.previous is not None
        self.trial: bool = bool(trial) and self.current is not None
        self.trial_attempts: int = int(data.get("trial_attempts") or 0) if self.trial else 0
        self.failed: dict[str, dict[str, Any]] = {}
        for v, why in dict(data.get("failed") or {}).items():
            if _version_or_none(v):  # older agents kept only the reason
                self.failed[v] = why if isinstance(why, dict) else {"reason": str(why), "at": 0.0}

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump({"current": self.current, "previous": self.previous, "trial": self.trial,
                       "trial_attempts": self.trial_attempts, "failed": self.failed}, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def blocked(self, version: str, sha: str | None) -> bool:
        """True if this version failed here and should not be tried again yet."""
        f = self.failed.get(version)
        if not f:
            return False
        if f.get("sha256") and sha and f["sha256"] != sha:
            return False  # a damaged download: Cognitix now offers another file
        if str(f.get("reason", "")).startswith(NO_FRAMES):
            return time.time() - float(f.get("at") or 0) < NO_FRAMES_RETRY_S
        return True


def _newest_checked(versions: Path) -> str | None:
    """The newest version on disk that passed its self-check, to run when state.json is lost."""
    ok = [p.name for p in versions.glob("*") if VERSION_RE.fullmatch(p.name) and (p / ".checked").is_file()
          and (p / "run.py").is_file()] if versions.is_dir() else []
    return max(ok, key=lambda v: tuple(int(x) for x in v.split(".")), default=None)


def _version_or_none(v: Any) -> str | None:
    return v if isinstance(v, str) and VERSION_RE.fullmatch(v) else None


class Runner:
    """One run.py --stream child process of a version."""

    def __init__(self, root: Path, version: str, run_args: list[str], server: str | None) -> None:
        self.version = version
        self.stats_path = root / "logs" / f"stats-{version}.jsonl"
        self.stats_path.parent.mkdir(parents=True, exist_ok=True)
        self.stats_path.unlink(missing_ok=True)
        cmd = [sys.executable, str(root / "versions" / version / "run.py"), *run_args, "--stats", str(self.stats_path)]
        if "--stats-every" not in run_args:
            cmd += ["--stats-every", "15"]
        if package_task(root / "versions" / version) == "detection":  # uncertain frames: detection packages only
            cmd += ["--outbox", str(root / "outbox")]
            if server:
                cmd += ["--feedback-server", server]
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0
        self.started = time.monotonic()
        self.run_id = uuid.uuid4().hex[:16]  # counters restart with every run.py: Cognitix adds up per run
        self.proc = subprocess.Popen(cmd, cwd=root, creationflags=flags)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def stop(self, grace: float = 20.0) -> None:
        if not self.alive():
            return
        try:
            self.proc.send_signal(signal.CTRL_BREAK_EVENT if WIN else signal.SIGTERM)  # run.py stops its cameras
            self.proc.wait(grace)
        except (subprocess.TimeoutExpired, OSError, ValueError):
            self.proc.kill()
            self.proc.wait(10)

    def stats(self) -> dict[str, Any] | None:
        """The last stats line run.py wrote."""
        try:
            lines = self.stats_path.read_text(encoding="utf-8").strip().splitlines()
            return json.loads(lines[-1]) if lines else None
        except (OSError, ValueError):
            return None

    def processed(self) -> int:
        st = self.stats() or {}
        return sum(int(c.get("samples", 0)) for c in st.get("cameras", []))


def package_task(folder: Path) -> str:
    try:
        return str(json.loads((folder / "manifest.json").read_text(encoding="utf-8")).get("task") or "detection")
    except (OSError, ValueError, AttributeError):
        return "detection"


def summary(st: dict[str, Any] | None) -> dict[str, Any]:
    if not st:
        return {}
    cams = st.get("cameras", [])
    fb = st.get("feedback") or {}
    return {"samples": sum(int(c.get("samples", 0)) for c in cams), "events": sum(int(c.get("events", 0)) for c in cams),
            "errors": sum(int(c.get("errors", 0)) for c in cams), "cameras": len(cams),
            "uncertain": int(fb.get("saved", 0)), "uptime_s": float(st.get("uptime_s", 0.0)),
            "detected": sum(int(c.get("detected", 0)) for c in cams),
            "unsure": sum(int(c.get("unsure", 0)) for c in cams),
            # Alerts that never reached anyone (queue full, too old, failed) and cameras with a health issue now.
            "lost_alerts": int((st.get("alerts") or {}).get("lost", 0)),
            "camera_issues": sum(1 for c in cams if (c.get("health") or {}).get("issues")),
            "issues": sorted({i for c in cams for i in (c.get("health") or {}).get("issues") or []}),
            **({"band": st["band"]} if isinstance(st.get("band"), list) else {}),
            **({"at": st["time"]} if isinstance(st.get("time"), str) else {})}


class Agent:
    def __init__(self, args: argparse.Namespace, run_args: list[str], gateway: Gateway | None) -> None:
        self.root = Path(args.root).resolve()
        (self.root / "versions").mkdir(parents=True, exist_ok=True)
        self.args, self.run_args, self.gw = args, run_args, gateway
        self.state = State(self.root)
        self.runner: Runner | None = None
        self.stop = threading.Event()
        self.restarts = 0
        # After a roll back or a failed update the device keeps saying so (which version failed, and why) in every
        # report until a version works or Cognitix asks for the version it runs.
        self.failure: dict[str, Any] | None = None
        self.install_retry: dict[str, tuple[float, float]] = {}  # version: (next try, pause) after a network error

    # -- versions on disk
    def have(self, version: str) -> bool:
        return (self.root / "versions" / version / "run.py").is_file()

    def checked(self, version: str) -> bool:
        """On disk and self-checked. Versions an older agent installed have no marker: the ones it ran count."""
        return self.have(version) and ((self.root / "versions" / version / ".checked").is_file()
                                       or version in (self.state.current, self.state.previous))

    def self_check(self, version: str) -> str | None:
        """None if the version's own self-check passed, else why not."""
        cmd = [sys.executable, str(self.root / "versions" / version / "run.py"), "--self-check",
               *[a for a in _device_flags(self.run_args)]]
        try:
            p = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True, timeout=self.args.check_timeout)
        except subprocess.TimeoutExpired:
            return f"self-check took longer than {self.args.check_timeout:.0f} s"
        if p.returncode != 0:
            return (p.stderr.strip() or p.stdout.strip() or f"self-check exit {p.returncode}").splitlines()[-1][:300]
        return None

    def install(self, version: str, sha: str) -> None:
        assert self.gw is not None and VERSION_RE.fullmatch(version)
        tmp_zip = self.root / "versions" / f".download-{version}.zip"
        tmp_dir = self.root / "versions" / f".unpack-{version}"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            log(f"downloading {version}")
            self.gw.download(version, tmp_zip)
            got = sha256(tmp_zip)
            if got != sha:
                raise ValueError(f"package {version} is damaged: SHA-256 {got[:12]}… is not {sha[:12]}…")
            safe_extract(tmp_zip, tmp_dir)
            final = self.root / "versions" / version
            shutil.rmtree(final, ignore_errors=True)  # an unchecked copy (an install cut short): replaced only now
            os.replace(tmp_dir, final)
        finally:
            tmp_zip.unlink(missing_ok=True)
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def prune(self) -> None:
        keep = {v for v in (self.state.current, self.state.previous) if v}
        others = sorted((p for p in (self.root / "versions").iterdir() if p.is_dir() and not p.name.startswith(".")
                         and p.name not in keep), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in others[max(0, KEEP_VERSIONS - len(keep)):]:
            shutil.rmtree(p, ignore_errors=True)

    # -- reporting
    def report(self, state: str, **extra: Any) -> None:
        if self.gw is None:
            return
        stats = summary(self.runner.stats() if self.runner else None)
        if stats and self.runner:  # which run and version the counters belong to (drift per model version)
            stats.update(run_id=self.runner.run_id, run_version=self.runner.version)
        body = {"state": state, "version": self.state.current, "stats": stats, **extra}
        try:
            self.gw.status(body)
        except GatewayError as exc:
            log(f"could not report to Cognitix: {exc}")

    # -- running
    def start(self, version: str) -> None:
        self.runner = Runner(self.root, version, self.run_args, self.args.server)
        log(f"running {version} (pid {self.runner.proc.pid})")

    def healthy(self, runner: Runner) -> str | None:
        """Wait out the health window: None if the version processes frames, else why not."""
        deadline = runner.started + self.args.health_window
        while time.monotonic() < deadline and not self.stop.is_set():
            if not runner.alive():
                return f"run.py exited with code {runner.proc.returncode} within {self.args.health_window:.0f} s"
            # Frames processed and the process still up after half the window (at most 30 s): a good version.
            if runner.processed() > 0 and time.monotonic() - runner.started >= min(30.0, self.args.health_window / 2):
                return None
            self.stop.wait(2.0)
        if self.stop.is_set():
            return INTERRUPTED
        if not runner.alive():
            return f"run.py exited with code {runner.proc.returncode}"
        return f"{NO_FRAMES} was processed in {self.args.health_window:.0f} s"

    def switch(self, version: str, *, pinned: bool) -> None:
        old = self.state.current
        log(f"switching {old or '(none)'} -> {version}" + (" (pinned in Cognitix)" if pinned else ""))
        if self.runner:
            self.runner.stop()
        # On trial until the health window is over: an agent that stops before then watches it again at start.
        self.state.previous, self.state.current, self.state.trial = old, version, True
        self.state.trial_attempts = 0
        self.state.save()
        self.report("updating", previous_version=old)
        self.start(version)
        self.finish_trial()

    def finish_trial(self) -> None:
        """Watch the version on trial (already started) and keep it, or roll back to the previous one."""
        version, old = self.state.current, self.state.previous
        assert version is not None and self.runner is not None
        # Counted before the window: a version that hangs or reboots the box never gets to the end of it.
        self.state.trial_attempts += 1
        self.state.save()
        if self.state.trial_attempts > MAX_TRIAL_ATTEMPTS:
            why: str | None = (f"the device stopped {MAX_TRIAL_ATTEMPTS} times while this version was on trial "
                               "(a hang, a crash of the device or a reboot)")
        else:
            why = self.healthy(self.runner)
        if why == INTERRUPTED:
            return  # stays on trial in state.json
        if why is None:
            self.state.trial, self.state.trial_attempts = False, 0
            self.state.save()
            self.restarts = 0
            self.failure = None
            self.report("running", previous_version=old)
            self.prune()
            return
        log(f"{version} failed: {why}")
        self.state.failed[version] = {"reason": why, "at": time.time()}
        self.runner.stop()
        if not why.startswith(NO_FRAMES):  # a crash: never run again on this device
            shutil.rmtree(self.root / "versions" / version, ignore_errors=True)
        self.state.trial, self.state.trial_attempts = False, 0
        if old and self.have(old):
            self.state.current, self.state.previous = old, None
            self.state.save()
            self.failure = {"state": "rolled_back", "failed_version": version, "reason": why}
            self.report_failure()  # still with the failed run's counters: its frames count for its version
            self.start(old)
            log(f"rolled back to {old}")
        else:
            self.state.current = None
            self.state.save()
            self.failure = {"state": "update_failed", "failed_version": version, "reason": why}
            self.report_failure()
            self.runner = None

    def report_failure(self) -> None:
        assert self.failure is not None
        self.report(self.failure["state"], **{k: v for k, v in self.failure.items() if k != "state"})

    def fail_update(self, version: str, why: str, *, sha: str | None = None) -> None:
        """A version that could not be installed: the running one stays, Cognitix is told until it changes."""
        log(f"could not install {version}: {why}")
        if sha is not None:
            self.state.failed[version] = {"reason": why[:300], "at": time.time(), "sha256": sha}
            self.state.save()
        self.failure = {"state": "update_failed", "failed_version": version, "reason": why[:300]}
        self.report_failure()

    def check(self) -> None:
        """Ask Cognitix which version to run; install and switch if it is not the one running."""
        if self.gw is None:
            return
        try:
            target = self.gw.target()
        except GatewayError as exc:
            log(f"Cognitix not reachable: {exc}")
            return
        version, pinned, sha = target.get("version"), bool(target.get("pinned")), target.get("sha256")
        if not version:
            return
        if not (isinstance(version, str) and VERSION_RE.fullmatch(version)):
            log(f"Cognitix sent an invalid version {str(version)[:40]!r}: ignored")
            return
        if version == self.state.current and self.have(version):
            if self.failure and self.failure.get("failed_version") != version:
                self.failure = None  # Cognitix now asks for the version that runs (pinned back)
            return
        if self.state.blocked(version, sha if isinstance(sha, str) else None):
            return  # reported when it failed
        if not self.checked(version):
            if not (isinstance(sha, str) and SHA_RE.fullmatch(sha)):
                self.fail_update(version, "Cognitix sent no SHA-256 for the package")
                return
            next_try, pause = self.install_retry.get(version, (0.0, 0.0))
            if time.monotonic() < next_try:
                return
            try:
                self.install(version, sha)
            except GatewayError as exc:  # the network or the server: try again later, waiting longer each time
                pause = min(3600.0, max(60.0, pause * 2))
                self.install_retry[version] = (time.monotonic() + pause, pause)
                self.fail_update(version, f"{exc} (next try in {pause:.0f} s)")
                return
            except (ValueError, zipfile.BadZipFile) as exc:  # a damaged package: wait for another file
                self.fail_update(version, str(exc), sha=sha)
                return
            except OSError as exc:  # e.g. the disk is full
                pause = min(3600.0, max(60.0, pause * 2))
                self.install_retry[version] = (time.monotonic() + pause, pause)
                self.fail_update(version, f"{type(exc).__name__}: {exc} (next try in {pause:.0f} s)")
                return
            self.install_retry.pop(version, None)
            why = self.self_check(version)
            if why:
                self.state.failed[version] = {"reason": f"self-check: {why}", "at": time.time()}
                shutil.rmtree(self.root / "versions" / version, ignore_errors=True)
                self.fail_update(version, f"self-check: {why}")
                self.state.save()
                return
            (self.root / "versions" / version / ".checked").write_text("ok", encoding="utf-8")
        self.switch(version, pinned=pinned)

    def adopt_own_package(self) -> None:
        """First start from an unpacked package: that package becomes the first installed version."""
        here = Path(__file__).resolve().parent
        manifest = here / "manifest.json"
        if self.state.current or not manifest.is_file() or not (here / "run.py").is_file():
            return
        version = str(json.loads(manifest.read_text(encoding="utf-8")).get("version") or "")
        if not version or self.have(version):
            return
        if here == (self.root / "versions" / version).resolve():
            return
        shutil.copytree(here, self.root / "versions" / version,
                        ignore=shutil.ignore_patterns("outbox", "logs", "versions", ".tensorrt_cache", "__pycache__"))
        (self.root / "versions" / version / ".checked").write_text("ok", encoding="utf-8")
        self.state.current = version
        self.state.save()
        log(f"installed {version} from {here}")

    def run(self) -> int:
        try:
            self._run()
        finally:
            if self.runner:
                self.runner.stop()
            self.report("stopped")
        return 0

    def _run(self) -> None:
        if self.state.current and not self.have(self.state.current):
            log(f"version {self.state.current} is not on disk any more")
            self.state.current, self.state.trial = None, False
            self.state.save()
        self.adopt_own_package()
        if self.state.current:
            self.start(self.state.current)
            if self.state.trial:  # the agent stopped while this version was on trial: watch it again
                log(f"{self.state.current} was on trial when the agent stopped: checking it again")
                self.report("updating", previous_version=self.state.previous)
                self.finish_trial()
            else:
                self.report("starting")
        if not self.stop.is_set():
            self.check()
        if self.runner is None and not self.state.current:
            log("no package to run yet: waiting for Cognitix")
        next_check = time.monotonic() + self.args.check_every
        backoff = 5.0
        while not self.stop.is_set():
            self.stop.wait(2.0)
            if self.runner is not None and not self.runner.alive() and not self.stop.is_set():
                log(f"run.py exited with code {self.runner.proc.returncode}; restarting in {backoff:.0f} s")
                if self.stop.wait(backoff):
                    break
                backoff = min(300.0, backoff * 2)
                self.restarts += 1
                # The ended run's last counters, before a new run starts from zero.
                self.report_failure() if self.failure else self.report("starting")
                self.start(self.runner.version)
            elif self.runner is not None and self.runner.processed() > 0:
                backoff = 5.0
            if time.monotonic() >= next_check:
                next_check = time.monotonic() + self.args.check_every
                self.check()
                if self.stop.is_set():
                    break
                if self.failure:
                    self.report_failure()
                else:
                    self.report("running" if self.runner and self.runner.alive() else "starting")


def _safe_transport(server: str) -> bool:
    """HTTPS, or plain HTTP to this machine or a private network address."""
    url = urllib.parse.urlparse(server)
    if url.scheme == "https":
        return True
    host = url.hostname or ""
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def _device_flags(run_args: list[str]) -> list[str]:
    """--device / --model of the run.py arguments, for the self-check."""
    out = []
    for i, a in enumerate(run_args):
        if a in ("--device", "--model") and i + 1 < len(run_args):
            out += [a, run_args[i + 1]]
        elif a.startswith(("--device=", "--model=")):
            out.append(a)
    return out


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    run_args = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description="Keep this device on the package version Cognitix says, with "
                                                 "automatic roll back. Arguments after -- go to run.py.")
    parser.add_argument("--root", required=True, help="folder for versions, state, outbox and logs")
    parser.add_argument("--server", help="Cognitix device gateway, e.g. http://192.168.1.10:8010 "
                                         "(token in COGNITIX_DEVICE_TOKEN); without it the installed version runs")
    parser.add_argument("--check-every", type=float, default=300.0, help="seconds between version checks and reports (300; below 15 the gateway refuses some)")
    parser.add_argument("--health-window", type=float, default=120.0,
                        help="seconds a new version has to process camera frames before it counts as good (120)")
    parser.add_argument("--check-timeout", type=float, default=900.0,
                        help="seconds the self-check of a new version may take (900: TensorRT builds its engine)")
    args = parser.parse_args(own)
    if "--stream" not in run_args and not any(a.startswith("--stream=") for a in run_args):
        parser.error("give run.py at least one camera after --, e.g. -- --stream rtsp://...")
    gateway = None
    if args.check_every < 15:
        log(f"warning: --check-every {args.check_every:g} s is short; the gateway takes at most 240 reports an hour "
            "per device, so some will be refused (their counts arrive with the next one)")
    if args.server:
        token = os.environ.get(TOKEN_ENV)
        if not token:
            parser.error(f"--server needs the device token in the {TOKEN_ENV} environment variable")
        gateway = Gateway(args.server, token)
        if not _safe_transport(args.server):
            log("warning: the gateway is reached over plain HTTP outside this network: packages could be swapped "
                "on the way (the SHA-256 comes over the same link). Put the gateway behind HTTPS.")
    agent = Agent(args, run_args, gateway)

    def on_signal(*_: object) -> None:
        log("stopping")
        agent.stop.set()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), on_signal)
    return agent.run()


if __name__ == "__main__":
    sys.exit(main())
