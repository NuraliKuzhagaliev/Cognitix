"""Alerts and event clips for the edge package: webhook, Telegram and e-mail, each event with its frame.

Every channel has its own sender thread and queue, so a slow or unreachable channel delays neither the cameras nor
the other channels. A failed send is retried with back-off until the alert is `max_age_s` old; a permanent error
(bad token, unknown chat, 4xx) is not retried. Secrets (bot token, SMTP password, webhook signing key) are read from
environment variables named in the config, never from the config file, and never appear in logs.

Clips: each camera keeps the last few seconds of small JPEG frames; an event cuts `before_s` + `after_s` around
itself into an .mp4 in the clips folder (written by one writer thread) and the channels that ask for it get the clip
as a follow-up.

This module ships inside the edge package (cognitix_runtime/alerts.py), so it may import only numpy, cv2 and the
standard library.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import json
import os
import re
import smtplib
import ssl
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

RETRY_DELAYS_S = (2.0, 5.0, 10.0, 30.0, 60.0)  # waits between attempts; the last one repeats
HTTP_TIMEOUT_S = 10.0
SMTP_TIMEOUT_S = 15.0
LATENCY_WINDOW = 500
USER_AGENT = "cognitix-edge/1"
SECRET_KEYS = {"token", "bot_token", "password", "pass", "secret", "api_key"}
EVENT_TYPES = ("zone_entry", "state", "appeared", "cleared")


class DeliveryError(Exception):
    """A send failed. `permanent`: retrying cannot help (bad token, unknown chat, rejected request)."""

    def __init__(self, message: str, *, permanent: bool = False, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.permanent = permanent
        self.retry_after = retry_after


@dataclass
class Alert:
    """One thing to send: an event with its frame, the event's clip, or a test message."""

    kind: str  # event | clip | test
    camera: str
    event: dict[str, Any]
    text: str
    jpeg: bytes | None = None
    clip_path: str | None = None
    frame_at: float = field(default_factory=time.monotonic)  # monotonic time the frame reached the reader
    created: float = field(default_factory=time.monotonic)

    @property
    def event_id(self) -> str:
        return str(self.event.get("id", ""))


# ---------- texts and pictures ----------

_TEXTS = {
    "en": {"zone_entry": "{cls} entered the zone", "state": "state: {before}{to}", "appeared": "{cls} appeared: "
           "{area} of the {measure}", "cleared": "{cls} cleared", "test": "Test alert: the channel works",
           "clip": "Clip of the event", "zone": "zone", "frame": "frame",
           "dwell": "{cls} in the zone for {seconds} s", "line_cross": "{cls} crossed the line ({direction})",
           "forward": "along the arrow", "backward": "against the arrow",
           "count": "{count} × {cls} at once in the {area}", "missing": "{cls} without {required}",
           "proximity": "{cls} near {other} ({distance} of the frame)",
           "no_frames": "no frames for {seconds} s", "frozen": "the picture has not changed for {seconds} s",
           "blind": "the camera sees almost nothing (covered, out of focus or too dark)",
           "shifted": "the camera view moved ({move} of the frame): zone and lines no longer fit",
           "slow": "processed at {fps} frames/s, below the minimum {min_fps}",
           "health_ended": "back to normal ({issue}: {seconds} s)"},
    "ru": {"zone_entry": "{cls}: вход в зону", "state": "состояние: {before}{to}", "appeared": "{cls}: появился, "
           "{area} {measure}", "cleared": "{cls}: убран", "test": "Проверка оповещений: канал работает",
           "clip": "Клип события", "zone": "зоны", "frame": "кадра",
           "dwell": "{cls}: в зоне {seconds} с", "line_cross": "{cls}: пересёк линию ({direction})",
           "forward": "по стрелке", "backward": "против стрелки",
           "count": "{cls}: {count} одновременно в {area}", "missing": "{cls} без {required}",
           "proximity": "{cls} рядом с {other} ({distance} кадра)",
           "no_frames": "нет кадров {seconds} с", "frozen": "картинка не меняется {seconds} с",
           "blind": "камера почти ничего не видит (закрыта, не в фокусе или слишком темно)",
           "shifted": "вид камеры сдвинулся ({move} кадра): зона и линии больше не совпадают",
           "slow": "обработка {fps} кадров/с, ниже минимума {min_fps}",
           "health_ended": "снова в норме ({issue}: {seconds} с)"},
}
_AREA = {"en": {"zone": "zone", "frame": "frame"}, "ru": {"zone": "зоне", "frame": "кадре"}}
_ISSUE = {"en": {"no_frames": "no frames", "frozen": "frozen picture", "blind": "camera blind",
                 "shifted": "view moved", "slow": "slow processing"},
          "ru": {"no_frames": "нет кадров", "frozen": "застывшая картинка", "blind": "камера не видит",
                 "shifted": "сдвиг вида", "slow": "медленная обработка"}}


def health_text(ev: dict[str, Any], language: str = "en") -> str:
    """One line about a camera health change (ml/health.py)."""
    t = _TEXTS.get(language, _TEXTS["en"])
    issue = str(ev.get("issue", ""))
    seconds = f"{float(ev.get('seconds', 0)):.0f}"
    if ev.get("state") == "ended":
        return t["health_ended"].format(issue=_ISSUE.get(language, _ISSUE["en"]).get(issue, issue), seconds=seconds)
    if issue not in _ISSUE["en"]:
        return f"camera health: {issue}"
    return t[issue].format(seconds=seconds, move=f"{float(ev.get('move', 0)) * 100:.1f}%",
                           fps=ev.get("fps", "?"), min_fps=ev.get("min_fps", "?"))


def event_text(ev: dict[str, Any], language: str = "en") -> str:
    """One line saying what happened, in the config's language."""
    t = _TEXTS.get(language, _TEXTS["en"])
    kind = ev.get("type", "")
    if kind == "camera_health":
        return health_text(ev, language)
    if kind == "state":
        before = f"{ev['from']} → " if ev.get("from") else ""
        return t["state"].format(before=before, to=ev.get("to", "?"))
    if kind == "appeared":
        return t["appeared"].format(cls=ev.get("cls", "?"), area=f"{float(ev.get('area', 0)) * 100:.1f}%",
                                    measure=t["zone"] if ev.get("measure") == "zone" else t["frame"])
    cls = ev.get("cls", "?")
    if kind == "dwell":
        text = t["dwell"].format(cls=cls, seconds=f"{float(ev.get('seconds', 0)):.0f}")
    elif kind == "line_cross":
        text = t["line_cross"].format(cls=cls, direction=t.get(str(ev.get("direction")), ev.get("direction", "?")))
    elif kind == "count":
        area = _AREA.get(language, _AREA["en"]).get(str(ev.get("area", "zone")), "zone")
        text = t["count"].format(cls=cls, count=ev.get("count", "?"), area=area)
    elif kind == "missing":
        text = t["missing"].format(cls=cls, required=ev.get("required", "?"))
    elif kind == "proximity":
        text = t["proximity"].format(cls=cls, other=ev.get("other_class", "?"),
                                     distance=f"{float(ev.get('distance', 0)) * 100:.0f}%")
    elif kind in t:
        text = t[kind].format(cls=cls)
    else:
        text = f"{kind}: {ev.get('cls', '')}".strip()
    return f"{ev['rule_name']}: {text}" if ev.get("rule_name") else text


def caption(title: str, camera: str, ev: dict[str, Any], text: str, when: datetime | None = None) -> str:
    when = when or datetime.now().astimezone()
    parts = [f"{title} · {camera}" if title else camera, text, when.strftime("%Y-%m-%d %H:%M:%S %z")]
    if "conf" in ev:
        parts[-1] += f" · conf {float(ev['conf']):.2f}"
    return "\n".join(parts)


def render_snapshot(frame: np.ndarray, *, zone: list[list[float]] | None = None, box: list[float] | None = None,
                    label: str = "", max_width: int = 1280, quality: int = 85,
                    others: list[list[float]] | None = None, line: list[list[float]] | None = None) -> bytes:
    """The event frame as JPEG: scaled to `max_width`, the zone outlined in yellow, a rule's line in cyan, other
    objects of the event (the forklift, the counted people) in orange and the object's box in red (all
    normalised 0..1)."""
    h, w = frame.shape[:2]
    if w > max_width:
        frame = cv2.resize(frame, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
    else:
        frame = frame.copy()
    h, w = frame.shape[:2]
    thick = max(2, round(w / 640))
    if zone and len(zone) >= 3:
        pts = np.array([[round(x * w), round(y * h)] for x, y in zone], dtype=np.int32)
        cv2.polylines(frame, [pts], True, (0, 220, 255), thick, cv2.LINE_AA)
    if line and len(line) == 2:
        (ax, ay), (bx, by) = line
        a, b = (round(ax * w), round(ay * h)), (round(bx * w), round(by * h))
        cv2.line(frame, a, b, (255, 220, 0), thick + 1, cv2.LINE_AA)
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = max(1.0, (dx * dx + dy * dy) ** 0.5)
        mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)  # the arrow points "forward", as in the editor
        tip = (round(mid[0] - dy / length * 14 * thick), round(mid[1] + dx / length * 14 * thick))
        cv2.arrowedLine(frame, mid, tip, (255, 220, 0), thick, cv2.LINE_AA, tipLength=0.4)
    for other in others or []:
        if len(other) == 4:
            cv2.rectangle(frame, (round(other[0] * w), round(other[1] * h)), (round(other[2] * w), round(other[3] * h)),
                          (0, 140, 255), thick, cv2.LINE_AA)
    if box and len(box) == 4:
        x1, y1, x2, y2 = (round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 40, 230), thick + 1, cv2.LINE_AA)
        if label:
            scale = 0.5 * thick
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            ty = max(th + base, y1)
            cv2.rectangle(frame, (x1, ty - th - base), (x1 + tw + 6, ty), (40, 40, 230), -1)
            cv2.putText(frame, label, (x1 + 3, ty - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick,
                        cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("cannot encode the snapshot")
    return buf.tobytes()


# ---------- channels ----------

def _multipart(fields: dict[str, str], files: dict[str, tuple[str, str, bytes]]) -> tuple[bytes, str]:
    boundary = "cognitix-" + uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").encode()
    for name, (filename, ctype, data) in files.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
                f"Content-Type: {ctype}\r\n\r\n").encode()
        out += data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def _mask(text: str, secrets: list[str]) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


def _http_post(url: str, body: bytes, headers: dict[str, str], *, hide: str = "") -> tuple[int, bytes]:
    """POST and return (status, body) for any HTTP answer; network trouble (refused, timeout, a broken answer) is a
    retryable DeliveryError. `hide` is a secret inside the URL (the bot token) that must not reach an error."""
    req = urllib.request.Request(url, data=body, method="POST", headers={"User-Agent": USER_AGENT, **headers})
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        try:
            data = exc.read() or b""
        except (OSError, http.client.HTTPException):
            data = b""
        return exc.code, data
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
        msg = str(getattr(exc, "reason", exc)) or type(exc).__name__
        raise DeliveryError(f"network: {_mask(msg, [hide])}") from None


def _retryable(status: int) -> bool:
    return status in (408, 425, 429) or status >= 500


_CHANNEL_NAME = re.compile(r"[A-Za-z0-9_.-]{1,40}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")


def _num(cfg: dict[str, Any], key: str, default: float, lo: float, hi: float, *, integer: bool = False) -> Any:
    value = cfg.get(key, default)
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and lo <= value <= hi
    if ok and integer and not float(value).is_integer():
        ok = False
    if not ok:
        raise ValueError(f"{key} must be a {'whole ' if integer else ''}number from {lo:g} to {hi:g}")
    return int(value) if integer else float(value)


def _flag(cfg: dict[str, Any], key: str, default: bool) -> bool:
    value = cfg.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false")
    return value


def _text(cfg: dict[str, Any], key: str, default: str = "", *, required: bool = False, limit: int = 300) -> str:
    value = cfg.get(key, default)
    if value is None:
        value = ""
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(f"{key} must be text (up to {limit} characters)")
    if required and not value.strip():
        raise ValueError(f"{key} is required")
    return value.strip()


def _names(cfg: dict[str, Any], key: str) -> set[str] | None:
    value = cfg.get(key)
    if value is None or value == []:
        return None
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f'{key} must be a list of names, e.g. ["dock"]')
    return set(value)


def _env_secret(cfg: dict[str, Any], key: str, default_env: str | None, required: bool) -> str | None:
    """The secret from the environment variable named by cfg[key]. Error messages never show the value, and show
    the name only when it looks like a variable name (A_NAME), not like a pasted secret."""
    env = cfg.get(key) or default_env
    if not env:
        return None
    if not isinstance(env, str) or not _ENV_NAME.fullmatch(env):
        hint = "; it looks like the secret itself: put it in that variable" if isinstance(env, str) and (
            ":" in env or len(env) > 30) else ""
        raise ValueError(f"{key} must be the NAME of an environment variable (letters, digits, _){hint}")
    shown = f" ({env})" if env.isupper() else ""
    value = os.environ.get(env, "").strip()
    if required and not value:
        raise ValueError(f"the environment variable named in {key}{shown} is not set")
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"the environment variable named in {key}{shown} has spaces or control characters in it")
    return value or None


def _check_url(url: Any, what: str) -> str:
    if not isinstance(url, str) or not re.match(r"(?i)https?://[^\s/]+", url) or re.search(r"\s", url):
        raise ValueError(f"{what} must be an http:// or https:// URL")
    return url


_COMMON_KEYS = {"type", "name", "events", "cameras", "send_clip", "min_interval_s", "burst", "health"}


class Channel:
    kind = ""
    keys: set[str] = set()

    def __init__(self, cfg: dict[str, Any], number: int, *, send_clip: bool = False, min_interval_s: float = 0.0,
                 burst: int = 1) -> None:
        unknown = set(cfg) - _COMMON_KEYS - self.keys
        if unknown:
            raise ValueError(f"unknown setting(s) {sorted(unknown)}")
        name = cfg.get("name")
        if name is not None and (not isinstance(name, str) or not _CHANNEL_NAME.fullmatch(name)):
            raise ValueError("name: up to 40 letters, digits, _ . -")
        self.name = name or f"{self.kind}{number}"
        self.events = _names(cfg, "events")
        bad = (self.events or set()) - set(EVENT_TYPES)
        if bad:
            raise ValueError(f"unknown event type(s) {sorted(bad)}; known: {', '.join(EVENT_TYPES)}")
        self.cameras = _names(cfg, "cameras")
        self.send_clip = _flag(cfg, "send_clip", send_clip)
        self.health = _flag(cfg, "health", True)  # camera health alerts (ml/health.py); not filtered by "events"
        # Rate limit as a token bucket: up to `burst` sends at once, then one per `min_interval_s` (0 = no limit).
        self.min_interval_s = _num(cfg, "min_interval_s", min_interval_s, 0, 3600)
        self.burst = _num(cfg, "burst", burst, 1, 100, integer=True)
        self.secrets: list[str] = []  # masked in every error this channel reports

    def hide(self, text: str) -> str:
        return _mask(text, self.secrets)

    def wants(self, alert: Alert) -> bool:
        if alert.kind == "test":
            return True
        if alert.kind == "clip" and not self.send_clip:
            return False
        if self.cameras is not None and alert.camera not in self.cameras:
            return False
        if alert.kind == "health":
            return self.health
        return self.events is None or alert.event.get("type") in self.events

    def send(self, alert: Alert) -> None:
        raise NotImplementedError


class WebhookChannel(Channel):
    """POST JSON to a URL. With a signing key: X-Cognitix-Timestamp and X-Cognitix-Signature =
    sha256=HMAC(key, timestamp + "." + body), so the receiver can check the sender and reject replays. A clip is a
    short notice with the clip's file name, not the video."""

    kind = "webhook"
    keys = {"url", "image", "secret_env"}

    def __init__(self, cfg: dict[str, Any], number: int) -> None:
        super().__init__(cfg, number, send_clip=True)
        self.url = _check_url(cfg.get("url"), "url")
        self.image = _flag(cfg, "image", True)
        self.secret = _env_secret(cfg, "secret_env", None, required=bool(cfg.get("secret_env")))
        self.secrets = [self.secret or ""]

    def payload(self, alert: Alert) -> dict[str, Any]:
        body: dict[str, Any] = {"kind": alert.kind, "camera": alert.camera, "text": alert.text, "event": alert.event}
        if alert.jpeg is not None and self.image:
            body["image_jpeg_base64"] = base64.b64encode(alert.jpeg).decode()
        if alert.clip_path:
            body["clip_file"] = alert.clip_path
        return body

    def send(self, alert: Alert) -> None:
        body = json.dumps(self.payload(alert), ensure_ascii=False).encode()
        headers = {"Content-Type": "application/json", "X-Cognitix-Event": alert.event.get("type", alert.kind)}
        if self.secret:
            ts = str(int(time.time()))
            sig = hmac.new(self.secret.encode(), ts.encode() + b"." + body, hashlib.sha256).hexdigest()
            headers.update({"X-Cognitix-Timestamp": ts, "X-Cognitix-Signature": f"sha256={sig}"})
        status, data = _http_post(self.url, body, headers)
        if 200 <= status < 300:
            return
        raise DeliveryError(f"HTTP {status}: {data[:200].decode(errors='replace')}", permanent=not _retryable(status))


class TelegramChannel(Channel):
    """A message with the event frame to a chat through the Bot API (sendPhoto; sendVideo for clips). Telegram asks
    for about one message per second per chat and allows short bursts (a 429 says how long to wait): events from
    several cameras at once go out together, a longer run is paced."""

    kind = "telegram"
    keys = {"chat_id", "token_env", "api_base"}

    def __init__(self, cfg: dict[str, Any], number: int) -> None:
        super().__init__(cfg, number, min_interval_s=1.0, burst=3)
        chat = cfg.get("chat_id")
        if isinstance(chat, bool) or not isinstance(chat, (int, str)) or not re.fullmatch(
                r"-?\d{1,20}|@[A-Za-z][A-Za-z0-9_]{4,31}", str(chat).strip()):
            raise ValueError("chat_id must be a number (a group starts with -100) or @channelname")
        self.chat_id = str(chat).strip()
        self.token = _env_secret(cfg, "token_env", "COGNITIX_TELEGRAM_TOKEN", required=True) or ""
        self.api_base = _check_url(cfg.get("api_base", "https://api.telegram.org"), "api_base").rstrip("/")
        self.secrets = [self.token]

    def _call(self, method: str, fields: dict[str, str], files: dict[str, tuple[str, str, bytes]]) -> None:
        body, ctype = _multipart(fields, files)
        status, data = _http_post(f"{self.api_base}/bot{self.token}/{method}", body, {"Content-Type": ctype},
                                  hide=self.token)
        try:
            answer = json.loads(data or b"{}")
        except ValueError:
            answer = {}
        if not isinstance(answer, dict):
            answer = {}
        if 200 <= status < 300 and answer.get("ok"):
            return
        desc = self.hide(str(answer.get("description") or data[:200].decode(errors="replace")))
        retry_after = (answer.get("parameters") or {}).get("retry_after")
        raise DeliveryError(f"Telegram {status}: {desc}", permanent=not _retryable(status),
                            retry_after=float(retry_after) if isinstance(retry_after, (int, float)) else None)

    def send(self, alert: Alert) -> None:
        text = alert.text[:1024]
        if alert.kind == "clip" and alert.clip_path:
            data = Path(alert.clip_path).read_bytes()
            self._call("sendVideo", {"chat_id": self.chat_id, "caption": text, "supports_streaming": "true"},
                       {"video": (Path(alert.clip_path).name, "video/mp4", data)})
        elif alert.jpeg is not None:
            self._call("sendPhoto", {"chat_id": self.chat_id, "caption": text},
                       {"photo": ("event.jpg", "image/jpeg", alert.jpeg)})
        else:
            self._call("sendMessage", {"chat_id": self.chat_id, "text": alert.text[:4096]}, {})


_EMAIL = re.compile(r"[^\s@,<>]+@[^\s@,<>]+\.[^\s@,<>]+")


class EmailChannel(Channel):
    """An e-mail with the event frame attached (and the clip, with send_clip), over SMTP with STARTTLS (default),
    SSL or, on a trusted local relay, no encryption."""

    kind = "email"
    keys = {"host", "port", "security", "user", "password_env", "from", "to", "subject_prefix"}

    def __init__(self, cfg: dict[str, Any], number: int) -> None:
        super().__init__(cfg, number)
        self.host = _text(cfg, "host", required=True, limit=253)
        self.sender = _text(cfg, "from", required=True)
        to = cfg.get("to")
        self.to = [to] if isinstance(to, str) else to
        if not isinstance(self.to, list) or not self.to or not all(isinstance(a, str) and _EMAIL.fullmatch(a.strip())
                                                                    for a in self.to):
            raise ValueError("to must be one or more e-mail addresses")
        self.to = [a.strip() for a in self.to]
        if not _EMAIL.fullmatch(self.sender):
            raise ValueError("from must be an e-mail address")
        self.security = _text(cfg, "security", "starttls")
        if self.security not in ("starttls", "ssl", "none"):
            raise ValueError("security must be starttls, ssl or none")
        self.port = _num(cfg, "port", 465 if self.security == "ssl" else 587, 1, 65535, integer=True)
        self.user = _text(cfg, "user") or None
        self.password = _env_secret(cfg, "password_env", "COGNITIX_SMTP_PASSWORD" if self.user else None,
                                    required=bool(self.user))
        self.subject_prefix = _text(cfg, "subject_prefix", "[Cognitix]", limit=60)
        self.secrets = [self.password or ""]

    def message(self, alert: Alert) -> EmailMessage:
        msg = EmailMessage()
        lines = alert.text.splitlines()
        first = lines[1] if len(lines) > 1 else alert.text
        msg["Subject"] = f"{self.subject_prefix} {alert.camera}: {first}".strip()
        msg["From"], msg["To"] = self.sender, ", ".join(self.to)
        msg.set_content(alert.text + "\n")
        if alert.jpeg is not None:
            msg.add_attachment(alert.jpeg, maintype="image", subtype="jpeg", filename="event.jpg")
        if alert.kind == "clip" and alert.clip_path:
            msg.add_attachment(Path(alert.clip_path).read_bytes(), maintype="video", subtype="mp4",
                               filename=Path(alert.clip_path).name)
        return msg

    def send(self, alert: Alert) -> None:
        msg = self.message(alert)
        try:
            if self.security == "ssl":
                smtp: smtplib.SMTP = smtplib.SMTP_SSL(self.host, self.port, timeout=SMTP_TIMEOUT_S,
                                                      context=ssl.create_default_context())
            else:
                smtp = smtplib.SMTP(self.host, self.port, timeout=SMTP_TIMEOUT_S)
            with smtp:
                if self.security == "starttls":
                    smtp.starttls(context=ssl.create_default_context())
                if self.user:
                    smtp.login(str(self.user), self.password or "")
                smtp.send_message(msg)
        except smtplib.SMTPAuthenticationError as exc:
            raise DeliveryError(f"SMTP login refused ({exc.smtp_code})", permanent=True) from None
        except smtplib.SMTPRecipientsRefused:
            raise DeliveryError("SMTP: recipients refused", permanent=True) from None
        except smtplib.SMTPResponseException as exc:
            raise DeliveryError(f"SMTP {exc.smtp_code}", permanent=500 <= exc.smtp_code < 600) from None
        except (smtplib.SMTPException, OSError, ValueError) as exc:
            raise DeliveryError(f"SMTP: {self.hide(str(exc)) or type(exc).__name__}") from None


CHANNELS: dict[str, type[Channel]] = {"webhook": WebhookChannel, "telegram": TelegramChannel, "email": EmailChannel}


# ---------- config ----------

CLIP_PREFIX = "cognitix_"  # clip files start with it; only such files are ever deleted to keep the folder in size
_CLIP_NAME = re.compile(r"cognitix_[A-Za-z0-9_.-]+_\d{8}-\d{6}_[A-Za-z0-9_.-]+\.mp4")


@dataclass
class ClipConfig:
    dir: str = "clips"
    before_s: float = 5.0
    after_s: float = 5.0
    fps: float = 10.0
    max_width: int = 960
    keep: int = 200  # newest clips kept in the folder; older Cognitix clips are deleted, nothing else is touched


@dataclass
class AlertsConfig:
    channels: list[Channel]
    title: str = ""
    language: str = "en"
    clip: ClipConfig | None = None
    max_age_s: float = 900.0
    max_queue: int = 200
    snapshot_width: int = 1280


def _no_literal_secrets(cfg: Any, where: str) -> None:
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            if str(k).lower() in SECRET_KEYS and v:
                raise ValueError(f"{where}: do not put '{k}' in the file; name an environment variable instead "
                                 f"(token_env, password_env, secret_env)")
            _no_literal_secrets(v, where)
    elif isinstance(cfg, list):
        for v in cfg:
            _no_literal_secrets(v, where)


_TOP_KEYS = {"title", "language", "clip", "channels", "max_age_s", "max_queue", "snapshot_width"}
_CLIP_KEYS = {"dir", "before_s", "after_s", "fps", "max_width", "keep"}


def _clip_config(cc: Any) -> ClipConfig:
    if cc is True:
        cc = {}
    if not isinstance(cc, dict):
        raise ValueError("clip must be an object like {\"before_s\": 5, \"after_s\": 5}")
    unknown = set(cc) - _CLIP_KEYS
    if unknown:
        raise ValueError(f"clip: unknown setting(s) {sorted(unknown)}")
    try:
        folder = _text(cc, "dir", "clips", limit=500)
        if not folder:
            raise ValueError("dir must name a folder")
        return ClipConfig(dir=folder, before_s=_num(cc, "before_s", 5.0, 0, 30),
                          after_s=_num(cc, "after_s", 5.0, 1, 30), fps=_num(cc, "fps", 10.0, 1, 30),
                          max_width=_num(cc, "max_width", 960, 160, 3840, integer=True),
                          keep=_num(cc, "keep", 200, 1, 100000, integer=True))
    except ValueError as exc:
        raise ValueError(f"clip {exc}") from None


def parse_config(data: dict[str, Any], where: str = "alerts config") -> AlertsConfig:
    if not isinstance(data, dict):
        raise ValueError(f"{where}: must be a JSON object")
    _no_literal_secrets(data, where)
    unknown = set(data) - _TOP_KEYS
    if unknown:
        raise ValueError(f"{where}: unknown setting(s) {sorted(unknown)}")
    raw = data.get("channels") or []
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{where}: add at least one channel (webhook, telegram or email)")
    channels: list[Channel] = []
    per_type: dict[str, int] = {}
    for i, c in enumerate(raw):
        kind = c.get("type") if isinstance(c, dict) else None
        if kind not in CHANNELS:
            raise ValueError(f"{where}: channel {i + 1} type must be one of {', '.join(CHANNELS)}")
        per_type[kind] = per_type.get(kind, 0) + 1
        try:
            channels.append(CHANNELS[kind](c, per_type[kind]))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{where}: channel {i + 1} ({kind}): {exc}") from None
    names = [c.name for c in channels]
    if len(set(names)) != len(names):
        raise ValueError(f"{where}: channel names must be unique: {names}")
    try:
        clip = _clip_config(data["clip"]) if data.get("clip") else None
        language = _text(data, "language", "en")
        if language not in _TEXTS:
            raise ValueError(f"language must be one of {', '.join(_TEXTS)}")
        return AlertsConfig(channels=channels, title=_text(data, "title", limit=200), language=language, clip=clip,
                            max_age_s=_num(data, "max_age_s", 900.0, 1, 86400),
                            max_queue=_num(data, "max_queue", 200, 1, 10000, integer=True),
                            snapshot_width=_num(data, "snapshot_width", 1280, 160, 3840, integer=True))
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None


def load_config(path: str | Path) -> AlertsConfig:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from None
    return parse_config(data, str(path))


# ---------- sending ----------

class _Sender:
    """One channel's queue and thread. The newest `max_queue` alerts wait; an older one is dropped when it is full.
    Every alert put in gets exactly one result (sent, failed, dropped or not sent because of the stop)."""

    def __init__(self, channel: Channel, *, max_queue: int, max_age_s: float,
                 on_result: Callable[[dict[str, Any]], None]) -> None:
        self.channel = channel
        self.max_queue, self.max_age_s, self.on_result = max(1, max_queue), max_age_s, on_result
        self.queue: deque[Alert] = deque()
        self.cond = threading.Condition()
        self.closing = False
        self.abandoned = False  # set when close() gave up on the alert in flight: its late outcome is not counted
        self.abort = threading.Event()
        self.inflight: Alert | None = None
        self.sent = self.failed = self.dropped = 0
        self.expired = self.stopped = 0  # parts of `failed`: too old to send, and not sent because of the stop
        self.last_error = ""
        self.latencies: deque[float] = deque(maxlen=LATENCY_WINDOW)
        self.thread = threading.Thread(target=self._run, name=f"alert-{channel.name}", daemon=True)
        self.thread.start()

    def put(self, alert: Alert) -> None:
        dropped: Alert | None = None
        with self.cond:
            if self.closing:
                self.failed += 1
                self.stopped += 1
                late = True
            else:
                late = False
                if len(self.queue) >= self.max_queue:
                    dropped = self.queue.popleft()
                    self.dropped += 1
                self.queue.append(alert)
                self.cond.notify_all()
        if late:
            self._report(alert, ok=False, attempts=0, error="not sent: stopped")
        if dropped is not None:
            self._report(dropped, ok=False, attempts=0, error="dropped: queue full")

    def _report(self, alert: Alert, *, ok: bool, attempts: int, error: str = "") -> None:
        """Hands one outcome to the caller's callback; a failing callback (a closed log file, a console that cannot
        print a character) must not stop the sending."""
        latency = round(time.monotonic() - alert.frame_at, 3)
        try:
            self.on_result({"time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                            "channel": self.channel.name, "kind": alert.kind, "camera": alert.camera,
                            "event_id": alert.event_id, "ok": ok, "latency_s": latency if ok else None,
                            "attempts": attempts, "error": self.channel.hide(error)})
        except Exception:
            pass

    def _run(self) -> None:
        step, burst = self.channel.min_interval_s, self.channel.burst
        tokens, refilled = float(burst), time.monotonic()
        while True:
            with self.cond:
                while not self.queue and not self.closing:
                    self.cond.wait()
                if not self.queue or self.abort.is_set():
                    return
                alert = self.queue.popleft()
                self.inflight = alert
            if step > 0:
                now = time.monotonic()
                tokens = min(float(burst), tokens + (now - refilled) / step)
                refilled = now
                if tokens < 1.0:
                    self.abort.wait((1.0 - tokens) * step)
                    tokens, refilled = 1.0, time.monotonic()
                tokens -= 1.0
            try:
                self._deliver(alert)
            except Exception as exc:  # never let the thread die with alerts still queued
                self.last_error = self.channel.hide(f"{type(exc).__name__}: {exc}")
            with self.cond:
                self.inflight = None
                self.cond.notify_all()

    def _finish(self, alert: Alert, *, ok: bool, attempts: int, error: str = "", expired: bool = False,
                stopped: bool = False) -> None:
        with self.cond:
            if self.abandoned and self.inflight is alert:
                return  # close() already reported it as not sent
            self.expired += expired
            self.stopped += stopped
            if self.inflight is alert:
                self.inflight = None  # its outcome is counted: a close() from now on must not count it again
            if ok:
                self.sent += 1
                if alert.kind != "clip":
                    self.latencies.append(time.monotonic() - alert.frame_at)
            else:
                self.failed += 1
                self.last_error = self.channel.hide(error)
        self._report(alert, ok=ok, attempts=attempts, error=error)

    def _deliver(self, alert: Alert) -> None:
        age = time.monotonic() - alert.created
        if age > self.max_age_s:  # waited out an outage in the queue: too old to be useful
            self._finish(alert, ok=False, attempts=0, error=f"expired: {age:.0f} s old", expired=True)
            return
        attempt = 0
        while True:
            attempt += 1
            try:
                try:
                    self.channel.send(alert)
                except http.client.HTTPException as exc:  # a broken answer is network trouble: worth a retry
                    raise DeliveryError(f"network: {type(exc).__name__}") from None
            except DeliveryError as exc:
                delay = exc.retry_after or RETRY_DELAYS_S[min(attempt - 1, len(RETRY_DELAYS_S) - 1)]
                age = time.monotonic() - alert.created
                if exc.permanent or age + delay > self.max_age_s or self.abort.is_set():
                    why = "" if exc.permanent or self.abort.is_set() else f" (gave up after {age:.0f} s)"
                    self._finish(alert, ok=False, attempts=attempt, error=str(exc) + why,
                                 expired=not exc.permanent and not self.abort.is_set(),
                                 stopped=not exc.permanent and self.abort.is_set())
                    return
                self.last_error = self.channel.hide(str(exc))
                if self.abort.wait(delay):
                    self._finish(alert, ok=False, attempts=attempt, error=f"{exc} (stopped before a retry)",
                                 stopped=True)
                    return
                continue
            except Exception as exc:  # a bug in a channel (or a clip file gone) must not kill its thread
                self._finish(alert, ok=False, attempts=attempt, error=f"{type(exc).__name__}: {exc}")
                return
            self._finish(alert, ok=True, attempts=attempt)
            return

    def close(self, deadline: float) -> None:
        """Sends what is queued until `deadline` (monotonic); then every alert left, and the one being sent, is
        reported as not sent."""
        with self.cond:
            self.closing = True
            self.cond.notify_all()
        self.thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if not self.thread.is_alive():
            return
        self.abort.set()
        with self.cond:
            left = list(self.queue)
            self.queue.clear()
            inflight = self.inflight
            if inflight is not None:
                self.abandoned = True
            self.failed += len(left) + (1 if inflight is not None else 0)
            self.stopped += len(left) + (1 if inflight is not None else 0)
        for alert in left:
            self._report(alert, ok=False, attempts=0, error="not sent: stopped")
        if inflight is not None:
            self._report(inflight, ok=False, attempts=0, error="stopped while sending (it may still arrive)")
        self.thread.join(timeout=2.0)

    def stats(self) -> dict[str, Any]:
        with self.cond:
            lat = sorted(self.latencies)
            queued = len(self.queue) + (1 if self.inflight is not None else 0)
            sent, failed, dropped, last_error = self.sent, self.failed, self.dropped, self.last_error
            expired, stopped = self.expired, self.stopped
        p = (lambda q: round(lat[min(len(lat) - 1, int(round(q * (len(lat) - 1))))], 3) if lat else None)
        return {"channel": self.channel.name, "type": self.channel.kind, "sent": sent, "failed": failed,
                "dropped": dropped, "expired": expired, "stopped": stopped, "lost": dropped + failed, "queued": queued, "latency_p50_s": p(0.5), "latency_p95_s": p(0.95),
                "latency_max_s": round(lat[-1], 3) if lat else None, "last_error": last_error}


class Alerter:
    """Fans alerts out to the channels' senders."""

    def __init__(self, config: AlertsConfig, on_result: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.config = config
        lock = threading.Lock()

        def report(rec: dict[str, Any]) -> None:
            if on_result is not None:
                with lock:
                    on_result(rec)

        self.senders = [_Sender(c, max_queue=config.max_queue, max_age_s=config.max_age_s, on_result=report)
                        for c in config.channels]

    def submit(self, alert: Alert) -> None:
        for s in self.senders:
            if s.channel.wants(alert):
                s.put(alert)

    def close(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        for s in self.senders:
            s.close(deadline)

    def stats(self) -> list[dict[str, Any]]:
        return [s.stats() for s in self.senders]


def send_test(config: AlertsConfig, jpeg: bytes | None) -> list[dict[str, Any]]:
    """One test message per channel, sent now without retries: [{channel, ok, seconds, error}]."""
    out = []
    for ch in config.channels:
        ev = {"type": "test", "id": "test"}
        text = caption(config.title, "test", ev, event_text(ev, config.language))
        start = time.monotonic()
        error = ""
        try:
            ch.send(Alert("test", "test", ev, text, jpeg=jpeg))
        except DeliveryError as exc:
            error = str(exc)
        except Exception as exc:  # a broken channel is a failed test, never a traceback with a secret in it
            error = f"{type(exc).__name__}: {exc}"
        out.append({"channel": ch.name, "type": ch.kind, "ok": not error,
                    "seconds": round(time.monotonic() - start, 3), "error": ch.hide(error)})
    return out


# ---------- clips ----------

@dataclass
class _PendingClip:
    camera: str
    event: dict[str, Any]
    text: str
    end: float
    frames: list[tuple[float, bytes]]
    event_ids: list[str]


class ClipWriter:
    """Writes finished clips to .mp4 on its own thread and keeps the newest `keep` Cognitix clips in the folder
    (files named cognitix_<camera>_<time>_<event>.mp4; nothing else in the folder is ever deleted)."""

    def __init__(self, cfg: ClipConfig, on_written: Callable[[_PendingClip, str], None]) -> None:
        self.cfg = cfg
        self.dir = Path(cfg.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.on_written = on_written
        self.queue: deque[_PendingClip] = deque()
        self.cond = threading.Condition()
        self.closing = False
        self.written = self.failed = 0
        self.last_error = ""
        self.thread = threading.Thread(target=self._run, name="clip-writer", daemon=True)
        self.thread.start()

    def put(self, clip: _PendingClip) -> None:
        with self.cond:
            self.queue.append(clip)
            self.cond.notify_all()

    def _run(self) -> None:
        while True:
            with self.cond:
                while not self.queue and not self.closing:
                    self.cond.wait()
                if not self.queue:
                    return
                clip = self.queue.popleft()
            try:
                path = self._write(clip)
                if path is None:
                    continue
                self.written += 1
                self._prune()
                self.on_written(clip, path)
            except Exception as exc:  # disk full, codec missing: count it, keep the cameras running
                self.failed += 1
                self.last_error = f"{type(exc).__name__}: {exc}"

    def _write(self, clip: _PendingClip) -> str | None:
        if not clip.frames:
            return None
        first = cv2.imdecode(np.frombuffer(clip.frames[0][1], np.uint8), cv2.IMREAD_COLOR)
        if first is None:
            raise ValueError("cannot decode the clip's first frame")
        h, w = first.shape[:2]
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        safe_cam = re.sub(r"[^A-Za-z0-9_.-]", "_", clip.camera)[:40] or "camera"
        safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", clip.event_ids[0])[:40] or "event"
        path = self.dir / f"{CLIP_PREFIX}{safe_cam}_{stamp}_{safe_id}.mp4"
        tmp = path.with_name(f"{path.stem}.part.mp4")
        # The kept frames follow the camera's own rate (every 3rd frame of a 25 FPS camera at fps=10 is 8.3 per
        # second), so the clip is written at the rate they really came in: it plays at real speed.
        span = clip.frames[-1][0] - clip.frames[0][0]
        fps = (len(clip.frames) - 1) / span if len(clip.frames) > 1 and span > 0 else float(self.cfg.fps)
        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), min(30.0, max(1.0, fps)), (w, h))
        if not writer.isOpened():
            raise OSError(f"cannot write {tmp}")
        try:
            for _, data in clip.frames:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    writer.write(img if img.shape[:2] == (h, w) else cv2.resize(img, (w, h)))
        finally:
            writer.release()
        tmp.replace(path)
        return str(path)

    def _prune(self) -> None:
        own = []
        for p in self.dir.iterdir():
            if _CLIP_NAME.fullmatch(p.name):
                try:
                    own.append((p.stat().st_mtime, p))
                except OSError:  # removed meanwhile
                    continue
        own.sort()
        for _, p in own[:max(0, len(own) - self.cfg.keep)]:
            try:
                p.unlink()
            except OSError:
                pass

    def close(self, timeout: float) -> None:
        with self.cond:
            self.closing = True
            self.cond.notify_all()
        self.thread.join(timeout=max(0.0, timeout))


class ClipRecorder:
    """One camera's rolling buffer of small JPEG frames (`fps` per second, `before_s` long) and the clips being
    filled. `offer` is called from the reader thread for every incoming frame; `start` from the worker on an event.
    An event inside a clip that is still being filled extends that clip (up to 3x its normal length) instead of
    starting a second one."""

    def __init__(self, camera: str, cfg: ClipConfig, writer: ClipWriter) -> None:
        self.camera, self.cfg, self.writer = camera, cfg, writer
        self.step = 1.0 / cfg.fps
        self.buffer: deque[tuple[float, bytes]] = deque(maxlen=max(1, int(cfg.before_s * cfg.fps) + 2))
        self.pending: list[_PendingClip] = []
        self.lock = threading.Lock()
        self.last_kept = 0.0
        self.max_len = 3 * (cfg.before_s + cfg.after_s)

    def offer(self, frame: np.ndarray, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if now - self.last_kept < self.step * 0.95:
            return
        self.last_kept = now
        h, w = frame.shape[:2]
        if w > self.cfg.max_width:
            frame = cv2.resize(frame, (self.cfg.max_width, round(h * self.cfg.max_width / w)),
                               interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        item = (now, buf.tobytes())
        with self.lock:
            self.buffer.append(item)
            for clip in self.pending:
                if now <= clip.end:
                    clip.frames.append(item)
        self.poll(now, grace=0.0)

    def start(self, event: dict[str, Any], text: str, at: float) -> None:
        """Begins (or extends) the clip around an event whose frame arrived at `at` (monotonic)."""
        eid = str(event.get("id", ""))
        with self.lock:
            for clip in self.pending:
                if at <= clip.end and clip.frames and at + self.cfg.after_s - clip.frames[0][0] <= self.max_len:
                    clip.end = max(clip.end, at + self.cfg.after_s)
                    clip.event_ids.append(eid)
                    return
            frames = [f for f in self.buffer if f[0] >= at - self.cfg.before_s]
            self.pending.append(_PendingClip(self.camera, event, text, at + self.cfg.after_s, frames, [eid]))

    def poll(self, now: float | None = None, *, grace: float = 2.0, flush: bool = False) -> None:
        """Hands finished clips to the writer: those whose end is more than `grace` seconds past (`offer` passes 0:
        a newer frame came, so the clip has all of its own; the worker passes 2 s for a stream that stalled), or
        every clip on `flush`."""
        now = time.monotonic() if now is None else now
        with self.lock:
            done = [c for c in self.pending if flush or now > c.end + grace]
            self.pending = [c for c in self.pending if c not in done]
        for clip in done:
            self.writer.put(clip)
