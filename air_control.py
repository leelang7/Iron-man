"""
Air Control - Minority-Report style gesture UI on MediaPipe Hands.

Three modes, switchable by hovering the top tabs with an extended index finger
(or by pressing M / TAB / 1-3 keys when the OpenCV window is focused):

  FILES    Pinch (thumb+index, right hand) on a file card in the left panel,
           drag, drop onto a colored folder on the right. Actually copies the
           file on disk and bursts particles on the target.
  ORBIT    Every file in air_workspace appears as a 3D node, clustered by
           extension. Thin gray edges link same-extension files; colored
           thick edges link each source file to its copies. Drag the universe
           with your RIGHT PALM, zoom by spreading/squeezing BOTH PALMS, fist
           to reset the view, pinch a node to drag it in 3D, point at a node
           to see its name.
  PAINT    Index up = draw, two fingers = hover, fist = undo, palm = clear.
           Move the index near the top palette to pick a color.

Keyboard fallbacks: ESC quit, M / TAB / 1-3 cycle/select mode, R reset.

Run from the `mediapipe` conda env (use run.bat).
"""

import argparse
import cv2
import mediapipe as mp
import numpy as np
import math
import sys
import time
import shutil
import random
import heapq
import send2trash
import threading
import queue as _queue
import json
import socket
import http.server
import hashlib
from collections import deque, OrderedDict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ============================================================
# User prefs sidecar
# ============================================================
# Small JSON file alongside this script that persists user-toggled state
# (cam brightness, Files sort mode, etc) across launches. Fail-soft on any
# read / write error so a missing or corrupted file never crashes the app.
_PREFS_PATH = Path(__file__).resolve().parent / "air_control_prefs.json"


def prefs_load():
    try:
        if _PREFS_PATH.exists():
            with _PREFS_PATH.open("r", encoding="utf-8") as f:
                return json.load(f) or {}
    except Exception:
        pass
    return {}


def prefs_save(prefs):
    try:
        with _PREFS_PATH.open("w", encoding="utf-8") as f:
            json.dump(prefs, f, indent=2)
    except Exception:
        pass


# Iter 325: PAINT strokes persistence (parity w/ web Iter 324).
# Separate sidecar — strokes can be tens of KB and saving them every
# tick would thrash _PREFS. Throttled by the caller (PaintMode).
# 200KB cap matches web; oversized strokes silently skip.
_PAINT_PATH = Path(__file__).resolve().parent / "air_control_paint.json"
_PAINT_SAVE_MAX_BYTES = 200 * 1024

def paint_load():
    try:
        if _PAINT_PATH.exists():
            with _PAINT_PATH.open("r", encoding="utf-8") as f:
                obj = json.load(f) or {}
            if obj.get("v") != 1:
                return None
            strokes_raw = obj.get("strokes")
            if not isinstance(strokes_raw, list):
                return None
            # Coerce sample tuples back — JSON gives us nested lists.
            out = []
            for s in strokes_raw:
                if not isinstance(s, list):
                    continue
                conv = []
                for sample in s:
                    if not isinstance(sample, list) or len(sample) < 3:
                        continue
                    pt = sample[0]
                    if (not isinstance(pt, list) or len(pt) != 2):
                        continue
                    color = sample[1]
                    if isinstance(color, list) and len(color) == 3:
                        color = tuple(int(c) for c in color)
                    elif not isinstance(color, tuple):
                        continue
                    width = int(sample[2])
                    alpha = float(sample[3]) if len(sample) > 3 else 1.0
                    conv.append(((int(pt[0]), int(pt[1])),
                                 color, width, alpha))
                if conv:
                    out.append(conv)
            return out
    except Exception:
        pass
    return None

def paint_save(strokes):
    try:
        # Skip empty trailing buffer to mirror web's serializer.
        out = []
        for s in strokes:
            if not s:
                continue
            conv = []
            for sample in s:
                pt = sample[0]
                color = sample[1]
                width = sample[2]
                alpha = sample[3] if len(sample) > 3 else 1.0
                conv.append([
                    [int(pt[0]), int(pt[1])],
                    [int(color[0]), int(color[1]), int(color[2])]
                    if isinstance(color, (tuple, list)) else color,
                    int(width),
                    float(alpha),
                ])
            out.append(conv)
        payload = json.dumps({"v": 1, "strokes": out})
        if len(payload) > _PAINT_SAVE_MAX_BYTES:
            return False
        with _PAINT_PATH.open("w", encoding="utf-8") as f:
            f.write(payload)
        return True
    except Exception:
        return False


_PREFS = prefs_load()
# Iter 168: holographic floor grid toggle (G key). Module-level so the
# OrbitMode renderer can read it without holding an App back-reference.
_SHOW_FLOOR = bool(_PREFS.get("show_floor", True))

# winsound is Windows-only and stdlib. Import is best-effort so non-Windows
# environments still run; on those platforms SFX silently no-ops.
try:
    import winsound as _winsound
except Exception:
    _winsound = None

# ============================================================
# Config
# ============================================================
CAM_INDEX = 0
W, H = 1280, 720
WORKSPACE = Path(__file__).resolve().parent / "air_workspace"
SOURCE_DIR = WORKSPACE / "source"
TARGETS_DEF = [
    ("inbox",   (88, 168, 255)),
    ("archive", (102, 220, 130)),
    ("trash",   (110, 90, 240)),
]

# Real-control workspace (FilesMode). Separate from air_workspace so ORBIT
# still has its sandbox to visualize. Each target carries a `kind`:
#   "move"  -> shutil.move  (source file disappears)
#   "trash" -> send2trash   (goes to Windows Recycle Bin)
FILES_WORKSPACE = Path(__file__).resolve().parent / "test_workspace"
FILES_SOURCE = FILES_WORKSPACE / "source"
FILES_TARGETS_DEF = [
    ("archive", (102, 220, 130), "move"),
    ("keep",    (88, 168, 255),  "move"),
    ("trash",   (90, 90, 240),   "trash"),
]
# Iter 301: hand-drawn user clusters (parity w/ web Iter 298-300).
# Each entry is a dict {name, color, rect:(x1,y1,x2,y2)}. Restored
# from _PREFS at module load. Stock zones (above) keep their auto-
# layout in _target_rects(); custom ones use their drawn rect. The
# `+` key arms cluster-draw mode; a pinch in empty space starts the
# rectangle, release finalizes, ESC cancels.
_USER_CLUSTERS = []
_USER_CLUSTER_PALETTE = [
    (214, 124, 255), (255, 214, 124), (124, 255, 160), (124, 214, 255),
    (255, 154, 124), (255, 180, 124), (214, 255, 124), (124, 255, 214),
]
try:
    for _uc in (_PREFS.get("user_clusters", []) or []):
        if not isinstance(_uc, dict): continue
        nm = _uc.get("name")
        rect = _uc.get("rect")
        col = _uc.get("color")
        if not nm or not rect or len(rect) != 4: continue
        _USER_CLUSTERS.append({
            "name": str(nm),
            "color": tuple(col) if isinstance(col, (list, tuple))
                     and len(col) == 3 else (214, 124, 255),
            "rect": tuple(int(v) for v in rect),
        })
except Exception:
    pass
# Iter 388: snapshot the count just restored so FilesMode can fire a
# one-shot "restored N custom clusters" toast on first FILES entry
# this session. Makes the Iter 298 cluster persistence discoverable.
_USER_CLUSTERS_RESTORED_COUNT = len(_USER_CLUSTERS)
_USER_CLUSTERS_RESTORED_ANNOUNCED = False

def _persist_user_clusters():
    try:
        _PREFS["user_clusters"] = [
            {"name": c["name"], "color": list(c["color"]),
             "rect": list(c["rect"])}
            for c in _USER_CLUSTERS
        ]
        prefs_save(_PREFS)
    except Exception:
        pass

# Iter 317: stable per-cluster-name 3D position fallback for OrbitMode
# when a custom cluster has no DEFAULT_POSITIONS entry. djb2-style
# hash mixed via xorshift so positions are deterministic across runs
# but spread out enough not to collide with the stock four.
def _fallback_pos3_py(name):
    h = 5381
    for ch in name:
        h = ((h * 33) + ord(ch)) & 0xFFFFFFFF
    ax = (h ^ (h >> 13)) * 0xC2B2AE35 & 0xFFFFFFFF
    ay = (ax ^ (ax >> 16)) * 0x85EBCA6B & 0xFFFFFFFF
    az = (ay ^ (ay >> 13)) * 0xC2B2AE35 & 0xFFFFFFFF
    return [
        (ax % 600) - 300,
        (ay % 300) - 150,
        (az % 300) - 150,
    ]

# Iter 301: ClusterDraw state. Module-level singleton (parity w/ web
# ClusterDraw). Mutated by the `+` key handler (arm/disarm), the per-
# frame hand tick in FilesMode.update, and ESC cancel.
_CLUSTER_DRAW = {
    "armed": False,
    "drawing": False,
    "start": None,         # (x, y)
    "end": None,
    "drawing_hand": None,  # "Left" | "Right"
}

def _cluster_draw_finalize():
    """Promote the in-progress rect into a new _USER_CLUSTERS entry
    when big enough, otherwise toast. Shared by the pinch-release
    tick and any future input paths."""
    s = _CLUSTER_DRAW["start"]
    e = _CLUSTER_DRAW["end"]
    _CLUSTER_DRAW["drawing"] = False
    _CLUSTER_DRAW["armed"] = False
    _CLUSTER_DRAW["start"] = None
    _CLUSTER_DRAW["end"] = None
    _CLUSTER_DRAW["drawing_hand"] = None
    if not s or not e:
        return
    # Iter 327: clamp to viewport so a hand jump past the camera edge
    # can't create an unreachable cluster. Same logic as web Iter 326.
    rx1 = max(0, min(W - 1, min(s[0], e[0])))
    ry1 = max(0, min(H - 1, min(s[1], e[1])))
    rx2 = max(0, min(W - 1, max(s[0], e[0])))
    ry2 = max(0, min(H - 1, max(s[1], e[1])))
    if rx2 - rx1 < 60 or ry2 - ry1 < 60:
        # Iter 380: include the actual drawn dimensions so the user
        # knows by how much they missed the 60x60 minimum (previously
        # they just saw "too small" and had to retry blind).
        _w = rx2 - rx1
        _h = ry2 - ry1
        _set_undo_toast(
            f"cluster-draw: too small (drew {_w}x{_h}, min 60x60)")
        SFX.click()
        return
    # Auto-name "cluster-N" finding the lowest free index. Skip names
    # colliding with stock targets too, defensively.
    used = {name for (name, _c, _k) in FILES_TARGETS_DEF}
    for uc in _USER_CLUSTERS:
        used.add(uc["name"])
    n = 1
    while f"cluster-{n}" in used:
        n += 1
    name = f"cluster-{n}"
    color = _USER_CLUSTER_PALETTE[(n - 1) % len(_USER_CLUSTER_PALETTE)]
    _USER_CLUSTERS.append({
        "name": name, "color": color,
        "rect": (rx1, ry1, rx2, ry2),
    })
    _persist_user_clusters()
    # Materialize the backing folder eagerly so the first dispatch
    # doesn't need to create it on the fly.
    try:
        (FILES_WORKSPACE / name).mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    # Iter 381: surface the '-' shortcut alongside the drop hint so
    # first-time users discover the delete path without hunting Help.
    _set_undo_toast(f"created {name} (drop files here · - deletes)")
    SFX.click()
TRASH_CONFIRM_SEC = 3.0  # window for left-hand fist after dropping on trash


# Iter 208: LAN HTTP SHARE — toggle via B key. Serves the workspace
# folder over HTTP on the local LAN so another device (phone, second
# PC) can browse to the URL and download files. Real cross-device
# transfer; parity twin to web Iter 207 BROADCAST BEAM.
#
# Security: this binds 0.0.0.0 and exposes the workspace read-only to
# anyone on the same network segment. Off by default; user must press
# B to start. Toast surfaces the URL on toggle.
# Iter 209: minimal multipart/form-data parser for the LAN upload endpoint.
# Avoids the deprecated cgi.FieldStorage; just enough to pull a single file
# part off a POST /upload request body.
def _parse_multipart_upload(rfile, content_type, content_length):
    import re
    out = {}
    m = re.search(r"boundary=([^;]+)", content_type or "", re.IGNORECASE)
    if not m:
        return out
    boundary = m.group(1).strip().strip('"')
    delim = b"--" + boundary.encode("ascii")
    body = rfile.read(content_length)
    if not body:
        return out
    for part in body.split(delim):
        if not part or part in (b"\r\n", b"--\r\n", b"--", b"\r\n--\r\n"):
            continue
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        hdr_end = part.find(b"\r\n\r\n")
        if hdr_end < 0:
            continue
        headers = part[:hdr_end].decode("latin1", errors="replace")
        data = part[hdr_end + 4:]
        fn_m = re.search(r'filename="([^"]*)"', headers)
        nm_m = re.search(r'name="([^"]*)"', headers)
        if not nm_m or not fn_m:
            continue
        out[nm_m.group(1)] = (fn_m.group(1), data)
    return out


# Tiny landing page so the LAN URL doesn't dump a raw directory listing
# at phone visitors. Has both a 'browse source/archive/keep' nav and an
# upload form that posts back to /upload — the upload lands as a new
# file in source/.
# Iter 224: built dynamically so we can append a 'Recent uploads' list
# from _LAN_SHARE.recent_uploads. Phone visitors see what's already
# arrived in source, useful confirmation feedback.
def _lan_landing_html():
    import html as _html
    rows = []
    now = time.time()
    for entry in reversed(list(_LAN_SHARE.recent_uploads)):
        age = now - entry.get("ts", now)
        if age < 60:
            age_str = f"{int(age)}s ago"
        elif age < 3600:
            age_str = f"{int(age / 60)}m ago"
        else:
            age_str = f"{int(age / 3600)}h ago"
        size_kb = max(1, int(entry.get("size", 0) / 1024))
        rows.append(
            f"<li><span class='nm'>{_html.escape(entry.get('name', '?'))}</span>"
            f" <span class='muted'>· {size_kb} KB · "
            f"{_html.escape(entry.get('ip', '?'))} · {age_str}</span></li>"
        )
    recent_block = (
        f"<h2>recent uploads</h2><ul class='recent'>{''.join(rows)}</ul>"
        if rows else ""
    )
    body = (
        "<!doctype html>"
        "<html><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>air-control / LAN share</title>"
        "<style>"
        "body{font-family:-apple-system,system-ui,'JetBrains Mono',monospace;"
        "background:#000;color:#eee;margin:0;padding:24px;"
        "letter-spacing:.04em}"
        "h1{font-size:14px;color:#7cd6ff;text-transform:lowercase;"
        "letter-spacing:.18em;margin:0 0 18px}"
        "h2{font-size:11px;color:#a0ff7c;text-transform:lowercase;"
        "letter-spacing:.18em;margin:28px 0 10px}"
        "ul{list-style:none;padding:0;margin:0 0 28px}"
        "li{margin:6px 0}"
        "a{color:#a0ff7c;text-decoration:none;"
        "border-bottom:1px solid rgba(160,255,124,.3)}"
        "a:hover{color:#fff}"
        "form{padding:16px;border:1px solid rgba(124,214,255,.4);"
        "border-radius:6px;background:rgba(124,214,255,.04)}"
        "input[type=file]{color:#bbb}"
        "button{background:#7cd6ff;color:#000;border:0;padding:8px 16px;"
        "font:600 12px/1 'JetBrains Mono',monospace;cursor:pointer;"
        "letter-spacing:.12em;text-transform:uppercase;border-radius:3px;"
        "margin-top:10px}"
        ".muted{color:#666;font-size:11px}"
        ".recent .nm{color:#dcdcdc}"
        "</style></head><body>"
        "<h1>air-control / LAN share</h1>"
        "<ul>"
        "<li><a href=\"source/\">source/</a></li>"
        "<li><a href=\"archive/\">archive/</a></li>"
        "<li><a href=\"keep/\">keep/</a></li>"
        "</ul>"
        "<form method=\"POST\" action=\"/upload\" enctype=\"multipart/form-data\">"
        "<div>upload a file (lands in source/)</div>"
        "<p><input type=\"file\" name=\"file\" required></p>"
        "<button type=\"submit\">UPLOAD</button>"
        "</form>"
        + recent_block +
        "<p class=\"muted\">read-only access to archive/keep. "
        "write access via /upload only.</p>"
        "</body></html>"
    )
    return body.encode("utf-8")


class _QuietHttpHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args, **kwargs):
        # Silence the per-request console spam from SimpleHTTPRequestHandler.
        pass

    def end_headers(self):
        # Iter 233: permissive CORS so a web tab on a different origin
        # (e.g. http://localhost:8000 hitting an ngrok-tunneled cv2)
        # can POST to /upload AND read the Content-Location header
        # back. Exposed headers list is required for the JS client to
        # see Content-Location via fetch().
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        # Iter 281: allow X-Content-SHA256 on the request so web clients
        # can attach a sender-side digest for LAN-routed content
        # verification.
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, X-Content-SHA256",
        )
        # Iter 281: expose the server-side digest + match flag so the
        # client can read them via fetch().
        self.send_header(
            "Access-Control-Expose-Headers",
            "Content-Location, X-Content-SHA256, X-Content-SHA256-Match",
        )
        return super().end_headers()

    def do_OPTIONS(self):
        # Preflight handshake for cross-origin POSTs.
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        # Iter 209: serve a small landing HTML at "/" instead of the raw
        # directory listing. Browsing into source/ etc. still falls through
        # to SimpleHTTPRequestHandler for real listings + downloads.
        # Iter 224: regenerated each visit so the embedded 'Recent uploads'
        # list reflects the live deque.
        if self.path in ("/", "/index.html"):
            body = _lan_landing_html()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        # Iter 230: /log endpoint exposes the persisted JSONL audit log
        # so a remote terminal can curl/tail it. Returns the last ~200
        # lines from <workspace>/.activity.log; no buffering on the
        # client side, plain text/jsonl. 404 if the log doesn't exist
        # yet (no activity yet this workspace).
        if self.path in ("/log", "/log.jsonl"):
            log_path = FILES_WORKSPACE / ".activity.log"
            if not log_path.exists():
                self.send_error(404, "no activity yet")
                return
            try:
                # Read the last ~64 KB so huge logs don't OOM the request.
                size = log_path.stat().st_size
                with open(log_path, "rb") as f:
                    if size > 64 * 1024:
                        f.seek(size - 64 * 1024)
                        # Skip a potentially partial first line.
                        f.readline()
                    tail = f.read()
            except OSError as e:
                self.send_error(500, f"log read failed: {e}")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(tail)))
            self.end_headers()
            self.wfile.write(tail)
            return
        return super().do_GET()

    def do_POST(self):
        # Iter 209: /upload accepts multipart form-data uploads. Writes
        # the file into FILES_SOURCE under a unique name (foo.jpg ->
        # foo (1).jpg if it exists). Refuses anything else. Real
        # cross-device transfer in the *other* direction — phone pushes
        # files into the workstation's source inbox.
        if self.path != "/upload":
            self.send_error(404, "not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400, "bad content-length")
            return
        if length <= 0 or length > 64 * 1024 * 1024:
            self.send_error(413, "payload too large (cap 64 MB)")
            return
        ct = self.headers.get("Content-Type", "")
        parts = _parse_multipart_upload(self.rfile, ct, length)
        f = parts.get("file")
        if not f:
            self.send_error(400, "missing 'file' field")
            return
        filename, data = f
        # Sanitise filename to a basename + strip path separators.
        safe = (filename or "upload.bin").replace("\\", "/").split("/")[-1]
        if not safe or safe in (".", ".."):
            safe = "upload.bin"
        # Walk for a unique name in source.
        FILES_SOURCE.mkdir(parents=True, exist_ok=True)
        target = FILES_SOURCE / safe
        if target.exists():
            stem = target.stem
            suf  = target.suffix
            for i in range(1, 1000):
                cand = FILES_SOURCE / f"{stem} ({i}){suf}"
                if not cand.exists():
                    target = cand
                    break
        try:
            target.write_bytes(data)
        except OSError as e:
            self.send_error(500, f"write failed: {e}")
            return
        # Iter 281: content verification on LAN-routed BEAM. If the
        # client sent a X-Content-SHA256 request header (web Iter 281+
        # does this), hash the bytes we actually received and compare.
        # We always hash since the cost is small relative to the disk
        # write and lets the response carry the server-side digest
        # back even when the client didn't send one (future-proof).
        try:
            server_sha = hashlib.sha256(data).hexdigest()
        except Exception:
            server_sha = ""
        client_sha = self.headers.get("X-Content-SHA256", "").strip().lower()
        sha_match = None
        if client_sha:
            sha_match = (client_sha == server_sha)
            # Iter 284: persist verified-clean arrivals so the FilesMode
            # source-card render can flag them with a green ✓ for the
            # life of this process. We only add on positive match; a
            # mismatch leaves the row unmarked (the warning toast in
            # iter 281 was sufficient signal for the bad-transit case).
            if sha_match:
                try:
                    _LAN_SHARE.verified_names.add(target.name)
                except Exception:
                    pass
        # Iter 288: byte-equal duplicate detection. Compare server_sha
        # against every previously-seen filename's sha — if a match
        # exists under a different name, enqueue a notice so the user
        # can decide what to do (we never auto-dedupe; user may want
        # to keep both names for clarity / archival). Then record the
        # new mapping. Parity w/ web Iter 287.
        if server_sha:
            try:
                existing = None
                for nm, sh in _LAN_SHARE.file_shas.items():
                    if sh == server_sha and nm != target.name:
                        existing = nm
                        break
                if existing is not None:
                    _LAN_SHARE.pending_dup_notices.append(
                        (target.name, existing, server_sha[:8])
                    )
                _LAN_SHARE.file_shas[target.name] = server_sha
            except Exception:
                pass
        # Iter 233: build a relative URL for the just-written file so the
        # response can include it as Content-Location. Behind ngrok /
        # cloudflared / Tailscale, the public host is in the Host header
        # — clients (web BEAM) read Content-Location and resolve against
        # the URL they POSTed to, which is already the public one.
        import urllib.parse as _urlparse
        rel_url = "/source/" + _urlparse.quote(target.name)
        # Iter 209: bump upload counter so the main render loop knows
        # to refresh the FilesMode source view.
        try:
            _LAN_SHARE.upload_seq += 1
        except Exception:
            pass
        # Iter 213: log the inbound transfer to the ActivityLog so the L
        # key history overlay shows where files came from, not just where
        # they went. Origin label includes the client IP so multiple
        # phones uploading at once stay distinguishable.
        client = self.client_address[0] if self.client_address else "?"
        try:
            push_activity(f"LAN<{client}>", "source",
                          [target.name], "move")
        except Exception:
            pass
        # Iter 218: bump per-client tally so the HUD can render a live
        # 'N from <ip>' breakdown under the QR card. Move-to-end so
        # the most recent uploader sits at the bottom of the chip list.
        # Iter 271: also detect first-time visitors so the main loop
        # can toast "LAN client <ip> connected". was_known is read
        # BEFORE the bump so a re-appearing IP (re-entered the ring
        # after falling off the 6-slot cap) also counts as a join.
        try:
            was_known = client in _LAN_SHARE.clients
            count = _LAN_SHARE.clients.get(client, 0) + 1
            _LAN_SHARE.clients[client] = count
            _LAN_SHARE.clients.move_to_end(client)
            while len(_LAN_SHARE.clients) > 6:
                _LAN_SHARE.clients.popitem(last=False)
            if not was_known and client:
                try:
                    _LAN_SHARE.pending_join_notices.append(client)
                except Exception:
                    pass
        except Exception:
            pass
        # Iter 224: append to rolling uploads log so the landing page
        # can render a 'Recent uploads' list. Phone visitor sees their
        # own pushes confirmed + any other uploaders' arrivals.
        try:
            _LAN_SHARE.recent_uploads.append({
                "ts": time.time(),
                "ip": client,
                "name": target.name,
                "size": len(data),
            })
        except Exception:
            pass
        body = (
            f"<!doctype html><html><body style='font-family:monospace;"
            f"background:#000;color:#a0ff7c;padding:24px'>"
            f"<p>uploaded: <b>{target.name}</b> ({len(data)} bytes)</p>"
            f"<p><a style='color:#7cd6ff' href='{rel_url}'>"
            f"{rel_url}</a></p>"
            f"<p><a style='color:#7cd6ff' href='/'>back</a></p>"
            f"</body></html>"
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        # Iter 233: shareable download URL exposed via Content-Location.
        # Web BEAM resolves it against the POST URL (which is whatever
        # public host they pasted in via Shift+B — works through ngrok /
        # cloudflared / Tailscale just as well as a LAN IP). Receiver
        # can then copy the URL to clipboard for sharing.
        self.send_header("Content-Location", rel_url)
        # Iter 281: include the server-side digest so the client can
        # display it / log it. Include the match flag only when the
        # client provided a header to compare against (otherwise the
        # field would be meaninglessly "false" against an empty input).
        if server_sha:
            self.send_header("X-Content-SHA256", server_sha)
        if sha_match is not None:
            self.send_header(
                "X-Content-SHA256-Match",
                "true" if sha_match else "false",
            )
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _LanShare:
    def __init__(self):
        self.server = None
        self.thread = None
        self.url = ""
        self.port = 0
        self._default_port = 8080
        # Iter 209: upload counter — bumped by do_POST on a successful
        # write into source. The main render loop watches it and pushes
        # a FilesMode.refresh so phone-side uploads appear without
        # needing an R press. GIL guarantees the int read/write is
        # atomic across the server thread + main thread.
        self.upload_seq = 0
        # Iter 210: cached QR code (BGR ndarray) for the current URL,
        # computed once per start() via cv2.QRCodeEncoder. Phone scans
        # this instead of typing the IP into a browser.
        self.qr_image = None
        # Iter 218: rolling client count keyed by IP. Bumped by do_POST
        # on each successful upload. Rendered under the QR card so the
        # user sees a live 'N from <ip>' breakdown of who's pushing
        # files. Capped at 6 entries; oldest drops. OrderedDict so the
        # render order is insertion order (newest at the bottom).
        self.clients = OrderedDict()
        # Iter 224: rolling recent-uploads log. Each entry is
        # {ts, ip, name, size}. Capped at 10. Rendered into the landing
        # page so phone visitors see what's already arrived in source.
        self.recent_uploads = deque(maxlen=10)
        # Iter 271: thread-safe queue of "new IP just posted for the
        # first time" notifications. do_POST appends from the server
        # thread; the main loop drains and toasts so the user sees
        # their LAN mesh grow. cv2 has no /ping endpoint so we can't
        # detect leaves like web Iter 270 does — joins only.
        self.pending_join_notices = deque(maxlen=8)
        # Iter 284: set of filenames that arrived via /upload with a
        # matching X-Content-SHA256 (the sender provided a hash and
        # the bytes we received matched). FilesMode source-card render
        # paints a green ✓ on those rows so the user can spot
        # "verified clean from a peer" at a glance. Parity w/ web
        # Iter 283. Lives in memory only (cleared on restart); the
        # write thread (do_POST) and the render thread are decoupled
        # by Python's GIL + set being thread-safe for add/__contains__.
        self.verified_names = set()
        # Iter 288: filename -> sha256 hex digest map of every file
        # that has ever arrived via /upload. Lets the next arrival's
        # do_POST check whether the new bytes match an existing source
        # file (byte-equal duplicate) and enqueue a warning notice.
        # Parity w/ web Iter 287 — same shape as the JS _META.sha
        # cache. Both threads (server + main) touch this; the GIL +
        # str-key dict assignment makes the race acceptable.
        self.file_shas = {}
        # Iter 288: thread-safe queue of "byte-equal duplicate" notices
        # for the main loop to toast. Entries are
        # (new_name, existing_name, sha_short).
        self.pending_dup_notices = deque(maxlen=8)

    @staticmethod
    def _lan_ip():
        """Best-effort LAN IP. Open a UDP socket toward a public address;
        the OS picks the outbound interface and we read its bound IP. No
        packets are actually sent. Falls back to 127.0.0.1 if anything
        about networking is unhappy."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(("8.8.8.8", 80))
                ip = s.getsockname()[0]
            finally:
                s.close()
            return ip
        except OSError:
            return "127.0.0.1"

    def is_on(self):
        return self.server is not None

    def start(self):
        if self.is_on():
            return True
        # Walk a small port range so a busy 8080 doesn't fail the whole
        # toggle. SimpleHTTPRequestHandler 'directory' kwarg landed in 3.7.
        def make_handler(*a, **kw):
            return _QuietHttpHandler(*a, directory=str(FILES_WORKSPACE), **kw)
        last_err = None
        for p in range(self._default_port, self._default_port + 16):
            try:
                self.server = http.server.HTTPServer(("0.0.0.0", p), make_handler)
                self.port = p
                break
            except OSError as e:
                last_err = e
                continue
        if self.server is None:
            return False
        self.url = f"http://{self._lan_ip()}:{self.port}/"
        # Iter 210: precompute the QR code image so the render loop just
        # blits a cached ndarray. cv2.QRCodeEncoder returns a tiny tightly-
        # packed binary matrix; upscale it nearest-neighbour to a usable
        # phone-camera size (~180x180) before caching.
        try:
            enc = cv2.QRCodeEncoder_create()
            qr_small = enc.encode(self.url)
            if qr_small is not None and qr_small.size > 0:
                qr_big = cv2.resize(qr_small, (180, 180),
                                    interpolation=cv2.INTER_NEAREST)
                # cv2 returns single-channel (or BGR); coerce to BGR so
                # we can blit into the main img without channel mismatch.
                if qr_big.ndim == 2:
                    qr_big = cv2.cvtColor(qr_big, cv2.COLOR_GRAY2BGR)
                self.qr_image = qr_big
            else:
                self.qr_image = None
        except Exception:
            self.qr_image = None
        self.thread = threading.Thread(target=self.server.serve_forever,
                                        daemon=True)
        self.thread.start()
        return True

    def stop(self):
        if not self.is_on():
            return False
        try:
            self.server.shutdown()
        except Exception:
            pass
        try:
            self.server.server_close()
        except Exception:
            pass
        self.server = None
        self.thread = None
        self.qr_image = None
        self.clients = OrderedDict()
        self.recent_uploads.clear()
        return True


_LAN_SHARE = _LanShare()


# Iter 291: idle SHA backfill daemon. Walks FILES_SOURCE every 1.5s
# and hashes one file lacking a cached sha into _LAN_SHARE.file_shas.
# Lets the dup-detection system (Iter 288) cover files that were
# already present before the verification work landed — not just
# files that arrived via /upload. Daemon thread so the main render
# loop never blocks on the hash (cv2 is single-threaded otherwise).
# Parity with web Iter 290. Files > IDLE_HASH_MAX_BYTES get an
# empty-string sentinel so the loop doesn't thrash on them.
_IDLE_HASH_INTERVAL_SEC = 1.5
_IDLE_HASH_MAX_BYTES = 16 * 1024 * 1024
_idle_hash_thread = None


def _idle_hash_loop():
    while True:
        try:
            time.sleep(_IDLE_HASH_INTERVAL_SEC)
            # Iter 313: walk all non-trash cluster folders, not just
            # FILES_SOURCE. Source comes first so user-facing rows
            # hash first; archive / keep / user clusters get their
            # turn once source is fully cached. _LAN_SHARE.file_shas
            # is keyed by basename so same-name-different-content
            # across clusters lose one (rare; acceptable for v1).
            cluster_dirs = [FILES_SOURCE]
            for nm, _col, kind in FILES_TARGETS_DEF:
                if kind == "trash":
                    continue
                cluster_dirs.append(FILES_WORKSPACE / nm)
            for uc in _USER_CLUSTERS:
                cluster_dirs.append(FILES_WORKSPACE / uc["name"])
            target = None
            for d in cluster_dirs:
                if not d.exists():
                    continue
                try:
                    for p in sorted(d.iterdir()):
                        if not p.is_file():
                            continue
                        if p.name not in _LAN_SHARE.file_shas:
                            target = p
                            break
                except OSError:
                    continue
                if target is not None:
                    break
            if target is None:
                continue
            try:
                if target.stat().st_size > _IDLE_HASH_MAX_BYTES:
                    _LAN_SHARE.file_shas[target.name] = ""
                    continue
                h = hashlib.sha256()
                with open(target, "rb") as f:
                    for chunk in iter(lambda: f.read(64 * 1024), b""):
                        h.update(chunk)
                hex_ = h.hexdigest()
                # Dup-against-existing check (parity w/ Iter 288's
                # do_POST path).
                for nm, sh in list(_LAN_SHARE.file_shas.items()):
                    if sh == hex_ and nm != target.name:
                        try:
                            _LAN_SHARE.pending_dup_notices.append(
                                (target.name, nm, hex_[:8])
                            )
                        except Exception:
                            pass
                        break
                _LAN_SHARE.file_shas[target.name] = hex_
            except OSError:
                # File moved/deleted between iterdir + open; skip
                # (will retry on next pass if it reappeared).
                pass
        except Exception:
            # Never let the daemon thread die from a transient error.
            pass


def _ensure_idle_hash_thread():
    global _idle_hash_thread
    if _idle_hash_thread is not None and _idle_hash_thread.is_alive():
        return
    t = threading.Thread(target=_idle_hash_loop, daemon=True,
                         name="idle-hash-backfill")
    _idle_hash_thread = t
    t.start()


# Iter 293: lazy "set of sha values appearing on 2+ source files"
# cache. Refreshed every 0.5s so the FilesMode render stays cheap (a
# single full _LAN_SHARE.file_shas walk per refresh window). Returns
# only sha values with a sibling — the source card render checks
# `sha in set` to decide whether to draw the dup-sibling glyph.
# Parity with web Iter 292's _dupShaSetLazy.
_DUP_SHA_SET = set()
_DUP_SHA_UNTIL = 0.0

def _dup_sha_set_lazy():
    global _DUP_SHA_SET, _DUP_SHA_UNTIL
    now = time.time()
    if now < _DUP_SHA_UNTIL:
        return _DUP_SHA_SET
    seen = {}
    out = set()
    try:
        for nm, sh in _LAN_SHARE.file_shas.items():
            if not sh:        # skip oversize sentinel + missing
                continue
            seen[sh] = seen.get(sh, 0) + 1
            if seen[sh] >= 2:
                out.add(sh)
    except Exception:
        pass
    _DUP_SHA_SET = out
    _DUP_SHA_UNTIL = now + 0.5
    return _DUP_SHA_SET

C = {
    "bg":       (24, 22, 30),
    "panel":    (40, 36, 50),
    "panelHi":  (60, 54, 76),
    "fg":       (240, 240, 240),
    "muted":    (160, 158, 170),
    "accent":   (0, 191, 255),
    "accent2":  (60, 140, 255),
    "good":     (102, 220, 130),
    "bad":      (110, 90, 240),
    "node":     (190, 180, 90),
    "src":      (0, 191, 255),
    "dst":      (110, 90, 240),
    "path":     (90, 220, 250),
    "edge":     (140, 140, 170),
    "visited":  (50, 140, 200),
    "frontier": (220, 220, 120),
    "current":  (60, 140, 255),
}

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ============================================================
# Workspace
# ============================================================
def ensure_workspace():
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    for name, _ in TARGETS_DEF:
        (WORKSPACE / name).mkdir(parents=True, exist_ok=True)
    samples = {
        "report.txt":   "Quarterly report Q1 2026 - air-control demo.\n",
        "photo.jpg":    "(image placeholder)\n",
        "design.pdf":   "(pdf placeholder)\n",
        "code.py":      "print('hello from gesture-copied file')\n",
        "music.mp3":    "(audio placeholder)\n",
        "movie.mp4":    "(video placeholder)\n",
        "notes.md":     "# Notes\n\n- Pinch to grab.\n- Drop on a folder.\n",
    }
    for name, body in samples.items():
        p = SOURCE_DIR / name
        if not p.exists():
            p.write_text(body, encoding="utf-8")


def ensure_files_workspace():
    FILES_SOURCE.mkdir(parents=True, exist_ok=True)
    for name, _, _ in FILES_TARGETS_DEF:
        if name != "trash":  # trash is the OS recycle bin, not a folder we own
            (FILES_WORKSPACE / name).mkdir(parents=True, exist_ok=True)
    # Seed a handful of dummy files only if the source is empty, so users
    # have something to play with on first run. Real files dropped into
    # test_workspace/source/ are kept.
    if not any(FILES_SOURCE.iterdir()):
        samples = {
            "report.txt":  "Quarterly report Q1 2026 - real-control demo.\n",
            "photo.jpg":   "(image placeholder)\n",
            "design.pdf":  "(pdf placeholder)\n",
            "code.py":     "print('hello from gesture-moved file')\n",
            "notes.md":    "# Notes\n\n- Pinch to grab.\n- Drop on archive/keep to MOVE.\n- Drop on trash, then left fist to CONFIRM.\n",
        }
        for n, body in samples.items():
            (FILES_SOURCE / n).write_text(body, encoding="utf-8")


# ============================================================
# Drawing / math helpers
# ============================================================
def clamp(x, lo, hi): return max(lo, min(hi, x))
def dist(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])


# --- Smoothed rounded-rect/panel chrome (cv2 has integer-precise corners
#     so its fills look pixelated). We render fills with PIL once per unique
#     (w, h, color, radius) and blit. Outlines stay in cv2 (already AA).
_RECT_CACHE = OrderedDict()
_RECT_CACHE_CAP = 200


def _render_pill_fill(w, h, color, radius):
    """Solid PIL rounded rectangle with smooth AA corners."""
    pil = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(pil).rounded_rectangle(
        (0, 0, w - 1, h - 1), radius=radius,
        fill=(int(color[2]), int(color[1]), int(color[0]), 255))
    # Stored in BGRA so _blit_rgba (which already swaps to BGR) keeps colors.
    arr = np.array(pil)
    return arr


def _render_panel_shadow(w, h, radius):
    """Soft drop-shadow under a panel of size (w,h). Margin around the
    panel rect so we can blit at (x1 - margin, y1 - margin)."""
    M = 18
    pil = Image.new("RGBA", (w + 2 * M, h + 2 * M), (0, 0, 0, 0))
    ImageDraw.Draw(pil).rounded_rectangle(
        (M, M + 6, M + w, M + h + 6), radius=radius,
        fill=(0, 0, 0, 140))
    pil = pil.filter(ImageFilter.GaussianBlur(10))
    return np.array(pil)


def rounded_rect(img, p1, p2, color, radius=14, thickness=-1):
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    if x2 <= x1 or y2 <= y1:
        return
    w, h = x2 - x1, y2 - y1
    radius = max(1, min(radius, w // 2, h // 2))
    if thickness < 0:
        # Smooth-AA PIL fill, cached per shape signature.
        key = ("fill", w, h, tuple(int(c) for c in color), radius)
        cached = _RECT_CACHE.get(key)
        if cached is None:
            cached = _render_pill_fill(w, h, color, radius)
            _RECT_CACHE[key] = cached
            if len(_RECT_CACHE) > _RECT_CACHE_CAP:
                _RECT_CACHE.popitem(last=False)
        else:
            _RECT_CACHE.move_to_end(key)
        _blit_rgba(img, cached, x1, y1)
    else:
        # Outline: cv2 lines + ellipse arcs are already anti-aliased.
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, cv2.LINE_AA)


def panel(img, p1, p2, alpha=0.78, color=None, radius=14):
    """Glass-style panel: drop shadow first, then translucent fill, then a
    1px highlight rim. The drop shadow gives the card a real 'floating' feel."""
    color = color or C["panel"]
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return
    radius = max(1, min(radius, w // 2, h // 2))

    # Drop shadow (cached per shape)
    shadow_key = ("shadow", w, h, radius)
    shadow = _RECT_CACHE.get(shadow_key)
    if shadow is None:
        shadow = _render_panel_shadow(w, h, radius)
        _RECT_CACHE[shadow_key] = shadow
        if len(_RECT_CACHE) > _RECT_CACHE_CAP:
            _RECT_CACHE.popitem(last=False)
    else:
        _RECT_CACHE.move_to_end(shadow_key)
    _blit_rgba(img, shadow, x1 - 18, y1 - 18)

    # Translucent body: alpha blend the panel fill with the background.
    overlay = img.copy()
    rounded_rect(overlay, p1, p2, color, radius=radius, thickness=-1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    # Highlight rim (cv2 outline, already AA)
    rounded_rect(img, p1, p2, C["panelHi"], radius=radius, thickness=1)


# --- Aim beam + target ping (cv2 ports of the web track helpers) -----------
def _draw_dashed_line(img, p1, p2, color, thick=1, dash_len=7, gap=7, offset=0):
    dx = p2[0] - p1[0]; dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return
    ux, uy = dx / length, dy / length
    step = dash_len + gap
    d = (-offset) % step
    while d < length:
        ax = int(p1[0] + ux * d)
        ay = int(p1[1] + uy * d)
        b_end = min(d + dash_len, length)
        bx = int(p1[0] + ux * b_end)
        by = int(p1[1] + uy * b_end)
        cv2.line(img, (ax, ay), (bx, by), color, thick, cv2.LINE_AA)
        d += step


def draw_aim(img, from_xy, to_xy, color):
    """Animated dashed beam from cursor to predicted drop target."""
    t = time.time()
    offset = int(t * 60) % 14
    _draw_dashed_line(img, from_xy, to_xy, color, thick=1, offset=offset)
    pulse = 0.5 + 0.5 * math.sin(t * 4.5)
    r1 = 14 + int(pulse * 5)
    r2 = 24 + int(pulse * 9)
    cv2.circle(img, (int(to_xy[0]), int(to_xy[1])), r1, color, 2, cv2.LINE_AA)
    cv2.circle(img, (int(to_xy[0]), int(to_xy[1])), r2, color, 1, cv2.LINE_AA)


def draw_target_ping(img, center, color):
    """Subtle dashed pulse ring marking a candidate drop target."""
    t = time.time()
    pulse = 0.5 + 0.5 * math.sin(t * 3.2 + center[0] * 0.01)
    r1 = 22 + int(pulse * 5)
    r2 = 34 + int(pulse * 8)
    cv2.circle(img, (int(center[0]), int(center[1])), r1, color, 1, cv2.LINE_AA)
    cv2.circle(img, (int(center[0]), int(center[1])), r2, color, 1, cv2.LINE_AA)


# Synthesized UI sounds via winsound.Beep. Beep is synchronous (blocks the
# calling thread) so we feed events to a single daemon worker thread that
# consumes them in order; the render loop never stalls.
#
# winsound.Beep produces a single tone -- no envelope, no filters. The
# resulting "drop" / "trash" / "undo" sounds are sequences of tones. Crude
# vs. the web's WebAudio synthesis, but enough audible weight that the
# gesture feels acknowledged on cv2 too. Mirrors web Iter 21 vocabulary.
class _CV2_SFX:
    def __init__(self):
        # Restore mute state from the prefs sidecar (Iter 78). Defaults to
        # unmuted if missing or malformed.
        self.muted = bool(_PREFS.get("muted", False))
        self._q = _queue.Queue(maxsize=16)
        if _winsound is not None:
            t = threading.Thread(target=self._worker, daemon=True)
            t.start()

    def _worker(self):
        while True:
            note = self._q.get()
            if note is None:
                continue
            freq, dur_ms = note
            try:
                # winsound.Beep clamps freq to [37, 32767] on Win32.
                _winsound.Beep(max(37, min(32767, int(freq))), max(1, int(dur_ms)))
            except Exception:
                pass

    def _enqueue(self, *notes):
        if self.muted or _winsound is None:
            return
        for n in notes:
            try:
                self._q.put_nowait(n)
            except _queue.Full:
                # Drop tones if the worker is backlogged -- audio is non-critical.
                return

    # Public API mirrors web SFX names.
    def drop(self):       self._enqueue((1400, 35), (700, 35), (350, 50))
    def trash(self):      self._enqueue((220, 50), (160, 80), (110, 140))
    def undo(self):       self._enqueue((520, 70), (392, 100))
    def click(self):      self._enqueue((880, 25))
    def mode_switch(self): self._enqueue((660, 35), (880, 40))


SFX = _CV2_SFX()


def draw_hud_frame(img):
    """Tactical HUD: four L-shaped corner brackets + a slow vertical scan
    line. Pure ambient polish so the frame reads like a targeting display.
    Mirrors the web Iter 35 frame."""
    inset = 12
    x1, y1 = inset, 88
    x2, y2 = W - inset, H - 88
    arm = 28
    breath = 0.28 + 0.06 * math.sin(time.time() * 5.2)
    # Tint accent in BGR.
    col = (255, 214, 124)
    # Build all bracket strokes onto a single overlay, alpha-blend once.
    overlay = np.zeros_like(img)
    cv2.line(overlay, (x1, y1 + arm), (x1, y1), col, 1, cv2.LINE_AA)
    cv2.line(overlay, (x1, y1),       (x1 + arm, y1), col, 1, cv2.LINE_AA)
    cv2.line(overlay, (x2 - arm, y1), (x2, y1), col, 1, cv2.LINE_AA)
    cv2.line(overlay, (x2, y1),       (x2, y1 + arm), col, 1, cv2.LINE_AA)
    cv2.line(overlay, (x1, y2 - arm), (x1, y2), col, 1, cv2.LINE_AA)
    cv2.line(overlay, (x1, y2),       (x1 + arm, y2), col, 1, cv2.LINE_AA)
    cv2.line(overlay, (x2 - arm, y2), (x2, y2), col, 1, cv2.LINE_AA)
    cv2.line(overlay, (x2, y2 - arm), (x2, y2), col, 1, cv2.LINE_AA)
    # Inner tick marks pointing inward at each corner.
    tick = 8
    for (px, py, dx, dy) in [
        (x1 + arm + 4, y1, 0, tick),       # TL inside-down
        (x1, y1 + arm + 4, tick, 0),       # TL inside-right
        (x2 - arm - 4, y1, 0, tick),
        (x2, y1 + arm + 4, -tick, 0),
        (x1 + arm + 4, y2, 0, -tick),
        (x1, y2 - arm - 4, tick, 0),
        (x2 - arm - 4, y2, 0, -tick),
        (x2, y2 - arm - 4, -tick, 0),
    ]:
        cv2.line(overlay, (px, py), (px + dx, py + dy),
                 tuple(int(c * 0.7) for c in col), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, breath, img, 1 - breath, 0, img)

    # Slow vertical scan line (~8s sweep) with a soft horizontal gradient.
    period = 8.0
    ph = (time.time() % period) / period
    sy = int(y1 + (y2 - y1) * ph)
    # Build a 1-row gradient strip and stamp it.
    span = x2 - x1
    grad = np.zeros((1, span, 3), dtype=np.uint8)
    for i in range(span):
        f = abs((i / span) - 0.5)               # 0 at center, 0.5 at edges
        a = max(0, 0.20 * (1 - f * 2))
        grad[0, i] = tuple(int(c * a) for c in col)
    # Stamp scan line + a faint 6-px echo below.
    if 0 <= sy < H:
        slab = img[sy:sy + 1, x1:x2]
        cv2.add(slab, grad, dst=slab)
    if 0 <= sy + 6 < H:
        grad2 = (grad.astype(np.int32) * 0.35).astype(np.uint8)
        slab2 = img[sy + 6:sy + 7, x1:x2]
        cv2.add(slab2, grad2, dst=slab2)


def draw_proximity_halo(img, center, cursor, color, reach=240):
    """Distance-driven halo on a candidate cluster -- intensifies as the
    cursor approaches. Pairs with draw_target_ping (constant-amplitude
    ambient pulse) to add a magnetic targeting feel. Mirrors web Iter 32."""
    if cursor is None:
        return
    cx, cy = int(center[0]), int(center[1])
    d = math.hypot(cursor[0] - cx, cursor[1] - cy)
    if d >= reach:
        return
    lin = 1.0 - d / reach
    f = lin * lin                # eased: gentle far, snaps near
    r = int(26 + 22 * f)
    alpha = 0.20 + 0.65 * f
    width = max(1, int(1 + 1.6 * f))
    overlay = img.copy()
    cv2.circle(overlay, (cx, cy), r, color, width, cv2.LINE_AA)
    if f > 0.45:
        inner_a = (f - 0.45) * 0.9
        # Inner faint ring for depth, blended at lower alpha by drawing on
        # the same overlay with a thinner line (the global blend below
        # carries both).
        cv2.circle(overlay, (cx, cy), int(r * 0.66), color, 1, cv2.LINE_AA)
        alpha = max(alpha, inner_a)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


# --- Text rendering: PIL Segoe UI with a per-label bitmap LRU cache ---------
# Naive PIL per frame is ~30 ms (BGR<->RGB roundtrip + truetype raster).
# Most labels are static, so we cache rendered RGBA bitmaps per
# (text, size, color, bold, shadow) and just alpha-blit each frame.
# Cache hit cost: a small alpha composite on ~100x20 pixels (~50 us).
_FONT_CACHE = {}
_FONT_PATHS_REG = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
_FONT_PATHS_BOLD = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/seguibd.ttf",
                    "C:/Windows/Fonts/arialbd.ttf"]


def _pil_font(size, bold=False):
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    for p in (_FONT_PATHS_BOLD if bold else []) + _FONT_PATHS_REG:
        if Path(p).exists():
            try:
                f = ImageFont.truetype(p, size)
                _FONT_CACHE[key] = f
                return f
            except OSError:
                continue
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


_BITMAP_CACHE = OrderedDict()
_BITMAP_CACHE_CAP = 800


def _render_label_rgba(s, font, color_bgr, shadow):
    """Rasterize one label as an RGBA np.ndarray + the ascent in px."""
    drw_meas = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bb = drw_meas.textbbox((0, 0), s, font=font)
    asc, dsc = font.getmetrics()
    pad = 2 + (2 if shadow else 0)
    w = max(1, bb[2] - bb[0] + pad)
    h = max(1, asc + dsc + pad)
    pad_x = -bb[0] + 1
    pil = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    drw = ImageDraw.Draw(pil)
    rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
    if shadow:
        drw.text((pad_x + 1, 2), s, font=font, fill=(0, 0, 0, 255))
    drw.text((pad_x, 1), s, font=font, fill=rgb + (255,))
    return np.array(pil), asc


def _blit_rgba(img, bmp, x, y):
    H, W = img.shape[:2]
    bh, bw = bmp.shape[:2]
    if x >= W or y >= H or x + bw <= 0 or y + bh <= 0:
        return
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + bw), min(H, y + bh)
    sx1, sy1 = x1 - x, y1 - y
    sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)
    dst = img[y1:y2, x1:x2]
    src = bmp[sy1:sy2, sx1:sx2]
    alpha = src[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    rgb = src[:, :, [2, 1, 0]]   # RGBA -> BGR
    dst[:] = (rgb * alpha + dst * (1.0 - alpha)).astype(np.uint8)


def _label(s, scale, color, bold, shadow):
    """Cached bitmap getter."""
    size = max(10, int(scale * 28))
    key = (s, size, tuple(color), bool(bold), bool(shadow))
    cached = _BITMAP_CACHE.get(key)
    if cached is not None:
        _BITMAP_CACHE.move_to_end(key)
        return cached
    font = _pil_font(size, bold=bold)
    bmp, asc = _render_label_rgba(s, font, color, shadow)
    _BITMAP_CACHE[key] = (bmp, asc)
    if len(_BITMAP_CACHE) > _BITMAP_CACHE_CAP:
        _BITMAP_CACHE.popitem(last=False)
    return bmp, asc


def text(img, s, pos, scale=0.55, color=None, thick=1, shadow=True):
    color = color or C["fg"]
    bmp, asc = _label(s, scale, color, thick >= 2, shadow)
    _blit_rgba(img, bmp, int(pos[0]), int(pos[1]) - asc)


def text_center(img, s, center, scale=0.55, color=None, thick=1, shadow=True):
    color = color or C["fg"]
    bmp, asc = _label(s, scale, color, thick >= 2, shadow)
    bh, bw = bmp.shape[:2]
    _blit_rgba(img, bmp,
               int(center[0] - bw / 2),
               int(center[1] - bh / 2))


def flush_text(img):
    """No-op; text() draws directly. Kept for backward-compat."""
    return


def glow_circle(img, c, r, color, glow=2):
    overlay = img.copy()
    for k in range(glow, 0, -1):
        cv2.circle(overlay, c, r + k * 4, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.18, img, 0.82, 0, img)
    cv2.circle(img, c, r, color, -1, cv2.LINE_AA)


# ============================================================
# Hand tracking with EMA smoothing
# ============================================================
mp_hands = mp.solutions.hands
mp_face_det = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh


# FACE_OVAL: ordered ring of face_mesh landmark indices that traces the
# outline of the face from forehead, clockwise back around through the chin.
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]


class FaceTracker:
    """Lazy wrapper around MediaPipe face_detection (bbox, cheap) and
    face_mesh (468 landmarks, used only when Iron Man mode is on)."""
    def __init__(self):
        self._det = None
        self._mesh = None

    def _detector(self):
        if self._det is None:
            self._det = mp_face_det.FaceDetection(
                model_selection=0, min_detection_confidence=0.5)
        return self._det

    def _mesher(self):
        if self._mesh is None:
            # Iter 236: refine_landmarks=True enables the extra 10 iris
            # landmarks (indices 468-477) needed for EYE GAZE tracking.
            # First 468 indices stay identical to the refine=False mesh
            # so iron-man / style / privacy renderers keep working.
            self._mesh = mp_face_mesh.FaceMesh(
                max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
        return self._mesh

    def bbox(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self._detector().process(rgb)
        if not res.detections:
            return None
        d = res.detections[0].location_data.relative_bounding_box
        h, w = bgr.shape[:2]
        x1 = max(0, int(d.xmin * w))
        y1 = max(0, int(d.ymin * h))
        x2 = min(w, int((d.xmin + d.width) * w))
        y2 = min(h, int((d.ymin + d.height) * h))
        return (x1, y1, x2, y2)

    def landmarks(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self._mesher().process(rgb)
        if not res.multi_face_landmarks:
            return None
        h, w = bgr.shape[:2]
        return [(int(p.x * w), int(p.y * h))
                for p in res.multi_face_landmarks[0].landmark]


# Iter 236: EYE GAZE tracking via face-mesh iris landmarks. With
# refine_landmarks=True, MediaPipe face mesh returns indices 468..477:
#   468..472 : left iris (5 ring + center)
#   473..477 : right iris
# Combined with eye-corner landmarks 33 / 263 we estimate where on the
# canvas the user is looking, smooth it, and surface a crosshair the
# rest of the app can hover-test against. Toggleable via E key.
#
# Calibration is rough — sensitivity values were eyeballed against a
# laptop webcam at normal sitting distance. Good enough for showing
# 'this is where I'm looking' as a visible cue; not precise enough to
# pick out a specific source row blindly. The HoverTip dwell threshold
# absorbs the residual jitter via EMA smoothing.
class _GazeState:
    """Iter 236/238: VIEW-ONLY gaze indicator. Renders a crosshair where
    the user is looking; intentionally does NOT participate in any
    control path (V/T/Y/B/HoverTip/...) so it can't conflict with
    hand-pointed intent. Pure visual feedback."""
    SMOOTH = 0.78
    SENS_X = 5.0   # multiplied with normalised iris offset
    SENS_Y = 4.0
    STALE_SEC = 1.0

    def __init__(self):
        self.enabled = bool(_PREFS.get("gaze_enabled", False))
        self.pos = None
        self.last_update_t = 0.0

    def update_from_landmarks(self, lms):
        if not self.enabled or lms is None or len(lms) < 478:
            return
        try:
            # Iris centers (averaging the 5-point iris ring gives a
            # more stable centre than landmark[468] alone, but the
            # ring centre is close enough). Mirror image - cam flipped
            # already in main render, so 'left iris' here is the user's
            # right iris and vice versa, but symmetry means it doesn't
            # matter for the averaged gaze vector.
            li = lms[468]
            ri = lms[473]
            ix = (li[0] + ri[0]) / 2.0
            iy = (li[1] + ri[1]) / 2.0
            # Outer eye corners as the face-axis reference.
            le_out = lms[33]
            re_out = lms[263]
            face_cx = (le_out[0] + re_out[0]) / 2.0
            face_cy = (le_out[1] + re_out[1]) / 2.0
            eye_span = math.hypot(re_out[0] - le_out[0],
                                   re_out[1] - le_out[1])
            if eye_span < 10:
                return
            # Normalised iris offset from face axis in eye-span units.
            dx = (ix - face_cx) / eye_span
            dy = (iy - face_cy) / eye_span
            # Project to screen.
            gx = W * 0.5 + dx * self.SENS_X * W
            gy = H * 0.5 + dy * self.SENS_Y * H
            gx = max(0.0, min(W - 1.0, gx))
            gy = max(0.0, min(H - 1.0, gy))
            # EMA smoothing.
            if self.pos is None:
                self.pos = (gx, gy)
            else:
                s = self.SMOOTH
                self.pos = (s * self.pos[0] + (1 - s) * gx,
                            s * self.pos[1] + (1 - s) * gy)
            self.last_update_t = time.time()
        except (IndexError, TypeError):
            pass

    def render(self, img):
        if not self.enabled or self.pos is None:
            return
        if time.time() - self.last_update_t > self.STALE_SEC:
            return
        x, y = int(self.pos[0]), int(self.pos[1])
        # Outer ring + centre dot + crosshair ticks.
        cv2.circle(img, (x, y), 22, C["accent"], 2, cv2.LINE_AA)
        cv2.circle(img, (x, y), 4, C["accent"], -1, cv2.LINE_AA)
        for dx0, dy0, dx1, dy1 in (
            (-30, 0, -10, 0), (10, 0, 30, 0),
            (0, -30, 0, -10), (0, 10, 0, 30),
        ):
            cv2.line(img, (x + dx0, y + dy0), (x + dx1, y + dy1),
                     C["accent"], 1, cv2.LINE_AA)
        text(img, "GAZE", (x + 26, y - 24), 0.38, C["accent"], 1)


_GAZE = _GazeState()


def apply_privacy_blur(img, bbox):
    """Pure mosaic over the face region. Downscale to a tiny grid (10 blocks
    across) and upscale with NEAREST -- chunky, unambiguous censorship that
    can't be reconstructed by any deblur. No gaussian on top, because that
    smooths the blocks back into a recoverable smear."""
    if bbox is None:
        return
    x1, y1, x2, y2 = bbox
    pad = int(0.25 * max(x2 - x1, y2 - y1))     # cover hair, ears, jaw
    x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
    x2 = min(img.shape[1], x2 + pad); y2 = min(img.shape[0], y2 + pad)
    region = img[y1:y2, x1:x2]
    if region.size == 0:
        return
    rh, rw = region.shape[:2]
    blocks_x = 10                                # 10 blocks across the face
    sw = max(2, blocks_x)
    sh = max(2, int(rh * blocks_x / rw))
    small = cv2.resize(region, (sw, sh), interpolation=cv2.INTER_AREA)
    img[y1:y2, x1:x2] = cv2.resize(small, (rw, rh),
                                   interpolation=cv2.INTER_NEAREST)


_HELMET_TEMPLATE = None     # (rgba_array, helmet_height_in_template_pixels)


def _load_helmet_asset():
    """If the user dropped an Iron Man PNG into ./assets/iron_man.png (or just
    ./iron_man.png), use that as the template. Returns (rgba_array, helmet_h)
    or None. Helmet height is auto-detected from the non-transparent rows."""
    root = Path(__file__).resolve().parent
    for p in (root / "assets" / "iron_man.png", root / "iron_man.png"):
        if not p.exists():
            continue
        try:
            pil = Image.open(str(p)).convert("RGBA")
            # Downsize huge images so warpAffine doesn't blow the frame time
            mx = max(pil.size)
            if mx > 512:
                f = 512 / mx
                pil = pil.resize((int(pil.size[0] * f), int(pil.size[1] * f)),
                                 Image.LANCZOS)
            arr = np.array(pil)
            alpha = arr[:, :, 3]
            if alpha.any():
                rows = np.where(alpha.any(axis=1))[0]
                helmet_h = int(rows[-1] - rows[0] + 1)
            else:
                helmet_h = arr.shape[0]
            print(f"[iron-man] using asset: {p}  ({arr.shape[1]}x{arr.shape[0]})",
                  file=sys.stderr)
            return arr, helmet_h
        except Exception as e:
            print(f"[iron-man] failed to load {p}: {e}", file=sys.stderr)
    return None


def _get_helmet_template():
    """Returns (rgba_array, helmet_h) from assets/iron_man.png if present, or
    None to mean 'fall back to drawing from face landmarks directly'."""
    global _HELMET_TEMPLATE
    if _HELMET_TEMPLATE is None:
        loaded = _load_helmet_asset()
        # Sentinel "tried but missing" so we don't probe disk every frame.
        _HELMET_TEMPLATE = loaded if loaded is not None else ("none", 0)
    if isinstance(_HELMET_TEMPLATE, tuple) and _HELMET_TEMPLATE[0] == "none":
        return None
    return _HELMET_TEMPLATE


def _draw_iron_man_from_template(img, lms, tpl, helmet_h):
    """Asset path: warp a pre-baked PNG onto the face via face_mesh anchors."""
    th, tw = tpl.shape[:2]
    forehead = lms[10]
    chin = lms[152]
    le_outer = lms[33]
    re_outer = lms[263]
    fx = (forehead[0] + chin[0]) * 0.5
    fy = (forehead[1] + chin[1]) * 0.5
    face_h = math.hypot(chin[0] - forehead[0], chin[1] - forehead[1])
    angle_deg = math.degrees(math.atan2(re_outer[1] - le_outer[1],
                                        re_outer[0] - le_outer[0]))
    scale = (face_h * 1.18) / max(1, helmet_h)
    M = cv2.getRotationMatrix2D((tw / 2, th / 2), angle_deg, scale)
    M[0, 2] += fx - tw / 2
    M[1, 2] += fy - th / 2
    warped = cv2.warpAffine(tpl, M, (img.shape[1], img.shape[0]),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0, 0))
    alpha = warped[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    bgr = warped[:, :, [2, 1, 0]]
    img[:] = (bgr * alpha + img * (1 - alpha)).astype(np.uint8)


def _draw_iron_man_procedural(img, lms):
    """Procedural fallback. Draws straight onto the face via face_mesh
    landmarks -- adapts to face shape and head tilt automatically.

    Stylized: red body + gold T-plate + cyan eye slits with halo."""
    oval = np.array([lms[i] for i in FACE_OVAL], dtype=np.int32)
    cx, cy = int(np.mean(oval[:, 0])), int(np.mean(oval[:, 1]))
    grown = []
    for px, py in oval:
        dx = px - cx
        dy = py - cy
        grown.append((int(cx + dx * 1.12), int(cy + dy * 1.12)))
    grown_arr = np.array(grown, dtype=np.int32)

    # Red helmet body
    cv2.fillPoly(img, [grown_arr], (38, 38, 200))      # BGR red
    cv2.polylines(img, [grown_arr], True, (16, 16, 110), 3, cv2.LINE_AA)
    # Top highlight stripe
    top_strip = grown_arr[grown_arr[:, 1].argsort()][:6]
    if len(top_strip) >= 3:
        cv2.polylines(img, [top_strip[np.argsort(top_strip[:, 0])]], False,
                      (80, 80, 230), 2, cv2.LINE_AA)

    # Gold T-plate from forehead to upper lip
    forehead = lms[10]
    nose_tip = lms[1]
    upper_lip = lms[0]
    eye_l = lms[33]
    eye_r = lms[263]
    half_w = max(8, int(abs(eye_l[0] - eye_r[0]) * 0.22))
    plate = np.array([
        (nose_tip[0] - half_w * 2, forehead[1] + 4),
        (nose_tip[0] + half_w * 2, forehead[1] + 4),
        (nose_tip[0] + half_w,     upper_lip[1] - 4),
        (nose_tip[0] - half_w,     upper_lip[1] - 4),
    ], dtype=np.int32)
    cv2.fillPoly(img, [plate], (50, 200, 240))           # BGR gold-ish
    cv2.polylines(img, [plate], True, (20, 130, 180), 2, cv2.LINE_AA)

    # Eye slits at real eye-corner positions, with halo
    le_in = lms[133]; le_out = lms[33]
    re_in = lms[362]; re_out = lms[263]
    for inner, outer in ((le_in, le_out), (re_in, re_out)):
        dx = outer[0] - inner[0]
        dy = outer[1] - inner[1]
        length = max(1.0, math.hypot(dx, dy))
        nx, ny = -dy / length, dx / length
        thick = max(4.0, length * 0.18)
        quad = np.array([
            (inner[0] + int(nx * thick * 0.4),
             inner[1] + int(ny * thick * 0.4)),
            (inner[0] - int(nx * thick * 0.4),
             inner[1] - int(ny * thick * 0.4)),
            (outer[0] - int(nx * thick),
             outer[1] - int(ny * thick)),
            (outer[0] + int(nx * thick),
             outer[1] + int(ny * thick)),
        ], dtype=np.int32)
        cv2.fillPoly(img, [quad], (250, 240, 200))
        overlay = img.copy()
        cv2.circle(overlay, outer, int(length * 0.35),
                   (250, 230, 160), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.30, img, 0.70, 0, img)


def draw_iron_man(img, lms):
    """Dispatch: real PNG asset wins, else procedural from face landmarks."""
    tpl = _get_helmet_template()
    if tpl is not None:
        _draw_iron_man_from_template(img, lms, tpl[0], tpl[1])
    else:
        _draw_iron_man_procedural(img, lms)


# --- Stylish overlay set: neon face mesh + bloom + vignette + scanline ------

# MediaPipe's tesselation edges -- ~900 (a,b) pairs.
_FACEMESH_TESS_EDGES = list(mp_face_mesh.FACEMESH_TESSELATION)


def draw_face_mesh_neon(img, lms):
    """Cyan->magenta gradient wireframe over the face mesh tesselation, with a
    cheap halo pass first to give edges a glowing rim."""
    H_img = img.shape[0]
    # Halo pass: thicker, cooler line. Two passes is cheaper than a real
    # gaussian blur and still reads as a glow.
    for a, b in _FACEMESH_TESS_EDGES:
        if a < len(lms) and b < len(lms):
            cv2.line(img, lms[a], lms[b], (140, 70, 30), 3, cv2.LINE_AA)
    # Crisp line on top, color gradient based on vertical position.
    for a, b in _FACEMESH_TESS_EDGES:
        if a < len(lms) and b < len(lms):
            pa = lms[a]; pb = lms[b]
            t = max(0.0, min(1.0, ((pa[1] + pb[1]) * 0.5) / H_img))
            col = (int(255 - 55 * t), int(200 - 140 * t), int(80 + 150 * t))
            cv2.line(img, pa, pb, col, 1, cv2.LINE_AA)
    # Vertex dots
    for x, y in lms:
        cv2.circle(img, (x, y), 1, (220, 230, 255), -1, cv2.LINE_AA)


_VIGNETTE_MASK = None


def _get_vignette_mask():
    """Pre-compute a 3-channel mask that darkens corners. Cached."""
    global _VIGNETTE_MASK
    if _VIGNETTE_MASK is None:
        h, w = H, W
        Y, X = np.ogrid[:h, :w]
        cx, cy = w * 0.5, h * 0.5
        d = np.sqrt(((X - cx) / cx) ** 2 + ((Y - cy) / cy) ** 2)
        v = np.clip(d, 0.0, 1.4) / 1.4
        m = 1.0 - (v ** 2) * 0.55             # 0.45 at corners, 1.0 at center
        _VIGNETTE_MASK = np.dstack([m, m, m]).astype(np.float32)
    return _VIGNETTE_MASK


def apply_style_overlay(img, t):
    """Vignette + cool color tint + slow horizontal scanline."""
    # Vignette
    img[:] = (img.astype(np.float32) * _get_vignette_mask()).astype(np.uint8)
    # Cool tint: push blue/cyan slightly, suppress red highlights.
    # Cheap channel-wise nudge.
    img[:, :, 0] = cv2.add(img[:, :, 0], 8)   # B up
    img[:, :, 2] = cv2.subtract(img[:, :, 2], 4)  # R down
    # Scanline band that drifts top to bottom (~6 sec period)
    y = int(((t * 0.16) % 1.0) * H)
    band_h = 3
    if 0 <= y < H - band_h:
        img[y:y + band_h] = cv2.add(img[y:y + band_h],
                                    np.array([60, 60, 60], dtype=np.uint8))


def draw_hand_bloom_pass(img, hand):
    """Extra glow pass on the hand connections so the existing wire skeleton
    reads as 'tech HUD'. Cheap: thicker warm-colored line under the real one."""
    if hand is None:
        return
    lm = hand.landmarks
    for a, b in mp_hands.HAND_CONNECTIONS:
        cv2.line(img, lm[a], lm[b], (160, 100, 30), 5, cv2.LINE_AA)
    for x, y in lm:
        cv2.circle(img, (x, y), 8, (160, 100, 30), -1, cv2.LINE_AA)
    # Big glowing fingertip
    cv2.circle(img, hand.tip, 14, (220, 220, 255), -1, cv2.LINE_AA)


class Smoother:
    def __init__(self, alpha=0.55):
        self.alpha = alpha
        self.last = {}

    def apply(self, key, pts):
        prev = self.last.get(key)
        if prev is None or len(prev) != len(pts):
            self.last[key] = list(pts)
            return pts
        a = self.alpha
        out = [(px + a * (x - px), py + a * (y - py)) for (x, y), (px, py) in zip(pts, prev)]
        self.last[key] = out
        return out

    def forget(self, key):
        self.last.pop(key, None)


class HandInfo:
    __slots__ = ("label", "landmarks", "tip", "thumb", "middle", "palm",
                 "pinch_d", "span", "pinch_ratio", "fingers")

    def __init__(self, lms, label, w, h, smoother):
        self.label = label
        raw = [(lm.x * w, lm.y * h) for lm in lms]
        sm = smoother.apply(label, raw)
        self.landmarks = [(int(p[0]), int(p[1])) for p in sm]
        self.tip = self.landmarks[8]
        self.thumb = self.landmarks[4]
        self.middle = self.landmarks[12]
        self.palm = self.landmarks[0]
        # Hand "size" reference: wrist -> middle-finger MCP. Lets us interpret
        # finger distances independent of how big the hand is on screen
        # (camera distance + hand size both affect raw pixel distances).
        self.span = max(20.0, dist(self.landmarks[0], self.landmarks[9]))
        self.pinch_d = dist(self.thumb, self.tip)
        self.pinch_ratio = self.pinch_d / self.span
        self.fingers = self._fingers_up()

    def _fingers_up(self):
        lm = self.landmarks
        ups = []
        if self.label == "Right":
            ups.append(lm[4][0] > lm[3][0] + 4)
        else:
            ups.append(lm[4][0] < lm[3][0] - 4)
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
            ups.append(lm[tip][1] < lm[pip][1] - 8)
        return ups

    @property
    def is_point(self):
        return self.fingers[1] and not any(self.fingers[2:])

    @property
    def is_palm(self):
        return all(self.fingers[1:])

    @property
    def is_fist(self):
        return not any(self.fingers[1:])


class Tracker:
    def __init__(self, complexity=1):
        # Looser-than-default thresholds so the SECOND hand isn't dropped
        # early. Default 0.7/0.55 lost the non-dominant hand often. Going too
        # low (0.45/0.35) introduced jitter and broke pinch-drag stability.
        # Iter 240: raise min_detection_confidence so MediaPipe ITSELF
        # is less generous about fitting a 21-point skeleton onto
        # ambiguous regions; downstream Tracker.process still applies
        # span + score + geometry filters as a second line of defence.
        # Tracking confidence kept low so a real hand mid-motion doesn't
        # drop, but a freshly-detected hand has to be 0.70+ to enter
        # the tracker at all.
        self.hands = mp_hands.Hands(
            model_complexity=complexity,
            max_num_hands=2,
            min_detection_confidence=0.70,
            min_tracking_confidence=0.45,
        )
        self.smoother = Smoother(alpha=0.55)

    # Per-hand detector confidence -- updated by process() and read by
    # _draw_hand_debug so the user can see "the detector found my hand
    # but is only 0.42 sure" type signals.
    last_conf = {"Left": 0.0, "Right": 0.0}

    def process(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self.hands.process(rgb)
        h, wd = bgr.shape[:2]
        infos = {"Left": None, "Right": None}
        seen = set()
        # Reset confidences each frame; if a hand is missing it's 0.
        self.last_conf["Left"] = 0.0
        self.last_conf["Right"] = 0.0
        if res.multi_hand_landmarks:
            # Screen-X based labeling. MediaPipe's handedness classifier is
            # unreliable when only one hand is in view and sometimes flips on
            # certain poses. In a mirrored selfie frame the metaphor is direct:
            # the hand on the LEFT side of the screen IS the user's left hand,
            # and the hand on the RIGHT side is the user's right hand. So we
            # just sort detected wrists by x and assign labels.
            detected = []
            for i, hand_lms in enumerate(res.multi_hand_landmarks):
                wrist_x = hand_lms.landmark[0].x  # normalized
                # Detector's own confidence for this hand. The label MediaPipe
                # assigned is unreliable for us (see above) but the score is
                # still meaningful as a detection-quality signal.
                score = 0.0
                try:
                    score = float(res.multi_handedness[i].classification[0].score)
                except Exception:
                    pass
                detected.append((wrist_x, hand_lms, score))
            # Iter 239 / 240: filter ghost detections — MediaPipe Hands
            # sometimes fits a 21-point skeleton to a face / cluster of
            # skin-tone pixels with no real hand present, producing a
            # 'hand' that hovers without the user raising anything.
            # Three cheap filters combined:
            #   span      : wrist-MCP distance, real hand at usual
            #               webcam distance is well above ~55px
            #   score     : detector classification confidence; ghost
            #               fits commonly score around 0.6-0.7 while
            #               real hands score 0.85+
            #   geometry  : finger landmarks should be DOWNSTREAM of
            #               wrist along the palm axis (palm vector ·
            #               (tip - wrist) > 0). Random fits often
            #               violate this with kinked skeletons.
            MIN_HAND_SPAN_PX = 55
            MIN_DETECT_SCORE = 0.80
            valid = []
            for wrist_x, hand_lms, score in detected:
                if score < MIN_DETECT_SCORE:
                    continue
                lm = hand_lms.landmark
                w_pt = (lm[0].x * wd, lm[0].y * h)
                m_pt = (lm[9].x * wd, lm[9].y * h)
                t_pt = (lm[12].x * wd, lm[12].y * h)
                span_px = math.hypot(w_pt[0] - m_pt[0], w_pt[1] - m_pt[1])
                if span_px < MIN_HAND_SPAN_PX:
                    continue
                # Palm axis: wrist -> middle-MCP. Tip of middle finger
                # should lie along (or past) that axis. Negative dot
                # means the 'skeleton' is folded backwards on itself —
                # near-certain ghost fit.
                ax = m_pt[0] - w_pt[0]
                ay = m_pt[1] - w_pt[1]
                tx = t_pt[0] - w_pt[0]
                ty = t_pt[1] - w_pt[1]
                if (ax * tx + ay * ty) < 0:
                    continue
                valid.append((wrist_x, hand_lms, score))
            valid.sort(key=lambda d: d[0])
            if len(valid) == 1:
                # single hand: choose label by which half it's in
                lab = "Left" if valid[0][0] < 0.5 else "Right"
                infos[lab] = HandInfo(valid[0][1].landmark, lab, wd, h, self.smoother)
                self.last_conf[lab] = valid[0][2]
                seen.add(lab)
            elif len(valid) >= 2:
                infos["Left"] = HandInfo(valid[0][1].landmark, "Left", wd, h, self.smoother)
                infos["Right"] = HandInfo(valid[1][1].landmark, "Right", wd, h, self.smoother)
                self.last_conf["Left"] = valid[0][2]
                self.last_conf["Right"] = valid[1][2]
                seen.update(("Left", "Right"))
        for lab in ("Left", "Right"):
            if lab not in seen:
                self.smoother.forget(lab)
        return infos


# ============================================================
# Pinch state with hysteresis
# ============================================================
class PinchState:
    """Hysteresis on pinch_ratio (thumb-tip / hand-span). Ratio thresholds are
    invariant to how big the hand appears in frame, unlike absolute pixels.

    release_dwell: ratio must stay above OFF for this many consecutive frames
    before pinch is considered released. Filters out 1-2 frame jitter spikes
    so a held pinch doesn't randomly drop the file mid-drag."""
    def __init__(self, on=0.50, off=0.68, release_dwell=3):
        self.on, self.off = on, off
        self.release_dwell = release_dwell
        self.active = {"Left": False, "Right": False}
        self.above_off = {"Left": 0, "Right": 0}

    def update(self, hand):
        if hand is None:
            return False
        lab = hand.label
        was = self.active[lab]
        r = hand.pinch_ratio
        if r > self.off:
            self.above_off[lab] += 1
            if was and self.above_off[lab] >= self.release_dwell:
                self.active[lab] = False
        else:
            self.above_off[lab] = 0
            if not was and r < self.on:
                self.active[lab] = True
        return self.active[lab]


# ============================================================
# Dwell click
# ============================================================
class DwellClicker:
    def __init__(self, dwell=0.55, radius=34):
        self.dwell, self.radius = dwell, radius
        self.center = None
        self.start = 0.0
        self.target_id = None

    def update(self, pos, target_id):
        now = time.time()
        if target_id is None or pos is None:
            self.target_id = None
            self.center = None
            return 0.0, False
        if self.target_id != target_id:
            self.target_id = target_id
            self.center = pos
            self.start = now
            return 0.0, False
        if dist(pos, self.center) > self.radius:
            self.center = pos
            self.start = now
            return 0.0, False
        progress = (now - self.start) / self.dwell
        if progress >= 1.0:
            self.target_id = None
            self.start = now + 1e9
            return 1.0, True
        return progress, False


# ============================================================
# Particles
# ============================================================
class Particles:
    def __init__(self):
        self.parts = []

    def burst(self, pos, color, n=24, speed=6, life=0.7, direction=None):
        """Optional `direction` = (dx, dy) px/frame motion vector. When given,
        particles spray in a ~120 deg cone aligned with motion and pick up a
        speed boost scaled by |direction|, so a fast-thrown release visibly
        splashes forward. Without direction, original radial fountain."""
        base_ang = None
        mag = 0.0
        if direction is not None:
            mag = math.hypot(direction[0], direction[1])
            if mag > 2.0:
                base_ang = math.atan2(direction[1], direction[0])
        boost = min(6.0, mag * 0.4)
        for _ in range(n):
            if base_ang is not None:
                a = base_ang + (random.random() - 0.5) * (math.pi * 0.66)
            else:
                a = random.random() * math.tau
            s = (speed + boost * random.random()) * (0.4 + random.random())
            vx = math.cos(a) * s
            vy = math.sin(a) * s - (0.0 if base_ang is not None else 1.2)
            self.parts.append({
                "x": pos[0], "y": pos[1],
                "vx": vx, "vy": vy,
                "life": life, "age": 0.0, "color": color, "r": random.randint(2, 4),
            })

    def trail(self, pos, color, n=1):
        for _ in range(n):
            self.parts.append({
                "x": pos[0] + random.randint(-3, 3), "y": pos[1] + random.randint(-3, 3),
                "vx": random.uniform(-0.5, 0.5), "vy": random.uniform(-0.8, 0.2),
                "life": 0.35, "age": 0.0, "color": color, "r": random.randint(2, 3),
            })

    def inflow(self, from_pos, to_pos, color, n=1, speed=6.0):
        """Iter 193: GRAVITY WELL — particles emitted at from_pos with
        velocity pointed at to_pos. Used while carrying a file: each
        candidate target's center pulses inflow toward the cursor so
        the cluster reads as 'attracting' the carried file."""
        dx = to_pos[0] - from_pos[0]
        dy = to_pos[1] - from_pos[1]
        length = math.hypot(dx, dy)
        if length < 1.0:
            return
        nx, ny = dx / length, dy / length
        for _ in range(n):
            # Slight angular jitter so the stream looks turbulent rather
            # than a rigid line.
            a = math.atan2(ny, nx) + (random.random() - 0.5) * 0.45
            s = speed * (0.7 + random.random() * 0.6)
            self.parts.append({
                "x": from_pos[0] + random.randint(-3, 3),
                "y": from_pos[1] + random.randint(-3, 3),
                "vx": math.cos(a) * s,
                "vy": math.sin(a) * s,
                "life": 0.55, "age": 0.0,
                "color": color, "r": random.randint(2, 3),
            })

    def update_draw(self, img, dt):
        keep = []
        for p in self.parts:
            p["age"] += dt
            if p["age"] >= p["life"]:
                continue
            p["x"] += p["vx"]; p["y"] += p["vy"]; p["vy"] += 0.18
            a = 1.0 - p["age"] / p["life"]
            col = tuple(int(c * a) for c in p["color"])
            cv2.circle(img, (int(p["x"]), int(p["y"])), max(1, int(p["r"] * a)), col, -1, cv2.LINE_AA)
            keep.append(p)
        self.parts = keep


# ============================================================
# Flight ghosts — small fading file-card that animates from drop point to the
# destination cluster, leaving a trail. Visual only, fired after the actual
# move/trash has already committed. Module-level singleton so any mode can
# push without plumbing it through constructors.
_FLIGHTS = []


def push_flight(pos, target, color, file_label, life=0.42):
    if pos is None or target is None:
        return
    _FLIGHTS.append({
        "x": float(pos[0]), "y": float(pos[1]),
        "tx": float(target[0]), "ty": float(target[1]),
        "age": 0.0, "life": life,
        "file": str(file_label), "color": tuple(int(c) for c in color),
    })


def update_draw_flights(img, dt, particles):
    keep = []
    for f in _FLIGHTS:
        f["age"] += dt
        if f["age"] >= f["life"]:
            continue
        # Exponential ease toward target each frame.
        f["x"] += (f["tx"] - f["x"]) * 0.20
        f["y"] += (f["ty"] - f["y"]) * 0.20
        if random.random() < 0.8:
            particles.trail((int(f["x"]), int(f["y"])), f["color"], n=1)
        t = f["age"] / f["life"]
        alpha = max(0.0, 1.0 - t * t)
        w, hh = 100, 26
        x, y = int(f["x"]), int(f["y"])
        overlay = img.copy()
        rounded_rect(overlay, (x - w // 2, y - hh // 2),
                     (x + w // 2, y + hh // 2), (10, 10, 14),
                     radius=6, thickness=-1)
        cv2.addWeighted(overlay, alpha * 0.85, img, 1 - alpha * 0.85, 0, img)
        rim = tuple(int(c * alpha) for c in f["color"])
        rounded_rect(img, (x - w // 2, y - hh // 2),
                     (x + w // 2, y + hh // 2), rim,
                     radius=6, thickness=1)
        text_center(img, f["file"][:14], (x, y + 3), 0.42, (240, 240, 240), 1, shadow=False)
        keep.append(f)
    _FLIGHTS[:] = keep


# ============================================================
# Activity log — persistent top-right feed of last dispatches.
# Mirrors the web ActivityLog (Iter 14). Survives ~30s, fades with age.
# ============================================================
_ACTIVITY = []
_ACTIVITY_TTL = 30.0   # seconds visible
_ACTIVITY_CAP = 6

# Concentric ring shockwave -- emitted at the drop point and at the receiving
# cluster center on every dispatch. Pure visual polish, no input or state.
_SHOCKWAVES = []


def draw_carry_stack(img, x, y, count, color, w=180, h=36, offset_y=24):
    """Fanned-out card stack behind the cursor when carrying multiple files.
    Sells the "I'm holding a stack of papers" gesture in a way a single
    pill bubble does not. Mirrors the web Iter 24 visual."""
    if count <= 1:
        return
    layers = min(5, count - 1)
    for i in range(layers, 0, -1):
        a = (i / layers) * 0.55
        dy = offset_y + i * 6
        dx = (-i * 2) if (i % 2 == 0) else (i * 2)
        rot = ((-1) if (i % 2 == 0) else 1) * (i * 0.04)
        cx = int(x + dx)
        cy = int(y + dy)
        # Rotated card: use cv2.fillPoly on a 4-corner polygon.
        cos_r = math.cos(rot)
        sin_r = math.sin(rot)
        hw, hh = w / 2, h / 2
        corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        pts = np.array(
            [[int(cx + p[0] * cos_r - p[1] * sin_r),
              int(cy + p[0] * sin_r + p[1] * cos_r)] for p in corners],
            dtype=np.int32,
        )
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], (10, 10, 14))
        cv2.polylines(overlay, [pts], True, color, 1, cv2.LINE_AA)
        # Left-edge color stripe: a thinner rotated rect inside.
        stripe_corners = [(-hw + 2, -hh + 3), (-hw + 5, -hh + 3),
                          (-hw + 5,  hh - 3), (-hw + 2,  hh - 3)]
        spts = np.array(
            [[int(cx + p[0] * cos_r - p[1] * sin_r),
              int(cy + p[0] * sin_r + p[1] * cos_r)] for p in stripe_corners],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [spts], color)
        cv2.addWeighted(overlay, a, img, 1 - a, 0, img)


# Cluster-to-cluster pulses. Every successful move dispatch spawns one of
# these; OrbitMode renders the persistent connection lines between cluster
# centers and animates each pulse along its line. Pure visual; mirrors the
# web Iter 26 effect so both tracks share the same data-flow aesthetic.
_PULSES = []
_PULSE_LIFE = 0.9
_PULSE_CAP = 24


def draw_flick_preview(img, from_x, from_y, to_x, to_y, color):
    """Faint dashed line + crosshair reticle marking where a flick release
    would land. Distinct from draw_aim (which marks the cursor's nearest
    cluster). Color tinted by the target cluster. Mirrors web Iter 53."""
    dx = to_x - from_x
    dy = to_y - from_y
    length = math.hypot(dx, dy)
    if length < 30:
        return
    # Dashed line. cv2 has no native dashed-line primitive, so we step along
    # the segment and emit short dashes. 8 px on, 8 px off.
    seg = 16
    steps = int(length // seg)
    nx = dx / max(1.0, length)
    ny = dy / max(1.0, length)
    overlay = img.copy()
    for i in range(steps):
        x1 = int(from_x + (i * seg + 1) * nx)
        y1 = int(from_y + (i * seg + 1) * ny)
        x2 = int(from_x + (i * seg + 8) * nx)
        y2 = int(from_y + (i * seg + 8) * ny)
        cv2.line(overlay, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    # Target reticle: outer ring + four crosshair ticks
    tx, ty = int(to_x), int(to_y)
    cv2.circle(img, (tx, ty), 22, color, 2, cv2.LINE_AA)
    cv2.line(img, (tx - 26, ty), (tx - 18, ty), color, 1, cv2.LINE_AA)
    cv2.line(img, (tx + 18, ty), (tx + 26, ty), color, 1, cv2.LINE_AA)
    cv2.line(img, (tx, ty - 26), (tx, ty - 18), color, 1, cv2.LINE_AA)
    cv2.line(img, (tx, ty + 18), (tx, ty + 26), color, 1, cv2.LINE_AA)
    # Label
    label = "FLICK ->"
    (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
    cv2.putText(img, label, (tx - lw // 2, ty - 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.42, color, 1, cv2.LINE_AA)


def draw_hover_tooltip(img, x, y, name, sub, color):
    """Small floating nameplate -- rounded card with a wedge pointer on its
    left edge, in the cluster's accent color. Mirrors the web Iter 45 chrome.
    `color` is BGR."""
    if not name:
        return
    # Measure text widths once with cv2.getTextSize
    name_str = name.upper()
    sub_str = sub or ""
    (nw, _), _ = cv2.getTextSize(name_str, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
    (sw, _), _ = cv2.getTextSize(sub_str, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
    w = max(nw, sw) + 28
    h = 40
    tx, ty = int(x) + 32, int(y) - 22
    # Card background
    overlay = img.copy()
    rounded_rect(overlay, (tx, ty), (tx + w, ty + h),
                 (16, 10, 8), radius=6, thickness=-1)
    cv2.addWeighted(overlay, 0.94, img, 0.06, 0, img)
    cv2.rectangle(img, (tx, ty), (tx + w, ty + h), color, 1, cv2.LINE_AA)
    # Pointer notch on the left edge
    mid_y = ty + h // 2
    notch = np.array([[tx, mid_y - 4], [tx - 6, mid_y], [tx, mid_y + 4]],
                     dtype=np.int32)
    cv2.fillPoly(img, [notch], (16, 10, 8))
    cv2.polylines(img, [notch], False, color, 1, cv2.LINE_AA)
    # Text
    text(img, name_str, (tx + 12, ty + 16), 0.42, color, 1)
    text(img, sub_str, (tx + 12, ty + 32), 0.40, (140, 140, 140), 1)


# Floating +/- delta badges on dispatch. Each badge rises ~40 px and fades
# out over 0.9 s above whichever cluster received or lost files. Resolver
# is mode-specific (Files mode has zone rects, Orbit has projected 3D
# centers) -- callers register a resolver each frame via render_delta_badges.
_DELTA_BADGES = []   # {cluster_name, delta, start_t}


def push_delta_badge(cluster_name, delta):
    if not cluster_name or not delta:
        return
    _DELTA_BADGES.append({
        "cluster": str(cluster_name),
        "delta": int(delta),
        "start": time.time(),
    })


def render_delta_badges(img, resolve_center):
    """resolve_center(cluster_name) -> (x, y) or None."""
    if not _DELTA_BADGES:
        return
    now = time.time()
    keep = []
    for b in _DELTA_BADGES:
        t = (now - b["start"]) / 0.9
        if t >= 1.0:
            continue
        keep.append(b)
        pos = resolve_center(b["cluster"])
        if pos is None:
            continue
        x, y = pos
        a = 1.0 - t * t
        dy = -int(40 * (1.0 - (1.0 - t) ** 2))
        label = ("+" if b["delta"] > 0 else "") + str(b["delta"])
        # Green for positive deltas, red for negative -- match web Iter 44.
        col = (124, 255, 160) if b["delta"] > 0 else (138, 124, 255)
        tinted = tuple(int(c * a) for c in col)
        sz, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.75, 2)
        tx = int(x - sz[0] / 2)
        ty = int(y - 28 + dy)
        cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_DUPLEX,
                    0.75, tinted, 2, cv2.LINE_AA)
    _DELTA_BADGES[:] = keep


# Live FPS sparkline. 60-sample ring buffer of the smoothed self.fps from
# App.run(); renders an 96x22 chart in the top HUD strip alongside the
# session stats pill. Color-coded by health (green > 50, yellow > 30, red).
_FPS_RING = [0.0] * 60
_FPS_IDX = 0


def fps_push(v):
    global _FPS_IDX
    _FPS_RING[_FPS_IDX] = float(v)
    _FPS_IDX = (_FPS_IDX + 1) % len(_FPS_RING)


def _fps_color(v):
    # BGR
    if v >= 50: return (124, 255, 160)
    if v >= 30: return (124, 208, 255)
    return (138, 124, 255)


def render_fps_chart(img):
    # Same row as the stats pill (y=102). Sits right after it (stats is ~225 wide).
    x, y, w, h = 240, 102, 96, 22
    overlay = img.copy()
    rounded_rect(overlay, (x, y), (x + w, y + h),
                 (0, 0, 0), radius=5, thickness=-1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h), (124, 214, 255), 1, cv2.LINE_AA)
    latest = _FPS_RING[(_FPS_IDX - 1) % len(_FPS_RING)]
    col = _fps_color(latest)
    text(img, "FPS", (x + 8, y + 16), 0.40, col, 1, shadow=False)
    text(img, f"{latest:>2.0f}", (x + 30, y + 16), 0.40,
         (220, 220, 220), 1, shadow=False)
    sx, sy, sw, sh = x + 50, y + 4, w - 56, h - 8
    peak = 60.0
    pts = []
    for i in range(len(_FPS_RING)):
        j = (_FPS_IDX + i) % len(_FPS_RING)
        v = max(0.0, min(peak, _FPS_RING[j]))
        px = int(sx + (i / (len(_FPS_RING) - 1)) * sw)
        py = int(sy + sh - (v / peak) * sh)
        pts.append((px, py))
    if len(pts) > 1:
        pts_arr = np.array(pts, dtype=np.int32)
        cv2.polylines(img, [pts_arr], False, col, 1, cv2.LINE_AA)


# Session stats: live counters of dispatches/trashes/undos since launch.
# Tucked under the top HUD bar as an ambient situational-awareness display.
# Mirrors the web Iter 36 panel.
_STATS = {"moves": 0, "trash": 0, "undos": 0, "paint": 0,
          "start_t": time.time()}


# Idle "standing by" hint. After 8s with no hand detected, a faint centered
# message pulses in to confirm the system is alive and waiting. Mirrors the
# web Iter 60 hint; coexists with the cv2 idle camera spin (Iter 40).
_IDLE_HINT = {"last_hands_t": 0.0, "IDLE_SEC": 8.0}


def idle_hint_mark():
    _IDLE_HINT["last_hands_t"] = time.time()


_IDLE_MODE_CUE = {
    "FILES":  "pinch a file -> drop on a target zone",
    "ORBIT":  "palm to pan, both palms to zoom, point + dwell to drill in",
    "GRAPH":  "point + dwell on an algorithm, pinch a node to move",
    "PAINT":  "index to draw, fist to undo, palm to clear",
}

def render_idle_hint(img, mode_name=None):
    if not _IDLE_HINT["last_hands_t"]:
        # Never seen a hand yet; treat boot time as the reference so the
        # hint doesn't pop instantly on cold start.
        _IDLE_HINT["last_hands_t"] = time.time()
        return
    idle = time.time() - _IDLE_HINT["last_hands_t"]
    if idle < _IDLE_HINT["IDLE_SEC"]:
        return
    fade_in = max(0.0, min(1.0, (idle - _IDLE_HINT["IDLE_SEC"]) / 0.8))
    breath = 0.7 + 0.3 * math.sin(time.time() * 5.7)
    a = fade_in * breath * 0.7
    if a < 0.05:
        return
    # Centered headline + subtitle. Tinted by alpha (no native alpha in cv2).
    main = "AIR/CTL  *  STANDING BY"
    sub = "raise a hand or press a key to wake"
    main_col = tuple(int(c * a) for c in (255, 214, 124))
    sub_col = tuple(int(c * a * 0.85) for c in (220, 220, 220))
    # Use cv2.getTextSize to center.
    sz, _ = cv2.getTextSize(main, cv2.FONT_HERSHEY_DUPLEX, 0.92, 2)
    cv2.putText(img, main,
                (W // 2 - sz[0] // 2, H // 2 - 8),
                cv2.FONT_HERSHEY_DUPLEX, 0.92, main_col, 2, cv2.LINE_AA)
    sz2, _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
    cv2.putText(img, sub,
                (W // 2 - sz2[0] // 2, H // 2 + 22),
                cv2.FONT_HERSHEY_DUPLEX, 0.42, sub_col, 1, cv2.LINE_AA)
    # Mode-specific cue (Iter 104) so the user remembers what gestures
    # the current mode listens for after standing idle.
    cue = _IDLE_MODE_CUE.get(mode_name) if mode_name else None
    if cue:
        cue_text = f"[{mode_name}]  {cue}"
        cue_col = tuple(int(c * a * 0.72) for c in (180, 220, 255))
        sz3, _ = cv2.getTextSize(cue_text, cv2.FONT_HERSHEY_DUPLEX, 0.38, 1)
        cv2.putText(img, cue_text,
                    (W // 2 - sz3[0] // 2, H // 2 + 52),
                    cv2.FONT_HERSHEY_DUPLEX, 0.38, cue_col, 1, cv2.LINE_AA)


# Boot sweep: ~1.1s one-shot intro overlay that plays at app launch.
# Black fade-out + centered "AIR/CTL ONLINE" text pulse. Pure intro chrome;
# after the duration the renderer becomes a no-op.
_BOOT = {"start_t": None, "dur1": 0.6, "dur2": 0.52, "mode": None}


def boot_begin(mode_name=None):
    _BOOT["start_t"] = time.time()
    _BOOT["mode"] = mode_name


def render_boot(img):
    st = _BOOT["start_t"]
    if st is None:
        return
    elapsed = time.time() - st
    if elapsed >= _BOOT["dur1"] + _BOOT["dur2"]:
        _BOOT["start_t"] = None
        return
    # Phase 1: black overlay fading out.
    if elapsed < _BOOT["dur1"]:
        t = elapsed / _BOOT["dur1"]
        a = 0.92 * (1 - t * t)
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (W, H), (0, 0, 0), -1)
        cv2.addWeighted(overlay, a, img, 1 - a, 0, img)
    # Phase 2: text pulses in/out (starts ~150ms after phase 1 begins).
    t_start = max(0.0, elapsed - 0.15)
    if 0 < t_start < _BOOT["dur2"]:
        t = t_start / _BOOT["dur2"]
        a = (t * 2) if t < 0.5 else ((1 - t) * 2)
        a = max(0.0, min(1.0, a))
        # Color tinted by alpha (cv2.putText has no alpha; we tint the value).
        col = (255, 214, 124)
        col = tuple(int(c * a) for c in col)
        # Centered "AIR/CTL ONLINE" with a soft drop-shadow.
        scale = 0.94 + 0.16 * (1 - (1 - t) ** 2)
        main = "AIR/CTL  ONLINE"
        sz, _ = cv2.getTextSize(main, cv2.FONT_HERSHEY_DUPLEX, 1.0 * scale, 2)
        x = W // 2 - sz[0] // 2
        y = H // 2 + 8
        cv2.putText(img, main, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                    1.0 * scale, col, 2, cv2.LINE_AA)
        sub = "vision: mediapipe  gpu"
        sz2, _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
        cv2.putText(img, sub,
                    (W // 2 - sz2[0] // 2, y + 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.42,
                    tuple(int(c * a * 0.85) for c in (220, 220, 220)),
                    1, cv2.LINE_AA)
        # Iter 113: third line confirms the restored mode so the user can
        # see at a glance which mode they'll land in (matters when the
        # persisted mode_i isn't the default).
        mode = _BOOT.get("mode")
        if mode:
            tag = f"starting  ·  {mode}"
            sz3, _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
            cv2.putText(img, tag,
                        (W // 2 - sz3[0] // 2, y + 56),
                        cv2.FONT_HERSHEY_DUPLEX, 0.42,
                        tuple(int(c * a * 0.65) for c in (124, 214, 255)),
                        1, cv2.LINE_AA)
        # Iter 117: gentle "? for help" reminder for returning users.
        hint = "?  for help"
        sz4, _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_DUPLEX, 0.36, 1)
        cv2.putText(img, hint,
                    (W // 2 - sz4[0] // 2, y + 82),
                    cv2.FONT_HERSHEY_DUPLEX, 0.36,
                    tuple(int(c * a * 0.55) for c in (200, 200, 200)),
                    1, cv2.LINE_AA)


# Mode-transition wipe: a brief diagonal sweep across the canvas whenever
# the active mode index changes. Pure ambient polish so the mode change
# feels like a system transition. Mirrors web Iter 37.
_MODE_WIPE = {"start_t": 0.0, "dur": 0.36, "active": False}


def fire_mode_wipe():
    _MODE_WIPE["start_t"] = time.time()
    _MODE_WIPE["active"] = True


def render_mode_wipe(img):
    if not _MODE_WIPE["active"]:
        return
    t = (time.time() - _MODE_WIPE["start_t"]) / _MODE_WIPE["dur"]
    if t >= 1.0:
        _MODE_WIPE["active"] = False
        return
    band_w = 220
    reach = W + band_w * 2
    cx = -band_w + reach * t
    # Build the band as a per-row gradient strip rotated and stamped.
    # Cheaper approach: construct a horizontal-aligned band onto a black
    # overlay, then rotate the overlay once with cv2.warpAffine.
    overlay = np.zeros_like(img)
    x0 = int(cx - band_w / 2)
    # Body gradient
    for i in range(band_w):
        f = i / band_w
        a = max(0.0, 1.0 - abs(f - 0.5) * 2)        # peaks at center
        col = (255, 214, 124)  # accent in BGR
        overlay[:, max(0, min(W - 1, x0 + i))] = tuple(int(c * 0.18 * a) for c in col)
    # Leading bright edge: a thin column at x0+band_w-2
    lx = max(0, min(W - 1, x0 + band_w - 2))
    overlay[:, lx:lx + 2] = (255, 214, 124)
    # Rotate around the screen center by -28 degrees and blend additively.
    M = cv2.getRotationMatrix2D((W // 2, H // 2), 28, 1.0)
    rotated = cv2.warpAffine(overlay, M, (W, H),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0)
    cv2.add(img, rotated, dst=img)


def stats_bump(kind, n=1):
    if kind in ("move", "trash", "undos"):
        # Normalise common typo so callers can use either form.
        key = "moves" if kind == "move" else kind
        _STATS[key] = _STATS.get(key, 0) + n
    elif kind == "undo":
        _STATS["undos"] = _STATS.get("undos", 0) + n
    elif kind == "paint":
        # Iter 348: PT cell — counts new strokes drawn this session.
        _STATS["paint"] = _STATS.get("paint", 0) + n


def render_stats(img):
    # Sits just below the top tactical bracket, inside the inner frame.
    elapsed = int(time.time() - _STATS["start_t"])
    # Iter 434: roll over to 'Hh MMm' past the 1-hour mark instead of
    # letting 'MMM:SS' bloat the pill (a 4-hour session previously
    # read as '240:13' which doesn't parse at a glance).
    if elapsed < 3600:
        uptime = f"{elapsed // 60:02d}:{elapsed % 60:02d}"
    else:
        _hh = elapsed // 3600
        _mm = (elapsed % 3600) // 60
        uptime = f"{_hh}h{_mm:02d}m"
    # Iter 134: stitch the Z (pending undo depth) cell next to UN (undo
    # count) so the two undo-related cells read as a pair; UP stays last
    # so the right-edge of the pill is always uptime.
    # Iter 435: thousand-separator on large counts so "1,234 moves"
    # reads at a glance instead of "1234". A power-user session can
    # easily push MV past 1000 in a single sort+trash+undo cycle.
    cells = [
        ("MV", f"{_STATS['moves']:,}",  (124, 255, 160)),  # accent green-ish BGR
        ("TR", f"{_STATS['trash']:,}",  (138, 124, 255)),
        ("UN", f"{_STATS['undos']:,}",  (124, 208, 255)),
    ]
    depth = len(_UNDO_STACK)
    if depth > 0:
        cells.append(("Z", f"{depth:,}", (160, 255, 124)))
    # Iter 348: PT (paint stroke count) — only shown when the user
    # has actually drawn something this session so the pill stays
    # compact for non-paint workflows.
    paint_n = _STATS.get("paint", 0)
    if paint_n > 0:
        cells.append(("PT", f"{paint_n:,}", (250, 200, 90)))
    cells.append(("UP", uptime, (255, 214, 124)))
    # Lay out left-to-right with a single rounded pill behind.
    x0, y0 = 32, 102
    pad_x, pad_y = 10, 4
    h = 22
    total_w = 6
    parts = []
    for (k, v, col) in cells:
        s1 = f"{k} "
        s2 = v
        (w1, _), _ = cv2.getTextSize(s1, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
        (w2, _), _ = cv2.getTextSize(s2, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
        cell_w = w1 + w2 + 12
        parts.append((s1, s2, col, cell_w))
        total_w += cell_w
    overlay = img.copy()
    rounded_rect(overlay, (x0, y0), (x0 + total_w + pad_x, y0 + h),
                 (0, 0, 0), radius=5, thickness=-1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    cv2.rectangle(img, (x0, y0),
                  (x0 + total_w + pad_x, y0 + h),
                  (124, 214, 255), 1, cv2.LINE_AA)
    cx = x0 + pad_x
    for (s1, s2, col, cell_w) in parts:
        text(img, s1, (cx, y0 + 16), 0.40, col, 1, shadow=False)
        (w1, _), _ = cv2.getTextSize(s1, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
        text(img, s2, (cx + w1, y0 + 16), 0.40, (220, 220, 220), 1, shadow=False)
        cx += cell_w


def push_pulse(from_name, to_name, color):
    if not from_name or not to_name or from_name == to_name:
        return
    _PULSES.append({
        "from": str(from_name),
        "to":   str(to_name),
        "color": tuple(int(c) for c in color),
        "start": time.time(),
    })
    del _PULSES[:max(0, len(_PULSES) - _PULSE_CAP)]


def _pulse_age01(from_name, to_name):
    """Best 0..1 age of any live pulse on the given pair (undirected),
    or -1 if no live pulse. Used to brighten the connection line during
    activity."""
    now = time.time()
    best = -1.0
    for p in _PULSES:
        if (p["from"] == from_name and p["to"] == to_name) or \
           (p["from"] == to_name   and p["to"] == from_name):
            t = (now - p["start"]) / _PULSE_LIFE
            if t > 1.0:
                continue
            if best < 0 or t < best:
                best = t
    return best


def prune_pulses():
    now = time.time()
    _PULSES[:] = [p for p in _PULSES if (now - p["start"]) < _PULSE_LIFE]


def push_shockwave(pos, color, r0=6, r1=90, life=0.52, width=3):
    if pos is None:
        return
    _SHOCKWAVES.append({
        "x": float(pos[0]), "y": float(pos[1]),
        "r0": float(r0), "r1": float(r1),
        "life": float(life), "age": 0.0,
        "color": tuple(int(c) for c in color),
        "w": int(width),
    })


def update_draw_shockwaves(img, dt):
    keep = []
    for s in _SHOCKWAVES:
        s["age"] += dt
        if s["age"] >= s["life"]:
            continue
        t = s["age"] / s["life"]
        # Ease-out cubic: r ramps fast then settles.
        r = s["r0"] + (s["r1"] - s["r0"]) * (1.0 - (1.0 - t) ** 3)
        alpha = max(0.0, 1.0 - t)
        # OpenCV doesn't take per-stroke alpha, so blend an overlay copy.
        overlay = img.copy()
        col = tuple(int(c) for c in s["color"])
        cv2.circle(overlay, (int(s["x"]), int(s["y"])),
                   max(1, int(r)), col,
                   max(1, int(s["w"] * (1.0 - 0.4 * t))),
                   cv2.LINE_AA)
        # Inner faint rim for depth
        cv2.circle(overlay, (int(s["x"]), int(s["y"])),
                   max(1, int(r * 0.72)), col, 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha * 0.85, img, 1 - alpha * 0.85, 0, img)
        keep.append(s)
    _SHOCKWAVES[:] = keep

# Undo stack: only reversible MOVE ops are pushed. send2trash sends to the OS
# Recycle Bin and reliable restore-from-Recycle-Bin needs Win32-specific code
# (SHFileOperation), so trash dispatches are intentionally not undoable here.
# Cap at 20 entries; each entry is the list of (new_path, original_path) pairs
# from a single dispatch (so a multi-file move undoes atomically as one Z).
_UNDO_STACK = []
_UNDO_CAP = 20
_UNDO_TOAST = {"msg": "", "ts": 0.0}   # transient feedback from Z key
_UNDO_TOAST_TTL = 1.6
# Iter 286: blue restore-from-undo halo registry. Keyed by
# (cluster_name, filename) so a restore back into source AND a restore
# into a target cluster both light up. FilesMode source-card render
# checks the registry each frame and paints a fading blue ring on
# matching rows. Distinct from the green recv-flash so the user can
# tell "this came from undo" apart from "this arrived from a peer."
# Parity with web Iter 285.
_UNDO_FLASHES = {}   # (cluster_name, filename) -> epoch_seconds
_UNDO_FLASH_LIFE_SEC = 2.2

def _flash_undo_row(cluster_name, name):
    if cluster_name and name:
        _UNDO_FLASHES[(cluster_name, name)] = time.time()


def push_undo(pairs):
    """pairs: iterable of (new_path: Path, original_path: Path)."""
    plist = [(p1, p2) for (p1, p2) in pairs if p1 is not None and p2 is not None]
    if not plist:
        return
    _UNDO_STACK.append(plist)
    del _UNDO_STACK[:max(0, len(_UNDO_STACK) - _UNDO_CAP)]


def _set_undo_toast(msg):
    # Iter 320: dedup. If the same message arrives while the previous
    # one is still in its TTL window, bump a count and reset the
    # timestamp so the user sees a rolling 'sound: off (x5)' instead
    # of identical text silently re-appearing five times. Parity w/
    # web Iter 319.
    now = time.time()
    cur_msg = _UNDO_TOAST.get("msg")
    cur_ts = _UNDO_TOAST.get("ts", 0.0)
    if cur_msg == msg and (now - cur_ts) < _UNDO_TOAST_TTL:
        _UNDO_TOAST["count"] = _UNDO_TOAST.get("count", 1) + 1
    else:
        _UNDO_TOAST["count"] = 1
    _UNDO_TOAST["msg"] = msg
    _UNDO_TOAST["ts"] = now


def render_undo_toast(img):
    msg = _UNDO_TOAST.get("msg")
    if not msg:
        return
    age = time.time() - _UNDO_TOAST["ts"]
    if age > _UNDO_TOAST_TTL:
        return
    alpha = max(0.0, 1.0 - age / _UNDO_TOAST_TTL)
    # Iter 320: append (xN) suffix when the same toast collapsed N+1
    # times (matches web's '(×N)' format; cv2's FONT_HERSHEY_DUPLEX
    # may not render the multiplication sign reliably, so use 'x').
    count = _UNDO_TOAST.get("count", 1) or 1
    if count > 1:
        msg = msg + f"  (x{count})"
    # Centered just below the top HUD strip
    cx, cy = W // 2, 110
    sz, _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
    pad_x, pad_y = 14, 8
    bw = sz[0] + 2 * pad_x
    bh = sz[1] + 2 * pad_y
    overlay = img.copy()
    rounded_rect(overlay, (cx - bw // 2, cy - bh // 2),
                 (cx + bw // 2, cy + bh // 2),
                 (16, 12, 8), radius=8, thickness=-1)
    cv2.addWeighted(overlay, 0.82 * alpha, img, 1 - 0.82 * alpha, 0, img)
    fg = tuple(int(c * alpha) for c in (220, 220, 220))
    text_center(img, msg, (cx, cy + 2), 0.55, fg, 1, shadow=False)


def undo_last_move():
    """Pop the last move and reverse it on disk. Returns a status string."""
    if not _UNDO_STACK:
        return "nothing to undo"
    pairs = _UNDO_STACK.pop()
    restored = 0
    last_err = None
    from_names = set()
    to_names = set()
    # Iter 411: pre-sum the size of each new_p BEFORE moving so the
    # toast can report bytes restored too — matches the rest of the
    # destructive/move-action byte-context arc (401, 402, 405, 406,
    # 410). new_p must be statted now since shutil.move invalidates
    # the source path immediately after.
    restored_bytes = 0
    for new_p, _orig_p in pairs:
        try:
            if new_p.exists():
                restored_bytes += new_p.stat().st_size
        except OSError:
            pass
    for new_p, orig_p in pairs:
        try:
            if not new_p.exists():
                continue
            orig_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(new_p), str(orig_p))
            from_names.add(new_p.parent.name)
            to_names.add(orig_p.parent.name)
            restored += 1
            # Iter 286: flash the row that just came back so the user
            # sees WHICH file was restored — distinct from the green
            # recv-flash (Iter 249) since "restored from undo" reads
            # differently from "arrived from a peer." Parity w/ web
            # Iter 285.
            _flash_undo_row(orig_p.parent.name, orig_p.name)
        except OSError as e:
            last_err = str(e)
    if restored:
        # Log the reversed direction in the activity feed.
        files = [op.name for (_n, op) in pairs[:restored]]
        _fname = next(iter(from_names), "?")
        _tname = next(iter(to_names), "?")
        push_activity(_fname, _tname, files, "move")
        stats_bump("undo")
        SFX.undo()
        # Iter 396: include direction so the toast reads "undo:
        # restored 3 (archive -> source)" instead of just count.
        # Tells the user WHICH move was reversed at a glance.
        # Iter 411: also report bytes restored when known.
        # Iter 468: append "+N queued" when the undo stack still has
        # operations after this pop so the user can plan a bulk
        # Shift+Z bail-out without scanning the Stats Z cell. Stays
        # silent when this was the last undo (no clutter).
        _bsz = (f", {_format_bytes(restored_bytes)}"
                if restored_bytes > 0 else "")
        _qd = (f"  · +{len(_UNDO_STACK)} queued"
               if _UNDO_STACK else "")
        return (f"undo: restored {restored}{_bsz} "
                f"({_fname} -> {_tname}){_qd}")
    return f"undo failed: {last_err or 'no files left'}"


def push_activity(from_name, to_name, files, kind="move"):
    """files: iterable of file names (or one). kind: 'move' | 'trash'."""
    flist = list(files) if not isinstance(files, str) else [files]
    if not flist:
        return
    entry = {
        "from": str(from_name),
        "to": str(to_name),
        "files": [str(f) for f in flist],
        "kind": kind,
        "ts": time.time(),
    }
    _ACTIVITY.insert(0, entry)
    del _ACTIVITY[_ACTIVITY_CAP:]
    # Iter 230: persistent JSONL audit log alongside _PREFS. Every
    # push_activity also gets appended to <workspace>/.activity.log
    # so the user can `tail -f` from another terminal or grep the
    # history across sessions. Best-effort: a write failure (full disk,
    # readonly mount, permission denied) silently drops the entry from
    # the persistent log rather than breaking the in-memory feed.
    try:
        log_path = FILES_WORKSPACE / ".activity.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def render_activity(img):
    if not _ACTIVITY:
        return
    now = time.time()
    # Drop stale entries up front so the panel doesn't waste rows.
    live = [a for a in _ACTIVITY if (now - a["ts"]) < _ACTIVITY_TTL]
    if not live:
        return
    width = 280
    row_h = 22
    gap = 4
    x2 = W - 24
    y0 = 78
    for i, a in enumerate(live):
        age = (now - a["ts"]) / _ACTIVITY_TTL
        alpha = max(0.18, 1.0 - age * age)
        y = y0 + i * (row_h + gap)
        is_trash = (a["kind"] == "trash")
        # Background pill
        bg = (16, 12, 40) if is_trash else (18, 12, 8)
        overlay = img.copy()
        rounded_rect(overlay, (x2 - width, y), (x2, y + row_h),
                     bg, radius=5, thickness=-1)
        cv2.addWeighted(overlay, 0.78 * alpha, img, 1 - 0.78 * alpha, 0, img)
        # Thin rim — Iter 362: tint with the destination cluster
        # color so the activity row reads as "this went to archive"
        # vs "this went to keep" at a glance (previously a generic
        # gray for all non-trash). Trash stays red, unknown dests
        # fall back to the original muted gray.
        if is_trash:
            rim_full = (138, 124, 255)
        else:
            rim_full = None
            for _zn, _zc, _zk in FILES_TARGETS_DEF:
                if _zn == a.get("to"):
                    rim_full = _zc
                    break
            if rim_full is None:
                for _uc in _USER_CLUSTERS:
                    if _uc["name"] == a.get("to"):
                        rim_full = _uc["color"]
                        break
            if rim_full is None:
                rim_full = (90, 90, 90)
        rim = tuple(int(c * alpha) for c in rim_full)
        cv2.rectangle(img, (x2 - width, y), (x2, y + row_h), rim, 1)
        # Left: file label (truncated)
        flabel = (f"{len(a['files'])} files" if len(a['files']) > 1
                  else a['files'][0])
        # Iter 503: ellipsis on truncation (matches web Iter 379 + the
        # Preview header sweep Iter 498). Previously a hard ".." which
        # was inconsistent with the rest of the truncation polish.
        if len(flabel) > 22:
            flabel = flabel[:21] + "…"
        fg = (170, 150, 255) if is_trash else (220, 220, 220)
        fg = tuple(int(c * alpha) for c in fg)
        text(img, flabel, (x2 - width + 10, y + 16), 0.40, fg, 1, shadow=False)
        # Right: "src -> dst   12s". Iter 364: include source cluster
        # so the user can read "archive -> trash" vs "source -> trash"
        # at a glance. Previously the row only showed the destination,
        # which lost context for cross-cluster cleanup operations.
        # Truncate long cluster names so the segment doesn't crowd
        # the filename label on the left.
        _from = a.get('from', '?')
        if len(_from) > 9:
            _from = _from[:8] + '~'
        arrow = (f"{_from} -> trash" if is_trash
                 else f"{_from} -> {a['to']}")
        age_s = f"{int(now - a['ts'])}s"
        right_label = f"{arrow}   {age_s}"
        # Manually right-align by measuring with cv2 (no PIL needed here).
        sz, _ = cv2.getTextSize(right_label, cv2.FONT_HERSHEY_DUPLEX, 0.38, 1)
        rx = x2 - 10 - sz[0]
        text(img, right_label, (rx, y + 16), 0.38,
             tuple(int(c * alpha) for c in (150, 150, 150)), 1, shadow=False)


# ============================================================
# Files mode
# ============================================================
EXT_COLORS = {
    ".txt": (180, 180, 180), ".md": (200, 200, 220),
    ".jpg": (90, 200, 240), ".png": (90, 200, 240),
    ".pdf": (90, 90, 230),
    ".py": (90, 200, 130),
    ".mp3": (220, 150, 100), ".wav": (220, 150, 100),
    ".mp4": (210, 110, 200), ".mov": (210, 110, 200),
}


def file_size_str(p):
    try:
        n = p.stat().st_size
        for unit in ("B", "KB", "MB", "GB"):
            if n < 1024:
                return f"{n:.0f} {unit}"
            n /= 1024
        return f"{n:.0f} TB"
    except OSError:
        return "?"


def _format_bytes(n):
    """Return a compact byte string. Used for cluster subtitles so they read
    "12.3 MB / 8 files" instead of just the file count."""
    if n is None:
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


_CLUSTER_BYTES_CACHE = {}


def cluster_total_bytes(files):
    """Sum st_size across a list of Path objects, ignoring read errors.
    Returns None if no files contributed. Cached by (path-tuple, name-tuple)
    so we don't stat the whole list every frame -- only when files change."""
    if not files:
        return None
    # Use the tuple of file names as a cheap signature. If a single file is
    # renamed or added/removed, the cache invalidates correctly.
    key = tuple(p.name for p in files)
    cached = _CLUSTER_BYTES_CACHE.get(key)
    if cached is not None:
        return cached
    total = 0
    hits = 0
    for p in files:
        try:
            total += p.stat().st_size
            hits += 1
        except OSError:
            pass
    result = total if hits > 0 else None
    _CLUSTER_BYTES_CACHE[key] = result
    if len(_CLUSTER_BYTES_CACHE) > 64:
        # Cheap eviction: drop the oldest entry.
        _CLUSTER_BYTES_CACHE.pop(next(iter(_CLUSTER_BYTES_CACHE)))
    return result


_CLUSTER_MTIME_CACHE = {}


def cluster_latest_mtime(files):
    """Max st_mtime across a list of Path objects (cached on the same
    file-name-tuple signature as cluster_total_bytes). Returns None if
    no file mtime is available."""
    if not files:
        return None
    key = tuple(p.name for p in files)
    cached = _CLUSTER_MTIME_CACHE.get(key)
    if cached is not None:
        return cached
    best = 0.0
    for p in files:
        try:
            m = p.stat().st_mtime
            if m > best:
                best = m
        except OSError:
            pass
    result = best if best > 0 else None
    _CLUSTER_MTIME_CACHE[key] = result
    if len(_CLUSTER_MTIME_CACHE) > 64:
        _CLUSTER_MTIME_CACHE.pop(next(iter(_CLUSTER_MTIME_CACHE)))
    return result


def _format_age(t):
    """Compact "N{s,m,h,d}" relative to now."""
    if t is None:
        return ""
    sec = max(0.0, time.time() - t)
    if sec < 5:    return "now"
    if sec < 60:   return f"{int(sec)}s"
    if sec < 3600: return f"{int(sec / 60)}m"
    if sec < 86400: return f"{int(sec / 3600)}h"
    return f"{int(sec / 86400)}d"


# Iter 277: cluster file-count subtitle bounce (parity w/ web Iter 276).
# Each render site calls _cluster_bounce_scale(key, current_n); the
# helper detects deltas vs the previously-seen count keyed by `key`
# (cluster name) and returns a scale factor that decays back to 1.0
# over BOUNCE_LIFE_SEC. Callers multiply their text font_scale by the
# returned factor so subtitles spring visibly when files land or
# leave. Global state lives in this dict so both FilesMode + OrbitMode
# share the same bounce timeline per cluster.
_CLUSTER_BOUNCE = {}    # key -> {"last_n", "at"}
_CLUSTER_BOUNCE_LIFE_SEC = 0.38

def _cluster_bounce_scale(key, n):
    e = _CLUSTER_BOUNCE.get(key)
    if e is None:
        _CLUSTER_BOUNCE[key] = {"last_n": n, "at": 0.0}
        return 1.0
    if n != e["last_n"]:
        e["last_n"] = n
        e["at"] = time.time()
    if e["at"] == 0.0:
        return 1.0
    age = time.time() - e["at"]
    if age >= _CLUSTER_BOUNCE_LIFE_SEC:
        e["at"] = 0.0
        return 1.0
    t = age / _CLUSTER_BOUNCE_LIFE_SEC
    # Half-sine envelope: 1.0 -> 1.35 -> 1.0 over the window.
    return 1.0 + 0.35 * math.sin(math.pi * t)


def cluster_count_subtitle(files):
    """Subtitle string for a cluster: "12.3 MB · 8 files · 3m" when bytes
    and mtime are available, falling back gracefully."""
    n = len(files or ())
    # Iter 398: a 0-file cluster reads more cleanly as "(empty)" than
    # the literal "0 files" — bytes/mtime/dup/verified columns all
    # collapse to nothing in this case anyway.
    if n == 0:
        return "(empty)"
    base = f"{n} file" + ("" if n == 1 else "s")
    tot = cluster_total_bytes(files)
    mt  = cluster_latest_mtime(files)
    s = base
    if tot is not None:
        s = f"{_format_bytes(tot)}  *  {s}"
    if mt is not None:
        s = f"{s}  *  {_format_age(mt)}"
    # Iter 342: append cross-cluster dup count when any file in this
    # cluster has a byte-equal twin elsewhere on the workspace. Cheap
    # — _dup_sha_set_lazy() is throttled to 0.5s and the per-file
    # lookup is O(1) against _LAN_SHARE.file_shas. Surfaces dup state
    # at zone aggregate level so the user sees "12 files * 3 dup"
    # without drilling per-row.
    try:
        dups = _dup_sha_set_lazy()
        if dups and files:
            dn = sum(1 for p in files
                     if _LAN_SHARE.file_shas.get(p.name) in dups)
            if dn:
                s = f"{s}  *  {dn} dup"
    except Exception:
        pass
    # Iter 346: append verified-arrival count — files whose bytes
    # matched the sender's X-Content-SHA256 on the way in via LAN
    # POST (Iter 284). Tells the user how much of a cluster came
    # over the air with end-to-end integrity, vs. dropped from the
    # OS / hand-typed. O(files_in_cluster) against a small set.
    try:
        verified = _LAN_SHARE.verified_names
        if verified and files:
            vn = sum(1 for p in files if p.name in verified)
            if vn:
                s = f"{s}  *  {vn} verified"
    except Exception:
        pass
    return s


# Iter 181: live file content peek (parity w/ web Iter 171 Preview module).
# Press V with a fingertip / cursor hovering a source or chip card and a
# centered modal pops up with the head of the file (text) or a decoded
# thumbnail (image). Esc / V again closes. Keeps the renderer trivial —
# all heavy IO happens once in open(), the per-frame render is pure draw.
# Iter 201: extensions auto-locked on every FilesMode.refresh(). Files
# carrying secrets / credentials / private keys should not be flung
# across the canvas by a noisy fingertip; the lock layer makes the
# accidental dispatch impossible without an explicit Y press to unlock.
SENSITIVE_EXTENSIONS = {
    ".env", ".key", ".pem", ".pfx", ".p12", ".crt", ".cer",
    ".secret", ".asc", ".keystore", ".jks",
}


_PREVIEW_TEXT_EXT = {
    ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".yaml",
    ".yml", ".csv", ".html", ".css", ".log", ".xml", ".sh", ".bat", ".ini",
    ".toml", ".rs", ".go", ".java", ".c", ".cpp", ".h", ".hpp", ".rb",
    ".php"
}
_PREVIEW_IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class _Preview:
    SHA_MAX_BYTES = 8 * 1024 * 1024

    def __init__(self):
        self.visible = False
        self.file_path = None         # pathlib.Path
        self.cluster_name = None      # "source" / "archive" / "keep" / ...
        self.kind = None              # "text" | "image" | "binary" | "error"
        self.content = None           # str (text) or np.ndarray BGR (image)
        self.size = 0
        self.mtime = 0.0
        self.error = None
        # Iter 279: SHA-256 first-12-hex fingerprint (parity w/ web
        # Iter 278). Computed synchronously when the user opens the
        # peek modal; files past SHA_MAX_BYTES skip the hash to keep
        # the render thread snappy. Renders into the header sub line.
        self.sha = None
        # Iter 295: name of a source file whose sha matches this peek
        # — pulled from _LAN_SHARE.file_shas once self.sha is known.
        # Renders into the header sub so a user who sees the "=" dup
        # glyph on a card (Iter 293) can peek and identify the
        # sibling. Parity w/ web Iter 294.
        self.dup_of = None
        # Iter 329: total count of OTHER files (any cluster, basename-
        # keyed) whose sha matches. Header surfaces "(+N more)" when
        # the equivalence class has > 1 sibling. Parity w/ web 328.
        self.dup_count = 0

    def close(self):
        self.visible = False
        self.file_path = None
        self.cluster_name = None
        self.kind = None
        self.content = None
        self.size = 0
        self.mtime = 0.0
        self.error = None
        self.sha = None
        self.dup_of = None
        self.dup_count = 0

    def open(self, path, cluster_name):
        # Same file already showing -> toggle off (parity w/ web Preview.open).
        if self.visible and self.file_path == path:
            self.close()
            return
        self.close()
        self.visible = True
        self.file_path = path
        self.cluster_name = cluster_name
        try:
            st = path.stat()
            self.size = st.st_size
            self.mtime = st.st_mtime
        except OSError as e:
            self.kind = "error"
            self.error = f"stat failed: {e}"
            return
        # Iter 279: compute SHA-256 first-12-hex synchronously. For
        # files past SHA_MAX_BYTES skip — multi-MB hashing on the
        # render thread would visibly hitch the camera feed.
        full_sha = None
        if self.size and self.size <= self.SHA_MAX_BYTES:
            try:
                h = hashlib.sha256()
                with open(path, "rb") as f_h:
                    for chunk in iter(lambda: f_h.read(64 * 1024), b""):
                        h.update(chunk)
                full_sha = h.hexdigest()
                self.sha = full_sha[:12]
            except OSError:
                self.sha = None
        # Iter 295: resolve a dup-of sibling. Walk the LAN-share sha
        # cache for any other filename with matching full hex; the
        # cache covers /upload arrivals + the idle backfill daemon
        # (Iter 291) which now scans all non-trash folders (Iter 313).
        # Iter 329: also count total siblings so the header can show
        # "(+N more)" — parity w/ web Iter 328.
        if full_sha:
            try:
                count = 0
                for nm, sh in _LAN_SHARE.file_shas.items():
                    if sh == full_sha and nm != path.name:
                        count += 1
                        if self.dup_of is None:
                            self.dup_of = nm
                self.dup_count = count
            except Exception:
                pass
        ext = path.suffix.lower()
        try:
            if ext in _PREVIEW_IMG_EXT and self.size <= 8 * 1024 * 1024:
                arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if arr is None:
                    self.kind = "error"
                    self.error = "image decode failed"
                else:
                    self.kind = "image"
                    self.content = arr
            elif ext in _PREVIEW_TEXT_EXT:
                # Cap to 16 KB so a huge file doesn't lock the render thread.
                with open(path, "rb") as f:
                    raw = f.read(16 * 1024)
                try:
                    txt = raw.decode("utf-8")
                except UnicodeDecodeError:
                    txt = raw.decode("utf-8", errors="replace")
                self.kind = "text"
                self.content = txt
            else:
                self.kind = "binary"
                self.content = None
        except OSError as e:
            self.kind = "error"
            self.error = f"read failed: {e}"

    def render(self, img):
        if not self.visible:
            return
        # Backdrop dim.
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (W, H), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
        # Card.
        cw = min(720, W - 80)
        ch = min(520, H - 100)
        x0 = (W - cw) // 2
        y0 = (H - ch) // 2
        panel(img, (x0, y0), (x0 + cw, y0 + ch), alpha=0.94)
        rounded_rect(img, (x0, y0), (x0 + cw, y0 + ch),
                     C["accent"], radius=14, thickness=2)
        # Header.
        # Iter 498: ellipsis on long-name truncation (was hard 60-char
        # slice) so a deep path reads as truncated rather than
        # arbitrarily chopped. Parity w/ web Iter 497.
        _raw_name = self.file_path.name if self.file_path else "?"
        name = (_raw_name[:59] + "…" if len(_raw_name) > 60
                else _raw_name)
        text(img, name, (x0 + 22, y0 + 30), 0.6, C["accent"], 2)
        from_label = self.cluster_name or "?"
        sub_bits = [from_label]
        if self.size:
            sub_bits.append(_format_bytes(self.size))
        if self.mtime:
            sub_bits.append(_format_age(self.mtime))
        # Iter 279: append sha fingerprint when available.
        if self.sha:
            sub_bits.append(f"sha {self.sha}")
        # Iter 295: also surface the dup-sibling name when this file's
        # sha matches another source file's cached sha.
        # Iter 329: append "(+N more)" when the equivalence class has
        # > 1 sibling so the user knows the cluster is larger than
        # just the named one. Parity w/ web Iter 328.
        if self.dup_of:
            # Iter 498: ellipsis on dup-of name truncation (matches
            # header name fix + web Iter 497).
            _dup_short = (self.dup_of[:27] + "…"
                          if len(self.dup_of) > 28 else self.dup_of)
            seg = f"dup of {_dup_short}"
            if self.dup_count and self.dup_count > 1:
                seg += f"  (+{self.dup_count - 1} more)"
            sub_bits.append(seg)
        text(img, "  *  ".join(sub_bits), (x0 + 22, y0 + 50), 0.42, C["muted"])
        hint = "press Esc / V to close"
        (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
        text(img, hint, (x0 + cw - 18 - hw, y0 + 50), 0.40, (100, 100, 100))
        cv2.line(img, (x0 + 16, y0 + 62), (x0 + cw - 16, y0 + 62),
                 (90, 90, 90), 1, cv2.LINE_AA)
        # Body.
        bx, by = x0 + 22, y0 + 82
        bw, bh = cw - 44, ch - 104
        if self.kind == "error":
            text(img, "preview error", (bx, by + 24), 0.5, C["bad"])
            text(img, str(self.error or "")[:80], (bx, by + 48),
                 0.42, C["muted"])
        elif self.kind == "binary":
            text(img, "binary file - no text/image preview",
                 (bx, by + 24), 0.5, C["muted"])
            text(img, f"size: {_format_bytes(self.size)}",
                 (bx, by + 48), 0.42, (140, 140, 140))
        elif self.kind == "image" and self.content is not None:
            ih, iw = self.content.shape[:2]
            scale = min(bw / iw, bh / ih, 1.0)
            dw, dh = int(iw * scale), int(ih * scale)
            if dw > 0 and dh > 0:
                try:
                    resized = cv2.resize(self.content, (dw, dh),
                                         interpolation=cv2.INTER_AREA)
                    dx = bx + (bw - dw) // 2
                    dy = by + (bh - dh) // 2
                    img[dy:dy + dh, dx:dx + dw] = resized
                except cv2.error:
                    text(img, "image render failed",
                         (bx, by + 24), 0.5, C["bad"])
        elif self.kind == "text" and self.content is not None:
            line_h = 16
            max_lines = max(1, bh // line_h)
            lines = self.content.split("\n")
            for i, raw_line in enumerate(lines[:max_lines]):
                # Strip control chars besides tab so cv2.putText doesn't barf.
                ln = "".join(ch if (ch == "\t" or 0x20 <= ord(ch) < 0x7f) else "?"
                             for ch in raw_line[:120])
                if len(raw_line) > 120:
                    ln = ln[:118] + ".."
                text(img, ln, (bx, by + 14 + i * line_h), 0.42, (220, 220, 220), 1)
            if len(lines) > max_lines:
                more = len(lines) - max_lines
                # Iter 504: grammatical singular/plural — "+1 more
                # line" vs "+N more lines" instead of "+1 more lines".
                _mw = "line" if more == 1 else "lines"
                text(img, f"+ {more} more {_mw}",
                     (bx, by + bh - 6), 0.40, (120, 120, 120))


_PREVIEW = _Preview()


# Iter 190: HOVER TOOLTIP — parity w/ web Iter 189. Dwell >=0.4s with an
# index fingertip on a source card or chip and a compact info card fades
# in next to the pointer, showing the file's full untruncated name, the
# extension color stripe, size, and age. Pure passive hint — no key
# press needed; auto-hides whenever there's a competing UI (grab in
# flight, lasso open, preview modal up, or non-FILES mode).
class _HoverTip:
    DWELL_SEC = 0.40
    # Iter 192: stage-2 escalation. Past STAGE2_SEC, the tip grows
    # downward to also show the head of the file (text lines or an
    # image thumbnail). Parity w/ web Iter 191.
    STAGE2_SEC = 1.20

    def __init__(self):
        self.file_path = None
        self.cluster_name = None
        self.start_t = 0.0
        self.pos = None
        self.content_kind = None      # "text" | "image" | "binary" | "error"
        self.content_text = None      # list[str], up to 4 lines
        self.content_img = None       # np.ndarray BGR or None
        self.content_for = None       # (path, mtime) cache key
        # Iter 460: cached per-tick state so render() can show
        # contextual action hints (Y -> "unlock" when locked,
        # T -> "untag" when tagged, * -> "unpin" when pinned)
        # without needing a mode reference in its signature.
        self._is_tagged = False
        self._is_locked = False
        self._is_pinned = False

    def _suppressed(self, app, mode):
        if not isinstance(mode, FilesMode):
            return True
        if mode.grabbed_path is not None:
            return True
        if mode.lasso_active or mode.lasso_drawing:
            return True
        if _PREVIEW.visible:
            return True
        if app.help_visible:
            return True
        if mode.filter_active:
            return True
        return False

    def _clear_content(self):
        self.content_kind = None
        self.content_text = None
        self.content_img = None
        self.content_for = None

    def _fetch_content(self):
        """Synchronous head-of-file read, cached per (path, mtime). Cheap
        for typical sizes — text capped at 1 KB, images at 8 MB through
        cv2.imread; either way the read happens once per hover-pair, not
        per frame."""
        if self.file_path is None:
            return
        try:
            st = self.file_path.stat()
            key = (str(self.file_path), st.st_mtime)
        except OSError:
            self.content_kind = "error"
            return
        if self.content_for == key:
            return
        self._clear_content()
        ext = self.file_path.suffix.lower()
        try:
            if ext in _PREVIEW_IMG_EXT and st.st_size <= 8 * 1024 * 1024:
                arr = cv2.imread(str(self.file_path), cv2.IMREAD_COLOR)
                if arr is None:
                    self.content_kind = "error"
                else:
                    self.content_kind = "image"
                    self.content_img = arr
            elif ext in _PREVIEW_TEXT_EXT:
                with open(self.file_path, "rb") as f:
                    raw = f.read(1024)
                try:
                    txt = raw.decode("utf-8")
                except UnicodeDecodeError:
                    txt = raw.decode("utf-8", errors="replace")
                lines = txt.split("\n")[:4]
                self.content_text = []
                for ln in lines:
                    # Strip control chars besides tab so cv2.putText is happy.
                    ln = "".join(
                        ch if (ch == "\t" or 0x20 <= ord(ch) < 0x7f) else "?"
                        for ch in ln[:80])
                    if len(ln) >= 78:
                        ln = ln[:78] + ".."
                    self.content_text.append(ln)
                self.content_kind = "text"
            else:
                self.content_kind = "binary"
        except OSError:
            self.content_kind = "error"
        self.content_for = key

    def tick(self, app, mode, hands):
        if self._suppressed(app, mode):
            if self.file_path is not None:
                self._clear_content()
            self.file_path = None
            return
        # Walk both hands; index fingertip first, then pinch-midpoint.
        # Skip hands that are currently pinching — those are aiming for
        # a grab, not browsing.
        ptrs = []
        for h_label in ("Right", "Left"):
            h = hands.get(h_label)
            if h is None:
                continue
            ptrs.append(h.tip)
            ptrs.append(FilesMode._pinch_pos(h))
        # Iter 238: gaze is intentionally NOT a hover source either —
        # eyes track for display + correction only, never drive a tip
        # pop or any control surface on their own.
        hit_path, hit_origin, hit_pos = None, None, None
        for p in ptrs:
            if p is None:
                continue
            path, origin = mode._hit_test_grab(p)
            if path is not None:
                hit_path, hit_origin, hit_pos = path, origin, p
                break
        if hit_path is None:
            if self.file_path is not None:
                self._clear_content()
            self.file_path = None
            return
        if self.file_path != hit_path or self.cluster_name != hit_origin:
            self.file_path = hit_path
            self.cluster_name = hit_origin
            self.start_t = time.time()
            self._clear_content()
        self.pos = hit_pos
        # Iter 460: refresh toggle-state cache so render() can pick the
        # contextual verb (lock vs unlock, etc.). Source-only — the
        # tag/lock/pin sets are FilesMode-specific.
        if isinstance(mode, FilesMode) and hit_origin == "source":
            self._is_tagged = hit_path in mode.tagged
            self._is_locked = hit_path in mode.locked
            self._is_pinned = hit_path.name in mode.pinned
        else:
            self._is_tagged = False
            self._is_locked = False
            self._is_pinned = False
        # Iter 192: fetch content once dwell crosses the stage-2 threshold.
        # Synchronous, but only runs the first time per (path, mtime).
        if (time.time() - self.start_t >= self.STAGE2_SEC
                and self.content_kind is None):
            self._fetch_content()

    def render(self, img):
        if self.file_path is None or self.pos is None:
            return
        dwell = time.time() - self.start_t
        if dwell < self.DWELL_SEC:
            return
        # Fade-in over the first 0.18s past the threshold.
        alpha = min(1.0, (dwell - self.DWELL_SEC) / 0.18)
        try:
            st = self.file_path.stat()
            size = st.st_size
            mtime = st.st_mtime
        except OSError:
            size, mtime = 0, 0.0
        ext = self.file_path.suffix.lstrip(".").upper() or "?"
        sub_bits = [ext]
        if size:
            sub_bits.append(_format_bytes(size))
        if mtime:
            sub_bits.append(_format_age(mtime))
        # Iter 457: append "verified" tag when this source file arrived
        # via LAN /upload with a matching X-Content-SHA256 (the same
        # set that paints the per-card "v" glyph in Iter 284). Source-
        # only — target chips don't carry that provenance. Surfaces the
        # provenance under the hover where the user is already looking
        # without forcing them to scan for the card glyph. Parity w/ web.
        try:
            if (self.cluster_name == "source"
                    and self.file_path.name
                    in _LAN_SHARE.verified_names):
                sub_bits.append("verified")
        except Exception:
            pass
        sub = "  *  ".join(sub_bits)
        name = self.file_path.name
        (nw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
        (sw, _), _ = cv2.getTextSize(sub,  cv2.FONT_HERSHEY_DUPLEX, 0.38, 1)
        # Iter 192: layout grows downward in stage 2 to fit content.
        stage2 = dwell >= self.STAGE2_SEC and self.content_kind is not None
        content_lines = []
        if stage2 and self.content_kind == "text" and self.content_text:
            content_lines = self.content_text
        elif stage2 and self.content_kind == "binary":
            content_lines = ["binary file"]
        elif stage2 and self.content_kind == "error":
            content_lines = ["preview unavailable"]
        img_ready = (stage2 and self.content_kind == "image"
                     and self.content_img is not None)
        # Measure content lines for width.
        line_w = 0
        for ln in content_lines:
            (lw, _), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_DUPLEX, 0.38, 1)
            line_w = max(line_w, lw)
        img_col_w = 90 if img_ready else 0
        img_pad = 12 if img_ready else 0
        header_w = max(nw, sw)
        body_w = max(line_w, header_w)
        tip_w = min(W - 40, max(180,
                                body_w + img_col_w + img_pad + 36))
        header_h = 46
        line_h = 16
        # Iter 203: action hint footer ("V peek - T tag - Y lock") appears
        # only in stage 2 — adds ~16px to the body and pure passive
        # discoverability of the keys that operate on this file.
        footer_h = 16 if stage2 else 0
        if stage2:
            body_h = max(len(content_lines) * line_h,
                         70 if img_ready else 0) + 10 + footer_h
        else:
            body_h = 0
        tip_h = header_h + body_h
        px, py = self.pos
        x = px + 18
        y = py - tip_h - 12
        if x + tip_w > W - 8:
            x = px - tip_w - 18
        if y < 8:
            y = py + 18
        if y + tip_h > H - 8:
            y = max(8, H - 8 - tip_h)
        # Backdrop
        overlay = img.copy()
        rounded_rect(overlay, (x, y), (x + tip_w, y + tip_h),
                     (12, 14, 22), radius=8, thickness=-1)
        cv2.addWeighted(overlay, 0.88 * alpha, img,
                        1 - 0.88 * alpha, 0, img)
        rounded_rect(img, (x, y), (x + tip_w, y + tip_h),
                     C["accent"], radius=8, thickness=1)
        # Extension color stripe on the left edge, full height
        ec = EXT_COLORS.get(self.file_path.suffix.lower(), (180, 180, 180))
        cv2.rectangle(img, (x + 4, y + 6),
                      (x + 8, y + tip_h - 6), ec, -1)
        # Truncate name to fit width (account for image column).
        name_max_w = tip_w - 26 - img_col_w - img_pad
        display_name = name
        while True:
            (w, _), _ = cv2.getTextSize(display_name, cv2.FONT_HERSHEY_DUPLEX,
                                        0.45, 1)
            if w <= name_max_w or len(display_name) <= 8:
                break
            display_name = display_name[:-2]
        if display_name != name:
            # Iter 508: ellipsis on truncation — cv2's text() uses PIL
            # so it CAN render Unicode "…" (the cv2.putText Hershey
            # limitation only affects the text-body content filter
            # at line 3441, which strips non-ASCII bytes). Matches
            # trash modal (Iter 147) + Preview header (Iter 498) +
            # activity log (Iter 503) ellipsis convention.
            display_name = display_name[:-1] + "…"
        text(img, display_name, (x + 16, y + 22), 0.45, C["fg"], 1)
        text(img, sub, (x + 16, y + 38), 0.38, C["muted"], 1)
        # Iter 192: stage-2 content body. Sits below a divider line under
        # the header — text lines on the left, image thumbnail on the
        # right when applicable.
        if stage2:
            cv2.line(img, (x + 8, y + header_h),
                     (x + tip_w - 8, y + header_h),
                     (60, 60, 70), 1, cv2.LINE_AA)
            body_x = x + 16
            body_y0 = y + header_h + 6
            if img_ready:
                ih, iw = self.content_img.shape[:2]
                col_h = 70
                scale = min(img_col_w / iw, col_h / ih)
                dw, dh = int(iw * scale), int(ih * scale)
                if dw > 0 and dh > 0:
                    try:
                        resized = cv2.resize(self.content_img, (dw, dh),
                                             interpolation=cv2.INTER_AREA)
                        dx = x + tip_w - img_col_w - 8 + (img_col_w - dw) // 2
                        dy = body_y0 + (col_h - dh) // 2
                        if 0 <= dy and dy + dh < img.shape[0] and \
                           0 <= dx and dx + dw < img.shape[1]:
                            img[dy:dy + dh, dx:dx + dw] = resized
                    except cv2.error:
                        pass
            if content_lines:
                for i, ln in enumerate(content_lines):
                    text(img, ln, (body_x, body_y0 + 12 + i * line_h),
                         0.38, (190, 190, 195), 1)
            elif self.content_kind == "image" and not img_ready:
                # Iter 516: "..." -> "…" for parity with web (which
                # uses single Unicode ellipsis). cv2's text() helper
                # uses PIL so Unicode renders cleanly.
                text(img, "decoding image…",
                     (body_x, body_y0 + 18), 0.38, (140, 140, 140), 1)
            # Iter 203: action hint footer. Contextual — V peek works on
            # any row; T tag + Y lock are source-only.
            # Iter 460: verb swaps to the inverse when file is already
            # in that state (tagged -> "untag", locked -> "unlock",
            # pinned -> "unpin"), so the displayed key matches what
            # pressing it would do RIGHT NOW. Also surfaces * pin
            # which was previously absent from the hint despite being
            # a source-only action.
            if self.cluster_name == "source":
                _tV = "untag" if self._is_tagged else "tag"
                _yV = "unlock" if self._is_locked else "lock"
                _pV = "unpin" if self._is_pinned else "pin"
                hint = (f"V peek  -  T {_tV}  -  Y {_yV}"
                        f"  -  * {_pV}")
            else:
                hint = "V peek"
            text(img, hint, (body_x, y + tip_h - 6),
                 0.34, (130, 140, 155), 1)
        elif dwell >= self.STAGE2_SEC - 0.20:
            # Progress bar across the bottom edge counting down the last
            # 200ms to stage 2. Lets the user see something more is on the
            # way and move on if they don't want it.
            # Iter 485: tint by EXT color so the bar previews the
            # content's family before stage-2 fetch lands — pairs with
            # the left-edge stripe of the tip. Parity w/ web Iter 484.
            pct = min(1.0, (dwell - (self.STAGE2_SEC - 0.20)) / 0.20)
            bar_w = int((tip_w - 16) * pct)
            _bar_col = EXT_COLORS.get(self.file_path.suffix.lower(),
                                      C["accent"])
            cv2.rectangle(img, (x + 8, y + tip_h - 4),
                          (x + 8 + bar_w, y + tip_h - 2),
                          _bar_col, -1)


_HOVER_TIP = _HoverTip()


class FilesMode:
    """
    Real bi-directional file control.

      - Pinch (either hand) on a source card OR on a chip inside a target
        zone to grab the file.
      - Drop on archive/keep zone -> shutil.move to that folder.
      - Drop on the SOURCE panel  -> shutil.move back to test_workspace/source.
      - Drop on trash zone        -> pending state, the OTHER hand must
                                     make a FIST within 3s to confirm.
                                     OPEN PALM or timeout = cancel.
    """
    NAME = "FILES"
    SOURCE_RECT = (20, 80, 330, H - 30)
    ZONE_X1, ZONE_X2 = W - 330, W - 30
    ZONE_Y0, ZONE_ROW, ZONE_GAP = 95, 180, 16

    def __init__(self, particles):
        self.parts = particles
        self.grabbed_path = None
        self.grabbed_from = None   # "source" or target name
        self.grabbed_by = None     # "Left" or "Right"
        self.drag_pos = None
        self.drag_vel = None       # EMA-smoothed (dx, dy) px/frame motion vector
        self.lost_frames = 0       # consecutive frames the grabbing hand is gone
        self.last_pinch = {"Left": False, "Right": False}
        self.success_flash = []    # (target_name, ts)
        self.error_flash = []      # (msg, ts)
        self.pending_trash = None  # (path, target_tuple, start_ts, confirm_hand)
        # Sort mode cycled via X. Mutates the in-memory file lists in place
        # so hit-tests + rendering stay in sync without a separate view.
        # Restored from sidecar prefs (Iter 78).
        saved = str(_PREFS.get("sort_mode", "name"))
        self.sort_mode = saved if saved in ("name", "size", "mtime") else "name"
        # Source panel scrollable window (Iter 82). Float accumulator for
        # sub-row edge-point scrolling; integer top index drives the slice.
        self.source_scroll = 0
        self.source_scroll_f = 0.0
        # Iter 180: live name filter (parity w/ web Iter 170). F opens the
        # input, typing narrows the visible list, Backspace deletes,
        # Esc clears. While active, alphanumerics feed the buffer instead
        # of bubbling up to other key shortcuts.
        self.filter = ""
        self.filter_active = False
        # Iter 185: tag-batch (parity w/ web Iter 175/176). T toggles the
        # file under the fingertip into self.tagged; Shift+T tags every
        # currently visible source row. Pinching any tagged source file
        # carries the whole batch on the same dispatch — grabbed_bonus
        # holds the extra paths consumed by _execute_move on drop.
        self.tagged = set()
        self.grabbed_bonus = []
        # Iter 273: PINNED source filenames. Floats to the top of the
        # source list regardless of sort mode. Persisted across runs
        # via _PREFS so the "currently working on these" set survives
        # a restart. Stored as filename strings (not Paths) so the
        # JSON sidecar serialisation works trivially. Parity w/ web
        # Iter 272.
        raw_pinned = _PREFS.get("pinned", []) or []
        self.pinned = set(str(n) for n in raw_pinned if n)
        # Iter 188: hand-driven LASSO multi-tag (parity w/ web Iter 187,
        # but using the index fingertip instead of a mouse). Q arms;
        # pinch-down starts the polygon, the fingertip writes points
        # while pinching, pinch-up commits. Auto-suppresses the normal
        # grab logic while drawing so the same gesture doesn't try to
        # pick up a file mid-loop.
        self.lasso_active = False
        self.lasso_drawing = False
        self.lasso_points = []
        self.lasso_hand = None        # "Left" / "Right" — the hand writing
        # Iter 220: TWO-PINCH DUPLICATE gesture. When hand A fresh-pinches
        # a source file AND hand B also fresh-pinches on the same file
        # within DUP_WINDOW_SEC, cancel the grab and copy the file
        # (with a '(copy)' suffix) instead. Two hands saying YES for a
        # protected, intentional duplicate. self._grab_start_t timestamps
        # the grab so the active-grab block can detect the second pinch
        # in the same window.
        self._grab_start_t = 0.0
        self._dup_flash = None    # (path, ts) — yellow halo on the duped row
        self.DUP_WINDOW_SEC = 0.25
        # Iter 249: BEAM/LAN-arrival flash registry (parity w/ web Iter
        # 248). Each LAN /upload pushes the new filename here at landing
        # time; the source-row renderer paints a green halo + expanding
        # pulse ring for 2.2s so the recipient can spot WHICH row just
        # appeared in a long inbox. Auto-scroll brings the arrival into
        # the visible window if it landed off-screen.
        self._recv_flashes = {}      # Path -> arrived_at (epoch seconds)
        self.RECV_FLASH_SEC = 2.2
        # Iter 265: AUTO-SORT DRY-RUN. Shift+A stashes the routing plan
        # here; draw() paints animated dashed lines from each visible
        # source card to its destination zone so the user can see WHERE
        # files would land before pressing 'a' to commit. Expires after
        # DRY_RUN_LIFE_SEC; ESC clears immediately. Parity w/ web Iter 264.
        self._dry_run_plan = None    # {Path: (zname, zcol, cx, cy)}
        self._dry_run_until = 0.0
        self.DRY_RUN_LIFE_SEC = 5.0
        # Iter 235: HAND-OFF gesture. While carrying with hand A, if hand
        # B fresh-pinches NEAR drag_pos (within HANDOFF_RADIUS_PX) AND
        # the grab is older than the DUP window, arm the handoff. When
        # hand A then releases pinch WHILE hand B still pinches, the
        # grab transfers to hand B instead of dispatching. Two-hand
        # baton pass mid-flight.
        self._handoff_state = None    # {"other_hand", "armed_t"} or None
        self.HANDOFF_RADIUS_PX = 110
        self.HANDOFF_WINDOW_SEC = 0.45
        # Iter 199: TIMELINE SCRUBBER (parity w/ web Iter 198). 0.0 = off,
        # all rows full brightness. >0 dims source rows older than the
        # corresponding mtime threshold to 35% alpha. Nudge via ',' and
        # '.' keys, reset via ';' or ESC. Session-local.
        self.timeline_playhead = 0.0
        # Iter 200: FILE LOCK — set of source paths the user has marked as
        # protected. A locked file refuses the pinch grab entirely (with a
        # "locked - press Y to unlock" toast) so an accidental pinch over
        # a sensitive row can't kick off a dispatch at all. Lock icon
        # renders on the right edge of the row.
        self.locked = set()
        # Iter 214: periodic external-change poll. The LAN upload path
        # already bumps a counter to force a refresh; this catches the
        # OTHER channels — files dropped into source/ via Explorer, a
        # terminal mv, a sync app, etc. Compares the set of disk names
        # to the cached source_files and refreshes when they diverge.
        # Cheap: a single iterdir() every 2 seconds.
        self._disk_poll_t = 0.0
        self._disk_poll_interval = 2.0
        # Iter 201 / 217: AUTO-LOCK heuristic + persistent user overrides.
        # The base disposition comes from the file's extension
        # (SENSITIVE_EXTENSIONS auto-locks). Two override sets stored in
        # _PREFS as basename lists capture explicit user intent on top:
        #   manually_locked   - user LOCKED a file the heuristic wouldn't
        #   manually_unlocked - user UNLOCKED a file the heuristic would
        # Y toggles update these sets and persist them so reloads keep
        # the user's lock decisions.
        self.manually_locked = set(
            _PREFS.get("manually_locked", []) or [])
        self.manually_unlocked = set(
            _PREFS.get("manually_unlocked", []) or [])

    def visible_source_files(self):
        if not self.filter:
            return self.source_files
        q = self.filter
        return [p for p in self.source_files if q in p.name.lower()]

    def suggest_target(self, path, src_name):
        """Pick the (non-trash, non-source-cluster) target that already holds
        the most files of the same extension as `path`. Returns the target
        tuple (name, col, kind, rect) or None. Iter 182 parity w/ web
        Files.suggestTarget — drives the magnet-halo render below."""
        if path is None:
            return None
        ext = path.suffix.lower()
        if not ext:
            return None
        best, best_n = None, 0
        for name, col, kind, rect in self._target_rects():
            if kind == "trash":
                continue
            if name == src_name:
                continue
            n = sum(1 for p in self.target_files.get(name, [])
                    if p.suffix.lower() == ext)
            if n > best_n:
                best, best_n = (name, col, kind, rect), n
        return best

    def arm_lasso(self):
        """Iter 188: arm the LASSO multi-tag. Pinch-down then becomes the
        polygon's first point and continued pinch motion writes the rest.
        Pinch-release commits. ESC cancels mid-draw."""
        self.lasso_active = True
        self.lasso_drawing = False
        self.lasso_points = []
        self.lasso_hand = None

    def _cancel_lasso(self):
        was_active = self.lasso_active or self.lasso_drawing
        self.lasso_active = False
        self.lasso_drawing = False
        self.lasso_points = []
        self.lasso_hand = None
        return was_active

    def _lasso_contains(self, x, y):
        pts = self.lasso_points
        if len(pts) < 3:
            return False
        inside = False
        j = len(pts) - 1
        for i in range(len(pts)):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if ((yi > y) != (yj > y)):
                denom = (yj - yi) or 1e-9
                xint = (xj - xi) * (y - yi) / denom + xi
                if x < xint:
                    inside = not inside
            j = i
        return inside

    def _commit_lasso(self):
        if len(self.lasso_points) < 3:
            self._cancel_lasso()
            _set_undo_toast("lasso: too short - try again")
            SFX.click()
            return
        _vfiles, _maxr, _top = self._source_visible_window()
        files = self.visible_source_files()
        x1, x2 = 30, 320
        y1 = 130
        gap, row = 8, 60
        # Iter 420: track rows already in the tagged set but inside the
        # polygon so the toast can distinguish "you missed the rows"
        # from "you re-lassoed already-tagged rows" (the old toast
        # blamed both on the user identically).
        # Iter 421: also collect newly-tagged paths so the toast can
        # report byte total of the lasso selection (parity w/ rest of
        # the byte-context arc — dispatch, trash, undo, import, beam).
        newly_tagged = []
        already_inside = 0
        for i, p in enumerate(_vfiles):
            cy = y1 + i * (row + gap) + row // 2
            cx = (x1 + x2) // 2
            if self._lasso_contains(cx, cy):
                if p in self.tagged:
                    already_inside += 1
                else:
                    self.tagged.add(p)
                    newly_tagged.append(p)
        tagged_now = len(newly_tagged)
        self.lasso_active = False
        self.lasso_drawing = False
        self.lasso_points = []
        self.lasso_hand = None
        if tagged_now:
            try:
                _lsb = sum(p.stat().st_size for p in newly_tagged
                           if p.exists())
            except Exception:
                _lsb = 0
            _lsb_sfx = (f", {_format_bytes(_lsb)}"
                        if _lsb > 0 else "")
            _set_undo_toast(
                f"lasso tagged {tagged_now}{_lsb_sfx} "
                f"(total {len(self.tagged)})")
            SFX.drop()
        elif already_inside:
            _set_undo_toast(
                f"lasso: {already_inside} already tagged (no change)")
            SFX.click()
        else:
            _set_undo_toast("lasso: no rows captured")
            SFX.click()

    def duplicate_targets(self, path, src_name):
        """Iter 186: every (non-trash, non-source-cluster) target whose
        contents include a file with the same lowercase basename. Returns
        a set of cluster names. The drop will still succeed (the _unique_dest
        rename appends (1), (2)...) but the warning halo lets the user
        bail out if the rename would be a surprise. TRIZ 'prior
        counteraction' — flag the collision before commit."""
        if path is None:
            return set()
        target_name = path.name.lower()
        out = set()
        for name, _col, kind, _rect in self._target_rects():
            if kind == "trash":
                continue
            if name == src_name:
                continue
            for p in self.target_files.get(name, []):
                if p.name.lower() == target_name:
                    out.add(name)
                    break
        return out

    LOST_TOLERANCE = 12   # frames the grabbing hand can briefly disappear

    def _sort_files(self, files):
        # Iter 273: pinned source files float to the top regardless of
        # active sort mode. Primary sort key is the pin flag (1 for
        # pinned -> sorts first since we negate), then the existing
        # size / mtime / name comparator. Parity w/ web Iter 272.
        pin_key = lambda p: 0 if p.name in self.pinned else 1
        if self.sort_mode == "size":
            files.sort(key=lambda p: (pin_key(p), -self._safe_size(p), p.name))
        elif self.sort_mode == "mtime":
            files.sort(key=lambda p: (pin_key(p), -self._safe_mtime(p), p.name))
        else:
            files.sort(key=lambda p: (pin_key(p), p.name))

    @staticmethod
    def _safe_size(p):
        try: return p.stat().st_size
        except OSError: return 0

    @staticmethod
    def _safe_mtime(p):
        try: return p.stat().st_mtime
        except OSError: return 0.0

    def _timeline_threshold(self):
        """Iter 199: resolve the playhead (0..1) to an mtime cutoff in
        epoch seconds. Returns None when scrubber is off or there aren't
        enough files for a meaningful range. Same span the Timeline strip
        renders (min..max source-file mtime)."""
        if self.timeline_playhead <= 0.0:
            return None
        if not self.source_files or len(self.source_files) < 2:
            return None
        min_t, max_t = float("inf"), float("-inf")
        for p in self.source_files:
            try:
                mt = p.stat().st_mtime
            except OSError:
                continue
            if mt < min_t: min_t = mt
            if mt > max_t: max_t = mt
        if min_t == float("inf") or max_t == float("-inf"):
            return None
        if max_t <= min_t:
            return None
        return min_t + (max_t - min_t) * self.timeline_playhead

    @staticmethod
    def _age_brightness(p):
        """Iter 195: brightness multiplier 0.55..1.0 for source/chip rows
        keyed off mtime. Recent files glow bright (1.0); a day old fades to
        0.85; a week old to 0.70; anything older to 0.55. Always-visible
        chronology without scrubbing — the row itself tells you its age."""
        try:
            mt = p.stat().st_mtime
        except OSError:
            return 0.55
        age = time.time() - mt
        if age <= 3600:           return 1.00       # <1h
        if age <= 86400:          return 0.85       # <1d
        if age <= 7 * 86400:      return 0.70       # <1w
        return 0.55

    def cycle_sort(self):
        order = ["name", "size", "mtime"]
        self.sort_mode = order[(order.index(self.sort_mode) + 1) % len(order)]
        self._sort_files(self.source_files)
        for k, files in self.target_files.items():
            self._sort_files(files)
        _PREFS["sort_mode"] = self.sort_mode
        prefs_save(_PREFS)
        return self.sort_mode

    def refresh(self):
        self.source_files = sorted([p for p in FILES_SOURCE.iterdir() if p.is_file()])
        self.target_files = {}
        self.target_counts = {}
        for name, _, kind in FILES_TARGETS_DEF:
            if kind == "trash":
                self.target_files[name] = []
                self.target_counts[name] = None
            else:
                d = FILES_WORKSPACE / name
                files = sorted([p for p in d.iterdir() if p.is_file()]) if d.exists() else []
                self.target_files[name] = files
                self.target_counts[name] = len(files)
        # Iter 304: also populate target_files / target_counts entries
        # for user-drawn custom clusters so their contents render in
        # the zone and so drops actually persist visually. Backing
        # folder lives at FILES_WORKSPACE/<cluster-N>/, created on
        # cluster-draw finalize (Iter 301) or lazily on first drop.
        for uc in _USER_CLUSTERS:
            d = FILES_WORKSPACE / uc["name"]
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            files = sorted([p for p in d.iterdir() if p.is_file()]) \
                    if d.exists() else []
            self.target_files[uc["name"]] = files
            self.target_counts[uc["name"]] = len(files)
        # Re-apply the user's chosen sort so refresh doesn't reset their order.
        if self.sort_mode != "name":
            self._sort_files(self.source_files)
            for k, files in self.target_files.items():
                self._sort_files(files)
        # Iter 335: prune _LAN_SHARE.file_shas entries whose basename
        # no longer appears in any current cluster. Otherwise stale
        # entries from trashed / renamed / externally-deleted files
        # pollute the dup-sibling detection (_dup_sha_set_lazy walks
        # this dict). Cheap: O(n + m) once per refresh. Parity
        # spirit w/ web Iter 334 (web stores per-cluster; cv2 stores
        # per-basename so the cleanup shape differs).
        try:
            live_names = {p.name for p in self.source_files}
            for files in self.target_files.values():
                for p in files:
                    live_names.add(p.name)
            stale = [n for n in _LAN_SHARE.file_shas
                     if n not in live_names]
            for n in stale:
                _LAN_SHARE.file_shas.pop(n, None)
                _LAN_SHARE.verified_names.discard(n)
        except Exception:
            pass
        # Clamp source scroll to valid range (the file list may have shrunk).
        # _source_visible_window does this lazily on next use too, but doing
        # it here keeps the scrollbar accurate on the very next render.
        if hasattr(self, "_source_visible_window"):
            self._source_visible_window()
        # Iter 201 / 217: recompute self.locked from scratch on every
        # refresh using the override sets persisted in _PREFS:
        #   ext in SENSITIVE AND name NOT in manually_unlocked -> locked
        #   name in manually_locked                            -> locked
        #   else                                               -> unlocked
        # Replacing self.locked entirely (instead of mutating) means
        # files that have left source automatically drop out, no
        # separate cleanup pass needed.
        # Iter 477: track delta against previous lock set so the user
        # gets a toast on NEWLY auto-locked files (import / undo /
        # beam-in arrivals). Boot scan stays silent via the
        # _autolock_seeded sentinel — files already in source on
        # launch were locked last session too, no event to announce.
        prev_locked = self.locked or set()
        new_locked = set()
        for p in self.source_files:
            n = p.name
            ext = p.suffix.lower()
            if ext in SENSITIVE_EXTENSIONS and n not in self.manually_unlocked:
                new_locked.add(p)
            elif n in self.manually_locked:
                new_locked.add(p)
        self.locked = new_locked
        if not getattr(self, "_autolock_seeded", False):
            self._autolock_seeded = True
        else:
            new_auto = [p for p in new_locked
                        if p not in prev_locked
                        and p.name not in self.manually_locked]
            if new_auto:
                # Iter 493: clamp long filenames (~38 chars) so the
                # toast doesn't run wide — same pattern as trash
                # modal name clamp. Parity w/ web.
                _raw = new_auto[0].name
                _shown = (_raw[:37] + "…"
                          if len(_raw) > 38 else _raw)
                _tail = (f"  + {len(new_auto) - 1} more"
                         if len(new_auto) > 1 else "")
                _set_undo_toast(
                    f"auto-locked '{_shown}'{_tail} (Y to unlock)")

    def flash_recv(self, name):
        """Iter 249: register an inbound LAN/BEAM arrival so the source
        row glows + auto-scrolls into view. `name` is the filename as
        written into FILES_SOURCE (matches Path.name). No-op if the
        file isn't in source_files (e.g. user dragged it out before we
        got the notification)."""
        if not name:
            return
        match = None
        for p in self.source_files:
            if p.name == name:
                match = p
                break
        if match is None:
            return
        self._recv_flashes[match] = time.time()
        self._autoscroll_to(match)

    def _autoscroll_to(self, path):
        """Adjust source_scroll so `path` is inside the visible window.
        Honors the active filter — if the row is filtered out we no-op
        rather than fight the filter; the flash will still play when
        the user clears the filter."""
        pool = self.visible_source_files()
        try:
            idx = pool.index(path)
        except ValueError:
            return
        _vis, max_rows, top = self._source_visible_window()
        if idx >= top and idx < top + max_rows:
            return
        max_top = max(0, len(pool) - max_rows)
        new_top = idx if idx < top else min(max_top, idx - max_rows + 1)
        self.source_scroll = new_top
        self.source_scroll_f = float(new_top)

    def _source_visible_window(self):
        """Returns (visible_files, max_rows, top_index) for the source panel.
        Clamps source_scroll if files were removed since last frame.
        Iter 180: respects the live filter — narrowed list is what the
        renderer + hit-tests see, and scroll is forced to 0 while
        filtered so the matched files always start at the top.
        Iter 197: footer pad bumped from 22 to 54 to reserve room for the
        Timeline strip — one row fewer fits, but the strip pays for itself
        with always-visible chronology."""
        x1, x2 = 30, 320
        y1 = 130
        gap, row = 8, 60
        # Usable vertical span inside SOURCE_RECT, leaving room for both
        # the return-hint footer and the Timeline strip at the bottom.
        usable = (self.SOURCE_RECT[3] - 54) - y1
        max_rows = max(1, (usable + gap) // (row + gap))
        pool = self.visible_source_files()
        total = len(pool)
        if self.filter:
            # Filtered view always starts at top — narrowed list typically fits.
            self.source_scroll = 0
            self.source_scroll_f = 0.0
        else:
            max_top = max(0, total - max_rows)
            if self.source_scroll > max_top:
                self.source_scroll = max_top
                self.source_scroll_f = float(max_top)
        top = self.source_scroll
        return pool[top:top + max_rows], max_rows, top

    def _card_rects(self):
        x1, x2 = 30, 320
        y1 = 130
        gap, row = 8, 60
        files, _max_rows, _top = self._source_visible_window()
        return [(p, (x1, y1 + i * (row + gap), x2, y1 + i * (row + gap) + row))
                for i, p in enumerate(files)]

    def _target_rects(self):
        # Iter 301: stock zones keep their auto-layout on the right;
        # user-drawn clusters use their own rect from _USER_CLUSTERS.
        out = [(name, col, kind,
                (self.ZONE_X1,
                 self.ZONE_Y0 + i * (self.ZONE_ROW + self.ZONE_GAP),
                 self.ZONE_X2,
                 self.ZONE_Y0 + i * (self.ZONE_ROW + self.ZONE_GAP) + self.ZONE_ROW))
               for i, (name, col, kind) in enumerate(FILES_TARGETS_DEF)]
        for uc in _USER_CLUSTERS:
            out.append((uc["name"], uc["color"], "move", uc["rect"]))
        return out

    def _chip_rects(self, name, zone_rect):
        files = self.target_files.get(name, [])[:3]
        zx1, zy1, zx2, zy2 = zone_rect
        cx1, cx2 = zx1 + 14, zx2 - 14
        cy0 = zy1 + 78
        ch, gap = 26, 4
        return [(p, (cx1, cy0 + i * (ch + gap), cx2, cy0 + i * (ch + gap) + ch))
                for i, p in enumerate(files)]

    @staticmethod
    def _hit(rect, pt):
        x1, y1, x2, y2 = rect
        x, y = pt
        return x1 <= x <= x2 and y1 <= y <= y2

    def _hit_test_grab(self, pos):
        """Return (path, origin) where origin is 'source' or a target name."""
        for p, rect in self._card_rects():
            if self._hit(rect, pos):
                return p, "source"
        for name, _, kind, zone_rect in self._target_rects():
            if kind == "trash":
                continue
            for p, rect in self._chip_rects(name, zone_rect):
                if self._hit(rect, pos):
                    return p, name
        return None, None

    def _pointer_or_fallback(self, hands, source_only=False,
                              fallback_tagged=True,
                              fallback_visible=True,
                              prefer_untagged=False):
        """Iter 228: shared keyboard-fallback resolver for per-file keys
        (V/T/Y). Walks hand candidates first, then optionally falls back
        to the tagged set or first visible source row so the keys work
        without a hovering pointer (mirrors the web Iter 226 helper).
        Returns (path, origin) or (None, None).

        prefer_untagged: when falling back to visible, pick the first
        UNTAGGED row instead of just the first — so T pressed without a
        pointer tags successive files instead of toggling one in/out.

        Iter 237: also considers EYE GAZE as a pointer candidate after
        fingertips. Lets the user drive V/T/Y by *looking* at a row when
        hands aren't visible (or are doing something else)."""
        # Iter 238: gaze is intentionally NOT a pointer source. Eyes
        # track but do not control — keeps V/T/Y/B/etc. deterministic
        # on hand intent without competing with where the user happens
        # to be looking.
        cand_ptrs = []
        for h_label in ("Right", "Left"):
            h = hands.get(h_label)
            if h is None:
                continue
            cand_ptrs.append(FilesMode._pinch_pos(h))
            cand_ptrs.append(h.tip)
        for p in cand_ptrs:
            if p is None:
                continue
            path, origin = self._hit_test_grab(p)
            if path is not None and (not source_only or origin == "source"):
                return path, origin
        if fallback_tagged:
            for t in self.tagged:
                if t in self.source_files:
                    return t, "source"
        if fallback_visible:
            visible = self.visible_source_files()
            if prefer_untagged:
                pick = next((p for p in visible if p not in self.tagged), None)
            else:
                pick = visible[0] if visible else None
            if pick is not None:
                return pick, "source"
        return None, None

    def _unique_dest(self, src, dst_dir):
        dst = dst_dir / src.name
        if not dst.exists():
            return dst
        stem, suf = src.stem, src.suffix
        i = 1
        while (dst_dir / f"{stem} ({i}){suf}").exists():
            i += 1
        return dst_dir / f"{stem} ({i}){suf}"

    def _execute_move(self, src, dst_name, col, rect):
        x1, y1, x2, y2 = rect
        dst_dir = FILES_SOURCE if dst_name == "source" else (FILES_WORKSPACE / dst_name)
        # Iter 185: include any tagged bonus files in the same dispatch.
        # Single-file flow unchanged when grabbed_bonus is empty.
        # Iter 202: defence-in-depth — even though grab-time bonus collection
        # already filters out locked files, drop any that snuck in (e.g. a
        # late-lock between grab and drop). Locked main src refuses earlier
        # in the grab path so it shouldn't reach here.
        # Iter 506: count locked rows the filter dropped so a late-
        # lock between grab and release surfaces in the toast instead
        # of silently disappearing from the carry. Counted specifically
        # (not just "kept vs original" delta) so the metric isn't
        # polluted by externally-deleted files. Parity w/ web Iter 505.
        _locked_skipped = sum(
            1 for b in (self.grabbed_bonus or [])
            if b != src and b in self.locked)
        batch = [src] + [b for b in (self.grabbed_bonus or [])
                         if b != src and b.exists()
                         and b not in self.locked]
        moved = []
        # Iter 395: count same-parent skips so the no-op branch below
        # can distinguish "entire batch already in dst" (toast a
        # helpful hint) from "OS move failed" (silent, error_flash
        # surfaces it).
        same_parent_skipped = 0
        try:
            for s in batch:
                try:
                    if s.parent.resolve() == dst_dir.resolve():
                        same_parent_skipped += 1
                        continue
                    dst = self._unique_dest(s, dst_dir)
                    shutil.move(str(s), str(dst))
                    moved.append((dst, s))
                except OSError as e:
                    self.error_flash.append((f"move failed: {e}", time.time()))
            if not moved:
                if same_parent_skipped > 0:
                    _set_undo_toast(f"already in {dst_name}")
                    SFX.click()
                return
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            self.parts.burst((cx, cy), col, n=40 + 6 * (len(moved) - 1),
                             speed=7, direction=self.drag_vel)
            # Iter 212: per-file staggered flights for batch dispatch so a
            # multi-file move reads as a wave instead of a single chip
            # labelled '+N files'. Matches the AUTO-SORT cascade visual.
            if len(moved) == 1:
                push_flight(self.drag_pos, (cx, cy), col,
                            moved[0][1].name)
            else:
                for i, (_dst, original_src) in enumerate(moved):
                    life = 0.46 + 0.06 * i
                    push_flight(self.drag_pos, (cx, cy), col,
                                original_src.name, life=life)
            push_shockwave(self.drag_pos, col, r1=110)
            push_shockwave((cx, cy), col, r1=70, life=0.46, width=2)
            self.success_flash.append((dst_name, time.time()))
            push_activity(src.parent.name, dst_name,
                          [original_src.name for (_d, original_src) in moved],
                          "move")
            push_undo(moved)
            stats_bump("move", len(moved))
            SFX.drop()
            push_delta_badge(src.parent.name, -len(moved))
            push_delta_badge(dst_name, +len(moved))
            self.refresh()
            # Iter 506: toast when the late-lock defense-in-depth
            # filter (lines above) dropped rows from the batch — a
            # mid-drag Y press would otherwise silently lose rows
            # from the carry. Parity w/ web Iter 505.
            if _locked_skipped > 0:
                _was = ("row was" if _locked_skipped == 1
                        else "rows were")
                _set_undo_toast(
                    f"dispatch: {_locked_skipped} {_was} "
                    f"locked (Y to unlock)")
            # Iter 333: warn on single-file dup-on-arrival. Look up
            # the moved file's sha in _LAN_SHARE.file_shas (basename
            # keyed) and check if another file in dst has the same
            # sha. Single-file only — multi-file batch toasts would
            # balloon. Parity w/ web Iter 332.
            if len(moved) == 1:
                _dst_path, _orig = moved[0]
                try:
                    carry_sha = _LAN_SHARE.file_shas.get(_orig.name)
                    if carry_sha:
                        dst_files = self.target_files.get(dst_name, [])
                        for p in dst_files:
                            if p.name == _orig.name:
                                continue
                            if (_LAN_SHARE.file_shas.get(p.name)
                                    == carry_sha):
                                # Iter 509: ellipsis on dup-of name
                                # truncation (was hard 22-char slice)
                                # matching Iter 498/508 pattern.
                                _dn = p.name
                                _dn_s = (_dn[:21] + "…"
                                         if len(_dn) > 22 else _dn)
                                _set_undo_toast(
                                    f"{_orig.name} -> {dst_name}  "
                                    f"(dup of {_dn_s})")
                                break
                except Exception:
                    pass
            # Clear tagged set after a successful batch dispatch — the
            # selection is consumed (mirrors web Iter 175 tagged.clear()).
            if len(moved) > 1:
                self.tagged.clear()
        finally:
            self.grabbed_bonus = []

    def _execute_duplicate(self, src):
        """Iter 220: copy `src` into source/ with a '(copy)' suffix. No
        undo entry (Z is for moves, not creates); user can manually
        trash the copy if mistaken. Skips locked files since LOCK
        protection includes 'don't help me make accidental copies'."""
        if not src or not src.exists():
            return
        if src in self.locked:
            _set_undo_toast(f"duplicate refused: '{src.name}' is locked")
            SFX.click()
            return
        stem = src.stem
        suf = src.suffix
        candidate = FILES_SOURCE / f"{stem} (copy){suf}"
        i = 2
        while candidate.exists():
            candidate = FILES_SOURCE / f"{stem} (copy {i}){suf}"
            i += 1
            if i > 100:
                _set_undo_toast("duplicate: ran out of unique names")
                SFX.click()
                return
        try:
            shutil.copy2(str(src), str(candidate))
            self.refresh()
            self._dup_flash = (candidate, time.time())
            push_activity("source", "source-copy",
                          [candidate.name], "move")
            # Iter 425: include byte size in duplicate toast (parity
            # w/ rest of byte-context arc). shutil.copy2 just landed
            # the new file so stat() should resolve.
            try:
                _dsz = candidate.stat().st_size
                _dbsz = f"  ({_format_bytes(_dsz)})" if _dsz > 0 else ""
            except OSError:
                _dbsz = ""
            _set_undo_toast(f"duplicated -> {candidate.name}{_dbsz}")
            SFX.drop()
        except OSError as e:
            _set_undo_toast(f"duplicate failed: {e}")
            SFX.click()

    def _execute_trash(self, src, name, col, rect):
        x1, y1, x2, y2 = rect
        # Iter 185: bonus files trashed alongside the main one.
        # Iter 202: same lock filter as _execute_move so a tag-batch trash
        # never sneaks a locked file into the recycle bin.
        # Iter 507: count locked-skipped same way as the move path
        # (Iter 506) so a late-lock mid-drag surfaces in the trash
        # confirmation toast too.
        _trash_locked_skipped = sum(
            1 for b in (self.grabbed_bonus or [])
            if b != src and b in self.locked)
        batch = [src] + [b for b in (self.grabbed_bonus or [])
                         if b != src and b.exists() and b not in self.locked]
        # Iter 410: capture batch bytes BEFORE send2trash drops the
        # paths from the filesystem so the confirmation toast can
        # report how much was reclaimed (parity w/ web 410 and the
        # cluster force-delete byte report from Iter 402).
        try:
            _trash_bytes_pre = sum(
                p.stat().st_size
                for p in batch
                if p.exists())
        except Exception:
            _trash_bytes_pre = 0
        trashed = []
        try:
            for s in batch:
                try:
                    send2trash.send2trash(str(s))
                    trashed.append(s)
                except Exception as e:
                    self.error_flash.append((f"trash failed: {e}", time.time()))
            if not trashed:
                return
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            self.parts.burst((cx, cy), col, n=60 + 6 * (len(trashed) - 1),
                             speed=9, direction=self.drag_vel)
            # Iter 212: per-file staggered flights so a multi-file trash
            # also reads as a cascade rather than a single chip.
            if len(trashed) == 1:
                push_flight(self.drag_pos, (cx, cy), col, trashed[0].name)
            else:
                for i, s in enumerate(trashed):
                    life = 0.46 + 0.06 * i
                    push_flight(self.drag_pos, (cx, cy), col, s.name, life=life)
            push_shockwave(self.drag_pos, col, r1=130, width=4)
            push_shockwave((cx, cy), col, r1=80, life=0.48, width=2)
            self.success_flash.append((name, time.time()))
            push_activity(src.parent.name, "trash",
                          [t.name for t in trashed], "trash")
            stats_bump("trash", len(trashed))
            SFX.trash()
            push_delta_badge(src.parent.name, -len(trashed))
            # Iter 410: confirmation toast naming bytes reclaimed.
            # Previously trash was visual-only at this level (toast
            # only on cancel paths); a confirmed destructive action
            # deserves the same audit trail as move dispatches.
            _bsz = (f" ({_format_bytes(_trash_bytes_pre)})"
                    if _trash_bytes_pre > 0 else "")
            _n = len(trashed)
            # Iter 507: append "(N locked skipped)" when the late-lock
            # filter dropped rows mid-drag (parity w/ move Iter 506).
            _lk_sfx = ""
            if _trash_locked_skipped > 0:
                _was = ("row" if _trash_locked_skipped == 1
                        else "rows")
                _lk_sfx = (
                    f"  ({_trash_locked_skipped} locked {_was} "
                    f"skipped)")
            _set_undo_toast(
                f"trashed {_n} file" + ("" if _n == 1 else "s")
                + _bsz + _lk_sfx)
            self.refresh()
            if len(trashed) > 1:
                self.tagged.clear()
        finally:
            self.grabbed_bonus = []

    @staticmethod
    def _pinch_pos(hand):
        if hand is None:
            return None
        return ((hand.tip[0] + hand.thumb[0]) // 2,
                (hand.tip[1] + hand.thumb[1]) // 2)

    def _flick_target(self, drop_pos, vel, from_name):
        """Pick a cluster along the release-velocity vector when the drop
        landed in dead space. Mirrors web Iter 50 flick logic.

        Returns the matching (name, col, kind, rect) tuple or None.
        Skips the from-cluster so a back-flick is a no-op."""
        if drop_pos is None or vel is None:
            return None
        vx, vy = vel
        speed = math.hypot(vx, vy)
        if speed < 6:                          # too slow
            return None
        nvx, nvy = vx / speed, vy / speed
        # Candidates: zone targets + the source rect (when grabbing from a zone)
        cands = []
        for (name, col, kind, (zx1, zy1, zx2, zy2)) in self._target_rects():
            cands.append((name, col, kind, (zx1, zy1, zx2, zy2),
                          (zx1 + zx2) // 2, (zy1 + zy2) // 2))
        if from_name not in (None, "source"):
            sx1, sy1, sx2, sy2 = self.SOURCE_RECT
            cands.append(("source", C["accent"], "move",
                          (sx1, sy1, sx2, sy2),
                          (sx1 + sx2) // 2, (sy1 + sy2) // 2))
        # Iter 238: gaze tie-break. If gaze is active and fresh, give
        # candidates near where the user is looking a small score
        # bonus. NOT enough to override a clearly-aimed flick (cos_a
        # weight is 2x the diag bias), but enough to disambiguate when
        # velocity points BETWEEN two clusters — the user looking left
        # means 'I meant the left one'. Correction, not control.
        gaze_xy = None
        if (_GAZE.enabled and _GAZE.pos is not None
                and time.time() - _GAZE.last_update_t <= _GAZE.STALE_SEC):
            gaze_xy = _GAZE.pos
        best = None
        best_score = -1e9
        for (name, col, kind, rect, cx, cy) in cands:
            if name == from_name:
                continue
            dx = cx - drop_pos[0]
            dy = cy - drop_pos[1]
            dist_ = math.hypot(dx, dy)
            if dist_ < 1:
                continue
            cos_a = (dx * nvx + dy * nvy) / dist_
            if cos_a < 0.7:                    # > 45 deg off
                continue
            score = cos_a * 2 - dist_ / 1000
            if gaze_xy is not None:
                gd = math.hypot(cx - gaze_xy[0], cy - gaze_xy[1])
                # 0..0.4 bonus; 0 at gaze-distance >= W, ~0.4 at gaze on cluster.
                gaze_bonus = 0.4 * max(0.0, 1.0 - gd / float(W))
                score += gaze_bonus
            if score > best_score:
                best_score = score
                best = (name, col, kind, rect)
        return best

    def update(self, hands, pinch_state):
        # Iter 388: one-shot announce on first FILES entry per session
        # when user-drawn clusters (Iter 298) were restored from
        # _PREFS at module load. Makes the persistence feature
        # discoverable without needing to delete and redraw to test.
        global _USER_CLUSTERS_RESTORED_ANNOUNCED
        if (not _USER_CLUSTERS_RESTORED_ANNOUNCED
                and _USER_CLUSTERS_RESTORED_COUNT > 0):
            _n = _USER_CLUSTERS_RESTORED_COUNT
            _set_undo_toast(
                f"restored {_n} custom cluster"
                + ("" if _n == 1 else "s"))
            _USER_CLUSTERS_RESTORED_ANNOUNCED = True
        # PinchState already keys hysteresis state per hand label; call once per hand.
        pinch = {"Left": pinch_state.update(hands["Left"]),
                 "Right": pinch_state.update(hands["Right"])}
        pos = {h: self._pinch_pos(hands[h]) for h in ("Left", "Right")}

        # Iter 301: CLUSTER-DRAW hand driver. When + has armed
        # cluster-draw mode, a pinch in empty space (no source card,
        # no existing zone hit) becomes the rectangle pen. The hand
        # that started it owns the draw until release; the other hand
        # is ignored so two hands can't fight over the rect.
        if _CLUSTER_DRAW["armed"] or _CLUSTER_DRAW["drawing"]:
            if not _CLUSTER_DRAW["drawing"]:
                for lab in ("Right", "Left"):
                    if not pinch[lab] or pos[lab] is None:
                        continue
                    p = pos[lab]
                    # Skip if pinch landed on a source card or any
                    # existing target zone — those mean grab/dispatch.
                    hit_path, _origin = self._hit_test_grab(p)
                    if hit_path is not None:
                        continue
                    in_zone = False
                    for (_n, _c, _k, (zx1, zy1, zx2, zy2)) \
                            in self._target_rects():
                        if zx1 <= p[0] <= zx2 and zy1 <= p[1] <= zy2:
                            in_zone = True
                            break
                    if in_zone:
                        continue
                    # Also skip source-panel area entirely so the user
                    # doesn't accidentally draw over the panel chrome.
                    sx1, sy1, sx2, sy2 = self.SOURCE_RECT
                    if sx1 <= p[0] <= sx2 and sy1 <= p[1] <= sy2:
                        continue
                    _CLUSTER_DRAW["drawing"] = True
                    _CLUSTER_DRAW["drawing_hand"] = lab
                    _CLUSTER_DRAW["start"] = (int(p[0]), int(p[1]))
                    _CLUSTER_DRAW["end"] = (int(p[0]), int(p[1]))
                    break
            else:
                lab = _CLUSTER_DRAW["drawing_hand"]
                if hands.get(lab) is None:
                    # Lost the hand mid-draw — cancel without committing.
                    _CLUSTER_DRAW["drawing"] = False
                    _CLUSTER_DRAW["armed"] = False
                    _CLUSTER_DRAW["start"] = None
                    _CLUSTER_DRAW["end"] = None
                    _CLUSTER_DRAW["drawing_hand"] = None
                elif pinch[lab] and pos[lab] is not None:
                    p = pos[lab]
                    _CLUSTER_DRAW["end"] = (int(p[0]), int(p[1]))
                else:
                    # Pinch released → finalize.
                    # Iter 382: when finalize actually creates a new
                    # cluster (not a too-small reject), burst at its
                    # center so the "born" event reads visually as
                    # well as via the toast.
                    _before = len(_USER_CLUSTERS)
                    _cluster_draw_finalize()
                    if len(_USER_CLUSTERS) > _before:
                        _new = _USER_CLUSTERS[-1]
                        _r = _new["rect"]
                        try:
                            self.parts.burst(
                                ((_r[0] + _r[2]) // 2,
                                 (_r[1] + _r[3]) // 2),
                                _new["color"], n=30, speed=6)
                        except Exception:
                            pass
            # While actively drawing, swallow this update so the grab
            # logic below doesn't ALSO try to interpret the pinch.
            if _CLUSTER_DRAW["drawing"]:
                return None

        # Iter 214: external-change poll on FILES_SOURCE. Runs every
        # _disk_poll_interval seconds; if the set of names on disk
        # differs from the cached source_files, push a refresh + log
        # the new arrivals as 'external -> source' so the audit trail
        # records where they came from (Explorer, terminal mv, sync app).
        # Iter 215: also pick up REMOVALS — if a file vanishes
        # externally (Explorer delete, terminal mv to another folder)
        # the cached row would otherwise linger. Refresh on any disk-
        # cache mismatch, only log added (removed files don't get an
        # 'external' breadcrumb since they may have legitimately been
        # moved by another tool and we don't know where).
        now_t = time.time()
        if now_t - self._disk_poll_t >= self._disk_poll_interval:
            self._disk_poll_t = now_t
            try:
                disk = {p.name for p in FILES_SOURCE.iterdir() if p.is_file()}
                cached = {p.name for p in self.source_files}
                added = sorted(disk - cached)
                removed = sorted(cached - disk)
                if added or removed:
                    self.refresh()
                    if added:
                        try:
                            push_activity("external", "source",
                                          added, "move")
                        except Exception:
                            pass
                        # Iter 427: byte total for the externally-
                        # added files — extends byte-context arc to
                        # cv2's disk-poll arrival path (web's drag-
                        # import has had this since Iter 414).
                        try:
                            _added_bytes = sum(
                                (FILES_SOURCE / _n).stat().st_size
                                for _n in added
                                if (FILES_SOURCE / _n).exists())
                        except Exception:
                            _added_bytes = 0
                        _abs = (f", {_format_bytes(_added_bytes)}"
                                if _added_bytes > 0 else "")
                        _set_undo_toast(
                            f"external: {len(added)} new file"
                            + ("" if len(added) == 1 else "s")
                            + _abs)
                    elif removed:
                        _set_undo_toast(
                            f"external: {len(removed)} file"
                            + ("" if len(removed) == 1 else "s")
                            + " removed")
            except OSError:
                pass

        # Source-panel edge scroll (mirrors the drill modal from Iter 18 and
        # the web Files scroll from Iter 20). Runs every frame regardless of
        # grab state. Index finger inside the top/bottom 12% of SOURCE_RECT
        # scrolls the source list.
        sx1, sy1, sx2, sy2 = self.SOURCE_RECT
        _files, max_rows, _top = self._source_visible_window()
        total = len(self.source_files)
        max_top = max(0, total - max_rows)
        scroll_rate = 0.0
        for h in ("Right", "Left"):
            hh = hands[h]
            if hh is None or not hh.is_point or pinch[h]:
                continue
            fx, fy = hh.tip
            if not (sx1 <= fx <= sx2 and sy1 <= fy <= sy2):
                continue
            norm = (fy - sy1) / max(1, (sy2 - sy1))   # 0..1
            if norm < 0.12:
                scroll_rate = -(0.12 - norm) / 0.12 * 12.0
                break
            if norm > 0.88:
                scroll_rate = +(norm - 0.88) / 0.12 * 12.0
                break
        self.source_scroll_f += scroll_rate * (1.0 / 60.0)
        self.source_scroll_f = max(0.0, min(float(max_top), self.source_scroll_f))
        self.source_scroll = int(self.source_scroll_f)

        # --- pending trash confirmation takes precedence over everything ---
        if self.pending_trash is not None:
            path, (name, col, kind, rect), start_t, confirm_hand = self.pending_trash
            ch = hands[confirm_hand]
            elapsed = time.time() - start_t
            if ch is not None and ch.is_fist:
                self._execute_trash(path, name, col, rect)
                self.pending_trash = None
            elif ch is not None and ch.is_palm:
                # Iter 131: surface cancel/timeout reasons so the
                # confirmation modal doesn't just vanish silently.
                self.pending_trash = None
                _set_undo_toast("trash cancelled (palm)")
                SFX.click()
            elif elapsed > TRASH_CONFIRM_SEC:
                self.pending_trash = None
                _set_undo_toast("trash cancelled (timeout)")
            for h in ("Left", "Right"):
                self.last_pinch[h] = pinch[h]
            return pos["Right"] or pos["Left"]

        # Iter 188: LASSO intercept — when armed, the pinch gesture writes
        # a polygon instead of starting a grab. Runs BEFORE the normal grab
        # block so the same pinch doesn't try to pick up a file. Uses the
        # index fingertip (more precise than pinch midpoint) of whichever
        # hand starts the pinch; that hand stays "the writer" until release.
        if self.lasso_active or self.lasso_drawing:
            # Lasso ignores any active grab — cancel it if one snuck in.
            self.grabbed_path = None
            self.grabbed_from = None
            self.drag_pos = None
            if not self.lasso_drawing:
                for h in ("Right", "Left"):
                    if pinch[h] and not self.last_pinch[h] and hands[h] is not None:
                        self.lasso_drawing = True
                        self.lasso_hand = h
                        self.lasso_points = [hands[h].tip]
                        break
            elif self.lasso_drawing and self.lasso_hand is not None:
                lh = hands[self.lasso_hand]
                if pinch[self.lasso_hand] and lh is not None:
                    # Append fingertip when it has moved enough — throttles
                    # by squared-distance ≥ 36px so jitter doesn't pile up
                    # near-duplicate samples.
                    last = self.lasso_points[-1] if self.lasso_points else None
                    tip = lh.tip
                    if last is None or (
                            (tip[0] - last[0]) ** 2 + (tip[1] - last[1]) ** 2
                            >= 36):
                        self.lasso_points.append(tip)
                else:
                    # Pinch released — commit the polygon.
                    self._commit_lasso()
            for h in ("Left", "Right"):
                self.last_pinch[h] = pinch[h]
            return pos["Right"] or pos["Left"]

        # --- start a grab on a fresh pinch from either hand (right wins ties) ---
        if self.grabbed_path is None:
            for h in ("Right", "Left"):
                if pinch[h] and not self.last_pinch[h] and pos[h] is not None:
                    p, origin = self._hit_test_grab(pos[h])
                    if p is not None:
                        # Iter 200: locked files refuse the grab outright.
                        # The dispatch never starts so no flick, no trash,
                        # no flight — protect-then-confirm by design.
                        if p in self.locked:
                            _set_undo_toast(
                                "locked - press Y to unlock")
                            SFX.click()
                            break
                        self.grabbed_path = p
                        self.grabbed_from = origin
                        self.grabbed_by = h
                        self.drag_pos = pos[h]
                        self.drag_vel = None
                        # Iter 220: stamp grab start so the active-grab
                        # block can detect a TWO-PINCH DUPLICATE within
                        # DUP_WINDOW_SEC of this moment.
                        self._grab_start_t = time.time()
                        # Iter 185: tag-batch resolution at grab time.
                        # If the grabbed file is part of the tagged set AND
                        # we're grabbing from source, carry every other
                        # tagged file along for the ride. Otherwise the
                        # grab dismisses the selection (desktop-file-manager
                        # convention — clicking outside the selection
                        # clears it).
                        if origin == "source" and p in self.tagged:
                            # Iter 202: exclude locked tagged files from
                            # the bonus batch so they don't ride along on
                            # an unlocked grab. The lock layer protects
                            # at grab time; this keeps it consistent for
                            # multi-file dispatch too.
                            self.grabbed_bonus = [t for t in self.tagged
                                                  if t != p
                                                  and t.exists()
                                                  and t not in self.locked]
                        else:
                            self.tagged.clear()
                            self.grabbed_bonus = []
                        break

        # --- still grabbing: identity-track the grab hand by proximity ---
        elif self.grabbed_path is not None:
            # Iter 220: TWO-PINCH DUPLICATE detection. If the OTHER hand
            # fresh-pinches on the same source file within DUP_WINDOW_SEC
            # of this grab starting, cancel the grab and copy the file
            # instead. 'Two hands say YES' confirmation gesture.
            grab_age = time.time() - self._grab_start_t
            if (grab_age < self.DUP_WINDOW_SEC
                    and self.grabbed_from == "source"
                    and self.grabbed_by in ("Left", "Right")):
                other = "Right" if self.grabbed_by == "Left" else "Left"
                if (pinch[other] and not self.last_pinch[other]
                        and pos[other] is not None):
                    p2, o2 = self._hit_test_grab(pos[other])
                    if p2 == self.grabbed_path and o2 == "source":
                        # Cancel the grab; duplicate the file.
                        duped = self.grabbed_path
                        self.grabbed_path = None
                        self.grabbed_from = None
                        self.grabbed_by = None
                        self.drag_pos = None
                        self.drag_vel = None
                        self.grabbed_bonus = []
                        self._execute_duplicate(duped)
                        # Update last_pinch so the duplicate gesture
                        # doesn't immediately re-trigger a new grab.
                        for h in ("Left", "Right"):
                            self.last_pinch[h] = pinch[h]
                        return pos["Right"] or pos["Left"]
            # Iter 235: HAND-OFF arming. After the DUP window has passed
            # (so a near-simultaneous double pinch doesn't accidentally
            # arm a hand-off), if the OTHER hand fresh-pinches close to
            # the current drag_pos, remember the arm time. When the
            # grabbing hand later releases pinch, the release-handler
            # below transfers the grab instead of dispatching.
            if (grab_age >= self.DUP_WINDOW_SEC
                    and self.grabbed_by in ("Left", "Right")
                    and self.drag_pos is not None):
                other = "Right" if self.grabbed_by == "Left" else "Left"
                if (pinch[other] and not self.last_pinch[other]
                        and pos[other] is not None):
                    d = math.hypot(pos[other][0] - self.drag_pos[0],
                                   pos[other][1] - self.drag_pos[1])
                    if d <= self.HANDOFF_RADIUS_PX:
                        self._handoff_state = {
                            "other_hand": other,
                            "armed_t": time.time(),
                        }
                # If the other hand stops pinching, clear arming.
                if (self._handoff_state
                        and self._handoff_state["other_hand"] == other
                        and not pinch[other]):
                    self._handoff_state = None
                # Expire stale arming after the window.
                if (self._handoff_state and
                        time.time() - self._handoff_state["armed_t"]
                        > self.HANDOFF_WINDOW_SEC):
                    self._handoff_state = None
            cands = [hands[h] for h in ("Left", "Right") if hands[h] is not None]
            if not cands:
                # No hand visible at all -> grace; keep grab alive briefly
                self.lost_frames += 1
                if self.lost_frames > self.LOST_TOLERANCE:
                    self.grabbed_path = None
                    self.grabbed_from = None
                    self.grabbed_by = None
                    self.drag_pos = None
                    self.lost_frames = 0
            else:
                anchor = self.drag_pos
                grab_hand = (min(cands, key=lambda h: dist(self._pinch_pos(h), anchor))
                             if anchor is not None else cands[0])
                gpos = self._pinch_pos(grab_hand)
                # >350px jump from last pos = almost certainly a different
                # physical hand. Treat as lost.
                if anchor is not None and dist(gpos, anchor) > 350:
                    self.lost_frames += 1
                    if self.lost_frames > self.LOST_TOLERANCE:
                        self.grabbed_path = None
                        self.grabbed_from = None
                        self.grabbed_by = None
                        self.drag_pos = None
                        self.lost_frames = 0
                else:
                    self.lost_frames = 0
                    # Update visual "grabbed_by" label to whichever side the
                    # tracked hand is on now (so HUD stays honest).
                    self.grabbed_by = grab_hand.label
                    if grab_hand.pinch_ratio < pinch_state.off:
                        # still pinching -> continue dragging + track motion vector
                        if self.drag_pos is not None:
                            ndx = gpos[0] - self.drag_pos[0]
                            ndy = gpos[1] - self.drag_pos[1]
                            vx, vy = self.drag_vel or (0.0, 0.0)
                            self.drag_vel = (vx * 0.7 + ndx * 0.3, vy * 0.7 + ndy * 0.3)
                        self.drag_pos = gpos
                        self.parts.trail(gpos, C["accent"], n=1)
                    else:
                        # pinch released (already passed PinchState's release
                        # dwell since pinch_state.update was called above)
                        if not pinch_state.active.get(grab_hand.label, False):
                            # Iter 235: HAND-OFF intercept. If the other
                            # hand is currently pinching AND we armed
                            # within the window, transfer the grab to
                            # the other hand instead of dispatching.
                            ho = self._handoff_state
                            if (ho is not None
                                    and pinch[ho["other_hand"]]
                                    and pos[ho["other_hand"]] is not None
                                    and time.time() - ho["armed_t"]
                                    <= self.HANDOFF_WINDOW_SEC):
                                new_hand = ho["other_hand"]
                                self.grabbed_by = new_hand
                                self.drag_pos = pos[new_hand]
                                self.drag_vel = None
                                # Reset grab_start_t so DUP doesn't
                                # re-trigger on the new hand and
                                # cancel arming for the next round.
                                self._grab_start_t = time.time()
                                self._handoff_state = None
                                _set_undo_toast(
                                    f"hand-off -> {new_hand}")
                                SFX.click()
                                # Particle ring at the transfer point
                                # so the user sees the baton change.
                                try:
                                    self.parts.burst(
                                        self.drag_pos, C["accent"],
                                        n=14, speed=4)
                                except Exception:
                                    pass
                                # Keep last_pinch in sync so the next
                                # frame doesn't think the new hand
                                # just fresh-pinched.
                                for h in ("Left", "Right"):
                                    self.last_pinch[h] = pinch[h]
                                return pos["Right"] or pos["Left"]
                            drop = self.drag_pos
                            confirm_hand = "Left" if grab_hand.label == "Right" else "Right"
                            handled = False
                            if drop is not None:
                                for name, col, kind, zone_rect in self._target_rects():
                                    if self._hit(zone_rect, drop):
                                        if kind == "trash":
                                            self.pending_trash = (self.grabbed_path,
                                                                  (name, col, kind, zone_rect),
                                                                  time.time(), confirm_hand)
                                            SFX.click()  # Iter 133: arm cue
                                        elif name != self.grabbed_from:
                                            self._execute_move(self.grabbed_path, name, col, zone_rect)
                                        else:
                                            # Iter 403: direct drop on
                                            # the same cluster the file
                                            # came from — surface a
                                            # toast so the no-op isn't
                                            # silent (Iter 395's
                                            # _execute_move guard never
                                            # fires here since the
                                            # elif gates _execute_move
                                            # out entirely). Parity w/
                                            # web 395 same-cluster path.
                                            _set_undo_toast(
                                                f"already in {name}")
                                            SFX.click()
                                        handled = True
                                        break
                                if not handled and self._hit(self.SOURCE_RECT, drop):
                                    if self.grabbed_from not in (None, "source"):
                                        self._execute_move(self.grabbed_path, "source",
                                                           C["accent"], self.SOURCE_RECT)
                                        handled = True
                                    elif self.grabbed_from == "source":
                                        # Iter 404: source-grab released on
                                        # source rect — toast for symmetry
                                        # with Iter 403 same-cluster zone
                                        # handling so a self-drop never
                                        # falls through to a silent grab
                                        # cancel.
                                        _set_undo_toast("already in source")
                                        SFX.click()
                                        handled = True
                                # Flick fallback: ONLY when the release landed
                                # in dead space (no zone hit). Releasing on the
                                # source-of-grab cancels the dispatch cleanly
                                # without the flick stealing the file (Iter 64).
                                if not handled:
                                    flicked = self._flick_target(drop, self.drag_vel,
                                                                 self.grabbed_from)
                                    if flicked is not None:
                                        fname, fcol, fkind, frect = flicked
                                        if fkind == "trash":
                                            self.pending_trash = (self.grabbed_path,
                                                                  (fname, fcol, fkind, frect),
                                                                  time.time(), confirm_hand)
                                            SFX.click()  # Iter 133: arm cue
                                        else:
                                            self._execute_move(self.grabbed_path, fname,
                                                               fcol, frect)
                            self.grabbed_path = None
                            self.grabbed_from = None
                            self.grabbed_by = None
                            self.drag_pos = None
                            self.lost_frames = 0

        for h in ("Left", "Right"):
            self.last_pinch[h] = pinch[h]
        return pos["Right"] or pos["Left"]

    def draw(self, img, hands, pinch_pos):
        # SOURCE panel — also a drop target when carrying a file from a folder.
        src_hover = (self.drag_pos is not None
                     and self.grabbed_from not in (None, "source")
                     and self._hit(self.SOURCE_RECT, self.drag_pos))
        panel(img, (self.SOURCE_RECT[0], self.SOURCE_RECT[1]),
              (self.SOURCE_RECT[2], self.SOURCE_RECT[3]),
              alpha=0.85 if src_hover else 0.78)
        if src_hover:
            rounded_rect(img, (self.SOURCE_RECT[0] + 2, self.SOURCE_RECT[1] + 2),
                         (self.SOURCE_RECT[2] - 2, self.SOURCE_RECT[3] - 2),
                         C["accent"], radius=14, thickness=3)
        text(img, "SOURCE", (32, 108), 0.6, C["fg"], 2)
        # Iter 120 / 122: subtitle uses the same cluster_count_subtitle()
        # helper as the target zones, so the SOURCE panel reads consistently
        # ("12.3 MB · 8 files · 3m") and inherits the existing
        # _CLUSTER_BYTES_CACHE / _CLUSTER_MTIME_CACHE invalidation logic
        # instead of carrying its own one-off cache.
        # Iter 180: when a filter is active the subtitle also shows the
        # match count so the user knows how aggressively the buffer narrowed
        # the list ("3 / 28 match 'rep'").
        if self.filter:
            n_match = len(self.visible_source_files())
            n_total = len(self.source_files)
            sub = f"{n_match} / {n_total} match '{self.filter}'"
        else:
            sub = cluster_count_subtitle(self.source_files)
        # Iter 277: scale font by the bounce factor so the subtitle
        # springs when files arrive / leave source. Bounce uses the
        # underlying source count even when the filter caption is
        # being rendered, so a fresh arrival still feels visceral
        # while filtered.
        _bs = _cluster_bounce_scale("source", len(self.source_files))
        text(img, sub, (32, 128), 0.40 * _bs, C["muted"], 1)
        # Sort mode badge on the right of the source header.
        # Iter 461: append a direction arrow so the badge is self-
        # explanatory ('sort size v' = descending = largest first,
        # 'sort name ^' = ascending A-Z). cv2 limited to ASCII glyphs
        # in putText so "^" / "v" are the readable stand-ins for the
        # web's true ↑ / ↓. The X-key toast already announces the
        # direction (Iter 390); this surfaces it at-rest too.
        _sort_arrow = "^" if self.sort_mode == "name" else "v"
        sort_label = f"sort {self.sort_mode} {_sort_arrow}"
        (sw, _), _ = cv2.getTextSize(sort_label, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
        text(img, sort_label,
             (self.SOURCE_RECT[2] - 14 - sw, 108),
             0.42, (124, 208, 255), 1)
        # Iter 180: filter chip — appears as a thin accent pill below the
        # SOURCE header. Caret blinks while filter_active so it reads as
        # a live text input. Always visible while a buffer exists so the
        # user can see they're in a narrowed view even after Enter-commit.
        if self.filter or self.filter_active:
            caret = "_" if (self.filter_active and (int(time.time() * 2) % 2 == 0)) else ""
            # Iter 456: append live "(N/M)" narrowing count after caret
            # when filter has text, so user sees how many rows survived
            # the filter without scanning the panel. Skipped when buffer
            # empty (input just opened) since N==M would be noise. The
            # _zero_match amber already covers N=0; this surfaces the
            # positive case mid-type so 12-of-47 reads at a glance.
            # Iter 491: also skip when N == M (a typed filter that
            # happens to match every row carries no narrowing info, so
            # suppressing reduces visual clutter mid-type).
            if self.filter:
                _ftot = len(self.source_files)
                _fvis = len(self.visible_source_files())
                if _fvis != _ftot:
                    chip_text = (f"filter: {self.filter}{caret} "
                                 f"({_fvis}/{_ftot})")
                else:
                    chip_text = f"filter: {self.filter}{caret}"
            else:
                chip_text = f"filter: {self.filter}{caret}"
            (cw_t, _), _ = cv2.getTextSize(chip_text, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
            chip_pad = 10
            chip_x1 = self.SOURCE_RECT[2] - 14 - cw_t - chip_pad * 2
            chip_y1 = 132
            chip_x2 = self.SOURCE_RECT[2] - 14
            chip_y2 = chip_y1 + 22
            rounded_rect(img, (chip_x1, chip_y1), (chip_x2, chip_y2),
                         (30, 28, 44), radius=6, thickness=-1)
            # Iter 412: turn the chip amber when the filter matches
            # nothing so typing-into-emptiness reads as a state
            # rather than ambiguous silence. Parity-ready w/ web's
            # filter-zero "no matches for X" placeholder (Iter 170).
            _zero_match = (self.filter
                           and len(self.visible_source_files()) == 0)
            if _zero_match:
                chip_col = (60, 200, 240)   # amber (BGR), warn-tone
            elif self.filter_active:
                chip_col = C["accent"]
            else:
                chip_col = (124, 208, 255)
            rounded_rect(img, (chip_x1, chip_y1), (chip_x2, chip_y2),
                         chip_col, radius=6, thickness=1)
            text(img, chip_text, (chip_x1 + chip_pad, chip_y1 + 16),
                 0.42, chip_col, 1)
        # Iter 159: only show the "drop here to return" hint while a file is
        # actually being carried — when idle it was reading like a permanent
        # instruction even though there's nothing to drop.
        if self.drag_pos is not None and self.grabbed_from not in (None, "source"):
            text(img, ("<-- drop to return" if src_hover else "drop here to return"),
                 (32, self.SOURCE_RECT[3] - 14), 0.42,
                 C["accent"] if src_hover else C["muted"])
        # Iter 199: resolve the timeline-scrubber threshold once per
        # frame so each source row can dim itself if older than the cutoff.
        scrub_threshold = self._timeline_threshold()
        # Iter 297: pre-compute "hovered card's sha + path" so the
        # per-card loop can draw a dashed amber outline on byte-equal
        # siblings. Parity with web Iter 296. Cheap: one hit-test +
        # one dict lookup. Skipped when carrying or no hand tips,
        # and when the dup set is empty.
        hover_dup_sha = None
        hover_dup_path = None
        if (self.grabbed_path is None
                and _dup_sha_set_lazy()):
            tips = []
            for lab in ("Left", "Right"):
                h = hands.get(lab) if hands else None
                if h is not None and getattr(h, "tip", None) is not None:
                    tips.append(h.tip)
            for tip in tips:
                for hp, rect in self._card_rects():
                    if self._hit(rect, tip):
                        sh = _LAN_SHARE.file_shas.get(hp.name)
                        if sh and sh in _dup_sha_set_lazy():
                            hover_dup_sha = sh
                            hover_dup_path = hp
                        break
                if hover_dup_path is not None:
                    break
        for p, (x1, y1, x2, y2) in self._card_rects():
            is_drag = (self.grabbed_path == p and self.grabbed_from == "source")
            is_tagged = p in self.tagged
            is_locked = p in self.locked
            col = C["panelHi"] if is_drag else (50, 46, 64)
            rounded_rect(img, (x1, y1), (x2, y2), col, radius=10, thickness=-1)
            # Iter 297: outline byte-equal siblings of the hovered
            # dup-marked card with a dashed amber ring so the user
            # sees the whole content-equivalence cluster at once.
            # OpenCV has no native dashed-rect primitive; we
            # approximate with cv2.line segments on the four sides.
            if (hover_dup_sha is not None and p is not hover_dup_path
                    and _LAN_SHARE.file_shas.get(p.name) == hover_dup_sha):
                col_dash = (124, 214, 255)   # accent-blue
                seg_len, gap_len = 6, 4
                period = seg_len + gap_len
                # Top + bottom (horizontal dashes).
                for xx in range(x1 + 2, x2 - 2, period):
                    cv2.line(img, (xx, y1 + 1),
                             (min(xx + seg_len, x2 - 2), y1 + 1),
                             col_dash, 1, cv2.LINE_AA)
                    cv2.line(img, (xx, y2 - 1),
                             (min(xx + seg_len, x2 - 2), y2 - 1),
                             col_dash, 1, cv2.LINE_AA)
                # Left + right (vertical dashes).
                for yy in range(y1 + 2, y2 - 2, period):
                    cv2.line(img, (x1 + 1, yy),
                             (x1 + 1, min(yy + seg_len, y2 - 2)),
                             col_dash, 1, cv2.LINE_AA)
                    cv2.line(img, (x2 - 1, yy),
                             (x2 - 1, min(yy + seg_len, y2 - 2)),
                             col_dash, 1, cv2.LINE_AA)
            # Iter 220: brief yellow halo on a freshly-duplicated row so
            # the user sees which copy just appeared. Fades over 0.9s.
            if (self._dup_flash is not None
                    and self._dup_flash[0] == p):
                age = time.time() - self._dup_flash[1]
                if age < 0.9:
                    a = 1.0 - (age / 0.9)
                    overlay = img.copy()
                    rounded_rect(overlay, (x1, y1), (x2, y2),
                                 (60, 200, 240), radius=10, thickness=-1)
                    cv2.addWeighted(overlay, 0.35 * a, img,
                                    1 - 0.35 * a, 0, img)
                    rounded_rect(img, (x1 + 1, y1 + 1),
                                 (x2 - 1, y2 - 1),
                                 (60, 200, 240), radius=10, thickness=2)
                else:
                    self._dup_flash = None
            # Iter 249: green halo + expanding pulse for a row that just
            # arrived via LAN /upload. Distinct from the dup flash so
            # the user can tell "this just came in from a peer" apart
            # from "this is a local duplicate." Mirrors web Iter 248.
            tr = self._recv_flashes.get(p)
            if tr is not None:
                age_r = time.time() - tr
                if age_r < self.RECV_FLASH_SEC:
                    ar = 1.0 - (age_r / self.RECV_FLASH_SEC)
                    overlay = img.copy()
                    rounded_rect(overlay, (x1, y1), (x2, y2),
                                 (124, 255, 160), radius=10, thickness=-1)
                    cv2.addWeighted(overlay, 0.30 * ar, img,
                                    1 - 0.30 * ar, 0, img)
                    rounded_rect(img, (x1 + 1, y1 + 1),
                                 (x2 - 1, y2 - 1),
                                 (124, 255, 160), radius=10, thickness=2)
                    # Expanding outer pulse over the first 0.6s so the
                    # arrival reads from peripheral vision too.
                    if age_r < 0.6:
                        pr = age_r / 0.6
                        grow = int(6 + 14 * pr)
                        rounded_rect(img,
                                     (x1 - grow, y1 - grow),
                                     (x2 + grow, y2 + grow),
                                     (124, 255, 160),
                                     radius=10 + grow // 2,
                                     thickness=2)
                else:
                    self._recv_flashes.pop(p, None)
            # Iter 286: blue restore-from-undo halo. Distinct from the
            # green recv-flash so the user reads "this came back from
            # Z" apart from "this arrived from a peer." Same fade
            # life as recv (RECV_FLASH_SEC). Parity w/ web Iter 285.
            tu = _UNDO_FLASHES.get(("source", p.name))
            if tu is not None:
                age_u = time.time() - tu
                if age_u < _UNDO_FLASH_LIFE_SEC:
                    au = 1.0 - (age_u / _UNDO_FLASH_LIFE_SEC)
                    overlay = img.copy()
                    rounded_rect(overlay, (x1, y1), (x2, y2),
                                 (255, 214, 124), radius=10,
                                 thickness=-1)
                    cv2.addWeighted(overlay, 0.28 * au, img,
                                    1 - 0.28 * au, 0, img)
                    rounded_rect(img, (x1 + 1, y1 + 1),
                                 (x2 - 1, y2 - 1),
                                 (255, 214, 124), radius=10, thickness=2)
                    # Expanding outer pulse during the first 0.6s.
                    if age_u < 0.6:
                        pu = age_u / 0.6
                        grow_u = int(6 + 14 * pu)
                        rounded_rect(img,
                                     (x1 - grow_u, y1 - grow_u),
                                     (x2 + grow_u, y2 + grow_u),
                                     (255, 214, 124),
                                     radius=10 + grow_u // 2,
                                     thickness=2)
                else:
                    _UNDO_FLASHES.pop(("source", p.name), None)
            # Iter 200: lock badge — small padlock glyph on the right edge.
            # Renders BEFORE the tag ring so the tag ring overdraws the
            # corner cleanly when both are set.
            if is_locked:
                lock_x = x2 - 28
                lock_y = y1 + 18
                shackle_col = (180, 220, 255)
                # Padlock body
                rounded_rect(img, (lock_x, lock_y),
                             (lock_x + 14, lock_y + 12),
                             shackle_col, radius=2, thickness=-1)
                # Shackle (arc)
                cv2.ellipse(img, (lock_x + 7, lock_y),
                            (5, 5), 0, 180, 360,
                            shackle_col, 2, cv2.LINE_AA)
                # Keyhole dot
                cv2.circle(img, (lock_x + 7, lock_y + 6),
                           1, (20, 20, 20), -1, cv2.LINE_AA)
            # Iter 185: tagged-row outer ring + tag dot in the top-right
            # so multi-selection reads at a glance. Mirrors the web
            # Iter 175 strokeRound + tag badge.
            if is_tagged:
                rounded_rect(img, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1),
                             C["accent"], radius=10, thickness=2)
                cv2.circle(img, (x2 - 14, y1 + 14), 5, C["accent"], -1,
                           cv2.LINE_AA)
            ec = EXT_COLORS.get(p.suffix.lower(), (180, 180, 180))
            rounded_rect(img, (x1 + 10, y1 + 10), (x1 + 50, y2 - 10), ec, radius=6, thickness=-1)
            text(img, (p.suffix[1:] or "?").upper(), (x1 + 16, y1 + 38), 0.45, (20, 20, 20), 2, shadow=False)
            # Iter 195: dim the filename by age so the user can spot fresh
            # arrivals vs stale leftovers at a glance.
            # Iter 199: also dim further when the Timeline scrubber's
            # playhead is past this file's mtime — pairs with the strip
            # band so 'older than playhead' is read in two places at once.
            ab = self._age_brightness(p)
            scrub_dim = 1.0
            if scrub_threshold is not None:
                try:
                    if p.stat().st_mtime < scrub_threshold:
                        scrub_dim = 0.35
                except OSError:
                    pass
            name_col = tuple(int(c * ab * scrub_dim) for c in C["fg"])
            text(img, p.name, (x1 + 62, y1 + 26), 0.52, name_col)
            text(img, file_size_str(p), (x1 + 62, y1 + 46), 0.42, C["muted"])
            # Iter 273: pin badge — small amber star at the row's far
            # right edge so pinned rows read at a glance. Above the
            # padlock to avoid overlap (pin = vertical center, lock
            # = top-right). Parity w/ web Iter 272.
            if p.name in self.pinned:
                star_col = (124, 208, 255)  # accent
                # Use a filled circle + ring as a stylized star marker
                # (cv2 has no native star primitive and a text glyph
                # would inherit the body font weirdly).
                cv2.circle(img, (x2 - 18, y2 - 18), 5, star_col, -1,
                           cv2.LINE_AA)
                cv2.circle(img, (x2 - 18, y2 - 18), 8, star_col, 1,
                           cv2.LINE_AA)
            # Iter 284: BEAM-verified badge. Files that arrived via
            # LAN /upload with a matching X-Content-SHA256 (Iter 281
            # verification) get a small green ✓ at the top-right of
            # the card — sits above the pin marker so a verified-and-
            # pinned row carries both. Parity w/ web Iter 283.
            try:
                if p.name in _LAN_SHARE.verified_names:
                    text(img, "v", (x2 - 22, y1 + 22),
                         0.5, (124, 255, 160), 2, shadow=False)
            except Exception:
                pass
            # Iter 293: dup-sibling badge. Source cards whose sha is
            # shared by at least one other source row get a small
            # amber "=" glyph (cv2 has limited glyph support; "=" is
            # the closest scannable stand-in for the web's "≡").
            # Pulls sha from _LAN_SHARE.file_shas (populated by the
            # do_POST + idle backfill paths). Parity w/ web Iter 292.
            try:
                sh = _LAN_SHARE.file_shas.get(p.name)
                if sh and sh in _dup_sha_set_lazy():
                    text(img, "=", (x2 - 22, y1 + 44),
                         0.55, (124, 214, 255), 2, shadow=False)
            except Exception:
                pass
        # Iter 185: tag-count badge in the source header (right side, beside
        # the sort/filter chips) so the active tagged-batch size is always
        # visible even when the user has scrolled past the tagged rows.
        # Iter 219: also a LOCK count chip on the right of the tagged chip
        # so the user can confirm how many locked files are in source at
        # a glance — particularly useful when AUTO-LOCK has just kicked
        # in for a freshly-arrived .env / .key.
        chip_x = self.SOURCE_RECT[0] + 24
        if self.tagged:
            # Iter 458: append byte total to the tagged chip so user
            # sees batch-dispatch impact ("+5 tagged · 4.2 MB") without
            # scanning rows — extends byte-context arc to the badge
            # layer (commit/dispatch toasts already carry it; this
            # surfaces it pre-action). Quiet skip when any meta missing
            # (matches the standard guard elsewhere). Parity w/ web.
            try:
                _tb = 0
                _tb_ok = True
                for _tp in self.tagged:
                    try:
                        _tb += _tp.stat().st_size
                    except Exception:
                        _tb_ok = False
                        break
                _tb_sfx = (f" * {_format_bytes(_tb)}"
                           if _tb_ok and _tb > 0 else "")
            except Exception:
                _tb_sfx = ""
            tag_label = f"+{len(self.tagged)} tagged{_tb_sfx}"
            (tw, _), _ = cv2.getTextSize(tag_label, cv2.FONT_HERSHEY_DUPLEX,
                                         0.40, 1)
            tag_x1 = chip_x
            tag_y1 = 132
            tag_x2 = tag_x1 + tw + 18
            tag_y2 = tag_y1 + 22
            rounded_rect(img, (tag_x1, tag_y1), (tag_x2, tag_y2),
                         (28, 40, 50), radius=6, thickness=-1)
            rounded_rect(img, (tag_x1, tag_y1), (tag_x2, tag_y2),
                         C["accent"], radius=6, thickness=1)
            text(img, tag_label, (tag_x1 + 9, tag_y1 + 16),
                 0.40, C["accent"], 1)
            chip_x = tag_x2 + 8
        if self.locked:
            lk_label = f"{len(self.locked)} locked"
            (lw, _), _ = cv2.getTextSize(lk_label, cv2.FONT_HERSHEY_DUPLEX,
                                         0.40, 1)
            lk_x1 = chip_x
            lk_y1 = 132
            lk_x2 = lk_x1 + lw + 26   # extra room for a tiny padlock glyph
            lk_y2 = lk_y1 + 22
            warn_col = (60, 200, 240)  # amber, same as DUPLICATE warning
            rounded_rect(img, (lk_x1, lk_y1), (lk_x2, lk_y2),
                         (28, 40, 50), radius=6, thickness=-1)
            rounded_rect(img, (lk_x1, lk_y1), (lk_x2, lk_y2),
                         warn_col, radius=6, thickness=1)
            # Tiny padlock to the left of the count.
            lg_x = lk_x1 + 8
            lg_y = lk_y1 + 8
            rounded_rect(img, (lg_x, lg_y + 3),
                         (lg_x + 8, lg_y + 12),
                         warn_col, radius=1, thickness=-1)
            cv2.ellipse(img, (lg_x + 4, lg_y + 3),
                        (3, 3), 0, 180, 360,
                        warn_col, 1, cv2.LINE_AA)
            text(img, lk_label, (lk_x1 + 20, lk_y1 + 16),
                 0.40, warn_col, 1)
            chip_x = lk_x2 + 8
        # Iter 352: pinned-count chip. Matches the tag / lock chip
        # layout above so all three "selection state" counts sit on
        # the same row. Star glyph (Iter 273 pin marker) plus count
        # — "* 3 pinned". Skipped when no rows are pinned to keep
        # the header uncluttered.
        if self.pinned:
            pin_n = 0
            # Iter 459: also sum bytes of live pinned rows so the chip
            # reads '* 3 pinned * 4.2 MB' — extends Iter 458 byte-
            # context arc to the pinned badge. Quiet skip on any stat
            # failure (standard guard). Parity w/ web.
            _pb = 0
            _pb_ok = True
            for _pp in self.source_files:
                if _pp.name in self.pinned:
                    pin_n += 1
                    if _pb_ok:
                        try:
                            _pb += _pp.stat().st_size
                        except Exception:
                            _pb_ok = False
            if pin_n:
                _pb_sfx = (f" * {_format_bytes(_pb)}"
                           if _pb_ok and _pb > 0 else "")
                pin_label = f"* {pin_n} pinned{_pb_sfx}"
                (pw, _), _ = cv2.getTextSize(
                    pin_label, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
                pn_x1 = chip_x
                pn_y1 = 132
                pn_x2 = pn_x1 + pw + 18
                pn_y2 = pn_y1 + 22
                pin_col = (124, 208, 255)
                rounded_rect(img, (pn_x1, pn_y1), (pn_x2, pn_y2),
                             (28, 40, 50), radius=6, thickness=-1)
                rounded_rect(img, (pn_x1, pn_y1), (pn_x2, pn_y2),
                             pin_col, radius=6, thickness=1)
                text(img, pin_label, (pn_x1 + 9, pn_y1 + 16),
                     0.40, pin_col, 1)
        # Iter 119: empty-state placeholder so an emptied source doesn't
        # look broken. Z restores any trashed files; R refreshes from disk.
        # Iter 375: distinct filter-zero-match placeholder (parity w/
        # web Iter 170) so a non-empty source filtered to nothing
        # reads as "(no matches)" instead of looking broken.
        sx_mid = (self.SOURCE_RECT[0] + self.SOURCE_RECT[2]) // 2
        sy = 156
        if not self.source_files:
            empty = "(source is empty)"
            (sw1, _), _ = cv2.getTextSize(empty, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
            text(img, empty, (sx_mid - sw1 // 2, sy), 0.45, (130, 130, 130))
            # Iter 399: surface live undo-stack depth when non-empty
            # ("Z restores 3 ops") so the empty-source state tells
            # the user exactly how much work is recoverable. Drops
            # the Z hint entirely when nothing's queued — previously
            # "press Z to undo" was misleading on a fresh launch.
            _udepth = len(_UNDO_STACK)
            if _udepth > 0:
                tip = (f"press Z to undo ({_udepth} op"
                       + ("" if _udepth == 1 else "s")
                       + "), R to refresh")
            else:
                tip = "press R to refresh"
            (sw2, _), _ = cv2.getTextSize(tip, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
            text(img, tip, (sx_mid - sw2 // 2, sy + 22), 0.40, (90, 90, 90))
        elif self.filter and not self.visible_source_files():
            empty = f"(no matches for '{self.filter}')"
            (sw1, _), _ = cv2.getTextSize(empty, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
            text(img, empty, (sx_mid - sw1 // 2, sy), 0.45, (130, 130, 130))
            tip = "press Esc to clear filter"
            (sw2, _), _ = cv2.getTextSize(tip, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
            text(img, tip, (sx_mid - sw2 // 2, sy + 22), 0.40, (90, 90, 90))

        # Source scrollbar (only when overflowed). Sits inside the right
        # edge of SOURCE_RECT, color-tinted accent.
        _vfiles, max_rows, top = self._source_visible_window()
        total = len(self.source_files)
        if total > max_rows:
            track_x = self.SOURCE_RECT[2] - 14
            track_y1 = 130
            # Iter 197: also end the scroll track above the Timeline strip
            # so the thumb doesn't extend behind the chronology dots.
            track_y2 = self.SOURCE_RECT[3] - 58
            cv2.rectangle(img, (track_x, track_y1), (track_x + 4, track_y2),
                          (50, 46, 64), -1)
            frac_h = max_rows / total
            thumb_h = max(18, int((track_y2 - track_y1) * frac_h))
            denom = max(1, total - max_rows)
            thumb_y = track_y1 + int((track_y2 - track_y1 - thumb_h) * (top / denom))
            cv2.rectangle(img, (track_x, thumb_y),
                          (track_x + 4, thumb_y + thumb_h),
                          C["accent"], -1)
            # Position counter below the scrollbar.
            counter = f"{top + 1}-{min(top + max_rows, total)} / {total}"
            text(img, counter, (track_x - 90, self.SOURCE_RECT[3] - 14),
                 0.40, C["muted"])

        # Iter 331: cache carry sha once so the per-zone dup-warn
        # check is a cheap O(c.files) walk instead of repeating the
        # file_shas lookup for the carry per zone.
        _carry_sha_cv = None
        if (self.grabbed_path is not None
                and getattr(self.grabbed_path, "name", None)):
            try:
                _carry_sha_cv = _LAN_SHARE.file_shas.get(
                    self.grabbed_path.name)
            except Exception:
                _carry_sha_cv = None
        # Target zones with chips
        for name, col, kind, (x1, y1, x2, y2) in self._target_rects():
            hover = self.drag_pos and self._hit((x1, y1, x2, y2), self.drag_pos)
            bg = C["panelHi"] if hover else (50, 46, 64)
            rounded_rect(img, (x1, y1), (x2, y2), bg, radius=14, thickness=-1)
            rounded_rect(img, (x1, y1), (x2, y2), col, radius=14, thickness=3 if hover else 2)
            # Iter 331: amber pulse-halo when the carried file's sha
            # already lives in this zone (byte-equal dup). Skip trash
            # and the grab-origin zone. Parity w/ web Iter 330.
            dup_warn = False
            if (_carry_sha_cv and kind != "trash"
                    and self.grabbed_from != name):
                try:
                    for p in self.target_files.get(name, []):
                        sh = _LAN_SHARE.file_shas.get(p.name)
                        if sh and sh == _carry_sha_cv:
                            dup_warn = True
                            break
                except Exception:
                    pass
            if dup_warn:
                pulse = 0.6 + 0.4 * math.sin(time.time() * 4.5)
                warn_col = tuple(int(c * (0.6 + 0.4 * pulse))
                                 for c in (124, 214, 255))   # amber-ish BGR
                # Override with proper amber (BGR): #ffd07c → (124, 208, 255)
                amber_bgr = (124, 208, 255)
                warn_col = tuple(int(c * (0.55 + 0.45 * pulse))
                                 for c in amber_bgr)
                rounded_rect(img, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1),
                             warn_col, radius=15, thickness=3)
            label_text = name.upper() + ("  (!)" if kind == "trash" else "")
            text(img, label_text, (x1 + 18, y1 + 34), 0.78, col, 2)
            # Iter 308: '(user · - to delete)' tag in the top-right of
            # custom clusters so they're visually distinguishable from
            # stock archive/keep/trash. Parity w/ web Iter 307.
            if any(uc["name"] == name for uc in _USER_CLUSTERS):
                tag = "(user . - to delete)"
                (tw, _), _ = cv2.getTextSize(
                    tag, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
                text(img, tag, (x2 - 14 - tw, y1 + 28),
                     0.42, (160, 160, 180), 1)
            n_files = self.target_files.get(name, [])
            if kind == "trash":
                # Iter 384: append session-trashed count so the trash
                # zone surfaces "how much have I sent here this run"
                # without the user having to read the TR stats cell.
                _ts = _STATS.get("trash", 0)
                sub = (f"recycle bin  *  {_ts} sent"
                       if _ts > 0 else "recycle bin")
                _zbs = 1.0
            else:
                sub = cluster_count_subtitle(n_files) + "  (move)"
                # Iter 426: when an empty user-drawn cluster is on
                # screen, append a "'-' to delete" hint so users
                # discover the delete path without hunting Help. Only
                # fires for user-drawn (stock clusters never delete).
                if not n_files and any(
                        uc["name"] == name for uc in _USER_CLUSTERS):
                    sub = "(empty - drop here or '-' to delete)"
                # Iter 277: bounce target-zone subtitle on count change.
                _zbs = _cluster_bounce_scale(name, len(n_files))
            text(img, sub, (x1 + 18, y1 + 60), 0.5 * _zbs, C["muted"])

            # Chips inside the zone (for move targets)
            if kind != "trash":
                shown = self.target_files.get(name, [])[:3]
                for p, (cx1, cy1, cx2, cy2) in self._chip_rects(name, (x1, y1, x2, y2)):
                    is_drag = (self.grabbed_path == p and self.grabbed_from == name)
                    cbg = C["panelHi"] if is_drag else (62, 58, 80)
                    rounded_rect(img, (cx1, cy1), (cx2, cy2), cbg, radius=8, thickness=-1)
                    ec = EXT_COLORS.get(p.suffix.lower(), (180, 180, 180))
                    rounded_rect(img, (cx1 + 6, cy1 + 4), (cx1 + 30, cy2 - 4), ec, radius=4, thickness=-1)
                    # Iter 195: age-dimmed chip name — old archive files
                    # fade so a recent arrival stands out among them.
                    chip_ab = self._age_brightness(p)
                    chip_col = tuple(int(c * chip_ab) for c in C["fg"])
                    # Iter 511: ellipsis on chip name truncation (was
                    # hard 24-char slice). Closes another mixed-
                    # convention spot in the cv2 ellipsis sweep.
                    _cn = p.name
                    _cn_s = (_cn[:23] + "…" if len(_cn) > 24 else _cn)
                    text(img, _cn_s, (cx1 + 38, cy1 + 18), 0.45, chip_col)
                    # Iter 315: dup-sibling glyph on target chips
                    # parity w/ source cards (Iter 293) and web cross-
                    # cluster glyph (Iter 314). Same '=' marker, same
                    # accent color, right-edge of chip so it doesn't
                    # collide with the filename.
                    try:
                        sh_chip = _LAN_SHARE.file_shas.get(p.name)
                        if sh_chip and sh_chip in _dup_sha_set_lazy():
                            text(img, "=", (cx2 - 16, cy1 + 18),
                                 0.5, (124, 214, 255), 1,
                                 shadow=False)
                    except Exception:
                        pass
                # Iter 204: CARRY GHOST PREVIEW — when carrying a file whose
                # suggest_target points at THIS zone, render a low-alpha
                # ghost chip showing where the file will land. Pure visual
                # preview of the after-state. Suppressed if the target
                # already has 3 chips (the '+N more' caption handles the
                # overflow message). Suppressed for trash (kind branch
                # above) and source-of-grab (no self-drop).
                if (self.grabbed_path is not None
                        and self.grabbed_from != name
                        and len(self.target_files.get(name, [])) < 3):
                    sug = self.suggest_target(
                        self.grabbed_path, self.grabbed_from)
                    if sug is not None and sug[0] == name:
                        # Find the next empty chip slot.
                        existing = len(shown)
                        zx1, zy1, zx2, zy2 = x1, y1, x2, y2
                        cx1g = zx1 + 14
                        cx2g = zx2 - 14
                        cy0g = zy1 + 78
                        chg, gapg = 26, 4
                        gy1 = cy0g + existing * (chg + gapg)
                        gy2 = gy1 + chg
                        carry = self.grabbed_path
                        ge_col = EXT_COLORS.get(
                            carry.suffix.lower(), (180, 180, 180))
                        # Dashed outer outline for ghostliness.
                        overlay = img.copy()
                        rounded_rect(overlay, (cx1g, gy1), (cx2g, gy2),
                                     (62, 58, 80), radius=8, thickness=-1)
                        cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
                        rounded_rect(img, (cx1g, gy1), (cx2g, gy2),
                                     col, radius=8, thickness=1)
                        # Faint ext color stripe + filename.
                        stripe = img.copy()
                        rounded_rect(stripe, (cx1g + 6, gy1 + 4),
                                     (cx1g + 30, gy2 - 4),
                                     ge_col, radius=4, thickness=-1)
                        cv2.addWeighted(stripe, 0.55, img, 0.45, 0, img)
                        ghost_col = tuple(int(c * 0.7) for c in col)
                        # Iter 511: ellipsis on ghost preview name
                        # truncation (was hard 20-char slice).
                        _gcn = carry.name
                        _gcn_s = (_gcn[:19] + "…"
                                  if len(_gcn) > 20 else _gcn)
                        label = "-> " + _gcn_s
                        text(img, label, (cx1g + 38, gy1 + 18),
                             0.42, ghost_col, 1)
                if len(self.target_files.get(name, [])) > 3:
                    extra = len(self.target_files[name]) - 3
                    text(img, f"+ {extra} more", (x1 + 18, y2 - 16), 0.42, C["muted"])

            now = time.time()
            for fn, ts in self.success_flash:
                if fn == name and now - ts < 0.6:
                    a = 1 - (now - ts) / 0.6
                    overlay = img.copy()
                    rounded_rect(overlay, (x1, y1), (x2, y2), col, radius=14, thickness=-1)
                    cv2.addWeighted(overlay, 0.35 * a, img, 1 - 0.35 * a, 0, img)
            if kind == "trash":
                text(img, ("DROP HERE" if hover else "drop -> two-hand confirm"),
                     (x1 + 18, y2 - 16), 0.5, C["muted"])
            elif not hover:
                # Iter 158: empty target zones get a faint placeholder so
                # the panel doesn't read as a render gap. Non-empty zones
                # already have chips or '+N more' filling the slot.
                if not self.target_files.get(name, []):
                    text(img, "(drop files here)", (x1 + 18, y1 + 96),
                         0.42, (90, 90, 100))
            else:
                text(img, "DROP HERE", (x2 - 110, y2 - 16), 0.5, col, 2)
        self.success_flash = [(n, t) for (n, t) in self.success_flash if time.time() - t < 0.7]

        # Aim beam + ghost target pings while carrying (cinematic prediction)
        if self.grabbed_path is not None and self.drag_pos is not None:
            candidates = []
            for name, col, kind, (x1, y1, x2, y2) in self._target_rects():
                if name == self.grabbed_from:
                    continue
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                candidates.append((cx, cy, col))
            if self.grabbed_from not in (None, "source"):
                sx1, sy1, sx2, sy2 = self.SOURCE_RECT
                candidates.append(((sx1 + sx2) // 2, (sy1 + sy2) // 2, C["accent"]))
            # Iter 182: SUGGESTED magnet halo (parity w/ web Iter 172). Pick
            # the target that already holds the most files of this extension;
            # render an extra breathing ring + 'SUGGESTED' tag over its
            # center so the user's eye lands on the right cluster before
            # they think to aim. Pure visual cue — drop logic unchanged.
            suggested = self.suggest_target(self.grabbed_path, self.grabbed_from)
            sug_xy = None
            if suggested is not None:
                _sn, sug_col, _sk, (sx1, sy1, sx2, sy2) = suggested
                sug_xy = ((sx1 + sx2) // 2, (sy1 + sy2) // 2, sug_col)
            # Iter 186: DUPLICATE warning halo — every target that already
            # contains a file with the same basename as the carried one
            # gets a yellow ring + 'DUPLICATE' tag. The drop still works
            # (_unique_dest appends (1)/(2)/...), but the user is informed.
            dupes = self.duplicate_targets(self.grabbed_path, self.grabbed_from)
            dupe_centers = []
            warn_col = (60, 200, 240)  # BGR gold/amber
            for name, _col, _kind, (zx1, zy1, zx2, zy2) in self._target_rects():
                if name in dupes:
                    dupe_centers.append(((zx1 + zx2) // 2,
                                         (zy1 + zy2) // 2))
            # Background pings on every target + proximity halo
            for cx, cy, col in candidates:
                draw_target_ping(img, (cx, cy), col)
                draw_proximity_halo(img, (cx, cy), self.drag_pos, col)
            # Iter 193: GRAVITY WELL — every candidate within ~250px of the
            # cursor emits inflow particles drifting from its center toward
            # the cursor, intensity scaled by proximity. Reads as the
            # cluster "attracting" the carried file. Caps total emission
            # per frame so a fast-moving cursor near multiple targets
            # doesn't pile up particles.
            cursor_x, cursor_y = self.drag_pos
            wells = []
            for cx, cy, col in candidates:
                d = math.hypot(cx - cursor_x, cy - cursor_y)
                if d < 250 and d > 20:
                    wells.append((d, cx, cy, col))
            wells.sort()                                  # nearest first
            emitted = 0
            for d, cx, cy, col in wells[:3]:
                # 1.0 at d=20, 0 at d>=250 — quadratic falloff so faraway
                # clusters fade out completely instead of trickling.
                t = max(0.0, 1.0 - (d - 20) / 230)
                strength = t * t
                n_emit = 0
                if strength > 0.10: n_emit = 1
                if strength > 0.45: n_emit = 2
                if strength > 0.80: n_emit = 3
                if n_emit and emitted < 5:
                    self.parts.inflow((cx, cy), (cursor_x, cursor_y),
                                       col, n=n_emit,
                                       speed=4.5 + 5.0 * strength)
                    emitted += n_emit
            if sug_xy is not None:
                sx, sy, scol = sug_xy
                breath = 0.5 + 0.5 * math.sin(time.time() * 4.0)
                radius = int(56 + 8 * breath)
                # Outer soft glow: render onto an overlay so addWeighted
                # gives us alpha without messing with cv2.circle line styles.
                glow = img.copy()
                cv2.circle(glow, (sx, sy), radius + 6, scol, 6, cv2.LINE_AA)
                cv2.addWeighted(glow, 0.35 + 0.25 * breath, img,
                                1 - (0.35 + 0.25 * breath), 0, img)
                # Crisp inner ring
                cv2.circle(img, (sx, sy), radius, scol, 2, cv2.LINE_AA)
                # SUGGESTED tag above the ring
                tag = "SUGGESTED"
                (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
                text(img, tag, (sx - tw // 2, sy - radius - 12),
                     0.40, scol, 1)
            # Iter 186: DUPLICATE warning halos (rendered after SUGGESTED so
            # if a target is BOTH suggested and a duplicate, the amber ring
            # sits visually on top — the warning trumps the suggestion).
            for dx, dy in dupe_centers:
                d_breath = 0.5 + 0.5 * math.sin(time.time() * 5.4)
                d_radius = int(70 + 6 * d_breath)
                d_glow = img.copy()
                cv2.circle(d_glow, (dx, dy), d_radius + 6, warn_col, 6, cv2.LINE_AA)
                cv2.addWeighted(d_glow, 0.35 + 0.25 * d_breath, img,
                                1 - (0.35 + 0.25 * d_breath), 0, img)
                cv2.circle(img, (dx, dy), d_radius, warn_col, 2, cv2.LINE_AA)
                tag = "DUPLICATE"
                (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
                text(img, tag, (dx - tw // 2, dy + d_radius + 22),
                     0.40, warn_col, 1)
            # Foreground aim beam to the nearest
            best = None
            best_d = float("inf")
            for cx, cy, col in candidates:
                d = math.hypot(cx - self.drag_pos[0], cy - self.drag_pos[1])
                if d < best_d:
                    best_d = d
                    best = (cx, cy, col)
            if best is not None:
                draw_aim(img, self.drag_pos, (best[0], best[1]), best[2])

            # Flick aim preview: only when cursor is in dead space. Matches
            # the new dead-space-only flick gate (Iter 64).
            over_any = False
            if self.drag_pos is not None:
                for name, col, kind, zone_rect in self._target_rects():
                    if self._hit(zone_rect, self.drag_pos):
                        over_any = True
                        break
                if not over_any and self._hit(self.SOURCE_RECT, self.drag_pos):
                    over_any = True
            if not over_any:
                flicked = self._flick_target(self.drag_pos, self.drag_vel,
                                              self.grabbed_from)
                if flicked is not None:
                    fname, fcol, fkind, (fx1, fy1, fx2, fy2) = flicked
                    fcx, fcy = (fx1 + fx2) // 2, (fy1 + fy2) // 2
                    draw_flick_preview(img, self.drag_pos[0], self.drag_pos[1],
                                       fcx, fcy, fcol)

        # Pending trash confirmation overlay (dynamic confirm-hand label)
        if self.pending_trash is not None:
            path, (name, col, kind, (x1, y1, x2, y2)), start_t, confirm_hand = self.pending_trash
            elapsed = time.time() - start_t
            frac = max(0.0, 1.0 - elapsed / TRASH_CONFIRM_SEC)
            # Final 30% pulses faster + saturates red. Telegraph that the
            # confirm window is closing before it actually does.
            urgency = (1.0 - frac / 0.3) if frac < 0.3 else 0.0
            pulse_rate = 9 + 12 * urgency
            pulse = (math.sin(elapsed * pulse_rate) + 1) * 0.5
            t_border = 4 + int((pulse + urgency) * 3)
            # BGR ramp: cool purple (80,80,250) -> hot red (50,80,255)
            rim_col = (
                int(80 - 30 * urgency * pulse),
                int(80),
                int(250 + 5 * urgency * pulse),
            )
            rounded_rect(img, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5),
                         rim_col, radius=16, thickness=t_border)
            bx1, bx2 = x1 + 10, x2 - 10
            by = y2 + 10
            cv2.rectangle(img, (bx1, by), (bx2, by + 6), (40, 40, 80), -1)
            cv2.rectangle(img, (bx1, by), (bx1 + int((bx2 - bx1) * frac), by + 6),
                          rim_col, -1)
            # Iter 472: numeric seconds-remaining above the bar so user
            # reads "0.8s" not just bar position (helpful mid-decision
            # under the fist-confirm cognitive load). Parity w/ web.
            _rem_label = f"{frac * TRASH_CONFIRM_SEC:.1f}s"
            (_rw, _), _ = cv2.getTextSize(
                _rem_label, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
            text(img, _rem_label, (bx2 - _rw, by - 4),
                 0.42, rim_col, 1)
            cyc = H // 2
            panel(img, (W // 2 - 290, cyc - 70), (W // 2 + 290, cyc + 70), alpha=0.88)
            text(img, f"{confirm_hand.upper()} FIST = CONFIRM TRASH",
                 (W // 2 - 270, cyc - 20), 0.75, (90, 90, 250), 2)
            text(img, f"{confirm_hand.upper()} PALM or WAIT = CANCEL",
                 (W // 2 - 270, cyc + 15), 0.55, C["muted"])
            # Iter 148: clamp the file-name line so a long path doesn't
            # overflow the 580px modal panel.
            # Iter 462: when a tag-batch is in flight (grabbed_bonus
            # non-empty), surface the batch count + total bytes + a
            # preview of the next 1-2 sibling names so the user sees
            # they're about to trash N files, not just the anchor.
            # Previously the modal only named path.name even though
            # _execute_trash would drop every tagged file alongside it
            # — a real foot-gun before the fist commit.
            bonus = [b for b in (self.grabbed_bonus or [])
                     if b != path and b.exists()
                     and b not in self.locked]
            if bonus:
                n_total = 1 + len(bonus)
                try:
                    _bb = sum(p.stat().st_size
                              for p in [path, *bonus] if p.exists())
                    _bbsz = (f"  ({_format_bytes(_bb)})"
                             if _bb > 0 else "")
                except Exception:
                    _bbsz = ""
                fname = f"+{n_total} files{_bbsz}"
                text(img, fname,
                     (W // 2 - 270, cyc + 35), 0.55, C["fg"])
                # Preview: anchor name + up to 2 siblings, then "+N more"
                _names = [path.name, *(b.name for b in bonus)]
                if len(_names) <= 3:
                    _prev = "  ·  ".join(_names)
                else:
                    _prev = ("  ·  ".join(_names[:3])
                             + f"  ·  + {len(_names) - 3} more")
                if len(_prev) > 70:
                    _prev = _prev[:68] + "…"
                text(img, _prev,
                     (W // 2 - 270, cyc + 56), 0.42, C["muted"])
            else:
                fname = (path.name if len(path.name) <= 38
                         else path.name[:37] + "…")
                # Iter 441: append size so the modal tells the user
                # what they're about to destroy — useful for "is this
                # a 4 GB file?" decisions before the fist commit.
                try:
                    fname = f"{fname}  ({file_size_str(path)})"
                except Exception:
                    pass
                text(img, fname,
                     (W // 2 - 270, cyc + 50), 0.55, C["fg"])

        # Error toast
        now = time.time()
        self.error_flash = [(m, t) for (m, t) in self.error_flash if now - t < 3.0]
        if self.error_flash:
            msg, _ = self.error_flash[-1]
            text(img, "! " + msg[:90], (350, H - 72), 0.5, (110, 110, 240), 2)

        # Floating drag bubble + which hand is grabbing
        if self.grabbed_path is not None and self.drag_pos is not None:
            x, y = self.drag_pos
            rounded_rect(img, (x - 100, y - 30), (x + 100, y + 30), C["panelHi"], radius=12, thickness=-1)
            rounded_rect(img, (x - 100, y - 30), (x + 100, y + 30), C["accent"], radius=12, thickness=2)
            # Iter 371: when a tag-batch is in flight (Iter 185 grabbed_
            # bonus), surface "+ N" so the user knows the batch is
            # intact in the same chip the web shows it (parity w/
            # batchN in app.js carry chip).
            _bonus = len(self.grabbed_bonus or [])
            # Iter 510: ellipsis on carry chip title truncation (was
            # hard slice). Matches the Preview / dup-of / activity log
            # ellipsis convention; 1-char "…" is narrower than 2 chars
            # so the chip layout doesn't get pushed wider.
            _gn = self.grabbed_path.name
            if _bonus:
                _gns = _gn[:13] + "…" if len(_gn) > 14 else _gn
                _title = f"{_gns}  + {_bonus}"
            else:
                _gns = _gn[:17] + "…" if len(_gn) > 18 else _gn
                _title = _gns
            text(img, _title, (x - 95, y - 4), 0.5, C["fg"])
            # Iter 366: append file size to the "by hand" line so the
            # carry bubble surfaces how much data is in flight. Useful
            # before dropping on trash (size = bytes reclaimed) and
            # before dispatching to a small/large cluster. Iter 371:
            # when carrying a batch, prefer the rolled-up total bytes
            # over just the grab-anchor's size.
            try:
                if _bonus:
                    _bytes = 0
                    for _p in [self.grabbed_path, *self.grabbed_bonus]:
                        try:
                            _bytes += _p.stat().st_size
                        except OSError:
                            pass
                    _sz = (f"{_bytes // 1024} KB" if _bytes < 1024 * 1024
                           else f"{_bytes / (1024 * 1024):.1f} MB")
                    _sub = f"by {self.grabbed_by}  *  {_sz} batch"
                else:
                    _sub = f"by {self.grabbed_by}  *  {file_size_str(self.grabbed_path)}"
            except Exception:
                _sub = f"by {self.grabbed_by}"
            text(img, _sub, (x - 95, y + 16), 0.4, C["muted"])
            # Iter 235: HAND-OFF arming indicator. While the other hand
            # is staged within the handoff window, render a dashed
            # accent line between the two pinch points + a 'HAND-OFF'
            # caption near the receiving hand. Releases the grabbing
            # hand WITHIN HANDOFF_WINDOW_SEC commits the transfer.
            ho = self._handoff_state
            if ho is not None:
                other_hand = ho["other_hand"]
                # Resolve the other hand's current pinch pos from the
                # latest snapshot (best-effort — render block can't
                # call update again, but pinch_pos is module-recent).
                op = pinch_pos.get(other_hand) if isinstance(
                    pinch_pos, dict) else None
                if op is None:
                    op = None
                # The 'pinch_pos' arg into draw() may be the carry pos,
                # not a per-hand map. Use the cached drag_pos +
                # arm-pos delta approximation: skip if we can't find op.
                # For now just paint a small arming halo at drag_pos.
                age = time.time() - ho["armed_t"]
                fade = max(0.0, 1.0 - age / self.HANDOFF_WINDOW_SEC)
                if fade > 0:
                    overlay = img.copy()
                    cv2.circle(overlay, (x, y),
                               self.HANDOFF_RADIUS_PX,
                               C["accent"], 2, cv2.LINE_AA)
                    cv2.addWeighted(overlay, 0.35 * fade,
                                    img, 1 - 0.35 * fade, 0, img)
                    cap = f"HAND-OFF -> {other_hand}"
                    (cw_, _), _ = cv2.getTextSize(
                        cap, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
                    text(img, cap,
                         (x - cw_ // 2,
                          y - self.HANDOFF_RADIUS_PX - 10),
                         0.40, C["accent"], 1)

        # Keep hint clear of the right zone column (starts at x = W-330)
        text(img, "pinch -> drag -> drop", (360, H - 64), 0.45, C["muted"])
        text(img, "TRASH: OTHER hand FIST within 3s",
             (360, H - 44), 0.45, C["muted"])

        # Floating +/- delta badges above the affected zones.
        def _files_center(name):
            if name == "source":
                x1, y1, x2, y2 = self.SOURCE_RECT
                return ((x1 + x2) // 2, y1 + 32)
            for nm, _col, _kind, (zx1, zy1, zx2, zy2) in self._target_rects():
                if nm == name:
                    return ((zx1 + zx2) // 2, zy1 + 32)
            return None
        render_delta_badges(img, _files_center)

        # Iter 197: TIMELINE STRIP — horizontal mtime density plot at the
        # bottom of the source panel (parity w/ web Iter 196). Each source
        # file plots a small colored dot positioned by its mtime between
        # the oldest and the newest. Pairs with Iter 195 age brightness:
        # brightness = HOW OLD (absolute), strip = WHEN relative to peers.
        if self.source_files and len(self.source_files) >= 2:
            sx1 = self.SOURCE_RECT[0] + 14
            sx2 = self.SOURCE_RECT[2] - 14
            sy2 = self.SOURCE_RECT[3] - 8
            sy1 = sy2 - 24
            pts = []
            min_t, max_t = float("inf"), float("-inf")
            for p in self.source_files:
                try:
                    mt = p.stat().st_mtime
                except OSError:
                    mt = time.time()
                pts.append((p, mt))
                if mt < min_t: min_t = mt
                if mt > max_t: max_t = mt
            if min_t == max_t:
                max_t = min_t + 1
            # Track line
            cv2.line(img, (sx1, (sy1 + sy2) // 2),
                     (sx2, (sy1 + sy2) // 2),
                     (60, 60, 70), 1, cv2.LINE_AA)
            # End ticks
            cv2.line(img, (sx1, sy1), (sx1, sy2),
                     (90, 160, 200), 1, cv2.LINE_AA)
            cv2.line(img, (sx2, sy1), (sx2, sy2),
                     (90, 160, 200), 1, cv2.LINE_AA)
            # Iter 199: shaded band for the "below threshold" region of
            # the scrubber. Renders before dots so the dots still read
            # over the band.
            if self.timeline_playhead > 0:
                px = int(sx1 + (sx2 - sx1) * self.timeline_playhead)
                if px > sx1:
                    band = img.copy()
                    cv2.rectangle(band, (sx1, sy1), (px, sy2),
                                  (0, 0, 0), -1)
                    cv2.addWeighted(band, 0.35, img, 0.65, 0, img)
            cy = (sy1 + sy2) // 2
            now = time.time()
            scrub_thr = self._timeline_threshold()
            for p, mt in pts:
                tval = (mt - min_t) / (max_t - min_t)
                x = int(sx1 + (sx2 - sx1) * tval)
                if mt > now - 3600:
                    col = C["accent"]
                else:
                    col = EXT_COLORS.get(p.suffix.lower(),
                                          (180, 180, 180))
                # Iter 199: below-threshold dots dim like the rows they
                # represent — blend toward black at 35% alpha.
                if scrub_thr is not None and mt < scrub_thr:
                    col = tuple(int(c * 0.35) for c in col)
                cv2.circle(img, (x, cy), 3, col, -1, cv2.LINE_AA)
            # Iter 199: playhead handle (small downward triangle) + a
            # vertical guide line through the strip while engaged.
            if self.timeline_playhead > 0:
                px = int(sx1 + (sx2 - sx1) * self.timeline_playhead)
                cv2.line(img, (px, sy1), (px, sy2),
                         (160, 200, 255), 1, cv2.LINE_AA)
                tri = np.array([[px - 5, sy2 + 2],
                                [px + 5, sy2 + 2],
                                [px,     sy2 + 10]], dtype=np.int32)
                cv2.fillPoly(img, [tri], C["accent"])
                # Iter 429: render the cutoff time above the playhead
                # so the user sees WHAT date their , / . / ; nudges
                # are scrubbing past (the strip endpoints already show
                # oldest/newest but not the playhead's own value).
                if scrub_thr is not None:
                    _alabel = _format_age(scrub_thr)
                    (_alw, _), _ = cv2.getTextSize(
                        _alabel, cv2.FONT_HERSHEY_DUPLEX, 0.36, 1)
                    # Clamp to strip bounds so the caption never
                    # bleeds off-canvas on the edges.
                    _ax = max(sx1, min(sx2 - _alw, px - _alw // 2))
                    text(img, _alabel, (_ax, sy1 - 6),
                         0.36, C["accent"], 1)
            # Endpoint labels: oldest left, newest right, caption center.
            text(img, _format_age(min_t), (sx1, sy2 + 12),
                 0.36, (140, 140, 140), 1)
            right_label = _format_age(max_t)
            (rw, _), _ = cv2.getTextSize(right_label,
                                         cv2.FONT_HERSHEY_DUPLEX, 0.36, 1)
            text(img, right_label, (sx2 - rw, sy2 + 12),
                 0.36, (140, 140, 140), 1)
            # Caption swaps to show split count when the scrubber is on.
            dimmed_n = 0
            if scrub_thr is not None:
                for _p, mt in pts:
                    if mt < scrub_thr:
                        dimmed_n += 1
            if dimmed_n:
                caption = (f"TIMELINE  *  {len(pts) - dimmed_n} visible"
                           f"  *  {dimmed_n} dimmed")
            else:
                # Iter 502: grammatical singular/plural — "1 file" vs
                # "N files" instead of "1 files".
                _tlw = "file" if len(pts) == 1 else "files"
                caption = f"TIMELINE  *  {len(pts)} {_tlw}"
            (cw_, _), _ = cv2.getTextSize(caption,
                                          cv2.FONT_HERSHEY_DUPLEX, 0.36, 1)
            text(img, caption, ((sx1 + sx2) // 2 - cw_ // 2, sy2 + 12),
                 0.36, (100, 100, 110), 1)

        # Iter 188: LASSO render. Sits above everything else so an
        # in-progress polygon overlays the source panel cleanly.
        if self.lasso_active or self.lasso_drawing:
            # Status pill at top so the user knows lasso is armed.
            # Iter 419: while drawing, count source rows whose center
            # is currently inside the in-flight polygon so the user
            # sees "10 in" climb before releasing (saves a redraw if
            # they miscount the enclosure).
            if self.lasso_drawing and len(self.lasso_points) >= 3:
                try:
                    _np = np.array(self.lasso_points, dtype=np.int32)
                    _inside = 0
                    # Iter 455: also sum bytes of enclosed rows so user
                    # sees the impact ("12 in (4.2 MB)") growing before
                    # release — extends the byte-context arc (lasso
                    # commit already showed bytes post-release; this
                    # closes the loop in real-time, parity w/ web).
                    _lbytes = 0
                    _lbytes_ok = True
                    for _p, (_x1, _y1, _x2, _y2) in self._card_rects():
                        _cx = (_x1 + _x2) // 2
                        _cy = (_y1 + _y2) // 2
                        if cv2.pointPolygonTest(
                                _np, (_cx, _cy), False) >= 0:
                            _inside += 1
                            if _lbytes_ok:
                                try:
                                    _lbytes += _p.stat().st_size
                                except Exception:
                                    _lbytes_ok = False
                    _lb_sfx = (f" ({_format_bytes(_lbytes)})"
                               if _lbytes_ok and _lbytes > 0 else "")
                    label = (f"LASSO drawing - {_inside} in{_lb_sfx} - "
                             "release pinch to commit")
                except Exception:
                    label = "LASSO drawing - release pinch to commit"
            elif self.lasso_drawing:
                label = "LASSO drawing - release pinch to commit"
            else:
                label = "LASSO armed - pinch to start, Esc cancels"
            (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX,
                                         0.45, 1)
            pill_x1 = (W - lw) // 2 - 14
            pill_y1 = H - 70
            pill_x2 = pill_x1 + lw + 28
            pill_y2 = pill_y1 + 28
            overlay = img.copy()
            rounded_rect(overlay, (pill_x1, pill_y1), (pill_x2, pill_y2),
                         (10, 18, 28), radius=8, thickness=-1)
            cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)
            rounded_rect(img, (pill_x1, pill_y1), (pill_x2, pill_y2),
                         C["accent"], radius=8, thickness=1)
            text(img, label, (pill_x1 + 14, pill_y1 + 20), 0.45,
                 C["accent"], 1)
            # Polygon path + translucent fill.
            pts = self.lasso_points
            if len(pts) >= 2:
                np_pts = np.array(pts, dtype=np.int32)
                if len(pts) >= 3:
                    fill = img.copy()
                    cv2.fillPoly(fill, [np_pts], C["accent"])
                    cv2.addWeighted(fill, 0.10, img, 0.90, 0, img)
                cv2.polylines(img, [np_pts], False, C["accent"], 2,
                              cv2.LINE_AA)
                # Glow pass: redraw thicker + softer
                glow = img.copy()
                cv2.polylines(glow, [np_pts], False, C["accent"], 6,
                              cv2.LINE_AA)
                cv2.addWeighted(glow, 0.25, img, 0.75, 0, img)
                # Anchor dot at the start of the polygon so the loop end
                # is visible.
                cv2.circle(img, pts[0], 5, C["accent"], -1, cv2.LINE_AA)

        # Iter 269: PASSIVE SUGGESTION ARROW. Mirror of web Iter 268.
        # While a hand-tip / mouse pointer rests over a source card and
        # no grab is in flight, paint a faint dashed line from the card
        # to the cluster that AUTO-SORT (A) would route the file to.
        # Lets users learn the affinity heuristic passively. Only fires
        # when no carry is active so the carry-aim line is never doubled.
        if self.grabbed_path is None:
            tips = []
            for lab in ("Left", "Right"):
                h = hands.get(lab) if hands else None
                if h is not None and getattr(h, "tip", None) is not None:
                    tips.append(h.tip)
            hover_path = None
            for tip in tips:
                for p, rect in self._card_rects():
                    if self._hit(rect, tip):
                        hover_path = p
                        break
                if hover_path is not None:
                    break
            if hover_path is not None and hover_path not in self.locked:
                sug = self.suggest_target(hover_path, "source")
                if sug is not None:
                    zname, zcol, _zk, (zx1, zy1, zx2, zy2) = sug
                    # Find the row rect to get the source-side anchor.
                    row_rect = next(
                        (rect for (p, rect) in self._card_rects()
                         if p == hover_path), None)
                    if row_rect is not None:
                        fx = row_rect[2]
                        fy = (row_rect[1] + row_rect[3]) // 2
                        cx = (zx1 + zx2) // 2
                        cy = (zy1 + zy2) // 2
                        # Iter 478: dup-detect the suggested route via
                        # _LAN_SHARE.file_shas — would dropping land on
                        # a byte-equal sibling at the destination?
                        # Recolors line amber + drops a "!" midpoint
                        # marker. Same mechanism as Iter 337 dry-run;
                        # this surfaces the warning PASSIVELY so user
                        # sees "A would create a dup" before pressing
                        # it. Parity w/ web.
                        _sug_dup = False
                        try:
                            _src_sha = _LAN_SHARE.file_shas.get(
                                hover_path.name)
                            if _src_sha:
                                for _dp in self.target_files.get(
                                        zname, []):
                                    if (_LAN_SHARE.file_shas.get(
                                            _dp.name) == _src_sha):
                                        _sug_dup = True
                                        break
                        except Exception:
                            pass
                        # Dashed line via short segments (matches the
                        # marching-ant style used by Iter 265 dry-run,
                        # but at lower contrast for "ambient" feel).
                        dash_off = int((time.time() * 30) % 12)
                        dx = cx - fx; dy = cy - fy
                        length = max(1.0, math.hypot(dx, dy))
                        ux, uy = dx / length, dy / length
                        if _sug_dup:
                            _amber_bgr = (124, 208, 255)
                            col_faint = tuple(int(c * 0.65)
                                              for c in _amber_bgr)
                            _lw = 2
                        else:
                            col_faint = tuple(int(c * 0.55) for c in zcol)
                            _lw = 1
                        pos = -dash_off
                        while pos < length:
                            a = max(0.0, pos)
                            b = min(length, pos + 6)
                            if b > a:
                                x1 = int(fx + ux * a); y1 = int(fy + uy * a)
                                x2 = int(fx + ux * b); y2 = int(fy + uy * b)
                                cv2.line(img, (x1, y1), (x2, y2),
                                         col_faint, _lw, cv2.LINE_AA)
                            pos += 12
                        if _sug_dup:
                            mx = int((fx + cx) / 2)
                            my = int((fy + cy) / 2)
                            text(img, "!", (mx - 3, my + 5),
                                 0.6, (124, 208, 255), 2)
                        # Small target ring + caption.
                        cv2.circle(img, (cx, cy), 10, col_faint, 1,
                                   cv2.LINE_AA)
                        # Iter 476: append destination's current count
                        # so user sees how full the suggested zone is
                        # ("A -> archive (12)") — helps decide between
                        # zones with overlapping affinity at a glance.
                        # Parity w/ web.
                        # Iter 478: append "(dup)" tag when dup-warned
                        # so the amber line has a verbal anchor.
                        _ssN = len(self.target_files.get(zname, []))
                        _ss_tag = "  (dup)" if _sug_dup else ""
                        caption = f"A -> {zname} ({_ssN}){_ss_tag}"
                        (lw, _), _ = cv2.getTextSize(
                            caption, cv2.FONT_HERSHEY_DUPLEX, 0.38, 1)
                        text(img, caption, (cx - lw // 2, cy - 16),
                             0.38, col_faint, 1)

        # Iter 265: AUTO-SORT DRY-RUN OVERLAY. Draw animated dashed lines
        # from each visible source card's right edge to the projected
        # center of its destination zone so the user can preview WHERE
        # files would land before pressing 'a' to commit. Expires after
        # DRY_RUN_LIFE_SEC; rendered last so the lines overlay rows /
        # zones / chips.
        if self._dry_run_plan and time.time() < self._dry_run_until:
            now = time.time()
            remaining = self._dry_run_until - now
            fade = max(0.0, min(1.0,
                                remaining / max(0.01, self.DRY_RUN_LIFE_SEC)))
            dash_off = int((now * 32) % 16)
            dst_count = {}
            # Iter 466: also accumulate per-destination byte totals so
            # the "+N" badge can read "+5 (4.2 MB)" — extends the
            # byte-context arc into the dry-run preview so user sees
            # weight per receiving zone before committing the plan
            # with 'a'. Quiet skip on stat failure (badge falls back
            # to count-only). Parity w/ web.
            dst_bytes = {}
            dst_bytes_ok = {}
            visible_rows = self._card_rects()
            for src_path, rect in visible_rows:
                plan = self._dry_run_plan.get(src_path)
                if plan is None:
                    continue
                zname, zcol, cx, cy = plan
                dst_count[zname] = dst_count.get(zname, 0) + 1
                if dst_bytes_ok.get(zname, True):
                    try:
                        dst_bytes[zname] = (dst_bytes.get(zname, 0)
                                            + src_path.stat().st_size)
                    except Exception:
                        dst_bytes_ok[zname] = False
                fx, _y1, _x2, _y2 = rect[2], rect[1], rect[2], rect[3]
                fy = (rect[1] + rect[3]) // 2
                # Iter 337: would this planned move land on a cluster
                # already holding a byte-equal copy? Walk dst's cached
                # shas via _LAN_SHARE.file_shas and recolor the line
                # amber + drop a "!" badge at midpoint so the user can
                # spot dup-creating routes before pressing 'a' to
                # commit. Parity w/ web Iter 336.
                dup_warn = False
                src_sha = _LAN_SHARE.file_shas.get(src_path.name)
                if src_sha:
                    for _p in self.target_files.get(zname, []):
                        if _LAN_SHARE.file_shas.get(_p.name) == src_sha:
                            dup_warn = True
                            break
                # Dashed line: draw as a series of short segments along
                # the path. OpenCV doesn't have a built-in dashed line.
                dx = cx - fx; dy = cy - fy
                length = max(1.0, math.hypot(dx, dy))
                ux, uy = dx / length, dy / length
                pos = -dash_off
                if dup_warn:
                    amber_bgr = (124, 208, 255)
                    col_faded = tuple(int(c * (0.45 + 0.5 * fade))
                                      for c in amber_bgr)
                    line_w = 2
                else:
                    col_faded = tuple(int(c * (0.45 + 0.5 * fade))
                                      for c in zcol)
                    line_w = 1
                while pos < length:
                    a = max(0.0, pos)
                    b = min(length, pos + 8)
                    if b > a:
                        x1 = int(fx + ux * a); y1 = int(fy + uy * a)
                        x2 = int(fx + ux * b); y2 = int(fy + uy * b)
                        cv2.line(img, (x1, y1), (x2, y2),
                                 col_faded, line_w, cv2.LINE_AA)
                    pos += 16
                if dup_warn:
                    mx = int((fx + cx) / 2)
                    my = int((fy + cy) / 2)
                    text(img, "!", (mx - 3, my + 5),
                         0.6, (124, 208, 255), 2)
            # Per-destination "+N" badge above each receiving zone.
            for zname, n in dst_count.items():
                for nm, zcol, _zk, (zx1, zy1, zx2, zy2) in self._target_rects():
                    if nm != zname:
                        continue
                    cx = (zx1 + zx2) // 2
                    cy = (zy1 + zy2) // 2
                    # Iter 466: append byte total when all stats
                    # succeeded for this dest's planned routes.
                    _bok = dst_bytes_ok.get(zname, True)
                    _bn = dst_bytes.get(zname, 0)
                    if _bok and _bn > 0:
                        label = f"+{n}  ({_format_bytes(_bn)})"
                    else:
                        label = f"+{n}"
                    (lw, _), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_DUPLEX, 0.55, 2)
                    text(img, label, (cx - lw // 2, cy - 16),
                         0.55, zcol, 2)
                    break
        elif self._dry_run_plan is not None:
            self._dry_run_plan = None
            self._dry_run_until = 0.0

        # Iter 301: cluster-draw overlay. Renders the in-progress
        # pinch-drawn rectangle (marching-ant magenta) AND, when
        # armed but not yet drawing, a bottom-center hint reminding
        # the user how to start. Parity w/ web Iter 298/300.
        if _CLUSTER_DRAW["drawing"] and _CLUSTER_DRAW["start"] \
                and _CLUSTER_DRAW["end"]:
            s, e = _CLUSTER_DRAW["start"], _CLUSTER_DRAW["end"]
            rx1, rx2 = min(s[0], e[0]), max(s[0], e[0])
            ry1, ry2 = min(s[1], e[1]), max(s[1], e[1])
            mag = (214, 124, 255)
            overlay = img.copy()
            rounded_rect(overlay, (rx1, ry1), (rx2, ry2),
                         mag, radius=10, thickness=-1)
            cv2.addWeighted(overlay, 0.12, img, 0.88, 0, img)
            # Marching-ant border via per-side cv2.line segments.
            dash_off = int((time.time() * 30) % 12)
            seg, gap_p = 6, 4
            period = seg + gap_p
            for xx in range(rx1 - dash_off, rx2, period):
                a = max(rx1, xx); b = min(rx2, xx + seg)
                if b > a:
                    cv2.line(img, (a, ry1), (b, ry1), mag, 2,
                             cv2.LINE_AA)
                    cv2.line(img, (a, ry2), (b, ry2), mag, 2,
                             cv2.LINE_AA)
            for yy in range(ry1 - dash_off, ry2, period):
                a = max(ry1, yy); b = min(ry2, yy + seg)
                if b > a:
                    cv2.line(img, (rx1, a), (rx1, b), mag, 2,
                             cv2.LINE_AA)
                    cv2.line(img, (rx2, a), (rx2, b), mag, 2,
                             cv2.LINE_AA)
            # Iter 418: real-time min-size warning so the user can
            # see whether the in-flight rectangle would pass the
            # 60x60 gate before they release. Amber + "(too small)"
            # if either dimension is below; otherwise reads as the
            # normal magenta size readout.
            _cw_d = rx2 - rx1
            _ch_d = ry2 - ry1
            _too_small = _cw_d < 60 or _ch_d < 60
            if _too_small:
                cap = (f"new cluster  {_cw_d}x{_ch_d}  "
                       f"(too small - min 60x60)")
                cap_col = (60, 200, 240)
            else:
                cap = f"new cluster  {_cw_d}x{_ch_d}"
                cap_col = mag
            text(img, cap, (rx1 + 10, ry1 + 22), 0.5, cap_col, 2)
        elif _CLUSTER_DRAW["armed"]:
            cap = "CLUSTER-DRAW armed - pinch + drag in empty space (ESC cancels)"
            (cw_, _h_), _ = cv2.getTextSize(
                cap, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
            text(img, cap, ((W - cw_) // 2, H - 90),
                 0.5, (214, 124, 255), 2)


# ============================================================
# Graph mode
# ============================================================
class GraphMode:
    NAME = "GRAPH"
    ALGS = ["BFS", "DFS", "Dijkstra", "A*", "Prim"]
    CANVAS = (240, 80, W - 240, H - 30)  # x1, y1, x2, y2

    def __init__(self, particles):
        self.parts = particles
        self.nodes = []     # [x, y, id]
        self.edges = []     # [a, b, w]
        self.next_id = 0
        self.src = None
        self.dst = None
        self.alg = "BFS"
        self.dragging = None
        self.connecting_from = None
        self.drag_start_pos = None
        self.last_pinch = False
        self.animation = None
        self._render_state = None
        self._final_path = []
        self._final_tree = []
        self.dwell = DwellClicker(dwell=0.55, radius=34)
        self._last_reset = 0
        self.dwell_progress = 0.0
        self.dwell_target = None
        self._seed_demo()

    def _seed_demo(self):
        positions = [(380, 220), (560, 180), (730, 260), (470, 380), (650, 420),
                     (820, 380), (380, 520), (560, 560), (740, 540)]
        for x, y in positions:
            self.nodes.append([x, y, self.next_id]); self.next_id += 1
        for a, b in [(0, 1), (1, 2), (0, 3), (3, 4), (1, 4), (2, 5),
                     (4, 5), (3, 6), (4, 7), (6, 7), (7, 8), (5, 8)]:
            self.edges.append([a, b, max(1, int(dist((self.nodes[a][0], self.nodes[a][1]),
                                                     (self.nodes[b][0], self.nodes[b][1])) / 12))])
        self.src, self.dst = 0, 8

    def _alg_rects(self):
        x1, x2 = W - 220, W - 30
        y0, row, gap = 95, 50, 8
        return [(a, (x1, y0 + i * (row + gap), x2, y0 + i * (row + gap) + row))
                for i, a in enumerate(self.ALGS)]

    def _run_rects(self):
        y0 = 95 + len(self.ALGS) * (50 + 8) + 18
        return [
            ("RUN",   (W - 220, y0, W - 130, y0 + 54), C["good"]),
            ("CLEAR", (W - 120, y0, W - 30,  y0 + 54), C["bad"]),
        ]

    def _hit_node(self, p, r=36, exclude=-1):
        if p is None: return -1
        for i, (x, y, _) in enumerate(self.nodes):
            if i == exclude: continue
            if dist((x, y), p) <= r:
                return i
        return -1

    def update(self, hands, pinch_state):
        rh = hands["Right"]
        pinch = pinch_state.update(rh)
        mid = None
        if rh is not None:
            mid = ((rh.tip[0] + rh.thumb[0]) // 2, (rh.tip[1] + rh.thumb[1]) // 2)

        # --- dwell-based point control (only when NOT pinching/dragging) ---
        active_pointer = None
        if rh is not None and rh.is_point and not pinch and self.dragging is None:
            active_pointer = rh.tip

        target_id = None
        if active_pointer is not None:
            px, py = active_pointer
            if py < 80:
                target_id = None
            else:
                for a, (x1, y1, x2, y2) in self._alg_rects():
                    if x1 <= px <= x2 and y1 <= py <= y2:
                        target_id = ("alg", a); break
                if target_id is None:
                    for name, (x1, y1, x2, y2), _ in self._run_rects():
                        if x1 <= px <= x2 and y1 <= py <= y2:
                            target_id = ("btn", name); break
                if target_id is None:
                    i = self._hit_node(active_pointer)
                    if i >= 0:
                        target_id = ("node", i)
                    else:
                        cx1, cy1, cx2, cy2 = self.CANVAS
                        if cx1 < px < cx2 and cy1 < py < cy2:
                            target_id = ("add",)

        progress, fired = self.dwell.update(active_pointer, target_id)
        self.dwell_progress = progress
        self.dwell_target = target_id

        if fired and target_id is not None:
            kind = target_id[0]
            if kind == "alg":
                if self.alg != target_id[1]:
                    SFX.click()
                self.alg = target_id[1]
            elif kind == "btn":
                if target_id[1] == "RUN":
                    self.start_animation()
                else:
                    self.reset_or_wipe()
            elif kind == "node":
                i = target_id[1]
                if self.src is None:
                    self.src = i
                elif self.src == i:
                    if self.dst is None or self.dst == i:
                        self.src = None
                    else:
                        self.src, self.dst = self.dst, None
                elif self.dst is None:
                    self.dst = i
                elif self.dst == i:
                    self.dst = None
                else:
                    self.src, self.dst = i, None
                self.parts.burst(active_pointer, C["accent"], n=14, speed=4)
                SFX.click()
            elif kind == "add":
                self.nodes.append([active_pointer[0], active_pointer[1], self.next_id])
                self.next_id += 1
                self.parts.burst(active_pointer, C["node"], n=18, speed=5)
                SFX.click()

        # --- pinch drag (move node / toggle edge) ---
        if rh is not None:
            if pinch and not self.last_pinch:
                i = self._hit_node(mid)
                if i >= 0:
                    self.dragging = i
                    self.connecting_from = i
                    self.drag_start_pos = (self.nodes[i][0], self.nodes[i][1])
            elif pinch and self.dragging is not None and mid is not None:
                self.nodes[self.dragging][0] = mid[0]
                self.nodes[self.dragging][1] = mid[1]
            elif not pinch and self.dragging is not None:
                # restore for hit-test against other nodes
                self.nodes[self.dragging][0] = self.drag_start_pos[0]
                self.nodes[self.dragging][1] = self.drag_start_pos[1]
                j = self._hit_node(mid, exclude=self.dragging) if mid is not None else -1
                if j >= 0:
                    a, b = sorted([self.connecting_from, j])
                    existing = next((e for e in self.edges if e[0] == a and e[1] == b), None)
                    if existing is None:
                        w = max(1, int(dist((self.nodes[a][0], self.nodes[a][1]),
                                            (self.nodes[b][0], self.nodes[b][1])) / 12))
                        self.edges.append([a, b, w])
                        self.parts.burst(mid, C["good"], n=22, speed=5)
                    else:
                        self.edges.remove(existing)
                        self.parts.burst(mid, C["bad"], n=22, speed=5)
                else:
                    if mid is not None:
                        self.nodes[self.dragging][0] = mid[0]
                        self.nodes[self.dragging][1] = mid[1]
                self.dragging = None
                self.connecting_from = None
                self.drag_start_pos = None
        self.last_pinch = pinch

        if self.animation is not None:
            self._animation_step()

        return mid

    # ---- algorithms ----
    def _adj(self):
        adj = {i: [] for i in range(len(self.nodes))}
        for a, b, w in self.edges:
            adj[a].append((b, w)); adj[b].append((a, w))
        return adj

    def start_animation(self):
        if self.src is None or self.src >= len(self.nodes): return
        SFX.drop()                              # algorithm launch cue
        adj = self._adj()
        steps = []
        self._final_path = []
        self._final_tree = []

        if self.alg == "BFS":
            visited = {self.src}; parent = {self.src: None}
            q = deque([self.src])
            while q:
                u = q.popleft()
                steps.append({"current": u, "visited": set(visited), "frontier": set(q),
                              "path": self._reconstruct(parent, u)})
                if self.dst is not None and u == self.dst: break
                for v, _ in adj[u]:
                    if v not in visited:
                        visited.add(v); parent[v] = u; q.append(v)
            if self.dst is not None: self._final_path = self._reconstruct(parent, self.dst)
        elif self.alg == "DFS":
            visited = set(); parent = {self.src: None}
            stack = [self.src]
            while stack:
                u = stack.pop()
                if u in visited: continue
                visited.add(u)
                steps.append({"current": u, "visited": set(visited), "frontier": set(stack),
                              "path": self._reconstruct(parent, u)})
                if self.dst is not None and u == self.dst: break
                for v, _ in adj[u]:
                    if v not in visited:
                        parent.setdefault(v, u); stack.append(v)
            if self.dst is not None: self._final_path = self._reconstruct(parent, self.dst)
        elif self.alg == "Dijkstra":
            d = {i: math.inf for i in adj}; d[self.src] = 0
            parent = {self.src: None}; visited = set()
            pq = [(0, self.src)]
            while pq:
                du, u = heapq.heappop(pq)
                if u in visited: continue
                visited.add(u)
                steps.append({"current": u, "visited": set(visited),
                              "frontier": {x for _, x in pq if x not in visited},
                              "path": self._reconstruct(parent, u)})
                if self.dst is not None and u == self.dst: break
                for v, w in adj[u]:
                    nd = du + w
                    if nd < d[v]:
                        d[v] = nd; parent[v] = u; heapq.heappush(pq, (nd, v))
            if self.dst is not None: self._final_path = self._reconstruct(parent, self.dst)
        elif self.alg == "A*":
            if self.dst is None: return
            def h(i):
                return dist((self.nodes[i][0], self.nodes[i][1]),
                            (self.nodes[self.dst][0], self.nodes[self.dst][1])) / 12
            g = {i: math.inf for i in adj}; g[self.src] = 0
            parent = {self.src: None}; visited = set()
            pq = [(h(self.src), 0, self.src)]
            while pq:
                _, gu, u = heapq.heappop(pq)
                if u in visited: continue
                visited.add(u)
                steps.append({"current": u, "visited": set(visited),
                              "frontier": {x for _, _, x in pq if x not in visited},
                              "path": self._reconstruct(parent, u)})
                if u == self.dst: break
                for v, w in adj[u]:
                    ng = gu + w
                    if ng < g[v]:
                        g[v] = ng; parent[v] = u
                        heapq.heappush(pq, (ng + h(v), ng, v))
            self._final_path = self._reconstruct(parent, self.dst)
        elif self.alg == "Prim":
            visited = {self.src}; parent = {self.src: None}
            pq = [(w, self.src, v) for v, w in adj[self.src]]
            heapq.heapify(pq)
            tree_edges = []
            while pq and len(visited) < len(self.nodes):
                w, u, v = heapq.heappop(pq)
                if v in visited: continue
                visited.add(v); parent[v] = u; tree_edges.append((u, v, w))
                steps.append({"current": v, "visited": set(visited),
                              "frontier": {x for _, _, x in pq if x not in visited},
                              "path": [], "tree": list(tree_edges)})
                for nv, nw in adj[v]:
                    if nv not in visited:
                        heapq.heappush(pq, (nw, v, nv))
            self._final_tree = tree_edges
        else:
            return

        if not steps: return
        self.animation = {"steps": steps, "i": -1, "t0": time.time(), "dt": 0.55}
        self._render_state = steps[0]

    def _animation_step(self):
        a = self.animation
        elapsed = time.time() - a["t0"]
        idx = int(elapsed / a["dt"])
        if idx >= len(a["steps"]):
            self._render_state = a["steps"][-1]
            self.animation = None
            return
        if idx != a["i"]:
            a["i"] = idx
            self._render_state = a["steps"][idx]
            cur = self._render_state["current"]
            if 0 <= cur < len(self.nodes):
                x, y, _ = self.nodes[cur]
                self.parts.burst((x, y), C["accent"], n=10, speed=3, life=0.5)

    def _reconstruct(self, parent, end):
        if end is None or end not in parent: return []
        path, cur = [], end
        while cur is not None:
            path.append(cur); cur = parent[cur]
        return list(reversed(path))

    def reset_or_wipe(self):
        if time.time() - self._last_reset < 1.0:
            # Hard wipe: drop both nodes and edges. Audio cue matches the
            # gravity of the action.
            self.nodes.clear(); self.edges.clear(); self.next_id = 0
            self.src = self.dst = None
            SFX.trash()
        else:
            SFX.click()
        self.animation = None
        self._render_state = None
        self._final_path = []
        self._final_tree = []
        self._last_reset = time.time()

    def _is_path_edge(self, a, b, path):
        for i in range(len(path) - 1):
            if (path[i] == a and path[i + 1] == b) or (path[i] == b and path[i + 1] == a):
                return True
        return False

    def _draw_dwell_bar(self, img, p1, p2, t):
        x1, y1 = p1; x2, y2 = p2
        cv2.rectangle(img, (x1, y1), (x2, y2), C["panelHi"], -1)
        cv2.rectangle(img, (x1, y1), (int(x1 + (x2 - x1) * t), y2), C["accent"], -1)

    def _draw_dwell_ring(self, img, c, r, t):
        cv2.ellipse(img, c, (r, r), -90, 0, int(360 * t), C["accent"], 3, cv2.LINE_AA)

    def draw(self, img, hands, pinch_pos):
        cx1, cy1, cx2, cy2 = self.CANVAS
        panel(img, (cx1, cy1), (cx2, cy2), alpha=0.55)
        for x in range(cx1, cx2, 40):
            cv2.line(img, (x, cy1), (x, cy2), (50, 46, 64), 1, cv2.LINE_AA)
        for y in range(cy1, cy2, 40):
            cv2.line(img, (cx1, y), (cx2, y), (50, 46, 64), 1, cv2.LINE_AA)

        rs = self._render_state
        visited  = rs["visited"]  if rs else set()
        frontier = rs["frontier"] if rs else set()
        cur      = rs["current"]  if rs else None
        path     = rs["path"]     if rs else []
        tree     = rs.get("tree", []) if rs else []
        final_path = self._final_path
        final_tree = self._final_tree if self.alg == "Prim" else []

        # edges
        for a, b, w in self.edges:
            p1 = (self.nodes[a][0], self.nodes[a][1])
            p2 = (self.nodes[b][0], self.nodes[b][1])
            col, thick = C["edge"], 2
            if self.alg == "Prim":
                in_final = any((u == a and v == b) or (u == b and v == a) for u, v, _ in final_tree)
                in_step  = any((u == a and v == b) or (u == b and v == a) for u, v, _ in tree)
                if in_final: col, thick = C["good"], 5
                elif in_step: col, thick = C["good"], 4
            else:
                if final_path and self._is_path_edge(a, b, final_path):
                    col, thick = C["path"], 5
                elif path and self._is_path_edge(a, b, path):
                    col, thick = C["path"], 3
            cv2.line(img, p1, p2, col, thick, cv2.LINE_AA)
            mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            cv2.circle(img, (mx, my), 11, C["panel"], -1, cv2.LINE_AA)
            text(img, str(w), (mx - 7, my + 4), 0.42, C["muted"])

        # nodes
        for i, (x, y, nid) in enumerate(self.nodes):
            color = C["node"]
            if i in visited:  color = C["visited"]
            if i in frontier: color = C["frontier"]
            if cur == i:      color = C["current"]
            if i == self.src: color = C["src"]
            if i == self.dst: color = C["dst"]
            glow_circle(img, (x, y), 20, color, glow=2)
            text_center(img, str(nid), (x, y), 0.6, (20, 20, 20), 2)

        # algorithm chips
        for a, (x1, y1, x2, y2) in self._alg_rects():
            sel = (a == self.alg)
            rounded_rect(img, (x1, y1), (x2, y2), C["panel"], radius=12, thickness=-1)
            rounded_rect(img, (x1, y1), (x2, y2), C["accent"] if sel else C["panelHi"], radius=12, thickness=2)
            text(img, a, (x1 + 18, y1 + 32), 0.62, C["fg"] if sel else C["muted"], 2 if sel else 1)

        # run / clear
        for name, (x1, y1, x2, y2), col in self._run_rects():
            rounded_rect(img, (x1, y1), (x2, y2), C["panel"], radius=12, thickness=-1)
            rounded_rect(img, (x1, y1), (x2, y2), col, radius=12, thickness=2)
            text(img, name, (x1 + 14, y1 + 34), 0.7, col, 2)

        # dwell overlay
        if self.dwell_progress > 0 and self.dwell_target is not None:
            kind = self.dwell_target[0]
            if kind == "alg":
                for a, (x1, y1, x2, y2) in self._alg_rects():
                    if a == self.dwell_target[1]:
                        self._draw_dwell_bar(img, (x1 + 10, y2 - 6), (x2 - 10, y2 - 2), self.dwell_progress); break
            elif kind == "btn":
                for name, (x1, y1, x2, y2), _ in self._run_rects():
                    if name == self.dwell_target[1]:
                        self._draw_dwell_bar(img, (x1 + 8, y2 - 6), (x2 - 8, y2 - 2), self.dwell_progress); break
            elif kind == "node":
                i = self.dwell_target[1]
                if 0 <= i < len(self.nodes):
                    x, y, _ = self.nodes[i]
                    self._draw_dwell_ring(img, (x, y), 30, self.dwell_progress)
            elif kind == "add":
                rh = hands["Right"]
                if rh is not None:
                    self._draw_dwell_ring(img, rh.tip, 24, self.dwell_progress)

        # status
        text(img, f"Algorithm: {self.alg}", (260, 105), 0.6, C["fg"], 2)
        s = "-" if self.src is None else f"#{self.nodes[self.src][2]}"
        d = "-" if self.dst is None else f"#{self.nodes[self.dst][2]}"
        text(img, f"src {s}   dst {d}   nodes {len(self.nodes)}   edges {len(self.edges)}",
             (260, 130), 0.5, C["muted"])

        # Iter 139: split the bottom-of-canvas hint into two stacked lines
        # so it scans more like a tip card than a 150-char banner ribbon.
        text(img, "Point: hover ALG / node / empty space (dwell)  ·  "
                  "Double-dwell CLEAR to wipe",
             (250, H - 68), 0.42, C["muted"])
        text(img, "Pinch: drag a node, drop on another = toggle edge, "
                  "drop in empty space = move",
             (250, H - 50), 0.42, C["muted"])


# ============================================================
# Paint mode
# ============================================================
class PaintMode:
    NAME = "PAINT"

    def __init__(self, particles):
        self.parts = particles
        self.canvas = np.zeros((H, W, 3), dtype=np.uint8)
        self.strokes = []
        self.current = None
        self.thickness = 6
        self.cursor_w = 6
        self.cursor_pos = None
        self.palette = [C["accent"], C["good"], C["bad"], (255, 255, 255), C["accent2"], (250, 200, 90)]
        # Iter 116: restore last-used palette index across launches.
        try:
            idx = int(_PREFS.get("paint_color_idx", 0))
        except (TypeError, ValueError):
            idx = 0
        if not (0 <= idx < len(self.palette)):
            idx = 0
        self.color = self.palette[idx]
        self._last_palm = False
        self._last_fist = False
        # Iter 254: auto-save signal. Palm-clear writes the bare paint
        # canvas to FILES_SOURCE/paint_<ts>.png before wiping so the
        # destructive gesture is recoverable. The controller checks
        # this flag after each update tick to refresh FilesMode + fire
        # the green recv flash on the just-saved row (parity w/ web
        # Iter 253).
        self._pending_autosave = None    # Path or None
        # Iter 256: fade-out ghosts of recently-undone strokes (parity
        # w/ web Iter 255). Each entry is {"stroke", "start"}; draw()
        # paints them on top of the live canvas with decaying alpha
        # so the user sees WHICH stroke just disappeared. Cleared as
        # entries age past GHOST_LIFE_S.
        self._ghost_strokes = []
        self.GHOST_LIFE_S = 0.42
        # Iter 325: restore persisted strokes (if any) so a relaunch
        # doesn't wipe in-progress paint work. Parity w/ web Iter 324.
        # _rebuild stamps them onto self.canvas immediately. Save is
        # throttled via _last_persist_t in update().
        loaded = paint_load()
        if loaded:
            self.strokes = loaded
            try:
                self._rebuild()
            except Exception:
                self.canvas[:] = 0
        # Iter 386: one-shot toast on first PaintMode entry per session
        # when strokes were restored from disk — makes Iter 325 paint
        # persistence discoverable without needing a draw to verify.
        self._restored_count = len(self.strokes)
        self._restored_announced = False
        self._last_persist_t = 0.0
        self.PERSIST_INTERVAL_SEC = 2.0
        self._last_persist_hash = -1

    def _persist_if_due(self):
        """Iter 325: throttled save. Called once per update tick; only
        writes to disk when (a) >=PERSIST_INTERVAL_SEC since last
        attempt AND (b) the stroke set actually changed since the
        last successful save."""
        now = time.time()
        if now - self._last_persist_t < self.PERSIST_INTERVAL_SEC:
            return
        self._last_persist_t = now
        # Cheap change check: hash the (sample-count per stroke + len
        # of strokes) tuple. False positives are fine — they just
        # cause an extra serialize/write attempt.
        sig = hash(tuple(len(s) for s in self.strokes))
        if sig == self._last_persist_hash:
            return
        if paint_save(self.strokes):
            self._last_persist_hash = sig

    def _push_ghost(self, stroke):
        if not stroke or len(stroke) < 2:
            return
        self._ghost_strokes.append({
            "stroke": stroke, "start": time.time(),
        })

    def _stamp_segment(self, p1, p2, color, width, alpha=1.0):
        """Bake one stroke segment onto self.canvas with a glow halo
        (wider, dimmer pass) then a crisp foreground pass. Uses local
        bounding-box overlays so the cost stays proportional to segment
        length, not full-frame size.
        Iter 252: per-stroke alpha multiplies both the glow halo blend
        weight AND the foreground line (via addWeighted instead of a
        direct cv2.line overwrite). alpha=1.0 reproduces the pre-iter
        behaviour exactly so older code paths and undo rebuild stay
        visually identical."""
        x1, y1 = p1
        x2, y2 = p2
        pad = width + 12
        bx1 = max(0, min(x1, x2) - pad)
        by1 = max(0, min(y1, y2) - pad)
        bx2 = min(W, max(x1, x2) + pad)
        by2 = min(H, max(y1, y2) + pad)
        if bx2 <= bx1 or by2 <= by1:
            return
        a = max(0.0, min(1.0, alpha))
        # Local overlay for the glow halo pass (alpha blended).
        sub = self.canvas[by1:by2, bx1:bx2]
        ov = sub.copy()
        cv2.line(ov, (x1 - bx1, y1 - by1), (x2 - bx1, y2 - by1),
                 color, width + 6, cv2.LINE_AA)
        glow_w = 0.35 * a
        cv2.addWeighted(ov, glow_w, sub, 1.0 - glow_w, 0, sub)
        # Crisp foreground line on top. When alpha=1.0 the addWeighted
        # call below reduces to a direct copy of `fg` onto `sub` —
        # identical to the previous overwrite path.
        if a >= 0.999:
            cv2.line(sub, (x1 - bx1, y1 - by1), (x2 - bx1, y2 - by1),
                     color, width, cv2.LINE_AA)
        else:
            fg = sub.copy()
            cv2.line(fg, (x1 - bx1, y1 - by1), (x2 - bx1, y2 - by1),
                     color, width, cv2.LINE_AA)
            cv2.addWeighted(fg, a, sub, 1.0 - a, 0, sub)
        self.canvas[by1:by2, bx1:bx2] = sub

    def _stamp_arc(self, p0, p1, p2, color, width, alpha=1.0):
        """Iter 247: stamp a quadratic arc that starts at midpoint(p0,p1),
        bends through p1 as the control, and ends at midpoint(p1,p2).
        Approximated as a chain of short straight stamps so the existing
        local-overlay glow pipeline still applies. Adjacent arcs join at
        midpoints with C0 + tangent continuity — strokes read as smooth
        curves rather than poly-line zig-zags. Parity with web Iter 246."""
        m1x = (p0[0] + p1[0]) // 2
        m1y = (p0[1] + p1[1]) // 2
        m2x = (p1[0] + p2[0]) // 2
        m2y = (p1[1] + p2[1]) // 2
        arc_len = (math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                   + math.hypot(p2[0] - p1[0], p2[1] - p1[1])) / 2.0
        steps = max(2, min(16, int(arc_len / 4.0)))
        prev = (m1x, m1y)
        for k in range(1, steps + 1):
            t = k / steps
            omt = 1.0 - t
            x = int(omt * omt * m1x + 2 * omt * t * p1[0] + t * t * m2x)
            y = int(omt * omt * m1y + 2 * omt * t * p1[1] + t * t * m2y)
            self._stamp_segment(prev, (x, y), color, width, alpha)
            prev = (x, y)

    def update(self, hands, pinch_state):
        # Iter 386: one-shot announce on first update after restoring
        # paint strokes from disk (Iter 325). Surfaces the persistence
        # feature so a user reopening the app sees "restored N strokes"
        # the moment they enter PaintMode, without needing to draw.
        if (not self._restored_announced
                and self._restored_count > 0):
            _n = self._restored_count
            _set_undo_toast(
                f"restored {_n} paint stroke"
                + ("" if _n == 1 else "s"))
            self._restored_announced = True
        # Iter 325: throttled persist to the sidecar so a relaunch
        # restores in-progress strokes. Runs every tick (self-gates
        # by time + change-hash), even on no-hand frames so a
        # post-draw idle still flushes the last sample.
        self._persist_if_due()
        rh = hands["Right"]
        if rh is None:
            self.current = None
            self.cursor_pos = None
            self._last_palm = False
            self._last_fist = False
            return None
        # Brush width from pinch ratio. Open hand -> thick; near-pinch -> thin.
        r = rh.pinch_ratio
        wt = max(0.0, min(1.0, (r - 0.55) / 0.85))
        self.cursor_w = int(2 + 10 * wt)
        self.thickness = self.cursor_w
        # Iter 252: brush opacity from pinch ratio (parity w/ web Iter
        # 251). Captured at stroke start (alongside width) so each
        # stroke reads as a single ribbon: faint pinch = faint hairline,
        # open hand = bold opaque ribbon. Mid-stroke pinch changes don't
        # alter the in-flight stroke — user gets a fresh sample on the
        # next stroke break.
        self.cursor_a = 0.35 + 0.65 * wt
        self.cursor_pos = rh.tip
        if rh.is_palm:
            if not self._last_palm:
                # Iter 154: parity with web — fire SFX.click on the palm
                # clear and fist undo edges so the gesture has an audible
                # confirmation matching the visual canvas change.
                if self.strokes:
                    SFX.click()
                    # Iter 254: AUTO-SAVE BEFORE CLEAR (parity w/ web
                    # Iter 253). Drop the bare paint canvas into source
                    # as paint_<ts>.png BEFORE the wipe so the gesture
                    # never destroys work without a recoverable artifact.
                    # Best-effort: any failure (disk full, FILES_SOURCE
                    # missing, imwrite fails) just gets swallowed so
                    # the clear itself always succeeds.
                    # Iter 489: capture stroke count before wipe so the
                    # auto-save toast can append it (parity w/ K save
                    # Iter 474). _pending_autosave used to be just the
                    # snap_path; now also carries the count.
                    try:
                        ts = time.strftime("%Y%m%d_%H%M%S")
                        FILES_SOURCE.mkdir(parents=True, exist_ok=True)
                        snap_path = FILES_SOURCE / f"paint_{ts}.png"
                        _sn = sum(1 for s in self.strokes
                                  if s and len(s) >= 2)
                        if cv2.imwrite(str(snap_path), self.canvas):
                            self._pending_autosave = (snap_path, _sn)
                            try:
                                push_activity("paint", "source",
                                              [snap_path.name], "move")
                            except Exception:
                                pass
                    except Exception:
                        pass
                self.canvas[:] = 0
                self.strokes.clear()
                self.current = None
            self._last_palm = True
            return rh.tip
        self._last_palm = False
        if rh.is_fist:
            if not self._last_fist and self.strokes:
                # Iter 256: capture the popped stroke as a fade-out
                # ghost so the user sees what got undone instead of a
                # silent canvas snap.
                popped = self.strokes.pop()
                self._push_ghost(popped)
                self._rebuild()
                # Iter 373: count paint-stroke undos in the UN stats
                # cell. Previously only file-op undos bumped UN, so a
                # session of paint-undos read as zero undo activity.
                stats_bump("undo")
                SFX.click()
            self._last_fist = True
            self.current = None
            return rh.tip
        self._last_fist = False
        if rh.fingers[1] and rh.fingers[2] and not rh.fingers[3] and not rh.fingers[4]:
            self.current = None
            return rh.tip
        if rh.fingers[1] and not rh.fingers[2]:
            # Iter 126: palette swatches moved from y=50 to y=110 so they sit
            # below the HUD tab strip (which alpha-blends over y=10..80) and
            # are no longer half-obscured behind it. Gate raised to <150 so
            # the index-finger pick zone still wraps the new swatch row.
            if rh.tip[1] < 150:
                for i, col in enumerate(self.palette):
                    cx = 360 + i * 60; cy = 110; r = 22
                    if dist((cx, cy), rh.tip) < r:
                        if self.color != col:
                            self.color = col
                            # Iter 116: persist last-used palette index.
                            _PREFS["paint_color_idx"] = i
                            prefs_save(_PREFS)
                            # Iter 125: audible click on actual palette swap
                            # (web already does this; matches that behaviour).
                            SFX.click()
                        self.current = None
                        return rh.tip
            p = rh.tip
            if self.current is None:
                self.current = [(p, self.color, self.thickness,
                                 self.cursor_a)]
                self.strokes.append(self.current)
                # Iter 348: bump PT stats cell on rising edge of a
                # new stroke (parity w/ MV / TR / UN counters).
                stats_bump("paint")
            else:
                last = self.current[-1][0]
                if dist(last, p) > 2:
                    # Iter 247: smoothed stamping. The first new sample of
                    # a stroke can only draw straight from p0 to the
                    # midpoint of p0/p1; from the third sample onward we
                    # stamp a quadratic arc through consecutive triplets
                    # so adjacent arcs share tangents at their midpoints.
                    # Iter 252: stroke alpha is sampled from the FIRST
                    # sample of the stroke (mirrors how width is sampled
                    # there) so a stroke reads as a single ribbon, not a
                    # gradient.
                    stroke_a = self.current[0][3] if len(self.current[0]) > 3 else 1.0
                    if len(self.current) == 1:
                        mx = (last[0] + p[0]) // 2
                        my = (last[1] + p[1]) // 2
                        self._stamp_segment(last, (mx, my),
                                            self.color, self.thickness,
                                            stroke_a)
                    else:
                        prev_prev = self.current[-2][0]
                        self._stamp_arc(prev_prev, last, p,
                                        self.color, self.thickness,
                                        stroke_a)
                    self.current.append((p, self.color, self.thickness,
                                         stroke_a))
            self.parts.trail(p, self.color, n=1)
            return rh.tip
        self.current = None
        return rh.tip

    def _rebuild(self):
        # Iter 247: mirror the live update path so undo (which calls
        # _rebuild) reproduces the same smoothed strokes the user drew —
        # otherwise undoing one stroke would suddenly snap the rest back
        # to jagged poly-lines.
        # Iter 252: also propagate per-stroke alpha so undo doesn't
        # rasterise faint strokes at full opacity. Stroke alpha lives
        # on the first sample (matches the live capture point).
        self.canvas[:] = 0
        for stroke in self.strokes:
            if len(stroke) < 2:
                continue
            p0 = stroke[0][0]
            p1 = stroke[1][0]
            first_color = stroke[1][1]
            first_width = stroke[1][2]
            stroke_a = stroke[0][3] if len(stroke[0]) > 3 else 1.0
            mx = (p0[0] + p1[0]) // 2
            my = (p0[1] + p1[1]) // 2
            self._stamp_segment(p0, (mx, my), first_color, first_width,
                                stroke_a)
            for i in range(2, len(stroke)):
                self._stamp_arc(stroke[i - 2][0], stroke[i - 1][0],
                                stroke[i][0], stroke[i][1], stroke[i][2],
                                stroke_a)

    def _render_ghosts(self, img):
        """Iter 256: paint the recently-undone strokes onto `img` with a
        fading alpha overlay (parity w/ web Iter 255). Each ghost gets a
        per-stroke bounding-box stamp so the cost stays proportional to
        what's visible, not full-frame. Aged entries cull in-place."""
        if not self._ghost_strokes:
            return
        now = time.time()
        surviving = []
        for g in self._ghost_strokes:
            age = now - g["start"]
            if age >= self.GHOST_LIFE_S:
                continue
            stroke = g["stroke"]
            if not stroke or len(stroke) < 2:
                continue
            t = age / self.GHOST_LIFE_S
            fade = 1.0 - t
            # Stroke color/width live on its second sample (matches the
            # _rebuild convention); alpha lives on the first sample.
            color = stroke[1][1]
            width = stroke[1][2]
            stroke_a = stroke[0][3] if len(stroke[0]) > 3 else 1.0
            a_eff = max(0.0, min(1.0, stroke_a * fade * 0.85))
            if a_eff < 0.02:
                surviving.append(g)
                continue
            pts = [s[0] for s in stroke]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            wt = max(1, int(width + 6 * t))  # slightly fattens as it dissolves
            pad = wt + 8
            bx1 = max(0, min(xs) - pad)
            by1 = max(0, min(ys) - pad)
            bx2 = min(W, max(xs) + pad)
            by2 = min(H, max(ys) + pad)
            if bx2 <= bx1 or by2 <= by1:
                surviving.append(g)
                continue
            sub = img[by1:by2, bx1:bx2]
            ov = sub.copy()
            for i in range(1, len(pts)):
                p1 = (pts[i - 1][0] - bx1, pts[i - 1][1] - by1)
                p2 = (pts[i][0] - bx1,     pts[i][1] - by1)
                cv2.line(ov, p1, p2, color, wt, cv2.LINE_AA)
            cv2.addWeighted(ov, a_eff, sub, 1.0 - a_eff, 0, sub)
            img[by1:by2, bx1:bx2] = sub
            surviving.append(g)
        self._ghost_strokes = surviving

    def draw(self, img, hands, pinch_pos):
        mask = self.canvas.any(axis=2)
        img[mask] = self.canvas[mask]
        # Iter 256: overlay any fade-out ghosts AFTER the live canvas
        # so they read on top while dissolving.
        self._render_ghosts(img)
        # Palette: selected swatch gets a glow halo for instant readability.
        for i, col in enumerate(self.palette):
            cx = 360 + i * 60; cy = 110; r = 22
            if col == self.color:
                overlay = img.copy()
                cv2.circle(overlay, (cx, cy), r + 8, col, -1, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
            cv2.circle(img, (cx, cy), r, col, -1, cv2.LINE_AA)
            if col == self.color:
                cv2.circle(img, (cx, cy), r + 4, C["fg"], 2, cv2.LINE_AA)
        # Cursor preview: filled disc + outer ring sized to current width.
        if self.cursor_pos is not None:
            cx, cy = self.cursor_pos
            overlay = img.copy()
            cv2.circle(overlay, (cx, cy), max(1, self.cursor_w // 2),
                       self.color, -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
            cv2.circle(img, (cx, cy), self.cursor_w + 4, self.color, 1,
                       cv2.LINE_AA)
        # Legend panel (left). Matches the rest of the HUD chrome.
        # Iter 137: split each row into two text() calls with absolute x
        # for the verb column so cv2's proportional font (FONT_HERSHEY_DUPLEX)
        # doesn't smear the columns out of alignment.
        # Iter 377: panel grew 18px taller to fit the new "K save"
        # row. Rendering order is identical; only the bottom-anchored
        # brush readout shifts down with the panel.
        panel(img, (20, 130), (260, 270), alpha=0.72)
        text(img, "PAINT", (32, 152), 0.4, C["muted"])
        gx, vx = 32, 160                   # gesture column / verb column
        rows = [
            ("index",          "draw"),
            ("two fingers",    "new stroke"),
            ("fist / Z",       "undo"),
            ("palm / Shift+Z", "clear all"),
            # Iter 377: surface K (global screenshot key) in the
            # PaintMode legend — in PAINT it saves the bare paint
            # canvas as paint_<ts>.png in source, which was findable
            # only in the global Help overlay.
            ("K",              "save as PNG"),
        ]
        for i, (g, v) in enumerate(rows):
            y = 174 + i * 18
            text(img, g, (gx, y), 0.42, C["fg"])
            text(img, v, (vx, y), 0.42, C["fg"])
        # Iter 368: replace the static "pinch = thinner" hint with a
        # live brush-thickness readout in the current paint color so
        # the user can see WHERE in the 2-12px range their pinch sits
        # without having to draw a test stroke first.
        text(img, f"brush", (32, 264), 0.40, C["muted"])
        text(img, f"{self.cursor_w}px",
             (78, 264), 0.42, self.color, 1, shadow=False)
        text(img, "(pinch = thinner)",
             (120, 264), 0.36, C["muted"])


# ============================================================
# Orbit mode (3D file network you can spin/zoom with your palms)
# ============================================================
class OrbitMode:
    """
    Folder-centric orbit view.

      - 3 large folder nodes (source / archive / keep) float in 3D space.
      - Either palm rotates; both palms zoom; either fist resets.
      - Either pointing index finger over a folder for 0.7 s drills in.
      - Drill-in modal shows the file list. Open palm (any hand) closes it.
      - Either pinch on a folder lets you drag it around in 3D.
    """
    NAME = "ORBIT"
    # (name, path-placeholder, BGR-color, kind)
    #   kind="move"  -> drillable, drag-drop moves files in
    #   kind="trash" -> NOT drillable, drag-drop arms a two-hand confirm modal
    FOLDER_SPECS = [
        ("source",  None, (88, 168, 255), "move"),
        ("archive", None, (102, 220, 130), "move"),
        ("keep",    None, (200, 200, 90),  "move"),
        ("trash",   None, (90, 90, 240),   "trash"),
    ]

    def __init__(self, particles):
        self.parts = particles
        # Iter 338: restore last-known camera so re-entering ORBIT
        # keeps the user's preferred angle/zoom across sessions.
        # Clamped to the same ranges enforced by the pan/zoom code.
        try:
            self.yaw = float(_PREFS.get("orbit_yaw", 0.0))
            self.pitch = clamp(
                float(_PREFS.get("orbit_pitch", 0.0)), -1.3, 1.3)
            self.zoom = clamp(
                float(_PREFS.get("orbit_zoom", 1.0)), 0.3, 4.0)
        except (TypeError, ValueError):
            self.yaw, self.pitch, self.zoom = 0.0, 0.0, 1.0
        # Throttle state for the periodic save below.
        self._orbit_pref_last_save_t = 0.0
        self._orbit_pref_last_saved = (self.yaw, self.pitch, self.zoom)
        # Iter 344: one-shot toast announcement when the persisted
        # camera (Iter 338) is restored on first entry to ORBIT this
        # session. Only fires when the loaded view is non-default
        # (i.e., user actually had a saved view) so users who haven't
        # used persistence aren't nagged. Flipped on first update().
        self._cam_restored_announced = False
        # Iter 400: companion announcement for restored 3D folder
        # positions (Iter 351). Counted during refresh — see below —
        # and surfaced once on first update if any nodes came back
        # from a persisted arrangement rather than the default layout.
        self._nodes_restored_count = 0
        self._nodes_restored_announced = False
        self.focal = 700.0
        self.prev_palm = None
        self.prev_palm_hand = None
        self.prev_two_dist = None
        self.idle_spin = False
        self._last_hands_t = time.time()      # last time ANY hand was seen
        self.IDLE_AFTER_SEC = 3.0
        self.idle_spin_rate = 0.0             # eased toward 0.004 when idle
        self.last_pinch = {"Left": False, "Right": False}
        self.last_palm = {"Left": False, "Right": False}
        # Fist reset requires sustained fist for FIST_DWELL_SEC. Single-frame
        # rising-edge was firing accidentally when the user opened their hand
        # after a both-palm zoom — one transitional frame got classified as a
        # fist and reset_view() yanked zoom back to 1.0.
        self.fist_since = {"Left": None, "Right": None}
        self.fist_fired = {"Left": False, "Right": False}
        self.dragging = None
        self.drag_by = None
        self.drag_start_node = None
        self.drag_start_screen = None
        self.hover_node = None
        self.drill_index = None
        self.drill_scroll = 0          # top row index inside drill
        self.drill_scroll_f = 0.0      # continuous accumulator (sub-row)
        self.dwell = DwellClicker(dwell=0.7, radius=44)
        self.dwell_progress = 0.0
        self.dwell_target = None
        # Carried-file drag (1+ files; started by pinch+move on a row in the
        # drill modal, persists until pinch is released in the 3D scene).
        self.drag_files = []
        self.drag_file_from = None
        self.drag_file_by = None
        self.drag_file_pos = None
        self.drag_lost = 0
        self.drop_target = None
        # Drill selection state. Selection by POINT + 0.5s dwell (toggle).
        # Pinch in drill is always a drag start (no tap-vs-drag ambiguity).
        self.drill_selected = set()        # set of Paths
        self.row_dwell = DwellClicker(dwell=0.5, radius=60)
        self.row_dwell_prog = 0.0
        self.row_dwell_target = None
        self.row_dwell_pt = None           # last fingertip pos for ring rendering
        # Drop on TRASH node: pending two-hand confirm.
        self.pending_trash = None          # (files, start_ts, confirm_hand) or None
        self.success_flash = []
        self.error_flash = []
        self.nodes = []
        self.refresh()

    LOST_TOLERANCE = 12
    TAP_RADIUS = 28  # px movement from pinch start to upgrade to drag

    DEFAULT_POSITIONS = {
        # x, y, z chosen so no two folders share a coordinate -- any yaw/pitch
        # rotation keeps them visually separated.
        "source":  (-280, -40,   60),
        "archive": ( 280,  40,  -60),
        "keep":    (-100,  80,  180),
        "trash":   ( 120,  -100, 240),
    }

    def refresh(self):
        paths = {"source":  FILES_SOURCE,
                 "archive": FILES_WORKSPACE / "archive",
                 "keep":    FILES_WORKSPACE / "keep",
                 "trash":   None}
        prev_pos = {n["name"]: n["pos"] for n in self.nodes} if self.nodes else {}
        # Iter 351: persisted 3D folder positions — restored on first
        # refresh after a fresh app launch so a user-arranged ORBIT
        # layout survives restarts. Coerced to [x, y, z] floats and
        # ignored on shape mismatch so a corrupt prefs entry can't
        # crash the renderer.
        saved_pos = {}
        try:
            raw = _PREFS.get("orbit_node_positions", {}) or {}
            if isinstance(raw, dict):
                for nm, p3 in raw.items():
                    if (isinstance(p3, (list, tuple)) and len(p3) == 3
                            and all(isinstance(x, (int, float))
                                    for x in p3)):
                        saved_pos[str(nm)] = [float(p3[0]),
                                              float(p3[1]),
                                              float(p3[2])]
        except Exception:
            saved_pos = {}
        # Iter 358: honor the FILES sort mode persisted in _PREFS so
        # ORBIT drill rows match the ordering the user sees in FILES.
        # Previously cluster files were always alphabetical, which
        # was disorienting after switching from a size/mtime sort.
        # Reading _PREFS keeps OrbitMode independent of FilesMode's
        # construction order (it may not exist yet at first refresh).
        sort_mode = str(_PREFS.get("sort_mode", "name"))
        def _sort_key(_p):
            if sort_mode == "size":
                try:
                    return (-_p.stat().st_size, _p.name)
                except OSError:
                    return (0, _p.name)
            elif sort_mode == "mtime":
                try:
                    return (-_p.stat().st_mtime, _p.name)
                except OSError:
                    return (0, _p.name)
            return (0, _p.name)
        # Iter 400: count nodes that pulled their pos from saved_pos
        # rather than the default layout — only when prev_pos is
        # empty (the very first refresh). Drives the one-shot
        # "restored N node positions" toast in update() below.
        _first_refresh = not prev_pos
        _nodes_from_saved = 0
        self.nodes = []
        for name, _, col, kind in self.FOLDER_SPECS:
            default_pos = list(self.DEFAULT_POSITIONS[name])
            pos = (prev_pos.get(name)
                   or saved_pos.get(name)
                   or default_pos)
            if _first_refresh and name in saved_pos and name not in prev_pos:
                _nodes_from_saved += 1
            p = paths[name]
            if kind == "trash":
                files = []  # recycle bin contents not enumerated
            else:
                files = sorted([f for f in p.iterdir() if f.is_file()],
                               key=_sort_key) if p.exists() else []
            self.nodes.append({"name": name, "path": p, "color": col, "kind": kind,
                               "pos": pos, "files": files})
        # Iter 317: user-drawn custom clusters (Iter 301) also appear
        # as Orbit nodes, with a hashed-name fallback 3D position so
        # they don't collide with the stock four and stay stable
        # across reloads. Parity w/ web Iter 316. Each maps to a
        # FILES_WORKSPACE/<cluster-N>/ folder created at finalize
        # time, so files dropped on them in FILES mode also surface
        # here once Orbit refresh runs.
        for uc in _USER_CLUSTERS:
            nm = uc["name"]
            default_pos = _fallback_pos3_py(nm)
            pos = (prev_pos.get(nm)
                   or saved_pos.get(nm)
                   or default_pos)
            if _first_refresh and nm in saved_pos and nm not in prev_pos:
                _nodes_from_saved += 1
            p = FILES_WORKSPACE / nm
            files = (sorted([f for f in p.iterdir() if f.is_file()],
                            key=_sort_key)
                     if p.exists() else [])
            self.nodes.append({"name": nm, "path": p,
                               "color": uc["color"], "kind": "move",
                               "pos": pos, "files": files})
        if _first_refresh:
            self._nodes_restored_count = _nodes_from_saved
        if self.drill_index is not None and self.drill_index >= len(self.nodes):
            self.drill_index = None

    def reset_view(self):
        # Ease yaw/pitch/zoom toward defaults over ~0.45s instead of snapping.
        self._reset_anim = {
            "start": time.time(), "dur": 0.45,
            "from_y": self.yaw, "from_p": self.pitch, "from_z": self.zoom,
        }
        self.idle_spin = False

    def _tick_reset_anim(self):
        ra = getattr(self, "_reset_anim", None)
        if ra is None:
            return
        t = (time.time() - ra["start"]) / ra["dur"]
        if t >= 1.0:
            self.yaw, self.pitch, self.zoom = 0.0, 0.0, 1.0
            self._reset_anim = None
            return
        k = 1.0 - (1.0 - t) ** 3
        self.yaw   = ra["from_y"] * (1 - k)
        self.pitch = ra["from_p"] * (1 - k)
        self.zoom  = ra["from_z"] + (1.0 - ra["from_z"]) * k

    def _draw_holo_floor(self, img):
        """Perspective-projected grid floor. Pure visual; sits underneath
        the folder cluster so they read as floating objects on a surface.
        Mirrors the web Orbit floor (Iter 22).

        Implementation note: we render all lines into a single black overlay
        with per-line alpha encoded in the line color brightness, then blend
        the whole overlay once. This is ~20x cheaper than per-line addWeighted
        and keeps the frame budget intact at 60fps."""
        ground_y = 160.0
        half_extent = 380.0
        cells = 10
        step = (half_extent * 2) / cells
        breath = 0.85 + 0.15 * math.sin(time.time() * 4.5)
        col = (255, 214, 124)  # accent cyan in BGR
        overlay = np.zeros_like(img)
        any_drawn = False
        for i in range(cells + 1):
            v = -half_extent + i * step
            edge_fade = 1.0 - 0.7 * (abs(v) / half_extent) ** 2
            line_a = max(0.0, min(1.0, edge_fade * breath))
            if line_a < 0.06:
                continue
            tinted = tuple(int(c * line_a) for c in col)
            ax, ay, az, _ = self._project((v, ground_y, -half_extent))
            bx, by, bz, _ = self._project((v, ground_y,  half_extent))
            if az > -200 or bz > -200:
                cv2.line(overlay, (int(ax), int(ay)), (int(bx), int(by)),
                         tinted, 1, cv2.LINE_AA)
                any_drawn = True
            cx, cy, cz, _ = self._project((-half_extent, ground_y, v))
            dx, dy, dz, _ = self._project(( half_extent, ground_y, v))
            if cz > -200 or dz > -200:
                cv2.line(overlay, (int(cx), int(cy)), (int(dx), int(dy)),
                         tinted, 1, cv2.LINE_AA)
                any_drawn = True
        # Center crosshair: a small circle exactly at origin on the floor.
        ox, oy, oz, _ = self._project((0, ground_y, 0))
        if oz > -200:
            cv2.circle(overlay, (int(ox), int(oy)), 6,
                       tuple(int(c * breath) for c in col), 1, cv2.LINE_AA)
            any_drawn = True
        if any_drawn:
            # Additive blend gives the lines a glow-on-black feel without
            # darkening the underlying image where the overlay is black.
            cv2.add(img, overlay, dst=img)

    def _draw_cluster_connections(self, img):
        """Faint connection lines between non-trash cluster centers,
        brighter during a live pulse on the pair. Mirrors web Iter 26."""
        live = [n for n in self.nodes if n.get("kind") != "trash"]
        if len(live) < 2:
            return
        overlay = np.zeros_like(img)
        any_drawn = False
        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                a = self._project(live[i]["pos"])
                b = self._project(live[j]["pos"])
                age = _pulse_age01(live[i]["name"], live[j]["name"])
                if age < 0:
                    line_a = 0.18
                else:
                    line_a = min(1.0, 0.18 + (1.0 - age) * 0.55)
                col = (255, 214, 124)  # accent cyan in BGR
                tinted = tuple(int(c * line_a) for c in col)
                cv2.line(overlay, (int(a[0]), int(a[1])),
                         (int(b[0]), int(b[1])),
                         tinted, 1 if age < 0 else 2, cv2.LINE_AA)
                any_drawn = True
        if any_drawn:
            cv2.add(img, overlay, dst=img)

    def _draw_cluster_pulses(self, img):
        """Animated dot+trail traveling along each live pulse's connection
        line. Called after folders so it draws on top."""
        if not _PULSES:
            return
        # Look up node positions by name.
        pos = {n["name"]: self._project(n["pos"]) for n in self.nodes}
        now = time.time()
        for p in _PULSES:
            if p["from"] not in pos or p["to"] not in pos:
                continue
            t = (now - p["start"]) / _PULSE_LIFE
            if t < 0 or t > 1:
                continue
            a = pos[p["from"]]
            b = pos[p["to"]]
            # Ease-out cubic
            k = 1.0 - (1.0 - t) ** 2
            x = int(a[0] + (b[0] - a[0]) * k)
            y = int(a[1] + (b[1] - a[1]) * k)
            # Trail tail in the direction of travel.
            ux, uy = b[0] - a[0], b[1] - a[1]
            mag = max(1.0, math.hypot(ux, uy))
            tail_len = 22.0
            tx = int(x - (ux / mag) * tail_len)
            ty = int(y - (uy / mag) * tail_len)
            # Render trail via gradient: blend a translucent line whose
            # alpha fades from 0 (tail) to ~0.8 (head). Two segments do.
            for seg in range(3):
                f0 = seg / 3.0
                f1 = (seg + 1) / 3.0
                sx1 = int(tx + (x - tx) * f0)
                sy1 = int(ty + (y - ty) * f0)
                sx2 = int(tx + (x - tx) * f1)
                sy2 = int(ty + (y - ty) * f1)
                alpha = 0.25 + 0.55 * f1
                overlay = img.copy()
                cv2.line(overlay, (sx1, sy1), (sx2, sy2), p["color"],
                         3 if seg == 2 else 2, cv2.LINE_AA)
                cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
            # Head dot
            overlay = img.copy()
            cv2.circle(overlay, (x, y), 4, p["color"], -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.9, img, 0.1, 0, img)

    def _project(self, p):
        x, y, z = p
        cy_, sy_ = math.cos(self.yaw), math.sin(self.yaw)
        x1 = x * cy_ + z * sy_
        z1 = -x * sy_ + z * cy_
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        y2 = y * cp - z1 * sp
        z2 = y * sp + z1 * cp
        D = self.focal * 1.8
        denom = max(60, z2 + D)
        s = self.focal / denom * self.zoom
        return (int(W // 2 + x1 * s), int(H // 2 + y2 * s), z2, s)

    def _folder_size(self, scale):
        return max(96, int(180 * scale))

    def _hit_node(self, p):
        if p is None or not self.nodes:
            return -1
        best, best_d = -1, 1e9
        proj = [(i, self._project(n["pos"])) for i, n in enumerate(self.nodes)]
        # Front-to-back so the closer folder wins ties
        proj.sort(key=lambda t: t[1][2])
        for i, (sx, sy, _, scale) in proj:
            size = self._folder_size(scale)
            half_w = size // 2 + 6
            half_h = int(size * 0.45) + 6
            if (sx - half_w <= p[0] <= sx + half_w
                    and sy - half_h <= p[1] <= sy + half_h):
                d = math.hypot(sx - p[0], sy - p[1])
                if d < best_d:
                    best_d = d
                    best = i
        return best

    def _flick_node(self, drop_pos, vel, from_name):
        """Pick a folder along the release-velocity vector. Mirrors web
        Orbit._flickCluster (Iter 52). Returns node index or -1."""
        if drop_pos is None or vel is None or not self.nodes:
            return -1
        vx, vy = vel
        speed = math.hypot(vx, vy)
        if speed < 6:
            return -1
        nvx, nvy = vx / speed, vy / speed
        best, best_score = -1, -1e9
        for i, n in enumerate(self.nodes):
            if n["name"] == from_name:
                continue
            sx, sy, _, _ = self._project(n["pos"])
            dx = sx - drop_pos[0]
            dy = sy - drop_pos[1]
            dist_ = math.hypot(dx, dy)
            if dist_ < 1:
                continue
            cos_a = (dx * nvx + dy * nvy) / dist_
            if cos_a < 0.7:
                continue
            score = cos_a * 2 - dist_ / 1000
            if score > best_score:
                best_score = score
                best = i
        return best

    @staticmethod
    def _pinch_mid(h):
        return ((h.tip[0] + h.thumb[0]) // 2, (h.tip[1] + h.thumb[1]) // 2)

    DRILL_RECT = (W // 2 - 400, 110, W // 2 + 400, H - 60)

    def _drill_visible_window(self):
        """Returns (files_slice, max_rows, top_index) consistent across hit
        testing and drawing. Slices n["files"] with the current scroll offset."""
        n = self.nodes[self.drill_index]
        px1, py1, px2, py2 = self.DRILL_RECT
        y0 = py1 + 120
        row_h = 40
        max_rows = max(1, (py2 - y0 - 40) // row_h)
        total = len(n["files"])
        max_top = max(0, total - max_rows)
        # Clamp here too in case the folder shrank after a refresh.
        top = max(0, min(self.drill_scroll, max_top))
        if top != self.drill_scroll:
            self.drill_scroll = top
            self.drill_scroll_f = float(top)
        return n["files"][top:top + max_rows], max_rows, top

    def _drill_row_rects(self):
        """Return [(path, (x1, y1, x2, y2)), ...] for files visible in the
        current drill modal. Layout must match _draw_drill exactly."""
        if self.drill_index is None:
            return []
        files, _max_rows, _top = self._drill_visible_window()
        px1, py1, _px2, _py2 = self.DRILL_RECT
        y0 = py1 + 120
        row_h = 40
        out = []
        for i, f in enumerate(files):
            y = y0 + i * row_h
            out.append((f, (px1 + 32, y, self.DRILL_RECT[2] - 32, y + row_h - 6)))
        return out

    def _hit_drill_file(self, pos):
        for f, (x1, y1, x2, y2) in self._drill_row_rects():
            if x1 <= pos[0] <= x2 and y1 <= pos[1] <= y2:
                return f
        return None

    def _unique_dest(self, src, dst_dir):
        dst = dst_dir / src.name
        if not dst.exists():
            return dst
        stem, suf = src.stem, src.suffix
        i = 1
        while (dst_dir / f"{stem} ({i}){suf}").exists():
            i += 1
        return dst_dir / f"{stem} ({i}){suf}"

    def _execute_move(self, srcs, dst_folder, col, drop_pos):
        """Move a list of files to dst_folder. Tolerates partial failure."""
        dst_dir = FILES_SOURCE if dst_folder == "source" else (FILES_WORKSPACE / dst_folder)
        moved = 0
        undo_pairs = []
        moved_names = []
        for src in srcs:
            try:
                if src.parent.resolve() == dst_dir.resolve():
                    continue
                dst = self._unique_dest(src, dst_dir)
                original_src = src
                shutil.move(str(src), str(dst))
                undo_pairs.append((dst, original_src))
                moved_names.append(src.name)
                moved += 1
            except OSError as e:
                self.error_flash.append((str(e), time.time()))
        if moved:
            self.parts.burst(drop_pos, col, n=30 + 14 * moved, speed=8)
            push_shockwave(drop_pos, col, r1=90 + 8 * moved)
            # Flight ghost toward the destination cluster's projected center
            dst_node = next((n for n in self.nodes if n["name"] == dst_folder), None)
            if dst_node:
                cx, cy, _, _ = self._project(dst_node["pos"])
                label = (srcs[0].name if len(srcs) == 1 else f"{moved} files")
                push_flight(drop_pos, (cx, cy), col, label)
                push_shockwave((cx, cy), col, r1=70, life=0.48, width=2)
            self.success_flash.append((f"moved {moved} -> {dst_folder}", time.time()))
            from_name = srcs[0].parent.name if srcs else "?"
            push_activity(from_name, dst_folder, moved_names, "move")
            push_undo(undo_pairs)
            push_pulse(from_name, dst_folder, col)
            stats_bump("move", moved)
            SFX.drop()
            push_delta_badge(from_name, -moved)
            push_delta_badge(dst_folder, +moved)
        self.refresh()
        # Drop selection entries whose underlying files are gone
        self.drill_selected = {p for p in self.drill_selected if p.exists()}

    def _execute_trash(self, srcs):
        trashed = 0
        for src in srcs:
            try:
                send2trash.send2trash(str(src))
                trashed += 1
            except Exception as e:
                self.error_flash.append((str(e), time.time()))
        if trashed:
            self.parts.burst((W // 2, H // 2), (90, 90, 240), n=40 + 12 * trashed, speed=9)
            push_shockwave((W // 2, H // 2), (90, 90, 240),
                           r1=160, life=0.62, width=4)
            # Flight ghost from center toward the trash cluster (if present)
            trash_node = next((n for n in self.nodes if n.get("kind") == "trash"), None)
            if trash_node:
                cx, cy, _, _ = self._project(trash_node["pos"])
                label = (srcs[0].name if len(srcs) == 1 else f"{trashed} files")
                push_flight((W // 2, H // 2), (cx, cy), (90, 90, 240), label)
                push_shockwave((cx, cy), (90, 90, 240),
                               r1=80, life=0.5, width=2)
            # Iter 500: grammatical singular/plural — "trashed 1 file"
            # vs "trashed 3 files" instead of always-plural "trashed
            # 1 files".
            _trash_word = "file" if trashed == 1 else "files"
            self.success_flash.append(
                (f"trashed {trashed} {_trash_word}", time.time()))
            from_name = srcs[0].parent.name if srcs else "?"
            push_activity(from_name, "trash",
                          [s.name for s in srcs[:trashed]], "trash")
            stats_bump("trash", trashed)
            SFX.trash()
            push_delta_badge(from_name, -trashed)
        self.refresh()

    def _update_drill(self, hands, pinch):
        """Drill input model:
          - PINCH on a row = immediate drag start. If row is in current
            selection, the WHOLE selection is carried; otherwise just that
            one file. Modal closes when the drag starts.
          - INDEX POINT + 0.5s dwell on a row = toggle that row's selection.
            (No tap-vs-drag ambiguity; pinch is never a tap.)
          - INDEX POINT inside the top/bottom 12% of the drill panel scrolls
            the file list (rate increases with proximity to the edge).
          - OPEN PALM rising edge = close drill, clear selection.
        """
        # 0) Edge scroll. Driven by whichever hand is pointing closest to the
        # vertical edges of the drill rect. Center band is dead zone.
        if self.drill_index is not None:
            n = self.nodes[self.drill_index]
            px1, py1, px2, py2 = self.DRILL_RECT
            y0 = py1 + 120
            row_h = 40
            max_rows = max(1, (py2 - y0 - 40) // row_h)
            total = len(n["files"])
            max_top = max(0, total - max_rows)
            scroll_rate = 0.0
            for h in ("Right", "Left"):
                hh = hands[h]
                if hh is None or not hh.is_point or pinch[h]:
                    continue
                fx, fy = hh.tip
                if not (px1 <= fx <= px2 and py1 <= fy <= py2):
                    continue
                norm = (fy - py1) / max(1, (py2 - py1))   # 0..1
                if norm < 0.12:
                    # Top edge: scroll up, faster near the very top.
                    scroll_rate = -(0.12 - norm) / 0.12 * 12.0  # rows/sec
                    break
                if norm > 0.88:
                    scroll_rate = +(norm - 0.88) / 0.12 * 12.0
                    break
            # Apply continuously (dt approx 1/60s -- close enough for UI feel).
            self.drill_scroll_f += scroll_rate * (1.0 / 60.0)
            self.drill_scroll_f = max(0.0, min(float(max_top), self.drill_scroll_f))
            self.drill_scroll = int(self.drill_scroll_f)
        # 1) Pinch on a row -> start drag
        for h in ("Right", "Left"):
            hand = hands[h]
            if hand is None or not pinch[h] or self.last_pinch[h]:
                continue
            pos = self._pinch_mid(hand)
            row = self._hit_drill_file(pos)
            if row is None:
                continue
            if row in self.drill_selected:
                files = sorted(self.drill_selected, key=lambda p: p.name)
            else:
                files = [row]
            self.drag_files = files
            self.drag_file_from = self.nodes[self.drill_index]["name"]
            self.drag_file_by = h
            self.drag_file_pos = pos
            self.drill_index = None
            return

        # 2) Point + dwell on a row -> toggle selection
        primary_pt = None
        for h in ("Right", "Left"):
            hh = hands[h]
            if hh is not None and hh.is_point and not pinch[h]:
                primary_pt = hh.tip
                break
        target_id = None
        if primary_pt is not None:
            row = self._hit_drill_file(primary_pt)
            if row is not None:
                target_id = ("row", row)
        prog, fired = self.row_dwell.update(primary_pt, target_id)
        self.row_dwell_prog = prog if target_id else 0.0
        self.row_dwell_target = target_id
        self.row_dwell_pt = primary_pt
        if fired and target_id and target_id[0] == "row":
            row_path = target_id[1]
            if row_path in self.drill_selected:
                self.drill_selected.discard(row_path)
            else:
                self.drill_selected.add(row_path)

        # 3) Open palm rising edge -> close drill and clear selection
        for h in ("Left", "Right"):
            is_palm = hands[h] is not None and hands[h].is_palm
            if is_palm and not self.last_palm[h]:
                self.drill_index = None
                self.drill_selected.clear()
                self.row_dwell_pt = None
                return

    @staticmethod
    def _hit(rect, pt):
        if rect is None or pt is None:
            return False
        x1, y1, x2, y2 = rect
        return x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2

    def update(self, hands, pinch_state):
        pinch = {"Left": pinch_state.update(hands["Left"]),
                 "Right": pinch_state.update(hands["Right"])}

        # Iter 344: one-shot toast on first ORBIT entry per session when
        # the camera was restored from _PREFS (Iter 338) to a non-default
        # view. Tells the user "your last camera angle is back, fist /
        # R to reset" without them needing to remember the persistence
        # feature. update() runs once per frame while ORBIT is active,
        # so the rising edge here is exactly first-frame-of-ORBIT.
        if not self._cam_restored_announced:
            cam_offset = (abs(self.yaw) > 0.01
                          or abs(self.pitch) > 0.01
                          or abs(self.zoom - 1.0) > 0.01)
            if cam_offset:
                _set_undo_toast("ORBIT camera restored (fist / R to reset)")
            self._cam_restored_announced = True
        # Iter 400: companion announcement for restored 3D folder
        # positions (Iter 351). Fires on first ORBIT entry when
        # one or more nodes came back from a persisted arrangement
        # rather than the default layout. Completes the "self-
        # announcing persistence" arc (cam / strokes / clusters /
        # nodes).
        if not self._nodes_restored_announced:
            _nr = self._nodes_restored_count
            if _nr > 0:
                _set_undo_toast(
                    f"ORBIT restored {_nr} node position"
                    + ("" if _nr == 1 else "s"))
            self._nodes_restored_announced = True

        # Idle attractor: if neither hand has been visible for >IDLE_AFTER_SEC,
        # let the camera drift slowly so the system feels alive instead of
        # frozen. Picks up the user's last yaw direction; ramps in/out so
        # there's no jolt at the transition.
        any_hand = hands["Left"] is not None or hands["Right"] is not None
        if any_hand:
            self._last_hands_t = time.time()
            self.idle_spin = False
        else:
            if time.time() - self._last_hands_t > self.IDLE_AFTER_SEC:
                self.idle_spin = True
        target_rate = 0.0025 if self.idle_spin else 0.0
        # Ease toward target so spin fades in / out rather than starting cold.
        self.idle_spin_rate += (target_rate - self.idle_spin_rate) * 0.05

        # --- (1) Carrying files already? Identity-track the grab hand.
        if self.drag_files:
            cands = [hands[h] for h in ("Left", "Right") if hands[h] is not None]
            if not cands:
                self.drag_lost += 1
                if self.drag_lost > self.LOST_TOLERANCE:
                    self.drag_files = []
                    self.drag_file_from = None
                    self.drag_file_by = None
                    self.drag_file_pos = None
                    self.drag_file_vel = None
                    self.drop_target = None
                    self.drag_lost = 0
            else:
                anchor = self.drag_file_pos
                gh = (min(cands, key=lambda h: dist(self._pinch_mid(h), anchor))
                      if anchor is not None else cands[0])
                gpos = self._pinch_mid(gh)
                if anchor is not None and dist(gpos, anchor) > 350:
                    # implausibly far -> probably a different hand, treat as lost
                    self.drag_lost += 1
                    if self.drag_lost > self.LOST_TOLERANCE:
                        self.drag_files = []
                        self.drag_file_from = None
                        self.drag_file_by = None
                        self.drag_file_pos = None
                        self.drop_target = None
                        self.drag_lost = 0
                elif gh.pinch_ratio < pinch_state.off:
                    # still pinching -> continue dragging; track velocity for flick
                    if self.drag_file_pos is not None:
                        ndx = gpos[0] - self.drag_file_pos[0]
                        ndy = gpos[1] - self.drag_file_pos[1]
                        vx, vy = getattr(self, "drag_file_vel", None) or (0.0, 0.0)
                        self.drag_file_vel = (vx * 0.7 + ndx * 0.3,
                                              vy * 0.7 + ndy * 0.3)
                    self.drag_file_pos = gpos
                    self.drag_file_by = gh.label
                    self.drop_target = self._hit_node(gpos)
                    self.parts.trail(gpos, C["accent"], n=1)
                    self.drag_lost = 0
                elif not pinch_state.active.get(gh.label, False):
                    # confirmed release (passed PinchState's release dwell)
                    drop = self.drag_file_pos
                    target = self._hit_node(drop) if drop else -1
                    # Flick fallback: ONLY when release landed in dead space
                    # (no node hit). Releasing on the source folder cancels
                    # the dispatch cleanly without the flick stealing the
                    # file (Iter 64).
                    if target < 0:
                        flicked = self._flick_node(drop,
                                                   getattr(self, "drag_file_vel", None),
                                                   self.drag_file_from)
                        if flicked >= 0:
                            target = flicked
                    if target >= 0 and self.nodes[target]["name"] != self.drag_file_from:
                        tn = self.nodes[target]
                        if tn.get("kind") == "trash":
                            # destructive -> require other-hand fist confirm
                            confirm_hand = "Left" if gh.label == "Right" else "Right"
                            self.pending_trash = (list(self.drag_files),
                                                  time.time(), confirm_hand)
                            SFX.click()  # Iter 133: arm cue
                        else:
                            self._execute_move(self.drag_files, tn["name"],
                                               tn["color"], drop)
                    self.drag_files = []
                    self.drag_file_from = None
                    self.drag_file_by = None
                    self.drag_file_pos = None
                    self.drag_file_vel = None
                    self.drop_target = None
                    self.drag_lost = 0
            for h in ("Left", "Right"):
                self.last_pinch[h] = pinch[h]
                self.last_palm[h] = hands[h] is not None and hands[h].is_palm
            return None

        # --- (2) Pending trash confirmation overrides everything.
        if self.pending_trash is not None:
            files, start_t, confirm_hand = self.pending_trash
            elapsed = time.time() - start_t
            ch = hands[confirm_hand]
            if ch is not None and ch.is_fist:
                self._execute_trash(files)
                self.drill_selected.clear()
                self.pending_trash = None
            elif ch is not None and ch.is_palm:
                # Iter 131: see FilesMode — surface why the modal vanished.
                self.pending_trash = None
                _set_undo_toast("trash cancelled (palm)")
                SFX.click()
            elif elapsed > TRASH_CONFIRM_SEC:
                self.pending_trash = None
                _set_undo_toast("trash cancelled (timeout)")
            for h in ("Left", "Right"):
                self.last_pinch[h] = pinch[h]
                self.last_palm[h] = hands[h] is not None and hands[h].is_palm
            return None

        # --- (3) Drill-in modal: tap = toggle selection, drag = carry,
        #         point + dwell on DELETE pill = bulk-trash with two-hand confirm.
        if self.drill_index is not None:
            self._update_drill(hands, pinch)
            for h in ("Left", "Right"):
                self.last_pinch[h] = pinch[h]
                self.last_palm[h] = hands[h] is not None and hands[h].is_palm
            return None

        # Choose a pointing hand for hover/drill-dwell. Prefer right.
        primary_pt = None
        for h in ("Right", "Left"):
            hh = hands[h]
            if hh is not None and hh.is_point and not pinch[h] and self.dragging is None:
                primary_pt = hh.tip
                break

        self.hover_node = self._hit_node(primary_pt) if primary_pt is not None else None
        target_id = ("node", self.hover_node) if (self.hover_node is not None and self.hover_node >= 0) else None
        prog, fired = self.dwell.update(primary_pt, target_id)
        self.dwell_progress = prog
        self.dwell_target = target_id
        if fired and target_id and target_id[0] == "node":
            idx = target_id[1]
            if self.nodes[idx].get("kind") != "trash":  # trash is not drillable
                self.drill_index = idx
                self.drill_scroll = 0
                self.drill_scroll_f = 0.0
                sx, sy, _, _ = self._project(self.nodes[idx]["pos"])
                self.parts.burst((sx, sy), self.nodes[idx]["color"], n=40, speed=6)
                self.idle_spin = False

        # Pinch start: try to grab a folder node with either hand
        if self.dragging is None:
            for h in ("Right", "Left"):
                if pinch[h] and not self.last_pinch[h] and hands[h] is not None:
                    mid = self._pinch_mid(hands[h])
                    j = self._hit_node(mid)
                    if j >= 0:
                        self.dragging = j
                        self.drag_by = h
                        self.drag_start_node = list(self.nodes[j]["pos"])
                        self.drag_start_screen = mid
                        break

        # Pinch continue / release for the grabbing hand
        if self.dragging is not None and self.drag_by:
            if pinch[self.drag_by] and hands[self.drag_by] is not None:
                mid = self._pinch_mid(hands[self.drag_by])
                _, _, _, scale = self._project(self.drag_start_node)
                scale = max(0.05, scale)
                dxs = (mid[0] - self.drag_start_screen[0]) / scale
                dys = (mid[1] - self.drag_start_screen[1]) / scale
                cy_, sy_ = math.cos(self.yaw), math.sin(self.yaw)
                cp = math.cos(self.pitch)
                self.nodes[self.dragging]["pos"][0] = self.drag_start_node[0] + cy_ * dxs
                self.nodes[self.dragging]["pos"][1] = self.drag_start_node[1] + dys / max(0.25, cp)
                self.nodes[self.dragging]["pos"][2] = self.drag_start_node[2] + sy_ * dxs
                self.parts.trail(mid, self.nodes[self.dragging]["color"], n=1)
            else:
                # Iter 351: persist the just-finished node position
                # so a user-arranged ORBIT layout survives restarts.
                # Saves the whole node-position map (small dict, ~4-12
                # entries) on each drag release rather than throttled
                # mid-drag — drag-release is rare and the dict is tiny.
                try:
                    _PREFS["orbit_node_positions"] = {
                        n["name"]: [float(n["pos"][0]),
                                    float(n["pos"][1]),
                                    float(n["pos"][2])]
                        for n in self.nodes}
                    prefs_save(_PREFS)
                except Exception:
                    pass
                self.dragging = None
                self.drag_by = None
                self.drag_start_node = None
                self.drag_start_screen = None

        # Camera controls only when not dragging a node
        if self.dragging is None:
            rh, lh = hands["Right"], hands["Left"]
            both_palm = (rh is not None and lh is not None and rh.is_palm and lh.is_palm)
            if both_palm:
                d = dist(rh.palm, lh.palm)
                if self.prev_two_dist is not None and self.prev_two_dist > 30:
                    self.zoom = clamp(self.zoom * (d / self.prev_two_dist), 0.3, 4.0)
                self.prev_two_dist = d
                self.prev_palm = None
                self.prev_palm_hand = None
                self.idle_spin = False
            else:
                self.prev_two_dist = None
                pan_hand = None
                for h in ("Right", "Left"):
                    if hands[h] is not None and hands[h].is_palm:
                        pan_hand = h
                        break
                if pan_hand:
                    palm = hands[pan_hand].palm
                    if self.prev_palm_hand == pan_hand and self.prev_palm is not None:
                        dx = palm[0] - self.prev_palm[0]
                        dy = palm[1] - self.prev_palm[1]
                        self.yaw += dx * 0.008
                        self.pitch = clamp(self.pitch + dy * 0.005, -1.3, 1.3)
                    self.prev_palm = palm
                    self.prev_palm_hand = pan_hand
                    self.idle_spin = False
                else:
                    self.prev_palm = None
                    self.prev_palm_hand = None
                    # Always apply eased idle rate. Outside idle the rate
                    # decays to ~0 in a few frames, so this is a no-op once
                    # the user's hand reappears.
                    if self.idle_spin_rate > 1e-5:
                        self.yaw += self.idle_spin_rate

            # Either fist held 0.7s resets the view. Transitional close-hand
            # frames (e.g., after releasing both-palm zoom) no longer trigger.
            for h in ("Right", "Left"):
                is_fist = hands[h] is not None and hands[h].is_fist
                if is_fist:
                    if self.fist_since[h] is None:
                        self.fist_since[h] = time.time()
                    elif (not self.fist_fired[h]
                          and time.time() - self.fist_since[h] > 0.7):
                        self.reset_view()
                        self.parts.burst((W // 2, H // 2), C["accent"], n=30, speed=6)
                        self.fist_fired[h] = True
                else:
                    self.fist_since[h] = None
                    self.fist_fired[h] = False

        for h in ("Left", "Right"):
            self.last_pinch[h] = pinch[h]
            self.last_palm[h] = hands[h] is not None and hands[h].is_palm

        # Iter 338: persist camera yaw/pitch/zoom to _PREFS so the next
        # ORBIT session restores the user's last view. Skipped during
        # idle_spin (would dirty the file every frame for camera drift
        # the user didn't ask to persist) and throttled to 3s so an
        # active pan doesn't thrash disk. Only saves when a meaningful
        # delta from the last write is present (>0.5 deg yaw/pitch or
        # >0.02x zoom).
        if not self.idle_spin:
            ly, lp, lz = self._orbit_pref_last_saved
            if (abs(self.yaw - ly) > 0.009
                    or abs(self.pitch - lp) > 0.009
                    or abs(self.zoom - lz) > 0.02):
                now_t = time.time()
                if now_t - self._orbit_pref_last_save_t > 3.0:
                    try:
                        _PREFS["orbit_yaw"] = round(self.yaw, 4)
                        _PREFS["orbit_pitch"] = round(self.pitch, 4)
                        _PREFS["orbit_zoom"] = round(self.zoom, 4)
                        prefs_save(_PREFS)
                        self._orbit_pref_last_saved = (
                            self.yaw, self.pitch, self.zoom)
                        self._orbit_pref_last_save_t = now_t
                    except Exception:
                        pass
        return None

    # ---- drawing -----------------------------------------------------------

    def _draw_folder(self, img, idx, sx, sy, scale):
        n = self.nodes[idx]
        size = self._folder_size(scale)
        body_h = int(size * 0.72)
        tab_w = int(size * 0.42)
        tab_h = int(size * 0.16)
        rim = n["color"]
        if self.drag_files and self.drop_target == idx and n["name"] != self.drag_file_from:
            rim = C["accent"]   # drop here would land the carried files
        elif self.dragging == idx:
            rim = C["accent"]
        elif self.hover_node == idx:
            rim = C["good"]
        # tab
        tx1 = sx - size // 2 + int(size * 0.08)
        ty1 = sy - body_h // 2 - tab_h + 4
        rounded_rect(img, (tx1, ty1), (tx1 + tab_w, ty1 + tab_h + 6),
                     tuple(int(c * 0.85) for c in n["color"]), radius=6, thickness=-1)
        rounded_rect(img, (tx1, ty1), (tx1 + tab_w, ty1 + tab_h + 6),
                     rim, radius=6, thickness=2)
        # body
        bx1, by1 = sx - size // 2, sy - body_h // 2
        bx2, by2 = sx + size // 2, sy + body_h // 2
        fill = tuple(int(c * 0.45) for c in n["color"])
        rounded_rect(img, (bx1, by1), (bx2, by2), fill, radius=12, thickness=-1)
        # subtle gradient suggestion: a darker strip at the top
        strip = tuple(int(c * 0.65) for c in n["color"])
        cv2.rectangle(img, (bx1 + 4, by1 + 4), (bx2 - 4, by1 + 22), strip, -1)
        rounded_rect(img, (bx1, by1), (bx2, by2), rim,
                     radius=12, thickness=4 if rim != n["color"] else 2)
        is_trash = n.get("kind") == "trash"
        if is_trash:
            # Big "X" through the body to mark destructive
            inset = int(size * 0.18)
            cv2.line(img, (bx1 + inset, by1 + inset), (bx2 - inset, by2 - inset),
                     n["color"], 4, cv2.LINE_AA)
            cv2.line(img, (bx2 - inset, by1 + inset), (bx1 + inset, by2 - inset),
                     n["color"], 4, cv2.LINE_AA)
        # text
        text_center(img, n["name"].upper(), (sx, sy - int(body_h * 0.18)),
                    max(0.55, scale * 0.95), C["fg"], 2)
        sub = "drop to delete" if is_trash else cluster_count_subtitle(n['files'])
        # Iter 277: bounce the Orbit cluster subtitle on count change
        # (skip trash — its sub is the static "drop to delete" hint).
        if is_trash:
            _obs = 1.0
        else:
            _obs = _cluster_bounce_scale(n["name"], len(n["files"]))
        text_center(img, sub,
                    (sx, sy + int(body_h * 0.30)),
                    max(0.40, scale * 0.55) * _obs, C["muted"])

    def draw(self, img, hands, pinch_pos):
        self._tick_reset_anim()
        if not self.nodes:
            text(img, "(no folders to show)", (W // 2 - 120, H // 2), 0.6, C["muted"])
            return

        # Drilled-in: take over the canvas; do not draw the 3D scene behind.
        if self.drill_index is not None and 0 <= self.drill_index < len(self.nodes):
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 85), (W, H - 22), (12, 10, 16), -1)
            cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
            self._draw_drill(img, self.nodes[self.drill_index])
            return

        # Holographic grid floor first so folders sit on top.
        # Iter 168: gated by the module-level _SHOW_FLOOR flag so users
        # can clean up the 3D scene via the G key.
        if _SHOW_FLOOR:
            self._draw_holo_floor(img)
        # Faint cluster-to-cluster connection lines (mid-layer).
        prune_pulses()
        self._draw_cluster_connections(img)

        # 3D folders (back-to-front)
        proj = [self._project(n["pos"]) for n in self.nodes]
        order = sorted(range(len(self.nodes)), key=lambda i: -proj[i][2])
        for i in order:
            sx, sy, _, scale = proj[i]
            self._draw_folder(img, i, sx, sy, scale)

        # Pulses travel along connection lines after folders, so they sit
        # on top of the destination card edge.
        self._draw_cluster_pulses(img)

        # Dwell ring on hover
        if (self.hover_node is not None and 0 <= self.hover_node < len(self.nodes)
                and self.dwell_progress > 0.01 and self.dwell_target
                and self.dwell_target == ("node", self.hover_node)):
            sx, sy, _, sc = proj[self.hover_node]
            r = int(self._folder_size(sc) * 0.55)
            end_deg = -90 + int(360 * self.dwell_progress)
            cv2.ellipse(img, (sx, sy), (r, r), 0, -90, end_deg, C["good"], 4, cv2.LINE_AA)

        # Cluster hover nameplate -- only when actually pointing and not
        # carrying. Reads the existing self.hover_node + the dwell hand.
        if (self.hover_node is not None and 0 <= self.hover_node < len(self.nodes)
                and not self.drag_files):
            n = self.nodes[self.hover_node]
            if n.get("kind") != "trash":
                sx, sy, _, _ = proj[self.hover_node]
                sub = ("drop -> two-hand confirm" if n.get("kind") == "trash"
                       else cluster_count_subtitle(n.get('files', [])))
                draw_hover_tooltip(img, sx, sy, n["name"], sub, n["color"])

        # Legend (left)
        # Iter 138: same two-column layout as the Paint legend (Iter 137).
        # FONT_HERSHEY_DUPLEX's proportional spacing pushed the verbs out
        # of alignment when 'fist (any hand)' grew to 'fist / R' in Iter 136.
        panel(img, (20, 90), (300, 252), alpha=0.72)
        text(img, "ORBIT", (38, 124), 0.6, C["muted"], 2)
        gx, vx = 38, 190                   # gesture column / verb column
        rows = [
            ("palm (any hand)", "pan"),
            ("both palms",      "zoom"),
            ("fist / R",        "reset"),
            ("point + dwell",   "open"),
            ("pinch folder",    "drag"),
        ]
        for i, (g, v) in enumerate(rows):
            y = 154 + i * 22
            text(img, g, (gx, y), 0.45, C["fg"])
            text(img, v, (vx, y), 0.45, C["fg"])

        # Status line (bottom-center). Iter 340: when the camera is
        # offset from the default view (e.g., restored from _PREFS via
        # Iter 338, or actively panned/zoomed), append a faint hint
        # that fist/R resets it. Skipped at default so the hint doesn't
        # nag when nothing's offset to undo.
        cam_offset = (abs(self.yaw) > 0.01
                      or abs(self.pitch) > 0.01
                      or abs(self.zoom - 1.0) > 0.01)
        status = (f"yaw {math.degrees(self.yaw):+5.0f} deg"
                  f"    pitch {math.degrees(self.pitch):+5.0f} deg"
                  f"    zoom {self.zoom:.2f}x")
        text(img, status,
             (W // 2 - 200, H - 48), 0.45, C["muted"])
        if cam_offset:
            (sw, _), _ = cv2.getTextSize(
                status, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
            hint = "(fist / R to reset)"
            text(img, hint,
                 (W // 2 - 200 + sw + 18, H - 48),
                 0.40, (124, 208, 255))

        # Aim beam + ghost target pings while carrying file(s)
        if self.drag_files and self.drag_file_pos is not None:
            from_name = self.drag_file_from
            candidates = []
            for idx, n in enumerate(self.nodes):
                if n["name"] == from_name:
                    continue
                p = proj[idx]
                candidates.append((p[0], p[1], n["color"]))
            for cx, cy, col in candidates:
                draw_target_ping(img, (cx, cy), col)
                draw_proximity_halo(img, (cx, cy), self.drag_file_pos, col)
            best = None
            best_d = float("inf")
            for cx, cy, col in candidates:
                d = math.hypot(cx - self.drag_file_pos[0], cy - self.drag_file_pos[1])
                if d < best_d:
                    best_d = d
                    best = (cx, cy, col)
            if best is not None:
                draw_aim(img, self.drag_file_pos, (best[0], best[1]), best[2])

            # Flick aim preview for the 3D carry -- only when cursor is in
            # dead space (no node hit). Matches Iter 64 gate change.
            if self._hit_node(self.drag_file_pos) < 0:
                flicked = self._flick_node(self.drag_file_pos,
                                           getattr(self, "drag_file_vel", None),
                                           self.drag_file_from)
                if flicked >= 0 and flicked < len(self.nodes):
                    fn = self.nodes[flicked]
                    fp = self._project(fn["pos"])
                    draw_flick_preview(img, self.drag_file_pos[0],
                                       self.drag_file_pos[1],
                                       fp[0], fp[1], fn["color"])

        # Carried-files drag bubble (with stack visual underneath for multi-file)
        if self.drag_files and self.drag_file_pos is not None:
            x, y = self.drag_file_pos
            from_node = next((n for n in self.nodes
                              if n["name"] == self.drag_file_from), None)
            from_color = from_node["color"] if from_node else C["accent"]
            draw_carry_stack(img, x, y, len(self.drag_files), from_color,
                             w=260, h=46, offset_y=30)
            rounded_rect(img, (x - 130, y - 34), (x + 130, y + 34),
                         C["panelHi"], radius=14, thickness=-1)
            rounded_rect(img, (x - 130, y - 34), (x + 130, y + 34),
                         C["accent"], radius=14, thickness=2)
            if len(self.drag_files) == 1:
                # Iter 510: ellipsis on OrbitMode carry title (was hard
                # 24-char slice). Parity w/ FilesMode carry chip
                # Iter 510 + Preview / activity log ellipsis sweep.
                _on = self.drag_files[0].name
                title = (_on[:23] + "…" if len(_on) > 24 else _on)
            else:
                title = f"{len(self.drag_files)} files"
            text(img, title, (x - 122, y - 8), 0.55, C["fg"], 2)
            # Iter 473: append payload size to the OrbitMode carry sub-
            # line so user sees in-flight weight just like the FilesMode
            # carry chip (Iter 366/371) and web (6379+). Quietly drops
            # when any stat fails; single-file path uses the existing
            # file_size_str helper.
            _carry_sz = ""
            try:
                if len(self.drag_files) == 1:
                    _carry_sz = (
                        f"  *  {file_size_str(self.drag_files[0])}")
                else:
                    _bytes = 0
                    _bok = True
                    for _p in self.drag_files:
                        try:
                            _bytes += _p.stat().st_size
                        except Exception:
                            _bok = False
                            break
                    if _bok and _bytes > 0:
                        _carry_sz = f"  *  {_format_bytes(_bytes)}"
            except Exception:
                _carry_sz = ""
            text(img,
                 f"from {self.drag_file_from}  ->  drop on folder"
                 f"{_carry_sz}",
                 (x - 122, y + 16), 0.42, C["muted"])

        # Pending trash confirmation modal (after drop on TRASH folder)
        if self.pending_trash is not None:
            files, start_t, confirm_hand = self.pending_trash
            elapsed = time.time() - start_t
            frac = max(0.0, 1.0 - elapsed / TRASH_CONFIRM_SEC)
            cyc = H // 2
            # Final 30% pulses faster + saturates red, matching FilesMode.
            urgency = (1.0 - frac / 0.3) if frac < 0.3 else 0.0
            pulse_rate = 6 + 14 * urgency
            pulse = (math.sin(elapsed * pulse_rate) + 1) * 0.5
            rim_col = (
                int(90 - 40 * urgency * pulse),
                int(90 - 40 * urgency * pulse),
                int(250 + 5 * urgency * pulse),
            )
            rim_thick = 3 + int(urgency * pulse * 3)
            panel(img, (W // 2 - 320, cyc - 90), (W // 2 + 320, cyc + 90), alpha=0.92)
            rounded_rect(img, (W // 2 - 320, cyc - 90), (W // 2 + 320, cyc + 90),
                         rim_col, radius=16, thickness=rim_thick)
            # Iter 145: surface the first few file names so the user can
            # eyeball what's about to disappear before fist-confirming.
            # Iter 147: clamp long names to 38 chars so the 640px modal
            # doesn't get a runaway title.
            n = len(files)
            def _short(s, lim=38):
                return s if len(s) <= lim else s[:lim - 1] + "…"
            # Iter 441: include byte total in the TRASH title so the
            # user sees impact before fist-committing (parity w/ the
            # FilesMode trash modal above).
            try:
                _tbytes = sum(p.stat().st_size for p in files
                              if p.exists())
                _tbsz = f"  ({_format_bytes(_tbytes)})" if _tbytes > 0 else ""
            except Exception:
                _tbsz = ""
            if n == 1:
                title = f"TRASH  {_short(files[0].name)}{_tbsz}"
            else:
                title = f"TRASH  {n} FILES{_tbsz}"
            text(img, title,
                 (W // 2 - 300, cyc - 38), 0.8, (90, 90, 250), 2)
            # Iter 462: extend preview to 4+ file trashes via "+ N more"
            # tail so a deep multi-trash still names which files lead
            # the batch instead of going blind past the title. Parity
            # w/ web (Iter 148 already capped at 3 + remainder).
            if 1 < n <= 3:
                preview = "  ·  ".join(f.name for f in files)
                text(img, preview, (W // 2 - 300, cyc - 12), 0.42, C["fg"])
            elif n > 3:
                preview = ("  ·  ".join(f.name for f in files[:3])
                           + f"  ·  + {n - 3} more")
                text(img, preview, (W // 2 - 300, cyc - 12), 0.42, C["fg"])
            text(img, f"{confirm_hand.upper()} FIST = confirm   |   PALM/WAIT = cancel",
                 (W // 2 - 300, cyc + 16), 0.5, C["muted"])
            bx1, bx2 = W // 2 - 300, W // 2 + 300
            cv2.rectangle(img, (bx1, cyc + 40), (bx2, cyc + 50), (40, 40, 80), -1)
            cv2.rectangle(img, (bx1, cyc + 40), (bx1 + int((bx2 - bx1) * frac), cyc + 50),
                          rim_col, -1)
            # Iter 472: numeric seconds-remaining above the bar (parity
            # w/ FilesMode + web). Helps user gauge confirm window
            # without parsing bar position under fist-confirm pressure.
            _rem_label = f"{frac * TRASH_CONFIRM_SEC:.1f}s"
            (_rw, _), _ = cv2.getTextSize(
                _rem_label, cv2.FONT_HERSHEY_DUPLEX, 0.46, 1)
            text(img, _rem_label, (bx2 - _rw, cyc + 36),
                 0.46, rim_col, 1)

        # Success / error toasts
        now = time.time()
        self.success_flash = [(n, t) for (n, t) in self.success_flash if now - t < 1.0]
        self.error_flash = [(m, t) for (m, t) in self.error_flash if now - t < 3.0]
        if self.success_flash:
            # Iter 499: OrbitMode success_flash entries already carry
            # the full sentence ('moved 3 -> archive' / 'trashed 3
            # files' — set at line 7810 / 7843). Previously this
            # render added a redundant 'moved -> ' prefix, producing
            # 'moved -> moved 3 -> archive' or worse 'moved -> trashed
            # 3 files' (the trash branch literally read like a move).
            tn, _ = self.success_flash[-1]
            text(img, tn, (W // 2 - 80, H - 70), 0.55, C["good"], 2)
        if self.error_flash:
            msg, _ = self.error_flash[-1]
            text(img, "! " + msg[:90], (W // 2 - 200, H - 70), 0.5, (110, 110, 240), 2)

        # Floating +/- delta badges above the projected cluster centers.
        def _orbit_center(name):
            for nn in self.nodes:
                if nn["name"] == name:
                    p = self._project(nn["pos"])
                    return (int(p[0]), int(p[1]))
            return None
        render_delta_badges(img, _orbit_center)

    def _draw_drill(self, img, n):
        px1, py1, px2, py2 = self.DRILL_RECT
        panel(img, (px1, py1), (px2, py2), alpha=0.94)
        rounded_rect(img, (px1, py1), (px2, py2), n["color"], radius=18, thickness=3)

        # Header
        text(img, n["name"].upper(), (px1 + 32, py1 + 56), 1.05, n["color"], 2)
        # Iter 359: append the cluster_count_subtitle (Iter 120 / 342 /
        # 346 — bytes, count, mtime, dup, verified) inline after the
        # cluster path so the drill header surfaces the same zone-
        # aggregate state visible in FILES + ORBIT cluster zones.
        try:
            _drill_sub = cluster_count_subtitle(n["files"])
            _header_sub = f"{n['path']}  *  {_drill_sub}"
        except Exception:
            _header_sub = str(n["path"])
        text(img, _header_sub, (px1 + 32, py1 + 86), 0.42, C["muted"])
        # Iter 408: extension breakdown — top 3 by count + "(+N more)"
        # tail. Tells the user at a glance whether a cluster is
        # png-dominant, mixed, etc., without scrolling the row list.
        try:
            from collections import Counter as _Counter
            _ext_counts = _Counter(
                (f.suffix.lower() or "(none)") for f in n["files"])
            if _ext_counts:
                _top = sorted(_ext_counts.items(),
                              key=lambda x: -x[1])[:3]
                _ext_sum = ", ".join(
                    f"{ext} x{cnt}" for ext, cnt in _top)
                if len(_ext_counts) > 3:
                    _ext_sum += f"  + {len(_ext_counts) - 3} more"
                text(img, _ext_sum,
                     (px1 + 32, py1 + 106), 0.40, C["muted"])
        except Exception:
            pass
        sel_count = len(self.drill_selected)
        # Iter 370: surface "V = peek" in the drill hint (Iter 356
        # added V-key support inside drill modal — was undiscoverable
        # since the existing legend only listed the FILES-mode peek
        # shortcut). Compact "| V = peek" suffix on both empty and
        # selected hint variants.
        # Iter 433: when rows are selected, append byte total of the
        # selection so the user sees how much they're about to dispatch.
        # Iter 514: surface "palm = close" in the drill hint — was
        # documented in the code (line 7401/7938/8013) and the gesture
        # was already wired, but the legend didn't tell the user how
        # to dismiss the modal. Parity w/ web (which lists "palm to
        # close" in both empty + selected hint variants).
        if sel_count == 0:
            hint = ("point + dwell on a row = select   |   "
                    "pinch a row = drag   |   V = peek   |   "
                    "palm = close")
        else:
            try:
                _selb = sum(p.stat().st_size
                            for p in self.drill_selected
                            if p.exists())
            except Exception:
                _selb = 0
            _selb_sfx = (f", {_format_bytes(_selb)}"
                         if _selb > 0 else "")
            hint = (f"{sel_count} selected{_selb_sfx}   "
                    f"drag onto TRASH to delete   |   V = peek   |   "
                    f"palm = close")
        text(img, hint, (px2 - 700, py1 + 56), 0.45,
             C["muted"] if sel_count == 0 else C["fg"])

        # Fingertip dwell ring (while pointing inside drill)
        if self.row_dwell_pt is not None and self.row_dwell_prog > 0.01:
            fx, fy = self.row_dwell_pt
            r = 22
            end_deg = -90 + int(360 * self.row_dwell_prog)
            cv2.ellipse(img, (fx, fy), (r, r), 0, -90, end_deg,
                        C["accent"], 4, cv2.LINE_AA)

        # File rows
        if not n["files"]:
            mid_x = (px1 + px2) // 2
            mid_y = (py1 + py2) // 2
            text_center(img, "(empty folder)", (mid_x, mid_y),
                        0.7, C["muted"])
            # Iter 385: when an empty drill modal is for a user-drawn
            # cluster, surface the '-' shortcut directly so the user
            # discovers the delete path from the empty state.
            _is_user = any(uc["name"] == n.get("name")
                           for uc in _USER_CLUSTERS)
            if _is_user:
                text_center(img, "press '-' to delete this cluster",
                            (mid_x, mid_y + 32),
                            0.42, (124, 208, 255))
            return
        files, max_rows, top = self._drill_visible_window()
        y = py1 + 120
        row_h = 40
        total = len(n["files"])
        for f in files:
            selected = f in self.drill_selected
            row_bg = (78, 70, 110) if selected else (50, 46, 64)
            rounded_rect(img, (px1 + 32, y), (px2 - 32, y + row_h - 6),
                         row_bg, radius=8, thickness=-1)
            if selected:
                rounded_rect(img, (px1 + 32, y), (px2 - 32, y + row_h - 6),
                             C["accent"], radius=8, thickness=2)
            # Checkbox
            box_x1, box_y1 = px1 + 42, y + 10
            box_x2, box_y2 = box_x1 + 14, box_y1 + 14
            rounded_rect(img, (box_x1, box_y1), (box_x2, box_y2),
                         C["accent"] if selected else (90, 86, 110),
                         radius=3, thickness=-1)
            if selected:
                cv2.line(img, (box_x1 + 3, box_y1 + 7), (box_x1 + 6, box_y2 - 3),
                         (20, 20, 20), 2, cv2.LINE_AA)
                cv2.line(img, (box_x1 + 6, box_y2 - 3), (box_x2 - 2, box_y1 + 2),
                         (20, 20, 20), 2, cv2.LINE_AA)
            ec = EXT_COLORS.get(f.suffix.lower(), (180, 180, 180))
            rounded_rect(img, (px1 + 70, y + 6), (px1 + 118, y + row_h - 12),
                         ec, radius=4, thickness=-1)
            text(img, (f.suffix[1:] or "?").upper(), (px1 + 76, y + 24),
                 0.45, (20, 20, 20), 2, shadow=False)
            text(img, f.name, (px1 + 130, y + 26), 0.55, C["fg"])
            # Iter 354: dup + verified glyphs on drill rows (parity
            # w/ FILES source-row markers from Iter 283 / Iter 293).
            # Sit to the right of the size readout so a row reads
            # "filename                              4 KB  =  ✓".
            badge_x = px2 - 200
            try:
                sh = _LAN_SHARE.file_shas.get(f.name)
                if sh and sh in _dup_sha_set_lazy():
                    text(img, "=", (badge_x - 18, y + 26),
                         0.55, (124, 214, 255), 1, shadow=False)
                    badge_x -= 22
            except Exception:
                pass
            try:
                if f.name in _LAN_SHARE.verified_names:
                    text(img, "v", (badge_x - 16, y + 26),
                         0.55, (124, 255, 160), 1, shadow=False)
                    badge_x -= 20
            except Exception:
                pass
            text(img, file_size_str(f), (px2 - 150, y + 26), 0.45, C["muted"])
            y += row_h
        # Scrollbar (only when there is overflow). Sits on the right edge.
        if total > max_rows:
            track_x = px2 - 18
            track_y1 = py1 + 120
            track_y2 = py1 + 120 + max_rows * row_h - 6
            cv2.rectangle(img, (track_x, track_y1), (track_x + 4, track_y2),
                          (50, 46, 64), -1)
            frac_h = max_rows / total
            thumb_h = int((track_y2 - track_y1) * frac_h)
            thumb_h = max(18, thumb_h)
            denom = max(1, total - max_rows)
            thumb_y = track_y1 + int((track_y2 - track_y1 - thumb_h) * (top / denom))
            cv2.rectangle(img, (track_x, thumb_y),
                          (track_x + 4, thumb_y + thumb_h),
                          n["color"], -1)
            # Position label
            label = f"{top + 1}-{min(top + max_rows, total)} / {total}"
            text(img, label, (px2 - 200, py2 - 26), 0.42, C["muted"])


# ============================================================
# App
# ============================================================
class App:
    def __init__(self, cam_index=CAM_INDEX, fast=False):
        ensure_workspace()
        ensure_files_workspace()
        # Iter 291: start the idle SHA backfill daemon so existing
        # source files get hashed into _LAN_SHARE.file_shas over time
        # (one file / 1.5s on a background thread). Files that
        # arrived before the verification system was added now flow
        # into the dup-detection set without the user having to
        # re-upload them.
        try:
            _ensure_idle_hash_thread()
        except Exception:
            pass
        self.cam_index = cam_index
        self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera index %d. Try --cam 1, 2, ..." % cam_index)
        self.tracker = Tracker(complexity=0 if fast else 1)
        self.face_tracker = FaceTracker()
        self.pinch = PinchState()
        self.particles = Particles()
        self.modes = [
            FilesMode(self.particles),
            OrbitMode(self.particles),
            GraphMode(self.particles),
            PaintMode(self.particles),
        ]
        # Restore last active mode (Iter 94). Clamped against current mode
        # list length so a stale index from an older build can never crash.
        try:
            saved_mode_i = int(_PREFS.get("mode_i", 0))
        except (TypeError, ValueError):
            saved_mode_i = 0
        if not (0 <= saved_mode_i < len(self.modes)):
            saved_mode_i = 0
        self.mode_i = saved_mode_i
        self._prev_mode_i = -1
        # Sliding tab indicator (Iter 101) — parity with web Iter 100.
        # 0 t0 means the animation is settled (no slide drawn).
        self._tab_slide_from = self.mode_i
        self._tab_slide_to = self.mode_i
        self._tab_slide_t0 = 0.0
        self._tab_slide_dur = 0.28
        self.tab_dwell = DwellClicker(dwell=0.6, radius=30)
        self.last_t = time.time()
        self.fps = 0.0
        self.tip_trail = {"Left": deque(maxlen=14), "Right": deque(maxlen=14)}
        # Face overlay toggles (mutually exclusive; iron_man wins).
        # Restored from sidecar prefs (Iter 92).
        self.iron_man = bool(_PREFS.get("iron_man", False))
        self.privacy = bool(_PREFS.get("privacy", False))
        # iron + privacy are mutually exclusive; iron wins if both saved on.
        if self.iron_man and self.privacy:
            self.privacy = False
        # Stylish overlay: face mesh wireframe + bloom + vignette + scanline.
        # Independent of iron_man / privacy; can run alongside.
        self.style = bool(_PREFS.get("style", False))
        # Help overlay (toggled with '?' / 'H'). Single in-app reference.
        # Iter 115: surface it automatically on first ever launch so new
        # users see the gesture vocabulary without needing to know '?'.
        # Stamped via the sidecar prefs and never auto-opened again.
        self.help_visible = not bool(_PREFS.get("has_launched", False))
        if self.help_visible:
            _PREFS["has_launched"] = True
            prefs_save(_PREFS)
        # Camera feed brightness multiplier. Default 0.38 matches the
        # original hard-coded fade ((frame * 38 // 100)). [ / ] keys
        # adjust live; mirrors the web Iter 71 cam-opacity control.
        # Restored from sidecar prefs JSON (Iter 78) so the last setting
        # survives relaunches.
        try:
            self.cam_brightness = float(_PREFS.get("cam_brightness", 0.38))
        except (TypeError, ValueError):
            self.cam_brightness = 0.38
        # Hand-debug strip toggle (Iter 107). Default ON because the
        # ratio/conf/state numbers are essential when first learning the
        # gesture vocabulary; advanced users can toggle off with 'D' for
        # a cleaner screenshot-ready frame.
        self.show_hand_debug = bool(_PREFS.get("show_hand_debug", True))
        # Iter 110: timestamp of the last successful face detection (mesh
        # OR bbox). Drives a "NO FACE" annotation on the IRON/STYLE/PRIVACY
        # pill when the user toggles a face overlay but isn't actually in
        # frame so they know the overlay is silently no-op'ing.
        # Iter 123: also track when the tracker first ran so the badge
        # doesn't flash at cold boot before MediaPipe has even loaded.
        self._last_face_t = 0.0
        self._first_face_attempt_t = 0.0

    def _tab_rects(self):
        w, h, gap = 120, 50, 12
        total = len(self.modes) * w + (len(self.modes) - 1) * gap
        x0 = W // 2 - total // 2
        return [(m.NAME, (x0 + i * (w + gap), 20, x0 + i * (w + gap) + w, 70))
                for i, m in enumerate(self.modes)]

    def _set_mode_i(self, i):
        """Centralised mode-change side effects: capture slide from old to
        new for the cyan rail animation, and persist the new index. Callers
        that need the change to fire a wipe / sound still do that themselves
        (those happen only when the index actually changed)."""
        # Iter 442: skip the prefs_save when mode is unchanged (dwell on
        # current tab path re-entered this every frame the dwell ring
        # was complete, thrashing the prefs file with identical writes).
        if i == self.mode_i:
            return
        self._tab_slide_from = self.mode_i
        self._tab_slide_to = i
        self._tab_slide_t0 = time.time()
        self.mode_i = i
        _PREFS["mode_i"] = i
        prefs_save(_PREFS)

    def _update_tabs(self, hands):
        rh = hands["Right"]
        active = rh.tip if rh and rh.is_point else None
        target = None
        if active is not None:
            for i, (_, (x1, y1, x2, y2)) in enumerate(self._tab_rects()):
                if x1 <= active[0] <= x2 and y1 <= active[1] <= y2:
                    target = ("tab", i); break
        prog, fired = self.tab_dwell.update(active, target)
        if fired and target and target[0] == "tab":
            if self.mode_i != target[1]:
                fire_mode_wipe()
                SFX.mode_switch()
            self._set_mode_i(target[1])
        if target and target[0] == "tab" and prog > 0:
            _, (x1, y1, x2, y2) = self._tab_rects()[target[1]]
            return (x1 + 8, y2 - 6, x2 - 8, y2 - 2, prog)
        return None

    def _mode_count(self, mode):
        """Iter 194: small count that goes in each tab's bottom-right corner.
        FILES shows source size (immediate inbox); ORBIT shows total
        non-trash files in the workspace; GRAPH shows graph node count;
        PAINT shows brushstroke count. Returns None to skip the badge."""
        try:
            if isinstance(mode, FilesMode):
                return len(mode.source_files)
            if isinstance(mode, OrbitMode):
                return sum(len(n.get("files", [])) for n in (mode.nodes or [])
                           if n.get("kind") != "trash")
            if isinstance(mode, GraphMode):
                return len(mode.nodes)
            if isinstance(mode, PaintMode):
                # Iter 482: count only committed strokes (>=2 samples)
                # so a freshly-started stroke that's still 1 sample
                # long doesn't inflate the badge, AND so the badge
                # value matches what a K save would actually persist
                # (both K save Iter 474 + paint_save Iter 117 filter
                # the same way). Parity w/ web Iter 481.
                return sum(1 for _s in mode.strokes
                           if _s and len(_s) >= 2)
        except (AttributeError, TypeError):
            return None
        return None

    def _draw_hud(self, img, hands=None):
        panel(img, (10, 10), (W - 10, 80), alpha=0.66)
        for i, (name, (x1, y1, x2, y2)) in enumerate(self._tab_rects()):
            sel = (i == self.mode_i)
            rounded_rect(img, (x1, y1), (x2, y2), C["accent"] if sel else C["panel"], radius=12, thickness=-1)
            text_center(img, name, ((x1 + x2) // 2, (y1 + y2) // 2),
                        0.65, (20, 20, 20) if sel else C["fg"], 2)
            # Small keyboard-shortcut hint in the top-right corner of each tab.
            hint_col = (60, 60, 60) if sel else (140, 140, 160)
            text(img, str(i + 1), (x2 - 14, y1 + 14), 0.42, hint_col, 1)
            # Iter 194: count badge in the bottom-right corner — always-on
            # scope so the user knows the size of each mode's workload
            # without entering it. Skipped when the mode declines to
            # report a count (mode_count returns None).
            n = self._mode_count(self.modes[i])
            if n is not None:
                count_str = str(n) if n < 1000 else f"{n // 1000}k"
                cnt_col = (50, 50, 50) if sel else (130, 200, 230)
                (cw, _), _ = cv2.getTextSize(count_str,
                                             cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
                text(img, count_str, (x2 - 12 - cw, y2 - 10),
                     0.42, cnt_col, 1)
        # Sliding tab indicator (Iter 101) — cyan rail eases from old tab's
        # x-range to the new one over self._tab_slide_dur seconds. Skipped
        # once the animation has settled so we don't paint a stale line.
        if self._tab_slide_t0 > 0:
            elapsed = time.time() - self._tab_slide_t0
            if elapsed >= self._tab_slide_dur:
                self._tab_slide_t0 = 0.0      # animation settled
            else:
                rects = self._tab_rects()
                if 0 <= self._tab_slide_from < len(rects) and 0 <= self._tab_slide_to < len(rects):
                    raw = max(0.0, min(1.0, elapsed / self._tab_slide_dur))
                    e = 1.0 - (1.0 - raw) ** 3  # easeOutCubic
                    a = rects[self._tab_slide_from][1]
                    b = rects[self._tab_slide_to][1]
                    sx1 = int(a[0] + (b[0] - a[0]) * e)
                    sx2 = int(a[2] + (b[2] - a[2]) * e)
                    sy = a[3]
                    # Iter 157: emulate the web glow halo (shadowBlur 12)
                    # by additively blending a wider, dimmer band beneath
                    # the bar. Same accent colour, just 6px taller and
                    # rendered via cv2.addWeighted at 0.35 alpha.
                    halo = img.copy()
                    cv2.rectangle(halo, (sx1 - 2, sy - 6), (sx2 + 2, sy + 2),
                                  C["accent"], -1, cv2.LINE_AA)
                    cv2.addWeighted(halo, 0.35, img, 0.65, 0, img)
                    cv2.rectangle(img, (sx1, sy - 3), (sx2, sy), C["accent"], -1, cv2.LINE_AA)
        text(img, "AIR CONTROL", (24, 50), 0.78, C["fg"], 2)
        # Right side: FPS + mode badges. Keep it short so tabs feel centered.
        # Iter 110: "no face" annotation if a face overlay is on but face
        # detection has been stale for > 0.6s (overlay is a silent no-op).
        # Iter 123: also require the tracker to have been running for at
        # least 0.6s so the badge doesn't flash at cold boot while
        # MediaPipe is still spinning up its first detect.
        # Iter 206: rx initializes the right-edge cursor that the badge
        # chain decrements. Was implicit/latent before; now explicit so
        # the chain is robust to any one badge being skipped.
        rx = W - 30
        now_ts = time.time()
        detector_running = (self._first_face_attempt_t > 0.0
                            and now_ts - self._first_face_attempt_t > 0.6)
        face_stale = (self.iron_man or self.privacy or self.style) and (
            detector_running and now_ts - self._last_face_t > 0.6)
        # Iter 206: WORKSPACE BREADCRUMB chip. Always visible, in the
        # rightmost slot. Shows the FILES_WORKSPACE folder name so the
        # user knows which folder real file ops will land on.
        try:
            ws_label = "ws: " + FILES_WORKSPACE.name
        except Exception:
            ws_label = "ws: ?"
        (ww, _), _ = cv2.getTextSize(ws_label, cv2.FONT_HERSHEY_DUPLEX,
                                     0.42, 1)
        ws_bw = ww + 20
        rounded_rect(img, (rx - ws_bw, 24), (rx, 60),
                     (28, 40, 50), radius=10, thickness=-1)
        rounded_rect(img, (rx - ws_bw, 24), (rx, 60),
                     C["accent"], radius=10, thickness=1)
        text_center(img, ws_label, (rx - ws_bw // 2, 46),
                    0.42, C["accent"], 1)
        rx -= ws_bw + 10
        # Iter 242: hand-tracking count chip. Tells the user at a glance
        # how many hands the (post-filter) tracker is currently locked
        # onto. With the Iter 240 span/score/geometry gates, ghosts get
        # dropped before they reach 'hands' so this count reflects
        # genuine detections only. Coloured by count:
        #   0 = muted red (no input)
        #   1 = accent (single hand active)
        #   2 = green (both hands locked)
        hand_count = 0
        if hands:
            for lab in ("Left", "Right"):
                if hands.get(lab) is not None:
                    hand_count += 1
        hc_label = f"hands {hand_count}/2"
        (hcw, _), _ = cv2.getTextSize(hc_label, cv2.FONT_HERSHEY_DUPLEX,
                                       0.42, 1)
        hc_bw = hcw + 20
        hc_col = (C["bad"] if hand_count == 0
                  else C["accent"] if hand_count == 1
                  else C["good"])
        rounded_rect(img, (rx - hc_bw, 24), (rx, 60),
                     (28, 40, 50), radius=10, thickness=-1)
        rounded_rect(img, (rx - hc_bw, 24), (rx, 60),
                     hc_col, radius=10, thickness=1)
        text_center(img, hc_label, (rx - hc_bw // 2, 46),
                    0.42, hc_col, 1)
        rx -= hc_bw + 10
        # Iter 208: LAN SHARE chip — present only while the HTTP server
        # is up. Shows the LAN URL so the user can read it off and type
        # it into a phone on the same wifi.
        # Iter 210: also paints a QR code panel below the chip so the
        # phone can scan instead of typing.
        if _LAN_SHARE.is_on():
            # Iter 397: live upload count next to the URL so a glance
            # tells "N files received over LAN this session" — saves a
            # trip to the activity panel. Skipped when count is 0 so
            # the chip stays compact on fresh servers.
            _ul_n = _LAN_SHARE.upload_seq
            ls_label = ("LAN " + _LAN_SHARE.url + f"   up {_ul_n}"
                        if _ul_n > 0
                        else "LAN " + _LAN_SHARE.url)
            (lw, _), _ = cv2.getTextSize(ls_label, cv2.FONT_HERSHEY_DUPLEX,
                                          0.42, 1)
            ls_bw = lw + 20
            # Pulsing border so the user can't miss that the server is on.
            pulse = 0.5 + 0.5 * math.sin(time.time() * 3.0)
            rounded_rect(img, (rx - ls_bw, 24), (rx, 60),
                         (16, 50, 50), radius=10, thickness=-1)
            border_col = tuple(int(c * (0.5 + 0.5 * pulse))
                               for c in C["good"])
            rounded_rect(img, (rx - ls_bw, 24), (rx, 60),
                         border_col, radius=10, thickness=2)
            text_center(img, ls_label, (rx - ls_bw // 2, 46),
                        0.42, C["good"], 1)
            # Iter 210: QR panel anchored under the chip. White card with
            # an accent border + 'SCAN ME' caption so the phone camera
            # locks onto it quickly. Quiet zone (white margin around the
            # code) is baked in by the panel padding.
            qr = _LAN_SHARE.qr_image
            if qr is not None and qr.size > 0:
                qh, qw = qr.shape[:2]
                pad = 10
                panel_w = qw + pad * 2
                panel_h = qh + pad * 2 + 22   # extra row for caption
                panel_x1 = rx - panel_w
                panel_y1 = 72
                panel_x2 = panel_x1 + panel_w
                panel_y2 = panel_y1 + panel_h
                # White card
                rounded_rect(img, (panel_x1, panel_y1),
                             (panel_x2, panel_y2),
                             (240, 240, 240), radius=10, thickness=-1)
                rounded_rect(img, (panel_x1, panel_y1),
                             (panel_x2, panel_y2),
                             C["good"], radius=10, thickness=2)
                # Blit QR — guard against out-of-bounds for tiny window sizes.
                qx, qy = panel_x1 + pad, panel_y1 + pad
                if (qx >= 0 and qy >= 0
                        and qx + qw <= img.shape[1]
                        and qy + qh <= img.shape[0]):
                    img[qy:qy + qh, qx:qx + qw] = qr
                # Caption — dark text on the white card.
                cap = "SCAN ME"
                (cap_w, _), _ = cv2.getTextSize(
                    cap, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
                cv2.putText(img, cap,
                            (panel_x1 + (panel_w - cap_w) // 2,
                             panel_y2 - 7),
                            cv2.FONT_HERSHEY_DUPLEX, 0.45,
                            (20, 20, 20), 1, cv2.LINE_AA)
                # Iter 218: live client tally under the QR card. Each
                # entry is 'N <ip>' so the user sees who's been pushing
                # files. Empty until the first upload — keeps the panel
                # clean for the common case of zero clients.
                clients = _LAN_SHARE.clients
                if clients:
                    cli_x1 = panel_x1
                    cli_y1 = panel_y2 + 4
                    cli_w = panel_w
                    cli_h = 14 + 14 * len(clients) + 8
                    rounded_rect(img, (cli_x1, cli_y1),
                                 (cli_x1 + cli_w, cli_y1 + cli_h),
                                 (16, 22, 28), radius=8, thickness=-1)
                    rounded_rect(img, (cli_x1, cli_y1),
                                 (cli_x1 + cli_w, cli_y1 + cli_h),
                                 (60, 130, 90), radius=8, thickness=1)
                    text(img, "UPLOADS",
                         (cli_x1 + 10, cli_y1 + 14),
                         0.36, C["good"], 1)
                    line_y = cli_y1 + 28
                    for ip, count in clients.items():
                        label = f"{count}  {ip}"
                        text(img, label, (cli_x1 + 10, line_y),
                             0.38, C["fg"], 1)
                        line_y += 14
            rx -= ls_bw + 10
        if self.style:
            bw = 110
            rounded_rect(img, (rx - bw, 24), (rx, 60), (180, 80, 220), radius=10, thickness=-1)
            text_center(img, "STYLE  S", (rx - bw // 2, 42), 0.5, (240, 240, 240), 2)
            rx -= bw + 10
        if self.iron_man:
            bw = 130
            rounded_rect(img, (rx - bw, 24), (rx, 60), (40, 40, 200), radius=10, thickness=-1)
            text_center(img, "IRON MAN  I", (rx - bw // 2, 42), 0.5, (240, 240, 240), 2)
            rx -= bw + 10
        elif self.privacy:
            bw = 130
            rounded_rect(img, (rx - bw, 24), (rx, 60), (90, 90, 120), radius=10, thickness=-1)
            text_center(img, "PRIVACY  P", (rx - bw // 2, 42), 0.5, (240, 240, 240), 2)
            rx -= bw + 10
        if face_stale:
            # Small red pill in the badge chain so the user can see at a
            # glance that their face overlay isn't finding a face.
            bw = 110
            rounded_rect(img, (rx - bw, 24), (rx, 60), C["bad"], radius=10, thickness=-1)
            text_center(img, "NO FACE", (rx - bw // 2, 42), 0.5, (240, 240, 240), 2)
            rx -= bw + 10
        # Persistent muted indicator: parity with the web Iter 98 badge.
        # The transient toast still fires on toggle; this is the always-on cue.
        if SFX.muted:
            bw = 90
            rounded_rect(img, (rx - bw, 24), (rx, 60), C["bad"], radius=10, thickness=-1)
            text_center(img, "MUTED  \\", (rx - bw // 2, 42), 0.5, (240, 240, 240), 2)
            rx -= bw + 10
        # Adaptive fps color (Iter 102): green >=30, gold 20-29, red <20.
        # Parity with web's fps element; gives a perf cue at a glance.
        fps_col = (C["good"] if self.fps >= 30
                   else (60, 180, 240) if self.fps >= 20    # BGR gold-ish
                   else (90, 100, 240))                     # BGR red-pink
        text(img, f"{self.fps:4.1f} FPS", (rx - 90, 48), 0.5, fps_col)

    HELP_SECTIONS = [
        ("MODES", [
            ("1 / 2 / 3 / 4", "Files / Orbit / Graph / Paint"),
            ("M  or  TAB", "next mode"),
        ]),
        ("GESTURES - files / orbit", [
            ("pinch", "grab a file / folder"),
            ("pinch + drag", "carry a file to a cluster"),
            ("release pinch", "drop on the hovered cluster"),
            ("palm (any hand)", "pan camera (Orbit)"),
            ("both palms", "zoom (Orbit)"),
            ("fist (held 0.7s)", "reset 3D view (Orbit)"),
            ("point + dwell 0.7s", "drill in / switch tab"),
            ("point top/bottom edge", "scroll drill list"),
        ]),
        ("GESTURES - paint", [
            ("index", "draw"),
            ("two fingers", "pause / new stroke"),
            ("fist", "undo last stroke"),
            ("palm", "clear all"),
            ("pinch tighter", "thinner brush"),
        ]),
        ("GESTURES - graph", [
            ("point + dwell", "pick algorithm / RUN button"),
            ("pinch + drag", "move a node"),
            ("two fingers", "connect / disconnect node pairs"),
            ("R", "reset / wipe the demo graph"),
        ]),
        ("KEYS", [
            ("Z", "undo last move (paint: last stroke)"),
            ("Shift+Z", "undo all (paint: clear all)"),
            ("I", "iron-man helmet overlay"),
            ("P", "privacy mosaic"),
            ("S", "style overlay"),
            ("R", "reset current mode"),
            ("X", "Files sort: name -> size -> mtime"),
            ("F", "Files filter (type to narrow, Esc clears)"),
            ("V", "peek file under fingertip (FILES + ORBIT drill)"),
            ("A", "auto-sort source by extension affinity"),
            ("T", "tag source file under fingertip for batch dispatch"),
            ("Shift+T", "tag all currently visible source files"),
            ("Q", "lasso: pinch-draw a freeform polygon over source rows"),
            (",  .  ;", "timeline scrubber nudge / reset (dim older rows)"),
            ("Y", "lock / unlock source file (blocks accidental grab)"),
            ("*", "pin / unpin source row (floats to top across reloads)"),
            ("+", "arm cluster-draw - next pinch in empty space adds a custom drop zone"),
            ("-", "delete the hovered custom cluster (only when empty)"),
            ("Shift+A", "auto-sort dry-run preview (A confirms, ESC cancels)"),
            ("two-pinch", "both hands pinch same source row -> duplicate"),
            ("hand-off", "while carrying, other hand pinches nearby; first releases -> baton pass"),
            ("E", "eye gaze crosshair (view + biases ambiguous flicks)"),
            ("K", "screenshot to source (PAINT: saves the bare paint canvas)"),
            ("B", "toggle LAN HTTP share (browse workspace from phone)"),
            ("[ / ]", "darken / brighten camera feed"),
            ("\\  |", "toggle UI sound"),
            ("D", "toggle hand-debug strip"),
            ("G", "toggle holographic floor (Orbit)"),
            ("?  H  /", "this overlay"),
            ("ESC", "cancel modal / grab / stroke -> quit"),
        ]),
    ]

    def _draw_help(self, img):
        if not self.help_visible:
            return
        # Backdrop
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (W, H), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)
        # Card
        cw = min(880, W - 80)
        ch = min(620, H - 80)
        x0 = (W - cw) // 2
        y0 = (H - ch) // 2
        panel(img, (x0, y0), (x0 + cw, y0 + ch), alpha=0.94)
        rounded_rect(img, (x0, y0), (x0 + cw, y0 + ch),
                     C["accent"], radius=16, thickness=2)
        text(img, "air-control - reference", (x0 + 28, y0 + 40), 0.75,
             C["accent"], 2)
        # Iter 440: surface all keys that close the overlay (was
        # "? or H" only; / and Esc also work but were undocumented).
        # Iter 515: switch separator from " / " to " · " — was
        # ambiguous ("H / /" read as H-slash-slash rather than H-key
        # + slash-key). Web already uses "·". cv2's text() helper
        # uses PIL which renders U+00B7 cleanly.
        text(img, "press ?  ·  H  ·  /  ·  Esc to close",
             (x0 + cw - 260, y0 + 40), 0.42, C["muted"])
        # Two columns
        col_w = (cw - 80) // 2
        cols = [[], []]
        for i, sec in enumerate(self.HELP_SECTIONS):
            cols[0 if i < 2 else 1].append(sec)
        for ci in range(2):
            cy = y0 + 88
            cx = x0 + 28 + ci * (col_w + 24)
            for (title, items) in cols[ci]:
                text(img, title, (cx, cy), 0.45, C["good"], 2)
                cv2.line(img, (cx, cy + 6), (cx + col_w - 16, cy + 6),
                         C["accent"], 1, cv2.LINE_AA)
                cy += 26
                for (key, desc) in items:
                    text(img, key, (cx, cy), 0.45, (124, 208, 255), 1)
                    # Iter 167: desc column starts 70px earlier (130 vs 200)
                    # so longer descriptions like 'undo last move (paint:
                    # last stroke)' or the new Iter 166 X/ESC entries fit
                    # the available column width instead of bleeding past.
                    text(img, desc, (cx + 130, cy), 0.45, C["fg"])
                    cy += 22
                cy += 14

    def _draw_hand_debug(self, img, hands):
        """Bottom strip showing each hand's detection + pinch state. Lets you
        see at a glance whether MediaPipe is picking up both hands and whether
        your pinch_ratio is actually crossing the threshold (~0.42 ON)."""
        panel(img, (W // 2 - 290, H - 32), (W // 2 + 290, H - 6), alpha=0.55, radius=10)
        x = W // 2 - 274
        for label in ("Left", "Right"):
            h = hands[label]
            if h is None:
                text(img, f"{label[0]}  (no hand)", (x, H - 13), 0.45, (120, 120, 120))
            else:
                pa = self.pinch.active.get(label, False)
                if pa:
                    state, col = "PINCH", C["good"]
                elif h.is_palm:
                    state, col = "PALM",  C["accent"]
                elif h.is_fist:
                    state, col = "FIST",  C["accent2"]
                elif h.is_point:
                    state, col = "POINT", C["accent"]
                else:
                    # Iter 155: web shows '—' for "no recognised gesture";
                    # cv2 was showing an empty string which left an awkward
                    # gap in the debug strip row.
                    state, col = "—",     C["muted"]
                conf = self.tracker.last_conf.get(label, 0.0)
                head = (f"{label[0]}  ratio {h.pinch_ratio:.2f}  span {int(h.span):3d}  "
                        f"{state}  conf ")
                text(img, head, (x, H - 13), 0.42, col, thick=2 if pa else 1)
                # Iter 109: adaptive color on the conf% tail so low-confidence
                # detection becomes visible at a glance (BGR colors).
                (hw, _), _ = cv2.getTextSize(head, cv2.FONT_HERSHEY_DUPLEX,
                                             0.42, 2 if pa else 1)
                conf_col = ((124, 255, 160) if conf >= 0.7
                            else (124, 208, 255) if conf >= 0.5
                            else (138, 124, 255))
                text(img, f"{int(conf * 100):3d}%",
                     (x + hw, H - 13), 0.42, conf_col, thick=2 if pa else 1)
            x += 270

    def _draw_pinch_ring(self, img, hand):
        """Visible feedback for the pinch threshold: a ring at the
        thumb/index midpoint that shrinks as pinch_ratio drops toward the
        ON threshold (0.50). Snaps to a bright filled mark once pinching.
        Mirrors the web Iter 28 ring."""
        if hand is None:
            return
        r = hand.pinch_ratio
        closed = self.pinch.active.get(hand.label, False)
        if r > 0.95 and not closed:
            return
        mx = (hand.thumb[0] + hand.tip[0]) // 2
        my = (hand.thumb[1] + hand.tip[1]) // 2
        # Map r=0.95 -> radius 26, r=0.50 (ON) -> radius 9 (post-snap mark).
        if closed:
            radius = 9
        else:
            t = max(0.0, min(1.0, (0.95 - r) / (0.95 - 0.50)))
            radius = int(26 - 17 * t)
        if closed:
            # Green-tinted ring + filled inner dot, matches "good" debug color.
            cv2.circle(img, (mx, my), radius, C["good"], 2, cv2.LINE_AA)
            cv2.circle(img, (mx, my), 3, C["good"], -1, cv2.LINE_AA)
        else:
            t = max(0.0, min(1.0, (0.95 - r) / (0.95 - 0.50)))
            # BGR: cool white -> accent cyan as we tighten.
            col = (
                int(255 - 0 * t),       # B stays high
                int(230 - 16 * t),      # G dips slightly
                int(220 - 70 * t),      # R drops (so it cools toward cyan)
            )
            cv2.circle(img, (mx, my), radius, col,
                       max(1, int(1 + 1.5 * t)), cv2.LINE_AA)
            # Progress arc on the outer ring once past 50%.
            if t > 0.5:
                end_deg = -90 + int(360 * t)
                cv2.ellipse(img, (mx, my), (radius + 4, radius + 4), 0,
                            -90, end_deg, C["accent"], 2, cv2.LINE_AA)

    def _draw_hand(self, img, hand):
        if hand is None: return
        lm = hand.landmarks
        for a, b in mp_hands.HAND_CONNECTIONS:
            cv2.line(img, lm[a], lm[b], (90, 110, 140), 1, cv2.LINE_AA)
        for x, y in lm:
            cv2.circle(img, (x, y), 4, (180, 180, 220), -1, cv2.LINE_AA)
        # Iter 140: thicken the thumb-tip cue when pinching so the
        # 'grabbed' state reads stronger than 'hovering'. col stays C["good"]
        # (green) while pinching; line jumps from 1px to 2px.
        is_pinch = self.pinch.active.get(hand.label, False)
        col = C["good"] if is_pinch else C["accent"]
        line_w = 2 if is_pinch else 1
        cv2.circle(img, hand.tip, 11, col, 2, cv2.LINE_AA)
        cv2.circle(img, hand.thumb, 7, col, 1, cv2.LINE_AA)
        cv2.line(img, hand.thumb, hand.tip, col, line_w, cv2.LINE_AA)
        trail = self.tip_trail[hand.label]
        trail.append(hand.tip)
        for i in range(1, len(trail)):
            a = i / len(trail)
            cc = tuple(int(c * a) for c in C["accent"])
            cv2.line(img, trail[i - 1], trail[i], cc, max(1, int(5 * a)), cv2.LINE_AA)

    def run(self):
        cv2.namedWindow("Air Control", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Air Control", W, H)
        boot_begin(self.modes[self.mode_i].NAME)
        while True:
            ok, frame = self.cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            if frame.shape[1] != W or frame.shape[0] != H:
                frame = cv2.resize(frame, (W, H))
            cam_mul = max(1, min(100, int(self.cam_brightness * 100)))
            img = (frame.astype(np.uint16) * cam_mul // 100).astype(np.uint8)

            # Face landmarks needed for iron_man and/or style. Pull them once,
            # share across both. privacy uses cheaper bbox detector instead.
            # Iter 236: also pull when gaze tracking is on so EYE GAZE
            # has iris landmarks to project from.
            face_lms = None
            if self.iron_man or self.style or _GAZE.enabled:
                if self._first_face_attempt_t == 0.0:
                    self._first_face_attempt_t = time.time()
                face_lms = self.face_tracker.landmarks(frame)
            if face_lms is not None:
                self._last_face_t = time.time()
                _GAZE.update_from_landmarks(face_lms)
            if self.iron_man and face_lms is not None:
                draw_iron_man(img, face_lms)
            elif self.privacy:
                if self._first_face_attempt_t == 0.0:
                    self._first_face_attempt_t = time.time()
                bbox = self.face_tracker.bbox(frame)
                if bbox is not None:
                    self._last_face_t = time.time()
                apply_privacy_blur(img, bbox)
            # Style: neon face mesh under everything else (drawn now so hand
            # skeleton and HUD stay on top).
            if self.style and face_lms is not None and not self.iron_man:
                draw_face_mesh_neon(img, face_lms)

            hands = self.tracker.process(frame)
            for lab in ("Left", "Right"):
                if hands[lab] is None and self.tip_trail[lab]:
                    self.tip_trail[lab].clear()
            if hands["Left"] is not None or hands["Right"] is not None:
                idle_hint_mark()

            tab_bar = self._update_tabs(hands)

            if self.mode_i != self._prev_mode_i:
                # Iter 448: clear grab state on the LEAVING mode so a
                # mid-pinch tab/1-9 switch doesn't leave a dangling
                # carry that re-engages on return (potentially dropping
                # the carried file at a stale drag_pos when hands have
                # moved). Also clears OrbitMode 3D node drag state.
                if self._prev_mode_i >= 0:
                    _leaving = self.modes[self._prev_mode_i]
                    if getattr(_leaving, "grabbed_path", None) is not None:
                        _leaving.grabbed_path = None
                        _leaving.grabbed_from = None
                        _leaving.grabbed_by = None
                        _leaving.drag_pos = None
                        _leaving.drag_vel = None
                        if hasattr(_leaving, "grabbed_bonus"):
                            _leaving.grabbed_bonus = []
                    if getattr(_leaving, "dragging", None) is not None:
                        _leaving.dragging = None
                # Iter 449: also tear down cluster-draw state on mode
                # exit. An armed/in-flight draw belonging to FILES has
                # no meaning in ORBIT/etc, and returning to FILES with
                # a half-drawn rect would render a ghost rectangle
                # over whatever the user just navigated to.
                if (_CLUSTER_DRAW["armed"]
                        or _CLUSTER_DRAW["drawing"]):
                    _CLUSTER_DRAW["armed"] = False
                    _CLUSTER_DRAW["drawing"] = False
                    _CLUSTER_DRAW["start"] = None
                    _CLUSTER_DRAW["end"] = None
                    _CLUSTER_DRAW["drawing_hand"] = None
                # Iter 450: cancel lasso + clear hand-off state on
                # mode exit too. Re-entering FILES with a lingering
                # armed lasso would let the very next pinch trigger
                # a polygon draw the user has already mentally moved
                # on from; same logic for the hand-off baton.
                if self._prev_mode_i >= 0:
                    _leaving = self.modes[self._prev_mode_i]
                    if hasattr(_leaving, "_cancel_lasso"):
                        try:
                            _leaving._cancel_lasso()
                        except Exception:
                            pass
                    if getattr(_leaving, "_handoff_state", None) is not None:
                        _leaving._handoff_state = None
                    # Iter 451: end any in-flight PaintMode stroke on
                    # mode exit so returning doesn't extend the same
                    # stroke across a deliberate tab-switch interrupt.
                    if (isinstance(_leaving, PaintMode)
                            and _leaving.current is not None):
                        _leaving.current = None
                entering = self.modes[self.mode_i]
                # Any mode with a refresh() should re-read disk on entry, so
                # moves done in the OTHER mode (or outside the app) show up
                # immediately. Previously only OrbitMode refreshed, which
                # meant FILES kept stale state after an ORBIT move.
                if hasattr(entering, "refresh"):
                    entering.refresh()
                self._prev_mode_i = self.mode_i
            # Iter 209: pick up LAN-uploaded files without needing R. The
            # server thread bumps _LAN_SHARE.upload_seq on each successful
            # POST; here we compare to the last seen value and refresh
            # the active mode (and ORBIT/GRAPH/etc. via their own refresh)
            # so the new file pops into view in <1 frame.
            seq = _LAN_SHARE.upload_seq
            if seq != getattr(self, "_lan_upload_seq", 0):
                prev_seq = getattr(self, "_lan_upload_seq", 0)
                self._lan_upload_seq = seq
                for m in self.modes:
                    if hasattr(m, "refresh"):
                        try: m.refresh()
                        except Exception: pass
                # Iter 260: defer the toast through a 1.5s burst window
                # so back-to-back uploads collapse into one rollup
                # "LAN upload x5 (latest: <name>)" instead of bouncing
                # the toast slot. Per-row green flash + audio drop
                # still fire per arrival. Parity w/ web Iter 259.
                missed = max(1, seq - prev_seq)
                tail = list(_LAN_SHARE.recent_uploads)[-missed:]
                if not hasattr(self, "_lan_burst_files"):
                    self._lan_burst_files = []
                    self._lan_burst_ips = []
                    self._lan_burst_first_t = 0.0
                if not hasattr(self, "_lan_burst_ips"):
                    # Iter 275: backfill on running instances where the
                    # burst state was created pre-275 without an ips
                    # companion list.
                    self._lan_burst_ips = []
                # Iter 428: per-arrival byte tracking so the flush
                # toast can roll up "LAN upload x3 ... · 12.4 MB"
                # (recent_uploads entries already carry `size`).
                if not hasattr(self, "_lan_burst_bytes"):
                    self._lan_burst_bytes = []
                for entry in tail:
                    n = entry.get("name")
                    ip = entry.get("ip")
                    sz = entry.get("size")
                    if n:
                        self._lan_burst_files.append(n)
                        self._lan_burst_ips.append(ip or "")
                        self._lan_burst_bytes.append(
                            sz if isinstance(sz, int) else 0)
                if self._lan_burst_first_t == 0.0:
                    self._lan_burst_first_t = time.time()
                SFX.drop() if hasattr(SFX, "drop") else None
                # Iter 249: flash + autoscroll each just-arrived row in
                # FilesMode so the recipient can spot WHICH file landed
                # in a long inbox. Walk recent_uploads from the count
                # we missed (seq - prev_seq), most-recent at the end.
                try:
                    fm = next((m for m in self.modes
                               if hasattr(m, "flash_recv")), None)
                    if fm is not None:
                        missed = max(1, seq - prev_seq)
                        tail = list(_LAN_SHARE.recent_uploads)[-missed:]
                        for entry in tail:
                            fm.flash_recv(entry.get("name"))
                except Exception:
                    pass
                # Iter 258: 3D arrival pulse (parity w/ web Iter 257).
                # Without this the recipient gets zero visible feedback
                # for inbound files when they're in ORBIT — the toast
                # mentions "LAN upload received" but you can't tell
                # which folder grew. Push a shockwave at the projected
                # source-cluster screen pos so the eye is drawn to it.
                # Iter 267: also push a flying card from the top-right
                # corner (where outbound beams would conceptually leave)
                # to the receiving cluster center — parity w/ web BEAM
                # inbound arc. Lands one flight per arrival in the
                # missed-tail so a burst of N uploads spawns N flights.
                try:
                    cur = self.modes[self.mode_i]
                    target_xy = None
                    if isinstance(cur, OrbitMode):
                        src_node = next(
                            (n for n in cur.nodes
                             if n.get("name") == "source"), None)
                        if src_node is not None:
                            sx, sy, _sz, _ss = cur._project(src_node["pos"])
                            target_xy = (sx, sy)
                            push_shockwave(target_xy,
                                           C["good"], r1=90, life=0.72,
                                           width=2)
                            try:
                                cur.parts.burst(target_xy,
                                                C["good"], n=18)
                            except Exception:
                                pass
                    elif isinstance(cur, FilesMode):
                        sx1, sy1, sx2, sy2 = cur.SOURCE_RECT
                        target_xy = ((sx1 + sx2) // 2, (sy1 + sy2) // 2)
                    if target_xy is not None:
                        missed_n = max(1, seq - prev_seq)
                        recent = list(_LAN_SHARE.recent_uploads)[-missed_n:]
                        for i, entry in enumerate(recent):
                            entry = entry or {}
                            nm = entry.get("name") or "upload"
                            ip_short = (entry.get("ip") or "").split(".")[-1]
                            # Iter 275: prefix the flight label with
                            # the sender IP's last octet so multi-peer
                            # bursts are attributable as cards land
                            # ("42 foo.png").
                            label = (f"{ip_short} {nm}"
                                     if ip_short else nm)
                            # Stagger lifetimes so a burst reads as a
                            # cascade rather than a simultaneous landing.
                            push_flight((W - 40, 40), target_xy,
                                        C["good"], label,
                                        life=0.55 + 0.08 * i)
                except Exception:
                    pass
            # Iter 271: drain peer-join notices from the HTTP server
            # thread. Each entry is a new client IP that just POSTed
            # for the first time (or returned after falling out of the
            # 6-slot client ring). One toast per IP; the deque is
            # bounded so a flood is naturally clamped.
            try:
                while _LAN_SHARE.pending_join_notices:
                    new_ip = _LAN_SHARE.pending_join_notices.popleft()
                    _set_undo_toast(f"LAN client {new_ip} connected")
            except Exception:
                pass
            # Iter 288: drain byte-equal duplicate notices. One toast
            # per dup so the user knows the new arrival is content-
            # identical to an existing source file. We never auto-
            # dedupe; the user gets to decide. Parity w/ web Iter 287.
            try:
                while _LAN_SHARE.pending_dup_notices:
                    new_nm, existing_nm, sha8 = \
                        _LAN_SHARE.pending_dup_notices.popleft()
                    _set_undo_toast(
                        f"warn: '{new_nm}' = '{existing_nm}' (sha {sha8})"
                    )
            except Exception:
                pass
            # Iter 260: flush the LAN-upload burst once the 1.5s window
            # since first arrival has elapsed. Runs every frame so the
            # toast eventually fires even if no further uploads land
            # to re-trigger the seq detection above.
            burst = getattr(self, "_lan_burst_files", None)
            if burst:
                if time.time() - self._lan_burst_first_t >= 1.5:
                    n = len(burst)
                    # Iter 275: surface sender IP(s) in the rollup so
                    # multi-peer bursts are attributable — single IP
                    # reads as "from 192.168.1.42", multi-IP as
                    # "from 3 peers".
                    ips = getattr(self, "_lan_burst_ips", []) or []
                    unique_ips = {ip for ip in ips if ip}
                    if len(unique_ips) == 1:
                        suffix = f" from {next(iter(unique_ips))}"
                    elif len(unique_ips) > 1:
                        suffix = f" from {len(unique_ips)} peers"
                    else:
                        suffix = ""
                    # Iter 428: byte total of the burst (parity w/ web
                    # _flushRecvBurst Iter 416). Suppressed silently
                    # when any arrival had size==0 (would under-report).
                    _bytes_list = getattr(self, "_lan_burst_bytes", [])
                    if _bytes_list and all(b > 0 for b in _bytes_list):
                        _bsuf = f"  *  {_format_bytes(sum(_bytes_list))}"
                    else:
                        _bsuf = ""
                    if n == 1:
                        _set_undo_toast(
                            f"LAN upload: {burst[0]}{suffix}{_bsuf}")
                    else:
                        _set_undo_toast(
                            f"LAN upload x{n} (latest: {burst[-1]})"
                            f"{suffix}{_bsuf}")
                    self._lan_burst_files = []
                    self._lan_burst_ips = []
                    self._lan_burst_bytes = []
                    self._lan_burst_first_t = 0.0
            mode = self.modes[self.mode_i]
            pinch_pos = mode.update(hands, self.pinch)
            # Iter 254: consume PaintMode's auto-save-before-clear flag.
            # Refresh all modes so the freshly-saved paint_<ts>.png shows
            # up in source the next time the user tabs to FILES, and fire
            # the green recv flash on its row so the arrival is visible
            # without needing to switch modes.
            if isinstance(mode, PaintMode) and getattr(
                    mode, "_pending_autosave", None) is not None:
                # Iter 489: tuple form (snap_path, stroke_count); fall
                # back to plain Path for any legacy callers.
                _ps = mode._pending_autosave
                if isinstance(_ps, tuple):
                    saved, _ps_n = _ps
                else:
                    saved, _ps_n = _ps, 0
                mode._pending_autosave = None
                for m in self.modes:
                    if hasattr(m, "refresh"):
                        try: m.refresh()
                        except Exception: pass
                fm = next((m for m in self.modes
                           if hasattr(m, "flash_recv")), None)
                if fm is not None:
                    try: fm.flash_recv(saved.name)
                    except Exception: pass
                # Iter 431: byte size for paint auto-save toast so the
                # palm-clear destructive gesture confirms how much
                # canvas state was preserved before wipe. Parity w/
                # Iter 394's manual K-save toast.
                # Iter 489: also append stroke count captured before
                # the wipe (parity w/ K save toast Iter 474).
                try:
                    _ssz = file_size_str(saved)
                    _stsfx = (
                        f", {_ps_n} stroke"
                        + ("" if _ps_n == 1 else "s")
                        if _ps_n else "")
                    _set_undo_toast(
                        f"paint auto-saved {saved.name} "
                        f"({_ssz}{_stsfx})")
                except Exception:
                    _set_undo_toast(f"paint auto-saved {saved.name}")
            mode.draw(img, hands, pinch_pos)

            if self.style:
                draw_hand_bloom_pass(img, hands["Left"])
                draw_hand_bloom_pass(img, hands["Right"])
            self._draw_hand(img, hands["Left"])
            self._draw_hand(img, hands["Right"])
            self._draw_pinch_ring(img, hands["Left"])
            self._draw_pinch_ring(img, hands["Right"])

            now = time.time()
            dt = max(1e-3, min(0.05, now - self.last_t))
            update_draw_shockwaves(img, dt)
            update_draw_flights(img, dt, self.particles)
            self.particles.update_draw(img, dt)
            self.last_t = now
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)
            fps_push(self.fps)

            # Style overlay (vignette + scanline) goes on AFTER scene/hands but
            # BEFORE the HUD so HUD chrome reads clearly.
            if self.style:
                apply_style_overlay(img, now)

            draw_hud_frame(img)
            self._draw_hud(img, hands)
            render_stats(img)
            render_fps_chart(img)
            render_activity(img)
            render_undo_toast(img)
            if self.show_hand_debug:
                self._draw_hand_debug(img, hands)
            if tab_bar is not None:
                x1, y1, x2, y2, prog = tab_bar
                cv2.rectangle(img, (x1, y1), (x2, y2), C["panelHi"], -1)
                cv2.rectangle(img, (x1, y1), (int(x1 + (x2 - x1) * prog), y2), C["accent"], -1)

            # Iter 127: skip the idle hint when help is open — the help
            # backdrop already overlays everything; drawing both makes the
            # center text crowded.
            if not self.help_visible:
                render_idle_hint(img, self.modes[self.mode_i].NAME)
            render_mode_wipe(img)
            # Iter 181: file content preview modal goes on top of the scene
            # (and on top of mode-wipe) but below help, so a user pressing
            # ? while peeking still sees help as the topmost layer.
            _PREVIEW.render(img)
            # Iter 190: HOVER TOOLTIP — passive dwell-triggered info card.
            # tick() updates dwell state every frame from the current
            # hands snapshot; render() paints the tip once the threshold
            # is past. Auto-suppresses when any modal (preview / help /
            # filter input) is open or while a grab/lasso is in flight.
            _HOVER_TIP.tick(self, mode, hands)
            _HOVER_TIP.render(img)
            # Iter 236: EYE GAZE crosshair. Sits above the tooltip so a
            # parked gaze always shows even when a tip is fading. Below
            # help so the help overlay reclaims focus on '?'.
            _GAZE.render(img)
            self._draw_help(img)
            render_boot(img)
            flush_text(img)
            # Dynamic window title: "<MODE>  ·  Air Control".
            # Only push to cv2.setWindowTitle when the wanted string changes;
            # repeated SetWindowTextW calls on Windows have non-zero cost.
            wanted_title = self.modes[self.mode_i].NAME + "  ·  Air Control"
            if getattr(self, "_last_title", None) != wanted_title:
                self._last_title = wanted_title
                try:
                    cv2.setWindowTitle("Air Control", wanted_title)
                except Exception:
                    pass
            cv2.imshow("Air Control", img)
            k = cv2.waitKey(1) & 0xFF
            if k != 0xFF:
                # Any real keypress also counts as "user is here", so the
                # idle hint hides while the user is configuring overlays.
                idle_hint_mark()
            # Iter 180: F-filter intercept (parity w/ web Iter 170). While
            # the filter input is open on FilesMode, swallow alphanumerics +
            # editing keys here so they don't bubble up to mode shortcuts
            # like 1/2/3/4, R, X, etc. Esc closes & clears, Enter commits
            # (keeps the filter but releases the live capture), Backspace
            # pops the last char.
            if (k != 0xFF
                    and isinstance(mode, FilesMode)
                    and mode.filter_active):
                if k == 27:                       # Esc: clear + close
                    # Iter 453: also surface the filter text here for
                    # consistency w/ outer ESC chain. Silent if filter
                    # was empty (user just opened F and bailed —
                    # nothing to confirm clearing).
                    _was_in = mode.filter
                    mode.filter = ""
                    mode.filter_active = False
                    if _was_in:
                        _set_undo_toast(
                            f"filter cleared (was '{_was_in}')")
                    SFX.click()
                    continue
                if k in (13, 10):                 # Enter: keep filter, exit input
                    mode.filter_active = False
                    SFX.click()
                    continue
                if k == 8:                        # Backspace
                    if mode.filter:
                        mode.filter = mode.filter[:-1]
                        SFX.click()
                    continue
                if 32 <= k <= 126:                # printable ASCII
                    if len(mode.filter) < 32:
                        mode.filter += chr(k).lower()
                        SFX.click()
                    continue
                # Any other key while filter is active — swallow it so it
                # doesn't trip mode shortcuts mid-type.
                continue
            if k == 27:  # ESC
                # If a destructive modal is open, treat ESC as "cancel it"
                # first. Only quit when there's nothing modal to dismiss.
                # Mirrors the web Iter 75 panic-close.
                consumed = False
                if self.help_visible:
                    self.help_visible = False
                    consumed = True
                # Iter 181: ESC closes the V-key file preview before any
                # mode-level cancel runs, so a user staring at a preview
                # can dismiss it without losing an in-flight grab.
                if _PREVIEW.visible:
                    _PREVIEW.close()
                    consumed = True
                # Iter 188: cancel an in-progress lasso before any other
                # layer so a mid-draw user pressing Esc abandons the
                # polygon without clobbering pre-existing filter or tags.
                if isinstance(mode, FilesMode) and mode._cancel_lasso():
                    _set_undo_toast("lasso cancelled")
                    consumed = True
                # Iter 199: reset the timeline scrubber if engaged. Sits
                # between lasso and filter so a single Esc clears the
                # scrub before falling through to text input state.
                if (isinstance(mode, FilesMode)
                        and mode.timeline_playhead > 0):
                    # Iter 452: capture the cutoff age BEFORE clearing
                    # so the toast tells user what threshold they just
                    # turned off ("timeline: off (was 3d)").
                    try:
                        _thr_esc = mode._timeline_threshold()
                        _age_esc = (_format_age(_thr_esc)
                                    if _thr_esc else "")
                    except Exception:
                        _age_esc = ""
                    mode.timeline_playhead = 0.0
                    _set_undo_toast(
                        f"timeline: off (was {_age_esc})"
                        if _age_esc else "timeline: off")
                    consumed = True
                # Iter 180: a committed-but-still-active F filter (the user
                # pressed Enter to release the input but the buffer is still
                # narrowing the list) is part of the layered ESC chain too.
                # Drop it BEFORE the grab-cancel branch so a stray ESC clears
                # the filter first instead of jumping straight to grab.
                if isinstance(mode, FilesMode) and mode.filter:
                    # Iter 453: surface the filter text that was just
                    # cleared so the ESC confirms what state got
                    # dropped (parity w/ Iter 452 timeline-off recall).
                    _was_filter = mode.filter
                    mode.filter = ""
                    mode.filter_active = False
                    _set_undo_toast(
                        f"filter cleared (was '{_was_filter}')")
                    consumed = True
                # Iter 185: ESC also drops any tagged batch. Sits between
                # filter and grab in the layered cancel — a user with both
                # a filter and a tag set needs two ESCs (filter first, then
                # tags), which matches the visual prominence (filter chip
                # is bigger than tag count).
                if isinstance(mode, FilesMode) and mode.tagged:
                    n = len(mode.tagged)
                    # Iter 454: include byte total of the cleared tag
                    # set (parity w/ recent Iter 421/422 lasso/Shift+T
                    # toasts that report bytes on the add path).
                    try:
                        _tcb = sum(p.stat().st_size for p in mode.tagged
                                   if p.exists())
                    except Exception:
                        _tcb = 0
                    _tcb_sfx = f", {_format_bytes(_tcb)}" if _tcb > 0 else ""
                    mode.tagged.clear()
                    _set_undo_toast(f"tags cleared ({n}{_tcb_sfx})")
                    consumed = True
                # Iter 265: cancel an active AUTO-SORT dry-run plan. Sits
                # high in the cancel chain because the preview lines are
                # visually loud — user pressing ESC most likely means
                # 'undraw those lines' before anything else.
                if (isinstance(mode, FilesMode)
                        and mode._dry_run_plan is not None):
                    mode._dry_run_plan = None
                    mode._dry_run_until = 0.0
                    consumed = True
                # Iter 301: cancel an armed/in-progress cluster-draw
                # without committing the in-flight rectangle.
                if (_CLUSTER_DRAW["armed"]
                        or _CLUSTER_DRAW["drawing"]):
                    _CLUSTER_DRAW["armed"] = False
                    _CLUSTER_DRAW["drawing"] = False
                    _CLUSTER_DRAW["start"] = None
                    _CLUSTER_DRAW["end"] = None
                    _CLUSTER_DRAW["drawing_hand"] = None
                    consumed = True
                # Each mode tracks its own pending_trash; cancel whichever
                # is active. Both FilesMode and OrbitMode use the same name.
                # Iter 160: tag the ESC cancel just like the palm/timeout
                # paths from Iter 131 do, so all three reasons read uniformly.
                if hasattr(mode, "pending_trash") and mode.pending_trash is not None:
                    mode.pending_trash = None
                    _set_undo_toast("trash cancelled (esc)")
                    consumed = True
                # GraphMode: stop a running algorithm trace.
                if isinstance(mode, GraphMode) and mode.animation is not None:
                    mode.animation = None
                    mode._render_state = None
                    _set_undo_toast("graph animation cancelled")
                    consumed = True
                # Iter 112: panic-cancel any in-flight grab so the user can
                # bail out of a misfire without flicking into a wrong target.
                # Iter 479: name the file in the cancel toast so the
                # user has a concrete confirmation of WHAT just got
                # released (parity w/ ESC filter/timeline/tags recalls
                # which all name the dropped state). Captures name
                # before resetting since grabbed_path goes None below.
                if getattr(mode, "grabbed_path", None) is not None:
                    _gname = mode.grabbed_path.name
                    _gbonus = len(getattr(mode, "grabbed_bonus", []) or [])
                    mode.grabbed_path = None
                    mode.grabbed_from = None
                    mode.grabbed_by = None
                    mode.drag_pos = None
                    mode.drag_vel = None
                    if hasattr(mode, "grabbed_bonus"):
                        mode.grabbed_bonus = []
                    _gtail = f"  + {_gbonus}" if _gbonus else ""
                    _set_undo_toast(
                        f"grab cancelled ('{_gname}'{_gtail})")
                    consumed = True
                if getattr(mode, "dragging", None) is not None:
                    mode.dragging = None
                    _set_undo_toast("drag cancelled")
                    consumed = True
                # Iter 128: in PaintMode, ESC also closes the active stroke
                # without committing the next sample point. The stroke
                # itself stays on the canvas (Z still pops it cleanly).
                if isinstance(mode, PaintMode) and mode.current is not None:
                    mode.current = None
                    consumed = True
                # Iter 130: audible click whenever ESC actually consumed
                # something. Mirrors the web SFX.click() on ESC cancel.
                if consumed:
                    SFX.click()
                if not consumed:
                    break
            elif k in (ord('m'), ord('M'), 9):  # m / M / TAB cycle modes (works with Korean IME)
                fire_mode_wipe()
                SFX.mode_switch()
                self._set_mode_i((self.mode_i + 1) % len(self.modes))
            elif ord('1') <= k <= ord('9'):
                idx = k - ord('1')
                if idx < len(self.modes):
                    if self.mode_i != idx:
                        fire_mode_wipe()
                        SFX.mode_switch()
                    self._set_mode_i(idx)
            elif k in (ord('\\'), ord('|')):
                # Mute toggle. '/' is already taken for help on cv2.
                # Iter 436: play click both before and after the toggle
                # so EITHER direction gets one audible click — pre-
                # click sounds when going-to-mute (it's the last sound
                # you'll hear), post-click sounds when going-to-unmute
                # (it confirms audio is back). Previously only the
                # unmute direction got a click.
                SFX.click()
                SFX.muted = not SFX.muted
                _PREFS["muted"] = SFX.muted
                prefs_save(_PREFS)
                _set_undo_toast("sound: off" if SFX.muted else "sound: on")
                if not SFX.muted:
                    SFX.click()
            elif k in (ord('r'), ord('R')):
                # Iter 143: per-mode feedback so the user sees R did
                # something — previously Files / Graph / Paint were silent.
                # Iter 149: GraphMode.reset_or_wipe handles its own audio
                # (click on single tap, trash on double-tap wipe) and the
                # toast wording matches that two-stage semantics; only the
                # other branches need the trailing SFX.click.
                if isinstance(mode, GraphMode):
                    before_n = len(mode.nodes)
                    mode.reset_or_wipe()
                    if not mode.nodes and before_n:
                        _set_undo_toast(f"graph wiped ({before_n} nodes)")
                    else:
                        # Iter 432: surface the double-press-to-wipe
                        # affordance directly on the first R since
                        # reset_or_wipe's two-stage semantics were
                        # invisible until you stumbled into it.
                        _set_undo_toast(
                            "graph reset  (R again within 1s to wipe)")
                elif isinstance(mode, PaintMode):
                    n = len(mode.strokes)
                    # Iter 393: push ghosts before clearing so an R
                    # reset fades the strokes out instead of snapping
                    # to black (matches the Shift+Z bulk-wipe path
                    # which already ghosts via Iter 256).
                    for _s in mode.strokes:
                        mode._push_ghost(_s)
                    mode.canvas[:] = 0; mode.strokes.clear()
                    # Iter 150: skip the misleading "paint cleared (0)" toast
                    # when there was nothing on the canvas to begin with.
                    _set_undo_toast(f"paint cleared ({n})" if n else "paint already empty")
                    SFX.click()
                elif isinstance(mode, OrbitMode):
                    mode.reset_view()
                    _set_undo_toast("orbit view reset")
                    SFX.click()
                else:
                    # Iter 471: surface the new source file count post-
                    # refresh so user knows what changed when external
                    # adds/removes prompted the R press ('source
                    # refreshed: 24 files' vs '... → 22 files' if they
                    # also notice the delta in the cluster subtitle).
                    _before = (len(mode.source_files)
                               if isinstance(mode, FilesMode) else 0)
                    mode.refresh()
                    if isinstance(mode, FilesMode):
                        _now = len(mode.source_files)
                        # Iter 501: grammatical singular/plural —
                        # "1 file" vs "N files" instead of "1 files".
                        _word = "file" if _now == 1 else "files"
                        if _now == _before:
                            _set_undo_toast(
                                f"source refreshed ({_now} {_word})")
                        else:
                            _delta = _now - _before
                            _arrow = "+" if _delta > 0 else ""
                            _set_undo_toast(
                                f"source refreshed: {_now} {_word} "
                                f"({_arrow}{_delta})")
                    else:
                        _set_undo_toast("source refreshed")
                    SFX.click()
            elif k in (ord('i'), ord('I')):
                # Iter 152: parity with web Iter 151 — toast + click on toggle.
                # Iter 486: surface mutual exclusion in the toast — if
                # turning iron-man on also disabled an active privacy
                # overlay, name that swap rather than silently flipping.
                _was_priv = self.privacy
                self.iron_man = not self.iron_man
                if self.iron_man:
                    self.privacy = False
                _PREFS["iron_man"] = self.iron_man
                _PREFS["privacy"] = self.privacy
                prefs_save(_PREFS)
                _priv_off = _was_priv and not self.privacy
                _suffix = "  (privacy off)" if _priv_off else ""
                _set_undo_toast(
                    ("iron-man: on" if self.iron_man else "iron-man: off")
                    + _suffix)
                SFX.click()
            elif k in (ord('p'), ord('P')):
                # Iter 486: mirror of I-key — name the iron-man swap.
                _was_iron = self.iron_man
                self.privacy = not self.privacy
                if self.privacy:
                    self.iron_man = False
                _PREFS["iron_man"] = self.iron_man
                _PREFS["privacy"] = self.privacy
                prefs_save(_PREFS)
                _iron_off = _was_iron and not self.iron_man
                _suffix = "  (iron-man off)" if _iron_off else ""
                _set_undo_toast(
                    ("privacy: on" if self.privacy else "privacy: off")
                    + _suffix)
                SFX.click()
            elif k in (ord('s'), ord('S')):
                self.style = not self.style
                _PREFS["style"] = self.style
                prefs_save(_PREFS)
                _set_undo_toast("style: on" if self.style else "style: off")
                SFX.click()
            elif k == ord('z'):
                # In Paint mode Z pops the last stroke (matches fist gesture);
                # everywhere else it undoes the last file op.
                if isinstance(mode, PaintMode):
                    if mode.strokes:
                        # Iter 256: ghost the popped stroke (parity w/
                        # the fist-undo path) so Z and fist behave
                        # identically — both fade the stroke out.
                        popped = mode.strokes.pop()
                        mode._push_ghost(popped)
                        mode._rebuild()
                        # Iter 373: count Z-undos in PaintMode in UN
                        # stats (same pattern as fist-undo above).
                        stats_bump("undo")
                    else:
                        _set_undo_toast("nothing to undo")
                    # Iter 162: fire SFX.click in both branches so the
                    # keystroke is audibly acknowledged even when there
                    # was nothing to pop (parity with web Z in PAINT).
                    SFX.click()
                else:
                    status = undo_last_move()
                    _set_undo_toast(status)
                    # Iter 163: on a failed undo (empty stack) undo_last_move
                    # plays no audio cue, so the Z keypress was silent. Add
                    # a click for parity with web's undoLast empty branch.
                    if status.startswith("undo failed"):
                        SFX.click()
                    # Refresh whichever mode is showing files so cards repopulate.
                    if hasattr(mode, "refresh"):
                        try: mode.refresh()
                        except Exception: pass
            elif k == ord('Z'):
                # Shift+Z: paint mode clears canvas, else drain undo stack.
                if isinstance(mode, PaintMode):
                    n = len(mode.strokes)
                    # Iter 256: ghost every cleared stroke so a Shift+Z
                    # bulk wipe also dissolves gracefully instead of
                    # snapping black (parity w/ web).
                    for s in mode.strokes:
                        mode._push_ghost(s)
                    mode.canvas[:] = 0
                    mode.strokes.clear()
                    mode.current = None
                    # Iter 164: same empty-canvas fix as Iter 150 (R-key)
                    # — distinguish 'paint cleared (N)' from already-empty.
                    _set_undo_toast(f"paint cleared ({n})" if n else "paint already empty")
                    SFX.click()
                else:
                    depth = len(_UNDO_STACK)
                    if depth == 0:
                        _set_undo_toast("nothing to undo")
                        # Iter 164: click on empty-stack failure (matches
                        # web Shift+Z empty path which fires SFX.click).
                        SFX.click()
                    else:
                        # Iter 469: pre-sum the bytes that will be
                        # restored across the whole stack so the bulk-
                        # summary toast reports volume too ('undid 5
                        # ops, 24.6 MB'). Matches the per-undo byte
                        # context (Iter 411) at the bulk-drain layer.
                        # Quietly skipped on any stat failure.
                        _ub = 0
                        _ubok = True
                        for _pairs in _UNDO_STACK:
                            for _newp, _origp in _pairs:
                                try:
                                    if _newp.exists():
                                        _ub += _newp.stat().st_size
                                except Exception:
                                    _ubok = False
                                    break
                            if not _ubok:
                                break
                        while _UNDO_STACK:
                            undo_last_move()
                        _ubsz = (f", {_format_bytes(_ub)}"
                                 if _ubok and _ub > 0 else "")
                        _set_undo_toast(
                            f"undid {depth} op"
                            + ("" if depth == 1 else "s")
                            + _ubsz)
                    if hasattr(mode, "refresh"):
                        try: mode.refresh()
                        except Exception: pass
            elif k in (ord('?'), ord('/'), ord('h'), ord('H')):
                # '?' is Shift+/, '/' alone for keyboards that don't send '?'
                self.help_visible = not self.help_visible
                # Iter 153: click on toggle so the keypress lands audibly even
                # before the help backdrop fades in.
                SFX.click()
            elif k in (ord('x'), ord('X')):
                # Iter 438: X works from any mode (parity w/ web). Find
                # the FilesMode instance and cycle its sort; _PREFS
                # persists so other modes pick it up on next refresh.
                # Previously silently no-op'd in non-FILES.
                _fmode = (mode if isinstance(mode, FilesMode) else
                          next((_m for _m in self.modes
                                if isinstance(_m, FilesMode)), None))
                if _fmode is not None:
                    new_mode = _fmode.cycle_sort()
                    # Iter 390: include the implicit direction so the
                    # toast actually tells the user what changed
                    # (previously "sort: mtime" left users guessing
                    # whether newest or oldest comes first).
                    _dir = {"name": "A-Z",
                            "size": "largest first",
                            "mtime": "newest first"}.get(new_mode, "")
                    _msg = (f"sort: {new_mode}  ({_dir})"
                            if _dir else f"sort: {new_mode}")
                    _set_undo_toast(_msg)
                    SFX.click()
            elif k in (ord('f'), ord('F')):
                # Iter 180: open the live filter input on FILES. While
                # filter_active, the intercept block above captures every
                # key (Esc clears, Enter commits, Backspace pops). The
                # filtered list drives both render + hit-tests via
                # FilesMode.visible_source_files / _source_visible_window.
                # Iter 437: if not in FILES, auto-jump there first so F
                # always opens a working filter instead of silently no-
                # op'ing in non-FILES modes (parity w/ web Iter 170).
                if not isinstance(mode, FilesMode):
                    for _i, _m in enumerate(self.modes):
                        if isinstance(_m, FilesMode):
                            fire_mode_wipe()
                            SFX.mode_switch()
                            self._set_mode_i(_i)
                            mode = self.modes[_i]
                            break
                if isinstance(mode, FilesMode):
                    mode.filter_active = True
                    SFX.click()
            elif k in (ord('v'), ord('V')):
                # Iter 181: peek the file under any pointer (fingertip or
                # pinch-midpoint). Parity w/ web Iter 171 V-key Preview.
                # Iter 228: keyboard fallback — when no pointer hovers a
                # row, fall back to first tagged source / first visible
                # source so V works without hand tracking.
                if isinstance(mode, FilesMode):
                    hit_path, hit_origin = mode._pointer_or_fallback(
                        hands, source_only=False)
                    if hit_path is not None:
                        _PREVIEW.open(hit_path, hit_origin)
                        SFX.click()
                    else:
                        _set_undo_toast(
                            "peek: source is empty (or tag with T)")
                        SFX.click()
                # Iter 356: V also peeks inside the ORBIT drill modal
                # so the user can preview a file before pinch-dragging
                # it back out. Falls back through hover -> first selected
                # -> first visible, matching FilesMode's resolver style.
                elif (isinstance(mode, OrbitMode)
                        and mode.drill_index is not None):
                    target = None
                    for lab in ("Left", "Right"):
                        h = hands.get(lab) if hands else None
                        tip = getattr(h, "tip", None) if h else None
                        if tip is None:
                            continue
                        for (f, rect) in mode._drill_row_rects():
                            if (rect[0] <= tip[0] <= rect[2]
                                    and rect[1] <= tip[1] <= rect[3]):
                                target = f
                                break
                        if target is not None:
                            break
                    if target is None and mode.drill_selected:
                        target = next(iter(mode.drill_selected))
                    if target is None:
                        try:
                            vis, _mr, _tp = mode._drill_visible_window()
                            if vis:
                                target = vis[0]
                        except Exception:
                            pass
                    if target is not None:
                        origin = mode.nodes[mode.drill_index]["name"]
                        _PREVIEW.open(target, origin)
                        SFX.click()
                    else:
                        _set_undo_toast("peek: drill is empty")
                        SFX.click()
                else:
                    _set_undo_toast("peek: switch to FILES mode first")
            elif k in (ord(','), ord('<')):
                # Iter 199: TIMELINE SCRUBBER nudge LEFT (older threshold,
                # less dimming). Comma key feels naturally directional and
                # is unused elsewhere. Shift+, = '<' on most layouts.
                if isinstance(mode, FilesMode):
                    # Iter 496: tag "(min)" when ',' fires after the
                    # scrubber is already off — matches the '.' (max)
                    # tag from Iter 495 so both clamps signal "press
                    # registered but value didn't move."
                    _prev_ph = mode.timeline_playhead
                    mode.timeline_playhead = max(0.0,
                        mode.timeline_playhead - 0.05)
                    if mode.timeline_playhead < 0.04:
                        mode.timeline_playhead = 0.0
                        _min_tag = ("  (min)"
                                    if _prev_ph == 0.0 else "")
                        _set_undo_toast(f"timeline: off{_min_tag}")
                    else:
                        # Iter 430: surface the actual cutoff age
                        # alongside the percentage so the user knows
                        # what date their nudge moved past (parity w/
                        # Iter 429's playhead caption).
                        _thr = mode._timeline_threshold()
                        _ag = _format_age(_thr) if _thr else ""
                        _ag_sfx = f"  ({_ag} cutoff)" if _ag else ""
                        _set_undo_toast(
                            f"timeline: {int(mode.timeline_playhead * 100)}%"
                            f"{_ag_sfx}")
                    SFX.click()
            elif k in (ord('.'), ord('>')):
                # Iter 199: TIMELINE SCRUBBER nudge RIGHT (newer threshold,
                # more dimming). Period key, paired with comma.
                if isinstance(mode, FilesMode):
                    # Iter 495: tag "(max)" + skip percent-rewrite when
                    # the clamp held — repeated '.' at 100% was firing
                    # the same "100% (Yd cutoff)" toast every press
                    # with no signal that nothing changed. Parity w/
                    # cam-brightness clamp tag (Iter 156/443) and web
                    # cam Iter 487.
                    _prev_ph = mode.timeline_playhead
                    mode.timeline_playhead = min(1.0,
                        mode.timeline_playhead + 0.05)
                    # Iter 430: include cutoff age (see comma-handler).
                    _thr = mode._timeline_threshold()
                    _ag = _format_age(_thr) if _thr else ""
                    _ag_sfx = f"  ({_ag} cutoff)" if _ag else ""
                    _clamped = (mode.timeline_playhead == _prev_ph
                                and mode.timeline_playhead >= 0.999)
                    _max_tag = "  (max)" if _clamped else ""
                    _set_undo_toast(
                        f"timeline: {int(mode.timeline_playhead * 100)}%"
                        f"{_ag_sfx}{_max_tag}")
                    SFX.click()
            elif k == ord(';'):
                # Iter 199: reset the scrubber to off without going via ESC
                # (which would also clear filter/tags as part of the
                # layered cancel chain).
                if isinstance(mode, FilesMode) and mode.timeline_playhead > 0:
                    # Iter 452: name the cutoff age being cleared so
                    # the toast confirms what the ';' just turned off
                    # (parity w/ ESC path above).
                    try:
                        _thr_sc = mode._timeline_threshold()
                        _age_sc = (_format_age(_thr_sc)
                                   if _thr_sc else "")
                    except Exception:
                        _age_sc = ""
                    mode.timeline_playhead = 0.0
                    _set_undo_toast(
                        f"timeline: off (was {_age_sc})"
                        if _age_sc else "timeline: off")
                    SFX.click()
            elif k in (ord('e'), ord('E')):
                # Iter 236: toggle EYE GAZE crosshair. Pulls face mesh
                # iris landmarks (refine_landmarks=True) and projects
                # gaze to canvas coords; renders a small crosshair where
                # the user is looking. Persisted across launches.
                _GAZE.enabled = not _GAZE.enabled
                _PREFS["gaze_enabled"] = _GAZE.enabled
                prefs_save(_PREFS)
                _set_undo_toast(
                    "eye gaze: on" if _GAZE.enabled else "eye gaze: off")
                SFX.click()
            elif k in (ord('b'), ord('B')):
                # Iter 208: LAN HTTP SHARE — toggle a small read-only HTTP
                # server on FILES_WORKSPACE so another device on the LAN
                # (phone, second PC) can browse to the URL and pull files.
                # Real cross-device transfer paralleling the web Iter 207
                # BROADCAST BEAM. The URL is also shown as a HUD chip
                # while the server is up.
                if _LAN_SHARE.is_on():
                    # Iter 413: capture upload + unique-client counts
                    # BEFORE stop() so the off-toast can summarize what
                    # the server saw this session. Saves the user a
                    # trip to the activity panel after taking it down.
                    _n_up = _LAN_SHARE.upload_seq
                    _n_cl = len(_LAN_SHARE.clients)
                    _LAN_SHARE.stop()
                    if _n_up > 0:
                        _set_undo_toast(
                            f"LAN share: off ({_n_up} upload"
                            + ("" if _n_up == 1 else "s")
                            + f" from {_n_cl} client"
                            + ("" if _n_cl == 1 else "s") + ")")
                    else:
                        _set_undo_toast("LAN share: off")
                    SFX.click()
                else:
                    if _LAN_SHARE.start():
                        _set_undo_toast(f"LAN share: {_LAN_SHARE.url}")
                        SFX.click()
                    else:
                        _set_undo_toast("LAN share: failed (port busy?)")
                        SFX.click()
            elif k in (ord('k'), ord('K')):
                # Iter 205: SCREENSHOT TO SOURCE — save the current viewport
                # as a PNG file in the source folder. Closes the loop on
                # camera->canvas->file: the screenshot is now a regular
                # source file you can tag/lock/flick like any other.
                # Iter 234: in PAINT mode, K instead saves the bare paint
                # canvas (no cam feed, no HUD, no panels) as a clean
                # PNG. PAINT outputs become real files in source/, with
                # 'paint_' prefix to distinguish them from full-viewport
                # screenshots.
                ts = time.strftime("%Y%m%d_%H%M%S")
                # Iter 488: PAINT branch falls through to full-viewport
                # screenshot when there are no committed strokes — the
                # bare canvas would be empty (zeros) and saving it as
                # paint_TS.png would produce a misleading empty PNG.
                # Parity w/ web (web's PAINT branch only fires on
                # strokes.some(s => s.length >= 2)).
                _has_paint_strokes = (
                    isinstance(mode, PaintMode)
                    and any(s and len(s) >= 2 for s in mode.strokes))
                # Iter 490: track the fallthrough so the saved toast
                # below can append "(no strokes - full canvas)" — tells
                # user why they got a screenshot instead of paint_X.png.
                _paint_fallthrough = (
                    isinstance(mode, PaintMode)
                    and not _has_paint_strokes)
                if isinstance(mode, PaintMode) and _has_paint_strokes:
                    snap_path = FILES_SOURCE / f"paint_{ts}.png"
                    img_to_save = mode.canvas
                    kind_label = "paint"
                else:
                    snap_path = FILES_SOURCE / f"screenshot_{ts}.png"
                    img_to_save = img
                    kind_label = "screenshot"
                try:
                    ok = cv2.imwrite(str(snap_path), img_to_save)
                    if ok:
                        # Iter 394: include written byte size so the
                        # confirmation tells the user how big the
                        # capture turned out (PAINT canvases trend
                        # tiny vs full-viewport screenshots).
                        # Iter 474: in PAINT mode also append stroke
                        # count so user sees how much ink-work just
                        # got captured ('saved paint_X.png (8.2 KB,
                        # 12 strokes)'). Parity w/ web.
                        try:
                            _sz = file_size_str(snap_path)
                            if isinstance(mode, PaintMode):
                                _sn = sum(1 for _s in mode.strokes
                                          if _s and len(_s) >= 2)
                                _stsfx = (
                                    f", {_sn} stroke"
                                    + ("" if _sn == 1 else "s")
                                    if _sn else "")
                                _msg = (f"saved {snap_path.name} "
                                        f"({_sz}{_stsfx})")
                            else:
                                _msg = f"saved {snap_path.name} ({_sz})"
                        except Exception:
                            _msg = f"saved {snap_path.name}"
                        # Iter 490: append the paint-fallthrough hint
                        # to the saved toast so user understands why
                        # they got screenshot_X.png instead of
                        # paint_X.png. Parity w/ web (which pre-toasts
                        # the same hint).
                        if _paint_fallthrough:
                            _msg += "  (no strokes - full canvas)"
                        _set_undo_toast(_msg)
                        # Iter 234: PAINT save also logs to ActivityLog
                        # so the L-history overlay shows the provenance.
                        try:
                            push_activity(kind_label, "source",
                                          [snap_path.name], "move")
                        except Exception:
                            pass
                        # Refresh whichever mode is showing files so the
                        # new file pops up without an R press.
                        for m in self.modes:
                            if hasattr(m, "refresh"):
                                try: m.refresh()
                                except Exception: pass
                        # Iter 263: green-row flash + autoscroll on the
                        # saved file so the user sees WHERE it landed
                        # in source instead of silently appending it.
                        # Parity w/ web Iter 262 and consistency w/
                        # cv2 Iter 254 palm-autosave path.
                        try:
                            fm = next((m for m in self.modes
                                       if hasattr(m, "flash_recv")),
                                      None)
                            if fm is not None:
                                fm.flash_recv(snap_path.name)
                        except Exception:
                            pass
                        SFX.click()
                    else:
                        _set_undo_toast(
                            f"{kind_label} failed (imwrite=0)")
                        SFX.click()
                except OSError as e:
                    _set_undo_toast(f"{kind_label} failed: {e}")
                    SFX.click()
            elif k in (ord('-'), ord('_')):
                # Iter 303: delete the hovered custom cluster IF empty
                # (parity w/ web Iter 302). Non-empty warns — user must
                # clear files first by pinch-grabbing them out. Stock
                # zones (archive/keep/trash) are never removable.
                # Falls back to the most-recently-created custom one if
                # no hand tip hovers a custom zone.
                if isinstance(mode, FilesMode):
                    if not _USER_CLUSTERS:
                        _set_undo_toast(
                            "cluster-delete: no custom clusters")
                        SFX.click()
                    else:
                        tips = []
                        for lab in ("Left", "Right"):
                            h = hands.get(lab) if hands else None
                            if h is not None and getattr(h, "tip", None):
                                tips.append(h.tip)
                        victim = None
                        for tip in tips:
                            for uc in _USER_CLUSTERS:
                                rx1, ry1, rx2, ry2 = uc["rect"]
                                if rx1 <= tip[0] <= rx2 \
                                        and ry1 <= tip[1] <= ry2:
                                    victim = uc
                                    break
                            if victim is not None:
                                break
                        if victim is None:
                            victim = _USER_CLUSTERS[-1]
                        n_files = len(mode.target_files.get(
                            victim["name"], []))
                        if n_files:
                            # Iter 310: Shift+- (k == ord('_')) force-
                            # deletes by sending contents to OS recycle
                            # bin first, then removing the cluster.
                            # Plain '-' still refuses so a stray press
                            # doesn't wipe work. Parity w/ web Iter 309.
                            if k == ord('_'):
                                files = list(mode.target_files.get(
                                    victim["name"], []))
                                # Iter 402: capture total bytes BEFORE
                                # the trash loop so the confirmation
                                # toast can report how much actually
                                # went to recycle bin. Once send2trash
                                # has run, the paths no longer stat.
                                try:
                                    _trashed_bytes_pre = sum(
                                        fp.stat().st_size
                                        for fp in files
                                        if fp.exists())
                                except Exception:
                                    _trashed_bytes_pre = None
                                trashed_n = 0
                                for fp in files:
                                    try:
                                        send2trash.send2trash(str(fp))
                                        trashed_n += 1
                                    except Exception:
                                        pass
                                try:
                                    push_activity(
                                        victim["name"], "trash",
                                        [f.name for f in files], "trash")
                                except Exception:
                                    pass
                                # Iter 383: red burst at the victim's
                                # center to telegraph destruction —
                                # mirrors the Iter 382 creation FX so
                                # cluster lifecycle bookends visually.
                                try:
                                    _r = victim["rect"]
                                    self.particles.burst(
                                        ((_r[0] + _r[2]) // 2,
                                         (_r[1] + _r[3]) // 2),
                                        (138, 124, 255),
                                        n=30, speed=6)
                                except Exception:
                                    pass
                                _USER_CLUSTERS.remove(victim)
                                mode.target_files.pop(
                                    victim["name"], None)
                                mode.target_counts.pop(
                                    victim["name"], None)
                                _persist_user_clusters()
                                mode.refresh()
                                _bsz = (
                                    f", {_format_bytes(_trashed_bytes_pre)}"
                                    if _trashed_bytes_pre
                                    else "")
                                _set_undo_toast(
                                    f"force-removed {victim['name']} "
                                    f"({trashed_n}{_bsz} -> recycle bin)")
                                SFX.trash()
                            else:
                                # Iter 401: include total bytes so the
                                # user sees how much would be sent to
                                # recycle bin if they confirm with
                                # Shift+- (force-delete is destructive
                                # — the size context is worth knowing).
                                try:
                                    _vfiles = mode.target_files.get(
                                        victim["name"], [])
                                    _vbytes = cluster_total_bytes(_vfiles)
                                    _sz = (f", {_format_bytes(_vbytes)}"
                                           if _vbytes is not None
                                           else "")
                                except Exception:
                                    _sz = ""
                                _set_undo_toast(
                                    f"'{victim['name']}' has {n_files} "
                                    f"file(s){_sz} - Shift+- to "
                                    f"force-delete")
                                SFX.click()
                        else:
                            # Iter 383: cluster-color burst at the
                            # victim's center to mirror Iter 382
                            # creation FX. Empty-delete uses the
                            # cluster's own color (vs red for the
                            # force-delete path above).
                            try:
                                _r = victim["rect"]
                                self.particles.burst(
                                    ((_r[0] + _r[2]) // 2,
                                     (_r[1] + _r[3]) // 2),
                                    victim["color"],
                                    n=30, speed=6)
                            except Exception:
                                pass
                            _USER_CLUSTERS.remove(victim)
                            mode.target_files.pop(victim["name"], None)
                            mode.target_counts.pop(victim["name"], None)
                            _persist_user_clusters()
                            _set_undo_toast(
                                f"removed {victim['name']}")
                            SFX.click()
                else:
                    _set_undo_toast(
                        "cluster-delete: switch to FILES mode first")
                    SFX.click()
            elif k in (ord('+'), ord('=')):
                # Iter 301: arm CLUSTER-DRAW mode. Next pinch in
                # empty space (no source card / no zone hit) starts
                # the rectangle pen; release commits to _USER_CLUSTERS
                # + persists in _PREFS. ESC cancels arm/draw.
                if isinstance(mode, FilesMode):
                    # Iter 447: a mid-draw + press should CANCEL the
                    # in-flight rect, not silently toggle armed off
                    # while letting the release still commit the
                    # already-drawn rectangle. Three-state machine:
                    # drawing → cancel, armed → disarm, idle → arm.
                    if _CLUSTER_DRAW["drawing"]:
                        _CLUSTER_DRAW["drawing"] = False
                        _CLUSTER_DRAW["armed"] = False
                        _CLUSTER_DRAW["start"] = None
                        _CLUSTER_DRAW["end"] = None
                        _CLUSTER_DRAW["drawing_hand"] = None
                        _set_undo_toast("cluster-draw cancelled")
                    else:
                        _CLUSTER_DRAW["armed"] = not _CLUSTER_DRAW["armed"]
                        if _CLUSTER_DRAW["armed"]:
                            _set_undo_toast(
                                "cluster-draw armed - pinch + drag in empty space")
                        else:
                            _set_undo_toast("cluster-draw off")
                    SFX.click()
                else:
                    _set_undo_toast(
                        "cluster-draw: switch to FILES mode first")
                    SFX.click()
            elif k == ord('*'):
                # Iter 273: PIN / UNPIN hovered source file. Pinned
                # files float to the top regardless of sort mode.
                # Persisted via _PREFS so the set survives restarts.
                # Parity w/ web Iter 272.
                if isinstance(mode, FilesMode):
                    hit_path, hit_origin = mode._pointer_or_fallback(
                        hands, source_only=True)
                    if hit_path is None:
                        _set_undo_toast("pin: source is empty")
                        SFX.click()
                    else:
                        n = hit_path.name
                        # Iter 463: also append the file's size to the
                        # pin/unpin toast so user sees what they just
                        # pinned with weight context — helps recall
                        # ("oh that 4 MB log") and extends the byte-
                        # context arc to the pin toast layer. Quiet
                        # skip on stat failure. Parity w/ web.
                        try:
                            _psz = f"  ({file_size_str(hit_path)})"
                        except Exception:
                            _psz = ""
                        if n in mode.pinned:
                            mode.pinned.discard(n)
                            # Iter 391: include the new total in the
                            # pin/unpin toast so a user batch-pinning
                            # sees the count climb without scanning the
                            # source header pin chip.
                            _tot = len(mode.pinned)
                            _set_undo_toast(
                                f"unpinned '{n}'{_psz} ({_tot} total)"
                                if _tot
                                else f"unpinned '{n}'{_psz}")
                        else:
                            mode.pinned.add(n)
                            _tot = len(mode.pinned)
                            _set_undo_toast(
                                f"pinned '{n}'{_psz} "
                                f"to top ({_tot} total)")
                        _PREFS["pinned"] = sorted(mode.pinned)
                        prefs_save(_PREFS)
                        # Re-sort so the pin takes visible effect now.
                        mode._sort_files(mode.source_files)
                        SFX.click()
                else:
                    _set_undo_toast("pin: switch to FILES mode first")
                    SFX.click()
            elif k in (ord('y'), ord('Y')):
                # Iter 200: FILE LOCK — toggle lock on the source file
                # under any fingertip. Locked files refuse a fresh grab,
                # which surfaces a 'locked - press Y to unlock' toast so
                # an accidental pinch over a sensitive row can't dispatch.
                # Iter 228: keyboard fallback so Y works without hand
                # tracking. Parity w/ web Iter 226.
                if isinstance(mode, FilesMode):
                    hit_path, hit_origin = mode._pointer_or_fallback(
                        hands, source_only=True)
                    if hit_path is None:
                        _set_undo_toast("lock: source is empty")
                        SFX.click()
                    else:
                        # Iter 217: update the persistent override sets
                        # instead of just mutating self.locked. The Y
                        # toggle flips effective state and remembers the
                        # user's choice across sessions.
                        name = hit_path.name
                        ext = hit_path.suffix.lower()
                        is_sensitive = ext in SENSITIVE_EXTENSIONS
                        was_locked = hit_path in mode.locked
                        # Iter 464: append file size to the lock/unlock
                        # toast so user sees what they just protected
                        # with weight context (parallel to Iter 463 pin
                        # toast). Quiet skip on stat failure. Parity w/ web.
                        try:
                            _lksz = f"  ({file_size_str(hit_path)})"
                        except Exception:
                            _lksz = ""
                        if was_locked:
                            # Goal: unlock. Drop from manually_locked; if
                            # the heuristic would re-lock, add to
                            # manually_unlocked to override.
                            mode.manually_locked.discard(name)
                            if is_sensitive:
                                mode.manually_unlocked.add(name)
                            mode.locked.discard(hit_path)
                            # Iter 392: include current locked-total
                            # so batch-locking surfaces the running
                            # count (parity w/ Iter 391 pin pattern).
                            _tot = len(mode.locked)
                            _set_undo_toast(
                                f"unlocked '{name}'{_lksz} ({_tot} total)"
                                if _tot
                                else f"unlocked '{name}'{_lksz}")
                        else:
                            # Goal: lock. Drop from manually_unlocked; if
                            # the heuristic wouldn't auto-lock, add to
                            # manually_locked to remember.
                            mode.manually_unlocked.discard(name)
                            if not is_sensitive:
                                mode.manually_locked.add(name)
                            mode.locked.add(hit_path)
                            _tot = len(mode.locked)
                            _set_undo_toast(
                                f"locked '{name}'{_lksz} ({_tot} total)")
                        # Persist the override sets so the next launch
                        # honours this Y press.
                        _PREFS["manually_locked"] = sorted(
                            mode.manually_locked)
                        _PREFS["manually_unlocked"] = sorted(
                            mode.manually_unlocked)
                        prefs_save(_PREFS)
                        SFX.click()
            elif k in (ord('q'), ord('Q')):
                # Iter 188: arm LASSO multi-tag. Pinch-down starts the
                # polygon, fingertip writes points, pinch-up commits.
                if isinstance(mode, FilesMode):
                    # Iter 446: guard against arming lasso when source
                    # has no visible rows — would let user draw a
                    # polygon over emptiness and commit zero captures
                    # (Iter 420's "no rows captured" toast covers the
                    # post-draw case but this skips the wasted draw).
                    if not mode.visible_source_files():
                        _set_undo_toast(
                            "lasso: no source rows to capture")
                        SFX.click()
                    else:
                        mode.arm_lasso()
                        _set_undo_toast(
                            "lasso: pinch to draw, release to commit")
                        SFX.click()
                else:
                    _set_undo_toast("lasso: switch to FILES mode first")
                    SFX.click()
            elif k == ord('t'):
                # Iter 185: tag/untag the source file under any fingertip.
                # Only source rows are tag-eligible (the dispatch batch
                # assumes a single source cluster).
                # Iter 228: when no pointer hovers, fall back to the
                # first UNTAGGED visible source row so repeated T
                # presses tag sequentially. Parity w/ web Iter 226.
                if isinstance(mode, FilesMode):
                    hit_path, hit_origin = mode._pointer_or_fallback(
                        hands, source_only=True, prefer_untagged=True)
                    if hit_path is None or hit_origin != "source":
                        _set_undo_toast(
                            "tag: source is empty (Shift+T = all)")
                        SFX.click()
                    else:
                        # Iter 465: also append file size to the
                        # single-toggle tag toast so the trio of
                        # tag/lock/pin reads consistently (pin 463,
                        # lock 464). Quiet skip on stat failure.
                        try:
                            _tgsz = f"  ({file_size_str(hit_path)})"
                        except Exception:
                            _tgsz = ""
                        if hit_path in mode.tagged:
                            mode.tagged.discard(hit_path)
                            verb = "untagged"
                        else:
                            mode.tagged.add(hit_path)
                            verb = "tagged"
                        _set_undo_toast(
                            f"{verb} '{hit_path.name}'{_tgsz} "
                            f"(total {len(mode.tagged)})")
                        SFX.click()
                else:
                    # Iter 439: helpful guard in non-FILES (matches
                    # the existing V/lasso/pin/lock guards instead of
                    # silently no-op'ing on a tag press in ORBIT/etc).
                    _set_undo_toast("tag: switch to FILES mode first")
                    SFX.click()
            elif k == ord('T'):
                # Iter 185: Shift+T tags every currently visible source file
                # (honors the F filter). If they're all already tagged, the
                # press clears the visible tags instead — toggles in bulk.
                if isinstance(mode, FilesMode):
                    visible = mode.visible_source_files()
                    if not visible:
                        _set_undo_toast("tag-all: source is empty")
                        SFX.click()
                    else:
                        all_tagged = all(p in mode.tagged for p in visible)
                        if all_tagged:
                            for p in visible:
                                mode.tagged.discard(p)
                            _set_undo_toast(
                                f"tags cleared from visible ({len(visible)})")
                        else:
                            # Iter 422: track newly-tagged in the
                            # Shift+T pass so the toast can report
                            # bytes of files just added (parity w/
                            # lasso commit Iter 421).
                            newly = []
                            for p in visible:
                                if p not in mode.tagged:
                                    newly.append(p)
                                mode.tagged.add(p)
                            try:
                                _tb = sum(p.stat().st_size
                                          for p in newly if p.exists())
                            except Exception:
                                _tb = 0
                            _tbs = (f", {_format_bytes(_tb)}"
                                    if _tb > 0 else "")
                            _set_undo_toast(
                                f"tagged {len(visible)} visible{_tbs} "
                                f"(total {len(mode.tagged)})")
                        SFX.click()
                else:
                    # Iter 439: matching guard for Shift+T in non-FILES.
                    _set_undo_toast("tag-all: switch to FILES mode first")
                    SFX.click()
            elif k in (ord('a'), ord('A')):
                # Iter 183: AUTO-SORT. One keystroke flows every source file
                # to its highest-affinity target (suggest_target) in a
                # staggered visual cascade. Files with no extension-match
                # affinity stay in source. The whole batch lands as a single
                # entry on the undo stack, so Z reverses the entire sort in
                # one shot. TRIZ 'universality' — one gesture, many ops.
                # Iter 265: Shift+A (uppercase) = DRY RUN. Compute the
                # plan and stash it for the renderer, but do NOT commit.
                # User confirms with plain 'a' (which clears the plan
                # and falls through to the execute path below) or
                # cancels with ESC.
                if k == ord('A') and isinstance(mode, FilesMode):
                    dry_plan = {}
                    dry_locked = 0
                    dry_skipped = 0
                    for src in mode.source_files:
                        if src in mode.locked:
                            dry_locked += 1
                            continue
                        sug = mode.suggest_target(src, "source")
                        if sug is None:
                            dry_skipped += 1
                            continue
                        zname, zcol, _zk, (zx1, zy1, zx2, zy2) = sug
                        dry_plan[src] = (zname, zcol,
                                         (zx1 + zx2) // 2,
                                         (zy1 + zy2) // 2)
                    mode._dry_run_plan = dry_plan
                    mode._dry_run_until = (time.time()
                                           + mode.DRY_RUN_LIFE_SEC)
                    parts = []
                    if dry_locked: parts.append(f"{dry_locked} locked")
                    if dry_skipped:
                        parts.append(f"{dry_skipped} no affinity")
                    tail = " (" + ", ".join(parts) + ")" if parts else ""
                    # Iter 417: include byte total of the planned moves
                    # so users see the size of the imminent commit. Same
                    # pattern as the post-commit toast (Iter 406) and
                    # the rest of the byte-context arc.
                    try:
                        _dry_bytes = sum(
                            p.stat().st_size
                            for p in dry_plan
                            if p.exists())
                    except Exception:
                        _dry_bytes = 0
                    _dry_bsz = (f", {_format_bytes(_dry_bytes)}"
                                if _dry_bytes > 0 else "")
                    _set_undo_toast(
                        f"auto-sort dry-run: {len(dry_plan)} would move"
                        f"{_dry_bsz}{tail}  (a to confirm, ESC to cancel)")
                    SFX.click()
                    continue
                if isinstance(mode, FilesMode):
                    # Plain 'a': clear any pending dry-run plan since we're
                    # about to commit the real thing.
                    mode._dry_run_plan = None
                    mode._dry_run_until = 0.0
                    src_rect = mode.SOURCE_RECT
                    from_xy = ((src_rect[0] + src_rect[2]) // 2,
                               (src_rect[1] + src_rect[3]) // 2)
                    moved = []
                    skipped = 0
                    locked_n = 0
                    # Snapshot so we can mutate source_files via shutil.move.
                    for src in list(mode.source_files):
                        # Iter 202: AUTO-SORT respects FILE LOCKs. The lock
                        # protection is grab-time on manual moves; without
                        # this check the A key would bypass it entirely.
                        if src in mode.locked:
                            locked_n += 1
                            continue
                        sug = mode.suggest_target(src, "source")
                        if sug is None:
                            skipped += 1
                            continue
                        zname, zcol, _zkind, (zx1, zy1, zx2, zy2) = sug
                        dst_dir = FILES_WORKSPACE / zname
                        try:
                            if src.parent.resolve() == dst_dir.resolve():
                                continue
                            dst = mode._unique_dest(src, dst_dir)
                            shutil.move(str(src), str(dst))
                            moved.append((dst, src, zname, zcol,
                                          (zx1 + zx2) // 2, (zy1 + zy2) // 2))
                        except OSError:
                            pass
                    if moved:
                        # Staggered cascade: each successive flight gets a
                        # slightly longer life so the eye reads them as a
                        # wave rather than a simultaneous teleport.
                        for i, (dst, original_src, zname, zcol, cx, cy) in enumerate(moved):
                            life = 0.50 + 0.06 * i
                            push_flight(from_xy, (cx, cy), zcol,
                                        original_src.name, life=life)
                            push_shockwave((cx, cy), zcol, r1=70,
                                           life=0.42, width=2)
                            mode.parts.burst((cx, cy), zcol, n=22, speed=5)
                            push_delta_badge(zname, +1)
                            push_delta_badge("source", -1)
                            stats_bump("move")
                        push_undo([(dst, original_src)
                                   for (dst, original_src, *_r) in moved])
                        push_activity("source", "auto-sort",
                                      [original_src.name
                                       for (_d, original_src, *_r) in moved],
                                      "move")
                        SFX.drop()
                        # Iter 202: surface locked-skip count too so the
                        # user knows nothing dangerous got flung.
                        tail_bits = []
                        if skipped: tail_bits.append(f"{skipped} kept")
                        if locked_n: tail_bits.append(f"{locked_n} locked")
                        tail = ", " + ", ".join(tail_bits) if tail_bits else ""
                        # Iter 406: total bytes auto-sorted — sum dst
                        # sizes (files just landed there). Skipped on
                        # any stat error since auto-sort is high-volume
                        # and a partial number reads worse than none.
                        try:
                            _total_bytes = sum(
                                _dst.stat().st_size
                                for (_dst, *_r) in moved
                                if _dst.exists())
                        except Exception:
                            _total_bytes = 0
                        _byte_suffix = (f" ({_format_bytes(_total_bytes)})"
                                        if _total_bytes > 0 else "")
                        _set_undo_toast(
                            f"auto-sort: {len(moved)} moved{_byte_suffix}{tail}")
                        mode.refresh()
                    else:
                        if skipped or locked_n:
                            parts = []
                            if skipped: parts.append(f"{skipped} kept")
                            if locked_n: parts.append(f"{locked_n} locked")
                            _set_undo_toast(
                                f"auto-sort: no affinity match ({', '.join(parts)})")
                        else:
                            _set_undo_toast("auto-sort: source already empty")
                        SFX.click()
                else:
                    _set_undo_toast("auto-sort: switch to FILES mode first")
            elif k == ord('['):
                # Iter 156: tag the toast with '(min)' when the clamp held so
                # the user knows further presses won't darken further.
                before = self.cam_brightness
                self.cam_brightness = max(0.05, self.cam_brightness - 0.10)
                # Iter 443: skip the prefs_save when the value didn't
                # actually move (clamp held at 0.05 floor); a held key
                # at min was thrashing the prefs file with identical
                # writes every keyrepeat.
                if self.cam_brightness != before:
                    _PREFS["cam_brightness"] = self.cam_brightness
                    prefs_save(_PREFS)
                pct = int(self.cam_brightness * 100)
                tag = "  (min)" if self.cam_brightness == 0.05 and before == 0.05 else ""
                _set_undo_toast(f"cam: {pct}%{tag}")
                SFX.click()
            elif k == ord(']'):
                before = self.cam_brightness
                self.cam_brightness = min(1.00, self.cam_brightness + 0.10)
                # Iter 443: same skip-when-clamped guard as '[' above.
                if self.cam_brightness != before:
                    _PREFS["cam_brightness"] = self.cam_brightness
                    prefs_save(_PREFS)
                pct = int(self.cam_brightness * 100)
                tag = "  (max)" if self.cam_brightness == 1.00 and before == 1.00 else ""
                _set_undo_toast(f"cam: {pct}%{tag}")
                SFX.click()
            elif k in (ord('d'), ord('D')):
                # Iter 107: toggle the bottom hand-debug strip. ON for new
                # users (gesture learning), OFF for clean screenshots.
                self.show_hand_debug = not self.show_hand_debug
                _PREFS["show_hand_debug"] = self.show_hand_debug
                prefs_save(_PREFS)
                _set_undo_toast(
                    "hand debug: on" if self.show_hand_debug else "hand debug: off")
                SFX.click()
            elif k in (ord('g'), ord('G')):
                # Iter 168: toggle holographic floor grid (Orbit). Signature
                # visual but some users want a cleaner scene. Parity w/ web.
                global _SHOW_FLOOR
                _SHOW_FLOOR = not _SHOW_FLOOR
                _PREFS["show_floor"] = _SHOW_FLOOR
                prefs_save(_PREFS)
                _set_undo_toast(
                    "grid floor: on" if _SHOW_FLOOR else "grid floor: off")
                SFX.click()
        self.cap.release()
        cv2.destroyAllWindows()
        # Iter 208: stop the LAN share server (if running) so the
        # background thread doesn't keep the port reserved after the
        # process exits.
        try:
            _LAN_SHARE.stop()
        except Exception:
            pass


def list_cameras(max_index=6):
    """Probe camera indexes 0..max_index-1 using DSHOW and report which open."""
    print("Probing camera indexes (DirectShow) ...")
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        ok = cap.isOpened()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if ok else 0
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if ok else 0
        cap.release()
        if ok:
            found.append(i)
            print(f"  [{i}] OPEN  default {w}x{h}")
        else:
            print(f"  [{i}] -")
    if not found:
        print("No cameras found.")
    return found


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Air Control - gesture UI on MediaPipe Hands")
    ap.add_argument("--cam", type=int, default=CAM_INDEX,
                    help="Camera index (try 0, 1, 2 ... default 0)")
    ap.add_argument("--list-cams", action="store_true",
                    help="Probe camera indexes 0..5 and exit")
    ap.add_argument("--fast", action="store_true",
                    help="Lighter MediaPipe hand model (complexity=0) for higher FPS")
    args = ap.parse_args()
    if args.list_cams:
        list_cameras()
        sys.exit(0)
    App(cam_index=args.cam, fast=args.fast).run()
