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
from collections import deque
from pathlib import Path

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


# ============================================================
# Drawing / math helpers
# ============================================================
def clamp(x, lo, hi): return max(lo, min(hi, x))
def dist(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])


def rounded_rect(img, p1, p2, color, radius=14, thickness=-1):
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    if x2 <= x1 or y2 <= y1: return
    radius = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for cx, cy in ((x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                       (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)):
            cv2.circle(img, (cx, cy), radius, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, cv2.LINE_AA)


def panel(img, p1, p2, alpha=0.78, color=None, radius=14):
    color = color or C["panel"]
    overlay = img.copy()
    rounded_rect(overlay, p1, p2, color, radius=radius, thickness=-1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    rounded_rect(img, p1, p2, C["panelHi"], radius=radius, thickness=1)


def text(img, s, pos, scale=0.55, color=None, thick=1, shadow=True):
    color = color or C["fg"]
    if shadow:
        cv2.putText(img, s, (pos[0] + 1, pos[1] + 2), FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, pos, FONT, scale, color, thick, cv2.LINE_AA)


def text_center(img, s, center, scale=0.55, color=None, thick=1, shadow=True):
    (tw, th), _ = cv2.getTextSize(s, FONT, scale, thick)
    text(img, s, (int(center[0] - tw / 2), int(center[1] + th / 2)), scale, color, thick, shadow)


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
    __slots__ = ("label", "landmarks", "tip", "thumb", "middle", "palm", "pinch_d", "fingers")

    def __init__(self, lms, label, w, h, smoother):
        self.label = label
        raw = [(lm.x * w, lm.y * h) for lm in lms]
        sm = smoother.apply(label, raw)
        self.landmarks = [(int(p[0]), int(p[1])) for p in sm]
        self.tip = self.landmarks[8]
        self.thumb = self.landmarks[4]
        self.middle = self.landmarks[12]
        self.palm = self.landmarks[0]
        self.pinch_d = dist(self.thumb, self.tip)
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
    def __init__(self):
        self.hands = mp_hands.Hands(
            model_complexity=1,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.55,
        )
        self.smoother = Smoother(alpha=0.55)

    def process(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self.hands.process(rgb)
        h, wd = bgr.shape[:2]
        infos = {"Left": None, "Right": None}
        seen = set()
        if res.multi_hand_landmarks and res.multi_handedness:
            for hand_lms, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
                lab = handed.classification[0].label
                # Frame is mirrored, so flip MediaPipe's label.
                lab = "Left" if lab == "Right" else "Right"
                infos[lab] = HandInfo(hand_lms.landmark, lab, wd, h, self.smoother)
                seen.add(lab)
        for lab in ("Left", "Right"):
            if lab not in seen:
                self.smoother.forget(lab)
        return infos


# ============================================================
# Pinch state with hysteresis
# ============================================================
class PinchState:
    def __init__(self, on=38, off=58):
        self.on, self.off = on, off
        self.active = {"Left": False, "Right": False}

    def update(self, hand):
        if hand is None:
            return False
        was = self.active[hand.label]
        if was and hand.pinch_d > self.off:
            self.active[hand.label] = False
        elif not was and hand.pinch_d < self.on:
            self.active[hand.label] = True
        return self.active[hand.label]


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

    def burst(self, pos, color, n=24, speed=6, life=0.7):
        for _ in range(n):
            a = random.random() * math.tau
            s = speed * (0.4 + random.random())
            self.parts.append({
                "x": pos[0], "y": pos[1],
                "vx": math.cos(a) * s, "vy": math.sin(a) * s - 1.2,
                "life": life, "age": 0.0, "color": color, "r": random.randint(2, 4),
            })

    def trail(self, pos, color, n=1):
        for _ in range(n):
            self.parts.append({
                "x": pos[0] + random.randint(-3, 3), "y": pos[1] + random.randint(-3, 3),
                "vx": random.uniform(-0.5, 0.5), "vy": random.uniform(-0.8, 0.2),
                "life": 0.35, "age": 0.0, "color": color, "r": random.randint(2, 3),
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


class FilesMode:
    NAME = "FILES"

    def __init__(self, particles):
        self.parts = particles
        self.grabbed = None
        self.drag_pos = None
        self.last_pinch = False
        self.success_flash = []
        self.refresh()

    def refresh(self):
        self.files = sorted([p for p in SOURCE_DIR.iterdir() if p.is_file()])
        self.target_counts = {name: len(list((WORKSPACE / name).iterdir())) for name, _ in TARGETS_DEF}

    def _card_rects(self):
        x1, x2 = 30, 320
        y1 = 95
        gap, row = 8, 64
        return [(p, (x1, y1 + i * (row + gap), x2, y1 + i * (row + gap) + row))
                for i, p in enumerate(self.files)]

    def _target_rects(self):
        x1, x2 = W - 330, W - 30
        y0, row, gap = 95, 130, 16
        return [(name, col, (x1, y0 + i * (row + gap), x2, y0 + i * (row + gap) + row))
                for i, (name, col) in enumerate(TARGETS_DEF)]

    def update(self, hands, pinch_state):
        rh = hands["Right"]
        pinch = pinch_state.update(rh)
        pinch_pos = None
        if rh is not None:
            pinch_pos = ((rh.tip[0] + rh.thumb[0]) // 2, (rh.tip[1] + rh.thumb[1]) // 2)

        if pinch and self.grabbed is None and pinch_pos is not None and not self.last_pinch:
            for p, (x1, y1, x2, y2) in self._card_rects():
                if x1 <= pinch_pos[0] <= x2 and y1 <= pinch_pos[1] <= y2:
                    self.grabbed = p
                    self.drag_pos = pinch_pos
                    break
        elif pinch and self.grabbed is not None and pinch_pos is not None:
            self.drag_pos = pinch_pos
            self.parts.trail(pinch_pos, C["accent"], n=1)
        elif not pinch and self.grabbed is not None:
            drop = self.drag_pos
            for i, (name, col, (x1, y1, x2, y2)) in enumerate(self._target_rects()):
                if drop and x1 <= drop[0] <= x2 and y1 <= drop[1] <= y2:
                    try:
                        shutil.copy2(self.grabbed, WORKSPACE / name / self.grabbed.name)
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        self.parts.burst((cx, cy), col, n=40, speed=7)
                        self.success_flash.append((i, time.time()))
                        self.refresh()
                    except OSError:
                        pass
                    break
            self.grabbed = None
            self.drag_pos = None
        self.last_pinch = pinch
        return pinch_pos

    def draw(self, img, hands, pinch_pos):
        panel(img, (20, 80), (330, H - 30), alpha=0.78)
        text(img, "SOURCE  /  air_workspace/source", (32, 105), 0.5, C["muted"])
        for p, (x1, y1, x2, y2) in self._card_rects():
            is_drag = (self.grabbed == p)
            col = C["panelHi"] if is_drag else (50, 46, 64)
            rounded_rect(img, (x1, y1), (x2, y2), col, radius=10, thickness=-1)
            ec = EXT_COLORS.get(p.suffix.lower(), (180, 180, 180))
            rounded_rect(img, (x1 + 10, y1 + 12), (x1 + 50, y2 - 12), ec, radius=6, thickness=-1)
            text(img, (p.suffix[1:] or "?").upper(), (x1 + 16, y1 + 40), 0.45, (20, 20, 20), 2, shadow=False)
            text(img, p.name, (x1 + 62, y1 + 28), 0.52, C["fg"])
            text(img, file_size_str(p), (x1 + 62, y1 + 48), 0.42, C["muted"])

        for i, (name, col, (x1, y1, x2, y2)) in enumerate(self._target_rects()):
            hover = self.drag_pos and x1 <= self.drag_pos[0] <= x2 and y1 <= self.drag_pos[1] <= y2
            bg = C["panelHi"] if hover else (50, 46, 64)
            rounded_rect(img, (x1, y1), (x2, y2), bg, radius=14, thickness=-1)
            rounded_rect(img, (x1, y1), (x2, y2), col, radius=14, thickness=3 if hover else 2)
            text(img, name.upper(), (x1 + 18, y1 + 38), 0.85, col, 2)
            n = self.target_counts.get(name, 0)
            text(img, f"{n} files", (x1 + 18, y1 + 66), 0.55, C["muted"])
            now = time.time()
            for fi, ts in self.success_flash:
                if fi == i and now - ts < 0.6:
                    a = 1 - (now - ts) / 0.6
                    overlay = img.copy()
                    rounded_rect(overlay, (x1, y1), (x2, y2), col, radius=14, thickness=-1)
                    cv2.addWeighted(overlay, 0.35 * a, img, 1 - 0.35 * a, 0, img)
            text(img, "DROP HERE" if hover else "drop zone", (x1 + 18, y2 - 18), 0.5, C["muted"])
        self.success_flash = [(i, t) for (i, t) in self.success_flash if time.time() - t < 0.7]

        if self.grabbed is not None and self.drag_pos is not None:
            x, y = self.drag_pos
            rounded_rect(img, (x - 100, y - 30), (x + 100, y + 30), C["panelHi"], radius=12, thickness=-1)
            rounded_rect(img, (x - 100, y - 30), (x + 100, y + 30), C["accent"], radius=12, thickness=2)
            text(img, self.grabbed.name, (x - 95, y + 5), 0.52, C["fg"])

        text(img, "Pinch on a file (right hand). Drop on a colored folder to COPY it on disk.",
             (350, H - 50), 0.5, C["muted"])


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
            elif kind == "add":
                self.nodes.append([active_pointer[0], active_pointer[1], self.next_id])
                self.next_id += 1
                self.parts.burst(active_pointer, C["node"], n=18, speed=5)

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
            self.nodes.clear(); self.edges.clear(); self.next_id = 0
            self.src = self.dst = None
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

        text(img, "Point: hover ALG / node / empty space (dwell)  |  Pinch: drag, drop on node = toggle edge, drop in empty = move  |  Double-dwell CLEAR to wipe",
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
        self.color = C["accent"]
        self.thickness = 6
        self.palette = [C["accent"], C["good"], C["bad"], (255, 255, 255), C["accent2"], (250, 200, 90)]
        self._last_palm = False
        self._last_fist = False

    def update(self, hands, pinch_state):
        rh = hands["Right"]
        if rh is None:
            self.current = None
            self._last_palm = False
            self._last_fist = False
            return None
        if rh.is_palm:
            if not self._last_palm:
                self.canvas[:] = 0
                self.strokes.clear()
                self.current = None
            self._last_palm = True
            return rh.tip
        self._last_palm = False
        if rh.is_fist:
            if not self._last_fist and self.strokes:
                self.strokes.pop()
                self._rebuild()
            self._last_fist = True
            self.current = None
            return rh.tip
        self._last_fist = False
        if rh.fingers[1] and rh.fingers[2] and not rh.fingers[3] and not rh.fingers[4]:
            self.current = None
            return rh.tip
        if rh.fingers[1] and not rh.fingers[2]:
            if rh.tip[1] < 90:
                for i, col in enumerate(self.palette):
                    cx = 360 + i * 60; cy = 50; r = 22
                    if dist((cx, cy), rh.tip) < r:
                        self.color = col
                        self.current = None
                        return rh.tip
            p = rh.tip
            if self.current is None:
                self.current = [(p, self.color, self.thickness)]
                self.strokes.append(self.current)
            else:
                last = self.current[-1][0]
                if dist(last, p) > 2:
                    cv2.line(self.canvas, last, p, self.color, self.thickness, cv2.LINE_AA)
                    self.current.append((p, self.color, self.thickness))
            self.parts.trail(p, self.color, n=1)
            return rh.tip
        self.current = None
        return rh.tip

    def _rebuild(self):
        self.canvas[:] = 0
        for stroke in self.strokes:
            for i in range(1, len(stroke)):
                cv2.line(self.canvas, stroke[i - 1][0], stroke[i][0], stroke[i][1], stroke[i][2], cv2.LINE_AA)

    def draw(self, img, hands, pinch_pos):
        mask = self.canvas.any(axis=2)
        img[mask] = self.canvas[mask]
        for i, col in enumerate(self.palette):
            cx = 360 + i * 60; cy = 50; r = 22
            cv2.circle(img, (cx, cy), r, col, -1, cv2.LINE_AA)
            if col == self.color:
                cv2.circle(img, (cx, cy), r + 4, C["fg"], 2, cv2.LINE_AA)
        text(img, "PAINT - index draws, two fingers hover, fist undo, palm clear; hover top palette to change color",
             (350, H - 50), 0.45, C["muted"])


# ============================================================
# Orbit mode (3D file network you can spin/zoom with your palms)
# ============================================================
class OrbitMode:
    NAME = "ORBIT"

    def __init__(self, particles):
        self.parts = particles
        self.yaw = 0.4
        self.pitch = 0.2
        self.zoom = 1.0
        self.focal = 700.0
        self.prev_palm = None
        self.prev_two_dist = None
        self.idle_spin = True
        self.last_fist = False
        self.last_pinch = False
        self.dragging = None
        self.drag_start_node = None
        self.drag_start_screen = None
        self.hover_node = None
        self.nodes = []
        self.edges = []
        self.refresh()

    def refresh(self):
        files = []
        for p in sorted(SOURCE_DIR.iterdir()):
            if p.is_file():
                files.append((p, "source"))
        for name, _ in TARGETS_DEF:
            for p in sorted((WORKSPACE / name).iterdir()):
                if p.is_file():
                    files.append((p, name))

        rng = random.Random(11)
        ext_groups = {}
        for p, folder in files:
            ext = p.suffix.lower() or ".?"
            ext_groups.setdefault(ext, []).append((p, folder))

        self.nodes = []
        cluster_keys = list(ext_groups.keys())
        for ci, ext in enumerate(cluster_keys):
            group = ext_groups[ext]
            theta = ci * (math.tau / max(1, len(cluster_keys)))
            phi = math.pi / 3 + rng.random() * (math.pi / 3)
            cx = 230 * math.sin(phi) * math.cos(theta)
            cy = 230 * math.sin(phi) * math.sin(theta) - 30
            cz = 230 * math.cos(phi)
            base = EXT_COLORS.get(ext, (180, 180, 180))
            for j, (p, folder) in enumerate(group):
                a = j * (math.tau / max(1, len(group)))
                r = 38 + rng.uniform(-12, 12)
                nx = cx + r * math.cos(a) + rng.uniform(-10, 10)
                ny = cy + rng.uniform(-22, 22)
                nz = cz + r * math.sin(a) + rng.uniform(-10, 10)
                if folder == "source":
                    col = base
                else:
                    fcol = dict(TARGETS_DEF)[folder]
                    col = tuple((b + f) // 2 for b, f in zip(base, fcol))
                self.nodes.append({"path": p, "folder": folder, "pos": [nx, ny, nz],
                                   "color": col, "ext": ext})

        self.edges = []
        by_ext = {}
        for i, n in enumerate(self.nodes):
            by_ext.setdefault(n["ext"], []).append(i)
        for ext, idxs in by_ext.items():
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    self.edges.append((idxs[i], idxs[j], (130, 130, 160), 1))

        source_map = {n["path"].name: i for i, n in enumerate(self.nodes) if n["folder"] == "source"}
        for i, n in enumerate(self.nodes):
            if n["folder"] != "source" and n["path"].name in source_map:
                s = source_map[n["path"].name]
                fcol = dict(TARGETS_DEF)[n["folder"]]
                self.edges.append((s, i, fcol, 2))

    def reset_view(self):
        self.yaw = 0.4
        self.pitch = 0.2
        self.zoom = 1.0
        self.idle_spin = True

    def _project(self, p):
        x, y, z = p
        cy_, sy_ = math.cos(self.yaw), math.sin(self.yaw)
        x1 = x * cy_ + z * sy_
        z1 = -x * sy_ + z * cy_
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        y2 = y * cp - z1 * sp
        z2 = y * sp + z1 * cp
        D = self.focal * 1.8
        denom = z2 + D
        if denom < 60:
            denom = 60
        s = self.focal / denom * self.zoom
        return (int(W // 2 + x1 * s), int(H // 2 + y2 * s), z2, s)

    def _hit_node(self, p, radius=28):
        if p is None or not self.nodes:
            return -1
        best, best_d = -1, radius
        for i, n in enumerate(self.nodes):
            sx, sy, _, scale = self._project(n["pos"])
            d = math.hypot(sx - p[0], sy - p[1])
            r = max(8, int(16 * scale))
            if d < max(best_d, r + 6):
                best_d = d
                best = i
        return best

    def update(self, hands, pinch_state):
        rh, lh = hands["Right"], hands["Left"]
        pinch = pinch_state.update(rh)

        if rh is not None and rh.is_point and not pinch:
            self.hover_node = self._hit_node(rh.tip)
        else:
            self.hover_node = None

        # Pinch drag a node in 3D (screen-aligned plane through node)
        mid = None
        if rh is not None:
            mid = ((rh.tip[0] + rh.thumb[0]) // 2, (rh.tip[1] + rh.thumb[1]) // 2)
        if pinch and not self.last_pinch and mid is not None:
            j = self._hit_node(mid)
            if j >= 0:
                self.dragging = j
                self.drag_start_node = list(self.nodes[j]["pos"])
                self.drag_start_screen = mid
        elif pinch and self.dragging is not None and mid is not None:
            _, _, _, scale = self._project(self.drag_start_node)
            scale = max(0.05, scale)
            dxs = (mid[0] - self.drag_start_screen[0]) / scale
            dys = (mid[1] - self.drag_start_screen[1]) / scale
            cy_, sy_ = math.cos(self.yaw), math.sin(self.yaw)
            cp = math.cos(self.pitch)
            wdx = cy_ * dxs
            wdz = sy_ * dxs
            wdy = dys / max(0.25, cp)
            self.nodes[self.dragging]["pos"][0] = self.drag_start_node[0] + wdx
            self.nodes[self.dragging]["pos"][1] = self.drag_start_node[1] + wdy
            self.nodes[self.dragging]["pos"][2] = self.drag_start_node[2] + wdz
            self.parts.trail(mid, self.nodes[self.dragging]["color"], n=1)
        elif not pinch and self.dragging is not None:
            self.dragging = None
            self.drag_start_node = None
            self.drag_start_screen = None
        self.last_pinch = pinch

        # Camera controls only when not dragging a node
        if self.dragging is None:
            both = rh is not None and lh is not None and rh.is_palm and lh.is_palm
            if both:
                d = dist(rh.palm, lh.palm)
                if self.prev_two_dist is not None and self.prev_two_dist > 30:
                    self.zoom = clamp(self.zoom * (d / self.prev_two_dist), 0.3, 4.0)
                self.prev_two_dist = d
                self.prev_palm = None
                self.idle_spin = False
            else:
                self.prev_two_dist = None
                if rh is not None and rh.is_palm:
                    if self.prev_palm is not None:
                        dx = rh.palm[0] - self.prev_palm[0]
                        dy = rh.palm[1] - self.prev_palm[1]
                        self.yaw += dx * 0.008
                        self.pitch = clamp(self.pitch + dy * 0.005, -1.3, 1.3)
                    self.prev_palm = rh.palm
                    self.idle_spin = False
                else:
                    self.prev_palm = None
                    if self.idle_spin:
                        self.yaw += 0.0025

            if rh is not None and rh.is_fist:
                if not self.last_fist:
                    self.reset_view()
                    self.parts.burst((W // 2, H // 2), C["accent"], n=30, speed=6)
                self.last_fist = True
            else:
                self.last_fist = False
        return None

    def draw(self, img, hands, pinch_pos):
        if not self.nodes:
            text(img, "(no files in workspace - drop some via FILES mode)", (W // 2 - 220, H // 2), 0.6, C["muted"])
            return
        proj = [self._project(n["pos"]) for n in self.nodes]

        edges_sorted = sorted(self.edges, key=lambda e: -(proj[e[0]][2] + proj[e[1]][2]))
        for a, b, col, base_thick in edges_sorted:
            p1, p2 = proj[a], proj[b]
            scale_avg = max(0.1, (p1[3] + p2[3]) / 2)
            thick = max(1, int(base_thick * scale_avg))
            cv2.line(img, (p1[0], p1[1]), (p2[0], p2[1]), col, thick, cv2.LINE_AA)

        order = sorted(range(len(self.nodes)), key=lambda i: -proj[i][2])
        for i in order:
            sx, sy, _, scale = proj[i]
            n = self.nodes[i]
            r = max(7, int(16 * scale))
            color = n["color"]
            highlight = 1
            if self.dragging == i:
                color = C["accent"]; highlight = 3
            elif self.hover_node == i:
                color = C["good"]; highlight = 3
            glow_circle(img, (sx, sy), r, color, glow=highlight)
            ext_lbl = n["ext"].lstrip(".").upper()[:3] or "?"
            text_center(img, ext_lbl, (sx, sy), 0.42, (20, 20, 20), 2)

        if self.hover_node is not None and 0 <= self.hover_node < len(self.nodes):
            n = self.nodes[self.hover_node]
            sx, sy, _, _ = proj[self.hover_node]
            label = f"{n['path'].name}  -  {n['folder']}"
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
            rx1 = sx + 18
            ry1 = sy - th - 14
            rx2 = rx1 + tw + 18
            ry2 = sy + 6
            if rx2 > W - 10:
                rx1 = sx - tw - 32
                rx2 = rx1 + tw + 18
            rounded_rect(img, (rx1, ry1), (rx2, ry2), C["panel"], radius=8, thickness=-1)
            rounded_rect(img, (rx1, ry1), (rx2, ry2), C["good"], radius=8, thickness=1)
            text(img, label, (rx1 + 8, sy - 6), 0.55, C["fg"])

        # Legend
        x0, y0 = 30, 100
        panel(img, (20, 90), (250, 250), alpha=0.7)
        text(img, "LEGEND", (x0, y0 + 5), 0.5, C["muted"])
        y = y0 + 28
        text(img, "thin gray = same extension", (x0, y), 0.42, C["fg"]); y += 22
        text(img, "colored thick = source -> copy", (x0, y), 0.42, C["fg"]); y += 22
        for name, col in TARGETS_DEF:
            cv2.circle(img, (x0 + 10, y - 4), 6, col, -1, cv2.LINE_AA)
            text(img, f"-> {name}", (x0 + 24, y), 0.42, C["fg"]); y += 20

        text(img, f"yaw {math.degrees(self.yaw):+5.0f} deg   pitch {math.degrees(self.pitch):+5.0f} deg   zoom {self.zoom:.2f}x   {len(self.nodes)} files / {len(self.edges)} links",
             (260, 105), 0.5, C["muted"])
        text(img, "Right palm: rotate  |  Both palms: spread/squeeze to zoom  |  Right fist: reset view  |  Pinch node: 3D drag  |  Point at node: name",
             (260, H - 50), 0.45, C["muted"])


# ============================================================
# App
# ============================================================
class App:
    def __init__(self, cam_index=CAM_INDEX):
        ensure_workspace()
        self.cam_index = cam_index
        self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera index %d. Try --cam 1, 2, ..." % cam_index)
        self.tracker = Tracker()
        self.pinch = PinchState()
        self.particles = Particles()
        self.modes = [FilesMode(self.particles), OrbitMode(self.particles), PaintMode(self.particles)]
        self.mode_i = 0
        self._prev_mode_i = -1
        self.tab_dwell = DwellClicker(dwell=0.6, radius=30)
        self.last_t = time.time()
        self.fps = 0.0
        self.tip_trail = {"Left": deque(maxlen=14), "Right": deque(maxlen=14)}

    def _tab_rects(self):
        w, h, gap = 120, 50, 12
        total = len(self.modes) * w + (len(self.modes) - 1) * gap
        x0 = W // 2 - total // 2
        return [(m.NAME, (x0 + i * (w + gap), 20, x0 + i * (w + gap) + w, 70))
                for i, m in enumerate(self.modes)]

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
            self.mode_i = target[1]
        if target and target[0] == "tab" and prog > 0:
            _, (x1, y1, x2, y2) = self._tab_rects()[target[1]]
            return (x1 + 8, y2 - 6, x2 - 8, y2 - 2, prog)
        return None

    def _draw_hud(self, img):
        panel(img, (10, 10), (W - 10, 80), alpha=0.66)
        for i, (name, (x1, y1, x2, y2)) in enumerate(self._tab_rects()):
            sel = (i == self.mode_i)
            rounded_rect(img, (x1, y1), (x2, y2), C["accent"] if sel else C["panel"], radius=12, thickness=-1)
            text(img, name, (x1 + 18, y1 + 32), 0.65, (20, 20, 20) if sel else C["fg"], 2)
        text(img, "AIR CONTROL", (24, 50), 0.85, C["fg"], 2)
        text(img, f"{self.fps:5.1f} FPS  |  ESC quit  |  M next mode  |  R reset",
             (W - 380, 50), 0.5, C["muted"])

    def _draw_hand(self, img, hand):
        if hand is None: return
        lm = hand.landmarks
        for a, b in mp_hands.HAND_CONNECTIONS:
            cv2.line(img, lm[a], lm[b], (90, 110, 140), 1, cv2.LINE_AA)
        for x, y in lm:
            cv2.circle(img, (x, y), 4, (180, 180, 220), -1, cv2.LINE_AA)
        col = C["accent"]
        if hand.label == "Right" and self.pinch.active["Right"]:
            col = C["good"]
        cv2.circle(img, hand.tip, 11, col, 2, cv2.LINE_AA)
        cv2.circle(img, hand.thumb, 7, col, 1, cv2.LINE_AA)
        cv2.line(img, hand.thumb, hand.tip, col, 1, cv2.LINE_AA)
        trail = self.tip_trail[hand.label]
        trail.append(hand.tip)
        for i in range(1, len(trail)):
            a = i / len(trail)
            cc = tuple(int(c * a) for c in C["accent"])
            cv2.line(img, trail[i - 1], trail[i], cc, max(1, int(5 * a)), cv2.LINE_AA)

    def run(self):
        cv2.namedWindow("Air Control", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Air Control", W, H)
        while True:
            ok, frame = self.cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            if frame.shape[1] != W or frame.shape[0] != H:
                frame = cv2.resize(frame, (W, H))
            img = (frame.astype(np.uint16) * 38 // 100).astype(np.uint8)

            hands = self.tracker.process(frame)
            for lab in ("Left", "Right"):
                if hands[lab] is None and self.tip_trail[lab]:
                    self.tip_trail[lab].clear()

            tab_bar = self._update_tabs(hands)

            if self.mode_i != self._prev_mode_i:
                entering = self.modes[self.mode_i]
                if isinstance(entering, OrbitMode):
                    entering.refresh()
                self._prev_mode_i = self.mode_i
            mode = self.modes[self.mode_i]
            pinch_pos = mode.update(hands, self.pinch)
            mode.draw(img, hands, pinch_pos)

            self._draw_hand(img, hands["Left"])
            self._draw_hand(img, hands["Right"])

            now = time.time()
            dt = max(1e-3, min(0.05, now - self.last_t))
            self.particles.update_draw(img, dt)
            self.last_t = now
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

            self._draw_hud(img)
            if tab_bar is not None:
                x1, y1, x2, y2, prog = tab_bar
                cv2.rectangle(img, (x1, y1), (x2, y2), C["panelHi"], -1)
                cv2.rectangle(img, (x1, y1), (int(x1 + (x2 - x1) * prog), y2), C["accent"], -1)

            cv2.imshow("Air Control", img)
            k = cv2.waitKey(1) & 0xFF
            if k == 27:  # ESC
                break
            elif k in (ord('m'), ord('M'), 9):  # m / M / TAB cycle modes (works with Korean IME)
                self.mode_i = (self.mode_i + 1) % len(self.modes)
            elif ord('1') <= k <= ord('9'):
                idx = k - ord('1')
                if idx < len(self.modes):
                    self.mode_i = idx
            elif k in (ord('r'), ord('R')):
                if isinstance(mode, GraphMode):
                    mode.reset_or_wipe()
                elif isinstance(mode, PaintMode):
                    mode.canvas[:] = 0; mode.strokes.clear()
                elif isinstance(mode, OrbitMode):
                    mode.reset_view()
                else:
                    mode.refresh()
        self.cap.release()
        cv2.destroyAllWindows()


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
    args = ap.parse_args()
    if args.list_cams:
        list_cameras()
        sys.exit(0)
    App(cam_index=args.cam).run()
