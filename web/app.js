// air-control / web -- visual demo with mode parity to air_control.py.
// MediaPipe Tasks (browser GPU) for hands + lazy face mesh.
// Three modes (FILES, ORBIT, PAINT), top tabs switched by index-dwell.
// File moves here are VISUAL only -- no disk side effects (browser sandbox).

import {
  HandLandmarker,
  FaceLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.9";

// ============================================================ DOM / canvas
const video    = document.getElementById("cam");
const canvas   = document.getElementById("stage");
const ctx      = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const fpsEl    = document.getElementById("fps");
const undoCountEl = document.getElementById("undo-count");
const mutedBadgeEl = document.getElementById("muted-badge");
const noFaceBadgeEl = document.getElementById("no-face-badge");
const modeHintEl = document.getElementById("mode-hint");
const loading  = document.getElementById("loading");

function refreshMutedBadge() {
  if (!mutedBadgeEl) return;
  mutedBadgeEl.hidden = !(typeof SFX !== "undefined" && SFX.muted);
}

// Iter 111: track the last frame in which face landmarks (or, for
// privacy, any face) were actually found. When a face overlay is on but
// detection has been stale for > 0.6s the HUD shows a 'no face' pill so
// the user knows the overlay is silently no-op'ing.
//
// Iter 123: ALSO track when the face landmarker first attempted a detect.
// Without this the badge flashes at cold boot before MediaPipe has even
// loaded — lastFaceT stays 0 so (now - 0) is always > 600. The badge now
// only shows once detection has actually been running for > 600ms AND
// hasn't seen a face in that window.
let lastFaceT = 0;
let firstFaceAttemptT = 0;
function refreshNoFaceBadge() {
  if (!noFaceBadgeEl) return;
  const wantAny = (typeof Face !== "undefined") &&
                  (Face.iron || Face.privacy || Face.style);
  const now = performance.now();
  const detectorRunning = firstFaceAttemptT > 0 && now - firstFaceAttemptT > 600;
  const stale = wantAny && detectorRunning && now - lastFaceT > 600;
  noFaceBadgeEl.hidden = !stale;
}

// Mode-aware bottom HUD hint (Iter 103). Each mode has its own gesture
// vocabulary; showing the same phrase regardless of mode wastes the slot.
const MODE_HINTS = [
  "pinch to grab · drop on a target · point top/bottom to scroll",   // FILES
  "palm to pan · both palms to zoom · point + dwell to drill in",    // ORBIT
  "pinch + drag a node to its new cluster · palm to pan · both palms to zoom",  // TOPO
  "index to draw · pinch tighter for thinner brush · fist to undo · palm to clear",  // PAINT
];
function refreshModeHint() {
  if (modeHintEl && MODE_HINTS[modeIdx]) modeHintEl.textContent = MODE_HINTS[modeIdx];
}

// IndexedDB key/value store. Used to persist the FSA workspace handle
// across reloads -- FileSystemDirectoryHandle is structured-clonable so we
// can save it directly. localStorage can't hold it (only strings).
// All ops fail-soft: a disabled-storage browser keeps working in pure-
// demo mode, the user just has to re-pick the workspace each session.
const IDB = {
  _db: null,
  _open() {
    if (this._db) return Promise.resolve(this._db);
    return new Promise((resolve, reject) => {
      const req = indexedDB.open("aircontrol", 1);
      req.onupgradeneeded = () => req.result.createObjectStore("kv");
      req.onerror = () => reject(req.error);
      req.onsuccess = () => { this._db = req.result; resolve(this._db); };
    });
  },
  async get(key) {
    try {
      const db = await this._open();
      return await new Promise((resolve, reject) => {
        const tx = db.transaction("kv", "readonly").objectStore("kv").get(key);
        tx.onsuccess = () => resolve(tx.result);
        tx.onerror = () => reject(tx.error);
      });
    } catch { return undefined; }
  },
  async set(key, value) {
    try {
      const db = await this._open();
      await new Promise((resolve, reject) => {
        const tx = db.transaction("kv", "readwrite").objectStore("kv").put(value, key);
        tx.onsuccess = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } catch {}
  },
};

// Tiny localStorage wrapper that swallows quota / sandbox errors so a
// disabled-storage browser doesn't break the app. Keys are namespaced
// to "aircontrol." so they don't collide with other page state.
const Prefs = {
  get(key, fallback) {
    try {
      const v = localStorage.getItem("aircontrol." + key);
      return v == null ? fallback : v;
    } catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem("aircontrol." + key, String(value)); } catch {}
  },
};

let W = innerWidth, H = innerHeight;
function resize() {
  W = innerWidth; H = innerHeight;
  const dpr = devicePixelRatio || 1;
  canvas.width  = W * dpr;
  canvas.height = H * dpr;
  canvas.style.width  = W + "px";
  canvas.style.height = H + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
resize();
addEventListener("resize", () => { resize(); Topo.layoutClusters(true); Orbit.layout(true); });

// Iter 177: OS -> browser drag-drop import. Drag any file (or several)
// from the OS file manager onto the canvas and they land in source.
// Visual: ImportRim.active flag drives a pulsing cyan ring around the
// source panel while a drag is over the document.
const ImportRim = { active: false };
addEventListener("dragenter", (e) => {
  if (e.dataTransfer && e.dataTransfer.types &&
      e.dataTransfer.types.includes("Files")) {
    ImportRim.active = true;
  }
});
addEventListener("dragover", (e) => {
  // preventDefault on dragover is REQUIRED to allow the subsequent drop.
  if (e.dataTransfer && e.dataTransfer.types &&
      e.dataTransfer.types.includes("Files")) {
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    ImportRim.active = true;
  }
});
addEventListener("dragleave", (e) => {
  // Only deactivate when the drag really leaves the window (clientX/Y at edges).
  if (e.clientX <= 0 || e.clientY <= 0 || e.clientX >= W || e.clientY >= H) {
    ImportRim.active = false;
  }
});
addEventListener("drop", async (e) => {
  if (!e.dataTransfer || !e.dataTransfer.files || !e.dataTransfer.files.length) return;
  e.preventDefault();
  ImportRim.active = false;
  const files = Array.from(e.dataTransfer.files);
  // Iter 232: Shift-held drop sends the files to BEAM peers + the
  // paired LAN endpoint instead of importing them locally. Convenient
  // 'take this off my desktop and ship it to the other side' move.
  if (e.shiftKey && _BEAM_CH) {
    const lanEndpoint = Prefs.get("lan_endpoint", "");
    let beamed = 0;
    let beamedBytes = 0;
    let lanOk = 0, lanFail = 0;
    for (const f of files) {
      const buf = await f.arrayBuffer().catch(() => null);
      if (!buf) continue;
      // Same wire shape as the B-key BEAM.
      const peersExpected = _beamPeerCount();
      if (peersExpected > 0) {
        _registerBeamInflight(f.name, peersExpected);
      }
      try {
        _BEAM_CH.postMessage({
          kind: "beam", name: f.name, type: f.type || "",
          data: buf, from: _BEAM_PEER_ID,
        });
        beamed++;
        // Iter 483: track outbound bytes so the summary toast carries
        // the same byte-context arc as the B-key beam (Iter 415),
        // import (Iter 414), and dispatch (Iter 405). Bytes sourced
        // from the File object directly — no _META lookup needed.
        beamedBytes += (f.size || 0);
        try {
          ActivityLog.push("source", "(beam-out)", [f.name], "move");
        } catch (_) {}
      } catch (err) {}
      if (lanEndpoint) {
        try {
          const fd = new FormData();
          fd.append("file", f, f.name);
          const r = await fetch(lanEndpoint + "upload",
                                { method: "POST", body: fd });
          if (r.ok) lanOk++; else lanFail++;
        } catch (err) { lanFail++; }
      }
    }
    const parts = [];
    const _bbz = beamedBytes > 0
      ? "  ·  " + formatSize(beamedBytes) : "";
    parts.push("drop-beam: " + beamed + " file"
               + (beamed === 1 ? "" : "s") + _bbz);
    if (lanOk) parts.push(lanOk + " to LAN");
    if (lanFail) parts.push(lanFail + " LAN-fail");
    Toasts.push(parts.join(" · "),
                lanFail ? "#ffd07c" : "#a0ff7c", 1800);
    SFX.armed();
    return;
  }
  if (!WS.handle) {
    // Demo mode: just register filenames in the source CLUSTER_DEFS so
    // they appear in the UI. Nothing hits disk.
    const src = CLUSTER_DEFS.find(c => c.name === "source");
    let added = 0;
    let importBytes = 0;
    for (const f of files) {
      if (!src.files.includes(f.name)) {
        src.files.push(f.name);
        added++;
        // Iter 414: size context on OS-drag imports too. Sum the File
        // sizes directly since blob bytes are already in memory at
        // this point. Skipped when no files actually new.
        importBytes += (f.size || 0);
      }
    }
    Files.applySort();
    const _impBsz = importBytes > 0
      ? " (" + formatSize(importBytes) + ")"
      : "";
    Toasts.push("imported " + added + " into demo source (no FSA)"
                + _impBsz, "#ffd07c", 1800);
    SFX.armed();
    return;
  }
  let added = 0;
  let importBytes = 0;
  // Iter 289: hash incoming drag-drop files and warn on byte-equal
  // matches against existing source rows (mirror of Iter 287 BEAM-in
  // dedup). Also persists the sha onto _META.sha so future arrivals
  // — whether via drop or BEAM — can compare against this set too.
  for (const f of files) {
    const name = await importBlobToSource(f).catch(() => null);
    if (name) {
      const src = CLUSTER_DEFS.find(c => c.name === "source");
      if (!src.files.includes(name)) src.files.push(name);
      added++;
      // Iter 414: byte total for the import-summary toast.
      importBytes += (f.size || 0);
      // Hash + dedup check. Cheap relative to the disk write that
      // importBlobToSource just did; only runs when crypto.subtle is
      // available (it is in all modern browsers).
      if (typeof crypto !== "undefined" && crypto.subtle) {
        try {
          const buf = await f.arrayBuffer();
          const dig = await crypto.subtle.digest("SHA-256", buf);
          const hex = [...new Uint8Array(dig)]
            .map(b => b.toString(16).padStart(2, "0")).join("");
          let dupName = null;
          for (const [key, val] of _META) {
            if (!key.startsWith("source/")) continue;
            if (key === "source/" + name) continue;
            if (val && val.sha === hex) {
              dupName = key.slice("source/".length);
              break;
            }
          }
          const metaKey = "source/" + name;
          const prev = _META.get(metaKey) || {};
          _META.set(metaKey, { ...prev, sha: hex });
          if (dupName) {
            Toasts.push("⚠ '" + name
                        + "' is byte-equal to existing '" + dupName
                        + "' (sha " + hex.slice(0, 8) + ")",
                        "#ffd07c", 3200);
          }
        } catch (_) { /* hash best-effort */ }
      }
    }
  }
  Files.applySort();
  if (Orbit.initialized) Orbit.rebuildNodes();
  if (Topo.initialized)  Topo.rebuildNodes();
  const _impBsz2 = importBytes > 0
    ? " (" + formatSize(importBytes) + ")"
    : "";
  Toasts.push("imported " + added + " into source" + _impBsz2,
              "#a0ff7c", 1800);
  SFX.armed();
  // Force the visible source list to re-render — also makes sure the
  // empty-state placeholder disappears immediately on the first import.
  if (modeIdx !== 0) setModeIdx(0);
});

// ============================================================ shared data
const CLUSTER_DEFS = [
  { name: "source",  color: "#7cd6ff", kind: "move",
    files: ["code.py", "design.pdf", "notes.md", "photo.jpg", "report.txt"] },
  { name: "archive", color: "#a0ff7c", kind: "move", files: [] },
  { name: "keep",    color: "#ffd07c", kind: "move", files: [] },
  { name: "trash",   color: "#ff7c8a", kind: "trash", files: [] },
];

// Iter 298: hand-drawn user-defined clusters. Persistent rect-bounded
// drop zones the user creates by pressing `+` then mouse-dragging in
// empty space. Restored from Prefs at boot and appended to
// CLUSTER_DEFS with a _customRect property so zoneRects() honors the
// drawn position instead of auto-layout. Files dropped on them live
// in memory only (no FSA writes yet — phase 2 will wire disk).
const _USER_CLUSTER_PALETTE = [
  "#ff7cd6", "#7cd6ff", "#a0ff7c", "#ffd07c",
  "#d07cff", "#ff9a7c", "#7cffd6", "#ffb47c",
];

// Iter 316: stable per-cluster-name 3D position fallback for
// Orbit/Topo when the cluster has no DEFAULT_POS entry (i.e. user-
// drawn custom clusters). Hashes the name to spread positions across
// a roughly 600x300x300 box centered on the origin, deterministic so
// reloads land the same cluster in the same spot.
function _fallbackPos3(name) {
  let h = 5381 >>> 0;
  for (let i = 0; i < name.length; i++) {
    h = ((h << 5) + h + name.charCodeAt(i)) >>> 0;
  }
  // Three independent samples from the seeded hash via xorshift-ish
  // mixing so x/y/z aren't correlated.
  const ax = ((h ^ (h >>> 13)) * 0xc2b2ae35) >>> 0;
  const ay = ((ax ^ (ax >>> 16)) * 0x85ebca6b) >>> 0;
  const az = ((ay ^ (ay >>> 13)) * 0xc2b2ae35) >>> 0;
  return [
    ((ax % 600) | 0) - 300,
    ((ay % 300) | 0) - 150,
    ((az % 300) | 0) - 150,
  ];
}
// Iter 389: track restored count so Files.update can fire a one-shot
// "restored N custom clusters" toast on first FILES entry. Set in the
// IIFE below so a corrupt restore can still leave it at 0.
let _RESTORED_USER_CLUSTER_COUNT = 0;
let _RESTORED_USER_CLUSTERS_ANNOUNCED = false;
(function _restoreUserClusters() {
  try {
    const saved = Prefs.get("userClusters", []) || [];
    let _ok = 0;
    for (const c of saved) {
      if (!c || !c.name || !c.rect) continue;
      CLUSTER_DEFS.push({
        name: String(c.name),
        color: c.color || "#ff7cd6",
        kind: "move",
        files: [],
        _customRect: { x1: c.rect.x1, y1: c.rect.y1,
                       x2: c.rect.x2, y2: c.rect.y2 },
      });
      _ok++;
    }
    _RESTORED_USER_CLUSTER_COUNT = _ok;
  } catch (_) { /* best-effort restore */ }
})();
function _persistUserClusters() {
  const out = [];
  for (const c of CLUSTER_DEFS) {
    if (c._customRect) {
      out.push({ name: c.name, color: c.color, rect: c._customRect });
    }
  }
  Prefs.set("userClusters", out);
}
const ClusterDraw = {
  armed: false,
  drawing: false,
  start: null,   // { x, y }
  end: null,
  // Iter 300: hand-pinch driver state. When armed + a pinch starts
  // in empty space (no source row / no existing zone hit), the
  // pinching hand becomes the "pen" — this label remembers which
  // one so we ignore the other hand until release.
  drawingHand: null,   // "L" / "R" / null

  // Shared finalize: called from the mouseup path AND from the
  // hand-release tick. Promotes the in-progress rect into a new
  // CLUSTER_DEFS entry when big enough, otherwise toasts.
  finalize() {
    const s = this.start, ep = this.end;
    this.drawing = false;
    this.armed = false;
    this.drawingHand = null;
    this.start = null;
    this.end = null;
    if (!s || !ep) return;
    // Iter 326: clamp to viewport so a drag past the edge (mouse
    // off-canvas, sudden hand jump) can't create an unreachable
    // cluster. Final clamp happens before min-size check so a rect
    // that was big enough but mostly off-screen still gets a
    // proper "too small" warning if the visible portion is tiny.
    let rx1 = Math.max(0, Math.min(W - 1, Math.min(s.x, ep.x)));
    let ry1 = Math.max(0, Math.min(H - 1, Math.min(s.y, ep.y)));
    let rx2 = Math.max(0, Math.min(W - 1, Math.max(s.x, ep.x)));
    let ry2 = Math.max(0, Math.min(H - 1, Math.max(s.y, ep.y)));
    if (rx2 - rx1 < 60 || ry2 - ry1 < 60) {
      // Iter 380: include the actual drawn dimensions so the user
      // knows how much they missed the 60x60 minimum (parity w/ cv2;
      // previously a blind "too small" with no calibration).
      const _w = rx2 - rx1;
      const _h = ry2 - ry1;
      Toasts.push(
        `cluster-draw: too small (drew ${_w}x${_h}, min 60x60)`,
        "#888", 1400);
      SFX.click();
      return;
    }
    let n = 1;
    while (CLUSTER_DEFS.some(c => c.name === "cluster-" + n)) n++;
    const palette = _USER_CLUSTER_PALETTE;
    const color = palette[(n - 1) % palette.length];
    const newCluster = {
      name: "cluster-" + n,
      color, kind: "move", files: [],
      _customRect: { x1: rx1, y1: ry1, x2: rx2, y2: ry2 },
    };
    CLUSTER_DEFS.push(newCluster);
    _persistUserClusters();
    _ensureClusterSub(newCluster.name).catch(() => {});
    // Iter 381: surface the '-' shortcut alongside the drop hint so
    // first-time users discover the delete path without hunting the
    // global Help overlay. Bumped duration to 2200ms for readability.
    Toasts.push("created cluster-" + n + " (drop files here · - deletes)",
                color, 2200);
    // Iter 382: brief cluster-color burst + shockwave at the rect
    // center so the "born" event reads visually as well as via the
    // toast. Parity w/ cv2; same FX vocabulary as cluster receives
    // a drop, so creation feels like a first-class event.
    try {
      const _cx = (rx1 + rx2) / 2;
      const _cy = (ry1 + ry2) / 2;
      const _r1 = Math.max(60, Math.min(180,
        Math.max(rx2 - rx1, ry2 - ry1) / 2));
      Particles.burst(_cx, _cy, color, 24);
      Shockwave.push(_cx, _cy, color,
        { r1: _r1, life: 560, width: 2.5 });
    } catch (_) { /* never block creation on FX failure */ }
    SFX.click();
  },

  // Iter 300: per-frame hand driver. Pinch + drag in empty space
  // (no source row, no existing zone) defines the rect. Released
  // pinch finalizes. The point of the gesture path is that the
  // feature is "hand-drawn" — mouse drag was just the typing
  // fallback.
  tickHand(hands) {
    if (!this.armed && !this.drawing) return;
    if (modeIdx !== 0) return;
    const labs = ["R", "L"];
    if (!this.drawing) {
      // Look for a fresh pinch on either hand. Skip if the pinch
      // landed on a source row OR inside an existing zone — those
      // mean the user wants to grab/dispatch, not draw.
      for (const lab of labs) {
        const lms = hands[lab];
        if (!lms || !Pinch.on[lab]) continue;
        const p = pinchPoint(lms);
        const hit = Files.hitTest(p);
        if (hit) continue;   // pinch landed on a row/chip
        // Check existing zones
        let inZone = false;
        for (const z of Files.zoneRects()) {
          if (p.x >= z.x1 && p.x <= z.x2
              && p.y >= z.y1 && p.y <= z.y2) {
            inZone = true; break;
          }
        }
        if (inZone) continue;
        // Empty space pinch → start drawing.
        this.drawing = true;
        this.drawingHand = lab;
        this.start = { x: p.x, y: p.y };
        this.end = { x: p.x, y: p.y };
        return;
      }
      return;
    }
    // Drawing path: track the drawing hand.
    const lms = hands[this.drawingHand];
    if (!lms) {
      // Lost the hand mid-draw — cancel cleanly (don't auto-finalize
      // since the rect may have been left mid-stretch).
      this.drawing = false;
      this.armed = false;
      this.drawingHand = null;
      this.start = null;
      this.end = null;
      return;
    }
    if (Pinch.on[this.drawingHand]) {
      const p = pinchPoint(lms);
      this.end = { x: p.x, y: p.y };
    } else {
      // Pinch released → finalize (same as mouseup path).
      this.finalize();
    }
  },
};

// ============================================================ hand helpers
// CSS uses `object-fit: cover` which scales the video to fill the viewport
// and crops the excess. Landmarks are normalized to the RAW video frame.
// We have to remap them into the visible (cover-scaled) rect or the overlay
// drifts off the actual face.
function videoRect() {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return { ox: 0, oy: 0, w: W, h: H };
  const s = Math.max(W / vw, H / vh);
  const dw = vw * s, dh = vh * s;
  return { ox: (W - dw) / 2, oy: (H - dh) / 2, w: dw, h: dh };
}
function lmToScreen(lms, i) {
  const r = videoRect();
  // Mirror x (video element has CSS scaleX(-1) selfie flip).
  return { x: r.ox + (1 - lms[i].x) * r.w, y: r.oy + lms[i].y * r.h };
}
function pinchRatio(lms) {
  const tip   = lmToScreen(lms, 8);
  const thumb = lmToScreen(lms, 4);
  const wrist = lmToScreen(lms, 0);
  const mcp   = lmToScreen(lms, 9);
  const span  = Math.hypot(wrist.x - mcp.x, wrist.y - mcp.y) || 1;
  const d     = Math.hypot(tip.x - thumb.x, tip.y - thumb.y);
  return d / span;
}
function pinchPoint(lms) {
  const t = lmToScreen(lms, 8), th = lmToScreen(lms, 4);
  return { x: (t.x + th.x) * 0.5, y: (t.y + th.y) * 0.5 };
}
// Finger-extended booleans (very loose). y-up since smaller y = higher.
function fingerStates(lms) {
  const up = [];
  // Thumb: x test depends on which side of the screen the hand is on.
  const handCenter = lmToScreen(lms, 0).x;
  const thumbTip   = lmToScreen(lms, 4);
  const thumbIp    = lmToScreen(lms, 3);
  up.push(handCenter < W / 2
          ? (thumbTip.x > thumbIp.x + 6)
          : (thumbTip.x < thumbIp.x - 6));
  // Other fingers: tip.y < pip.y means extended
  for (const [t, p] of [[8, 6], [12, 10], [16, 14], [20, 18]]) {
    const tip = lmToScreen(lms, t), pip = lmToScreen(lms, p);
    up.push(tip.y < pip.y - 10);
  }
  return up;
}
function isPoint(lms) {
  const f = fingerStates(lms);
  return f[1] && !f[2] && !f[3] && !f[4];
}
function isPalm(lms) {
  const f = fingerStates(lms);
  return f[1] && f[2] && f[3] && f[4];
}
function isFist(lms) {
  const f = fingerStates(lms);
  return !f[1] && !f[2] && !f[3] && !f[4];
}

const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[0,17],[17,18],[18,19],[19,20],
];

// ============================================================ canvas chrome
function roundRectPath(c, x, y, w, h, r) {
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  c.beginPath();
  c.moveTo(x + r, y);
  c.lineTo(x + w - r, y);
  c.quadraticCurveTo(x + w, y, x + w, y + r);
  c.lineTo(x + w, y + h - r);
  c.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  c.lineTo(x + r, y + h);
  c.quadraticCurveTo(x, y + h, x, y + h - r);
  c.lineTo(x, y + r);
  c.quadraticCurveTo(x, y, x + r, y);
  c.closePath();
}
function fillRound(x, y, w, h, r) {
  roundRectPath(ctx, x, y, w, h, r); ctx.fill();
}
function strokeRound(x, y, w, h, r) {
  roundRectPath(ctx, x, y, w, h, r); ctx.stroke();
}
function panelWithShadow(x, y, w, h, r, fill, stroke) {
  // Soft drop shadow under the panel for that floating-card feel.
  ctx.save();
  ctx.shadowColor = "rgba(0, 0, 0, 0.55)";
  ctx.shadowBlur = 14;
  ctx.shadowOffsetY = 6;
  ctx.fillStyle = fill;
  fillRound(x, y, w, h, r);
  ctx.restore();
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1;
    strokeRound(x, y, w, h, r);
  }
}

// ============================================================ particles + toasts
// Lightweight particle burst on every successful move/trash so the user gets
// immediate visual feedback. Also a flash flag on the destination cluster.
const Particles = {
  items: [],
  // `dir`: optional {x, y} pixels-per-frame motion vector. When given, the
  // burst sprays in a ~120° cone aligned with motion, with speed boosted by
  // |dir|, so a fast-thrown drop visibly "splashes" forward.
  burst(x, y, color, n = 28, dir = null) {
    let baseAng = null, mag = 0;
    if (dir) {
      mag = Math.hypot(dir.x, dir.y);
      if (mag > 2) baseAng = Math.atan2(dir.y, dir.x);
    }
    const boost = Math.min(6, mag * 0.4);
    for (let i = 0; i < n; i++) {
      let ang;
      if (baseAng != null) {
        ang = baseAng + (Math.random() - 0.5) * (Math.PI * 0.66);
      } else {
        ang = Math.random() * Math.PI * 2;
      }
      const sp = 2 + Math.random() * 5 + boost * Math.random();
      this.items.push({
        x, y,
        vx: Math.cos(ang) * sp,
        vy: Math.sin(ang) * sp + (baseAng == null ? -1 : 0),
        age: 0, life: 0.55 + Math.random() * 0.5,
        color,
        r: 2 + Math.random() * 2.5,
      });
    }
  },
  // Soft trail dot — emit one while a file is being carried so the cursor
  // leaves a fading comet behind it. Cheap (1-2 items per frame).
  trail(x, y, color) {
    this.items.push({
      x: x + (Math.random() - 0.5) * 6,
      y: y + (Math.random() - 0.5) * 6,
      vx: (Math.random() - 0.5) * 0.5,
      vy: (Math.random() - 0.5) * 0.5,
      age: 0, life: 0.45 + Math.random() * 0.3,
      color,
      r: 1.2 + Math.random() * 1.6,
    });
  },
  // Iter 193: GRAVITY WELL — particles emitted at (fromX, fromY) with
  // velocity aimed at (toX, toY). Used while carrying a file: each
  // candidate target's center pulses inflow toward the cursor so the
  // cluster reads as "attracting" the carried file. noGravity stops the
  // particle arcing downward mid-flight (it'd undermine the magnetic feel).
  inflow(fromX, fromY, toX, toY, color, n = 1, speed = 6) {
    const dx = toX - fromX, dy = toY - fromY;
    const len = Math.hypot(dx, dy);
    if (len < 1) return;
    const nx = dx / len, ny = dy / len;
    const baseAng = Math.atan2(ny, nx);
    for (let i = 0; i < n; i++) {
      const ang = baseAng + (Math.random() - 0.5) * 0.45;
      const sp = speed * (0.7 + Math.random() * 0.6);
      this.items.push({
        x: fromX + (Math.random() - 0.5) * 6,
        y: fromY + (Math.random() - 0.5) * 6,
        vx: Math.cos(ang) * sp,
        vy: Math.sin(ang) * sp,
        age: 0, life: 0.55 + Math.random() * 0.20,
        color,
        r: 1.6 + Math.random() * 1.4,
        noGravity: true,
      });
    }
  },
  update(dtMs) {
    const dt = dtMs / 1000;
    this.items = this.items.filter(p => p.age < p.life);
    for (const p of this.items) {
      p.x += p.vx;
      p.y += p.vy;
      p.vx *= 0.94;
      if (p.noGravity) {
        p.vy *= 0.94;
      } else {
        p.vy = p.vy * 0.94 + 0.35;   // gravity
      }
      p.age += dt;
    }
  },
  render() {
    for (const p of this.items) {
      const a = Math.max(0, 1 - p.age / p.life);
      ctx.globalAlpha = a;
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r * (0.4 + a * 0.6), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  },
};

// Stack of transient text toasts shown center-top of the canvas. Used for
// "moved -> archive", "disk: ok", "trash failed: ..." etc.
const Toasts = {
  items: [],
  push(text, color = "#a0ff7c", life = 1700) {
    // Iter 319: dedup. If the most recent toast has identical text +
    // color AND is still showing, collapse: bump its counter and
    // reset startT so the user perceives a single rolling toast
    // instead of N stacked clones. Common case: rapid keypress or
    // burst event without per-instance variability.
    const now = performance.now();
    const last = this.items.length
      ? this.items[this.items.length - 1] : null;
    if (last && last.text === text && last.color === color
        && now - last.startT < last.life) {
      last.count = (last.count || 1) + 1;
      last.startT = now;
      last.life = Math.max(last.life, life);
      return;
    }
    this.items.push({ text, color, startT: now, life, count: 1 });
    // Iter 141: cap stack at 8 so a rapid spam (e.g. an undo-all over 30
    // ops) doesn't push toasts off the bottom of the screen and stay
    // there for seconds. Oldest dropped first.
    if (this.items.length > 8) this.items.splice(0, this.items.length - 8);
  },
  render() {
    const now = performance.now();
    this.items = this.items.filter(t => now - t.startT < t.life);
    for (let i = 0; i < this.items.length; i++) {
      const t = this.items[i];
      const age = (now - t.startT) / t.life;
      const a = 1 - age * age;
      const tw = ctx.measureText ? 220 : 220;
      const x = W / 2 - tw / 2;
      const y = 100 + i * 36;
      ctx.globalAlpha = a;
      ctx.fillStyle = "rgba(8,10,16,0.92)";
      fillRound(x, y, tw, 30, 8);
      ctx.strokeStyle = t.color;
      ctx.lineWidth = 1;
      strokeRound(x + 0.5, y + 0.5, tw - 1, 29, 8);
      ctx.fillStyle = t.color;
      ctx.font = "600 12px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      const display = (t.count && t.count > 1)
        ? t.text + "  (×" + t.count + ")"
        : t.text;
      ctx.fillText(display, W / 2, y + 20);
      ctx.textAlign = "left";
      ctx.globalAlpha = 1;
    }
  },
};

// Subtle dashed ring around a candidate drop target. Drawn on every valid
// target while the user is carrying something — like background "drop here"
// markers — without competing with the prominent aim beam to the NEAREST one.
// Holographic perspective grid floor. Caller supplies a `project([x,y,z])`
// function that returns {x, y, z, s} -- same signature both 3D modes use --
// so this is shared between Orbit and Topo with no copy/paste.
// y=+groundY = the floor plane (y-down convention). 8x8 cells, 600 units wide.
function drawHoloFloor(project, opts = {}) {
  const groundY = opts.groundY ?? 160;
  const halfExtent = opts.halfExtent ?? 380;
  const cells = opts.cells ?? 10;
  const step = (halfExtent * 2) / cells;
  const baseAlpha = opts.alpha ?? 0.32;
  const color = opts.color ?? "rgba(124, 214, 255,";  // accent
  // Animated breath -- subtle pulse so the grid feels alive without being noisy.
  const breath = 0.85 + 0.15 * Math.sin(performance.now() / 1400);
  ctx.save();
  ctx.lineWidth = 1;
  for (let i = 0; i <= cells; i++) {
    const v = -halfExtent + i * step;
    // Edge fade: tracks closer to the centerline are brighter.
    const center = Math.abs(v) / halfExtent;
    const edgeFade = 1 - 0.7 * center * center;
    // Line along Z (constant x = v)
    const a = project([v, groundY, -halfExtent]);
    const b = project([v, groundY,  halfExtent]);
    if (a.z > -200 || b.z > -200) {
      ctx.strokeStyle = color + (baseAlpha * edgeFade * breath).toFixed(3) + ")";
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
    // Line along X (constant z = v)
    const c = project([-halfExtent, groundY, v]);
    const d = project([ halfExtent, groundY, v]);
    if (c.z > -200 || d.z > -200) {
      ctx.strokeStyle = color + (baseAlpha * edgeFade * breath).toFixed(3) + ")";
      ctx.beginPath();
      ctx.moveTo(c.x, c.y);
      ctx.lineTo(d.x, d.y);
      ctx.stroke();
    }
  }
  // Center crosshair, slightly brighter, to anchor the eye.
  ctx.strokeStyle = color + (0.55 * breath).toFixed(3) + ")";
  ctx.lineWidth = 1.5;
  const o = project([0, groundY, 0]);
  ctx.beginPath();
  ctx.arc(o.x, o.y, 6, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
}

// Fanned-out stack of cards trailing the cursor when carrying multiple files.
// Sells the "I'm holding a stack of papers" gesture in a way the single-pill
// bubble does not.
function drawCarryStack(x, y, count, color, opts = {}) {
  if (count <= 1) return;
  const cw = opts.w ?? 86;
  const ch = opts.h ?? 22;
  const offsetY = opts.offsetY ?? 22;
  const offsetX = opts.offsetX ?? 0;
  // Show up to 5 background cards regardless of count.
  const layers = Math.min(5, count - 1);
  ctx.save();
  for (let i = layers; i >= 1; i--) {
    // Each card sits behind the cursor + slightly offset, rotated a few deg.
    const a = (i / layers) * 0.45;            // depth alpha
    const dy = offsetY + i * 6;                // stack rises behind cursor
    const dx = offsetX + (i % 2 === 0 ? -i * 2 : i * 2);
    const rot = (i % 2 === 0 ? -1 : 1) * (i * 0.04);   // radians
    ctx.save();
    ctx.translate(x + dx, y + dy);
    ctx.rotate(rot);
    ctx.globalAlpha = a * 0.9;
    ctx.fillStyle = "rgba(0,0,0,0.85)";
    fillRound(-cw / 2, -ch / 2, cw, ch, 4);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    strokeRound(-cw / 2 + 0.5, -ch / 2 + 0.5, cw - 1, ch - 1, 4);
    // Thin colored stripe down the left edge — file-color hint per layer
    ctx.fillStyle = color;
    ctx.globalAlpha = a;
    ctx.fillRect(-cw / 2 + 2, -ch / 2 + 3, 3, ch - 6);
    ctx.restore();
  }
  ctx.restore();
}

// Thin vertical scrollbar -- track + colored thumb. No-op when no overflow.
function drawScrollbar(x, y, h, total, visible, top, color) {
  if (h <= 0 || total <= visible) return;
  ctx.fillStyle = "rgba(255,255,255,0.06)";
  ctx.fillRect(x, y, 3, h);
  const frac = visible / total;
  let thumbH = Math.max(16, Math.floor(h * frac));
  const denom = Math.max(1, total - visible);
  const thumbY = y + Math.floor((h - thumbH) * (top / denom));
  ctx.fillStyle = color;
  ctx.globalAlpha = 0.78;
  ctx.fillRect(x, thumbY, 3, thumbH);
  ctx.globalAlpha = 1;
}

// Idle "standing by" hint. After 8s with no hand and no mouse input, a faint
// centered message pulses in to confirm the system is alive and waiting.
// Hides the moment any input returns.
const IdleHint = {
  lastInputT: performance.now(),
  IDLE_MS: 8000,
  mark() { this.lastInputT = performance.now(); },
  render() {
    // Iter 127: don't compete with an open help/history overlay — those
    // already own the center of the screen and the idle hint sat on top
    // of them, making both unreadable.
    if ((typeof Help !== "undefined" && Help.visible) ||
        (typeof History !== "undefined" && History.visible)) return;
    const idle = performance.now() - this.lastInputT;
    if (idle < this.IDLE_MS) return;
    // Fade in over 800ms, then breathe.
    const fadeIn = Math.min(1, (idle - this.IDLE_MS) / 800);
    const breath = 0.7 + 0.3 * Math.sin(performance.now() / 1100);
    const a = fadeIn * breath * 0.6;
    if (a <= 0.02) return;
    ctx.save();
    ctx.shadowColor = "rgba(124, 214, 255, 0.7)";
    ctx.shadowBlur = 20;
    ctx.fillStyle = `rgba(124, 214, 255, ${a.toFixed(3)})`;
    ctx.font = "600 24px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText("AIR/CTL  ·  STANDING BY", W / 2, H / 2 - 8);
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillStyle = `rgba(220, 220, 220, ${(a * 0.7).toFixed(3)})`;
    ctx.fillText("raise a hand or move the mouse to wake", W / 2, H / 2 + 18);
    // Mode-aware cue (Iter 105). Mirrors cv2 Iter 104 — third line reminds
    // the user which mode's gesture vocabulary is currently active.
    const cue = (typeof MODE_HINTS !== "undefined") ? MODE_HINTS[modeIdx] : null;
    if (cue) {
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.fillStyle = `rgba(180, 220, 255, ${(a * 0.65).toFixed(3)})`;
      ctx.fillText("[" + (MODES[modeIdx] || "") + "]  " + cue, W / 2, H / 2 + 44);
    }
    ctx.textAlign = "left";
    ctx.restore();
  },
};

// Boot sweep: ~1.1s startup intro that plays once. Black overlay fades out
// while "AIR/CTL ONLINE" pulses in the center, then everything disappears
// and the render becomes a no-op. Pure intro chrome.
const Boot = {
  startT: 0,
  dur1: 600,             // ms -- overlay fade-out
  dur2: 520,             // ms -- text pulse in/out
  active: true,
  begin() {
    this.startT = performance.now();
    this.active = true;
  },
  render() {
    if (!this.active) return;
    const elapsed = performance.now() - this.startT;
    if (elapsed >= this.dur1 + this.dur2) { this.active = false; return; }
    // Phase 1: alpha-blocked overlay fades out.
    if (elapsed < this.dur1) {
      const t = elapsed / this.dur1;
      const a = 0.92 * (1 - t * t);
      ctx.fillStyle = `rgba(0, 0, 0, ${a.toFixed(3)})`;
      ctx.fillRect(0, 0, W, H);
    }
    // Phase 2 (overlaps phase 1 by ~150ms): text appears mid-fade.
    const tStart = Math.max(0, elapsed - 150);
    if (tStart > 0 && tStart < this.dur2) {
      const t = tStart / this.dur2;
      // Triangle envelope: 0 -> 1 over first half, 1 -> 0 over second half.
      const a = t < 0.5 ? t * 2 : (1 - t) * 2;
      const scale = 0.94 + 0.16 * (1 - Math.pow(1 - t, 2));
      ctx.save();
      ctx.translate(W / 2, H / 2);
      ctx.scale(scale, scale);
      ctx.shadowColor = "rgba(124, 214, 255, 0.85)";
      ctx.shadowBlur = 24;
      ctx.fillStyle = `rgba(124, 214, 255, ${a.toFixed(3)})`;
      ctx.font = "600 32px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText("AIR/CTL  ONLINE", 0, 8);
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.fillStyle = `rgba(220, 220, 220, ${(a * 0.85).toFixed(3)})`;
      ctx.fillText("vision: mediapipe   gpu", 0, 32);
      // Iter 114: third line confirms the restored mode so the user can
      // see at a glance which mode they'll land in (parity w/ cv2 Iter 113).
      if (typeof MODES !== "undefined") {
        const mn = MODES[modeIdx];
        if (mn) {
          ctx.fillStyle = `rgba(124, 214, 255, ${(a * 0.65).toFixed(3)})`;
          ctx.fillText("starting  ·  " + mn, 0, 54);
        }
      }
      // Iter 117: small "?" hint reminding returning users about the
      // help overlay. First-time users see the overlay auto-opened (Iter
      // 115); this is the gentle reminder for subsequent launches.
      ctx.fillStyle = `rgba(180, 180, 180, ${(a * 0.5).toFixed(3)})`;
      ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.fillText("?  for help", 0, 74);
      ctx.textAlign = "left";
      ctx.restore();
    }
  },
};

// Iter 171: File content preview ("peek").  Hover a file (gesture finger or
// mouse cursor) over a row, press V — a modal slides up showing the first
// few KB of text content or an image thumbnail. ESC closes. Falls back
// gracefully in demo mode (no FSA): shows the metadata we have.
const Preview = {
  visible: false,
  cluster: null,     // CLUSTER_DEFS ref the file lives in
  file: null,        // filename
  kind: null,        // "text" | "image" | "binary" | "no-workspace" | "error"
  content: null,     // text body OR object URL
  size: 0,
  mtime: 0,
  loading: false,
  _objectUrl: null,  // tracked so we can revokeObjectURL on close
  // Iter 278: SHA-256 first-12-hex fingerprint. Computed in parallel
  // with content load; renders into the header sub line so the user
  // can verify "is this the file I expect by hash" without opening it
  // in another tool. Files >8MB skip the hash to keep peek responsive.
  sha: null,
  shaPending: false,
  SHA_MAX_BYTES: 8 * 1024 * 1024,
  // Iter 294: name of a source row whose sha matches this peek's sha
  // (and isn't the same file). Resolved synchronously from the full
  // _META cache once the peek's sha lands. Renders into the header
  // sub line so a user who sees the ≡ marker on a row (Iter 292) can
  // peek and find out WHICH file the duplicate is.
  dupOf: null,
  // Iter 328: total count of OTHER files (any non-trash cluster)
  // whose sha matches this peek's. When > 1 the header surfaces a
  // "(+N more)" suffix so the user knows the byte-equivalence
  // cluster is bigger than just the named sibling.
  dupCount: 0,
  close() {
    if (this._objectUrl) { try { URL.revokeObjectURL(this._objectUrl); } catch {} }
    this._objectUrl = null;
    this.visible = false;
    this.cluster = null;
    this.file = null;
    this.kind = null;
    this.content = null;
    this.size = 0;
    this.mtime = 0;
    this.loading = false;
    this.sha = null;
    this.shaPending = false;
    this.dupOf = null;
    this.dupCount = 0;
  },
  async open(cluster, file) {
    if (!cluster || !file) return;
    // Same cluster+file already open: toggle off.
    if (this.visible && this.cluster === cluster && this.file === file) {
      this.close(); return;
    }
    this.close();
    this.cluster = cluster;
    this.file = file;
    this.visible = true;
    this.loading = true;
    // Without a workspace handle we can't read disk; show what we know.
    if (!WS.handle || !WS.subs[cluster.name]) {
      this.kind = "no-workspace";
      this.loading = false;
      return;
    }
    try {
      const fh = await WS.subs[cluster.name].getFileHandle(file);
      const f = await fh.getFile();
      this.size = f.size;
      this.mtime = f.lastModified;
      // Iter 278: kick off SHA-256 compute in parallel. crypto.subtle
      // is async; we don't block content rendering on it. Cap at
      // SHA_MAX_BYTES so huge files (videos, archives) don't stall the
      // peek. Pending state surfaces as "sha …" in the header.
      if (typeof crypto !== "undefined" && crypto.subtle
          && f.size <= this.SHA_MAX_BYTES) {
        this.shaPending = true;
        const _self = this;
        const _expectFile = file;
        const _expectCluster = cluster;
        f.arrayBuffer().then(buf =>
          crypto.subtle.digest("SHA-256", buf)
        ).then(digest => {
          // Late-arriving hash for a preview the user already closed
          // or replaced should NOT overwrite current state.
          if (_self.file !== _expectFile
              || _self.cluster !== _expectCluster) return;
          const hex = [...new Uint8Array(digest)]
            .map(b => b.toString(16).padStart(2, "0")).join("");
          _self.sha = hex.slice(0, 12);
          _self.shaPending = false;
          // Iter 294: resolve dup-of sibling. Walk _META looking for
          // any other row (any non-trash cluster) with the same full
          // sha. Skip the file being peeked itself.
          // Iter 328: also count total siblings so the header can
          // say "(+N more)" when the equivalence class is larger.
          try {
            const ownKey = (_expectCluster
                            ? _expectCluster.name : "source")
                         + "/" + _expectFile;
            let count = 0;
            for (const [key, val] of _META) {
              if (key.startsWith("trash/")) continue;
              if (key === ownKey) continue;
              if (val && val.sha === hex) {
                count++;
                if (_self.dupOf == null) {
                  const slash = key.indexOf("/");
                  _self.dupOf = slash >= 0
                    ? key.slice(slash + 1) : key;
                }
              }
            }
            _self.dupCount = count;
          } catch (_) { /* dup lookup best-effort */ }
        }).catch(() => {
          if (_self.file === _expectFile
              && _self.cluster === _expectCluster) {
            _self.shaPending = false;
          }
        });
      }
      const ext = (file.includes(".") ? file.split(".").pop() : "").toLowerCase();
      const IMG_EXT = new Set(["png", "jpg", "jpeg", "gif", "webp", "bmp"]);
      const TEXT_EXT = new Set([
        "txt", "md", "py", "js", "ts", "tsx", "jsx", "json", "yaml", "yml",
        "csv", "html", "css", "log", "xml", "sh", "bat", "ini", "toml",
        "rs", "go", "java", "c", "cpp", "h", "hpp", "rb", "php"]);
      if (IMG_EXT.has(ext) && f.size <= 4 * 1024 * 1024) {
        this._objectUrl = URL.createObjectURL(f);
        this.kind = "image";
        this.content = this._objectUrl;
      } else if (TEXT_EXT.has(ext) || (f.type && f.type.startsWith("text/"))) {
        // Limit to first 8 KB so the modal stays responsive on big files.
        const slice = f.slice(0, 8 * 1024);
        this.content = await slice.text();
        this.kind = "text";
      } else {
        this.kind = "binary";
        this.content = null;
      }
    } catch (err) {
      this.kind = "error";
      this.content = String(err && err.message || err);
    } finally {
      this.loading = false;
    }
  },
  // Pop a preview for the file currently under the cursor / fingertip.
  async tryPeekAtCursor() {
    if (modeIdx !== 0) {
      // Iter 357: also accept peek inside ORBIT / TOPO drill modal so
      // files in zones can be previewed without dragging them back to
      // source first. Falls back through hover -> first selected ->
      // first visible row, matching cv2 356's resolver style.
      const dmode = (modeIdx === 1) ? Orbit
                  : (modeIdx === 2) ? Topo
                  : null;
      if (dmode && dmode.drillIndex != null) {
        const cluster = CLUSTER_DEFS[dmode.drillIndex];
        const rows = dmode.drillRows();
        let target = null;
        for (const p of _LAST_HAND_PTRS) {
          for (const row of rows) {
            if (p.x >= row.x1 && p.x <= row.x2
                && p.y >= row.y1 && p.y <= row.y2) {
              target = row.file; break;
            }
          }
          if (target) break;
        }
        if (!target && dmode.drillSelected && dmode.drillSelected.size) {
          target = dmode.drillSelected.values().next().value;
        }
        if (!target && rows.length) target = rows[0].file;
        if (target && cluster) {
          await this.open(cluster, target);
          return;
        }
        Toasts.push("peek: drill is empty", "#888", 1100);
        return;
      }
      // Only FILES mode has hitTest on file rows.
      Toasts.push("peek: switch to FILES mode first", "#888", 1100);
      return;
    }
    // Iter 226: pointer hit-test first, then fall back to tagged or
    // first visible source row so V works keyboard-only in remote /
    // headless sessions. peek isn't source-only — chips in targets
    // can be peeked too — so we try ANY hit first, only falling back
    // to source for the keyboard path.
    const hit = (typeof _pointerOrFallback === "function")
      ? _pointerOrFallback({
          sourceOnly: false,
          fallbackTagged: true,
          fallbackVisible: true,
        })
      : null;
    if (hit) { await this.open(hit.from, hit.file); return; }
    Toasts.push("peek: hover a file row first (or tag/pinch to designate)",
                "#888", 1300);
  },
  render() {
    if (!this.visible) return;
    // Backdrop
    ctx.fillStyle = "rgba(0, 0, 0, 0.72)";
    ctx.fillRect(0, 0, W, H);
    // Card
    const cardW = Math.min(720, W - 80);
    const cardH = Math.min(540, H - 100);
    const x = (W - cardW) / 2;
    const y = (H - cardH) / 2;
    ctx.save();
    ctx.shadowColor = "rgba(124, 214, 255, 0.5)";
    ctx.shadowBlur = 24;
    ctx.fillStyle = "rgba(10, 12, 18, 0.96)";
    fillRound(x, y, cardW, cardH, 14);
    ctx.restore();
    ctx.strokeStyle = "rgba(124, 214, 255, 0.6)";
    ctx.lineWidth = 1.5;
    strokeRound(x + 0.5, y + 0.5, cardW - 1, cardH - 1, 14);
    // Header
    ctx.fillStyle = "#7cd6ff";
    ctx.font = "600 13px 'JetBrains Mono', monospace";
    // Iter 497: ellipsis on long-name truncation (was hard 50-char
    // slice). Matches the activity log row (Iter 379) + auto-lock
    // toast clamp (Iter 493) + C copy fallback (Iter 494).
    const _pn = this.file || "";
    const nameTxt = _pn.length > 50 ? _pn.slice(0, 49) + "…" : _pn;
    ctx.fillText(nameTxt, x + 22, y + 28);
    ctx.fillStyle = "#888";
    ctx.font = "10px 'JetBrains Mono', monospace";
    // Iter 278: append a sha-256 first-12-hex fingerprint to the
    // header sub. While the hash is computing it reads "sha …"; once
    // resolved it reads "sha ab12cd34ef56". For files past
    // SHA_MAX_BYTES the segment is omitted entirely (no toast — the
    // user can see the size and infer why).
    const shaSeg = this.sha
      ? "  ·  sha " + this.sha
      : (this.shaPending ? "  ·  sha …" : "");
    // Iter 294: surface the dup-sibling name in the header so the
    // user can identify which row a ≡ marker on this file refers to.
    // Iter 328: append "(+N more)" when the equivalence class has >1
    // other member so the user knows the dup is part of a larger set.
    // Iter 497: ellipsis on dup-of name truncation (matches header
    // name fix above).
    const _pdup = this.dupOf || "";
    const _pdupShort = _pdup.length > 28
      ? _pdup.slice(0, 27) + "…" : _pdup;
    const dupSeg = this.dupOf
      ? "  ·  dup of " + _pdupShort
        + (this.dupCount > 1
            ? "  (+" + (this.dupCount - 1) + " more)" : "")
      : "";
    const sub = (this.cluster ? this.cluster.name : "?")
              + (this.size ? "  ·  " + formatSize(this.size) : "")
              + (this.mtime ? "  ·  " + formatTimeAgo(this.mtime) : "")
              + shaSeg + dupSeg;
    ctx.fillText(sub, x + 22, y + 46);
    ctx.fillStyle = "#666";
    ctx.textAlign = "right";
    ctx.fillText("press Esc / V to close", x + cardW - 22, y + 46);
    ctx.textAlign = "left";
    ctx.strokeStyle = "rgba(255,255,255,0.10)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x + 16, y + 58); ctx.lineTo(x + cardW - 16, y + 58); ctx.stroke();
    // Body
    const bx = x + 22, by = y + 78, bw = cardW - 44, bh = cardH - 100;
    if (this.loading) {
      ctx.fillStyle = "#666";
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.fillText("loading…", bx, by + 20);
      return;
    }
    if (this.kind === "no-workspace") {
      ctx.fillStyle = "#ffd07c";
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.fillText("preview needs a real workspace —", bx, by + 24);
      ctx.fillStyle = "#bbb";
      ctx.fillText("press O to pick a folder, then V to peek.", bx, by + 44);
    } else if (this.kind === "image") {
      // Cache the image element on first paint so we don't redecode every frame.
      if (!this._img) {
        this._img = new Image();
        this._img.src = this.content;
      }
      const img = this._img;
      if (img.complete && img.naturalWidth > 0) {
        const iw = img.naturalWidth, ih = img.naturalHeight;
        const scale = Math.min(bw / iw, bh / ih, 1);
        const dw = iw * scale, dh = ih * scale;
        ctx.drawImage(img, bx + (bw - dw) / 2, by + (bh - dh) / 2, dw, dh);
      } else {
        ctx.fillStyle = "#666";
        ctx.font = "12px 'JetBrains Mono', monospace";
        ctx.fillText("decoding image…", bx, by + 20);
      }
    } else if (this.kind === "text") {
      ctx.fillStyle = "#dcdcdc";
      ctx.font = "11px 'JetBrains Mono', monospace";
      const lines = (this.content || "").split("\n");
      const lineH = 15;
      const maxLines = Math.floor(bh / lineH);
      for (let i = 0; i < Math.min(lines.length, maxLines); i++) {
        const line = lines[i].length > 110 ? lines[i].slice(0, 108) + "…" : lines[i];
        ctx.fillText(line, bx, by + 14 + i * lineH);
      }
      if (lines.length > maxLines) {
        ctx.fillStyle = "#666";
        // Iter 504: grammatical singular/plural — "+1 more line" vs
        // "+N more lines" instead of "+1 more lines".
        const _ml = lines.length - maxLines;
        const _mw = _ml === 1 ? "line" : "lines";
        ctx.fillText("+ " + _ml + " more " + _mw, bx, by + bh - 4);
      }
    } else if (this.kind === "binary") {
      ctx.fillStyle = "#888";
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.fillText("binary file — no text/image preview", bx, by + 24);
      ctx.fillStyle = "#666";
      ctx.fillText("size: " + formatSize(this.size), bx, by + 44);
    } else if (this.kind === "error") {
      ctx.fillStyle = "#ff7c8a";
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.fillText("preview error: " + this.content, bx, by + 24);
    }
  },
};
// Snapshot of the last per-hand fingertip screen positions, used by
// Preview.tryPeekAtCursor (and any future feature that needs to know
// where the user was pointing without re-running MediaPipe).
let _LAST_HAND_PTRS = [];

// Mode transition wipe: a brief diagonal sweep across the canvas whenever
// modeIdx changes. Pure ambient polish so the mode change feels like a
// system transition rather than a content swap.
const ModeWipe = {
  startT: 0,
  durMs: 360,
  active: false,
  fire() {
    this.startT = performance.now();
    this.active = true;
  },
  render() {
    if (!this.active) return;
    const t = (performance.now() - this.startT) / this.durMs;
    if (t >= 1) { this.active = false; return; }
    // Diagonal wipe band: a moving strip running NW->SE.
    // We use a screen-aligned thick line band whose center traces from
    // (-W/2 - bandW, H/2) toward (W + bandW, H/2) over the duration, then
    // rotate the canvas by -28deg around the screen center.
    const bandW = 220;
    const reach = W + bandW * 2;
    const cx = -bandW + reach * t;
    const cy = H / 2;
    ctx.save();
    ctx.translate(W / 2, H / 2);
    ctx.rotate(-0.49);              // ~ -28 degrees
    ctx.translate(-W / 2, -H / 2);
    // Three vertical strips: leading bright line, body, trailing fade
    const x0 = cx - bandW / 2;
    // Body: gradient left-to-right, transparent -> accent (alpha ~0.18) -> transparent
    const grad = ctx.createLinearGradient(x0, 0, x0 + bandW, 0);
    grad.addColorStop(0,    "rgba(124, 214, 255, 0)");
    grad.addColorStop(0.5,  "rgba(124, 214, 255, 0.18)");
    grad.addColorStop(1,    "rgba(124, 214, 255, 0)");
    ctx.fillStyle = grad;
    ctx.fillRect(x0, -H, bandW, H * 3);
    // Leading edge: a brighter thin line at cx+bandW/2
    const leadX = cx + bandW / 2 - 2;
    const leadG = ctx.createLinearGradient(leadX, 0, leadX + 4, 0);
    leadG.addColorStop(0, "rgba(124, 214, 255, 0)");
    leadG.addColorStop(1, "rgba(124, 214, 255, 0.85)");
    ctx.fillStyle = leadG;
    ctx.fillRect(leadX, -H, 4, H * 3);
    // Trailing rim: thin softer cyan line
    const tailX = cx - bandW / 2;
    const tailG = ctx.createLinearGradient(tailX, 0, tailX + 2, 0);
    tailG.addColorStop(0, "rgba(124, 214, 255, 0.4)");
    tailG.addColorStop(1, "rgba(124, 214, 255, 0)");
    ctx.fillStyle = tailG;
    ctx.fillRect(tailX, -H, 2, H * 3);
    ctx.restore();
  },
};

// Tactical HUD frame: four L-shaped corner brackets at the inner scene
// corners + a slow vertical scan line. Pure ambient polish so the canvas
// reads like a targeting / situational-awareness display.
function drawHudFrame() {
  const inset = 12;
  // Inner frame avoids the top (~80px) and bottom (~80px) HTML HUD bars.
  const x1 = inset, y1 = 88, x2 = W - inset, y2 = H - 88;
  const L = 28;                                // arm length per bracket
  const a = 0.28 + 0.06 * Math.sin(performance.now() / 1200);
  ctx.save();
  ctx.strokeStyle = `rgba(124, 214, 255, ${a.toFixed(3)})`;
  ctx.lineWidth = 1.4;
  ctx.lineCap = "square";
  // TL
  ctx.beginPath();
  ctx.moveTo(x1, y1 + L); ctx.lineTo(x1, y1); ctx.lineTo(x1 + L, y1);
  ctx.stroke();
  // TR
  ctx.beginPath();
  ctx.moveTo(x2 - L, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + L);
  ctx.stroke();
  // BL
  ctx.beginPath();
  ctx.moveTo(x1, y2 - L); ctx.lineTo(x1, y2); ctx.lineTo(x1 + L, y2);
  ctx.stroke();
  // BR
  ctx.beginPath();
  ctx.moveTo(x2 - L, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - L);
  ctx.stroke();
  // Small tick marks INSIDE each corner pointing inward, ~10% the arm length.
  ctx.lineWidth = 1;
  ctx.strokeStyle = `rgba(124, 214, 255, ${(a * 0.7).toFixed(3)})`;
  const tickIn = 8;
  ctx.beginPath();
  ctx.moveTo(x1 + L + 4, y1); ctx.lineTo(x1 + L + 4, y1 + tickIn);
  ctx.moveTo(x1, y1 + L + 4); ctx.lineTo(x1 + tickIn, y1 + L + 4);
  ctx.moveTo(x2 - L - 4, y1); ctx.lineTo(x2 - L - 4, y1 + tickIn);
  ctx.moveTo(x2, y1 + L + 4); ctx.lineTo(x2 - tickIn, y1 + L + 4);
  ctx.moveTo(x1 + L + 4, y2); ctx.lineTo(x1 + L + 4, y2 - tickIn);
  ctx.moveTo(x1, y2 - L - 4); ctx.lineTo(x1 + tickIn, y2 - L - 4);
  ctx.moveTo(x2 - L - 4, y2); ctx.lineTo(x2 - L - 4, y2 - tickIn);
  ctx.moveTo(x2, y2 - L - 4); ctx.lineTo(x2 - tickIn, y2 - L - 4);
  ctx.stroke();
  // Slow vertical scan line. Period ~8s. Sits within the frame.
  const period = 8000;
  const ph = ((performance.now() % period) / period);
  const sy = y1 + (y2 - y1) * ph;
  // Gradient: faint -> brighter -> faint horizontally
  const grad = ctx.createLinearGradient(x1, sy, x2, sy);
  grad.addColorStop(0,   "rgba(124, 214, 255, 0)");
  grad.addColorStop(0.5, "rgba(124, 214, 255, 0.20)");
  grad.addColorStop(1,   "rgba(124, 214, 255, 0)");
  ctx.strokeStyle = grad;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x1, sy); ctx.lineTo(x2, sy);
  ctx.stroke();
  // Soft echo line 8px below for the feeling of CRT thickness.
  const grad2 = ctx.createLinearGradient(x1, sy + 6, x2, sy + 6);
  grad2.addColorStop(0,   "rgba(124, 214, 255, 0)");
  grad2.addColorStop(0.5, "rgba(124, 214, 255, 0.07)");
  grad2.addColorStop(1,   "rgba(124, 214, 255, 0)");
  ctx.strokeStyle = grad2;
  ctx.beginPath();
  ctx.moveTo(x1, sy + 6); ctx.lineTo(x2, sy + 6);
  ctx.stroke();
  ctx.restore();
}

// Proximity halo -- intensifies as the cursor approaches a target. Pairs with
// drawTargetPing (ambient pulse) to add a continuous distance-driven response
// so targeting feels magnetic rather than just decorative.
function drawProximityHalo(x, y, cursor, color, opts = {}) {
  if (!cursor) return;
  const reach = opts.reach ?? 240;
  const d = Math.hypot(cursor.x - x, cursor.y - y);
  if (d >= reach) return;
  // Eased proximity: tighter response near the target, softer at the edge.
  const lin = 1 - d / reach;
  const f = lin * lin;
  const baseR = opts.baseR ?? 26;
  const r = baseR + 22 * f;
  ctx.save();
  ctx.shadowColor = color;
  ctx.shadowBlur = 24 * f;
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.20 + 0.65 * f;
  ctx.lineWidth = 1.2 + 1.6 * f;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.stroke();
  // Inner faint ring for depth -- only when nearly there.
  if (f > 0.45) {
    ctx.globalAlpha = (f - 0.45) * 0.9;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(x, y, r * 0.66, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.restore();
  ctx.globalAlpha = 1;
}

function drawTargetPing(x, y, color, opacity = 0.35) {
  const t = performance.now();
  // Phase-offset by x so adjacent rings don't pulse in lockstep
  const p = 0.5 + 0.5 * Math.sin(t / 320 + x * 0.011);
  ctx.save();
  ctx.globalAlpha = opacity * (0.55 + 0.45 * p);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.2;
  ctx.setLineDash([3, 5]);
  ctx.beginPath();
  ctx.arc(x, y, 22 + 5 * p, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.globalAlpha = opacity * 0.5 * (0.4 + 0.6 * p);
  ctx.beginPath();
  ctx.arc(x, y, 34 + 8 * p, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
  ctx.globalAlpha = 1;
}

// Animated dashed aim beam + pulse ring on a target. Drawn from the carrying
// fingertip toward whichever cluster the file would currently land on, so the
// user can see the predicted drop point before they release.
// Faint dashed preview from cursor to the cluster a flick would land on.
// Renders only when the user is actively flicking (velocity points at a
// candidate). Distinct gold tint so the eye separates it from drawAim
// (which marks the cursor's nearest cluster).
function drawFlickPreview(fromX, fromY, toX, toY, color) {
  const dx = toX - fromX, dy = toY - fromY;
  const len = Math.hypot(dx, dy);
  if (len < 30) return;
  const t = performance.now();
  ctx.save();
  // Thin dashed line in cluster color
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.55;
  ctx.lineWidth = 1.6;
  ctx.setLineDash([3, 7]);
  ctx.lineDashOffset = -((t / 36) % 10);
  ctx.beginPath();
  ctx.moveTo(fromX, fromY);
  ctx.lineTo(toX, toY);
  ctx.stroke();
  ctx.setLineDash([]);
  // Target reticle: outer ring + crosshair tick marks
  ctx.globalAlpha = 0.85;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(toX, toY, 22, 0, Math.PI * 2);
  ctx.stroke();
  // Crosshair ticks
  ctx.beginPath();
  ctx.moveTo(toX - 26, toY); ctx.lineTo(toX - 18, toY);
  ctx.moveTo(toX + 18, toY); ctx.lineTo(toX + 26, toY);
  ctx.moveTo(toX, toY - 26); ctx.lineTo(toX, toY - 18);
  ctx.moveTo(toX, toY + 18); ctx.lineTo(toX, toY + 26);
  ctx.stroke();
  // Small "FLICK" label above the reticle
  ctx.globalAlpha = 0.85;
  ctx.fillStyle = color;
  ctx.font = "600 9px 'JetBrains Mono', monospace";
  ctx.textAlign = "center";
  ctx.fillText("FLICK ->", toX, toY - 30);
  ctx.textAlign = "left";
  ctx.restore();
  ctx.globalAlpha = 1;
}

function drawAim(from, to, color, opacity = 1) {
  const dx = to.x - from.x, dy = to.y - from.y;
  const len = Math.hypot(dx, dy);
  if (len < 8) return;
  const t = performance.now();
  ctx.save();
  ctx.globalAlpha = 0.75 * opacity;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.2;
  ctx.setLineDash([7, 7]);
  ctx.lineDashOffset = -((t / 28) % 14);
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(to.x, to.y);
  ctx.stroke();
  ctx.setLineDash([]);
  // Pulsing ring at target
  const p = 0.5 + 0.5 * Math.sin(t / 220);
  ctx.globalAlpha = (0.4 + 0.4 * p) * opacity;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(to.x, to.y, 14 + 5 * p, 0, Math.PI * 2);
  ctx.stroke();
  ctx.globalAlpha = (0.15 + 0.15 * p) * opacity;
  ctx.beginPath();
  ctx.arc(to.x, to.y, 24 + 9 * p, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
  ctx.globalAlpha = 1;
}

// Flight ghosts — a small fading file-card that animates from the drop
// point to the destination cluster center, leaving a trail. Visual only;
// the move/trash dispatch has already committed by the time this is spawned.
const Flights = {
  items: [],
  push(opts) {
    this.items.push({
      file: opts.file, color: opts.color,
      x: opts.x, y: opts.y,
      tx: opts.tx, ty: opts.ty,
      startT: performance.now(),
      life: opts.life || 420,
    });
  },
  update(_dtMs) {
    const now = performance.now();
    this.items = this.items.filter(f => now - f.startT < f.life);
    for (const f of this.items) {
      // Exponential ease toward the target; ~85% of distance per ~6 frames.
      f.x = f.x + (f.tx - f.x) * 0.20;
      f.y = f.y + (f.ty - f.y) * 0.20;
      if (Math.random() < 0.8) Particles.trail(f.x, f.y, f.color);
    }
  },
  render() {
    const now = performance.now();
    for (const f of this.items) {
      const t = (now - f.startT) / f.life;
      const a = Math.max(0, 1 - t * t);
      ctx.globalAlpha = a;
      const w = 84, h = 24;
      ctx.fillStyle = "rgba(0,0,0,0.85)";
      fillRound(f.x - w / 2, f.y - h / 2, w, h, 6);
      ctx.strokeStyle = f.color;
      ctx.lineWidth = 1;
      strokeRound(f.x - w / 2 + 0.5, f.y - h / 2 + 0.5, w - 1, h - 1, 6);
      ctx.fillStyle = f.color;
      ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      // Iter 513: ellipsis on flight ghost label name truncation
      // (was hard 12-char slice).
      const _fl = f.file || "·";
      const _fls = _fl.length > 12 ? _fl.slice(0, 11) + "…" : _fl;
      ctx.fillText(_fls, f.x, f.y + 3);
      ctx.textAlign = "left";
      ctx.globalAlpha = 1;
    }
  },
};

// Concentric ring shockwave -- emitted at the drop point and at the receiving
// cluster center on every dispatch. Pure visual polish, no input or state.
const Shockwave = {
  items: [],
  push(x, y, color, opts = {}) {
    this.items.push({
      x, y, color,
      startT: performance.now(),
      life: opts.life || 520,
      r0: opts.r0 || 6,
      r1: opts.r1 || 90,
      width: opts.width || 2.5,
    });
  },
  update(_dt) {
    const now = performance.now();
    this.items = this.items.filter(s => now - s.startT < s.life);
  },
  render() {
    const now = performance.now();
    for (const s of this.items) {
      const t = (now - s.startT) / s.life;
      const r = s.r0 + (s.r1 - s.r0) * (1 - Math.pow(1 - t, 3));
      const a = Math.max(0, 1 - t);
      ctx.globalAlpha = a * 0.85;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width * (1 - 0.4 * t);
      ctx.beginPath();
      ctx.arc(s.x, s.y, r, 0, Math.PI * 2);
      ctx.stroke();
      // Inner faint rim for depth
      ctx.globalAlpha = a * 0.35;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(s.x, s.y, r * 0.72, 0, Math.PI * 2);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  },
};

// Cluster-to-cluster pulses. Every successful move dispatch spawns one of
// these; it travels along the line between source and destination cluster
// in whichever 3D mode is active, leaving a glowing trail. The faint
// persistent lines between cluster pairs (drawn by drawClusterPulses) read
// like a network/data-flow diagram.
const Pulses = {
  items: [],            // {from, to, startT, life}
  push(fromCluster, toCluster) {
    if (!fromCluster || !toCluster || fromCluster === toCluster) return;
    if (fromCluster.kind === "trash" || toCluster.kind === "trash") return;
    this.items.push({
      from: fromCluster, to: toCluster,
      startT: performance.now(), life: 900,
    });
    if (this.items.length > 24) this.items.shift();
  },
  // age01 for a (from,to) pair: 0 = just fired, 1 = expired. -1 = no active.
  activityAge(a, b) {
    let best = -1;
    const now = performance.now();
    for (const p of this.items) {
      if ((p.from === a && p.to === b) || (p.from === b && p.to === a)) {
        const t = (now - p.startT) / p.life;
        if (t > 1) continue;
        if (best < 0 || t < best) best = t;
      }
    }
    return best;
  },
  update(_dt) {
    const now = performance.now();
    this.items = this.items.filter(p => now - p.startT < p.life);
  },
  // Render. project: function([x,y,z]) -> {x,y,...} (Orbit or Topo project).
  // posFor: function(cluster) -> [x,y,z]. Different per mode.
  renderConnections(project, posFor) {
    // Pairs (non-trash). Drawn once each with brightness boosted by any
    // active pulse on that pair.
    const live = CLUSTER_DEFS.filter(c => c.kind !== "trash");
    ctx.save();
    for (let i = 0; i < live.length; i++) {
      for (let j = i + 1; j < live.length; j++) {
        const a = project(posFor(live[i]));
        const b = project(posFor(live[j]));
        const age = this.activityAge(live[i], live[j]);
        const baseAlpha = 0.18;
        const boost = (age < 0) ? 0 : (1 - age) * 0.55;
        ctx.strokeStyle = "rgba(124, 214, 255," + (baseAlpha + boost).toFixed(3) + ")";
        ctx.lineWidth = (age < 0) ? 0.6 : 1.2;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }
    ctx.restore();
  },
  renderPulses(project, posFor) {
    const now = performance.now();
    for (const p of this.items) {
      const t = (now - p.startT) / p.life;
      if (t < 0 || t > 1) continue;
      const a = project(posFor(p.from));
      const b = project(posFor(p.to));
      // Ease-out so the pulse decelerates as it lands.
      const k = 1 - Math.pow(1 - t, 2);
      const x = a.x + (b.x - a.x) * k;
      const y = a.y + (b.y - a.y) * k;
      // Trail: a short tail behind the dot.
      const tailLen = 22;
      const ux = b.x - a.x, uy = b.y - a.y;
      const mag = Math.hypot(ux, uy) || 1;
      const tx = x - (ux / mag) * tailLen;
      const ty = y - (uy / mag) * tailLen;
      const grad = ctx.createLinearGradient(tx, ty, x, y);
      grad.addColorStop(0, "rgba(124, 214, 255, 0.0)");
      grad.addColorStop(1, p.to.color);
      ctx.strokeStyle = grad;
      ctx.lineWidth = 2.4;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(tx, ty);
      ctx.lineTo(x, y);
      ctx.stroke();
      // Head dot
      ctx.fillStyle = p.to.color;
      ctx.beginPath();
      ctx.arc(x, y, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.lineCap = "butt";
  },
};

// Small floating nameplate that appears next to whichever cluster the
// active hand is pointing at. Closes the info gap in Orbit / Topo where
// a cluster is an abstract sphere with no quick "what's inside" preview.
function drawClusterTooltip(x, y, cluster, opts = {}) {
  if (!cluster) return;
  const offsetX = opts.offsetX ?? 32;
  const offsetY = opts.offsetY ?? -22;
  const tx = x + offsetX, ty = y + offsetY;
  ctx.font = "11px 'JetBrains Mono', monospace";
  const nameStr = cluster.name.toUpperCase();
  const subStr = (cluster.kind === "trash")
    ? "drop -> two-hand confirm"
    : clusterCountSubtitle(cluster);
  const nameW = ctx.measureText(nameStr).width;
  const subW = ctx.measureText(subStr).width;
  const w = Math.max(nameW, subW) + 28;
  const h = 40;
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.6)";
  ctx.shadowBlur = 12;
  ctx.fillStyle = "rgba(8, 10, 16, 0.94)";
  fillRound(tx, ty, w, h, 6);
  ctx.restore();
  ctx.strokeStyle = cluster.color;
  ctx.lineWidth = 1.2;
  strokeRound(tx + 0.5, ty + 0.5, w - 1, h - 1, 6);
  // Pointer notch on the left edge so the eye reads which cluster this points to.
  ctx.fillStyle = "rgba(8, 10, 16, 0.94)";
  ctx.beginPath();
  ctx.moveTo(tx, ty + h * 0.5 - 4);
  ctx.lineTo(tx - 6, ty + h * 0.5);
  ctx.lineTo(tx, ty + h * 0.5 + 4);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = cluster.color;
  ctx.beginPath();
  ctx.moveTo(tx, ty + h * 0.5 - 4);
  ctx.lineTo(tx - 6, ty + h * 0.5);
  ctx.lineTo(tx, ty + h * 0.5 + 4);
  ctx.stroke();
  // Text
  ctx.fillStyle = cluster.color;
  ctx.font = "600 11px 'JetBrains Mono', monospace";
  ctx.fillText(nameStr, tx + 12, ty + 16);
  ctx.fillStyle = "#888";
  ctx.font = "10px 'JetBrains Mono', monospace";
  ctx.fillText(subStr, tx + 12, ty + 32);
}

// Floating +/- delta badges on dispatch. When a file lands at a cluster a
// "+N" rises above the cluster center and fades; when it leaves the source,
// a "-N" does the same. Reads like a balance change in a sci-fi readout.
// The badge target is resolved lazily each frame (a cluster's projected
// position drifts as the camera moves in Orbit / Topo).
const DeltaBadges = {
  items: [],     // {cluster, delta, startT, life}
  push(cluster, delta) {
    if (!cluster || !delta) return;
    this.items.push({
      cluster, delta,
      startT: performance.now(), life: 900,
    });
  },
  // Resolve a screen-space center for a cluster, in whichever mode is
  // active. Caller passes a function so this module stays mode-agnostic.
  render(resolveCenter) {
    const now = performance.now();
    this.items = this.items.filter(b => now - b.startT < b.life);
    for (const b of this.items) {
      const c = resolveCenter(b.cluster);
      if (!c) continue;
      const t = (now - b.startT) / b.life;
      const a = 1 - t * t;
      const dy = -40 * (1 - Math.pow(1 - t, 2));
      const x = c.x, y = c.y - 28 + dy;
      const label = (b.delta > 0 ? "+" : "") + b.delta;
      const col = b.delta > 0 ? "#a0ff7c" : "#ff7c8a";
      ctx.save();
      ctx.globalAlpha = a;
      ctx.shadowColor = col;
      ctx.shadowBlur = 12;
      ctx.fillStyle = col;
      ctx.font = "600 18px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(label, x, y);
      ctx.textAlign = "left";
      ctx.restore();
    }
  },
};

// Live FPS sparkline. Reads the smoothed `fps` from the main loop into a
// 60-sample ring; renders an 80x14 chart in the top HUD strip with color
// coded by health (green > 50, yellow > 30, red below).
const FpsChart = {
  samples: new Array(60).fill(0),
  idx: 0,
  push(v) {
    this.samples[this.idx] = v;
    this.idx = (this.idx + 1) % this.samples.length;
  },
  _color(v) {
    if (v >= 50) return "#a0ff7c";
    if (v >= 30) return "#ffd07c";
    return "#ff7c8a";
  },
  render() {
    // Place to the right of the Stats pill, same row (y=102).
    const x = 240, y = 102, w = 96, h = 22;
    ctx.fillStyle = "rgba(0,0,0,0.55)";
    fillRound(x, y, w, h, 5);
    ctx.strokeStyle = "rgba(124, 214, 255, 0.25)";
    ctx.lineWidth = 1;
    strokeRound(x + 0.5, y + 0.5, w - 1, h - 1, 5);
    // Latest sample for the numeric readout
    const latest = this.samples[(this.idx - 1 + this.samples.length) % this.samples.length] || 0;
    const col = this._color(latest);
    ctx.fillStyle = col;
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.fillText("FPS", x + 8, y + 14);
    ctx.fillStyle = "#dcdcdc";
    ctx.fillText(latest.toFixed(0).padStart(2, " "),
                 x + 30, y + 14);
    // Sparkline area: right 60% of the pill.
    const sx = x + 50, sy = y + 4, sw = w - 56, sh = h - 8;
    const peak = 60; // y scale, 60fps is full height
    ctx.strokeStyle = col;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < this.samples.length; i++) {
      const j = (this.idx + i) % this.samples.length;
      const v = Math.max(0, Math.min(peak, this.samples[j]));
      const px = sx + (i / (this.samples.length - 1)) * sw;
      const py = sy + sh - (v / peak) * sh;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
  },
};

// Session stats: live counters of what the user has done since the page
// loaded. Tucked under the top HUD bar, just inside the top-left tactical
// bracket. Reads like a situational-awareness display.
const Stats = {
  startT: performance.now(),
  moves: 0,
  trashed: 0,
  undos: 0,
  // Iter 349: paint stroke count — bumped on the rising edge of a
  // new stroke in PaintMode.update so PT can sit alongside MV/TR/UN.
  paintStrokes: 0,
  bump(kind, n = 1) {
    if (kind === "move")  this.moves        += n;
    if (kind === "trash") this.trashed      += n;
    if (kind === "undo")  this.undos        += n;
    if (kind === "paint") this.paintStrokes += n;
  },
  _uptime() {
    const s = Math.floor((performance.now() - this.startT) / 1000);
    // Iter 434: roll over to 'XhYYm' past the 1-hour mark instead of
    // letting 'MMM:SS' bloat the pill (parity w/ cv2).
    if (s < 3600) {
      const mm = String(Math.floor(s / 60)).padStart(2, "0");
      const ss = String(s % 60).padStart(2, "0");
      return mm + ":" + ss;
    }
    const hh = Math.floor(s / 3600);
    const mm = String(Math.floor((s % 3600) / 60)).padStart(2, "0");
    return hh + "h" + mm + "m";
  },
  render() {
    // Sit just below the top tactical bracket, inside it.
    const x = 32, y = 102, h = 22;
    // Iter 435: thousand-separator on large counts so "1,234 moves"
    // reads at a glance (parity w/ cv2). toLocaleString() handles
    // the user's locale separator (comma vs period) for free.
    const _fmt = (n) => (typeof n === "number"
      ? n.toLocaleString()
      : n);
    const cells = [
      ["MV",  _fmt(this.moves),   "#a0ff7c"],
      ["TR",  _fmt(this.trashed), "#ff7c8a"],
      ["UN",  _fmt(this.undos),   "#ffd07c"],
    ];
    // Iter 350: Z (pending undo depth) — only when stack is non-
    // empty, matching cv2's Z cell. Tells the user how many more
    // undo presses are queued up so they can plan a bulk Shift+Z.
    if (UndoStack && UndoStack.items && UndoStack.items.length > 0) {
      cells.push(["Z", _fmt(UndoStack.items.length), "#a0ff7c"]);
    }
    // Iter 349: PT cell only when the user has drawn this session
    // so the pill stays compact for non-paint workflows.
    if (this.paintStrokes > 0) {
      cells.push(["PT", _fmt(this.paintStrokes), "#fac85a"]);
    }
    cells.push(["⌚", this._uptime(), "#7cd6ff"]);
    ctx.save();
    ctx.font = "10px 'JetBrains Mono', monospace";
    // Measure width
    let totalW = 0;
    const widths = cells.map(([k, v]) => {
      const t = k + " " + v;
      const w = ctx.measureText(t).width + 18;
      totalW += w;
      return w;
    });
    // Background pill
    ctx.fillStyle = "rgba(0,0,0,0.55)";
    fillRound(x, y, totalW + 6, h, 5);
    ctx.strokeStyle = "rgba(124, 214, 255, 0.25)";
    ctx.lineWidth = 1;
    strokeRound(x + 0.5, y + 0.5, totalW + 5, h - 1, 5);
    let cx = x + 10;
    for (let i = 0; i < cells.length; i++) {
      const [k, v, col] = cells[i];
      const t = k + " " + v;
      ctx.fillStyle = col;
      ctx.fillText(k, cx, y + 14);
      ctx.fillStyle = "#dcdcdc";
      ctx.fillText(String(v), cx + ctx.measureText(k + " ").width, y + 14);
      cx += widths[i];
    }
    ctx.restore();
  },
};

// Persistent record of the last N successful ops, visible top-right under
// the mode badges. Toasts fade fast; this feed sticks around for 30s so the
// user can scan back through what just happened.
const ActivityLog = {
  // The live "render" cap stays at 6 so the on-screen panel is unchanged
  // (Iter 14). The persisted history holds up to LOG_CAP items in
  // localStorage so a fresh page load can still surface what happened
  // last session.
  RENDER_CAP: 6,
  LOG_CAP: 50,
  items: [],            // {fromName, toName, files, ts, kind}
  init() {
    try {
      const raw = Prefs.get("activityLog", null);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        this.items = parsed.slice(0, this.LOG_CAP);
      }
    } catch {}
  },
  _persist() {
    try {
      // Keep up to LOG_CAP entries on disk. Render still slices to 6.
      Prefs.set("activityLog",
                JSON.stringify(this.items.slice(0, this.LOG_CAP)));
    } catch {}
  },
  push(fromName, toName, files, kind = "move") {
    this.items.unshift({ fromName, toName, files, ts: Date.now(), kind });
    if (this.items.length > this.LOG_CAP) this.items.length = this.LOG_CAP;
    this._persist();
  },
  render() {
    const now = Date.now();
    // Cap the on-screen rows so a deep persisted history doesn't paint
    // dozens of items at once.
    const allLive = this.items.filter(it => (now - it.ts) < 30000);
    const live = allLive.slice(0, this.RENDER_CAP);
    const x2 = W - 28, y0 = 78, rowH = 22, gap = 4, width = 280;
    for (let i = 0; i < live.length; i++) {
      const it = live[i];
      const age = (now - it.ts) / 30000;
      const a = Math.max(0.15, 1 - age * age);
      const y = y0 + i * (rowH + gap);
      const trashStyle = it.kind === "trash";
      ctx.globalAlpha = a;
      ctx.fillStyle = trashStyle ? "rgba(40, 12, 16, 0.85)" : "rgba(8, 12, 18, 0.78)";
      fillRound(x2 - width, y, width, rowH, 5);
      // Iter 363: tint rim with destination cluster color so the
      // activity row reads as "went to archive" vs "went to keep"
      // at a glance. Parity w/ cv2 362. Falls back to the original
      // faint white when toName isn't a known cluster (e.g., legacy
      // "source-copy" entries).
      let rimStyle = trashStyle
        ? "rgba(255, 124, 138, 0.35)"
        : "rgba(255,255,255,0.10)";
      if (!trashStyle) {
        const dstC = CLUSTER_DEFS.find(c => c.name === it.toName);
        if (dstC && dstC.color && dstC.color.length === 7
            && dstC.color[0] === "#") {
          const r = parseInt(dstC.color.slice(1, 3), 16);
          const g = parseInt(dstC.color.slice(3, 5), 16);
          const b = parseInt(dstC.color.slice(5, 7), 16);
          if (!Number.isNaN(r)) rimStyle = `rgba(${r},${g},${b},0.45)`;
        }
      }
      ctx.strokeStyle = rimStyle;
      ctx.lineWidth = 1;
      strokeRound(x2 - width + 0.5, y + 0.5, width - 1, rowH - 1, 5);
      const ageStr = Math.floor((now - it.ts) / 1000) + "s";
      const fLabel = (it.files.length > 1)
        ? it.files.length + " files"
        : (it.files[0] || "");
      // Iter 365: include source cluster in the arrow so the row reads
      // "archive → trash" vs "source → trash" at a glance. Parity w/
      // cv2 364. Long cluster names get a soft truncation so the right
      // segment doesn't crowd the filename label on the left.
      const _fromShort = (it.fromName || "?").length > 9
        ? (it.fromName || "?").slice(0, 8) + "~"
        : (it.fromName || "?");
      const arrow = trashStyle
        ? _fromShort + " → trash"
        : _fromShort + " → " + it.toName;
      ctx.fillStyle = trashStyle ? "#ff9aa3" : "#dcdcdc";
      ctx.font = "10px 'JetBrains Mono', monospace";
      // Iter 379: ellipsis on truncation (parity w/ cv2 — previously
      // a hard 20-char slice that left names looking arbitrarily
      // chopped, e.g., "veryLongFileNameWit").
      const fLabelShort = fLabel.length > 20
        ? fLabel.slice(0, 19) + "…"
        : fLabel;
      ctx.fillText(fLabelShort, x2 - width + 10, y + 15);
      ctx.fillStyle = "#888";
      ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.fillText(arrow + "  " + ageStr, x2 - 10, y + 15);
      ctx.textAlign = "left";
      ctx.globalAlpha = 1;
    }
    // Iter 407: '+N more' caption when the live feed has more recent
    // ops than the on-screen RENDER_CAP. Tells the user activity is
    // genuinely busy rather than letting the cap silently hide the
    // tail. Skipped when nothing's hidden so the panel stays tight.
    if (allLive.length > this.RENDER_CAP) {
      const hidden = allLive.length - this.RENDER_CAP;
      const yMore = y0 + this.RENDER_CAP * (rowH + gap) + 4;
      ctx.fillStyle = "#666";
      ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.fillText("+ " + hidden + " more recent op"
                   + (hidden === 1 ? "" : "s"),
                   x2 - 10, yMore + 8);
      ctx.textAlign = "left";
    }
  },
};

// Undo stack — last N reversible dispatches.
const UndoStack = {
  items: [],            // {from, to, files, kind}  from/to are CLUSTER refs (live)
  push(from, to, files, kind = "move") {
    this.items.push({ from, to, files: files.slice(), kind });
    // Iter 142: align cap with cv2 _UNDO_CAP=20 so both tracks honour the
    // same depth.  Previously 10, which got hit easily during demos.
    if (this.items.length > 20) this.items.shift();
  },
  pop() { return this.items.pop() || null; },
  size() { return this.items.length; },
};

async function undoLast() {
  const op = UndoStack.pop();
  if (!op) {
    Toasts.push("nothing to undo", "#888", 1200);
    SFX.click();
    return;
  }
  SFX.undo();
  Stats.bump("undo");
  if (op.kind === "trash") {
    // Visual: put back into source cluster. Disk: move from trash subdir back.
    const trashCluster = CLUSTER_DEFS.find(c => c.kind === "trash");
    // Iter 411: pre-sum bytes from trash before meta-transfer rekeys
    // entries. Same byte-context as the move-undo path below.
    let _trBytes = 0;
    let _trBytesOK = true;
    for (const _f of op.files) {
      const _m = trashCluster
        ? _META.get(trashCluster.name + "/" + _f)
        : null;
      if (_m && _m.size != null) _trBytes += _m.size;
      else { _trBytesOK = false; break; }
    }
    for (const f of op.files) {
      if (!op.from.files.includes(f)) op.from.files.push(f);
      // Iter 285: flash the restored row blue so the user sees WHICH
      // file just came back (the toast names them but the row needs
      // its own visual anchor for batch undos).
      try { _flashUndoRow(op.from, f); } catch (_) {}
      // Iter 334: meta transfer trash → op.from (mirror of armTrash
      // forward path which sends meta to trash).
      if (trashCluster) _metaTransferOnMove(trashCluster, op.from, f);
    }
    flashCluster(op.from);
    const _trSuffix = (_trBytesOK && _trBytes > 0)
      ? " (" + formatSize(_trBytes) + ")"
      : "";
    // Iter 468: append "+N queued" when stack still has ops after
    // this pop so user can plan a bulk Shift+Z bail-out without
    // scanning Stats Z cell. Silent on the last undo (no clutter).
    const _qd = UndoStack.items.length > 0
      ? "  · +" + UndoStack.items.length + " queued" : "";
    Toasts.push("undo: restored " + op.files.length + " from trash"
                + _trSuffix + _qd,
                op.from.color);
    ActivityLog.push("trash", op.from.name, op.files, "move");
    if (WS.handle) enqueueOp("undo-trash", async () => {
      for (const f of op.files) {
        try { await moveFileFS(WS.subs.trash, WS.subs[op.from.name], f); }
        catch (e) { /* file may have been emptied; visual is authoritative */ }
      }
    });
  } else {
    // Reverse a move: dst -> src
    // Iter 411: pre-sum bytes BEFORE _metaTransferOnMove rekeys
    // entries from op.to → op.from. Matches the rest of the
    // destructive/move-action byte-context arc (401, 402, 405,
    // 406, 410). Skipped (no suffix) on any missing meta entry.
    let _restoreBytes = 0;
    let _restoreBytesOK = true;
    for (const _f of op.files) {
      const _m = _META.get(op.to.name + "/" + _f);
      if (_m && _m.size != null) _restoreBytes += _m.size;
      else { _restoreBytesOK = false; break; }
    }
    for (const f of op.files) {
      op.to.files = op.to.files.filter(x => x !== f);
      if (!op.from.files.includes(f)) op.from.files.push(f);
      // Iter 285: flash the restored row blue (matches the trash-undo
      // path above).
      try { _flashUndoRow(op.from, f); } catch (_) {}
      // Iter 334: mirror the meta transfer (forward move sent it
      // op.from → op.to; undo sends it back the other way).
      _metaTransferOnMove(op.to, op.from, f);
    }
    flashCluster(op.from);
    const _rbSuffix = (_restoreBytesOK && _restoreBytes > 0)
      ? " (" + formatSize(_restoreBytes) + ")"
      : "";
    // Iter 468: same "+N queued" tail as the trash-undo branch above.
    const _qd = UndoStack.items.length > 0
      ? "  · +" + UndoStack.items.length + " queued" : "";
    Toasts.push("undo: " + (op.files.length > 1 ? op.files.length + " files" : op.files[0]) +
                "  ->  " + op.from.name + _rbSuffix + _qd,
                op.from.color);
    ActivityLog.push(op.to.name, op.from.name, op.files, "move");
    if (WS.handle) enqueueOp("undo-move", async () => {
      for (const f of op.files) {
        try { await realMove(op.to.name, op.from.name, f); } catch (e) {}
      }
    });
  }
  // Some modes need their derived node lists rebuilt after a cluster mutation.
  if (Orbit.initialized) Orbit.rebuildNodes();
  if (Topo.initialized)  Topo.rebuildNodes();
}

// Cluster flash registry — set when something just landed there.
const ClusterFlash = new Map();   // cluster -> expire-at ms
function flashCluster(c, ms = 700) { ClusterFlash.set(c, performance.now() + ms); }
function flashFrac(c) {
  const t = ClusterFlash.get(c);
  if (!t) return 0;
  const left = t - performance.now();
  if (left <= 0) { ClusterFlash.delete(c); return 0; }
  return left / 700;
}

// Color by file extension (matches air_control.py EXT_COLORS).
const _EXT_COLORS = {
  PY:  "#a0ff7c",  JS:  "#a0ff7c",  TS:  "#a0ff7c",
  PDF: "#ff7c8a",  DOC: "#ff7c8a",  DOCX:"#ff7c8a",
  MD:  "#dcdcdc",  TXT: "#dcdcdc",  LOG: "#dcdcdc",
  JPG: "#ffd07c",  JPEG:"#ffd07c",  PNG: "#ffd07c",  GIF: "#ffd07c",  WEBP:"#ffd07c",
  MP3: "#ff9a7c",  WAV: "#ff9a7c",  FLAC:"#ff9a7c",
  MP4: "#d07cff",  MOV: "#d07cff",  AVI: "#d07cff",  WEBM:"#d07cff",
  ZIP: "#ffb47c",  RAR: "#ffb47c",  "7Z": "#ffb47c",
  JSON:"#7cd6ff",  YAML:"#7cd6ff",  YML: "#7cd6ff",  CSV: "#7cd6ff",
  HTML:"#ff7cd6",  CSS: "#ff7cd6",
};
function EXT_COLOR(ext) {
  return _EXT_COLORS[String(ext || "").toUpperCase()] || "#9a9aae";
}

// ============================================================ pinch state
const Pinch = {
  on: { L: false, R: false },
  update(label, lms) {
    if (!lms) { this.on[label] = false; return false; }
    const r = pinchRatio(lms);
    if (this.on[label]) {
      if (r > 0.62) this.on[label] = false;
    } else {
      if (r < 0.48) this.on[label] = true;
    }
    return this.on[label];
  },
};

// ============================================================ face toggles
// Three independent face overlays toggled by keys (matches air_control.py):
//   I  -> iron-man helmet drawn from face_mesh landmarks
//   P  -> privacy mosaic over the face bbox
//   S  -> style mode: neon face mesh + hand bloom + vignette + scanline
// Iron-man and privacy are mutually exclusive (both cover the face).
// Face-overlay toggle state. Restored from Prefs so the user's last choice
// of I / P / S survives reloads (Iter 93). iron + privacy are mutually
// exclusive at toggle time; defensive code picks iron if both saved on.
const Face = {
  iron:    Prefs.get("face_iron",    "false") === "true",
  privacy: Prefs.get("face_privacy", "false") === "true",
  style:   Prefs.get("face_style",   "false") === "true",
};
if (Face.iron && Face.privacy) Face.privacy = false;

// ============================================================ hand classify
// Per-hand confidence from the latest detector result. Indexed by L/R after
// the same mirrored-x classification as classifyHands. drawHandDebug reads
// these to surface detection quality in the bottom HUD strip.
const HandConf = { L: 0, R: 0 };

function classifyHands(lmsArr, handednessArr) {
  const out = { L: null, R: null };
  HandConf.L = 0; HandConf.R = 0;
  if (!lmsArr || !lmsArr.length) return out;
  // Iter 241: same three-filter gate as cv2 Iter 240. MediaPipe Hands
  // sometimes fits a 21-point skeleton to a face or skin-tone cluster
  // with no real hand present, producing a ghost that floats on screen.
  //   score    : >= 0.80 (real hands score 0.85+)
  //   span     : wrist (0) -> middle-MCP (9) >= 0.07 of frame width
  //              in normalized coords (real hands at typical webcam
  //              distance span well over that)
  //   geometry : middle-finger tip (12) must lie along (or past) the
  //              wrist->MCP palm axis. Negative dot = folded skeleton.
  const MIN_SCORE = 0.80;
  const MIN_SPAN_NORM = 0.07;
  // Higher mirrored-x = farther right on screen = user's right hand.
  const entries = [];
  for (let i = 0; i < lmsArr.length; i++) {
    const l = lmsArr[i];
    if (!l || l.length < 13) continue;
    const h = handednessArr && handednessArr[i] && handednessArr[i][0];
    const score = (h && h.score) || 0;
    if (score < MIN_SCORE) continue;
    const wx = l[0].x, wy = l[0].y;
    const mx_l = l[9].x, my = l[9].y;
    const tx = l[12].x, ty = l[12].y;
    const span = Math.hypot(mx_l - wx, my - wy);
    if (span < MIN_SPAN_NORM) continue;
    const ax = mx_l - wx, ay = my - wy;
    const dx = tx - wx,   dy = ty - wy;
    if ((ax * dx + ay * dy) < 0) continue;
    entries.push({ l, mx: 1 - wx, score });
  }
  entries.sort((a, b) => a.mx - b.mx);
  if (entries.length === 1) {
    const lab = entries[0].mx < 0.5 ? "L" : "R";
    out[lab] = entries[0].l;
    HandConf[lab] = entries[0].score;
  } else if (entries.length >= 2) {
    out.L = entries[0].l;       HandConf.L = entries[0].score;
    out.R = entries[1].l;       HandConf.R = entries[1].score;
  }
  return out;
}

// ============================================================ sfx
// Synthesized UI sounds via WebAudio -- zero external assets. AudioContext is
// lazy-initialised on the first user gesture so browsers don't suspend it.
// All sounds are short (<200ms) and routed through a master gain so the user
// can mute with '/' (slash) at any time.
const SFX = {
  ctx: null,
  master: null,
  muted: Prefs.get("muted", "false") === "true",
  _ensure() {
    if (this.ctx) return this.ctx;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return null;
      this.ctx = new Ctx();
      this.master = this.ctx.createGain();
      this.master.gain.value = 0.18;
      this.master.connect(this.ctx.destination);
    } catch (e) { this.ctx = null; }
    return this.ctx;
  },
  _tone({ freq = 440, dur = 0.12, vol = 0.3, type = "sine",
          attack = 0.005, release = 0.08, slideTo = null }) {
    if (this.muted) return;
    const ctx = this._ensure();
    if (!ctx) return;
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.type = type;
    o.frequency.setValueAtTime(freq, ctx.currentTime);
    if (slideTo != null) {
      o.frequency.exponentialRampToValueAtTime(
        Math.max(20, slideTo), ctx.currentTime + dur);
    }
    g.gain.setValueAtTime(0.0001, ctx.currentTime);
    g.gain.linearRampToValueAtTime(vol, ctx.currentTime + attack);
    g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + dur + release);
    o.connect(g).connect(this.master);
    o.start();
    o.stop(ctx.currentTime + dur + release + 0.02);
  },
  _noise({ dur = 0.18, vol = 0.18, bandFreq = 900, q = 5, slideTo = null }) {
    if (this.muted) return;
    const ctx = this._ensure();
    if (!ctx) return;
    // Short noise buffer fed through a bandpass filter.
    const len = Math.floor(ctx.sampleRate * dur);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const bp = ctx.createBiquadFilter();
    bp.type = "bandpass";
    bp.frequency.setValueAtTime(bandFreq, ctx.currentTime);
    bp.Q.value = q;
    if (slideTo != null) {
      bp.frequency.exponentialRampToValueAtTime(
        Math.max(80, slideTo), ctx.currentTime + dur);
    }
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, ctx.currentTime);
    g.gain.linearRampToValueAtTime(vol, ctx.currentTime + 0.008);
    g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + dur);
    src.connect(bp).connect(g).connect(this.master);
    src.start();
    src.stop(ctx.currentTime + dur + 0.02);
  },
  // Public effect API ------------------------------------------------
  pinch() { this._tone({ freq: 720, dur: 0.04, vol: 0.18, type: "square", release: 0.04 }); },
  // Base drop is a noise sweep + low sine thump. Multi-file dispatches
  // (n > 1) layer a higher harmonic + slightly longer noise so a stack of
  // five files lands with more weight than a single one. Clamps the
  // perceived intensity at ~8 files so audio doesn't overflow.
  drop(n = 1) {
    const k = Math.min(8, Math.max(1, n));
    const scale = (k - 1) / 7;                // 0..1 across 1..8 files
    const noiseDur = 0.18 + 0.10 * scale;
    const noiseVol = 0.20 + 0.06 * scale;
    this._noise({ dur: noiseDur, vol: noiseVol, bandFreq: 1400, slideTo: 380 });
    this._tone({ freq: 220, dur: 0.10, vol: 0.10, type: "sine",
                 slideTo: 90, release: 0.10 });
    if (k > 1) {
      // Extra harmonic that rises with file count.
      const harmFreq = 440 + 80 * scale;
      this._tone({ freq: harmFreq, dur: 0.10 + 0.06 * scale,
                   vol: 0.06 + 0.06 * scale, type: "triangle",
                   slideTo: harmFreq * 0.5, release: 0.10 });
    }
  },
  click() { this._tone({ freq: 880, dur: 0.025, vol: 0.20, type: "triangle", release: 0.03 }); },
  undo()  { this._tone({ freq: 520, dur: 0.07, vol: 0.18, type: "sine", release: 0.06 });
            setTimeout(() => this._tone({ freq: 392, dur: 0.10, vol: 0.18, type: "sine", release: 0.10 }), 70); },
  trash() { this._noise({ dur: 0.32, vol: 0.22, bandFreq: 600, slideTo: 110, q: 8 }); },
  modeSwitch() { this._tone({ freq: 660, dur: 0.05, vol: 0.16, type: "triangle", slideTo: 880 }); },
  // Workspace armed: 3-note ascending arpeggio (C5 / E5 / G5).
  // Played on a successful pickWorkspace so the user gets an unambiguous
  // "real disk ops are now armed" confirmation.
  armed() {
    this._tone({ freq: 523, dur: 0.10, vol: 0.18, type: "triangle", release: 0.08 });
    setTimeout(() => this._tone({ freq: 659, dur: 0.10, vol: 0.18, type: "triangle", release: 0.08 }), 90);
    setTimeout(() => this._tone({ freq: 784, dur: 0.16, vol: 0.20, type: "triangle", release: 0.12 }), 180);
  },
};

// ============================================================ dwell util
class Dwell {
  constructor(ms = 600, radius = 36) { this.ms = ms; this.r = radius;
    this.target = null; this.startT = 0; this.center = null; }
  update(pos, id) {
    const now = performance.now();
    if (id == null || pos == null) {
      this.target = null; this.center = null;
      return { prog: 0, fired: false };
    }
    if (this.target !== id) {
      this.target = id; this.center = pos; this.startT = now;
      return { prog: 0, fired: false };
    }
    if (Math.hypot(pos.x - this.center.x, pos.y - this.center.y) > this.r) {
      this.center = pos; this.startT = now;
      return { prog: 0, fired: false };
    }
    const prog = Math.min(1, (now - this.startT) / this.ms);
    if (prog >= 1) {
      this.target = null;       // arm for next target
      return { prog: 1, fired: true };
    }
    return { prog, fired: false };
  }
}

// ============================================================ top tabs
const MODES = ["FILES", "ORBIT", "TOPO", "PAINT"];
// Restore last active mode (Iter 95). Clamped against MODES.length so a
// stale index from an older build can never crash.
let modeIdx = (() => {
  const raw = parseInt(Prefs.get("modeIdx", "1"), 10);
  return Number.isFinite(raw) && raw >= 0 && raw < MODES.length ? raw : 1;
})();
// Sliding tab indicator (Iter 100). Captures the source/destination tab
// pair at the instant the index changes so drawTabs can animate a 3px
// cyan glow bar from old to new over ~280ms.
const TabSlide = { fromIdx: modeIdx, toIdx: modeIdx, t0: -1, dur: 280 };
function setModeIdx(i) {
  // Iter 442: skip the persisted-write + refresh when target == current
  // (dwell-on-current-tab and rapid auto-jumps were re-entering this
  // and thrashing localStorage with identical writes). Parity w/ cv2.
  if (i === modeIdx) return;
  // Iter 448: clear grab state on the LEAVING mode so a mid-pinch
  // tab switch doesn't leave a dangling carry that re-engages on
  // return at a stale drag position. Covers Files (2D) and Orbit /
  // Topo (3D) grab states.
  try {
    if (typeof Files !== "undefined" && Files.grab) Files.grab = null;
    if (typeof Orbit !== "undefined" && Orbit.grab) Orbit.grab = null;
    if (typeof Topo  !== "undefined" && Topo.grab)  Topo.grab  = null;
  } catch (_) {}
  // Iter 449: also tear down cluster-draw state on mode exit. An
  // armed/in-flight draw belongs to FILES; returning would render a
  // ghost rect over wherever the user navigated to. Parity w/ cv2.
  try {
    if (typeof ClusterDraw !== "undefined"
        && (ClusterDraw.armed || ClusterDraw.drawing)) {
      ClusterDraw.armed = false;
      ClusterDraw.drawing = false;
      ClusterDraw.start = null;
      ClusterDraw.end = null;
      ClusterDraw.drawingHand = null;
    }
  } catch (_) {}
  // Iter 450: cancel lasso + clear hand-off state on mode exit.
  // Re-entering FILES with a lingering armed lasso would let the
  // very next mouse-down trigger a polygon draw the user moved on
  // from; same for the hand-off baton. Parity w/ cv2.
  try {
    if (typeof Lasso !== "undefined") Lasso.cancel();
    if (typeof Files !== "undefined") Files._handoffState = null;
  } catch (_) {}
  TabSlide.fromIdx = modeIdx;
  TabSlide.toIdx = i;
  TabSlide.t0 = performance.now();
  modeIdx = i;
  Prefs.set("modeIdx", i);
  refreshModeHint();
}
const tabDwell = new Dwell(600, 28);
let tabDwellProg = 0;
let tabDwellTarget = null;

function tabRects() {
  const w = 110, h = 36, gap = 10;
  const total = MODES.length * w + (MODES.length - 1) * gap;
  const x0 = W / 2 - total / 2;
  const y0 = 28;
  return MODES.map((n, i) => ({
    name: n,
    x1: x0 + i * (w + gap), y1: y0,
    x2: x0 + i * (w + gap) + w, y2: y0 + h,
    cx: x0 + i * (w + gap) + w / 2, cy: y0 + h / 2,
  }));
}
function updateTabs(hands) {
  // Use pointing index of whichever hand is pointing.
  let pt = null;
  for (const lab of ["R", "L"]) {
    const lms = hands[lab];
    if (lms && isPoint(lms) && !Pinch.on[lab]) {
      pt = lmToScreen(lms, 8);
      break;
    }
  }
  let target = null;
  if (pt) {
    for (let i = 0; i < MODES.length; i++) {
      const t = tabRects()[i];
      if (pt.x >= t.x1 && pt.x <= t.x2 && pt.y >= t.y1 && pt.y <= t.y2) {
        target = i; break;
      }
    }
  }
  const { prog, fired } = tabDwell.update(pt, target);
  tabDwellProg = prog;
  tabDwellTarget = target;
  if (fired && target != null) {
    if (modeIdx !== target) { SFX.modeSwitch(); ModeWipe.fire(); }
    setModeIdx(target);
  }
}

// ============================================================ workspace / FSA
// Real file ops via the File System Access API (Chrome/Edge). Press 'O' to
// pick a workspace directory; we ensure source/archive/keep/trash subdirs
// exist, list them, and replace the demo file list. All subsequent
// move/trash gestures hit the actual disk.
const WS = { handle: null, subs: { source: null, archive: null, keep: null, trash: null } };
let opQueue = Promise.resolve();
function enqueueOp(label, fn) {
  opQueue = opQueue.then(async () => {
    try {
      await fn();
      Toasts.push("disk: " + label + " ok", "#a0ff7c", 1200);
    } catch (err) {
      console.error("[" + label + "]", err);
      const msg = String(err && err.message || err).slice(0, 60);
      Toasts.push("disk " + label + " FAILED: " + msg, "#ff7c8a", 3500);
      statusEl.textContent = label + " failed: " + msg;
    }
  });
  return opQueue;
}

async function pickWorkspace() {
  if (!("showDirectoryPicker" in window)) {
    statusEl.textContent = "browser lacks File System Access (use Chrome/Edge)";
    return;
  }
  try {
    WS.handle = await window.showDirectoryPicker({ mode: "readwrite" });
  } catch (e) {
    if (e.name === "AbortError") return;
    throw e;
  }
  for (const name of ["source", "archive", "keep", "trash"]) {
    WS.subs[name] = await WS.handle.getDirectoryHandle(name, { create: true });
  }
  // Iter 299: materialize backing folders for any user-drawn custom
  // clusters restored from Prefs so refreshClustersFromDisk picks up
  // their contents on this attach.
  await _ensureCustomClusterSubs();
  // Iter 480: reset the auto-lock seeded flag so this fresh workspace
  // attach treats its first applyAutoLock pass as the BOOT scan (no
  // toasts for files that were already locked last session). Without
  // this, every sensitive-ext file in the opened workspace would
  // toast as "newly auto-locked" via Iter 477 even though they were
  // already protected pre-session. Same suppression applied to
  // ejectWorkspace + tryRestoreWorkspace.
  Files._autoLockSeeded = false;
  // If source is empty, seed a few demo files so the user sees something.
  let count = 0;
  for await (const _e of WS.subs.source.values()) { count++; break; }
  if (!count) {
    for (const [n, body] of [
      ["report.txt",  "Quarterly report - web demo"],
      ["notes.md",    "# notes\n\npinch to move, drop to apply"],
      ["photo.jpg",   "(jpg placeholder)"],
      ["code.js",     "console.log('hello from gesture-moved file')"],
      ["design.pdf",  "(pdf placeholder)"]
    ]) {
      const fh = await WS.subs.source.getFileHandle(n, { create: true });
      const w = await fh.createWritable();
      await w.write(body);
      await w.close();
    }
  }
  await refreshClustersFromDisk();
  statusEl.textContent = "ws: " + (WS.handle.name || "/");
  // Iter 206: HUD breadcrumb chip — always visible, switches to the
  // active folder name on attach, reverts to "(demo)" on eject.
  setWorkspaceBadge(WS.handle.name || "/");
  SFX.armed();
  Toasts.push("workspace armed: " + (WS.handle.name || "/"), "#a0ff7c", 1800);
  // Persist for auto-restore on next page load. Best effort; fail-soft.
  IDB.set("ws_handle", WS.handle);
}

// Attempt to silently re-attach to the last-used workspace. Requires that
// the user previously granted persistent permission AND the OS still trusts
// us. queryPermission returns "granted" / "prompt" / "denied"; we only
// auto-restore on "granted". Otherwise the user re-picks via O.
// The exact demo file lists that ship with the page, used to repopulate
// CLUSTER_DEFS when the user ejects a workspace. Frozen at load so a
// previous workspace's files don't bleed into the demo state.
const _DEMO_FILES = {
  source:  ["code.py", "design.pdf", "notes.md", "photo.jpg", "report.txt"],
  archive: [],
  keep:    [],
  trash:   [],
};

async function ejectWorkspace() {
  if (!WS.handle) {
    Toasts.push("no workspace to eject", "#888", 1200);
    SFX.click();
    return;
  }
  const name = WS.handle.name || "/";
  WS.handle = null;
  WS.subs = { source: null, archive: null, keep: null, trash: null };
  // Restore the original demo file lists so the user sees the starting state
  // rather than the orphaned post-eject snapshot of the real workspace.
  for (const c of CLUSTER_DEFS) {
    c.files = (_DEMO_FILES[c.name] || []).slice();
  }
  // Clear caches that referenced the disposed handle's files.
  _META.clear();
  // Iter 480: reset auto-lock seeded flag so the demo-files reset
  // doesn't toast for whatever happened to be sensitive-ext in the
  // demo set (matches pickWorkspace + tryRestoreWorkspace).
  Files._autoLockSeeded = false;
  Files.applySort();
  if (Orbit.initialized) Orbit.rebuildNodes();
  if (Topo.initialized)  Topo.rebuildNodes();
  // Forget the persisted handle so a reload starts in demo too.
  await IDB.set("ws_handle", null);
  statusEl.textContent = "ws: (demo)";
  setWorkspaceBadge(null);
  Toasts.push("ejected: " + name, "#ffd07c", 1500);
  SFX.click();
}

// Iter 206: HUD breadcrumb chip helper. null = demo mode.
function setWorkspaceBadge(name) {
  const el = document.getElementById("workspace-badge");
  if (!el) return;
  if (name && name !== "/") {
    el.textContent = "ws: " + name;
    el.title = "active workspace: " + name;
  } else if (name === "/") {
    el.textContent = "ws: /";
    el.title = "active workspace: root";
  } else {
    el.textContent = "ws: (demo)";
    el.title = "demo mode - no real workspace attached, press O to pick";
  }
}

// Iter 223: LAN-PAIR breadcrumb. Reflects Prefs['lan_endpoint'] — set
// by Shift+B with a URL on the clipboard, cleared by Shift+B with non-URL.
// Hidden when unpaired.
function setLanPairBadge(endpoint) {
  const el = document.getElementById("lan-pair-badge");
  if (!el) return;
  if (!endpoint) {
    el.hidden = true;
    el.textContent = "LAN→ —";
    el.title = "no paired LAN endpoint";
    return;
  }
  // Strip the scheme + trailing slash for the short label; full URL in title.
  let label = endpoint.replace(/^https?:\/\//i, "").replace(/\/$/, "");
  if (label.length > 28) label = label.slice(0, 26) + "…";
  el.textContent = "LAN→ " + label;
  el.title = "paired LAN endpoint: " + endpoint
           + "  ·  Shift+B (empty clipboard) to unpair";
  el.hidden = false;
}

async function tryRestoreWorkspace() {
  try {
    const handle = await IDB.get("ws_handle");
    if (!handle) return false;
    if (typeof handle.queryPermission !== "function") return false;
    const perm = await handle.queryPermission({ mode: "readwrite" });
    if (perm !== "granted") return false;
    WS.handle = handle;
    for (const name of ["source", "archive", "keep", "trash"]) {
      try {
        WS.subs[name] = await WS.handle.getDirectoryHandle(name, { create: true });
      } catch { return false; }
    }
    // Iter 299: same custom-cluster subdir materialization on the
    // tryRestoreWorkspace path.
    await _ensureCustomClusterSubs();
    // Iter 480: silent restore is also a "boot scan" event — files
    // already locked last session shouldn't toast as new.
    Files._autoLockSeeded = false;
    await refreshClustersFromDisk();
    statusEl.textContent = "ws: " + (WS.handle.name || "/");
    setWorkspaceBadge(WS.handle.name || "/");
    Toasts.push("restored: " + (WS.handle.name || "/"), "#a0ff7c", 1500);
    return true;
  } catch { return false; }
}

// Cache: "<cluster.name>/<filename>" -> { size, mtime }.
// Populated as a side-effect of listDir so the row renderers can show
// "12 KB · 3m ago" without an extra async pass per frame.
const _META = new Map();
// Iter 334: transfer _META[fromKey] → _META[toKey] when a file moves
// between clusters so the cached sha + verified + size + mtime
// follow the file. Without this, stale source/X entries linger
// after every move and pollute the dup-detection walk (Iter 314).
// Trash moves transfer too — trash entries are filtered out of the
// dup set anyway, so this just keeps _META in sync with reality.
function _metaTransferOnMove(from, to, fname) {
  if (!from || !to || !fname) return;
  if (from === to) return;
  const fk = from.name + "/" + fname;
  const tk = to.name + "/" + fname;
  const m = _META.get(fk);
  if (!m) return;
  _META.set(tk, { ...m });
  _META.delete(fk);
}

function formatSize(n) {
  if (n == null) return "";
  if (n < 1024) return n + " B";
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
  if (n < 1024 * 1024 * 1024) return (n / 1024 / 1024).toFixed(1) + " MB";
  return (n / 1024 / 1024 / 1024).toFixed(1) + " GB";
}
function formatTimeAgo(t) {
  if (!t) return "";
  const sec = (Date.now() - t) / 1000;
  if (sec < 5) return "now";
  if (sec < 60) return Math.floor(sec) + "s";
  if (sec < 3600) return Math.floor(sec / 60) + "m";
  if (sec < 86400) return Math.floor(sec / 3600) + "h";
  return Math.floor(sec / 86400) + "d";
}

// Iter 195: brightness multiplier 0.55..1.0 keyed off mtime. Recent files
// glow bright (1.0); a day old fades to 0.85; a week old to 0.70; older
// rows fade to 0.55. Always-visible chronology in the row itself — no
// separate timeline scrubber needed.
// Iter 201: extensions auto-locked on every source-list refresh. Files
// carrying secrets / credentials / private keys should not be flung
// across the canvas by a noisy fingertip; the lock layer makes the
// accidental dispatch impossible without an explicit Y press to unlock.
const SENSITIVE_EXTENSIONS = new Set([
  ".env", ".key", ".pem", ".pfx", ".p12", ".crt", ".cer",
  ".secret", ".asc", ".keystore", ".jks",
]);

// Iter 217: rebuild Files.locked from scratch each call using the
// persisted override sets:
//   ext in SENSITIVE AND name NOT in manuallyUnlocked -> locked
//   name in manuallyLocked                            -> locked
//   else                                              -> unlocked
// Replacing locked entirely (instead of mutating) means files that
// have left source automatically drop out — no separate cleanup pass.
// Iter 226: shared keyboard-fallback resolver for per-file keys (V/T/Y).
// Returns { file, from } or null. Walks pointer candidates first, then
// optionally falls back to the tagged set / first visible source row so
// remote / headless users can drive these keys without a hovering cursor.
//   sourceOnly       : require hit.from.name === "source"
//   fallbackTagged   : if no pointer hit, try first tagged source file
//   fallbackVisible  : if still nothing, try first visible source file
function _pointerOrFallback(opts) {
  const requireSource = !!(opts && opts.sourceOnly);
  const ptrs = [];
  for (const p of (_LAST_HAND_PTRS || [])) ptrs.push(p);
  if (Mouse.pos) ptrs.push(Mouse.pos);
  for (const p of ptrs) {
    const h = Files.hitTest(p);
    if (h && (!requireSource || h.from.name === "source")) return h;
  }
  const src = CLUSTER_DEFS.find(c => c.name === "source");
  if (!src) return null;
  if (opts && opts.fallbackTagged) {
    for (const f of Files.tagged) {
      if (src.files.includes(f)) return { file: f, from: src };
    }
  }
  if (opts && opts.fallbackVisible) {
    const visible = Files.visibleSourceFiles(src);
    if (visible.length) return { file: visible[0], from: src };
  }
  return null;
}

function applyAutoLock() {
  const src = CLUSTER_DEFS.find(c => c.name === "source");
  if (!src) return;
  const next = new Set();
  for (const f of src.files) {
    const dot = f.lastIndexOf(".");
    const ext = dot >= 0 ? f.slice(dot).toLowerCase() : "";
    const sens = SENSITIVE_EXTENSIONS.has(ext);
    if ((sens && !Files.manuallyUnlocked.has(f))
        || Files.manuallyLocked.has(f)) {
      next.add(f);
    }
  }
  // Iter 477: surface NEWLY auto-locked files when the set grows from
  // its previous state — heuristic-driven locking on import / undo /
  // beam-in was silent, so a freshly-arrived .env or .key could be
  // auto-protected without the user noticing. The first call (boot
  // scan) stays silent via _autoLockSeeded — files already in source
  // at launch were locked in the previous session too, no event to
  // announce. Manually-locked additions are skipped so an explicit Y
  // press isn't double-reported.
  const prev = Files.locked || new Set();
  Files.locked = next;
  if (!Files._autoLockSeeded) {
    Files._autoLockSeeded = true;
    return;
  }
  const newAuto = [];
  for (const f of next) {
    if (prev.has(f)) continue;
    if (Files.manuallyLocked.has(f)) continue;
    newAuto.push(f);
  }
  if (newAuto.length && typeof Toasts !== "undefined") {
    // Iter 493: clamp long filenames (~38 chars) so the toast doesn't
    // run wide — matches the trash modal truncation pattern. Same
    // truncation applied to cv2 below.
    const _raw = newAuto[0];
    const _shown = _raw.length > 38 ? _raw.slice(0, 37) + "…" : _raw;
    const _tail = newAuto.length > 1
      ? "  + " + (newAuto.length - 1) + " more"
      : "";
    Toasts.push("auto-locked '" + _shown + "'" + _tail
                + " (Y to unlock)",
                "#ffd07c", 1800);
  }
}

function _ageBrightness(mtime) {
  if (!mtime) return 0.55;
  const age = (Date.now() - mtime) / 1000;
  if (age <= 3600)        return 1.00;     // <1h
  if (age <= 86400)       return 0.85;     // <1d
  if (age <= 7 * 86400)   return 0.70;     // <1w
  return 0.55;
}

function clusterTotalBytes(cluster) {
  if (!cluster || !cluster.files) return null;
  let total = 0;
  let hits = 0;
  for (const f of cluster.files) {
    const m = _META.get(cluster.name + "/" + f);
    if (m && typeof m.size === "number") { total += m.size; hits++; }
  }
  // If we don't have any meta yet (e.g. demo state without an open workspace)
  // there's nothing useful to report; the renderer should fall back.
  return hits > 0 ? total : null;
}
function clusterLatestMtime(cluster) {
  if (!cluster || !cluster.files) return null;
  let best = 0;
  for (const f of cluster.files) {
    const m = _META.get(cluster.name + "/" + f);
    if (m && m.mtime && m.mtime > best) best = m.mtime;
  }
  return best > 0 ? best : null;
}
function clusterCountSubtitle(cluster) {
  const n = cluster.files.length;
  // Iter 398: a 0-file cluster reads more cleanly as "(empty)" than
  // "0 files" — bytes/mtime/dup/verified columns all collapse to
  // nothing in this case anyway. Parity w/ cv2.
  if (n === 0) return "(empty)";
  const base = n + " file" + (n === 1 ? "" : "s");
  const tot = clusterTotalBytes(cluster);
  const mt = clusterLatestMtime(cluster);
  let s = base;
  if (tot != null) s = formatSize(tot) + " · " + s;
  if (mt != null) s = s + " · " + formatTimeAgo(mt);
  // Iter 343: append cross-cluster dup count when files in this
  // cluster have byte-equal twins elsewhere on disk. Cheap because
  // _dupShaSetLazy is throttled to 500ms and per-file _META lookup
  // is O(1). Surfaces dup state at zone-aggregate level (parity w/
  // cv2 342) so the user can spot dup-heavy clusters at a glance.
  try {
    const dups = _dupShaSetLazy();
    if (dups.size > 0 && cluster.files && cluster.files.length) {
      let dn = 0;
      for (const f of cluster.files) {
        const m = _META.get(cluster.name + "/" + f);
        if (m && m.sha && dups.has(m.sha)) dn++;
      }
      if (dn) s = s + " · " + dn + " dup";
    }
  } catch (_) { /* never block subtitle render */ }
  // Iter 347: append verified-arrival count — files whose bytes
  // matched the sender's SHA-256 on the way in via BEAM/LAN POST
  // (Iter 283). Persisted in _META.verified per file, so the count
  // survives moves between clusters and reloads. Tells the user
  // how much of a cluster came over the air end-to-end-intact.
  try {
    if (cluster.files && cluster.files.length) {
      let vn = 0;
      for (const f of cluster.files) {
        const m = _META.get(cluster.name + "/" + f);
        if (m && m.verified) vn++;
      }
      if (vn) s = s + " · " + vn + " verified";
    }
  } catch (_) { /* never block subtitle render */ }
  return s;
}
// Iter 276: bounce a cluster's subtitle when its file count changes.
// Each frame the render code calls clusterBounceScale(c); the function
// detects deltas vs the previously-seen count, sets a one-shot bounce
// timestamp, and returns a scale factor that decays back to 1.0 over
// BOUNCE_LIFE_MS. Callers wrap the subtitle text in save/scale/restore
// so the subtitle springs visibly when files land or leave.
const CLUSTER_BOUNCE_LIFE_MS = 380;
function clusterBounceScale(cluster) {
  if (!cluster || !cluster.files) return 1.0;
  const n = cluster.files.length;
  if (cluster._lastCount === undefined) {
    cluster._lastCount = n;
    return 1.0;
  }
  if (n !== cluster._lastCount) {
    cluster._lastCount = n;
    cluster._countBounceAt = performance.now();
  }
  const at = cluster._countBounceAt || 0;
  if (!at) return 1.0;
  const age = performance.now() - at;
  if (age >= CLUSTER_BOUNCE_LIFE_MS) {
    cluster._countBounceAt = 0;
    return 1.0;
  }
  const t = age / CLUSTER_BOUNCE_LIFE_MS;
  // Quick rise to 1.35, decay to 1.0 (half-sine envelope).
  return 1.0 + 0.35 * Math.sin(Math.PI * t);
}

async function listDir(dir, clusterName = null) {
  const out = [];
  for await (const e of dir.values()) {
    if (e.kind !== "file") continue;
    out.push(e.name);
    if (clusterName) {
      try {
        const f = await e.getFile();
        _META.set(clusterName + "/" + e.name,
                  { size: f.size, mtime: f.lastModified });
      } catch {}
    }
  }
  out.sort();
  return out;
}

async function refreshClustersFromDisk() {
  if (!WS.handle) return;
  // Mark in-flight so the workspace banner can show the pip during the
  // poll AND during explicit pickWorkspace / tryRestoreWorkspace refreshes.
  const wasBusy = _autoRefreshBusy;
  _autoRefreshBusy = true;
  try {
    for (const c of CLUSTER_DEFS) {
      const h = WS.subs[c.name];
      if (h) c.files = await listDir(h, c.name);
    }
    // Re-apply the current sort mode now that metadata for size/mtime exists.
    Files.applySort();
    if (Orbit.initialized) Orbit.rebuildNodes();
    if (Topo.initialized)  Topo.rebuildNodes();
  } finally {
    _autoRefreshBusy = wasBusy;
  }
}

// Poll the workspace for external changes (e.g. user dropped a file into the
// source folder via Explorer). Skip while a grab is active or trash modal is
// open so the visual model isn't yanked under the user. ~3s cadence is the
// sweet spot: feels live, costs almost nothing.
let _autoRefreshBusy = false;
async function autoRefreshTick() {
  if (!WS.handle || _autoRefreshBusy || pendingTrash.active) return;
  if (Files.grab || Orbit.grab || Topo.grab) return;
  _autoRefreshBusy = true;
  try {
    // Iter 216: snapshot the full file lists per-cluster (not just
    // counts) so we can identify exactly which files arrived externally
    // and log them with their real names. Matches cv2 Iter 214 behaviour.
    const before = CLUSTER_DEFS.map(c => new Set(c.files));
    await refreshClustersFromDisk();
    for (let i = 0; i < CLUSTER_DEFS.length; i++) {
      const c = CLUSTER_DEFS[i];
      const beforeSet = before[i];
      const added = [];
      for (const f of c.files) if (!beforeSet.has(f)) added.push(f);
      if (added.length) {
        Toasts.push("+" + added.length + " new in " + c.name, c.color, 1500);
        flashCluster(c, 900);
        // Log the external arrivals so the L history overlay records the
        // provenance (file appeared on disk between polls — Explorer
        // drop, OneDrive sync, etc).
        try {
          ActivityLog.push("external", c.name, added, "move");
        } catch (e) { /* logging is best-effort */ }
      }
    }
  } catch (err) {
    console.warn("[auto-refresh]", err);
  } finally {
    _autoRefreshBusy = false;
  }
}
setInterval(autoRefreshTick, 3000);

// Iter 174: pull a file from the FSA workspace to the user's OS Downloads
// folder. Works for any cluster — text, image, binary all funnel through
// the same blob → object URL → synthetic <a download> click path.
async function downloadFile(cluster, fileName, opts) {
  // Iter 423: opts.quiet suppresses the per-file toast — caller can
  // accumulate bytes + fire one summary toast for batch downloads.
  // Returns the file size on success so the caller can sum totals
  // without re-statting.
  if (!cluster || !fileName) return null;
  if (!WS.handle || !WS.subs[cluster.name]) {
    Toasts.push("download: open a workspace first (press O)", "#ffd07c", 1800);
    return null;
  }
  try {
    const fh = await WS.subs[cluster.name].getFileHandle(fileName);
    const f = await fh.getFile();
    const url = URL.createObjectURL(f);
    const a = document.createElement("a");
    a.href = url;
    a.download = fileName;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    // Give the browser a tick to consume the URL before revoking.
    setTimeout(() => { try { URL.revokeObjectURL(url); } catch {} }, 4000);
    if (!(opts && opts.quiet)) {
      Toasts.push("downloaded: " + fileName + "  ·  " + formatSize(f.size),
                  "#a0ff7c", 1800);
    }
    SFX.drop();
    return f.size;
  } catch (err) {
    Toasts.push("download failed: " + (err.message || err), "#ff7c8a", 2200);
    return null;
  }
}

async function moveFileFS(srcDir, dstDir, fileName) {
  // No widely-shipped move(); copy bytes then remove the source entry.
  const src = await srcDir.getFileHandle(fileName);
  const file = await src.getFile();
  const dst = await dstDir.getFileHandle(fileName, { create: true });
  const w = await dst.createWritable();
  await w.write(await file.arrayBuffer());
  await w.close();
  await srcDir.removeEntry(fileName);
}

// Iter 299: lazy subdir creation for custom (user-drawn) clusters.
// Stock clusters are created at attach time; custom ones may be added
// later via '+' so their backing folder doesn't exist yet. Called
// from realMove + ensureCustomClusterSubs to materialize on demand.
async function _ensureClusterSub(name) {
  if (!WS.handle || WS.subs[name]) return;
  const c = CLUSTER_DEFS.find(cd => cd.name === name);
  if (!c) return;
  try {
    WS.subs[name] = await WS.handle.getDirectoryHandle(name, { create: true });
  } catch (_) { /* permission denied or invalid name; silently skip */ }
}

async function _ensureCustomClusterSubs() {
  if (!WS.handle) return;
  for (const c of CLUSTER_DEFS) {
    if (c._customRect && !WS.subs[c.name]) {
      await _ensureClusterSub(c.name);
    }
  }
}

async function realMove(fromName, toName, fileName) {
  if (!WS.handle) return;
  // Iter 299: ensure backing folders exist for custom clusters on
  // either side of the move. No-op for stock clusters (already in
  // WS.subs from attach time).
  await _ensureClusterSub(fromName);
  await _ensureClusterSub(toName);
  const src = WS.subs[fromName], dst = WS.subs[toName];
  if (!src || !dst) return;
  await moveFileFS(src, dst, fileName);
}

async function realTrash(fromName, fileName) {
  // Move into workspace/trash/ (the browser has no OS recycle bin we can reach).
  if (!WS.handle) return;
  await _ensureClusterSub(fromName);
  const src = WS.subs[fromName], dst = WS.subs.trash;
  if (!src || !dst) return;
  await moveFileFS(src, dst, fileName);
}

// Iter 177: write a File blob (dragged in from OS file manager, or any
// other source) into workspace/source. Resolves the name collisions by
// appending '-N' suffixes so we never silently overwrite a user file.
async function importBlobToSource(file) {
  if (!WS.handle || !WS.subs.source) return null;
  const sourceDir = WS.subs.source;
  let target = file.name;
  // Walk through '-1', '-2', ... until we find an unused name.
  try { await sourceDir.getFileHandle(target); }
  catch { /* no clash, original name is fine */ return await _writeBlob(sourceDir, target, file); }
  const dot = target.lastIndexOf(".");
  const stem = dot > 0 ? target.slice(0, dot) : target;
  const ext  = dot > 0 ? target.slice(dot)    : "";
  for (let i = 1; i < 1000; i++) {
    const candidate = stem + "-" + i + ext;
    try { await sourceDir.getFileHandle(candidate); }
    catch { return await _writeBlob(sourceDir, candidate, file); }
  }
  return null;
}
async function _writeBlob(dir, name, blob) {
  const fh = await dir.getFileHandle(name, { create: true });
  const w  = await fh.createWritable();
  await w.write(await blob.arrayBuffer());
  await w.close();
  _META.set("source/" + name, { size: blob.size, mtime: blob.lastModified || Date.now() });
  return name;
}

// Iter 221: TWO-PINCH DUPLICATE — copy a source file in place with a
// '(copy)' suffix. With a workspace attached, reads the file via FSA and
// writes to a unique name in the same directory. Demo mode just registers
// a synthesised name in the in-memory cluster. Refuses on locked files.
// Logs to ActivityLog as 'source -> source-copy'.
async function duplicateInSource(cluster, fileName) {
  if (!cluster || !fileName) return;
  if (Files.locked.has(fileName)) {
    Toasts.push("duplicate refused: '" + fileName + "' is locked",
                "#ffd07c", 1500);
    SFX.click();
    return;
  }
  const dot = fileName.lastIndexOf(".");
  const stem = dot > 0 ? fileName.slice(0, dot) : fileName;
  const ext  = dot > 0 ? fileName.slice(dot)    : "";
  // Pick a unique copy-suffix name walker.
  function _walk(existsFn) {
    let cand = stem + " (copy)" + ext;
    if (!existsFn(cand)) return cand;
    for (let i = 2; i < 100; i++) {
      cand = stem + " (copy " + i + ")" + ext;
      if (!existsFn(cand)) return cand;
    }
    return null;
  }
  try {
    if (WS.handle && WS.subs.source) {
      // Real-disk path: clone the FSA file blob and write under a fresh name.
      const fh = await WS.subs.source.getFileHandle(fileName);
      const f  = await fh.getFile();
      const taken = new Set(cluster.files);
      const finalName = _walk(n => taken.has(n));
      if (!finalName) {
        Toasts.push("duplicate: ran out of unique names", "#888", 1500);
        SFX.click(); return;
      }
      await _writeBlob(WS.subs.source, finalName, f);
      if (!cluster.files.includes(finalName)) cluster.files.push(finalName);
      Files.applySort();
      // Iter 425: include byte size in the duplicate toast (f.size is
      // already available from the FSA fetch above) so the user sees
      // how much disk just got cloned. Parity w/ rest of byte-context.
      const _dupBsz = (f && f.size > 0)
        ? "  (" + formatSize(f.size) + ")"
        : "";
      Toasts.push("duplicated -> " + finalName + _dupBsz,
                  "#ffd07c", 1500);
      SFX.drop();
      try {
        ActivityLog.push("source", "source-copy", [finalName], "move");
      } catch (e) {}
      // Brief amber flash on the new row — same palette as cv2 dup flash.
      _flashSourceRow(finalName);
    } else {
      // Demo path: synthesise a name + meta so the new row appears.
      const taken = new Set(cluster.files);
      const finalName = _walk(n => taken.has(n));
      if (!finalName) {
        Toasts.push("duplicate: ran out of unique names", "#888", 1500);
        SFX.click(); return;
      }
      cluster.files.push(finalName);
      const _srcSize = (_META.get("source/" + fileName) || {}).size || 0;
      _META.set("source/" + finalName,
                { size: _srcSize, mtime: Date.now() });
      Files.applySort();
      // Iter 425: byte size in demo-path duplicate toast (mirrors the
      // FSA path above). Falls back silently when meta size is 0.
      const _dupBsz2 = _srcSize > 0
        ? "  (" + formatSize(_srcSize) + ")"
        : "";
      Toasts.push("duplicated -> " + finalName + _dupBsz2,
                  "#ffd07c", 1500);
      SFX.drop();
      try {
        ActivityLog.push("source", "source-copy", [finalName], "move");
      } catch (e) {}
      _flashSourceRow(finalName);
    }
  } catch (err) {
    Toasts.push("duplicate failed: " + (err && err.message || err),
                "#ff7c8a", 1800);
    SFX.click();
  }
}

// Brief amber halo on a freshly-duplicated source row. Just a flash
// entry consumed by the row renderer; fades over 900ms.
const _DUP_FLASHES = new Map();  // fileName -> startMs
function _flashSourceRow(fileName) {
  _DUP_FLASHES.set(fileName, performance.now());
}

// Iter 259: BEAM-in burst rollup. Per-arrival toasts get noisy during
// multi-file beams (or a peer flooding); buffer them for a 1.5s window
// from the first arrival, then fire one rollup "beam in: N files
// (<latest> latest)" toast. Per-row recv flashes (Iter 248) and audio
// drops still fire on each arrival, so the user has immediate visual
// + audio cue per file — only the toast string is aggregated.
const _RECV_BURST = {
  files: [],
  senders: [],
  // Iter 416: per-arrival bytes so the flush toast can report the
  // burst's total payload alongside file count + sender peers.
  sizes: [],
  windowEnd: 0,
  flushTimer: null,
  WINDOW_MS: 1500,
};
function _recordRecvForBurst(name, fromId, size) {
  const now = performance.now();
  if (_RECV_BURST.files.length === 0) {
    _RECV_BURST.windowEnd = now + _RECV_BURST.WINDOW_MS;
    const delay = Math.max(0, _RECV_BURST.windowEnd - now);
    _RECV_BURST.flushTimer = setTimeout(_flushRecvBurst, delay);
  }
  _RECV_BURST.files.push(name);
  _RECV_BURST.senders.push(fromId || null);
  _RECV_BURST.sizes.push(typeof size === "number" ? size : 0);
}
function _flushRecvBurst() {
  const n = _RECV_BURST.files.length;
  _RECV_BURST.flushTimer = null;
  if (n === 0) return;
  // Iter 274: surface sender peer id(s) so multi-peer flows are
  // attributable in the toast — single-peer bursts read as "from
  // 4f2a", multi-peer as "from 2 peers".
  const uniq = new Set();
  for (const s of _RECV_BURST.senders) if (s) uniq.add(_peerShort(s));
  let suffix = "";
  if (uniq.size === 1) suffix = " from " + [...uniq][0];
  else if (uniq.size > 1) suffix = " from " + uniq.size + " peers";
  // Iter 416: sum payload bytes so the rollup toast can report
  // total size alongside count + senders. Skipped (no suffix) when
  // any arrival arrived with size==0 (would under-report).
  let _bsumOK = true;
  let _bsum = 0;
  for (const s of _RECV_BURST.sizes) {
    if (s > 0) _bsum += s;
    else { _bsumOK = false; break; }
  }
  const _bsuffix = (_bsumOK && _bsum > 0)
    ? "  ·  " + formatSize(_bsum)
    : "";
  if (n === 1) {
    Toasts.push("beam in: " + _RECV_BURST.files[0] + suffix + _bsuffix,
                "#a0ff7c", 1800);
  } else {
    const latest = _RECV_BURST.files[n - 1];
    Toasts.push("beam in: " + n + " files (" + latest + " latest)"
                + suffix + _bsuffix,
                "#a0ff7c", 2200);
  }
  _RECV_BURST.files = [];
  _RECV_BURST.senders = [];
  _RECV_BURST.sizes = [];
}

// Iter 285: blue halo on a row that was just restored via undo. Keyed
// by "<cluster>/<file>" so a restore back into source AND a restore
// into a target cluster both light up. Distinct color from the green
// recv flash (Iter 248) so the user can tell "this came from undo"
// apart from "this came from a peer." Same fade life as recv (2.2s).
const _UNDO_FLASHES = new Map();  // "cluster/file" -> startMs
function _flashUndoRow(cluster, file) {
  if (!cluster || !file) return;
  _UNDO_FLASHES.set(cluster.name + "/" + file, performance.now());
}

// Iter 248: green halo + outer pulse on a freshly-arrived BEAM file.
// Distinct from _DUP_FLASHES so the user can tell "this just arrived
// from a peer" apart from "this is a local duplicate." Longer fade
// (2200ms) and a bigger expanding ring since the user often wasn't
// looking when the file landed.
const _RECV_FLASHES = new Map();  // fileName -> startMs
function _flashRecvRow(fileName) {
  _RECV_FLASHES.set(fileName, performance.now());
}
// Autoscroll the source panel so a just-arrived file is on screen. If
// the active filter hides the row we no-op rather than fight the
// filter — the flash will still play when the filter is later cleared.
function _autoScrollSourceTo(fileName) {
  const src = CLUSTER_DEFS.find(c => c.name === "source");
  if (!src) return;
  const visible = Files.visibleSourceFiles(src);
  const idx = visible.indexOf(fileName);
  if (idx < 0) return;
  const r = Files.sourceRect();
  if (!r) return;
  const padTop = 56, footerPad = 22, rowH = 28, gap = 6;
  const usable = r.y2 - r.y1 - padTop - footerPad;
  const maxRows = Math.max(1, Math.floor((usable + gap) / (rowH + gap)));
  const total = visible.length;
  const maxTop = Math.max(0, total - maxRows);
  const top = Files.scroll.get(src) || 0;
  if (idx >= top && idx < top + maxRows) return;
  const newTop = (idx < top)
    ? idx
    : Math.min(maxTop, idx - maxRows + 1);
  Files.scroll.set(src, newTop);
  Files.scrollF.set(src, newTop);
}

// Iter 292: lazy "set of sha values shared by 2+ source rows" cache.
// Recomputed every 500ms so the row renderer stays cheap during long
// frames (a single full _META walk per refresh). The returned Set
// only contains sha values that have at least one byte-equal sibling;
// row render checks `set.has(meta.sha)` to decide whether to draw
// the ≡ glyph. Sentinel "" entries (Iter 290 oversize skip) are
// filtered out so they don't all "match" each other.
let _dupShaSet = new Set();
let _dupShaSetUntil = 0;
function _dupShaSetLazy() {
  const now = performance.now();
  if (now < _dupShaSetUntil) return _dupShaSet;
  const seen = new Map();
  const out = new Set();
  // Iter 314: walk ALL _META entries (was source-only) so cross-
  // cluster duplicates surface — a source file content-equal to an
  // archived one now both render the ≡ marker. Trashed files are
  // skipped since they're not user-actionable.
  for (const [k, v] of _META) {
    if (k.startsWith("trash/")) continue;
    const s = v && v.sha;
    if (!s) continue;          // skip null AND the "" oversize sentinel
    const n = (seen.get(s) || 0) + 1;
    seen.set(s, n);
    if (n >= 2) out.add(s);
  }
  _dupShaSet = out;
  _dupShaSetUntil = now + 500;
  return _dupShaSet;
}

// Iter 207: BROADCAST BEAM — send a source file across same-origin tabs
// of air-control via BroadcastChannel. No backend, no server, no LAN
// configuration. Open two tabs of the page, press B over a source file
// in one tab and the other tab(s) receive it into their source cluster.
// Real transfer (in-memory blob travels across the channel); the
// receiving tab writes to disk if it has a workspace attached, otherwise
// keeps it in demo source for the session.
const _BEAM_CH = (() => {
  try { return new BroadcastChannel("aircontrol-beam"); }
  catch { return null; }
})();
// Iter 229: BEAM peer discovery — every PEER_PING_MS we broadcast a
// 'discover' message. Other tabs respond with 'here' carrying a per-tab
// id (random at load). We count how many distinct ids we've heard from
// in the last PEER_TTL_MS and surface it as a HUD chip + a count
// suffix in the beam-out toast. No backend, no signaling — just
// BroadcastChannel ambient presence.
const _BEAM_PEER_ID = (typeof crypto !== "undefined" && crypto.randomUUID)
  ? crypto.randomUUID()
  : ("p-" + Math.random().toString(36).slice(2, 10));
const _BEAM_PEERS = new Map();  // peerId -> lastHeardMs
const _BEAM_PEER_PING_MS = 3000;
const _BEAM_PEER_TTL_MS = 7000;
// Iter 270: short-suffix nickname for a peer UUID so toasts read as
// "peer 4f2a left" instead of dumping the whole random id. First 4
// hex chars of the id are stable across the peer's session lifetime.
function _peerShort(id) {
  return String(id || "").slice(0, 4) || "?";
}
function _beamPeerCount() {
  const now = performance.now();
  for (const [id, t] of _BEAM_PEERS) {
    if (now - t > _BEAM_PEER_TTL_MS) {
      _BEAM_PEERS.delete(id);
      // Iter 270: surface peer disconnect so the user knows their
      // mesh of receivers shrank.
      // Iter 323: also red-pulse the chip (parallel to Iter 318's
      // green join flash). Schedule before the chip count refresh
      // below so the alert fires while the chip is still visible
      // (single-peer disconnect → chip would hide otherwise).
      try {
        Toasts.push("peer " + _peerShort(id) + " disconnected",
                    "#ffd07c", 1400);
        _pulseBeamPeersBadgeAlert();
      } catch (_) {}
    }
  }
  return _BEAM_PEERS.size;
}
function setBeamPeersBadge(n) {
  const el = document.getElementById("beam-peers-badge");
  if (!el) return;
  if (n <= 0) {
    el.hidden = true;
    return;
  }
  el.textContent = "⇄ " + n;
  // Iter 321: tooltip lists short ids + last-seen ages so the user
  // can hover the chip and see who's actually in the mesh, not just
  // a count. Sorted by most-recent-heard first.
  const now = performance.now();
  const entries = [...(_BEAM_PEERS || [])].sort((a, b) => b[1] - a[1]);
  const lines = ["BEAM peers (TTL "
                 + Math.round(_BEAM_PEER_TTL_MS / 1000) + "s):"];
  for (const [id, t] of entries) {
    const ageMs = Math.max(0, now - t);
    const ageS = (ageMs / 1000);
    const tag = ageS < 1 ? "just now" : Math.round(ageS) + "s ago";
    lines.push("  " + _peerShort(id) + "  " + tag);
  }
  el.title = lines.join("\n");
  el.hidden = false;
}
// Iter 318: pulse the peer-count chip green for 1.2s when a peer
// joins. Counterpart to the red ack-fail pulse (Iter 311) so the
// chip is a live indicator of mesh-health changes instead of just
// a count. Reverts to inline default styling after the window.
function _pulseBeamPeersBadgeJoin() {
  try {
    const el = document.getElementById("beam-peers-badge");
    if (!el || el.hidden) return;
    const prevB = el.style.borderColor;
    const prevC = el.style.color;
    const prevS = el.style.boxShadow;
    el.style.borderColor = "rgba(160, 255, 124, 0.95)";
    el.style.color = "#a0ff7c";
    el.style.boxShadow = "0 0 12px rgba(160, 255, 124, 0.6)";
    setTimeout(() => {
      el.style.borderColor = prevB;
      el.style.color = prevC;
      el.style.boxShadow = prevS;
    }, 1200);
  } catch (_) { /* DOM unavailable; toast already fired */ }
}
// Iter 361: cyan counterpart, for inbound file receive. Pulses
// 1s — fires per arrival but a burst of files would otherwise
// stack noisily; the rollup toast (Iter 259) covers the count
// side. Different color from Join (green) and Alert (red) so the
// user can tell receive-from-peer apart at a glance.
function _pulseBeamPeersBadgeRecv() {
  try {
    const el = document.getElementById("beam-peers-badge");
    if (!el || el.hidden) return;
    const prevB = el.style.borderColor;
    const prevC = el.style.color;
    const prevS = el.style.boxShadow;
    el.style.borderColor = "rgba(124, 214, 255, 0.95)";
    el.style.color = "#7cd6ff";
    el.style.boxShadow = "0 0 12px rgba(124, 214, 255, 0.65)";
    setTimeout(() => {
      el.style.borderColor = prevB;
      el.style.color = prevC;
      el.style.boxShadow = prevS;
    }, 1000);
  } catch (_) { /* DOM unavailable; rollup toast already fired */ }
}
// Iter 323: red counterpart, for peer disconnect (TTL expiry) and
// ack-fail (Iter 311 inline). Pulses 2s (longer than join's 1.2s)
// since failures deserve more visibility. The chip may already be
// hidden if disconnect dropped count to 0 — fall back to flashing
// via inline styles set BEFORE hidden takes effect (browsers still
// apply box-shadow on display:none, but visible feedback requires
// the chip be shown). Skip silently when hidden.
function _pulseBeamPeersBadgeAlert() {
  try {
    const el = document.getElementById("beam-peers-badge");
    if (!el || el.hidden) return;
    const prevB = el.style.borderColor;
    const prevC = el.style.color;
    const prevS = el.style.boxShadow;
    el.style.borderColor = "rgba(255, 124, 138, 0.95)";
    el.style.color = "#ff7c8a";
    el.style.boxShadow = "0 0 12px rgba(255, 124, 138, 0.7)";
    setTimeout(() => {
      el.style.borderColor = prevB;
      el.style.color = prevC;
      el.style.boxShadow = prevS;
    }, 2000);
  } catch (_) { /* DOM unavailable */ }
}

// Iter 231: in-flight beam tracker. Each outbound beam registers a
// pending entry keyed by name+sentAt; receivers post a 'beam-ack'
// reply on successful write, sender aggregates over a settle window
// and emits a follow-up 'delivered: N/M' toast. Confirms reach, not
// just intent.
const _BEAM_INFLIGHT = new Map();   // key -> {name, expected, acked:Set, deadline}
const _BEAM_ACK_SETTLE_MS = 1500;
function _registerBeamInflight(name, expected) {
  if (expected <= 0) return;
  const key = name + "|" + performance.now().toFixed(0)
            + "|" + Math.random().toString(36).slice(2, 6);
  _BEAM_INFLIGHT.set(key, {
    name, expected, acked: new Set(),
    deadline: performance.now() + _BEAM_ACK_SETTLE_MS,
  });
  setTimeout(() => {
    const e = _BEAM_INFLIGHT.get(key);
    if (!e) return;
    _BEAM_INFLIGHT.delete(key);
    const got = e.acked.size;
    // Iter 513: ellipsis on beam-ack toast name truncation (was hard
    // 24-char slice) — closes another web ellipsis-sweep spot.
    const _bn = e.name || "";
    const _bns = _bn.length > 24 ? _bn.slice(0, 23) + "…" : _bn;
    if (got >= e.expected) {
      Toasts.push("beam ack: " + got + "/" + e.expected + "  " +
                  _bns,
                  "#a0ff7c", 1400);
    } else if (got > 0) {
      Toasts.push("beam ack: " + got + "/" + e.expected + " (partial)  " +
                  _bns,
                  "#ffd07c", 1700);
    } else {
      Toasts.push("beam: no acks for " + _bns,
                  "#ff7c8a", 1700);
      // Iter 311 / 323: pulse the peer-count chip red so the failure
      // is visible at the HUD level (shared helper with disconnect).
      _pulseBeamPeersBadgeAlert();
    }
  }, _BEAM_ACK_SETTLE_MS + 50);
  return key;
}
// Animated arc that fires when a beam goes out or comes in. Lives the
// length of the canvas → cluster center, so the user sees the file
// physically leave / arrive.
const BeamFX = {
  arcs: [],   // {fromX, fromY, toX, toY, color, startT, life, dir}
  emit(opts) {
    this.arcs.push({
      fromX: opts.fromX, fromY: opts.fromY,
      toX:   opts.toX,   toY:   opts.toY,
      color: opts.color || "#7cd6ff",
      startT: performance.now(),
      life: opts.life || 700,
      label: opts.label || "",
      dir: opts.dir || "out",  // "out" or "in"
    });
  },
  update() {
    const now = performance.now();
    this.arcs = this.arcs.filter(a => now - a.startT < a.life);
  },
  render() {
    const now = performance.now();
    for (const a of this.arcs) {
      const t = Math.min(1, (now - a.startT) / a.life);
      // Outbound: line travels TO the edge. Inbound: line travels FROM
      // the edge to the receiving cluster. Both ease cubic.
      const e = 1 - Math.pow(1 - t, 3);
      const head = {
        x: a.fromX + (a.toX - a.fromX) * e,
        y: a.fromY + (a.toY - a.fromY) * e,
      };
      ctx.save();
      ctx.strokeStyle = a.color;
      ctx.globalAlpha = 0.85 * (1 - t * 0.6);
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 8]);
      ctx.lineDashOffset = -(now / 20) % 14;
      ctx.beginPath();
      ctx.moveTo(a.fromX, a.fromY);
      ctx.lineTo(head.x, head.y);
      ctx.stroke();
      ctx.setLineDash([]);
      // Head sparkle
      ctx.shadowColor = a.color;
      ctx.shadowBlur = 18;
      ctx.fillStyle = a.color;
      ctx.beginPath();
      ctx.arc(head.x, head.y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
      // Label rides with the head
      if (a.label) {
        ctx.fillStyle = a.color;
        ctx.font = "600 10px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText((a.dir === "out" ? "BEAM> " : "<RECV ") + a.label,
                     head.x, head.y - 14);
        ctx.textAlign = "left";
      }
      ctx.restore();
    }
  },
};

// Wire the receive path once at module load.
if (_BEAM_CH) {
  // Iter 229: discover/here handshake. Periodic ping + reply maintains
  // a rolling roster of peer tab IDs so the HUD chip can show 'how
  // many tabs will receive my beam'.
  _BEAM_CH.addEventListener("message", (ev) => {
    const m = ev.data || {};
    if (m.kind === "discover" && m.from && m.from !== _BEAM_PEER_ID) {
      // Reply with our own presence; also note them as a peer.
      // Iter 270: detect a fresh join (peer not previously in the
      // roster OR previously expired) and toast it so the user sees
      // their mesh of receivers grow without scanning the chip count.
      const wasKnown = _BEAM_PEERS.has(m.from);
      _BEAM_PEERS.set(m.from, performance.now());
      try {
        _BEAM_CH.postMessage({ kind: "here", from: _BEAM_PEER_ID });
      } catch {}
      setBeamPeersBadge(_beamPeerCount());
      if (!wasKnown) {
        Toasts.push("peer " + _peerShort(m.from) + " connected",
                    "#a0ff7c", 1400);
        _pulseBeamPeersBadgeJoin();
      }
    } else if (m.kind === "here" && m.from && m.from !== _BEAM_PEER_ID) {
      const wasKnown = _BEAM_PEERS.has(m.from);
      _BEAM_PEERS.set(m.from, performance.now());
      setBeamPeersBadge(_beamPeerCount());
      if (!wasKnown) {
        Toasts.push("peer " + _peerShort(m.from) + " connected",
                    "#a0ff7c", 1400);
        _pulseBeamPeersBadgeJoin();
      }
    } else if (m.kind === "beam-ack" && m.to === _BEAM_PEER_ID
               && m.from && m.name) {
      // Iter 231: ack from a receiver. Aggregate per in-flight beam
      // keyed by name; whichever matching entry is youngest gets the
      // ack since we may have re-beamed the same filename.
      let target = null;
      let bestDeadline = -Infinity;
      for (const [key, e] of _BEAM_INFLIGHT) {
        if (e.name === m.name && e.deadline > bestDeadline) {
          target = e; bestDeadline = e.deadline;
        }
      }
      if (target) target.acked.add(m.from);
    }
  });
  // Initial discover + repeating ping. Each tick also prunes stale
  // entries (> TTL_MS without a 'here') via _beamPeerCount.
  function _beamPing() {
    try { _BEAM_CH.postMessage({ kind: "discover", from: _BEAM_PEER_ID }); }
    catch {}
    setBeamPeersBadge(_beamPeerCount());
  }
  setTimeout(_beamPing, 200);
  setInterval(_beamPing, _BEAM_PEER_PING_MS);
  _BEAM_CH.addEventListener("message", async (ev) => {
    const m = ev.data || {};
    if (m.kind !== "beam" || !m.name || !m.data) return;
    try {
      const blob = new Blob([m.data], { type: m.type || "application/octet-stream" });
      const src = CLUSTER_DEFS.find(c => c.name === "source");
      if (!src) return;
      // Iter 280: content verification. If the sender included a sha
      // field (Iter 280+), re-hash the inbound buffer and compare.
      // Mismatch fires a red warning toast — for in-tab BroadcastChannel
      // this should never trigger, but the primitive lets future
      // LAN-routed paths (where transit can corrupt) flag bad transfers
      // immediately. Best-effort; missing crypto.subtle / missing sha
      // both silently skip verification.
      let _verifyResult = null;   // "ok" | "mismatch" | null (skipped)
      let _verifyHex = null;
      // Iter 287: always hash if crypto.subtle is available — even
      // when the sender didn't include a sha. Lets the duplicate
      // detection below run on every inbound beam, not just verified
      // ones, and lets _META.sha get populated for content-equivalence
      // comparisons across future arrivals.
      if (typeof crypto !== "undefined" && crypto.subtle) {
        try {
          const dig = await crypto.subtle.digest("SHA-256", m.data);
          _verifyHex = [...new Uint8Array(dig)]
            .map(b => b.toString(16).padStart(2, "0")).join("");
          if (m.sha) {
            _verifyResult = (_verifyHex === m.sha) ? "ok" : "mismatch";
            if (_verifyResult === "mismatch") {
              Toasts.push("⚠ beam hash mismatch on " + m.name
                          + " (sent " + m.sha.slice(0, 8)
                          + ", got " + _verifyHex.slice(0, 8) + ")",
                          "#ff7c8a", 3200);
            }
          }
        } catch (_) { /* verification best-effort */ }
      }
      // Iter 287: content-hash duplicate detection. If any source row
      // already has the same sha cached on its _META entry, surface
      // the existing filename so the user can decide whether the
      // arrival is redundant. Cheap: O(n) over the cached set, only
      // runs when we actually have a hex to compare.
      let _dupExistingName = null;
      if (_verifyHex) {
        for (const [key, val] of _META) {
          if (!key.startsWith("source/")) continue;
          if (val && val.sha === _verifyHex) {
            _dupExistingName = key.slice("source/".length);
            break;
          }
        }
      }
      let finalName = m.name;
      if (!WS.handle) {
        // Demo mode: register filename only, synthesize meta.
        if (src.files.includes(finalName)) {
          // Walk for a unique demo name.
          const dot = finalName.lastIndexOf(".");
          const stem = dot > 0 ? finalName.slice(0, dot) : finalName;
          const ext  = dot > 0 ? finalName.slice(dot) : "";
          for (let i = 1; i < 1000; i++) {
            const cand = stem + "-" + i + ext;
            if (!src.files.includes(cand)) { finalName = cand; break; }
          }
        }
        src.files.push(finalName);
        _META.set("source/" + finalName,
                  { size: blob.size, mtime: Date.now() });
      } else {
        const f = new File([blob], finalName,
                           { type: m.type || "application/octet-stream" });
        const written = await importBlobToSource(f).catch(() => null);
        if (!written) return;
        finalName = written;
        if (!src.files.includes(finalName)) src.files.push(finalName);
      }
      Files.applySort();
      if (Orbit.initialized) Orbit.rebuildNodes();
      if (Topo.initialized)  Topo.rebuildNodes();
      // Iter 283: persist the verification result onto the meta entry
      // so the row renderer can paint a ✓ next to verified arrivals.
      // Iter 287: also persist the actual sha hex (independent of
      // whether the sender provided one) so future arrivals can
      // dup-detect against it. verified:true only when the sender
      // sent a hash AND it matched — otherwise we still cache the
      // hex but don't claim verification.
      if (_verifyHex) {
        const metaKey = "source/" + finalName;
        const prev = _META.get(metaKey) || {};
        const next = { ...prev, sha: _verifyHex };
        if (_verifyResult === "ok") next.verified = true;
        _META.set(metaKey, next);
      }
      // Iter 287: surface content duplicates to the user. We DON'T
      // automatically deduplicate (the user may legitimately want
      // two copies, or want to compare the names); just warn.
      if (_dupExistingName && _dupExistingName !== finalName) {
        Toasts.push("⚠ '" + finalName + "' is byte-equal to existing '"
                    + _dupExistingName + "' (sha "
                    + _verifyHex.slice(0, 8) + ")",
                    "#ffd07c", 3200);
      }
      // Iter 259: defer toast through the burst rollup so a flood of
      // arrivals collapses into a single "beam in: N files" instead
      // of spamming one toast per file. Per-row flash + audio drop
      // still fire immediately for per-arrival feedback.
      // Iter 274: pass sender id through so the rollup toast can
      // attribute the burst ("from 4f2a" / "from 2 peers").
      // Iter 416: pass byte size through so the burst flush can sum
      // payload across the window.
      _recordRecvForBurst(finalName, m.from || null,
                          (blob && blob.size) || 0);
      // Iter 361: also cyan-pulse the peer chip so the user can
      // visually attribute the source-row arrival flash to the
      // peer mesh (vs. an OS drag-import or LAN POST, which both
      // also drop a row but don't involve the peer chip).
      try { _pulseBeamPeersBadgeRecv(); } catch (_) {}
      SFX.drop(1);
      // Iter 248: highlight the arrival in the source list so the
      // recipient can spot WHICH row just appeared in a long list
      // (the beam-in arc shows the panel but not the row). Pair with
      // an autoscroll so the row is on-screen during the flash.
      _flashRecvRow(finalName);
      _autoScrollSourceTo(finalName);
      // Iter 257: 3D arrival pulse — without this the recipient gets
      // zero feedback in ORBIT/TOPO modes (the existing arc lands on
      // the FILES source-panel coordinates, off-screen in 3D). flashCluster
      // hooks ORBIT's cluster-body glow ring + the new TOPO marker
      // flash. Shockwave + particle burst at the projected screen pos
      // give a visible cue when the user is actually IN a 3D mode.
      flashCluster(src, 1500);
      const _curMode = MODES[modeIdx];
      if ((_curMode === "ORBIT" || _curMode === "TOPO")
          && src._x != null && src._y != null) {
        Shockwave.push(src._x, src._y, "#a0ff7c",
                       { r1: 90, life: 720, width: 2 });
        if (typeof Particles !== "undefined" && Particles.burst) {
          Particles.burst(src._x, src._y, "#a0ff7c", 18);
        }
      }
      // Iter 213: log the inbound transfer to ActivityLog so the L-key
      // history overlay shows the provenance (file arrived from another
      // tab via beam, not from a local pinch).
      try {
        ActivityLog.push("(beam)", "source", [finalName], "move");
      } catch (e) { /* logging is best-effort */ }
      // Iter 231: ack the sender so they can show 'delivered to N/M'.
      // We ack with the ORIGINAL name (m.name), not the renamed
      // finalName, since the sender keys its in-flight tracker on the
      // name it sent.
      if (m.from && m.from !== _BEAM_PEER_ID) {
        try {
          _BEAM_CH.postMessage({
            kind: "beam-ack", to: m.from,
            from: _BEAM_PEER_ID, name: m.name,
          });
        } catch (e) {}
      }
      // FX: arc from top-right (where outbound beams went out) to the
      // source-panel center, so the user sees the file physically arrive.
      // Iter 266: in 3D modes, retarget the arc to the projected 3D
      // source-cluster center — otherwise the line ends at off-screen
      // FILES coords. Parity with the outbound arc origin fix below.
      // Iter 274: prefix the arc label with the sender's short peer
      // id ("4f2a foo.png") so multi-peer flows are attributable at a
      // glance.
      const r = Files.sourceRect();
      const _in3D = MODES[modeIdx] === "ORBIT"
                 || MODES[modeIdx] === "TOPO";
      let toXi = (r.x1 + r.x2) / 2;
      let toYi = (r.y1 + r.y2) / 2;
      if (_in3D && src._x != null && src._y != null) {
        toXi = src._x; toYi = src._y;
      }
      const _sender = m.from ? _peerShort(m.from) : "?";
      // Iter 513: ellipsis on BeamFX label name truncation (was hard
      // 18-char slice).
      const _fnL = finalName || "";
      const _fnLs = _fnL.length > 18
        ? _fnL.slice(0, 17) + "…" : _fnL;
      BeamFX.emit({
        fromX: W - 40, fromY: 40,
        toX: toXi, toY: toYi,
        label: _sender + " " + _fnLs,
        dir:   "in",
      });
    } catch (err) {
      Toasts.push("beam in failed", "#ff7c8a", 1500);
    }
  });
}

// ============================================================ trash confirm
const TRASH_CONFIRM_MS = 3000;
const pendingTrash = { active: false, files: [], target: null,
  startT: 0, confirmHand: "L" };

function armTrash(files, target, confirmHand) {
  pendingTrash.active = true;
  pendingTrash.files = files.slice();
  pendingTrash.target = target;
  pendingTrash.startT = performance.now();
  pendingTrash.confirmHand = confirmHand;
  // Iter 133: audible cue on arm so the user knows the two-hand confirm
  // gate just opened. Matches the trash modal's visual rim pop.
  SFX.click();
}
function updateTrash(hands) {
  if (!pendingTrash.active) return;
  const elapsed = performance.now() - pendingTrash.startT;
  const ch = hands[pendingTrash.confirmHand];
  if (ch && isFist(ch)) {
    // Confirm: visually remove from source cluster AND move on disk.
    const fromCluster = pendingTrash.target.from;
    const dst = pendingTrash.target.to;
    const files = pendingTrash.files.slice();
    // Iter 410: pre-sum bytes BEFORE the meta-transfer loop rekeys
    // entries from "<src>/X" to "trash/X". Surfaces bytes reclaimed
    // in the confirmation toast — useful context for a destructive
    // 2-hand-confirm action (same impulse as Iter 401/402).
    let _trashBytes = 0;
    let _trashBytesOK = true;
    for (const _f of files) {
      const _m = _META.get(fromCluster.name + "/" + _f);
      if (_m && _m.size != null) _trashBytes += _m.size;
      else { _trashBytesOK = false; break; }
    }
    for (const f of files) {
      fromCluster.files = fromCluster.files.filter(x => x !== f);
      // Iter 334: meta transfer to trash so source/X doesn't linger
      // and pollute the dup-detection walk. Trash isn't enumerated
      // in dst.files but the meta entry should still relocate.
      _metaTransferOnMove(fromCluster, dst, f);
    }
    Particles.burst(W / 2, H / 2, dst.color, 40);
    Shockwave.push(W / 2, H / 2, dst.color, { r1: 140, life: 620, width: 3 });
    SFX.trash();
    flashCluster(dst);
    const _trashSz = (_trashBytesOK && _trashBytes > 0)
      ? " (" + formatSize(_trashBytes) + ")"
      : "";
    Toasts.push("trashed " + files.length + " file"
                + (files.length > 1 ? "s" : "") + _trashSz,
                dst.color);
    ActivityLog.push(fromCluster.name, dst.name, files, "trash");
    UndoStack.push(fromCluster, dst, files, "trash");
    Stats.bump("trash", files.length);
    DeltaBadges.push(fromCluster, -files.length);
    if (WS.handle) {
      enqueueOp("trash", async () => {
        for (const f of files) await realTrash(fromCluster.name, f);
      });
    } else {
      Toasts.push("(visual only - press O)", "#888", 2200);
    }
    pendingTrash.active = false;
  } else if (ch && isPalm(ch)) {
    // Iter 132: parity with cv2 Iter 131 — surface cancel/timeout
    // reasons so the modal vanishing isn't ambiguous.
    pendingTrash.active = false;
    Toasts.push("trash cancelled (palm)", "#888", 1100);
    SFX.click();
  } else if (elapsed > TRASH_CONFIRM_MS) {
    pendingTrash.active = false;
    Toasts.push("trash cancelled (timeout)", "#888", 1100);
  }
}
function drawTrashModal() {
  if (!pendingTrash.active) return;
  const elapsed = performance.now() - pendingTrash.startT;
  const frac = Math.max(0, 1 - elapsed / TRASH_CONFIRM_MS);
  const cyc = H / 2;
  // Urgency: final 30% pulses the rim + outer glow in increasing intensity.
  // Pulse rate quickens as time runs out (period 480ms -> 220ms).
  const urgency = frac < 0.3 ? (1 - frac / 0.3) : 0;
  const period = 480 - 260 * urgency;
  const pulse = 0.5 + 0.5 * Math.sin(performance.now() / (period / 6.28));
  // Backdrop
  ctx.fillStyle = "rgba(0,0,0,0.55)";
  ctx.fillRect(0, 0, W, H);
  // Modal
  const mw = 520, mh = 150;
  const mx = W / 2 - mw / 2, my = cyc - mh / 2;
  // Outer glow during urgency phase (drawn under the modal so it bleeds
  // around the perimeter).
  if (urgency > 0) {
    ctx.save();
    ctx.shadowColor = "#ff5566";
    ctx.shadowBlur = 18 + 22 * urgency * pulse;
    ctx.fillStyle = "rgba(255, 80, 100, " + (0.18 * urgency).toFixed(3) + ")";
    ctx.fillRect(mx - 4, my - 4, mw + 8, mh + 8);
    ctx.restore();
  }
  ctx.fillStyle = "rgba(20,8,12,0.94)";
  ctx.fillRect(mx, my, mw, mh);
  // Rim color brightens / saturates with urgency
  const rim = urgency > 0
    ? "rgba(255, " + Math.round(124 - 70 * urgency * pulse) + ", "
                   + Math.round(138 - 90 * urgency * pulse) + ", 1)"
    : "#ff7c8a";
  ctx.strokeStyle = rim;
  ctx.lineWidth = 2 + 2 * urgency * pulse;
  ctx.strokeRect(mx, my, mw, mh);
  ctx.textAlign = "center";
  ctx.fillStyle = "#ff7c8a";
  ctx.font = "600 22px 'JetBrains Mono', monospace";
  // Iter 146: single-file trash names the file directly in the title;
  // mirrors cv2 Iter 145.
  // Iter 147: clamp long filenames so the title doesn't overflow the
  // 520px modal (16px monospace ≈ 9.6 px/char → ~50 chars fit max).
  const n = pendingTrash.files.length;
  const truncName = (s) => s.length > 38 ? s.slice(0, 35) + "…" : s;
  // Iter 441: append byte total to the trash confirm title so the
  // user sees how much is about to leave before fist-committing.
  // Pre-summed from _META; falls back silently when missing.
  let _ttBytes = 0;
  let _ttBytesOK = true;
  const _fromName = pendingTrash.target && pendingTrash.target.from
                  && pendingTrash.target.from.name;
  if (_fromName) {
    for (const _f of pendingTrash.files) {
      const _m = _META.get(_fromName + "/" + _f);
      if (_m && _m.size != null) _ttBytes += _m.size;
      else { _ttBytesOK = false; break; }
    }
  } else {
    _ttBytesOK = false;
  }
  const _ttBsz = (_ttBytesOK && _ttBytes > 0)
    ? "  (" + formatSize(_ttBytes) + ")"
    : "";
  const title = n === 1
    ? `TRASH  ${truncName(pendingTrash.files[0])}${_ttBsz}`
    : `TRASH ${n} FILES${_ttBsz}`;
  ctx.fillText(title, W / 2, my + 50);
  ctx.fillStyle = "#bbb";
  ctx.font = "12px 'JetBrains Mono', monospace";
  ctx.fillText(`${pendingTrash.confirmHand === "L" ? "LEFT" : "RIGHT"} FIST = CONFIRM   ·   PALM / WAIT = CANCEL`,
               W / 2, my + 78);
  // Suppress the duplicate file-list row when the title already names the
  // single file; for 2+ files keep the joined preview row.
  if (n > 1) {
    ctx.fillStyle = "#888";
    ctx.font = "11px 'JetBrains Mono', monospace";
    // Iter 148: cap the joined preview at 3 names so a deep multi-trash
    // doesn't blow past the modal width. Remaining count summarised.
    let preview;
    if (n <= 3) {
      preview = pendingTrash.files.join("  ·  ");
    } else {
      preview = pendingTrash.files.slice(0, 3).join("  ·  ")
              + "  ·  + " + (n - 3) + " more";
    }
    ctx.fillText(preview, W / 2, my + 102);
  }
  // Countdown bar
  ctx.fillStyle = "rgba(255,124,138,0.35)";
  ctx.fillRect(mx + 20, my + mh - 18, mw - 40, 4);
  ctx.fillStyle = "#ff7c8a";
  ctx.fillRect(mx + 20, my + mh - 18, (mw - 40) * frac, 4);
  // Iter 472: surface remaining seconds numerically above the bar so
  // user reads "0.8s" not just bar-position. Helps under cognitive
  // load (fist gesture window is 3s; bar position alone is hard to
  // gauge mid-decision).
  const _remSec = (frac * (TRASH_CONFIRM_MS / 1000)).toFixed(1);
  ctx.fillStyle = "#ff7c8a";
  ctx.font = "10px 'JetBrains Mono', monospace";
  ctx.textAlign = "right";
  ctx.fillText(_remSec + "s", mx + mw - 20, my + mh - 22);
  ctx.textAlign = "left";
}

// Iter 187: LASSO multi-tag — press Q in FILES to arm, then drag the
// mouse to draw a freeform polygon. Every source row whose row center
// falls inside the polygon gets added to Files.tagged on release. ESC
// or Q again cancels. Future hand-driven version will feed the index
// fingertip position into the same points buffer.
const Lasso = {
  active: false,           // armed (waiting for mousedown)
  drawing: false,          // mouse held + dragging
  points: [],              // [{x, y}] in screen space
  arm() {
    if (modeIdx !== 0) {
      Toasts.push("lasso: switch to FILES mode first", "#888", 1100);
      SFX.click(); return;
    }
    // Iter 446: guard against arming when source is empty — would
    // let user draw a polygon over emptiness and commit zero rows
    // (parity w/ cv2; the 'no rows captured' toast covers post-draw
    // but this skips the wasted draw cycle).
    const _src = CLUSTER_DEFS.find(c => c.name === "source");
    if (!_src || Files.visibleSourceFiles(_src).length === 0) {
      Toasts.push("lasso: no source rows to capture", "#888", 1100);
      SFX.click(); return;
    }
    this.active = true;
    this.drawing = false;
    this.points = [];
    Toasts.push("lasso: drag to draw, Esc cancels", "#7cd6ff", 1400);
    SFX.click();
  },
  cancel() {
    if (!this.active && !this.drawing) return false;
    this.active = false;
    this.drawing = false;
    this.points = [];
    return true;
  },
  // Standard ray-cast point-in-polygon. Tolerates non-convex shapes,
  // which is the whole point of a freeform lasso vs a rubber-band rect.
  contains(x, y) {
    const pts = this.points;
    if (pts.length < 3) return false;
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const xi = pts[i].x, yi = pts[i].y;
      const xj = pts[j].x, yj = pts[j].y;
      const intersect = ((yi > y) !== (yj > y)) &&
        (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-9) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  },
  // Walk the visible source rows the same way Files.hitTest does, tag any
  // row whose center falls inside the polygon. Mirrors the Iter 175 tag
  // set — pinching a tagged source file batch-dispatches the rest.
  commit() {
    if (!this.drawing) { this.cancel(); return; }
    this.drawing = false;
    if (this.points.length < 3) {
      Toasts.push("lasso: too short — try again", "#888", 1100);
      this.cancel(); return;
    }
    const { src, r, visible, padTop, sw: w } = Files._sourceLayout();
    let tagged = 0;
    // Iter 420: track rows already tagged so we can distinguish
    // "no rows captured" (user missed them all) from "all N already
    // tagged" (user re-lassoed the same selection). Parity w/ cv2.
    // Iter 421: collect newly-tagged names so the toast can report
    // byte total of the new selection (parity w/ broader byte-
    // context arc — dispatch, trash, undo, import, beam, dry-run).
    let alreadyInside = 0;
    const newlyTagged = [];
    for (let i = 0; i < w.maxRows; i++) {
      const idx = w.top + i;
      if (idx >= visible.length) break;
      const y1 = r.y1 + padTop + i * (w.rowH + w.gap);
      const cx = (r.x1 + r.x2) / 2;
      const cy = y1 + w.rowH / 2;
      if (this.contains(cx, cy)) {
        if (Files.tagged.has(visible[idx])) {
          alreadyInside++;
        } else {
          Files.tagged.add(visible[idx]);
          newlyTagged.push(visible[idx]);
          tagged++;
        }
      }
    }
    if (tagged) {
      let _lsb = 0;
      let _lsbOK = true;
      for (const _nf of newlyTagged) {
        const _m = _META.get(src.name + "/" + _nf);
        if (_m && _m.size != null) _lsb += _m.size;
        else { _lsbOK = false; break; }
      }
      const _lsbSfx = (_lsbOK && _lsb > 0)
        ? ", " + formatSize(_lsb)
        : "";
      Toasts.push("lasso tagged " + tagged + _lsbSfx
                  + " (total " + Files.tagged.size + ")",
                  "#7cd6ff", 1500);
      SFX.drop(tagged);
    } else if (alreadyInside) {
      Toasts.push("lasso: " + alreadyInside + " already tagged (no change)",
                  "#888", 1400);
      SFX.click();
    } else {
      Toasts.push("lasso: no rows captured", "#888", 1100);
      SFX.click();
    }
    this.active = false;
    this.points = [];
  },
  render() {
    if (!this.active && !this.drawing) return;
    // Cursor crosshair so the user knows lasso is armed before mousedown.
    if (this.active && !this.drawing && Mouse.pos) {
      ctx.save();
      ctx.strokeStyle = "rgba(124, 214, 255, 0.45)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(Mouse.pos.x - 12, Mouse.pos.y);
      ctx.lineTo(Mouse.pos.x + 12, Mouse.pos.y);
      ctx.moveTo(Mouse.pos.x, Mouse.pos.y - 12);
      ctx.lineTo(Mouse.pos.x, Mouse.pos.y + 12);
      ctx.stroke();
      ctx.restore();
    }
    if (this.points.length < 2) return;
    ctx.save();
    // Translucent fill so the user can see what's enclosed mid-draw.
    ctx.fillStyle = "rgba(124, 214, 255, 0.08)";
    ctx.beginPath();
    ctx.moveTo(this.points[0].x, this.points[0].y);
    for (let i = 1; i < this.points.length; i++) {
      ctx.lineTo(this.points[i].x, this.points[i].y);
    }
    ctx.closePath();
    ctx.fill();
    // Glowing stroke
    ctx.shadowColor = "#7cd6ff";
    ctx.shadowBlur = 10;
    ctx.strokeStyle = "#7cd6ff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(this.points[0].x, this.points[0].y);
    for (let i = 1; i < this.points.length; i++) {
      ctx.lineTo(this.points[i].x, this.points[i].y);
    }
    ctx.stroke();
    ctx.restore();
    // Iter 419: realtime "N in" caption while drawing — counts source
    // rows whose center currently sits inside the in-flight polygon
    // so the user sees the selection grow without releasing. Parity
    // w/ cv2; saves a redraw when the count is off.
    if (this.drawing && this.points.length >= 3) {
      try {
        const { src, r, padTop, sw: w } = Files._sourceLayout();
        const visible = Files.visibleSourceFiles(src);
        let inside = 0;
        // Iter 455: also sum bytes of enclosed rows so user sees
        // impact ("12 in (4.2 MB)") growing before release — extends
        // the byte-context arc (commit already shows bytes post-
        // release; this closes the loop in real-time, parity w/ cv2).
        let _lbytes = 0;
        let _lbytesOK = true;
        for (let i = 0; i < w.maxRows; i++) {
          const idx = w.top + i;
          if (idx >= visible.length) break;
          const y1 = r.y1 + padTop + i * (w.rowH + w.gap);
          const cx = (r.x1 + r.x2) / 2;
          const cy = y1 + w.rowH / 2;
          if (this.contains(cx, cy)) {
            inside++;
            if (_lbytesOK) {
              const _m = _META.get(src.name + "/" + visible[idx]);
              if (_m && _m.size != null) _lbytes += _m.size;
              else _lbytesOK = false;
            }
          }
        }
        const _lbSfx = (_lbytesOK && _lbytes > 0)
          ? " (" + formatSize(_lbytes) + ")"
          : "";
        ctx.save();
        ctx.fillStyle = "rgba(8, 14, 22, 0.86)";
        const _txt = "LASSO drawing  ·  " + inside
                   + " in" + _lbSfx + "  ·  release to commit";
        ctx.font = "11px 'JetBrains Mono', monospace";
        const _tw = ctx.measureText(_txt).width;
        const _lx = (W - _tw) / 2 - 14;
        const _ly = H - 70;
        fillRound(_lx, _ly, _tw + 28, 28, 8);
        ctx.strokeStyle = "#7cd6ff";
        ctx.lineWidth = 1;
        strokeRound(_lx + 0.5, _ly + 0.5, _tw + 27, 27, 8);
        ctx.fillStyle = "#7cd6ff";
        ctx.fillText(_txt, _lx + 14, _ly + 18);
        ctx.restore();
      } catch (_) { /* layout query may fail mid-init */ }
    }
  },
};

// Iter 189: HOVER TOOLTIP — dwell ≥400ms with any pointer (mouse or
// fingertip) on a file row and a small tooltip pops up next to the
// pointer with the full untruncated filename, size, mtime, and an
// extension color stripe. No key press needed — the file shows
// itself when you look at it. TRIZ "continuous useful action".
const HoverTip = {
  file: null,
  from: null,
  startMs: 0,
  pos: null,
  DWELL_MS: 400,
  // Iter 191: two-stage escalation. At STAGE2_MS the tip grows to also
  // show the head of the file (text lines or an image thumbnail). The
  // longer you look, the more it tells you — TRIZ continuous useful
  // action that costs nothing on quick passes.
  STAGE2_MS: 1200,
  contentKind: null,    // "text" | "image" | "binary" | "no-workspace" | "error" | null
  contentText: null,    // up to 4 lines
  contentImg: null,     // HTMLImageElement
  _contentObjectUrl: null,
  _contentLoading: false,
  _contentFor: null,    // [from.name, file] tuple this content was fetched for
  // Suppress conditions: actively carrying, lasso open, modal up.
  _suppressed() {
    if (Files.grab) return true;
    if (Lasso.active || Lasso.drawing) return true;
    if (typeof Preview !== "undefined" && Preview.visible) return true;
    if (typeof Help !== "undefined" && Help.visible) return true;
    if (typeof History !== "undefined" && History.visible) return true;
    if (modeIdx !== 0) return true;
    return false;
  },
  _clearContent() {
    if (this._contentObjectUrl) {
      try { URL.revokeObjectURL(this._contentObjectUrl); } catch {}
    }
    this._contentObjectUrl = null;
    this.contentKind = null;
    this.contentText = null;
    this.contentImg = null;
    this._contentLoading = false;
    this._contentFor = null;
  },
  async _fetchContent(file, from) {
    const key = [from.name, file];
    this._contentLoading = true;
    if (!WS.handle || !WS.subs[from.name]) {
      this.contentKind = "no-workspace";
      this._contentLoading = false;
      this._contentFor = key;
      return;
    }
    try {
      const fh = await WS.subs[from.name].getFileHandle(file);
      const f  = await fh.getFile();
      const ext = (file.includes(".") ? file.split(".").pop() : "").toLowerCase();
      const IMG = new Set(["png", "jpg", "jpeg", "gif", "webp", "bmp"]);
      const TXT = new Set([
        "txt", "md", "py", "js", "ts", "tsx", "jsx", "json", "yaml", "yml",
        "csv", "html", "css", "log", "xml", "sh", "bat", "ini", "toml",
        "rs", "go", "java", "c", "cpp", "h", "hpp", "rb", "php"]);
      if (IMG.has(ext) && f.size <= 4 * 1024 * 1024) {
        this._contentObjectUrl = URL.createObjectURL(f);
        const img = new Image();
        img.src = this._contentObjectUrl;
        this.contentImg = img;
        this.contentKind = "image";
      } else if (TXT.has(ext) || (f.type && f.type.startsWith("text/"))) {
        const txt = await f.slice(0, 1024).text();
        this.contentText = txt.split("\n").slice(0, 4).map(
          ln => ln.length > 80 ? ln.slice(0, 78) + "…" : ln);
        this.contentKind = "text";
      } else {
        this.contentKind = "binary";
      }
    } catch (err) {
      this.contentKind = "error";
    } finally {
      this._contentLoading = false;
      this._contentFor = key;
    }
  },
  tick() {
    if (this._suppressed()) {
      if (this.file) this._clearContent();
      this.file = null; return;
    }
    // Try every pointer in order: hand fingertips first (more intentional),
    // mouse cursor last (so a parked mouse doesn't auto-trigger).
    const ptrs = [];
    if (typeof _LAST_HAND_PTRS !== "undefined") {
      for (const p of _LAST_HAND_PTRS) ptrs.push(p);
    }
    if (Mouse.pos) ptrs.push(Mouse.pos);
    let hit = null, hitPos = null;
    for (const p of ptrs) {
      const h = Files.hitTest(p);
      if (h) { hit = h; hitPos = p; break; }
    }
    if (!hit) {
      if (this.file) this._clearContent();
      this.file = null; return;
    }
    if (this.file !== hit.file || this.from !== hit.from) {
      this.file = hit.file;
      this.from = hit.from;
      this.startMs = performance.now();
      this._clearContent();
    }
    this.pos = hitPos;
    // Kick off content fetch as soon as we cross the stage-2 threshold.
    const dwell = performance.now() - this.startMs;
    if (dwell >= this.STAGE2_MS
        && this.contentKind === null
        && !this._contentLoading) {
      this._fetchContent(this.file, this.from);
    }
  },
  render() {
    if (!this.file || !this.pos) return;
    const dwell = performance.now() - this.startMs;
    if (dwell < this.DWELL_MS) return;
    // Fade-in across the first 200ms past the dwell threshold.
    const alpha = Math.min(1, (dwell - this.DWELL_MS) / 200);
    const meta = (typeof _META !== "undefined" && this.from)
      ? _META.get(this.from.name + "/" + this.file) : null;
    const sizeTxt = meta && meta.size != null ? formatSize(meta.size) : "";
    const ageTxt  = meta && meta.mtime ? formatTimeAgo(meta.mtime) : "";
    // Iter 457: surface "verified" provenance in the sub line when this
    // source file arrived via BEAM with a matching X-Content-SHA256
    // (same flag that paints the per-row ✓ in Iter 283). Source-only —
    // target chips don't carry that provenance. Reads where the user is
    // already looking so they don't have to scan for the row glyph.
    const verifiedTxt = (meta && meta.verified
                         && this.from && this.from.name === "source")
                      ? "verified" : "";
    const dot = this.file.lastIndexOf(".");
    const ext = (dot > 0 ? this.file.slice(dot + 1) : "").toUpperCase();
    // Iter 191: stage-2 layout grows the tip downward to fit content.
    const stage2 = dwell >= this.STAGE2_MS && this.contentKind !== null;
    let contentLines = [];
    if (stage2 && this.contentKind === "text" && this.contentText) {
      contentLines = this.contentText;
    } else if (stage2 && this.contentKind === "no-workspace") {
      contentLines = ["preview needs a workspace (press O)"];
    } else if (stage2 && this.contentKind === "binary") {
      contentLines = ["binary file"];
    } else if (stage2 && this.contentKind === "error") {
      contentLines = ["preview unavailable"];
    }
    const imgReady = stage2 && this.contentKind === "image"
                   && this.contentImg && this.contentImg.complete
                   && this.contentImg.naturalWidth > 0;
    ctx.save();
    ctx.globalAlpha = alpha;
    const padX = 12;
    ctx.font = "12px 'JetBrains Mono', monospace";
    const nameW = ctx.measureText(this.file).width;
    ctx.font = "10px 'JetBrains Mono', monospace";
    const subStr = [ext || "?", sizeTxt, ageTxt, verifiedTxt].filter(Boolean).join("  ·  ");
    const subW = ctx.measureText(subStr).width;
    let lineW = 0;
    for (const ln of contentLines) {
      lineW = Math.max(lineW, ctx.measureText(ln).width);
    }
    // Stage-2 width: extra room for content lines + optional image col.
    const imgW = imgReady ? 90 : 0;
    const imgPad = imgReady ? 12 : 0;
    const headerW = Math.max(nameW, subW);
    const bodyW = Math.max(lineW, headerW);
    const tipW = Math.min(W - 40, Math.max(160,
      bodyW + imgW + imgPad + padX * 2 + 12));
    const headerH = 44;
    const lineH = 14;
    // Iter 203: stage-2 footer reserves ~14px for the action hint row
    // ("V peek · C copy · N download · T tag · Y lock"). Pure passive
    // discoverability — the keys that operate on this file are listed
    // right where the user is already looking.
    const footerH = stage2 ? 14 : 0;
    const bodyH = stage2
      ? (Math.max(contentLines.length * lineH, imgReady ? 70 : 0) + 10 + footerH)
      : 0;
    const tipH = headerH + bodyH;
    let x = this.pos.x + 18;
    let y = this.pos.y - tipH - 12;
    if (x + tipW > W - 8) x = this.pos.x - tipW - 18;
    if (y < 8) y = this.pos.y + 18;
    if (y + tipH > H - 8) y = Math.max(8, H - 8 - tipH);
    // Backdrop
    ctx.shadowColor = "rgba(0, 0, 0, 0.55)";
    ctx.shadowBlur = 8;
    ctx.fillStyle = "rgba(10, 12, 18, 0.94)";
    fillRound(x, y, tipW, tipH, 8);
    ctx.shadowBlur = 0;
    ctx.strokeStyle = "rgba(124, 214, 255, 0.45)";
    ctx.lineWidth = 1;
    strokeRound(x + 0.5, y + 0.5, tipW - 1, tipH - 1, 8);
    // Extension color stripe (left edge), full height
    ctx.fillStyle = EXT_COLOR(ext);
    ctx.fillRect(x + 4, y + 6, 4, tipH - 12);
    // Filename (truncated to fit if extreme)
    ctx.fillStyle = "#f0f0f0";
    ctx.font = "12px 'JetBrains Mono', monospace";
    let name = this.file;
    const nameMaxW = tipW - padX * 2 - 16 - imgW - imgPad;
    while (ctx.measureText(name).width > nameMaxW && name.length > 8) {
      name = name.slice(0, -2);
    }
    if (name !== this.file) name = name.slice(0, -1) + "…";
    ctx.fillText(name, x + padX + 8, y + 18);
    // Sub line
    ctx.fillStyle = "#888";
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.fillText(subStr, x + padX + 8, y + 34);
    // Stage-2: divider + content
    if (stage2) {
      ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
      ctx.beginPath();
      ctx.moveTo(x + 8, y + headerH);
      ctx.lineTo(x + tipW - 8, y + headerH);
      ctx.stroke();
      const cx = x + padX + 8;
      const cy0 = y + headerH + 6;
      if (imgReady) {
        const iw = this.contentImg.naturalWidth;
        const ih = this.contentImg.naturalHeight;
        const sc = Math.min(imgW / iw, 70 / ih);
        const dw = iw * sc, dh = ih * sc;
        const ix = x + tipW - imgW - 8 + (imgW - dw) / 2;
        const iy = cy0 + (70 - dh) / 2;
        ctx.drawImage(this.contentImg, ix, iy, dw, dh);
      }
      if (contentLines.length) {
        ctx.fillStyle = "#bbb";
        ctx.font = "10px 'JetBrains Mono', monospace";
        for (let i = 0; i < contentLines.length; i++) {
          ctx.fillText(contentLines[i], cx, cy0 + 12 + i * lineH);
        }
      } else if (this.contentKind === "image" && !imgReady) {
        // Loading state during decode
        ctx.fillStyle = "#666";
        ctx.font = "10px 'JetBrains Mono', monospace";
        ctx.fillText("decoding image…", cx, cy0 + 16);
      } else if (this._contentLoading) {
        ctx.fillStyle = "#666";
        ctx.font = "10px 'JetBrains Mono', monospace";
        ctx.fillText("loading…", cx, cy0 + 16);
      }
      // Iter 203: action hint footer at the bottom of stage 2. Lists
      // the keys that operate on this file under any pointer. Source
      // rows get the full set; target chips get just V (peek).
      // Iter 460: verb swaps to the inverse when file is already in
      // that state (tagged -> "untag", locked -> "unlock", pinned ->
      // "unpin"), so the displayed key matches what pressing it would
      // do RIGHT NOW. Also surfaces * pin which was previously absent
      // from the hint despite being a source-only action. Parity w/ cv2.
      ctx.fillStyle = "rgba(160, 180, 210, 0.65)";
      ctx.font = "9px 'JetBrains Mono', monospace";
      let hint;
      if (this.from && this.from.name === "source") {
        const _tV = Files.tagged.has(this.file) ? "untag" : "tag";
        const _yV = Files.locked.has(this.file) ? "unlock" : "lock";
        const _pV = Files.pinned.has(this.file) ? "unpin" : "pin";
        hint = "V peek  ·  C copy  ·  N dl  ·  T " + _tV
             + "  ·  Y " + _yV + "  ·  * " + _pV;
      } else {
        hint = "V peek  ·  C copy";
      }
      ctx.fillText(hint, cx, y + tipH - 5);
    } else if (dwell >= this.STAGE2_MS - 200) {
      // Hint that more is coming: a thin progress bar across the bottom
      // edge of the tip showing the dwell crawling toward stage 2.
      // Iter 484: tint by EXT color so the bar previews the content's
      // family before the stage-2 fetch resolves — small ambient cue
      // that pairs with the left-edge stripe of the tip.
      const pct = Math.min(1, (dwell - (this.STAGE2_MS - 200)) / 200);
      const _bc = EXT_COLOR(ext) || "#7cd6ff";
      // Hex -> rgba(55%) so the bar stays subtle.
      let _br = "rgba(124, 214, 255, 0.55)";
      if (_bc.length === 7 && _bc[0] === "#") {
        const _r = parseInt(_bc.slice(1, 3), 16);
        const _g = parseInt(_bc.slice(3, 5), 16);
        const _b = parseInt(_bc.slice(5, 7), 16);
        if (!Number.isNaN(_r)) {
          _br = `rgba(${_r}, ${_g}, ${_b}, 0.55)`;
        }
      }
      ctx.fillStyle = _br;
      ctx.fillRect(x + 8, y + tipH - 3, (tipW - 16) * pct, 2);
    }
    ctx.restore();
  },
};

// Iter 196: TIMELINE STRIP — a horizontal mtime density plot at the
// bottom of the source panel. Each source file plots a small colored dot
// (extension color) positioned by its mtime between the oldest and the
// newest in the list. Pairs with Iter 195's age brightness: brightness
// tells you "how old", the timeline tells you "when relative to the
// rest". Read-only for now; a scrubber/filter pass can layer on top.
const Timeline = {
  H: 30,
  PAD_TOP: 6,
  // Iter 198: scrubber — playhead is 0..1 between min and max mtime.
  // 0 = no filtering (everything bright); >0 dims any row older than the
  // corresponding mtime to 35% alpha in the source-row render. Session-
  // local (cleared on reload, same as filter/tag).
  playhead: 0,
  dragging: false,
  // Last-rendered geometry cached so the mouse handler can hit-test the
  // handle without recomputing the strip layout.
  _geom: null,
  _bounds() {
    // Hit zone for the playhead handle — about 18px tall under the track.
    // Returns null when there's no timeline visible.
    return this._geom;
  },
  // Resolve current playhead to an mtime threshold. Below this -> dim.
  threshold() {
    const g = this._geom;
    if (!g || this.playhead <= 0) return null;
    return g.minT + (g.maxT - g.minT) * this.playhead;
  },
  // Mouse handlers — called from canvas listeners. Returns true if the
  // event was consumed (so the listener can skip its default action).
  onMouseDown(pos) {
    const g = this._geom;
    if (!g) return false;
    if (pos.y < g.y1 - 4 || pos.y > g.y2 + 18) return false;
    if (pos.x < g.x1 - 8 || pos.x > g.x2 + 8) return false;
    this.dragging = true;
    this.playhead = Math.max(0, Math.min(1,
      (pos.x - g.x1) / Math.max(1, g.x2 - g.x1)));
    return true;
  },
  onMouseMove(pos) {
    if (!this.dragging) return false;
    const g = this._geom;
    if (!g) { this.dragging = false; return false; }
    this.playhead = Math.max(0, Math.min(1,
      (pos.x - g.x1) / Math.max(1, g.x2 - g.x1)));
    return true;
  },
  onMouseUp() {
    if (!this.dragging) return false;
    this.dragging = false;
    // Re-clamp: if user dropped near x1, treat as "off" so a tiny
    // accidental drag doesn't leave the list partially dimmed.
    if (this.playhead < 0.04) this.playhead = 0;
    return true;
  },
  reset() { this.playhead = 0; this.dragging = false; },
  render() {
    if (modeIdx !== 0) { this._geom = null; return; }
    const src = CLUSTER_DEFS.find(c => c.name === "source");
    if (!src || src.files.length < 2) { this._geom = null; return; }
    const r = Files.sourceRect();
    const x1 = r.x1 + 14;
    const x2 = r.x2 - 14;
    const y2 = r.y2 - 8;
    const y1 = y2 - this.H + this.PAD_TOP;
    // Collect (file, mtime) pairs. Files with no meta fall back to "now"
    // so a brand-new file with no st_mtime sample still plots somewhere
    // sensible (the right edge).
    const pts = [];
    let minT = Infinity, maxT = -Infinity;
    for (const f of src.files) {
      const m = _META.get(src.name + "/" + f);
      const mt = (m && m.mtime) || Date.now();
      pts.push({ file: f, mtime: mt });
      if (mt < minT) minT = mt;
      if (mt > maxT) maxT = mt;
    }
    if (minT === maxT) {
      // All files share an mtime — show as a single centered cluster
      // instead of a meaningless flat line. Still useful to confirm
      // "the inbox is all one batch."
      maxT = minT + 1;
    }
    // Cache geometry for mouse handlers and the dim-check.
    this._geom = { x1, x2, y1, y2, minT, maxT };
    ctx.save();
    // Track line
    ctx.strokeStyle = "rgba(255, 255, 255, 0.10)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x1, (y1 + y2) / 2);
    ctx.lineTo(x2, (y1 + y2) / 2);
    ctx.stroke();
    // End ticks
    ctx.strokeStyle = "rgba(124, 214, 255, 0.45)";
    ctx.beginPath();
    ctx.moveTo(x1, y1); ctx.lineTo(x1, y2);
    ctx.moveTo(x2, y1); ctx.lineTo(x2, y2);
    ctx.stroke();
    // Iter 198: shaded "below threshold" band so the scrub effect is
    // obvious even before the user notices the row dimming.
    if (this.playhead > 0) {
      const px = x1 + (x2 - x1) * this.playhead;
      ctx.fillStyle = "rgba(0, 0, 0, 0.35)";
      ctx.fillRect(x1, y1, px - x1, y2 - y1);
    }
    // Dots
    const cy = (y1 + y2) / 2;
    const thr = this.threshold();
    for (const p of pts) {
      const t = (p.mtime - minT) / (maxT - minT);
      const x = x1 + (x2 - x1) * t;
      const dimmed = thr != null && p.mtime < thr;
      ctx.globalAlpha = dimmed ? 0.35 : 1.0;
      const dot = (p.mtime > maxT - 3600 * 1000) ? "#7cd6ff"  // <1h: accent
                  : EXT_COLOR((p.file.includes(".") ? p.file.split(".").pop()
                               : "").toUpperCase());
      ctx.fillStyle = dot;
      ctx.beginPath();
      ctx.arc(x, cy, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1.0;
    // Iter 198: playhead handle — small downward triangle on the
    // baseline. Brightens while dragging.
    if (this.playhead > 0 || this.dragging) {
      const px = x1 + (x2 - x1) * this.playhead;
      ctx.fillStyle = this.dragging ? "#7cd6ff" : "rgba(124, 214, 255, 0.85)";
      ctx.beginPath();
      ctx.moveTo(px - 5, y2 + 2);
      ctx.lineTo(px + 5, y2 + 2);
      ctx.lineTo(px,     y2 + 10);
      ctx.closePath();
      ctx.fill();
      // Vertical guide line through the track
      ctx.strokeStyle = "rgba(124, 214, 255, 0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, y1); ctx.lineTo(px, y2);
      ctx.stroke();
    }
    // Endpoint labels: oldest on the left, newest on the right.
    ctx.fillStyle = "rgba(255, 255, 255, 0.45)";
    ctx.font = "9px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillText(formatTimeAgo(minT), x1, y2 + 9);
    ctx.textAlign = "right";
    ctx.fillText(formatTimeAgo(maxT), x2, y2 + 9);
    // Caption — shows dimmed count when scrubber is engaged.
    let dimmedN = 0;
    if (thr != null) {
      for (const p of pts) if (p.mtime < thr) dimmedN++;
    }
    ctx.fillStyle = "rgba(255, 255, 255, 0.30)";
    ctx.textAlign = "center";
    // Iter 502: grammatical singular/plural — "1 file" vs "N files".
    const _tlw = pts.length === 1 ? "file" : "files";
    const cap = dimmedN
      ? "TIMELINE  ·  " + (pts.length - dimmedN) + " visible  ·  " + dimmedN + " dimmed"
      : "TIMELINE  ·  " + pts.length + " " + _tlw;
    ctx.fillText(cap, (x1 + x2) / 2, y2 + 9);
    ctx.textAlign = "left";
    ctx.restore();
  },
};

// ============================================================ FILES mode
const Files = {
  grab: null,    // { file, fromCluster, byHand, x, y }
  // Per-cluster scroll state. Keyed by cluster ref; value is integer top index.
  // _scrollF is the float accumulator so edge-scroll has sub-row velocity.
  scroll: new Map(),
  scrollF: new Map(),
  // Iter 170: live filter for the source panel. F focuses, typing narrows,
  // Esc clears. While active, alphanumeric / punctuation keystrokes feed
  // the filter buffer instead of falling through to mode-switch shortcuts.
  filter: "",          // current filter substring (lowercase)
  filterActive: false, // whether the input is focused
  // Iter 175: multi-select. T over a source file toggles its membership
  // in this set. When the user grabs ANY tagged file, the rest ride
  // along on the same dispatch (move / trash / flick / download).
  tagged: new Set(),
  // Iter 200: FILE LOCK — pinching a locked source file refuses to start
  // a grab, so an accidental pinch over a sensitive row can't dispatch.
  // Y toggles the lock on the file under any pointer.
  locked: new Set(),
  // Iter 201 / 217: AUTO-LOCK heuristic + persistent overrides. The base
  // disposition is decided by extension (SENSITIVE_EXTENSIONS auto-
  // locks). Two override sets persisted via Prefs capture user intent
  // on top of that — Y toggle flips between (re-)locking and unlocking
  // and updates whichever set is appropriate so reloads keep the
  // user's choices.
  manuallyLocked:   new Set(Prefs.get("manually_locked", []) || []),
  manuallyUnlocked: new Set(Prefs.get("manually_unlocked", []) || []),
  // Iter 272: PIN source files to the top of the list regardless of
  // sort mode. Persisted across reloads so the user's "currently
  // working on these" set survives a refresh.
  pinned: new Set(Prefs.get("pinned", []) || []),
  // Iter 264: AUTO-SORT DRY-RUN. Shift+A computes the routing plan
  // and stashes it here; render() draws animated lines from each
  // source row to its destination so the user can see WHERE files
  // would land before pressing A to commit. Expires automatically
  // after PREVIEW_LIFE_MS; ESC clears immediately.
  _dryRunPlan: null,        // Map(filename -> destCluster) or null
  _dryRunUntil: 0,
  DRY_RUN_LIFE_MS: 5000,
  // Iter 245: HAND-OFF state. Parity with cv2 Iter 235 — once a grab is
  // older than the DUP window, a fresh pinch by the OTHER hand within
  // HANDOFF_RADIUS_PX of the chip arms a baton-pass. If the carrying
  // hand releases while the other hand is still pinching AND within
  // HANDOFF_WINDOW_MS, the grab transfers instead of dispatching.
  // Lets the user pass a file across the body without setting it down.
  _handoffState: null,    // { otherHand: "L"|"R", armedMs }
  HANDOFF_RADIUS_PX: 110,
  HANDOFF_WINDOW_MS: 450,
  visibleSourceFiles(src) {
    if (!this.filter) return src.files;
    const q = this.filter;
    return src.files.filter(f => f.toLowerCase().includes(q));
  },
  // Iter 172: TRIZ "cushion in advance" — guess which target cluster the
  // user probably wants for the file being carried, based on which cluster
  // already has the most files of the same extension. Excludes the source
  // cluster and trash. Returns null if all candidates are tied at zero
  // affinity (e.g. brand-new extension, nothing to learn from yet).
  suggestTarget(file, srcCluster) {
    if (!file) return null;
    const dot = file.lastIndexOf(".");
    if (dot <= 0) return null;
    const ext = file.slice(dot).toLowerCase();
    let best = null, bestN = 0;
    for (const c of CLUSTER_DEFS) {
      if (c === srcCluster) continue;
      if (c.kind === "trash") continue;
      let n = 0;
      for (const f of c.files) {
        const di = f.lastIndexOf(".");
        if (di > 0 && f.slice(di).toLowerCase() === ext) n++;
      }
      if (n > bestN) { bestN = n; best = c; }
    }
    return bestN > 0 ? best : null;
  },
  // Iter 186: every (non-trash, non-source-cluster) target that already
  // contains a file with the same lowercase basename as the carried one.
  // Drives the DUPLICATE warning halo — drop logic is unchanged
  // (writeBlob's unique-name suffixing still produces 'name (1).ext'),
  // but the user is warned BEFORE the surprise rename.
  duplicateTargets(file, srcCluster) {
    if (!file) return new Set();
    const lower = file.toLowerCase();
    const out = new Set();
    for (const c of CLUSTER_DEFS) {
      if (c === srcCluster) continue;
      if (c.kind === "trash") continue;
      for (const f of c.files) {
        if (f.toLowerCase() === lower) { out.add(c); break; }
      }
    }
    return out;
  },
  // Iter 170: unified source-panel layout so hitTest and render iterate
  // the same list with the same scroll window (filter forces top=0).
  // Iter 196: footer pad bumped from 22 to 54 to make room for the
  // Timeline strip at the bottom of the panel. One row fewer fits, but
  // the strip pays for itself with always-visible chronology.
  _sourceLayout() {
    const src = CLUSTER_DEFS.find(c => c.name === "source");
    const r = this.sourceRect();
    const visible = this.visibleSourceFiles(src);
    const padTop = 56;
    const padBot = 54;
    let sw;
    if (this.filter) {
      const rowH = 28, gap = 6;
      const usable = r.y2 - r.y1 - padTop - padBot;
      const maxRows = Math.max(1, Math.floor((usable + gap) / (rowH + gap)));
      sw = { top: 0, maxRows, rowH, gap };
    } else {
      sw = this._scrollWin(src, r, padTop, padBot);
    }
    return { src, r, visible, padTop, sw };
  },
  // Sort mode for the visible file lists. Cycles via the X key.
  // Mutates underlying cluster.files in place so hit-tests + render stay
  // in sync without needing a separate sorted view.
  sortMode: Prefs.get("sortMode", "name"),  // "name" | "size" | "mtime"
  applySort() {
    const key = this.sortMode;
    const cmpName = (a, b) => a.localeCompare(b);
    // Iter 272: pinned source files float to the top regardless of
    // active sort. Two files both pinned (or both unpinned) sort by
    // the active key as before; pinned beats unpinned. Source-only —
    // target zones aren't pinnable.
    const pinned = this.pinned || new Set();
    const pinKey = (cName, f) => (cName === "source" && pinned.has(f)) ? 1 : 0;
    const withPin = (cName, cmp) => (a, b) => {
      const pa = pinKey(cName, a), pb = pinKey(cName, b);
      if (pa !== pb) return pb - pa;
      return cmp(a, b);
    };
    for (const c of CLUSTER_DEFS) {
      if (!c.files) continue;
      if (key === "name") {
        c.files.sort(withPin(c.name, cmpName));
      } else if (key === "size") {
        c.files.sort(withPin(c.name, (a, b) => {
          const ma = _META.get(c.name + "/" + a);
          const mb = _META.get(c.name + "/" + b);
          const sa = (ma && ma.size) || 0;
          const sb = (mb && mb.size) || 0;
          if (sa !== sb) return sb - sa;       // largest first
          return cmpName(a, b);
        }));
      } else if (key === "mtime") {
        c.files.sort(withPin(c.name, (a, b) => {
          const ma = _META.get(c.name + "/" + a);
          const mb = _META.get(c.name + "/" + b);
          const ta = (ma && ma.mtime) || 0;
          const tb = (mb && mb.mtime) || 0;
          if (ta !== tb) return tb - ta;       // newest first
          return cmpName(a, b);
        }));
      }
    }
    // Iter 201: applySort is the canonical "source list has changed" hook
    // (called from workspace attach, demo init, drag-drop import, every
    // dispatch). Piggy-back AUTO-LOCK so newly-arrived .env / .key / .pem
    // are protected immediately.
    if (typeof applyAutoLock === "function") applyAutoLock();
  },
  cycleSort() {
    const order = ["name", "size", "mtime"];
    this.sortMode = order[(order.indexOf(this.sortMode) + 1) % order.length];
    this.applySort();
    Prefs.set("sortMode", this.sortMode);
  },
  // Iter 169: y1 pushed from 90 to 130 so the source-panel header
  // ('source' label + 'N files · size' subtitle) clears the Stats pill
  // at (32, 102, ~150, 22) on the left edge. Stats overlaid the header.
  sourceRect: () => ({ x1: 30, y1: 130, x2: 300, y2: H - 40 }),
  zoneRects() {
    const x1 = W - 320, x2 = W - 30;
    const y0 = 100, row = 160, gap = 20;
    const targets = CLUSTER_DEFS.filter(c => c.name !== "source");
    // Iter 298: user-drawn clusters (those carrying _customRect) get
    // their drawn rect; stock clusters keep the auto-layout so the
    // original archive/keep/trash zones don't shrink when the user
    // adds custom ones.
    const stock = targets.filter(c => !c._customRect);
    const out = stock.map((c, i) => ({
      cluster: c,
      x1, y1: y0 + i * (row + gap),
      x2, y2: y0 + i * (row + gap) + row,
    }));
    for (const c of targets) {
      if (c._customRect) {
        out.push({ cluster: c, ...c._customRect });
      }
    }
    return out;
  },
  // Returns {top, maxRows} for a cluster. maxRows is how many rows fit in the
  // rect; top is clamped to [0, max(0, total-maxRows)].
  _scrollWin(cluster, rect, padTop, footerPad) {
    const rowH = 28, gap = 6;
    const usable = rect.y2 - rect.y1 - padTop - footerPad;
    const maxRows = Math.max(1, Math.floor((usable + gap) / (rowH + gap)));
    const total = cluster.files.length;
    const maxTop = Math.max(0, total - maxRows);
    let top = this.scroll.get(cluster) || 0;
    if (top > maxTop) {
      top = maxTop;
      this.scroll.set(cluster, top);
      this.scrollF.set(cluster, top);
    }
    return { top, maxRows, rowH, gap };
  },
  hitTest(pos) {
    // source list  (Iter 170: uses _sourceLayout so filtered rows hit-test correctly)
    const { src, r, visible, padTop, sw: w } = this._sourceLayout();
    if (pos.x >= r.x1 && pos.x <= r.x2) {
      for (let i = 0; i < w.maxRows; i++) {
        const idx = w.top + i;
        if (idx >= visible.length) break;
        const y1 = r.y1 + padTop + i * (w.rowH + w.gap);
        const y2 = y1 + w.rowH;
        if (pos.y >= y1 && pos.y <= y2) return { file: visible[idx], from: src };
      }
    }
    // chips inside target zones
    for (const z of this.zoneRects()) {
      if (z.cluster.kind === "trash") continue;
      if (pos.x < z.x1 || pos.x > z.x2) continue;
      const wz = this._scrollWin(z.cluster, z, 64, 18);
      for (let i = 0; i < wz.maxRows; i++) {
        const idx = wz.top + i;
        if (idx >= z.cluster.files.length) break;
        const y1 = z.y1 + 64 + i * (wz.rowH + wz.gap);
        const y2 = y1 + wz.rowH;
        if (pos.y >= y1 && pos.y <= y2) return { file: z.cluster.files[idx], from: z.cluster };
      }
    }
    return null;
  },
  // Apply edge-pointing scroll input for a single rect/cluster.
  // pointers: array of {x, y}. dt: seconds. Mutates this.scroll/scrollF.
  _applyEdgeScroll(cluster, rect, pointers, dt) {
    const total = cluster.files.length;
    const padTop = (cluster.name === "source") ? 56 : 64;
    const footerPad = (cluster.name === "source") ? 22 : 18;
    const w = this._scrollWin(cluster, rect, padTop, footerPad);
    if (total <= w.maxRows) return;
    let rate = 0;
    for (const p of pointers) {
      if (p.x < rect.x1 || p.x > rect.x2 || p.y < rect.y1 || p.y > rect.y2) continue;
      const norm = (p.y - rect.y1) / Math.max(1, rect.y2 - rect.y1);
      if (norm < 0.12)      rate = -((0.12 - norm) / 0.12) * 12;
      else if (norm > 0.88) rate = +((norm - 0.88) / 0.12) * 12;
      if (rate !== 0) break;
    }
    if (rate === 0) return;
    const cur = this.scrollF.get(cluster) || 0;
    const maxTop = Math.max(0, total - w.maxRows);
    const nxt = Math.max(0, Math.min(maxTop, cur + rate * dt));
    this.scrollF.set(cluster, nxt);
    this.scroll.set(cluster, Math.round(nxt));
  },
  dropTarget(pos) {
    for (const z of this.zoneRects()) {
      if (pos.x >= z.x1 && pos.x <= z.x2 && pos.y >= z.y1 && pos.y <= z.y2) {
        return z.cluster;
      }
    }
    const sr = this.sourceRect();
    if (pos.x >= sr.x1 && pos.x <= sr.x2 && pos.y >= sr.y1 && pos.y <= sr.y2) {
      return CLUSTER_DEFS.find(c => c.name === "source");
    }
    return null;
  },
  // Flick-to-dispatch: when release happens off-target but with momentum,
  // throw the file toward whichever cluster lies along the velocity vector.
  // Returns the chosen cluster or null. Excludes `fromCluster` so a flick
  // back to where you came from is a no-op.
  flickTarget(pos, vx, vy, fromCluster) {
    const speed = Math.hypot(vx || 0, vy || 0);
    if (speed < 6) return null;             // too slow -- not a flick
    const nvx = vx / speed, nvy = vy / speed;
    const candidates = [];
    for (const z of this.zoneRects()) {
      candidates.push({
        cluster: z.cluster,
        cx: (z.x1 + z.x2) / 2, cy: (z.y1 + z.y2) / 2,
      });
    }
    // Include source as a return target when the user is carrying from a zone.
    const src = CLUSTER_DEFS.find(c => c.name === "source");
    if (src && fromCluster !== src) {
      const r = this.sourceRect();
      candidates.push({
        cluster: src, cx: (r.x1 + r.x2) / 2, cy: (r.y1 + r.y2) / 2,
      });
    }
    let best = null, bestScore = -Infinity;
    for (const c of candidates) {
      if (c.cluster === fromCluster) continue;
      const dx = c.cx - pos.x, dy = c.cy - pos.y;
      const dist = Math.hypot(dx, dy);
      if (dist < 1) continue;
      // Cosine angle between velocity and direction-to-cluster.
      const cosA = (dx * nvx + dy * nvy) / dist;
      if (cosA < 0.7) continue;             // > 45 deg off -- ignore
      // Score: prefer well-aligned AND nearby. Weight cosA high.
      const score = cosA * 2 - dist / 1000;
      if (score > bestScore) { bestScore = score; best = c.cluster; }
    }
    return best;
  },
  lostFrames: 0,

  update(hands) {
    if (pendingTrash.active) return;

    // Iter 389: one-shot announce on first FILES entry per session
    // when user-drawn clusters were restored from localStorage at
    // boot. Surfaces the persistence so users don't have to delete +
    // redraw to confirm it survived. Parity w/ cv2 388.
    if (!_RESTORED_USER_CLUSTERS_ANNOUNCED) {
      const _n = _RESTORED_USER_CLUSTER_COUNT;
      if (_n > 0) {
        Toasts.push("restored " + _n + " custom cluster"
                    + (_n === 1 ? "" : "s"),
                    "#7cd6ff", 1800);
      }
      _RESTORED_USER_CLUSTERS_ANNOUNCED = true;
    }

    // Always advance pinch state for both labels (hysteresis lives there).
    const prevP = { L: Pinch.on.L, R: Pinch.on.R };
    Pinch.update("L", hands.L);
    Pinch.update("R", hands.R);
    const isP = { L: Pinch.on.L, R: Pinch.on.R };

    // Edge-pointing scroll. Run every frame, regardless of grab/pinch, so the
    // user can scroll while still holding an item (handy when scanning the
    // destination list for the right cluster). Use index tips of any visible
    // hand AND the mouse position (when present) as candidate pointers.
    const ptrs = [];
    if (hands.L) ptrs.push(lmToScreen(hands.L, 8));
    if (hands.R) ptrs.push(lmToScreen(hands.R, 8));
    if (typeof Mouse !== "undefined" && Mouse.pos) ptrs.push(Mouse.pos);
    this._lastPointers = ptrs;
    if (ptrs.length) {
      const sr = this.sourceRect();
      const src = CLUSTER_DEFS.find(c => c.name === "source");
      this._applyEdgeScroll(src, sr, ptrs, 1 / 60);
      for (const z of this.zoneRects()) {
        if (z.cluster.kind === "trash") continue;
        this._applyEdgeScroll(z.cluster, z, ptrs, 1 / 60);
      }
    }

    // ---- Active grab: identity-track by proximity to last drag pos.
    // The screen-X label classifier flips when a hand crosses the midline;
    // following the label would drop the grab. Following the closest visible
    // hand to the anchor survives the flip.
    if (this.grab) {
      // Iter 221: TWO-PINCH DUPLICATE detection (parity w/ cv2 Iter 220).
      // If the OTHER hand fresh-pinches on the same source file within
      // DUP_WINDOW_MS of this grab starting, cancel the grab and copy
      // the file instead. Two hands saying YES = deliberate duplicate.
      const DUP_WINDOW_MS = 250;
      const grabAge = performance.now() - (this.grab._startMs || 0);
      if (grabAge < DUP_WINDOW_MS
          && this.grab.from && this.grab.from.name === "source"
          && (this.grab.byHand === "L" || this.grab.byHand === "R")) {
        const otherLab = this.grab.byHand === "L" ? "R" : "L";
        if (isP[otherLab] && !prevP[otherLab] && hands[otherLab]) {
          const p2 = pinchPoint(hands[otherLab]);
          const hit2 = this.hitTest(p2);
          if (hit2 && hit2.file === this.grab.file
              && hit2.from === this.grab.from) {
            const duped = this.grab.file;
            const fromCluster = this.grab.from;
            this.grab = null;
            this.tagged.clear();
            this.lostFrames = 0;
            duplicateInSource(fromCluster, duped);
            return;
          }
        }
      }
      // Iter 245: HAND-OFF arming. After the DUP window has expired (so
      // a near-simultaneous double-pinch doesn't accidentally arm),
      // watch for a fresh pinch from the OTHER hand close to the chip.
      // Release will check this state and transfer instead of dispatch.
      if (grabAge >= DUP_WINDOW_MS
          && (this.grab.byHand === "L" || this.grab.byHand === "R")) {
        const otherLab = this.grab.byHand === "L" ? "R" : "L";
        const otherLms = hands[otherLab];
        if (otherLms && isP[otherLab] && !prevP[otherLab]) {
          const op = pinchPoint(otherLms);
          const d = Math.hypot(op.x - this.grab.x, op.y - this.grab.y);
          if (d <= this.HANDOFF_RADIUS_PX) {
            this._handoffState = {
              otherHand: otherLab,
              armedMs: performance.now(),
            };
          }
        }
        // Clear arming if the receiving hand stops pinching.
        if (this._handoffState
            && this._handoffState.otherHand === otherLab
            && !isP[otherLab]) {
          this._handoffState = null;
        }
        // Expire stale arming after the window.
        if (this._handoffState
            && performance.now() - this._handoffState.armedMs
               > this.HANDOFF_WINDOW_MS) {
          this._handoffState = null;
        }
      }
      const cands = [];
      if (hands.L) cands.push({ lab: "L", lms: hands.L, pos: pinchPoint(hands.L) });
      if (hands.R) cands.push({ lab: "R", lms: hands.R, pos: pinchPoint(hands.R) });

      if (!cands.length) {
        this.lostFrames++;
        if (this.lostFrames > 15) { this.grab = null; this.lostFrames = 0; }
        return;
      }
      const anchor = { x: this.grab.x, y: this.grab.y };
      let best = cands[0];
      let bestD = Math.hypot(best.pos.x - anchor.x, best.pos.y - anchor.y);
      for (let i = 1; i < cands.length; i++) {
        const d = Math.hypot(cands[i].pos.x - anchor.x, cands[i].pos.y - anchor.y);
        if (d < bestD) { best = cands[i]; bestD = d; }
      }
      // A 350+ px jump is almost certainly a different physical hand.
      if (bestD > 350) {
        this.lostFrames++;
        if (this.lostFrames > 15) { this.grab = null; this.lostFrames = 0; }
        return;
      }
      this.lostFrames = 0;
      this.grab.byHand = best.lab;  // for visual debug only

      const stillPinching = pinchRatio(best.lms) < 0.62;
      if (stillPinching) {
        // EMA-smoothed motion vector — drives velocity-biased drop burst.
        const ndx = best.pos.x - this.grab.x;
        const ndy = best.pos.y - this.grab.y;
        this.grab._vx = (this.grab._vx || 0) * 0.7 + ndx * 0.3;
        this.grab._vy = (this.grab._vy || 0) * 0.7 + ndy * 0.3;
        this.grab.x = best.pos.x;
        this.grab.y = best.pos.y;
      } else {
        // Iter 245: HAND-OFF intercept. If the other hand is currently
        // pinching AND we armed within the window, transfer the grab
        // to that hand instead of dispatching. Drag pos jumps to the
        // receiver's pinch point and velocity resets — the user feels
        // like the file was caught mid-air. Re-stamping _startMs
        // prevents the DUP window from re-triggering on the new hand.
        const ho = this._handoffState;
        if (ho
            && hands[ho.otherHand]
            && isP[ho.otherHand]
            && performance.now() - ho.armedMs <= this.HANDOFF_WINDOW_MS) {
          const newPos = pinchPoint(hands[ho.otherHand]);
          this.grab.x = newPos.x;
          this.grab.y = newPos.y;
          this.grab.byHand = ho.otherHand;
          this.grab._vx = 0;
          this.grab._vy = 0;
          this.grab._startMs = performance.now();
          this._handoffState = null;
          this.lostFrames = 0;
          if (typeof Particles !== "undefined" && Particles.burst) {
            Particles.burst(this.grab.x, this.grab.y, "#7cd6ff", 14);
          }
          Toasts.push("hand-off -> " + ho.otherHand, "#7cd6ff", 1100);
          SFX.click();
          return;
        }
        // Iter 250: TOP-edge release with upward velocity = BEAM.
        // The user yanks the file off the screen toward "the network."
        // Mirrors the bottom-edge download tray (Iter 174) but for
        // cross-machine / cross-tab transfer. Re-dispatches as a
        // synthetic B keypress so the existing B handler owns the
        // single beam code path — peer counting, LAN POST, ack
        // aggregation, arc FX, ActivityLog all stay in one place.
        if (this.grab.y < 80 && (this.grab._vy || 0) < -4
            && this.grab.from && this.grab.from.name === "source"
            && (_beamPeerCount() > 0
                || Prefs.get("lan_endpoint", ""))) {
          try {
            window.dispatchEvent(new KeyboardEvent("keydown", { key: "b" }));
          } catch (_) {}
          this.tagged.clear();
          this.grab = null;
          return;
        }
        // Iter 174: bottom-edge release with downward velocity = DOWNLOAD.
        // The user yanks the file off the screen toward the OS download
        // tray. Checked before drop-target so a flick across the bottom
        // doesn't get hijacked by a target cluster.
        if (this.grab.y > H - 40 && (this.grab._vy || 0) > 4) {
          // Iter 175: download the whole batch when tags are present.
          // Iter 423: suppress per-file toasts for batches and fire a
          // single summary (parity w/ N-key batch path).
          const batch = [this.grab.file, ...(this.grab.bonusFiles || [])];
          if (batch.length > 1) {
            const _grabFrom = this.grab.from;
            (async () => {
              let _t = 0, _ok = 0;
              for (const f of batch) {
                const sz = await downloadFile(_grabFrom, f, { quiet: true });
                if (sz != null) { _t += sz; _ok++; }
              }
              if (_ok > 0) {
                Toasts.push("downloaded " + _ok + " of " + batch.length
                            + "  ·  " + formatSize(_t),
                            "#a0ff7c", 1800);
              }
            })().catch(() => {});
          } else {
            downloadFile(this.grab.from, batch[0]).catch(() => {});
          }
          this.tagged.clear();
          this.grab = null;
          return;
        }
        let dst = this.dropTarget({ x: this.grab.x, y: this.grab.y });
        // Flick fallback: only when the release landed in DEAD SPACE (no
        // cluster under the cursor). If the user released on a zone the
        // direct drop wins -- even if velocity points elsewhere. This
        // includes releasing on the source-of-grab; that should cancel
        // the dispatch cleanly without the flick stealing the file.
        if (!dst) {
          const flicked = this.flickTarget(
            { x: this.grab.x, y: this.grab.y },
            this.grab._vx || 0, this.grab._vy || 0,
            this.grab.from,
          );
          if (flicked) dst = flicked;
        }
        // Iter 395: when user releases on the same cluster the file
        // came from, surface "(already in X)" so the no-op is
        // legible. Previously the grab silently cleared, leaving the
        // user unsure whether the drop registered. Parity w/ cv2 395.
        if (dst && dst === this.grab.from) {
          Toasts.push("already in " + dst.name, "#888", 1100);
          SFX.click();
        }
        if (dst && dst !== this.grab.from) {
          // Iter 175: batch dispatch — include tagged bonus files alongside
          // the directly-grabbed one. Single-file flow unchanged when
          // bonusFiles is empty.
          // Iter 202: defence-in-depth — drop any late-locked files from
          // the batch so a Y press between grab and release still
          // protects the file. The main this.grab.file is gate-checked
          // at grab time so it shouldn't be locked here.
          // Iter 505: count how many locked rows got silently dropped
          // so the dispatch toast can mention them. Without this,
          // user expecting "5 tagged → archive" sees "3 → archive"
          // and wonders where the 2 went.
          const _origBatch = [this.grab.file,
                              ...(this.grab.bonusFiles || [])];
          const batch = _origBatch
            .filter(f => !(this.grab.from.name === "source" && this.locked.has(f)));
          const _lockedSkipped = _origBatch.length - batch.length;
          if (!batch.length) {
            if (_lockedSkipped > 0) {
              Toasts.push("dispatch: all "
                          + _lockedSkipped + " "
                          + (_lockedSkipped === 1 ? "row was" : "rows were")
                          + " locked (Y to unlock)",
                          "#ffd07c", 1800);
            }
            this.tagged.clear();
            this.grab = null;
            return;
          }
          if (dst.kind === "trash") {
            armTrash(batch, { from: this.grab.from, to: dst },
                     best.lab === "L" ? "R" : "L");
            this.tagged.clear();
            // Iter 507: also surface locked-skipped on the trash
            // dispatch path (the modal title + countdown can't easily
            // grow another field, so toast it alongside the modal arm
            // confirmation). Parity w/ Iter 505 move path + cv2 507.
            if (_lockedSkipped > 0) {
              const _wT = _lockedSkipped === 1 ? "row" : "rows";
              Toasts.push("trash: " + _lockedSkipped
                          + " locked " + _wT + " skipped (Y to unlock)",
                          "#ffd07c", 1800);
            }
          } else {
            const from = this.grab.from;
            for (const fname of batch) {
              from.files = from.files.filter(f => f !== fname);
              if (!dst.files.includes(fname)) dst.files.push(fname);
              _metaTransferOnMove(from, dst, fname);
            }
            ActivityLog.push(from.name, dst.name, batch, "move");
            UndoStack.push(from, dst, batch, "move");
            Pulses.push(from, dst);
            Stats.bump("move", batch.length);
            DeltaBadges.push(from, -batch.length);
            DeltaBadges.push(dst, +batch.length);
            const dir = (this.grab._vx != null)
              ? { x: this.grab._vx, y: this.grab._vy } : null;
            Particles.burst(this.grab.x, this.grab.y, dst.color,
                            24 + 8 * batch.length, dir);
            Shockwave.push(this.grab.x, this.grab.y, dst.color);
            SFX.drop(batch.length);
            this.tagged.clear();
            // Flight ghost: per-file staggered cascade for batches so a
            // multi-file move reads as a wave (matching AUTO-SORT) instead
            // of a single chip labelled '+N files'. Iter 212.
            let dstRect = null;
            for (const z of this.zoneRects()) if (z.cluster === dst) { dstRect = z; break; }
            if (!dstRect && dst.name === "source") dstRect = this.sourceRect();
            if (dstRect) {
              const dcx = (dstRect.x1 + dstRect.x2) / 2;
              const dcy = (dstRect.y1 + dstRect.y2) / 2;
              if (batch.length === 1) {
                Flights.push({
                  file: batch[0], color: dst.color,
                  x: this.grab.x, y: this.grab.y,
                  tx: dcx, ty: dcy,
                });
              } else {
                for (let i = 0; i < batch.length; i++) {
                  Flights.push({
                    file: batch[i], color: dst.color,
                    x: this.grab.x, y: this.grab.y,
                    tx: dcx, ty: dcy,
                    life: 460 + i * 90,
                  });
                }
              }
              Shockwave.push(dcx, dcy, dst.color,
                             { r1: 60 + 4 * batch.length, life: 460, width: 2 });
            }
            flashCluster(dst);
            // Iter 332: append "(dup of <existing>)" when the moved
            // file's sha is byte-equal to a file already in dst (and
            // not just the file we moved). Single-file moves only —
            // batch moves can have multiple matches per item which
            // would balloon the toast text.
            let dupNote = "";
            if (batch.length === 1) {
              const carryMeta = _META.get(from.name + "/" + batch[0])
                              || _META.get(dst.name + "/" + batch[0]);
              const carrySha = carryMeta && carryMeta.sha;
              if (carrySha) {
                for (const f of dst.files) {
                  if (f === batch[0]) continue;
                  const m = _META.get(dst.name + "/" + f);
                  if (m && m.sha === carrySha) {
                    // Iter 509: ellipsis on dup-of name truncation
                    // (was hard 22-char slice) — matches the Preview
                    // header sweep (Iter 497) + cv2 Iter 509.
                    const _dn = f.length > 22
                      ? f.slice(0, 21) + "…" : f;
                    dupNote = "  (dup of " + _dn + ")";
                    break;
                  }
                }
              }
            }
            // Iter 405: append total bytes to multi-file dispatch
            // toast so a "3 files → archive (4.2 MB)" reads with
            // size context (single-file already carries it via the
            // carry chip; this surfaces it post-dispatch for batches).
            let _szSuffix = "";
            if (batch.length > 1) {
              let _b = 0, _ok = true;
              for (const _f of batch) {
                const _m = _META.get(from.name + "/" + _f);
                if (_m && _m.size != null) _b += _m.size;
                else { _ok = false; break; }
              }
              if (_ok && _b > 0) _szSuffix = " (" + formatSize(_b) + ")";
            }
            // Iter 409: append "(verified)" tag for single-file
            // dispatches when the source file came via a verified
            // BEAM/LAN transfer (its _META.verified flag is true).
            // Tells the user "this file's bytes are trusted" right
            // at dispatch — useful for sensitive-handling decisions.
            let _verTag = "";
            if (batch.length === 1) {
              const _vm = _META.get(from.name + "/" + batch[0]);
              if (_vm && _vm.verified) _verTag = "  ✓";
            }
            // Iter 505: append "(N locked skipped)" to the toast when
            // the original batch had locked rows filtered out by the
            // batch.filter above — without this, user expecting "5
            // files → archive" sees "3 files → archive" and wonders
            // where the 2 went.
            const _lkSfx = _lockedSkipped > 0
              ? "  (" + _lockedSkipped + " locked skipped)"
              : "";
            const label = batch.length === 1
              ? (batch[0] + "  ->  " + dst.name + dupNote + _verTag + _lkSfx)
              : (batch.length + " files  ->  " + dst.name + _szSuffix + _lkSfx);
            Toasts.push(label,
                        (dupNote || _lockedSkipped) ? "#ffd07c" : dst.color);
            if (WS.handle) {
              enqueueOp("move", async () => {
                for (const f of batch) await realMove(from.name, dst.name, f);
              });
            } else {
              Toasts.push("(visual only - press O to open a workspace)", "#888", 2200);
            }
          }
        }
        this.grab = null;
      }
      return;
    }

    // ---- No grab: rising pinch edge on either hand tries to start one.
    for (const lab of ["R", "L"]) {
      const lms = hands[lab];
      if (!lms) continue;
      if (isP[lab] && !prevP[lab]) {
        const pos = pinchPoint(lms);
        const hit = this.hitTest(pos);
        if (hit) {
          // Iter 200: locked files refuse the grab outright. The dispatch
          // never starts so no flick, no trash, no flight. The toast tells
          // the user the protection is active.
          if (hit.from.name === "source" && this.locked.has(hit.file)) {
            Toasts.push("locked - press Y to unlock", "#ffd07c", 1300);
            SFX.click();
            break;
          }
          // Iter 175: if the grabbed file is part of the tagged set,
          // batch-dispatch the rest as 'bonus' files on the same drop.
          // Otherwise clear tags (single-grab outside the selection
          // dismisses the batch — same convention as desktop file
          // managers when you click outside a multi-selection).
          // Iter 202: exclude locked tagged files from the bonus batch
          // so they don't ride along on an unlocked grab.
          let bonus = [];
          if (this.tagged.has(hit.file) && hit.from.name === "source") {
            for (const t of this.tagged) {
              if (t !== hit.file && !this.locked.has(t)) bonus.push(t);
            }
          } else {
            this.tagged.clear();
          }
          this.grab = { ...hit, byHand: lab, x: pos.x, y: pos.y,
                        bonusFiles: bonus,
                        // Iter 221: stamp grab start so the active-grab
                        // block can detect a TWO-PINCH DUPLICATE within
                        // 250 ms of this moment.
                        _startMs: performance.now() };
          this.lostFrames = 0;
          break;
        }
      }
    }
  },
  _rowBg(isDrag) {
    return isDrag ? "rgba(124,214,255,0.20)" : "rgba(255,255,255,0.04)";
  },

  _drawRow(c, file, x1, x2, y, rowH, isDrag) {
    const w = x2 - x1;
    ctx.fillStyle = this._rowBg(isDrag);
    fillRound(x1, y, w, rowH, 6);
    // Iter 221: brief amber halo on a freshly-duplicated source row.
    // Matches the cv2 _dup_flash visual + the DUPLICATE-warning palette.
    if (c.name === "source") {
      const t0 = _DUP_FLASHES.get(file);
      if (t0 != null) {
        const age = (performance.now() - t0) / 1000;
        if (age < 0.9) {
          const a = 1 - age / 0.9;
          ctx.save();
          ctx.globalAlpha = 0.35 * a;
          ctx.fillStyle = "#ffd07c";
          fillRound(x1, y, w, rowH, 6);
          ctx.globalAlpha = 1;
          ctx.strokeStyle = "#ffd07c";
          ctx.lineWidth = 2;
          strokeRound(x1 + 0.5, y + 0.5, w - 1, rowH - 1, 6);
          ctx.restore();
        } else {
          _DUP_FLASHES.delete(file);
        }
      }
      // Iter 248: green halo + expanding pulse for a row that just
      // landed via BEAM. Outer ring grows past the row bounds during
      // the first 0.6s so the arrival reads even out of the corner of
      // the eye. Longer overall fade than DUP since the user may have
      // been looking elsewhere when the file arrived.
      const tr = _RECV_FLASHES.get(file);
      if (tr != null) {
        const ageS = (performance.now() - tr) / 1000;
        if (ageS < 2.2) {
          const a = 1 - ageS / 2.2;
          ctx.save();
          ctx.globalAlpha = 0.30 * a;
          ctx.fillStyle = "#a0ff7c";
          fillRound(x1, y, w, rowH, 6);
          ctx.globalAlpha = Math.min(1, 0.9 * a + 0.15);
          ctx.strokeStyle = "#a0ff7c";
          ctx.lineWidth = 2;
          strokeRound(x1 + 0.5, y + 0.5, w - 1, rowH - 1, 6);
          // Expanding pulse ring during the first 0.6s.
          if (ageS < 0.6) {
            const p = ageS / 0.6;
            const grow = 6 + 14 * p;
            ctx.globalAlpha = (1 - p) * 0.75;
            ctx.lineWidth = 1.5;
            strokeRound(x1 - grow + 0.5, y - grow + 0.5,
                        w + grow * 2 - 1, rowH + grow * 2 - 1,
                        8 + grow * 0.6);
          }
          ctx.restore();
        } else {
          _RECV_FLASHES.delete(file);
        }
      }
    }
    // Iter 285: blue halo on a row that was just restored via undo.
    // Works on ANY cluster (source row OR target chip) since undo
    // can restore to either side. Key includes the cluster name so
    // a restore-to-archive doesn't accidentally light up the same
    // filename in source.
    {
      const undoKey = c.name + "/" + file;
      const tu = _UNDO_FLASHES.get(undoKey);
      if (tu != null) {
        const ageU = (performance.now() - tu) / 1000;
        if (ageU < 2.2) {
          const au = 1 - ageU / 2.2;
          ctx.save();
          ctx.globalAlpha = 0.28 * au;
          ctx.fillStyle = "#7cd6ff";
          fillRound(x1, y, w, rowH, 6);
          ctx.globalAlpha = Math.min(1, 0.85 * au + 0.15);
          ctx.strokeStyle = "#7cd6ff";
          ctx.lineWidth = 2;
          strokeRound(x1 + 0.5, y + 0.5, w - 1, rowH - 1, 6);
          // Expanding pulse during the first 0.6s.
          if (ageU < 0.6) {
            const pu = ageU / 0.6;
            const growU = 6 + 14 * pu;
            ctx.globalAlpha = (1 - pu) * 0.7;
            ctx.lineWidth = 1.5;
            strokeRound(x1 - growU + 0.5, y - growU + 0.5,
                        w + growU * 2 - 1, rowH + growU * 2 - 1,
                        8 + growU * 0.6);
          }
          ctx.restore();
        } else {
          _UNDO_FLASHES.delete(undoKey);
        }
      }
    }
    // Iter 296: dup-sibling cross-row link. When the user hovers a
    // source row that has byte-equal siblings, every OTHER row with
    // the same sha gets a faint amber outline so the user sees the
    // content-equivalence cluster at a glance. Skips the hovered row
    // itself (no point outlining what you're already pointing at).
    if (c.name === "source"
        && this._hoverDupSha
        && this._hoverDupFile !== file) {
      const _meta2 = _META.get("source/" + file);
      if (_meta2 && _meta2.sha === this._hoverDupSha) {
        ctx.save();
        ctx.globalAlpha = 0.7;
        ctx.strokeStyle = "#ffd07c";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        strokeRound(x1 + 0.5, y + 0.5, w - 1, rowH - 1, 6);
        ctx.setLineDash([]);
        ctx.restore();
      }
    }
    // Iter 175: tagged-row outer ring so multi-selection is visible at a glance.
    // Tag set is only meaningful for source files.
    const tagged = c.name === "source" && this.tagged.has(file);
    if (tagged) {
      ctx.save();
      ctx.shadowColor = "rgba(124, 214, 255, 0.8)";
      ctx.shadowBlur = 10;
      ctx.strokeStyle = "#7cd6ff";
      ctx.lineWidth = 1.5;
      strokeRound(x1 + 0.5, y + 0.5, w - 1, rowH - 1, 6);
      ctx.restore();
    }
    // Type badge (extension)
    const ext = (file.includes(".") ? file.split(".").pop() : "").toUpperCase().slice(0, 4);
    const badgeW = 36, badgeH = rowH - 8;
    const bx = x1 + 6, by = y + 4;
    ctx.fillStyle = EXT_COLOR(ext);
    fillRound(bx, by, badgeW, badgeH, 4);
    ctx.fillStyle = "#101010";
    ctx.font = "600 9px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText(ext || "·", bx + badgeW / 2, by + badgeH / 2 + 3);
    ctx.textAlign = "left";
    // Filename — Iter 195: dimmed by age (recent = bright, old = fade).
    // Iter 198: also dimmed when the Timeline scrubber's playhead is past
    // this file's mtime. Source rows only — chips in target zones don't
    // get the scrub dim (the scrubber is a source-inbox concern).
    const _meta = _META.get(c.name + "/" + file);
    const ab = _ageBrightness(_meta && _meta.mtime);
    let scrubDim = 1.0;
    if (c.name === "source" && _meta && _meta.mtime != null) {
      const thr = Timeline.threshold();
      if (thr != null && _meta.mtime < thr) scrubDim = 0.35;
    }
    if (isDrag) {
      ctx.fillStyle = "#fff";
    } else {
      // Lerp #dcdcdc (220,220,220) toward #6a6a6a (106,106,106) by (1-ab),
      // then apply the timeline-scrub alpha multiplier on top.
      const blend = (a, b) => Math.round(a * ab + b * (1 - ab));
      const v = blend(220, 106);
      ctx.fillStyle = "rgb(" + v + "," + v + "," + v + ")";
    }
    ctx.globalAlpha = scrubDim;
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillText(file, bx + badgeW + 8, y + rowH / 2 + 4);
    ctx.globalAlpha = 1.0;
    // Iter 200: lock badge — small padlock on the right edge of the row,
    // for source files only (locks aren't meaningful on target chips).
    if (c.name === "source" && Files.locked.has(file)) {
      const lx = x2 - 36, ly = y + rowH / 2;
      ctx.save();
      ctx.strokeStyle = "rgba(180, 220, 255, 0.95)";
      ctx.lineWidth = 1.5;
      ctx.fillStyle = "rgba(180, 220, 255, 0.95)";
      // Body
      const bw_ = 10, bh_ = 8;
      ctx.fillRect(lx - bw_ / 2, ly - 1, bw_, bh_);
      // Shackle
      ctx.beginPath();
      ctx.arc(lx, ly - 1, 4, Math.PI, 2 * Math.PI);
      ctx.stroke();
      // Keyhole
      ctx.fillStyle = "rgba(0, 0, 0, 0.7)";
      ctx.beginPath();
      ctx.arc(lx, ly + 3, 1.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    // Right-aligned metadata: "size · time-ago"
    // Iter 272: prefix a ★ when the row is pinned so the marker
    // shares the meta cell instead of fighting the lock badge for
    // the same right edge. Source-only.
    // Iter 283: also prefix a green ✓ when the row was BEAM-verified
    // (sender SHA matched receiver hash). Persisted in _META.verified
    // so the indicator survives across sort/render cycles until the
    // user moves / trashes / overwrites the row.
    const isPinned = c.name === "source" && Files.pinned.has(file);
    const meta = _meta;
    const isVerified = c.name === "source" && meta && meta.verified === true;
    // Iter 292: dup-sibling indicator. Rows whose sha is shared by at
    // least one other (non-trash) row get a small "≡" glyph so the
    // user sees content-equivalence at a glance — distinct from same-
    // name dups (which the existing DUPLICATE halo on Iter 186 covers).
    // Iter 314: now matches across ALL clusters (was source-only)
    // since the dup set + sha cache cover archive/keep/custom too.
    const isDupSibling = c.kind !== "trash" && meta && meta.sha
                       && _dupShaSetLazy().has(meta.sha);
    if (meta) {
      const right = formatSize(meta.size) +
                    (meta.mtime ? "  " + formatTimeAgo(meta.mtime) : "");
      ctx.save();
      ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.fillStyle = "#666";
      ctx.fillText(right, x2 - 8, y + rowH / 2 + 4);
      const metaW = ctx.measureText(right).width;
      let leftEdge = x2 - 8 - metaW - 6;
      if (isPinned) {
        // Star slightly larger and amber, immediately left of the
        // meta text so the row reads "★ 24 KB · 3m" at a glance.
        ctx.font = "11px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#ffd07c";
        ctx.fillText("★", leftEdge, y + rowH / 2 + 4);
        leftEdge -= 14;
      }
      if (isVerified) {
        // Green ✓ further left of the star so a pinned-and-verified
        // row reads "✓ ★ 24 KB · 3m".
        ctx.font = "10px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#a0ff7c";
        ctx.fillText("✓", leftEdge, y + rowH / 2 + 4);
        leftEdge -= 14;
      }
      if (isDupSibling) {
        // Amber ≡ marks rows that share content with at least one
        // sibling. Sits further left so a verified + pinned + dup
        // row reads "≡ ✓ ★ 24 KB · 3m".
        ctx.font = "10px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#ffd07c";
        ctx.fillText("≡", leftEdge, y + rowH / 2 + 4);
      }
      ctx.textAlign = "left";
      ctx.restore();
    } else if (isPinned) {
      // No meta cell — render the star at the row's right edge.
      ctx.save();
      ctx.fillStyle = "#ffd07c";
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.fillText("★", x2 - 8, y + rowH / 2 + 4);
      ctx.textAlign = "left";
      ctx.restore();
    }
  },

  render() {
    const src = CLUSTER_DEFS.find(c => c.name === "source");
    const r = this.sourceRect();
    const sw = r.x2 - r.x1, sh = r.y2 - r.y1;

    // Source panel — rounded body with gradient + soft shadow (matches Orbit chrome)
    ctx.save();
    ctx.shadowColor = "rgba(0,0,0,0.55)";
    ctx.shadowBlur = 16;
    ctx.shadowOffsetY = 8;
    const sg = ctx.createLinearGradient(0, r.y1, 0, r.y2);
    sg.addColorStop(0, "rgba(20, 22, 32, 0.94)");
    sg.addColorStop(1, "rgba(8, 10, 16, 0.94)");
    ctx.fillStyle = sg;
    fillRound(r.x1, r.y1, sw, sh, 14);
    ctx.restore();
    // Rim + return-mode highlight
    const returning = this.grab && this.grab.from !== src;
    // Iter 177: import-drag rim — pulse cyan when an OS drag is over the
    // page, so the user sees "drop here to import" visually.
    // Iter 232: caption also hints that Shift turns the drop into a BEAM.
    if (typeof ImportRim !== "undefined" && ImportRim.active) {
      const breath = 0.6 + 0.4 * Math.sin(performance.now() / 200);
      ctx.save();
      ctx.shadowColor = "rgba(160, 220, 255, 0.9)";
      ctx.shadowBlur = 12 + 14 * breath;
      ctx.strokeStyle = "rgba(160, 220, 255, " + (0.6 + 0.4 * breath).toFixed(3) + ")";
      ctx.lineWidth = 3;
      ctx.setLineDash([8, 6]);
      strokeRound(r.x1 - 4, r.y1 - 4, sw + 8, sh + 8, 16);
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(160, 220, 255, " + (0.85 * breath).toFixed(3) + ")";
      ctx.font = "600 13px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText("↓ DROP TO IMPORT", (r.x1 + r.x2) / 2, r.y1 - 12);
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.fillStyle = "rgba(255, 208, 124, "
                     + (0.7 * breath).toFixed(3) + ")";
      ctx.fillText("hold Shift to BEAM instead",
                   (r.x1 + r.x2) / 2, r.y1 + 6);
      ctx.textAlign = "left";
      ctx.restore();
    }
    ctx.strokeStyle = returning ? "#7cd6ff" : "rgba(124,214,255,0.32)";
    ctx.lineWidth = returning ? 2 : 1;
    if (returning) ctx.setLineDash([5, 4]);
    strokeRound(r.x1 + 0.5, r.y1 + 0.5, sw - 1, sh - 1, 14);
    ctx.setLineDash([]);

    // Source header
    ctx.fillStyle = "#7cd6ff";
    ctx.font = "600 13px 'JetBrains Mono', monospace";
    ctx.fillText("source", r.x1 + 18, r.y1 + 26);
    // Iter 170: filter chip — visible whenever a filter is set OR the
    // input is focused. Renders a pill with the current filter text and
    // a blinking caret while active.
    if (this.filterActive || this.filter) {
      const cx = r.x1 + 78, cy = r.y1 + 12, cw = r.x2 - cx - 90, ch = 22;
      // Iter 412: amber-tint the chip when filter matches nothing so
      // typing-into-emptiness reads as a state (parity w/ cv2). The
      // per-row "no match" placeholder already exists from Iter 170
      // but doesn't draw attention until user scans the panel.
      const _zeroMatch = this.filter
        && this.visibleSourceFiles(src).length === 0;
      const _accent = _zeroMatch ? "#ffd07c" : "#7cd6ff";
      const _accentDim = _zeroMatch
        ? "rgba(255,208,124,0.35)"
        : "rgba(124,214,255,0.35)";
      const _fillActive = _zeroMatch
        ? "rgba(255,208,124,0.18)"
        : "rgba(124,214,255,0.18)";
      const _fillIdle = _zeroMatch
        ? "rgba(255,208,124,0.10)"
        : "rgba(124,214,255,0.10)";
      ctx.fillStyle = this.filterActive ? _fillActive : _fillIdle;
      fillRound(cx, cy, cw, ch, 4);
      ctx.strokeStyle = this.filterActive ? _accent : _accentDim;
      ctx.lineWidth = 1;
      strokeRound(cx + 0.5, cy + 0.5, cw - 1, ch - 1, 4);
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.fillStyle = _accent;
      ctx.fillText("/", cx + 6, cy + 15);
      ctx.fillStyle = "#dcdcdc";
      const txt = this.filter || "type to filter";
      ctx.fillStyle = this.filter ? "#dcdcdc" : "#666";
      ctx.fillText(txt, cx + 18, cy + 15);
      if (this.filterActive && Math.floor(performance.now() / 500) % 2 === 0) {
        const tw = ctx.measureText(this.filter || "").width;
        ctx.fillStyle = _accent;
        ctx.fillRect(cx + 18 + tw + 1, cy + 4, 1, 14);
      }
      // Iter 456: live "(N/M)" narrowing count after the caret so user
      // sees how many rows survived the filter without scanning the
      // panel. Skipped when buffer empty (input just opened) since N==M
      // would be noise. _zeroMatch amber already covers N=0; this
      // surfaces the positive case mid-type. Parity w/ cv2.
      // Iter 491: also skip when N == M (a typed filter that happens
      // to match every row — the count carries no narrowing info, so
      // suppressing reduces visual clutter mid-type).
      if (this.filter) {
        const _ftot = src.files.length;
        const _fvis = this.visibleSourceFiles(src).length;
        if (_fvis !== _ftot) {
          const _tw2 = ctx.measureText(this.filter).width;
          ctx.font = "10px 'JetBrains Mono', monospace";
          ctx.fillStyle = _zeroMatch ? _accent : "rgba(180,200,210,0.78)";
          ctx.fillText("(" + _fvis + "/" + _ftot + ")",
                       cx + 18 + _tw2 + 10, cy + 15);
        }
      }
    }
    // Sort mode badge on the right of the header.
    // Iter 461: append a direction arrow so the badge is self-
    // explanatory ('sort size ↓' = descending = largest first,
    // 'sort name ↑' = ascending A-Z). The X-key toast already
    // announces the direction (Iter 390); this surfaces it at-rest
    // too. Parity w/ cv2 (which falls back to "^" / "v" ASCII).
    ctx.fillStyle = "#ffd07c";
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.textAlign = "right";
    const _sortArrow = this.sortMode === "name" ? " ↑" : " ↓";
    ctx.fillText("sort " + this.sortMode + _sortArrow,
                 r.x2 - 14, r.y1 + 26);
    // Iter 176: tag-count badge above the sort label, only when any
    // source files are tagged. Lets the user see batch size without
    // having to scan all rows for the cyan ring.
    if (this.tagged.size > 0) {
      ctx.fillStyle = "#7cd6ff";
      ctx.font = "600 10px 'JetBrains Mono', monospace";
      // Iter 458: append byte total to the tagged chip so user sees
      // batch-dispatch impact ("◆ 5 tagged · 4.2 MB") without scanning
      // rows — extends byte-context arc to the badge layer. Quiet
      // skip when any _META missing (standard guard). Parity w/ cv2.
      let _tb = 0;
      let _tbOK = true;
      for (const _tn of this.tagged) {
        const _tm = _META.get("source/" + _tn);
        if (_tm && _tm.size != null) _tb += _tm.size;
        else { _tbOK = false; break; }
      }
      const _tbSfx = (_tbOK && _tb > 0)
        ? "  ·  " + formatSize(_tb)
        : "";
      ctx.fillText("◆ " + this.tagged.size + " tagged" + _tbSfx,
                   r.x2 - 14, r.y1 + 42);
    }
    // Iter 219: LOCK count chip on the right header row. Same amber as
    // the DUPLICATE warning halo so the protection palette stays
    // consistent. Right-aligned; offset further left when a tag count
    // is also showing so they don't overlap.
    if (this.locked.size > 0) {
      ctx.fillStyle = "#ffd07c";
      ctx.font = "600 10px 'JetBrains Mono', monospace";
      const lkLabel = "🔒 " + this.locked.size + " locked";
      const yLine = r.y1 + (this.tagged.size > 0 ? 56 : 42);
      ctx.fillText(lkLabel, r.x2 - 14, yLine);
    }
    // Iter 353: PIN count badge — cascades below tagged / locked so
    // all three "selection state" counts stack on the right header.
    // Computed from src.files (not Files.pinned.size) so a stale pin
    // entry pointing at a moved file doesn't inflate the count.
    // Parity w/ cv2 352.
    if (this.pinned && this.pinned.size > 0) {
      let pinN = 0;
      // Iter 459: also sum bytes of live pinned rows so the chip reads
      // '★ 3 pinned · 4.2 MB' — extends Iter 458's byte-context arc to
      // the pinned badge. Quiet skip when any _META missing (standard
      // guard). Parity w/ cv2.
      let _pb = 0;
      let _pbOK = true;
      for (const f of src.files) {
        if (this.pinned.has(f)) {
          pinN++;
          if (_pbOK) {
            const _pm = _META.get("source/" + f);
            if (_pm && _pm.size != null) _pb += _pm.size;
            else _pbOK = false;
          }
        }
      }
      if (pinN > 0) {
        ctx.fillStyle = "#7cd6ff";
        ctx.font = "600 10px 'JetBrains Mono', monospace";
        const _pbSfx = (_pbOK && _pb > 0)
          ? "  ·  " + formatSize(_pb) : "";
        const pnLabel = "★ " + pinN + " pinned" + _pbSfx;
        let pnY = r.y1 + 42;
        if (this.tagged.size > 0) pnY += 14;
        if (this.locked.size > 0) pnY += 14;
        ctx.fillText(pnLabel, r.x2 - 14, pnY);
      }
    }
    ctx.textAlign = "left";
    ctx.fillStyle = "#888";
    // Iter 276: scale-around-anchor bounce so the subtitle springs
    // when files arrive / leave. _bs decays back to 1.0 each frame.
    {
      const _bs = clusterBounceScale(src);
      if (_bs !== 1.0) {
        ctx.save();
        ctx.translate(r.x1 + 18, r.y1 + 42);
        ctx.scale(_bs, _bs);
        ctx.fillText(clusterCountSubtitle(src), 0, 0);
        ctx.restore();
      } else {
        ctx.fillText(clusterCountSubtitle(src), r.x1 + 18, r.y1 + 42);
      }
    }
    if (returning) {
      ctx.fillStyle = "#7cd6ff";
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.fillText("<- drop here to return", r.x1 + 18, r.y2 - 14);
    }

    // Source file rows (scrollable window).  Iter 170: render the
    // FILTERED list so typing in the filter narrows the visible rows.
    const { visible: visibleSrc, padTop, sw: sw_ } = this._sourceLayout();
    // Iter 296: pre-compute "hovered row's sha + name" so _drawRow can
    // outline sibling rows (same sha, different name) with a faint
    // amber ring. Cheap: a single hitTest + one _META lookup. Skipped
    // when carrying (the carry chip is the focus then) or no pointer.
    this._hoverDupSha = null;
    this._hoverDupFile = null;
    if (!this.grab && this._lastPointers && this._lastPointers.length
        && _dupShaSetLazy().size > 0) {
      for (const p of this._lastPointers) {
        const h = this.hitTest(p);
        if (h && h.from === src) {
          const _m = _META.get("source/" + h.file);
          if (_m && _m.sha && _dupShaSetLazy().has(_m.sha)) {
            this._hoverDupSha = _m.sha;
            this._hoverDupFile = h.file;
          }
          break;
        }
      }
    }
    for (let i = 0; i < sw_.maxRows; i++) {
      const idx = sw_.top + i;
      if (idx >= visibleSrc.length) break;
      const y1 = r.y1 + padTop + i * (sw_.rowH + sw_.gap);
      const fname = visibleSrc[idx];
      const isDrag = this.grab && this.grab.file === fname && this.grab.from === src;
      this._drawRow(src, fname, r.x1 + 10, r.x2 - 10, y1, sw_.rowH, isDrag);
    }
    // Iter 170: distinct empty-state text when the filter cleared the list
    // vs when source itself has no files. Iter 119: source-empty placeholder.
    if (!visibleSrc.length) {
      ctx.fillStyle = "#666";
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      if (this.filter) {
        ctx.fillText('no match for "' + this.filter + '"',
                     (r.x1 + r.x2) / 2, r.y1 + padTop + 24);
        ctx.fillStyle = "#444";
        ctx.fillText("press Esc to clear filter",
                     (r.x1 + r.x2) / 2, r.y1 + padTop + 44);
      } else {
        ctx.fillText("(source is empty)", (r.x1 + r.x2) / 2, r.y1 + padTop + 24);
        ctx.fillStyle = "#444";
        // In demo mode R restores the original files (Iter 67); in a real
        // workspace there's nothing for R to bring back, so suggest Z instead.
        // Iter 399: surface live undo-stack depth in the tip when the
        // user actually has undoable ops queued — saves them guessing
        // whether Z will do anything (parity w/ cv2 399).
        const _ud = (UndoStack && UndoStack.size) ? UndoStack.size() : 0;
        let tip;
        if (WS.handle) {
          tip = _ud > 0
            ? "press Z to undo (" + _ud + " op"
              + (_ud === 1 ? "" : "s") + ")"
            : "drag a file in to get started";
        } else {
          tip = _ud > 0
            ? "press Z to undo (" + _ud + " op"
              + (_ud === 1 ? "" : "s")
              + ") or R to restore demo files"
            : "press R to restore demo files";
        }
        ctx.fillText(tip, (r.x1 + r.x2) / 2, r.y1 + padTop + 44);
      }
      ctx.textAlign = "left";
    }
    drawScrollbar(r.x2 - 6, r.y1 + padTop,
                  r.y2 - 22 - (r.y1 + padTop),
                  visibleSrc.length, sw_.maxRows, sw_.top, "#7cd6ff");

    // Iter 330: cache the carried file's sha once per render so the
    // per-zone dup check is O(c.files) rather than O(c.files * lookups
    // including a string concat per zone+file).
    let _carrySha = null;
    if (this.grab && this.grab.from && this.grab.file) {
      const cm = _META.get(this.grab.from.name + "/" + this.grab.file);
      if (cm && cm.sha) _carrySha = cm.sha;
    }
    // Target zones — same chrome as Orbit folders
    for (const z of this.zoneRects()) {
      const c = z.cluster;
      const zw = z.x2 - z.x1, zh = z.y2 - z.y1;
      const hover = this.grab && this.grab.x >= z.x1 && this.grab.x <= z.x2 &&
                    this.grab.y >= z.y1 && this.grab.y <= z.y2 &&
                    this.grab.from !== c;
      const isFlashing = flashFrac(c) > 0;
      // Iter 330: amber dup-warning halo on zones that already
      // contain a byte-equal copy of the carried file. Skip the
      // grab-origin zone (it has the SAME file, by definition) and
      // skip when carrying without a cached sha. O(c.files) per zone.
      let dupWarn = false;
      if (_carrySha && this.grab && c !== this.grab.from
          && c.kind !== "trash" && c.files) {
        for (const f of c.files) {
          const m = _META.get(c.name + "/" + f);
          if (m && m.sha === _carrySha) { dupWarn = true; break; }
        }
      }

      // Body with shadow + vertical gradient
      ctx.save();
      ctx.shadowColor = "rgba(0,0,0,0.55)";
      ctx.shadowBlur = hover ? 26 : 16;
      ctx.shadowOffsetY = 8;
      const zg = ctx.createLinearGradient(0, z.y1, 0, z.y2);
      zg.addColorStop(0, "rgba(22, 22, 32, 0.94)");
      zg.addColorStop(1, "rgba(10, 12, 18, 0.94)");
      ctx.fillStyle = zg;
      fillRound(z.x1, z.y1, zw, zh, 14);
      ctx.restore();

      // Glow ring when hover or just-landed
      if (hover || isFlashing) {
        ctx.save();
        ctx.shadowColor = c.color;
        ctx.shadowBlur = (isFlashing ? 24 * flashFrac(c) : 0) + (hover ? 14 : 0);
        ctx.strokeStyle = c.color;
        ctx.lineWidth = 2.5;
        strokeRound(z.x1 + 0.5, z.y1 + 0.5, zw - 1, zh - 1, 14);
        ctx.restore();
      }
      // Iter 330: amber dup-warning halo when the carry's sha already
      // lives in this zone. Rendered after the hover/landed glow so
      // it overlays cleanly on the active drop target too — pulses
      // via sin so it's distinguishable from the static color rim.
      if (dupWarn) {
        const pulse = 0.6 + 0.4 * Math.sin(performance.now() / 220);
        ctx.save();
        ctx.shadowColor = "#ffd07c";
        ctx.shadowBlur = 14 + 10 * pulse;
        ctx.strokeStyle = "#ffd07c";
        ctx.globalAlpha = 0.5 + 0.5 * pulse;
        ctx.lineWidth = 3;
        strokeRound(z.x1 + 0.5, z.y1 + 0.5, zw - 1, zh - 1, 14);
        ctx.restore();
      }
      // Always-on color rim
      ctx.strokeStyle = c.color;
      ctx.lineWidth = hover ? 2 : 1;
      strokeRound(z.x1 + 0.5, z.y1 + 0.5, zw - 1, zh - 1, 14);
      // Inner highlight
      ctx.strokeStyle = "rgba(255,255,255,0.05)";
      ctx.lineWidth = 1;
      strokeRound(z.x1 + 2.5, z.y1 + 2.5, zw - 5, zh - 5, 12);

      // Header
      ctx.fillStyle = c.color;
      ctx.font = "600 14px 'JetBrains Mono', monospace";
      ctx.fillText(c.name + (c.kind === "trash" ? "   (!)" : ""), z.x1 + 18, z.y1 + 28);
      // Iter 307: small "(user)" tag in the top-right of custom
      // clusters so they're visually distinguishable from stock
      // archive/keep/trash zones. Dim text + reuses the header line.
      if (c._customRect) {
        ctx.save();
        ctx.font = "10px 'JetBrains Mono', monospace";
        ctx.fillStyle = "rgba(160, 160, 180, 0.75)";
        ctx.textAlign = "right";
        ctx.fillText("(user · - to delete)", z.x2 - 14, z.y1 + 22);
        ctx.textAlign = "left";
        ctx.restore();
      }
      ctx.fillStyle = "#888";
      ctx.font = "10px 'JetBrains Mono', monospace";
      // Iter 276: count bounce on target zone subtitle (trash zones
      // skip — their subtitle is a static "drop -> ..." hint, not a
      // count).
      if (c.kind === "trash") {
        // Iter 384: append session-trashed count so trash surfaces
        // "how much I've sent here this run" without the user having
        // to scan the TR stats cell. Parity w/ cv2.
        const _tsent = (Stats && Stats.trashed) || 0;
        const _txt = _tsent > 0
          ? "drop -> two-hand confirm  ·  " + _tsent + " sent"
          : "drop -> two-hand confirm";
        ctx.fillText(_txt, z.x1 + 18, z.y1 + 46);
      } else {
        // Iter 426: empty user-drawn cluster gets a delete-hint
        // subtitle so users discover '-' without hunting Help (parity
        // w/ cv2). Stock empty clusters keep the plain "(empty)".
        const _zoneSub = (c.files && c.files.length === 0
                          && c._customRect)
          ? "(empty - drop here or '-' to delete)"
          : clusterCountSubtitle(c);
        const _bs = clusterBounceScale(c);
        if (_bs !== 1.0) {
          ctx.save();
          ctx.translate(z.x1 + 18, z.y1 + 46);
          ctx.scale(_bs, _bs);
          ctx.fillText(_zoneSub, 0, 0);
          ctx.restore();
        } else {
          ctx.fillText(_zoneSub, z.x1 + 18, z.y1 + 46);
        }
      }

      if (c.kind === "trash") {
        const inset = 30;
        const cx = (z.x1 + z.x2) / 2, cy = (z.y1 + z.y2) / 2 + 8;
        ctx.strokeStyle = c.color;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(cx - inset, cy - inset); ctx.lineTo(cx + inset, cy + inset);
        ctx.moveTo(cx + inset, cy - inset); ctx.lineTo(cx - inset, cy + inset);
        ctx.stroke();
        // Recovery hint: if the user is pointing at trash (no carry) AND
        // the top of the undo stack is a trash op, surface "Z to restore".
        if (!this.grab && this._lastPointers && this._lastPointers.length
            && UndoStack.items.length) {
          const top = UndoStack.items[UndoStack.items.length - 1];
          if (top && top.kind === "trash") {
            const inHover = this._lastPointers.some(
              p => p.x >= z.x1 && p.x <= z.x2 && p.y >= z.y1 && p.y <= z.y2);
            if (inHover) {
              // Iter 512: ellipsis on undo-trash hint name (was hard
              // 22-char slice) — same pattern as the other hover hints.
              const _utn = top.files[0] || "";
              const _utns = _utn.length > 22
                ? _utn.slice(0, 21) + "…" : _utn;
              const label = (top.files.length === 1
                ? _utns
                : top.files.length + " files");
              const hint = "Z to restore " + label;
              ctx.font = "10px 'JetBrains Mono', monospace";
              const tw = ctx.measureText(hint).width;
              ctx.fillStyle = "rgba(0, 0, 0, 0.85)";
              fillRound((z.x1 + z.x2) / 2 - tw / 2 - 8,
                        z.y2 - 32, tw + 16, 22, 5);
              ctx.strokeStyle = "#ffd07c";
              ctx.lineWidth = 1;
              strokeRound((z.x1 + z.x2) / 2 - tw / 2 - 8 + 0.5,
                          z.y2 - 32 + 0.5, tw + 16 - 1, 22 - 1, 5);
              ctx.fillStyle = "#ffd07c";
              ctx.textAlign = "center";
              ctx.fillText(hint, (z.x1 + z.x2) / 2, z.y2 - 17);
              ctx.textAlign = "left";
            }
          }
        }
      } else {
        // Chips (file rows inside the zone) — scrollable window
        const padTop2 = 64;
        const zw_ = this._scrollWin(c, z, padTop2, 18);
        for (let i = 0; i < zw_.maxRows; i++) {
          const idx = zw_.top + i;
          if (idx >= c.files.length) break;
          const y1 = z.y1 + padTop2 + i * (zw_.rowH + zw_.gap);
          this._drawRow(c, c.files[idx], z.x1 + 10, z.x2 - 10, y1, zw_.rowH, false);
        }
        drawScrollbar(z.x2 - 6, z.y1 + padTop2,
                      z.y2 - 18 - (z.y1 + padTop2),
                      c.files.length, zw_.maxRows, zw_.top, c.color);
        // Iter 158: faint '(drop files here)' placeholder for empty zones
        // so the panel doesn't look like a render bug. Parity with cv2.
        if (!c.files.length) {
          ctx.fillStyle = "rgba(160, 160, 175, 0.55)";
          ctx.font = "11px 'JetBrains Mono', monospace";
          ctx.fillText("(drop files here)", z.x1 + 18, z.y1 + 92);
        }
        // Iter 204: CARRY GHOST PREVIEW — when carrying a file whose
        // suggestTarget points at THIS cluster, render a low-alpha ghost
        // chip in the next empty slot showing where the file will land.
        // Pure preview of the after-state; drop logic unchanged.
        if (this.grab && this.grab.from !== c
            && c.files.length < zw_.top + zw_.maxRows) {
          const sug = this.suggestTarget(this.grab.file, this.grab.from);
          if (sug === c) {
            const visibleN = Math.min(c.files.length - zw_.top, zw_.maxRows);
            if (visibleN < zw_.maxRows) {
              const y1g = z.y1 + padTop2 + visibleN * (zw_.rowH + zw_.gap);
              const x1g = z.x1 + 10, x2g = z.x2 - 10;
              ctx.save();
              ctx.globalAlpha = 0.55;
              // Faint backdrop chip
              ctx.fillStyle = "rgba(124, 214, 255, 0.06)";
              fillRound(x1g, y1g, x2g - x1g, zw_.rowH, 6);
              // Dashed outline so it reads as "ghost / preview"
              ctx.strokeStyle = c.color;
              ctx.lineWidth = 1;
              ctx.setLineDash([3, 4]);
              strokeRound(x1g + 0.5, y1g + 0.5, x2g - x1g - 1, zw_.rowH - 1, 6);
              ctx.setLineDash([]);
              // Ext color badge
              const dot = this.grab.file.lastIndexOf(".");
              const ext = (dot > 0 ? this.grab.file.slice(dot + 1) : "")
                          .toUpperCase().slice(0, 4);
              ctx.fillStyle = EXT_COLOR(ext);
              fillRound(x1g + 6, y1g + 4, 36, zw_.rowH - 8, 4);
              ctx.fillStyle = "rgba(20, 20, 20, 0.8)";
              ctx.font = "600 9px 'JetBrains Mono', monospace";
              ctx.textAlign = "center";
              ctx.fillText(ext || "·", x1g + 24, y1g + zw_.rowH / 2 + 3);
              ctx.textAlign = "left";
              // Arrow + filename
              ctx.fillStyle = c.color;
              ctx.font = "11px 'JetBrains Mono', monospace";
              // Iter 512: ellipsis on ghost-preview name truncation
              // (was hard 26-char slice). Parity w/ cv2 Iter 511.
              const _gpn = this.grab.file || "";
              const _gpns = _gpn.length > 26
                ? _gpn.slice(0, 25) + "…" : _gpn;
              ctx.fillText("-> " + _gpns,
                           x1g + 50, y1g + zw_.rowH / 2 + 4);
              ctx.restore();
            }
          }
        }
      }
    }

    // Ghost ping on every valid drop target + aim beam to the nearest one.
    if (this.grab) {
      const candidates = [];
      for (const z of this.zoneRects()) {
        if (z.cluster === this.grab.from) continue;
        candidates.push({
          x: (z.x1 + z.x2) / 2, y: (z.y1 + z.y2) / 2, color: z.cluster.color,
        });
      }
      if (this.grab.from && this.grab.from.name !== "source") {
        const r = this.sourceRect();
        candidates.push({
          x: (r.x1 + r.x2) / 2, y: (r.y1 + r.y2) / 2, color: "#7cd6ff",
        });
      }
      // Iter 172: tag the highest-affinity target so it can be rendered with
      // an extra "magnet" pulse on top of the regular ping/halo. The flag
      // is consumed by the inner loop just below.
      const suggested = this.suggestTarget(this.grab.file, this.grab.from);
      // Iter 186: every target that already contains the same basename
      // gets a DUPLICATE warning halo. TRIZ 'prior counteraction'.
      const dupes = this.duplicateTargets(this.grab.file, this.grab.from);
      for (const t of candidates) {
        const z = this.zoneRects().find(zr => zr.cluster.color === t.color
                                              && (zr.x1 + zr.x2) / 2 === t.x);
        t.suggested = !!(suggested && z && z.cluster === suggested);
        t.duplicate = !!(z && dupes.has(z.cluster));
      }
      // Background pings on every target + proximity halo
      const cursor = { x: this.grab.x, y: this.grab.y };
      // Iter 193: GRAVITY WELL — each candidate within ~250px of the
      // cursor pulses inflow particles from its center toward the cursor.
      // Intensity scales with proximity (quadratic falloff); the 3 nearest
      // wells emit, capped so a fast cursor near several targets doesn't
      // flood the particle layer.
      const wells = [];
      for (const t of candidates) {
        const d = Math.hypot(t.x - cursor.x, t.y - cursor.y);
        if (d < 250 && d > 20) wells.push({ d, t });
      }
      wells.sort((a, b) => a.d - b.d);
      let emitted = 0;
      for (const w of wells.slice(0, 3)) {
        const t01 = Math.max(0, 1 - (w.d - 20) / 230);
        const strength = t01 * t01;
        let n = 0;
        if (strength > 0.10) n = 1;
        if (strength > 0.45) n = 2;
        if (strength > 0.80) n = 3;
        if (n && emitted < 5) {
          Particles.inflow(w.t.x, w.t.y, cursor.x, cursor.y, w.t.color,
                           n, 4.5 + 5.0 * strength);
          emitted += n;
        }
      }
      for (const t of candidates) {
        drawTargetPing(t.x, t.y, t.color);
        drawProximityHalo(t.x, t.y, cursor, t.color);
        if (t.suggested) {
          // Smart-suggest magnet halo: extra ring that breathes faster than
          // the ambient ping, plus a soft outer glow so the eye locks on.
          const breath = 0.5 + 0.5 * Math.sin(performance.now() / 240);
          ctx.save();
          ctx.shadowColor = t.color;
          ctx.shadowBlur = 18 + 12 * breath;
          ctx.strokeStyle = t.color;
          ctx.globalAlpha = 0.5 + 0.35 * breath;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(t.x, t.y, 56 + 8 * breath, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
          // Tiny "→ suggested" label above the magnet so the user knows
          // why this cluster is glowing brighter than the others.
          ctx.fillStyle = t.color;
          ctx.font = "600 9px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.fillText("SUGGESTED", t.x, t.y - 64);
          ctx.textAlign = "left";
        }
        if (t.duplicate) {
          // Iter 186: DUPLICATE warning halo — amber ring renders AFTER
          // the SUGGESTED block so when both apply (same-ext cluster also
          // has a same-name file) the warning sits visually on top.
          const dBreath = 0.5 + 0.5 * Math.sin(performance.now() / 180);
          const dRadius = 70 + 6 * dBreath;
          ctx.save();
          ctx.shadowColor = "#ffd07c";
          ctx.shadowBlur = 16 + 10 * dBreath;
          ctx.strokeStyle = "#ffd07c";
          ctx.globalAlpha = 0.5 + 0.35 * dBreath;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(t.x, t.y, dRadius, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
          ctx.fillStyle = "#ffd07c";
          ctx.font = "600 9px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.fillText("DUPLICATE", t.x, t.y + dRadius + 14);
          ctx.textAlign = "left";
        }
      }
      // Foreground beam to the nearest
      let best = null, bestD = Infinity;
      for (const t of candidates) {
        const d = Math.hypot(t.x - this.grab.x, t.y - this.grab.y);
        if (d < bestD) { bestD = d; best = t; }
      }
      if (best) drawAim({ x: this.grab.x, y: this.grab.y }, best, best.color);

      // Iter 174: download tray at the bottom of the screen. Brightens as
      // the user moves toward it; releasing here (with downward velocity)
      // dispatches downloadFile() instead of routing to a cluster.
      {
        const proximity = Math.max(0, Math.min(1,
          1 - Math.abs(H - this.grab.y) / 220));
        const trayH = 36;
        const yT = H - trayH - 4;
        const a = 0.10 + 0.40 * proximity;
        ctx.save();
        ctx.fillStyle = "rgba(160, 220, 255, " + a.toFixed(3) + ")";
        fillRound(20, yT, W - 40, trayH, 10);
        ctx.strokeStyle = "rgba(160, 220, 255, " + (0.35 + 0.6 * proximity).toFixed(3) + ")";
        ctx.lineWidth = 1 + proximity;
        strokeRound(20.5, yT + 0.5, W - 41, trayH - 1, 10);
        ctx.shadowColor = "rgba(160, 220, 255, 0.85)";
        ctx.shadowBlur = 6 + 22 * proximity;
        ctx.fillStyle = proximity > 0.6 ? "#dcdcdc" : "rgba(220,220,220,0.6)";
        ctx.font = "600 12px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        const label = proximity > 0.6
          ? "↓  RELEASE TO DOWNLOAD"
          : "↓  drop here to download";
        ctx.fillText(label, W / 2, yT + 23);
        ctx.textAlign = "left";
        ctx.restore();
      }

      // Iter 250: BEAM tray at the TOP of the screen — mirror of the
      // download tray, used when the user carries a file UP and out of
      // the canvas to toss it across the network. Only renders when
      // the file came from source AND we actually have somewhere to
      // beam to (one or more BEAM peers heard from, or a Shift+B LAN
      // pairing). Colour green to match the green inbound recv flash
      // (Iter 248) so the visual language reads consistently.
      const fromSource = this.grab.from
                       && this.grab.from.name === "source";
      const peerN = _beamPeerCount();
      const lanEnd = Prefs.get("lan_endpoint", "");
      if (fromSource && (peerN > 0 || lanEnd)) {
        const prox = Math.max(0, Math.min(1,
          1 - Math.abs(this.grab.y - 0) / 220));
        const trayH = 36;
        const yB = 4;
        const a = 0.10 + 0.40 * prox;
        ctx.save();
        ctx.fillStyle = "rgba(160, 255, 124, " + a.toFixed(3) + ")";
        fillRound(20, yB, W - 40, trayH, 10);
        ctx.strokeStyle = "rgba(160, 255, 124, "
                        + (0.35 + 0.6 * prox).toFixed(3) + ")";
        ctx.lineWidth = 1 + prox;
        strokeRound(20.5, yB + 0.5, W - 41, trayH - 1, 10);
        ctx.shadowColor = "rgba(160, 255, 124, 0.85)";
        ctx.shadowBlur = 6 + 22 * prox;
        ctx.fillStyle = prox > 0.6 ? "#dcdcdc" : "rgba(220,220,220,0.6)";
        ctx.font = "600 12px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        const dests = peerN > 0
          ? (peerN + " tab" + (peerN === 1 ? "" : "s"))
          : "LAN";
        if (peerN > 0 && lanEnd) {
          const lab = prox > 0.6
            ? "↑  RELEASE TO BEAM (" + peerN + " tab"
              + (peerN === 1 ? "" : "s") + " + LAN)"
            : "↑  flick up to BEAM";
          ctx.fillText(lab, W / 2, yB + 23);
        } else {
          const lab = prox > 0.6
            ? "↑  RELEASE TO BEAM (" + dests + ")"
            : "↑  flick up to BEAM";
          ctx.fillText(lab, W / 2, yB + 23);
        }
        ctx.textAlign = "left";
        ctx.restore();
      }

      // Flick aim preview: only when release would actually be a flick --
      // i.e., cursor is in dead space, not over any cluster. Direct drops
      // take precedence so the preview doesn't promise a flick that won't
      // happen (Iter 64).
      const overCluster = this.dropTarget({ x: this.grab.x, y: this.grab.y });
      if (!overCluster) {
        const fc = this.flickTarget(
          { x: this.grab.x, y: this.grab.y },
          this.grab._vx || 0, this.grab._vy || 0,
          this.grab.from,
        );
        if (fc) {
          let fc_x, fc_y;
          if (fc.name === "source") {
            const r = this.sourceRect();
            fc_x = (r.x1 + r.x2) / 2; fc_y = (r.y1 + r.y2) / 2;
          } else {
            for (const z of this.zoneRects()) {
              if (z.cluster === fc) {
                fc_x = (z.x1 + z.x2) / 2; fc_y = (z.y1 + z.y2) / 2; break;
              }
            }
          }
          if (fc_x != null) {
            drawFlickPreview(this.grab.x, this.grab.y, fc_x, fc_y, fc.color);
          }
        }
      }
    }

    // Drag bubble — rounded with accent + type badge
    if (this.grab) {
      const x = this.grab.x, y = this.grab.y;
      const bw = 200, bh = 38;
      // Iter 175: when carrying a batch (tagged + grabbed), show a stacked
      // card visual UNDER the bubble plus a '+N' count badge.
      const batchN = 1 + (this.grab.bonusFiles ? this.grab.bonusFiles.length : 0);
      if (batchN > 1) {
        drawCarryStack(x, y, batchN, "#7cd6ff", { w: bw, h: bh, offsetY: 12 });
      }
      ctx.save();
      ctx.shadowColor = "rgba(0,0,0,0.6)";
      ctx.shadowBlur = 18;
      ctx.shadowOffsetY = 4;
      ctx.fillStyle = "rgba(0,0,0,0.92)";
      fillRound(x - bw / 2, y - bh / 2, bw, bh, 9);
      ctx.restore();
      ctx.strokeStyle = "#7cd6ff";
      ctx.lineWidth = 1.5;
      strokeRound(x - bw / 2 + 0.5, y - bh / 2 + 0.5, bw - 1, bh - 1, 9);
      const ext = (this.grab.file.includes(".") ? this.grab.file.split(".").pop() : "").toUpperCase().slice(0, 4);
      const badgeW = 36, badgeH = bh - 12;
      ctx.fillStyle = EXT_COLOR(ext);
      fillRound(x - bw / 2 + 6, y - badgeH / 2, badgeW, badgeH, 4);
      ctx.fillStyle = "#101010";
      ctx.font = "600 9px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(ext || "·", x - bw / 2 + 6 + badgeW / 2, y + 3);
      ctx.fillStyle = "#fff";
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      // Iter 510: ellipsis on carry chip title (was raw render which
      // overflowed for long names). 20-char cap for single, 14-char
      // for batch so the "+ N more" suffix has room. Matches the
      // cv2 carry chip ellipsis (Iter 510 cv2-side).
      const _gnRaw = this.grab.file || "";
      const _gnSingle = _gnRaw.length > 20
        ? _gnRaw.slice(0, 19) + "…" : _gnRaw;
      const _gnBatch = _gnRaw.length > 14
        ? _gnRaw.slice(0, 13) + "…" : _gnRaw;
      const titleTxt = batchN === 1
        ? _gnSingle
        : (_gnBatch + "  + " + (batchN - 1) + " more");
      ctx.fillText(titleTxt, x - bw / 2 + 6 + badgeW + 8, y + 4);
      // Iter 367: size readout under the title for single-file carries
      // (batch carries already surface the "+ N more" suffix). Pulled
      // from the cached _META entry; falls back silently when no sha
      // walk has populated size yet. Parity w/ cv2 366.
      // Iter 372: when carrying a tag-batch, sum the per-file sizes
      // and show "X total" so the user sees how much disk this whole
      // dispatch will move. Parity w/ cv2 371. Falls back silently
      // when any meta entry is missing rather than under-reporting.
      if (this.grab.from && this.grab.from.name) {
        if (batchN === 1) {
          const _cm = _META.get(this.grab.from.name + "/" + this.grab.file);
          if (_cm && _cm.size != null) {
            ctx.fillStyle = "#888";
            ctx.font = "9px 'JetBrains Mono', monospace";
            ctx.fillText(formatSize(_cm.size),
                         x - bw / 2 + 6 + badgeW + 8, y + 16);
          }
        } else {
          let _btotal = 0;
          let _bok = true;
          const _bfiles = [this.grab.file,
                           ...(this.grab.bonusFiles || [])];
          for (const _bf of _bfiles) {
            const _bm = _META.get(this.grab.from.name + "/" + _bf);
            if (_bm && _bm.size != null) _btotal += _bm.size;
            else { _bok = false; break; }
          }
          if (_bok && _btotal > 0) {
            ctx.fillStyle = "#888";
            ctx.font = "9px 'JetBrains Mono', monospace";
            ctx.fillText(formatSize(_btotal) + " total",
                         x - bw / 2 + 6 + badgeW + 8, y + 16);
          }
        }
      }

      // Iter 245: HAND-OFF arming indicator. Dashed accent ring around
      // the chip + caption "HAND-OFF -> L/R". Fades as the window
      // drains so the user has visual confirmation of how long they
      // have to commit the transfer by releasing the carrying hand.
      const ho = this._handoffState;
      if (ho) {
        const age = performance.now() - ho.armedMs;
        const fade = Math.max(0, 1 - age / this.HANDOFF_WINDOW_MS);
        if (fade > 0) {
          ctx.save();
          ctx.globalAlpha = 0.35 + 0.45 * fade;
          ctx.strokeStyle = "#7cd6ff";
          ctx.lineWidth = 2;
          ctx.setLineDash([6, 6]);
          ctx.beginPath();
          ctx.arc(x, y, this.HANDOFF_RADIUS_PX, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.globalAlpha = 0.8 + 0.2 * fade;
          ctx.fillStyle = "#7cd6ff";
          ctx.font = "10px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.fillText("HAND-OFF -> " + ho.otherHand,
                       x, y - this.HANDOFF_RADIUS_PX - 8);
          ctx.textAlign = "left";
          ctx.restore();
        }
      }
    }

    // Iter 268: PASSIVE SUGGESTION ARROW. While the user's pointer
    // rests over a source row and they're NOT carrying anything,
    // render a faint dashed arrow from that row's right edge to the
    // cluster A would route the file to. Ambient intent visualization
    // — lets users learn the affinity heuristic without firing A.
    if (!this.grab && this._lastPointers && this._lastPointers.length) {
      const src = CLUSTER_DEFS.find(c => c.name === "source");
      if (src) {
        let hovered = null;
        for (const p of this._lastPointers) {
          const h = this.hitTest(p);
          if (h && h.from === src) {
            hovered = h;
            break;
          }
        }
        if (hovered && !this.locked.has(hovered.file)) {
          const dst = this.suggestTarget(hovered.file, src);
          if (dst) {
            // Find the row Y for the hovered file (uses scroll window).
            const sr = this.sourceRect();
            const padTop = 56, footerPad = 22;
            const w = this._scrollWin(src, sr, padTop, footerPad);
            const visible = this.visibleSourceFiles(src);
            const idx = visible.indexOf(hovered.file);
            const local = idx - w.top;
            if (local >= 0 && local < w.maxRows) {
              const fromX = sr.x2 - 10;
              const fromY = sr.y1 + padTop + local * (w.rowH + w.gap)
                          + w.rowH / 2;
              const zone = this.zoneRects().find(z => z.cluster === dst);
              if (zone) {
                const toX = (zone.x1 + zone.x2) / 2;
                const toY = (zone.y1 + zone.y2) / 2;
                const t = performance.now();
                // Iter 478: dup-detect the suggested route — would
                // dropping this file here create a byte-equal sibling?
                // Recolors the arrow amber + adds a "!" midpoint
                // marker. Same mechanism the dry-run preview uses
                // (Iter 336); this surfaces the same warning
                // PASSIVELY so the user sees "A would create a dup"
                // before they even press it. Parity w/ cv2.
                let _suggDup = false;
                const _srcMeta = _META.get("source/" + hovered.file);
                const _srcSha = _srcMeta && _srcMeta.sha;
                if (_srcSha) {
                  for (const _f of dst.files) {
                    const _dm = _META.get(dst.name + "/" + _f);
                    if (_dm && _dm.sha === _srcSha) {
                      _suggDup = true;
                      break;
                    }
                  }
                }
                ctx.save();
                ctx.strokeStyle = _suggDup ? "#ffd07c" : dst.color;
                ctx.globalAlpha = 0.40;
                ctx.lineWidth = _suggDup ? 1.6 : 1.2;
                ctx.setLineDash([5, 7]);
                ctx.lineDashOffset = -((t / 32) % 12);
                ctx.beginPath();
                ctx.moveTo(fromX, fromY);
                ctx.lineTo(toX, toY);
                ctx.stroke();
                ctx.setLineDash([]);
                if (_suggDup) {
                  const _mx = (fromX + toX) / 2;
                  const _my = (fromY + toY) / 2;
                  ctx.globalAlpha = 0.9;
                  ctx.fillStyle = "#ffd07c";
                  ctx.font = "600 11px 'JetBrains Mono', monospace";
                  ctx.textAlign = "center";
                  ctx.fillText("⚠", _mx, _my + 4);
                  ctx.textAlign = "left";
                }
                // Small target ring + caption.
                ctx.globalAlpha = 0.55;
                ctx.lineWidth = 1.5;
                ctx.strokeStyle = _suggDup ? "#ffd07c" : dst.color;
                ctx.beginPath();
                ctx.arc(toX, toY, 10, 0, Math.PI * 2);
                ctx.stroke();
                ctx.fillStyle = _suggDup ? "#ffd07c" : dst.color;
                ctx.globalAlpha = 0.70;
                ctx.font = "9px 'JetBrains Mono', monospace";
                ctx.textAlign = "center";
                // Iter 476: append destination's current count so user
                // sees how full the suggested zone already is ("A ->
                // archive (12)") — helps decide between two clusters
                // with overlapping affinity at a glance. Parity w/ cv2.
                // Iter 478: when suggDup, tag the caption "(dup)" so
                // the warning has a verbal anchor not just the glyph.
                const _ssN = (dst.files && dst.files.length) || 0;
                const _ssTag = _suggDup ? "  (dup)" : "";
                ctx.fillText("A -> " + dst.name + " (" + _ssN + ")"
                             + _ssTag,
                             toX, toY - 14);
                ctx.textAlign = "left";
                ctx.restore();
              }
            }
          }
        }
      }
    }

    // Iter 264: AUTO-SORT DRY-RUN OVERLAY. Draw animated dashed lines
    // from each source-row right edge to the projected center of the
    // destination cluster zone so the user can see WHERE each file
    // would go before pressing A to commit. Expires after
    // DRY_RUN_LIFE_MS; rendered last so the lines layer over rows
    // and zones (but under the carry chip, which is above).
    if (this._dryRunPlan && performance.now() < this._dryRunUntil) {
      const src = CLUSTER_DEFS.find(c => c.name === "source");
      if (src) {
        const sr = this.sourceRect();
        const padTop = 56, footerPad = 22;
        const w = this._scrollWin(src, sr, padTop, footerPad);
        const visible = this.visibleSourceFiles(src);
        // Index target cluster centers once.
        const zoneCenter = new Map();
        for (const z of this.zoneRects()) {
          zoneCenter.set(z.cluster, {
            x: (z.x1 + z.x2) / 2, y: (z.y1 + z.y2) / 2,
          });
        }
        const remaining = this._dryRunUntil - performance.now();
        const fade = Math.max(0, Math.min(1,
          remaining / Math.max(1, this.DRY_RUN_LIFE_MS)));
        ctx.save();
        ctx.lineCap = "round";
        const dashOff = -((performance.now() / 36) % 16);
        // Tally per-destination so we can render a small "+N" badge
        // beside each receiving zone.
        // Iter 466: also tally per-destination bytes so the badge can
        // read "+5 (4.2 MB)" — extends the byte-context arc into the
        // dry-run preview so user sees weight per receiving zone
        // before committing the plan with 'a'. Quiet skip when any
        // _META missing (badge falls back to count-only for that dest).
        // Parity w/ cv2.
        const dstCount = new Map();
        const dstBytes = new Map();
        const dstBytesOK = new Map();
        for (const [file, dst] of this._dryRunPlan.entries()) {
          dstCount.set(dst, (dstCount.get(dst) || 0) + 1);
          if (dstBytesOK.get(dst) !== false) {
            const _m = _META.get("source/" + file);
            if (_m && _m.size != null) {
              dstBytes.set(dst, (dstBytes.get(dst) || 0) + _m.size);
            } else {
              dstBytesOK.set(dst, false);
            }
          }
        }
        // Lines: one per visible row that's in the plan.
        for (let i = 0; i < w.maxRows; i++) {
          const idx = w.top + i;
          if (idx >= visible.length) break;
          const file = visible[idx];
          const dst = this._dryRunPlan.get(file);
          if (!dst) continue;
          const center = zoneCenter.get(dst);
          if (!center) continue;
          const fromX = sr.x2 - 10;
          const fromY = sr.y1 + padTop + i * (w.rowH + w.gap) + w.rowH / 2;
          // Iter 336: would this move land on a cluster that already
          // holds a byte-equal copy? If so, drop a small amber dot at
          // mid-line so the user can spot dup-creating routes before
          // committing the plan with `a`. Cheap O(dst.files) lookup;
          // dry-run is brief so the per-frame cost is negligible.
          let dupWarn = false;
          const srcMeta = _META.get("source/" + file);
          const srcSha = srcMeta && srcMeta.sha;
          if (srcSha) {
            for (const f of dst.files) {
              const m = _META.get(dst.name + "/" + f);
              if (m && m.sha === srcSha) { dupWarn = true; break; }
            }
          }
          ctx.strokeStyle = dupWarn ? "#ffd07c" : dst.color;
          ctx.globalAlpha = (0.45 + 0.35 * fade);
          ctx.lineWidth = dupWarn ? 2 : 1.5;
          ctx.setLineDash([6, 6]);
          ctx.lineDashOffset = dashOff;
          ctx.beginPath();
          ctx.moveTo(fromX, fromY);
          ctx.lineTo(center.x, center.y);
          ctx.stroke();
          ctx.setLineDash([]);
          if (dupWarn) {
            const mx = (fromX + center.x) / 2;
            const my = (fromY + center.y) / 2;
            ctx.globalAlpha = 0.9;
            ctx.fillStyle = "#ffd07c";
            ctx.font = "600 11px 'JetBrains Mono', monospace";
            ctx.textAlign = "center";
            ctx.fillText("⚠", mx, my + 4);
            ctx.textAlign = "left";
          }
        }
        // Per-destination "+N" badge above the zone center.
        ctx.font = "600 11px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        for (const [dst, n] of dstCount) {
          const center = zoneCenter.get(dst);
          if (!center) continue;
          ctx.globalAlpha = 0.8 + 0.2 * fade;
          ctx.fillStyle = dst.color;
          // Iter 466: append bytes when every planned route's meta
          // resolved cleanly. Quietly falls back to count-only badge
          // otherwise so a missing _META entry doesn't blank the dest.
          const _dbOK = dstBytesOK.get(dst) !== false;
          const _db = dstBytes.get(dst) || 0;
          const _dbLabel = (_dbOK && _db > 0)
            ? "+" + n + "  (" + formatSize(_db) + ")"
            : "+" + n;
          ctx.fillText(_dbLabel, center.x, center.y - 22);
        }
        ctx.textAlign = "left";
        ctx.restore();
      }
    } else if (this._dryRunPlan) {
      // Window expired; sweep the state.
      this._dryRunPlan = null;
      this._dryRunUntil = 0;
    }
  },
};

// ============================================================ ORBIT mode (3D)
// True 3D folder view ported from air_control.py. Palms rotate / zoom the
// scene, fist (held 0.7s) resets the view, pinch a folder to relocate it in
// 3D, point + dwell to drill in. Drop a carried file on TRASH for 2-hand
// confirm. Identity-tracked grab (label flips don't drop the file).
const Orbit = {
  // Iter 339: restore last-known camera from localStorage so re-entering
  // ORBIT keeps the user's preferred angle/zoom across sessions. Clamped
  // to the same ranges enforced by the pan/zoom code. Parity w/ cv2 338.
  yaw:   (() => { const v = parseFloat(Prefs.get("orbitYaw", "0"));   return Number.isFinite(v) ? v : 0; })(),
  pitch: (() => { const v = parseFloat(Prefs.get("orbitPitch", "0")); return Math.max(-1.3, Math.min(1.3, Number.isFinite(v) ? v : 0)); })(),
  zoom:  (() => { const v = parseFloat(Prefs.get("orbitZoom", "1"));  return Math.max(0.3, Math.min(4.0, Number.isFinite(v) ? v : 1)); })(),
  focal: 700,
  prevPalm: null, prevPalmHand: null, prevTwoDist: null,
  fistSince: { L: 0, R: 0 }, fistFired: { L: false, R: false },
  // Idle attractor: if neither hand is visible for >3s, yaw drifts slowly.
  _lastHandsT: performance.now(),
  IDLE_AFTER_MS: 3000,
  idleSpinRate: 0,                    // eased toward 0.0025 when idle

  grab: null,          // {file, fromCluster, x, y, z, byHand}
  lostFrames: 0,
  drillIndex: null,
  drillSelected: new Set(),
  drillDwell: new Dwell(700, 50),
  rowDwell: new Dwell(500, 40),
  rowDwellPt: null,
  rowDwellProg: 0,
  initialized: false,

  // 3D positions per cluster name. Chosen so no two share a coordinate -
  // any yaw/pitch rotation keeps them separated.
  DEFAULT_POS: {
    source:  [-280, -40,  60],
    archive: [ 280,  40, -60],
    keep:    [-100,  80, 180],
    trash:   [ 120, -100, 240],
  },
  nodes: [],   // file nodes in 3D, around their cluster

  layout(reseed = false) {
    for (const c of CLUSTER_DEFS) {
      // Iter 316: user-drawn custom clusters (Iter 298+) have no
      // DEFAULT_POS entry — fall back to a deterministic per-name
      // hash so the position is stable across reloads but doesn't
      // collide with the stock layout.
      if (!c.pos3) {
        const stock = this.DEFAULT_POS[c.name];
        c.pos3 = stock ? stock.slice() : _fallbackPos3(c.name);
      }
    }
    if (reseed || !this.initialized) {
      this.rebuildNodes();
      this.initialized = true;
    }
  },

  rebuildNodes() {
    // Diff-aware: keep existing nodes for files still in the same cluster so
    // disk auto-refresh doesn't jolt unrelated nodes off their current spot.
    const keep = new Map();
    for (const n of this.nodes) keep.set(n.cluster.name + "\0" + n.label, n);
    this.nodes = [];
    for (const c of CLUSTER_DEFS) {
      if (c.kind === "trash") continue;
      for (const f of c.files) {
        const key = c.name + "\0" + f;
        const old = keep.get(key);
        if (old && old.cluster === c) { this.nodes.push(old); continue; }
        const a = Math.random() * Math.PI * 2;
        const b = Math.acos(2 * Math.random() - 1);
        const r = 60 + Math.random() * 25;
        this.nodes.push({
          label: f, cluster: c,
          pos: [c.pos3[0] + r * Math.sin(b) * Math.cos(a),
                c.pos3[1] + r * Math.cos(b),
                c.pos3[2] + r * Math.sin(b) * Math.sin(a)],
        });
      }
    }
  },

  // Ease-out cubic interpolation from the current yaw/pitch/zoom to the
  // default view (0/0/1.0) over ~450ms. Captures starting values once and
  // overrides yaw/pitch/zoom each frame until the animation completes.
  resetView() {
    this._resetAnim = {
      start: performance.now(), dur: 450,
      fromY: this.yaw, fromP: this.pitch, fromZ: this.zoom,
    };
  },
  _tickResetAnim() {
    if (!this._resetAnim) return;
    const t = (performance.now() - this._resetAnim.start) / this._resetAnim.dur;
    if (t >= 1) {
      this.yaw = 0; this.pitch = 0; this.zoom = 1;
      this._resetAnim = null;
      return;
    }
    const k = 1 - Math.pow(1 - t, 3);
    this.yaw   = this._resetAnim.fromY * (1 - k);
    this.pitch = this._resetAnim.fromP * (1 - k);
    this.zoom  = this._resetAnim.fromZ + (1 - this._resetAnim.fromZ) * k;
  },

  project(p) {
    const [x, y, z] = p;
    const cy = Math.cos(this.yaw),   sy = Math.sin(this.yaw);
    const x1 =  x * cy + z * sy;
    const z1 = -x * sy + z * cy;
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    const D = this.focal * 1.8;
    const denom = Math.max(60, z2 + D);
    const s = this.focal / denom * this.zoom;
    return { x: W / 2 + x1 * s, y: H / 2 + y2 * s, z: z2, s };
  },

  // Hologram-style grid floor: 8x8 cells centered on origin at y=+groundY.
  // Pure visual; sits underneath the folders so they read as floating.
  _drawHoloFloor() {
    if (showFloor) drawHoloFloor((p) => this.project(p));
  },

  _folderRadius(s) { return Math.max(40, Math.floor(90 * s)); },

  _hitCluster(screen) {
    if (!screen) return -1;
    let best = -1, bestD = 1e9;
    const proj = CLUSTER_DEFS.map(c => this.project(c.pos3));
    const order = CLUSTER_DEFS.map((_, i) => i).sort((a, b) => proj[a].z - proj[b].z);
    for (const i of order) {
      const p = proj[i];
      const r = this._folderRadius(p.s);
      const d = Math.hypot(p.x - screen.x, p.y - screen.y);
      if (d < r && d < bestD) { bestD = d; best = i; }
    }
    return best;
  },

  // Flick-to-dispatch: cluster index whose projected center lies along the
  // release-velocity vector. Mirrors web Files.flickTarget (Iter 50).
  // Returns -1 when no flick is appropriate (low speed or no aligned target).
  _flickCluster(x, y, vx, vy, fromCluster) {
    const speed = Math.hypot(vx || 0, vy || 0);
    if (speed < 6) return -1;
    const nvx = vx / speed, nvy = vy / speed;
    const proj = CLUSTER_DEFS.map(c => this.project(c.pos3));
    let best = -1, bestScore = -Infinity;
    for (let i = 0; i < CLUSTER_DEFS.length; i++) {
      const c = CLUSTER_DEFS[i];
      if (c === fromCluster) continue;
      const dx = proj[i].x - x, dy = proj[i].y - y;
      const dist = Math.hypot(dx, dy);
      if (dist < 1) continue;
      const cosA = (dx * nvx + dy * nvy) / dist;
      if (cosA < 0.7) continue;
      const score = cosA * 2 - dist / 1000;
      if (score > bestScore) { bestScore = score; best = i; }
    }
    return best;
  },

  _hitNode(screen) {
    if (!screen) return null;
    let best = null, bestD = 30;
    for (const n of this.nodes) {
      const p = this.project(n.pos);
      const d = Math.hypot(p.x - screen.x, p.y - screen.y);
      if (d < bestD) { bestD = d; best = n; }
    }
    return best;
  },

  drillRows() {
    if (this.drillIndex == null) return [];
    const c = CLUSTER_DEFS[this.drillIndex];
    const mw = 700, mh = H - 220;
    const mx = W / 2 - mw / 2, my = 110;
    const rowH = 32, gap = 4, padTop = 90;
    const max = Math.max(1, Math.floor((mh - padTop - 20) / (rowH + gap)));
    const rects = [];
    for (let i = 0; i < c.files.length && i < max; i++) {
      const y1 = my + padTop + i * (rowH + gap);
      rects.push({ file: c.files[i], cluster: c,
                   x1: mx + 24, y1, x2: mx + mw - 24, y2: y1 + rowH });
    }
    return rects;
  },
  drillModalRect() {
    const mw = 700, mh = H - 220;
    return { x1: W / 2 - mw / 2, y1: 110, x2: W / 2 + mw / 2, y2: 110 + mh };
  },

  update(hands, dt) {
    this.layout(false);
    if (pendingTrash.active) return;

    // Iter 345: one-shot toast on first ORBIT entry per session when
    // the camera was restored from localStorage (Iter 339) to a non-
    // default view. Makes the persistence feature discoverable
    // without nagging users who haven't customized their view.
    if (!this._camRestoredAnnounced) {
      const _offset = Math.abs(this.yaw) > 0.01
                   || Math.abs(this.pitch) > 0.01
                   || Math.abs(this.zoom - 1.0) > 0.01;
      if (_offset) {
        Toasts.push("ORBIT camera restored (fist / R to reset)",
                    "#7cd6ff", 1800);
      }
      this._camRestoredAnnounced = true;
    }

    const prevP = { L: Pinch.on.L, R: Pinch.on.R };
    Pinch.update("L", hands.L); Pinch.update("R", hands.R);
    const isP = { L: Pinch.on.L, R: Pinch.on.R };

    // Idle attractor: if no hand seen for >IDLE_AFTER_MS, yaw drifts slowly.
    // Eased rate so it ramps in/out without a jolt at the transition.
    const anyHand = !!(hands.L || hands.R);
    if (anyHand) this._lastHandsT = performance.now();
    const idle = (performance.now() - this._lastHandsT) > this.IDLE_AFTER_MS;
    const target = idle ? 0.0025 : 0;
    this.idleSpinRate += (target - this.idleSpinRate) * 0.05;
    if (this.idleSpinRate > 1e-5) this.yaw += this.idleSpinRate;

    // ---------- DRILL MODE ----------
    if (this.drillIndex != null) {
      // Pinch on row -> grab (closes modal, carry as floating overlay)
      let started = false;
      for (const lab of ["R", "L"]) {
        const lms = hands[lab];
        if (!lms || !isP[lab] || prevP[lab]) continue;
        const pos = pinchPoint(lms);
        for (const row of this.drillRows()) {
          if (pos.x >= row.x1 && pos.x <= row.x2 && pos.y >= row.y1 && pos.y <= row.y2) {
            const filesToCarry = this.drillSelected.has(row.file)
              ? Array.from(this.drillSelected) : [row.file];
            this.grab = { files: filesToCarry, fromCluster: row.cluster,
                          x: pos.x, y: pos.y, byHand: lab, _drill: true };
            this.drillIndex = null;
            this.drillSelected.clear();
            this.rowDwellPt = null;
            started = true;
            break;
          }
        }
        if (started) break;
      }
      if (!started) {
        // Point + dwell on row to toggle selection
        let pt = null;
        for (const lab of ["R", "L"]) {
          const lms = hands[lab];
          if (lms && isPoint(lms) && !isP[lab]) { pt = lmToScreen(lms, 8); break; }
        }
        let id = null;
        if (pt) {
          for (const row of this.drillRows()) {
            if (pt.x >= row.x1 && pt.x <= row.x2 && pt.y >= row.y1 && pt.y <= row.y2) {
              id = "row:" + row.file; break;
            }
          }
        }
        const { prog, fired } = this.rowDwell.update(pt, id);
        this.rowDwellPt = pt; this.rowDwellProg = id ? prog : 0;
        if (fired && id) {
          const f = id.slice(4);
          if (this.drillSelected.has(f)) this.drillSelected.delete(f);
          else this.drillSelected.add(f);
        }
        for (const lab of ["L", "R"]) {
          const lms = hands[lab];
          if (lms && isPalm(lms)) {
            this.drillIndex = null; this.drillSelected.clear();
            break;
          }
        }
      }
      return;
    }

    // ---------- CARRYING (from drill, identity-tracked) ----------
    if (this.grab && this.grab._drill) {
      const cands = [];
      if (hands.L) cands.push({ lab: "L", lms: hands.L, pos: pinchPoint(hands.L) });
      if (hands.R) cands.push({ lab: "R", lms: hands.R, pos: pinchPoint(hands.R) });
      if (!cands.length) {
        this.lostFrames++;
        if (this.lostFrames > 15) { this.grab = null; this.lostFrames = 0; }
        return;
      }
      const anchor = { x: this.grab.x, y: this.grab.y };
      let best = cands[0];
      let bestD = Math.hypot(best.pos.x - anchor.x, best.pos.y - anchor.y);
      for (let i = 1; i < cands.length; i++) {
        const d = Math.hypot(cands[i].pos.x - anchor.x, cands[i].pos.y - anchor.y);
        if (d < bestD) { best = cands[i]; bestD = d; }
      }
      if (bestD > 350) {
        this.lostFrames++;
        if (this.lostFrames > 15) { this.grab = null; this.lostFrames = 0; }
        return;
      }
      this.lostFrames = 0;
      this.grab.byHand = best.lab;
      if (pinchRatio(best.lms) < 0.62) {
        const ndx = best.pos.x - this.grab.x;
        const ndy = best.pos.y - this.grab.y;
        this.grab._vx = (this.grab._vx || 0) * 0.7 + ndx * 0.3;
        this.grab._vy = (this.grab._vy || 0) * 0.7 + ndy * 0.3;
        this.grab.x = best.pos.x; this.grab.y = best.pos.y;
      } else {
        // Release -> drop on nearest cluster, or flick along velocity.
        let idx = this._hitCluster({ x: this.grab.x, y: this.grab.y });
        // Flick fallback: only when release landed in dead space. Releasing
        // on the source-of-grab cancels the dispatch cleanly.
        if (idx < 0) {
          const fi = this._flickCluster(this.grab.x, this.grab.y,
                                        this.grab._vx || 0, this.grab._vy || 0,
                                        this.grab.fromCluster);
          if (fi >= 0) idx = fi;
        }
        if (idx >= 0 && CLUSTER_DEFS[idx] !== this.grab.fromCluster) {
          const dst = CLUSTER_DEFS[idx];
          if (dst.kind === "trash") {
            armTrash(this.grab.files, { from: this.grab.fromCluster, to: dst },
                     best.lab === "L" ? "R" : "L");
          } else {
            const from = this.grab.fromCluster;
            const files = this.grab.files.slice();
            for (const f of files) {
              from.files = from.files.filter(x => x !== f);
              if (!dst.files.includes(f)) dst.files.push(f);
              _metaTransferOnMove(from, dst, f);
            }
            this.rebuildNodes();
            const dir = (this.grab._vx != null)
              ? { x: this.grab._vx, y: this.grab._vy } : null;
            Particles.burst(this.grab.x, this.grab.y, dst.color,
                            16 + 6 * files.length, dir);
            const dp = this.project(dst.pos3);
            Shockwave.push(this.grab.x, this.grab.y, dst.color,
                           { r1: 80 + 8 * files.length });
            Shockwave.push(dp.x, dp.y, dst.color,
                           { r1: 64, life: 480, width: 2 });
            SFX.drop(files.length);
            Flights.push({
              file: files.length > 1 ? files.length + " files" : files[0],
              color: dst.color,
              x: this.grab.x, y: this.grab.y, tx: dp.x, ty: dp.y,
            });
            flashCluster(dst);
            // Iter 405: total bytes on multi-file ORBIT dispatch toast.
            let _szSuffix6549 = "";
            if (files.length > 1) {
              let _b = 0, _ok = true;
              for (const _f of files) {
                const _m = _META.get(from.name + "/" + _f);
                if (_m && _m.size != null) _b += _m.size;
                else { _ok = false; break; }
              }
              if (_ok && _b > 0) _szSuffix6549 = " (" + formatSize(_b) + ")";
            }
            Toasts.push((files.length > 1
                         ? files.length + " files" + _szSuffix6549
                         : files[0])
                        + "  ->  " + dst.name, dst.color);
            ActivityLog.push(from.name, dst.name, files, "move");
            UndoStack.push(from, dst, files, "move");
            Pulses.push(from, dst);
            Stats.bump("move", files.length);
            DeltaBadges.push(from, -files.length);
            DeltaBadges.push(dst, +files.length);
            if (WS.handle) enqueueOp("move", async () => {
              for (const f of files) await realMove(from.name, dst.name, f);
            });
            else Toasts.push("(visual only - press O)", "#888", 2200);
          }
        }
        this.grab = null;
      }
      return;
    }

    // ---------- PINCH-DRAG a 3D node in the open scene ----------
    if (this.grab) {
      // identity-track
      const cands = [];
      if (hands.L) cands.push({ lab: "L", lms: hands.L, pos: pinchPoint(hands.L) });
      if (hands.R) cands.push({ lab: "R", lms: hands.R, pos: pinchPoint(hands.R) });
      if (!cands.length) {
        this.lostFrames++;
        if (this.lostFrames > 15) { this.grab = null; this.lostFrames = 0; }
        return;
      }
      const anchor = { x: this.grab.x, y: this.grab.y };
      let best = cands[0];
      let bestD = Math.hypot(best.pos.x - anchor.x, best.pos.y - anchor.y);
      for (let i = 1; i < cands.length; i++) {
        const d = Math.hypot(cands[i].pos.x - anchor.x, cands[i].pos.y - anchor.y);
        if (d < bestD) { best = cands[i]; bestD = d; }
      }
      if (bestD > 350) {
        this.lostFrames++;
        if (this.lostFrames > 15) { this.grab = null; this.lostFrames = 0; }
        return;
      }
      this.lostFrames = 0;
      this.grab.byHand = best.lab;
      if (pinchRatio(best.lms) < 0.62) {
        const ndx = best.pos.x - this.grab.x;
        const ndy = best.pos.y - this.grab.y;
        this.grab._vx = (this.grab._vx || 0) * 0.7 + ndx * 0.3;
        this.grab._vy = (this.grab._vy || 0) * 0.7 + ndy * 0.3;
        this.grab.x = best.pos.x; this.grab.y = best.pos.y;
        // also drag the node in 3D screen-aligned plane
        if (this.grab.node) {
          const p0 = this.project(this.grab.startWorld);
          const dxs = (best.pos.x - this.grab.startScreen.x) / Math.max(0.05, p0.s);
          const dys = (best.pos.y - this.grab.startScreen.y) / Math.max(0.05, p0.s);
          const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
          const cp = Math.cos(this.pitch);
          this.grab.node.pos[0] = this.grab.startWorld[0] + cy * dxs;
          this.grab.node.pos[1] = this.grab.startWorld[1] + dys / Math.max(0.25, cp);
          this.grab.node.pos[2] = this.grab.startWorld[2] + sy * dxs;
        }
      } else {
        // Release -> drop on cluster, or flick along velocity.
        let idx = this._hitCluster({ x: this.grab.x, y: this.grab.y });
        const fromCl = this.grab.node && this.grab.node.cluster;
        // Flick fallback: only on dead-space release. See Iter 64.
        if (idx < 0) {
          const fi = this._flickCluster(this.grab.x, this.grab.y,
                                        this.grab._vx || 0, this.grab._vy || 0,
                                        fromCl);
          if (fi >= 0) idx = fi;
        }
        if (idx >= 0 && this.grab.node && CLUSTER_DEFS[idx] !== this.grab.node.cluster) {
          const dst = CLUSTER_DEFS[idx];
          const from = this.grab.node.cluster;
          const fname = this.grab.node.label;
          if (dst.kind === "trash") {
            armTrash([fname], { from, to: dst },
                     best.lab === "L" ? "R" : "L");
          } else {
            from.files = from.files.filter(f => f !== fname);
            if (!dst.files.includes(fname)) dst.files.push(fname);
            _metaTransferOnMove(from, dst, fname);
            this.rebuildNodes();
            const dir = (this.grab._vx != null)
              ? { x: this.grab._vx, y: this.grab._vy } : null;
            Particles.burst(this.grab.x, this.grab.y, dst.color, 28, dir);
            const dp = this.project(dst.pos3);
            Shockwave.push(this.grab.x, this.grab.y, dst.color);
            Shockwave.push(dp.x, dp.y, dst.color,
                           { r1: 64, life: 480, width: 2 });
            SFX.drop();
            Flights.push({
              file: fname, color: dst.color,
              x: this.grab.x, y: this.grab.y, tx: dp.x, ty: dp.y,
            });
            flashCluster(dst);
            Toasts.push(fname + "  ->  " + dst.name, dst.color);
            ActivityLog.push(from.name, dst.name, [fname], "move");
            UndoStack.push(from, dst, [fname], "move");
            Pulses.push(from, dst);
            Stats.bump("move");
            DeltaBadges.push(from, -1);
            DeltaBadges.push(dst, +1);
            if (WS.handle)
              enqueueOp("move", () => realMove(from.name, dst.name, fname));
            else
              Toasts.push("(visual only - press O)", "#888", 2200);
          }
        }
        this.grab = null;
      }
      return;
    }

    // ---------- Try start a pinch-drag on a file node ----------
    for (const lab of ["R", "L"]) {
      const lms = hands[lab];
      if (!lms || !isP[lab] || prevP[lab]) continue;
      const pos = pinchPoint(lms);
      const n = this._hitNode(pos);
      if (n) {
        this.grab = {
          node: n, byHand: lab, x: pos.x, y: pos.y,
          startWorld: n.pos.slice(),
          startScreen: { x: pos.x, y: pos.y },
        };
        return;
      }
    }

    // ---------- Camera controls: palm pan / both-palm zoom / fist reset ----------
    const rh = hands.R, lh = hands.L;
    const bothPalm = rh && lh && isPalm(rh) && isPalm(lh);
    if (bothPalm) {
      const rp = lmToScreen(rh, 0), lp = lmToScreen(lh, 0);
      const d = Math.hypot(rp.x - lp.x, rp.y - lp.y);
      if (this.prevTwoDist && this.prevTwoDist > 30) {
        this.zoom = Math.max(0.3, Math.min(4.0, this.zoom * (d / this.prevTwoDist)));
      }
      this.prevTwoDist = d;
      this.prevPalm = null; this.prevPalmHand = null;
    } else {
      this.prevTwoDist = null;
      let panHand = null;
      for (const lab of ["R", "L"]) {
        if (hands[lab] && isPalm(hands[lab])) { panHand = lab; break; }
      }
      if (panHand) {
        const palm = lmToScreen(hands[panHand], 0);
        if (this.prevPalmHand === panHand && this.prevPalm) {
          const dx = palm.x - this.prevPalm.x;
          const dy = palm.y - this.prevPalm.y;
          this.yaw  += dx * 0.008;
          this.pitch = Math.max(-1.3, Math.min(1.3, this.pitch + dy * 0.005));
        }
        this.prevPalm = palm; this.prevPalmHand = panHand;
      } else {
        this.prevPalm = null; this.prevPalmHand = null;
      }
    }

    // Fist held 0.7 s -> reset view
    for (const lab of ["R", "L"]) {
      const lms = hands[lab];
      const f = lms && isFist(lms);
      if (f) {
        if (!this.fistSince[lab]) this.fistSince[lab] = performance.now();
        else if (!this.fistFired[lab] &&
                 performance.now() - this.fistSince[lab] > 700) {
          this.resetView();
          this.fistFired[lab] = true;
        }
      } else {
        this.fistSince[lab] = 0;
        this.fistFired[lab] = false;
      }
    }

    // Point + dwell on a folder => drill in
    let pt = null;
    for (const lab of ["R", "L"]) {
      const lms = hands[lab];
      if (lms && isPoint(lms) && !isP[lab]) { pt = lmToScreen(lms, 8); break; }
    }
    // Cluster hover nameplate read this each frame.
    this._hoverHands = pt;
    let id = null;
    if (pt) {
      const idx = this._hitCluster(pt);
      if (idx >= 0 && CLUSTER_DEFS[idx].kind !== "trash") id = "c:" + idx;
    }
    const { prog, fired } = this.drillDwell.update(pt, id);
    this.rowDwellPt = pt; this.rowDwellProg = id ? prog : 0;
    if (fired && id) this.drillIndex = parseInt(id.slice(2));

    // Iter 339: persist camera yaw/pitch/zoom to localStorage so the
    // next ORBIT session restores the user's last view. Skipped during
    // idle_spin (would dirty localStorage every frame for drift the
    // user didn't ask to persist) and throttled to 3s so an active
    // pan doesn't thrash storage. Only writes when delta is meaningful.
    if (!idle) {
      const ls = this._camLastSaved || { y: 0, p: 0, z: 1 };
      if (Math.abs(this.yaw - ls.y) > 0.009
          || Math.abs(this.pitch - ls.p) > 0.009
          || Math.abs(this.zoom - ls.z) > 0.02) {
        const t = performance.now();
        if (t - (this._camLastSaveT || 0) > 3000) {
          Prefs.set("orbitYaw", this.yaw.toFixed(4));
          Prefs.set("orbitPitch", this.pitch.toFixed(4));
          Prefs.set("orbitZoom", this.zoom.toFixed(4));
          this._camLastSaved = { y: this.yaw, p: this.pitch, z: this.zoom };
          this._camLastSaveT = t;
        }
      }
    }
  },

  // ---- render ----
  render() {
    this._tickResetAnim();
    // Holographic grid floor first so folders / nodes sit on top of it.
    this._drawHoloFloor();
    // Faint cluster-to-cluster connection lines.
    Pulses.renderConnections((p) => this.project(p), (c) => c.pos3);
    // Sort clusters back-to-front
    const proj = CLUSTER_DEFS.map(c => ({ c, p: this.project(c.pos3) }));
    proj.sort((a, b) => b.p.z - a.p.z);

    // Folders — rounded tab + body, vertical gradient, small "paper" lines
    // inside hinting at documents, hover-glow when this is the drop target.
    const dropIdx = (this.grab && this.grab.x != null) ? this._hitCluster({ x: this.grab.x, y: this.grab.y }) : -1;
    for (const { c, p } of proj) {
      const r = this._folderRadius(p.s);
      const bodyH = Math.floor(r * 1.4);
      const bodyW = r * 2;
      const tabW = Math.floor(r * 0.55);
      const tabH = Math.floor(r * 0.30);
      const bx = p.x - r, by = p.y - bodyH / 2;
      const tx = bx + Math.floor(r * 0.15), ty = by - tabH + 6;
      const isDropTarget = (dropIdx >= 0 && CLUSTER_DEFS[dropIdx] === c
                            && this.grab && this.grab.fromCluster !== c);
      const isFlashing = flashFrac(c) > 0;
      const rim = (this.grab && this.grab.fromCluster === c) ? 3
                : isDropTarget ? 3 : 1.5;
      const radius = Math.max(6, Math.floor(r * 0.18));

      // Drop shadow + body fill via gradient (top deeper, bottom slightly lifted)
      ctx.save();
      ctx.shadowColor = "rgba(0, 0, 0, 0.6)";
      ctx.shadowBlur = isDropTarget ? 26 : 16;
      ctx.shadowOffsetY = 8;
      const g = ctx.createLinearGradient(0, by, 0, by + bodyH);
      g.addColorStop(0, "rgba(20, 22, 32, 0.95)");
      g.addColorStop(1, "rgba(8, 10, 16, 0.95)");
      ctx.fillStyle = g;
      fillRound(bx, by, bodyW, bodyH, radius);
      ctx.restore();

      // Tab (color tinted)
      ctx.fillStyle = c.color + "66";
      fillRound(tx, ty, tabW, tabH + 6, Math.floor(radius * 0.7));
      ctx.strokeStyle = c.color;
      ctx.lineWidth = 1.2;
      strokeRound(tx + 0.5, ty + 0.5, tabW - 1, tabH + 5, Math.floor(radius * 0.7));

      // Glow ring when this is the drop target
      if (isDropTarget || isFlashing) {
        const intensity = isFlashing ? flashFrac(c) : 0.7;
        ctx.save();
        ctx.shadowColor = c.color;
        ctx.shadowBlur = 18 * intensity + 8;
        ctx.strokeStyle = c.color;
        ctx.lineWidth = 2.5;
        strokeRound(bx + 0.5, by + 0.5, bodyW - 1, bodyH - 1, radius);
        ctx.restore();
      }

      // Body rim
      ctx.strokeStyle = c.color;
      ctx.lineWidth = rim;
      strokeRound(bx + 0.5, by + 0.5, bodyW - 1, bodyH - 1, radius);

      // Inner highlight (1px lighter line just inside)
      ctx.strokeStyle = "rgba(255,255,255,0.06)";
      ctx.lineWidth = 1;
      strokeRound(bx + 2.5, by + 2.5, bodyW - 5, bodyH - 5, Math.max(2, radius - 2));

      if (c.kind === "trash") {
        const inset = Math.floor(r * 0.36);
        ctx.strokeStyle = c.color;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(bx + inset, by + inset);
        ctx.lineTo(bx + bodyW - inset, by + bodyH - inset);
        ctx.moveTo(bx + bodyW - inset, by + inset);
        ctx.lineTo(bx + inset, by + bodyH - inset);
        ctx.stroke();
      } else if (c.files.length > 0) {
        // Tiny "paper" hint lines inside — 3 horizontal dashes suggesting docs
        const pStart = bx + Math.floor(bodyW * 0.18);
        const pEnd   = bx + bodyW - Math.floor(bodyW * 0.18);
        const baseY  = by + Math.floor(bodyH * 0.55);
        ctx.strokeStyle = "rgba(255,255,255,0.10)";
        ctx.lineWidth = 1;
        for (let li = 0; li < 3; li++) {
          const y = baseY + li * Math.max(4, Math.floor(bodyH * 0.07));
          ctx.beginPath();
          ctx.moveTo(pStart, y);
          ctx.lineTo(pEnd - li * Math.floor(bodyW * 0.08), y);
          ctx.stroke();
        }
      }

      ctx.textAlign = "center";
      ctx.fillStyle = c.color;
      ctx.font = "600 " + Math.max(11, Math.floor(13 * p.s)) + "px 'JetBrains Mono', monospace";
      ctx.fillText(c.name, p.x, p.y - 4);
      ctx.fillStyle = "#888";
      ctx.font = Math.max(9, Math.floor(11 * p.s)) + "px 'JetBrains Mono', monospace";
      const sub = c.kind === "trash" ? "drop to delete" : clusterCountSubtitle(c);
      // Iter 276: count bounce on Orbit cluster subtitle (skip trash —
      // its sub is static text, not a count).
      const _ox = p.x;
      const _oy = p.y + Math.floor(bodyH * 0.32);
      if (c.kind !== "trash") {
        const _bs = clusterBounceScale(c);
        if (_bs !== 1.0) {
          ctx.save();
          ctx.translate(_ox, _oy);
          ctx.scale(_bs, _bs);
          ctx.fillText(sub, 0, 0);
          ctx.restore();
        } else {
          ctx.fillText(sub, _ox, _oy);
        }
      } else {
        ctx.fillText(sub, _ox, _oy);
      }
      ctx.textAlign = "left";
    }

    // File nodes (depth-sort relative to viewer)
    const nodeOrder = this.nodes.map((n, i) => ({ n, p: this.project(n.pos), i }))
                                 .sort((a, b) => b.p.z - a.p.z);
    for (const { n, p } of nodeOrder) {
      const isDrag = this.grab && this.grab.node === n;
      const r = isDrag ? 6 : Math.max(2, 3 * p.s);
      ctx.fillStyle = n.cluster.color;
      ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI * 2); ctx.fill();
      if (isDrag) {
        ctx.strokeStyle = "rgba(255,255,255,0.7)";
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(p.x, p.y, 12, 0, Math.PI * 2); ctx.stroke();
      }
    }

    // Status row. Iter 340: when camera is offset from default (e.g.,
    // restored via Iter 339 or actively panned/zoomed), append a faint
    // cyan hint that fist/R resets it so the restored view doesn't
    // feel mysterious. Skipped at default.
    ctx.fillStyle = "#666";
    ctx.font = "10px 'JetBrains Mono', monospace";
    const _orbStatus = `yaw ${(this.yaw * 180 / Math.PI | 0)}°  pitch ${(this.pitch * 180 / Math.PI | 0)}°  zoom ${this.zoom.toFixed(2)}x`;
    const _orbX = W / 2 - 140;
    ctx.fillText(_orbStatus, _orbX, H - 60);
    const _orbOffset = Math.abs(this.yaw) > 0.01
                    || Math.abs(this.pitch) > 0.01
                    || Math.abs(this.zoom - 1.0) > 0.01;
    if (_orbOffset) {
      const _orbW = ctx.measureText(_orbStatus).width;
      ctx.fillStyle = "#ffd07c";
      ctx.fillText("(fist / R to reset)", _orbX + _orbW + 16, H - 60);
    }

    // Legend (left)
    // Iter 168: shifted down from y=100 to y=132 so it no longer overlaps
    // the Stats pill at (32, 102, ~150, 22) — first row 'palm (any) pan'
    // was rendering under the pill background.
    ctx.fillStyle = "rgba(0,0,0,0.5)";
    ctx.fillRect(20, 132, 260, 130);
    ctx.strokeStyle = "rgba(255,255,255,0.10)";
    ctx.strokeRect(20, 132, 260, 130);
    ctx.fillStyle = "#888";
    ctx.font = "11px 'JetBrains Mono', monospace";
    const lines = [
      "palm (any)       pan",
      "both palms       zoom",
      "fist 0.7s / R    reset",
      "point + dwell    drill",
      "pinch folder     drag 3D",
    ];
    for (let i = 0; i < lines.length; i++) ctx.fillText(lines[i], 32, 156 + i * 18);

    // Pulses travelling along cluster connection lines.
    Pulses.renderPulses((p) => this.project(p), (c) => c.pos3);

    // Cluster hover nameplate. Only shows when NOT grabbing AND a hand is
    // actively pointing; the tooltip never blocks dispatch flow.
    if (!this.grab && this._hoverHands) {
      const ptr = this._hoverHands;
      const idx = this._hitCluster(ptr);
      if (idx >= 0) {
        const c = CLUSTER_DEFS[idx];
        const p = this.project(c.pos3);
        drawClusterTooltip(p.x, p.y, c);
      }
    }

    // Ghost ping on every valid cluster + aim beam to the nearest one.
    if (this.grab && (this.grab.files || this.grab.node)) {
      const fromC = this.grab.fromCluster ||
                    (this.grab.node && this.grab.node.cluster);
      const candidates = [];
      for (const c of CLUSTER_DEFS) {
        if (c === fromC) continue;
        const cp = this.project(c.pos3);
        candidates.push({ c, p: cp });
      }
      const cursor = { x: this.grab.x, y: this.grab.y };
      for (const cand of candidates) {
        drawTargetPing(cand.p.x, cand.p.y, cand.c.color);
        drawProximityHalo(cand.p.x, cand.p.y, cursor, cand.c.color);
      }
      let best = null, bestD = Infinity;
      for (const cand of candidates) {
        const d = Math.hypot(cand.p.x - this.grab.x, cand.p.y - this.grab.y);
        if (d < bestD) { bestD = d; best = cand; }
      }
      if (best) {
        const a = Math.max(0.25, Math.min(1, 1 - (bestD - 80) / 400));
        drawAim({ x: this.grab.x, y: this.grab.y },
                { x: best.p.x, y: best.p.y }, best.c.color, a);
      }
      // Flick aim preview in 3D space -- only when cursor is in dead
      // space (not over a folder). Matches the new dead-space-only
      // flick gate from Iter 64.
      const overIdx = this._hitCluster({ x: this.grab.x, y: this.grab.y });
      if (overIdx < 0) {
        const fromCl = this.grab.fromCluster ||
                       (this.grab.node && this.grab.node.cluster);
        const fi = this._flickCluster(this.grab.x, this.grab.y,
                                      this.grab._vx || 0, this.grab._vy || 0,
                                      fromCl);
        if (fi >= 0) {
          const fc = CLUSTER_DEFS[fi];
          const fp = this.project(fc.pos3);
          drawFlickPreview(this.grab.x, this.grab.y, fp.x, fp.y, fc.color);
        }
      }
    }

    // Carried-files drag bubble (with stack visual underneath for multi-file)
    if (this.grab && this.grab.files) {
      const x = this.grab.x, y = this.grab.y;
      drawCarryStack(x, y, this.grab.files.length,
                     this.grab.fromCluster.color,
                     { w: 180, h: 36, offsetY: 24 });
      ctx.fillStyle = "rgba(0,0,0,0.85)";
      ctx.fillRect(x - 90, y - 18, 180, 36);
      ctx.strokeStyle = "#7cd6ff";
      ctx.strokeRect(x - 90, y - 18, 180, 36);
      ctx.fillStyle = "#fff";
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      const title = this.grab.files.length > 1
        ? `${this.grab.files.length} files` : this.grab.files[0];
      ctx.fillText(title, x, y - 2);
      ctx.fillStyle = "#888";
      ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.fillText("from " + this.grab.fromCluster.name + "  ->  drop", x, y + 12);
      ctx.textAlign = "left";
    }

    // Drill modal
    if (this.drillIndex != null) this._renderDrill();

    // Dwell ring on fingertip (drill-in target)
    if (this.rowDwellPt && this.rowDwellProg > 0.01 && this.drillIndex == null) {
      const p = this.rowDwellPt;
      ctx.strokeStyle = "#a0ff7c";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 18, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * this.rowDwellProg);
      ctx.stroke();
    }
  },

  _renderDrill() {
    const c = CLUSTER_DEFS[this.drillIndex];
    const m = this.drillModalRect();
    ctx.fillStyle = "rgba(0,0,0,0.70)";
    ctx.fillRect(0, 80, W, H - 100);
    ctx.fillStyle = "rgba(8,10,16,0.95)";
    ctx.fillRect(m.x1, m.y1, m.x2 - m.x1, m.y2 - m.y1);
    ctx.strokeStyle = c.color;
    ctx.lineWidth = 1;
    ctx.strokeRect(m.x1, m.y1, m.x2 - m.x1, m.y2 - m.y1);
    ctx.fillStyle = c.color;
    ctx.font = "600 20px 'JetBrains Mono', monospace";
    ctx.fillText(c.name, m.x1 + 24, m.y1 + 42);
    // Iter 360: cluster_count_subtitle (bytes/count/mtime/dup/
    // verified) directly under the name so the drilled-in view
    // surfaces the same zone aggregates visible in FILES + ORBIT
    // cluster zones. Parity w/ cv2 359.
    ctx.fillStyle = "#aaa";
    ctx.font = "10px 'JetBrains Mono', monospace";
    // Iter 408: extension breakdown appended to the subtitle on the
    // same line so layout/padTop stays unchanged. Top 3 by count +
    // "+N more" tail tells the user whether a cluster is png-
    // dominant, mixed, etc., without scrolling the row list.
    try {
      let _sub = clusterCountSubtitle(c);
      if (c.files && c.files.length) {
        const _ec = new Map();
        for (const _f of c.files) {
          const _i = _f.lastIndexOf(".");
          const _ext = (_i > 0 ? _f.slice(_i).toLowerCase() : "(none)");
          _ec.set(_ext, (_ec.get(_ext) || 0) + 1);
        }
        const _sorted = [..._ec.entries()].sort((a, b) => b[1] - a[1]);
        const _top = _sorted.slice(0, 3)
          .map(([e, n]) => e + " ×" + n);
        let _es = _top.join(", ");
        if (_sorted.length > 3) {
          _es += "  + " + (_sorted.length - 3) + " more";
        }
        if (_es) _sub = _sub + "   ·   " + _es;
      }
      ctx.fillText(_sub, m.x1 + 24, m.y1 + 60);
    } catch (_) { /* never block drill header */ }
    ctx.fillStyle = "#888";
    ctx.font = "11px 'JetBrains Mono', monospace";
    // Iter 370: surface V = peek (Iter 357 added inside-drill V key).
    // Iter 433: append byte total to the "N selected" branch so user
    // sees how much they're about to dispatch (parity w/ cv2 433).
    let _selBsfx = "";
    if (this.drillSelected.size > 0) {
      let _sb = 0, _sbOK = true;
      for (const _f of this.drillSelected) {
        const _m = _META.get(c.name + "/" + _f);
        if (_m && _m.size != null) _sb += _m.size;
        else { _sbOK = false; break; }
      }
      if (_sbOK && _sb > 0) _selBsfx = ", " + formatSize(_sb);
    }
    const hint = this.drillSelected.size
      ? `${this.drillSelected.size} selected${_selBsfx}   ·   pinch to drag   ·   V = peek   ·   palm to close`
      : `point + dwell to select   ·   pinch to drag   ·   V = peek   ·   palm to close`;
    ctx.fillText(hint, m.x1 + 24, m.y1 + 78);
    // Iter 385: empty-folder placeholder + user-cluster delete hint
    // (parity w/ cv2; previously the drill modal just rendered no
    // rows when the cluster was empty, leaving the user staring at
    // an apparently-broken panel).
    if (!c.files || !c.files.length) {
      ctx.save();
      ctx.fillStyle = "#888";
      ctx.font = "14px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      const _midX = (m.x1 + m.x2) / 2;
      const _midY = (m.y1 + m.y2) / 2;
      ctx.fillText("(empty folder)", _midX, _midY);
      if (c._customRect) {
        ctx.fillStyle = "#7cd6ff";
        ctx.font = "11px 'JetBrains Mono', monospace";
        ctx.fillText("press '-' to delete this cluster",
                     _midX, _midY + 24);
      }
      ctx.restore();
    }
    for (const row of this.drillRows()) {
      const sel = this.drillSelected.has(row.file);
      ctx.fillStyle = sel ? "rgba(124,214,255,0.18)" : "rgba(255,255,255,0.04)";
      ctx.fillRect(row.x1, row.y1, row.x2 - row.x1, row.y2 - row.y1);
      if (sel) {
        ctx.strokeStyle = "#7cd6ff";
        ctx.lineWidth = 1;
        ctx.strokeRect(row.x1, row.y1, row.x2 - row.x1, row.y2 - row.y1);
      }
      const bx = row.x1 + 14, by = row.y1 + 10;
      ctx.fillStyle = sel ? "#7cd6ff" : "#444";
      ctx.fillRect(bx, by, 12, 12);
      if (sel) {
        ctx.strokeStyle = "#000";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(bx + 2, by + 6); ctx.lineTo(bx + 5, by + 9); ctx.lineTo(bx + 10, by + 3);
        ctx.stroke();
      }
      ctx.fillStyle = c.color;
      ctx.fillRect(row.x1 + 36, row.y1 + 12, 8, 8);
      ctx.fillStyle = "#ddd";
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.fillText(row.file, row.x1 + 52, row.y1 + 21);
      const meta = _META.get(row.cluster.name + "/" + row.file);
      if (meta) {
        ctx.fillStyle = "#777";
        ctx.font = "10px 'JetBrains Mono', monospace";
        ctx.textAlign = "right";
        const sizeText = formatSize(meta.size) +
                       (meta.mtime ? "   " + formatTimeAgo(meta.mtime) : "");
        ctx.fillText(sizeText, row.x2 - 12, row.y1 + 21);
        // Iter 355: dup ≡ + verified ✓ glyphs on drill rows (parity
        // w/ FILES source-row markers from Iter 283 / Iter 293).
        // Sit to the left of the size readout so a row reads
        // "filename                        ≡ ✓ 24 KB · 3m".
        const sizeW = ctx.measureText(sizeText).width;
        let glyphX = row.x2 - 16 - sizeW - 4;
        ctx.font = "600 13px 'JetBrains Mono', monospace";
        if (meta.sha && _dupShaSetLazy().has(meta.sha)) {
          ctx.fillStyle = "#7cd6ff";
          ctx.fillText("≡", glyphX, row.y1 + 21);
          glyphX -= 16;
        }
        if (meta.verified) {
          ctx.fillStyle = "#a0ff7c";
          ctx.fillText("✓", glyphX, row.y1 + 21);
        }
        ctx.textAlign = "left";
      }
    }
    if (this.rowDwellPt && this.rowDwellProg > 0.01) {
      const p = this.rowDwellPt;
      ctx.strokeStyle = "#7cd6ff";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 18, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * this.rowDwellProg);
      ctx.stroke();
    }
  },
};

// ============================================================ TOPO mode (3D)
// 3D force-directed network. Same camera math as Orbit but with spring +
// repulsion physics in true 3D space. Each frame we run the physics in 3D,
// project every cluster + node to screen, and write the result into _x/_y so
// the existing 2D hit tests + render code keep working unchanged.
const Topo = {
  // 3D camera state. Iter 339: restored from localStorage on boot so
  // TOPO retains the last orientation/zoom across reloads (independent
  // of ORBIT's saved cam). Clamped to the same ranges as pan/zoom.
  yaw:   (() => { const v = parseFloat(Prefs.get("topoYaw", "0"));   return Number.isFinite(v) ? v : 0; })(),
  pitch: (() => { const v = parseFloat(Prefs.get("topoPitch", "0")); return Math.max(-1.3, Math.min(1.3, Number.isFinite(v) ? v : 0)); })(),
  zoom:  (() => { const v = parseFloat(Prefs.get("topoZoom", "1"));  return Math.max(0.3, Math.min(4.0, Number.isFinite(v) ? v : 1)); })(),
  focal: 700,
  prevPalm: null, prevPalmHand: null, prevTwoDist: null,
  fistSince: { L: 0, R: 0 }, fistFired: { L: false, R: false },
  // Idle attractor (mirror of Orbit's; same threshold + rate).
  _lastHandsT: performance.now(),
  IDLE_AFTER_MS: 3000,
  idleSpinRate: 0,

  nodes: [],
  grab: null,
  drillIndex: null,
  drillSelected: new Set(),
  drillDwell: new Dwell(700, 50),
  rowDwell: new Dwell(500, 40),
  rowDwellPt: null,
  rowDwellProg: 0,
  initialized: false,

  // Distinct organic layout (different from Orbit's hierarchical placement)
  DEFAULT_POS: {
    source:  [   0,    0,    0],
    archive: [ 260, -110,   60],
    keep:    [-260,  -80, -100],
    trash:   [  40,  180,  200],
  },

  // Ease-out cubic interpolation from the current yaw/pitch/zoom to the
  // default view (0/0/1.0) over ~450ms. Captures starting values once and
  // overrides yaw/pitch/zoom each frame until the animation completes.
  resetView() {
    this._resetAnim = {
      start: performance.now(), dur: 450,
      fromY: this.yaw, fromP: this.pitch, fromZ: this.zoom,
    };
  },
  _tickResetAnim() {
    if (!this._resetAnim) return;
    const t = (performance.now() - this._resetAnim.start) / this._resetAnim.dur;
    if (t >= 1) {
      this.yaw = 0; this.pitch = 0; this.zoom = 1;
      this._resetAnim = null;
      return;
    }
    const k = 1 - Math.pow(1 - t, 3);
    this.yaw   = this._resetAnim.fromY * (1 - k);
    this.pitch = this._resetAnim.fromP * (1 - k);
    this.zoom  = this._resetAnim.fromZ + (1 - this._resetAnim.fromZ) * k;
  },

  project(p) {
    const [x, y, z] = p;
    const cy = Math.cos(this.yaw),   sy = Math.sin(this.yaw);
    const x1 =  x * cy + z * sy;
    const z1 = -x * sy + z * cy;
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    const D = this.focal * 1.8;
    const denom = Math.max(60, z2 + D);
    const s = this.focal / denom * this.zoom;
    return { x: W / 2 + x1 * s, y: H / 2 + y2 * s, z: z2, s };
  },

  layoutClusters(reseed = false) {
    for (const c of CLUSTER_DEFS) {
      // Iter 316: same fallback story as Orbit — user clusters with
      // no DEFAULT_POS entry get a hashed-name fallback so TOPO no
      // longer crashes when CLUSTER_DEFS contains custom rows.
      if (!c._topo3) {
        const stock = this.DEFAULT_POS[c.name];
        c._topo3 = stock ? stock.slice() : _fallbackPos3(c.name);
      }
      const p = this.project(c._topo3);
      c._x = p.x; c._y = p.y; c._z = p.z; c._scale = p.s;
    }
    if (reseed || !this.initialized) {
      this.rebuildNodes();
      this.initialized = true;
    }
  },

  rebuildNodes() {
    const keep = new Map();
    for (const n of this.nodes) keep.set(n.cluster.name + "\0" + n.label, n);
    this.nodes = [];
    for (const c of CLUSTER_DEFS) {
      if (c.kind === "trash") continue;
      for (const f of c.files) {
        const key = c.name + "\0" + f;
        const old = keep.get(key);
        if (old && old.cluster === c) { this.nodes.push(old); continue; }
        const a = Math.random() * Math.PI * 2;
        const b = Math.acos(2 * Math.random() - 1);
        const r = 60 + Math.random() * 35;
        const ox = r * Math.sin(b) * Math.cos(a);
        const oy = r * Math.cos(b);
        const oz = r * Math.sin(b) * Math.sin(a);
        this.nodes.push({
          label: f, cluster: c,
          pos: [c._topo3[0] + ox, c._topo3[1] + oy, c._topo3[2] + oz],
          vel: [0, 0, 0],
          x: 0, y: 0, z: 0, s: 1,   // filled by projection each frame
        });
      }
    }
  },

  physics(dt) {
    // 3D spring toward cluster center
    for (const n of this.nodes) {
      if (this.grab && this.grab.node === n) continue;
      const cp = n.cluster._topo3;
      const dx = cp[0] - n.pos[0];
      const dy = cp[1] - n.pos[1];
      const dz = cp[2] - n.pos[2];
      const d = Math.hypot(dx, dy, dz) || 0.01;
      const f = (d - 80) * 0.0010;
      n.vel[0] += (dx / d) * f * dt;
      n.vel[1] += (dy / d) * f * dt;
      n.vel[2] += (dz / d) * f * dt;
    }
    // 3D repulsion between nodes
    for (let i = 0; i < this.nodes.length; i++) {
      for (let j = i + 1; j < this.nodes.length; j++) {
        const a = this.nodes[i], b = this.nodes[j];
        const dx = b.pos[0] - a.pos[0];
        const dy = b.pos[1] - a.pos[1];
        const dz = b.pos[2] - a.pos[2];
        const d = Math.hypot(dx, dy, dz) || 0.01;
        if (d < 70) {
          const f = (70 - d) * 0.003;
          const fx = (dx / d) * f, fy = (dy / d) * f, fz = (dz / d) * f;
          if (!(this.grab && this.grab.node === a)) {
            a.vel[0] -= fx * dt; a.vel[1] -= fy * dt; a.vel[2] -= fz * dt;
          }
          if (!(this.grab && this.grab.node === b)) {
            b.vel[0] += fx * dt; b.vel[1] += fy * dt; b.vel[2] += fz * dt;
          }
        }
      }
    }
    // Apply velocities with damping
    for (const n of this.nodes) {
      if (this.grab && this.grab.node === n) continue;
      n.vel[0] *= 0.92; n.vel[1] *= 0.92; n.vel[2] *= 0.92;
      n.pos[0] += n.vel[0] * dt;
      n.pos[1] += n.vel[1] * dt;
      n.pos[2] += n.vel[2] * dt;
    }
    // Project everything to screen for hit-tests + render
    for (const c of CLUSTER_DEFS) {
      const p = this.project(c._topo3);
      c._x = p.x; c._y = p.y; c._z = p.z; c._scale = p.s;
    }
    for (const n of this.nodes) {
      const p = this.project(n.pos);
      n.x = p.x; n.y = p.y; n.z = p.z; n.s = p.s;
    }
  },

  updateCamera(hands, isP) {
    if (this.grab) {
      this.prevTwoDist = null; this.prevPalm = null; this.prevPalmHand = null;
      return;
    }
    const rh = hands.R, lh = hands.L;
    const bothPalm = rh && lh && isPalm(rh) && isPalm(lh);
    if (bothPalm) {
      const rp = lmToScreen(rh, 0), lp = lmToScreen(lh, 0);
      const d = Math.hypot(rp.x - lp.x, rp.y - lp.y);
      if (this.prevTwoDist && this.prevTwoDist > 30) {
        this.zoom = Math.max(0.3, Math.min(4.0, this.zoom * (d / this.prevTwoDist)));
      }
      this.prevTwoDist = d;
      this.prevPalm = null; this.prevPalmHand = null;
    } else {
      this.prevTwoDist = null;
      let panHand = null;
      for (const lab of ["R", "L"]) {
        if (hands[lab] && isPalm(hands[lab]) && !isP[lab]) { panHand = lab; break; }
      }
      if (panHand) {
        const palm = lmToScreen(hands[panHand], 0);
        if (this.prevPalmHand === panHand && this.prevPalm) {
          const dx = palm.x - this.prevPalm.x;
          const dy = palm.y - this.prevPalm.y;
          this.yaw  += dx * 0.008;
          this.pitch = Math.max(-1.3, Math.min(1.3, this.pitch + dy * 0.005));
        }
        this.prevPalm = palm; this.prevPalmHand = panHand;
      } else {
        this.prevPalm = null; this.prevPalmHand = null;
      }
    }
    for (const lab of ["R", "L"]) {
      const lms = hands[lab];
      const f = lms && isFist(lms);
      if (f) {
        if (!this.fistSince[lab]) this.fistSince[lab] = performance.now();
        else if (!this.fistFired[lab] &&
                 performance.now() - this.fistSince[lab] > 700) {
          this.resetView();
          this.fistFired[lab] = true;
        }
      } else {
        this.fistSince[lab] = 0;
        this.fistFired[lab] = false;
      }
    }
  },

  drillRows() {
    if (this.drillIndex == null) return [];
    const c = CLUSTER_DEFS[this.drillIndex];
    const mw = 700, mh = H - 220;
    const mx = W / 2 - mw / 2, my = 110;
    const rowH = 32, gap = 4, padTop = 90;
    const max = Math.max(1, Math.floor((mh - padTop - 20) / (rowH + gap)));
    const rects = [];
    for (let i = 0; i < c.files.length && i < max; i++) {
      const y1 = my + padTop + i * (rowH + gap);
      rects.push({ file: c.files[i], cluster: c,
                   x1: mx + 24, y1, x2: mx + mw - 24, y2: y1 + rowH });
    }
    return rects;
  },

  drillModalRect() {
    const mw = 700, mh = H - 220;
    return { x1: W / 2 - mw / 2, y1: 110, x2: W / 2 + mw / 2, y2: 110 + mh };
  },

  update(hands, dt) {
    this.layoutClusters(false);
    if (pendingTrash.active) { this.physics(dt); return; }

    // Iter 345: one-shot toast on first TOPO entry per session when
    // the camera was restored from localStorage (Iter 339) to a non-
    // default view. Independent flag from Orbit's so the two modes
    // announce their restored cameras separately.
    if (!this._camRestoredAnnounced) {
      const _offset = Math.abs(this.yaw) > 0.01
                   || Math.abs(this.pitch) > 0.01
                   || Math.abs(this.zoom - 1.0) > 0.01;
      if (_offset) {
        Toasts.push("TOPO camera restored (fist / R to reset)",
                    "#7cd6ff", 1800);
      }
      this._camRestoredAnnounced = true;
    }

    // Update pinch state for both hands (other modes do it inline; here we
    // also need it for drag persistence).
    const pinch = { L: Pinch.update("L", hands.L), R: Pinch.update("R", hands.R) };

    // Idle attractor mirror of Orbit's: yaw drifts when no hand for >3s.
    const anyHand = !!(hands.L || hands.R);
    if (anyHand) this._lastHandsT = performance.now();
    const idle = (performance.now() - this._lastHandsT) > this.IDLE_AFTER_MS;
    const target = idle ? 0.0025 : 0;
    this.idleSpinRate += (target - this.idleSpinRate) * 0.05;
    if (this.idleSpinRate > 1e-5) this.yaw += this.idleSpinRate;

    // -------------------- DRILL MODE --------------------
    if (this.drillIndex != null) {
      // Pinch on a row -> grab (close modal)
      let started = false;
      for (const lab of ["R", "L"]) {
        const lms = hands[lab];
        if (!lms || !pinch[lab]) continue;
        const pos = pinchPoint(lms);
        for (const row of this.drillRows()) {
          if (pos.x >= row.x1 && pos.x <= row.x2 && pos.y >= row.y1 && pos.y <= row.y2) {
            const filesToCarry = this.drillSelected.has(row.file)
              ? Array.from(this.drillSelected) : [row.file];
            // Create temporary visual node(s) at the pinch position
            for (const f of filesToCarry) {
              this.nodes.push({
                label: f, cluster: row.cluster, x: pos.x, y: pos.y, vx: 0, vy: 0,
                _carried: true,
              });
            }
            // Mark just the first as grabbed for visual feedback
            const node = this.nodes[this.nodes.length - 1];
            this.grab = { node, byHand: lab, files: filesToCarry, fromCluster: row.cluster };
            this.drillIndex = null;
            this.drillSelected.clear();
            this.rowDwellPt = null;
            started = true;
            break;
          }
        }
        if (started) break;
      }
      if (!started) {
        // Point + dwell on a row to toggle selection
        let pt = null;
        for (const lab of ["R", "L"]) {
          const lms = hands[lab];
          if (lms && isPoint(lms) && !pinch[lab]) { pt = lmToScreen(lms, 8); break; }
        }
        let id = null;
        if (pt) {
          for (const row of this.drillRows()) {
            if (pt.x >= row.x1 && pt.x <= row.x2 && pt.y >= row.y1 && pt.y <= row.y2) {
              id = "row:" + row.file; break;
            }
          }
        }
        const { prog, fired } = this.rowDwell.update(pt, id);
        this.rowDwellPt = pt; this.rowDwellProg = id ? prog : 0;
        if (fired && id) {
          const f = id.slice(4);
          if (this.drillSelected.has(f)) this.drillSelected.delete(f);
          else this.drillSelected.add(f);
        }
        // Open palm closes drill
        for (const lab of ["L", "R"]) {
          const lms = hands[lab];
          if (lms && isPalm(lms)) {
            this.drillIndex = null; this.drillSelected.clear();
            break;
          }
        }
      }
      this.physics(dt);
      return;
    }

    // -------------------- NORMAL MODE --------------------
    // Pinch + drag a file node
    for (const lab of ["R", "L"]) {
      const lms = hands[lab];
      const isP = pinch[lab];
      if (!lms) {
        if (this.grab && this.grab.byHand === lab) {
          // Hand lost while dragging -> cancel
          if (this.grab.node._carried) this.nodes = this.nodes.filter(n => n !== this.grab.node);
          this.grab = null;
        }
        continue;
      }
      const pos = pinchPoint(lms);
      if (isP && !this.grab) {
        // Find nearest node
        let best = null, bestD = 60;
        for (const n of this.nodes) {
          const d = Math.hypot(n.x - pos.x, n.y - pos.y);
          if (d < bestD) { bestD = d; best = n; }
        }
        if (best) this.grab = { node: best, byHand: lab,
                                files: [best.label], fromCluster: best.cluster,
                                dragZ2: best.z };  // freeze depth during drag
      } else if (isP && this.grab && this.grab.byHand === lab) {
        // Drag in the screen-plane at the node's original depth, then back-
        // project to 3D so physics resumes from a sensible place on release.
        const z2 = this.grab.dragZ2;
        const cy = Math.cos(this.yaw),   sy_ = Math.sin(this.yaw);
        const cp = Math.cos(this.pitch), sp_ = Math.sin(this.pitch);
        const D = this.focal * 1.8;
        const s = this.focal / Math.max(60, z2 + D) * this.zoom;
        const x1 = (pos.x - W / 2) / s;
        const y2 = (pos.y - H / 2) / s;
        const y = y2 * cp + z2 * sp_;
        const z1 = -y2 * sp_ + z2 * cp;
        const x = x1 * cy - z1 * sy_;
        const z = x1 * sy_ + z1 * cy;
        this.grab.node.pos[0] = x; this.grab.node.pos[1] = y; this.grab.node.pos[2] = z;
        const ndx = pos.x - this.grab.node.x;
        const ndy = pos.y - this.grab.node.y;
        this.grab._vx = (this.grab._vx || 0) * 0.7 + ndx * 0.3;
        this.grab._vy = (this.grab._vy || 0) * 0.7 + ndy * 0.3;
        this.grab.node.x = pos.x; this.grab.node.y = pos.y;
      } else if (!isP && this.grab && this.grab.byHand === lab) {
        // Drop: find nearest cluster
        let best = null, bestD = Infinity;
        for (const c of CLUSTER_DEFS) {
          const d = Math.hypot(c._x - this.grab.node.x, c._y - this.grab.node.y);
          if (d < bestD) { bestD = d; best = c; }
        }
        if (best && best !== this.grab.fromCluster) {
          if (best.kind === "trash") {
            armTrash(this.grab.files,
                     { from: this.grab.fromCluster, to: best },
                     lab === "L" ? "R" : "L");
            // Roll back visual: remove from current cluster only on confirm
            this.nodes = this.nodes.filter(n => n !== this.grab.node ||
                                                !this.grab.node._carried);
          } else {
            const from = this.grab.fromCluster;
            const files = this.grab.files.slice();
            for (const f of files) {
              from.files = from.files.filter(x => x !== f);
              if (!best.files.includes(f)) best.files.push(f);
              _metaTransferOnMove(from, best, f);
            }
            this.rebuildNodes();
            const dir = (this.grab._vx != null)
              ? { x: this.grab._vx, y: this.grab._vy } : null;
            Particles.burst(this.grab.node.x, this.grab.node.y, best.color,
                            16 + 6 * files.length, dir);
            Shockwave.push(this.grab.node.x, this.grab.node.y, best.color,
                           { r1: 80 + 8 * files.length });
            Shockwave.push(best._x, best._y, best.color,
                           { r1: 64, life: 480, width: 2 });
            SFX.drop(files.length);
            Flights.push({
              file: files.length > 1 ? files.length + " files" : files[0],
              color: best.color,
              x: this.grab.node.x, y: this.grab.node.y,
              tx: best._x, ty: best._y,
            });
            flashCluster(best);
            Toasts.push((files.length > 1 ? files.length + " files" : files[0]) +
                        "  ->  " + best.name, best.color);
            ActivityLog.push(from.name, best.name, files, "move");
            UndoStack.push(from, best, files, "move");
            Pulses.push(from, best);
            Stats.bump("move", files.length);
            DeltaBadges.push(from, -files.length);
            DeltaBadges.push(best, +files.length);
            if (WS.handle) enqueueOp("move", async () => {
              for (const f of files) await realMove(from.name, best.name, f);
            });
            else Toasts.push("(visual only - press O)", "#888", 2200);
          }
        } else {
          // Cancel: drop carried temp node
          if (this.grab.node._carried)
            this.nodes = this.nodes.filter(n => n !== this.grab.node);
        }
        this.grab = null;
      }
    }

    // Hover dwell to drill in
    let pt = null;
    for (const lab of ["R", "L"]) {
      const lms = hands[lab];
      if (lms && isPoint(lms) && !pinch[lab]) { pt = lmToScreen(lms, 8); break; }
    }
    // Cluster hover nameplate reads this each frame.
    this._hoverHands = pt;
    let id = null;
    let hoverIdx = -1;
    if (pt && !this.grab) {
      for (let i = 0; i < CLUSTER_DEFS.length; i++) {
        const c = CLUSTER_DEFS[i];
        if (c.kind === "trash") continue;
        const d = Math.hypot(c._x - pt.x, c._y - pt.y);
        if (d < 30) { id = "cluster:" + i; hoverIdx = i; break; }
      }
    }
    this._hoverIdx = hoverIdx;
    const { prog, fired } = this.drillDwell.update(pt, id);
    this.rowDwellProg = id ? prog : 0;
    this.rowDwellPt = pt;
    if (fired && id) this.drillIndex = parseInt(id.split(":")[1]);

    // 3D camera: palm pan / both-palm zoom / fist 0.7s reset.
    this.updateCamera(hands, pinch);

    this.physics(dt);

    // Iter 339: persist camera yaw/pitch/zoom to localStorage so the
    // next TOPO session restores the user's last view. Same throttle
    // policy as Orbit (idle excluded, 3s, meaningful-delta gate). Keys
    // are independent of Orbit's so each 3D mode remembers its own.
    if (!idle) {
      const ls = this._camLastSaved || { y: 0, p: 0, z: 1 };
      if (Math.abs(this.yaw - ls.y) > 0.009
          || Math.abs(this.pitch - ls.p) > 0.009
          || Math.abs(this.zoom - ls.z) > 0.02) {
        const t = performance.now();
        if (t - (this._camLastSaveT || 0) > 3000) {
          Prefs.set("topoYaw", this.yaw.toFixed(4));
          Prefs.set("topoPitch", this.pitch.toFixed(4));
          Prefs.set("topoZoom", this.zoom.toFixed(4));
          this._camLastSaved = { y: this.yaw, p: this.pitch, z: this.zoom };
          this._camLastSaveT = t;
        }
      }
    }
  },

  render() {
    this._tickResetAnim();
    // Holographic grid floor first so nodes / clusters sit on top of it.
    if (showFloor) drawHoloFloor((p) => this.project(p), { color: "rgba(160, 220, 255," });
    // Faint cluster-to-cluster connection lines (mid-layer).
    Pulses.renderConnections((p) => this.project(p), (c) => c._topo3);
    // Cluster spokes
    ctx.strokeStyle = "rgba(255,255,255,0.10)";
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    for (const n of this.nodes) {
      ctx.moveTo(n.x, n.y);
      ctx.lineTo(n.cluster._x, n.cluster._y);
    }
    ctx.stroke();
    // Clusters
    ctx.textAlign = "center";
    for (const c of CLUSTER_DEFS) {
      ctx.fillStyle = c.color + "22";
      ctx.beginPath(); ctx.arc(c._x, c._y, 14, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = c.color + "AA";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(c._x, c._y, 14, 0, Math.PI * 2); ctx.stroke();
      // Iter 257: flashCluster glow ring (parity w/ Orbit). Picked up
      // by BEAM-in arrivals, dispatch landings, and any other code
      // that calls flashCluster(c). Renders an expanding amber-fading
      // ring around the cluster marker so events read in TOPO too.
      const _ff = flashFrac(c);
      if (_ff > 0) {
        ctx.save();
        ctx.strokeStyle = c.color;
        ctx.shadowColor = c.color;
        ctx.shadowBlur = 16 * _ff + 6;
        ctx.lineWidth = 2;
        ctx.globalAlpha = 0.4 + 0.6 * _ff;
        const grow = 6 + 14 * (1 - _ff);
        ctx.beginPath();
        ctx.arc(c._x, c._y, 14 + grow, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
      if (c.kind === "trash") {
        ctx.strokeStyle = c.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(c._x - 7, c._y - 7); ctx.lineTo(c._x + 7, c._y + 7);
        ctx.moveTo(c._x + 7, c._y - 7); ctx.lineTo(c._x - 7, c._y + 7);
        ctx.stroke();
      }
      ctx.fillStyle = c.color;
      ctx.font = "600 13px 'JetBrains Mono', monospace";
      ctx.fillText(c.name, c._x, c._y - 24);
      ctx.fillStyle = "#888";
      ctx.font = "10px 'JetBrains Mono', monospace";
      const sub = c.kind === "trash" ? "drop to delete" : clusterCountSubtitle(c);
      // Iter 276: count bounce on Topo cluster subtitle.
      if (c.kind !== "trash") {
        const _bs = clusterBounceScale(c);
        if (_bs !== 1.0) {
          ctx.save();
          ctx.translate(c._x, c._y + 32);
          ctx.scale(_bs, _bs);
          ctx.fillText(sub, 0, 0);
          ctx.restore();
        } else {
          ctx.fillText(sub, c._x, c._y + 32);
        }
      } else {
        ctx.fillText(sub, c._x, c._y + 32);
      }
    }
    ctx.textAlign = "left";
    // File nodes
    ctx.font = "10px 'JetBrains Mono', monospace";
    for (const n of this.nodes) {
      const grabbed = this.grab && this.grab.node === n;
      ctx.fillStyle = n.cluster.color;
      ctx.beginPath(); ctx.arc(n.x, n.y, grabbed ? 6 : 3, 0, Math.PI * 2); ctx.fill();
      if (grabbed) {
        ctx.strokeStyle = "rgba(255,255,255,0.7)";
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(n.x, n.y, 12, 0, Math.PI * 2); ctx.stroke();
      }
      ctx.fillStyle = grabbed ? "#fff" : "rgba(220,220,220,0.85)";
      ctx.fillText(n.label, n.x + 9, n.y + 4);
    }
    // Ghost ping on every valid cluster + aim beam to the nearest one.
    if (this.grab && this.grab.node) {
      const fromC = this.grab.fromCluster || this.grab.node.cluster;
      const sx = this.grab.node.x, sy = this.grab.node.y;
      const cursor = { x: sx, y: sy };
      for (const c of CLUSTER_DEFS) {
        if (c === fromC) continue;
        drawTargetPing(c._x, c._y, c.color);
        drawProximityHalo(c._x, c._y, cursor, c.color);
      }
      let best = null, bestD = Infinity;
      for (const c of CLUSTER_DEFS) {
        if (c === fromC) continue;
        const d = Math.hypot(c._x - sx, c._y - sy);
        if (d < bestD) { bestD = d; best = c; }
      }
      if (best) {
        const a = Math.max(0.25, Math.min(1, 1 - (bestD - 80) / 400));
        drawAim({ x: sx, y: sy }, { x: best._x, y: best._y }, best.color, a);
      }
    }

    // Pulses travelling along cluster connection lines.
    Pulses.renderPulses((p) => this.project(p), (c) => c._topo3);

    // Cluster hover nameplate. Topo's hit-test already wrote _hoverIdx.
    if (!this.grab && this._hoverIdx != null && this._hoverIdx >= 0) {
      const c = CLUSTER_DEFS[this._hoverIdx];
      if (c && c.kind !== "trash") {
        drawClusterTooltip(c._x, c._y, c);
      }
    }

    // Carried multi indicator: fanned-out card stack trailing the dragged node
    if (this.grab && this.grab.files && this.grab.files.length > 1) {
      const c = this.grab.fromCluster || this.grab.node.cluster;
      const col = (c && c.color) || "#7cd6ff";
      drawCarryStack(this.grab.node.x, this.grab.node.y,
                     this.grab.files.length, col,
                     { w: 70, h: 18, offsetY: 16 });
      ctx.fillStyle = "#fff";
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.fillText(`+ ${this.grab.files.length - 1} more`,
                   this.grab.node.x + 9, this.grab.node.y + 18);
    }
    // Drill-in dwell ring on fingertip
    if (this.drillIndex == null && this.rowDwellPt && this.rowDwellProg > 0.01) {
      const p = this.rowDwellPt;
      ctx.strokeStyle = "#a0ff7c";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 18, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * this.rowDwellProg);
      ctx.stroke();
    }

    // Iter 340: bottom-center status line + reset hint (parity w/
    // Orbit). Shows the current yaw/pitch/zoom so the user can see
    // their camera state in TOPO too; when offset from default,
    // appends a faint hint that fist/R resets it — which makes the
    // restored view from Iter 339 discoverable.
    ctx.fillStyle = "#666";
    ctx.font = "10px 'JetBrains Mono', monospace";
    const _topStatus = `yaw ${(this.yaw * 180 / Math.PI | 0)}°  pitch ${(this.pitch * 180 / Math.PI | 0)}°  zoom ${this.zoom.toFixed(2)}x`;
    const _topX = W / 2 - 140;
    ctx.fillText(_topStatus, _topX, H - 60);
    const _topOffset = Math.abs(this.yaw) > 0.01
                    || Math.abs(this.pitch) > 0.01
                    || Math.abs(this.zoom - 1.0) > 0.01;
    if (_topOffset) {
      const _topW = ctx.measureText(_topStatus).width;
      ctx.fillStyle = "#ffd07c";
      ctx.fillText("(fist / R to reset)", _topX + _topW + 16, H - 60);
    }

    // Drill modal
    if (this.drillIndex != null) this._renderDrill();
  },

  _renderDrill() {
    const c = CLUSTER_DEFS[this.drillIndex];
    const m = this.drillModalRect();
    // Dim background
    ctx.fillStyle = "rgba(0,0,0,0.70)";
    ctx.fillRect(0, 80, W, H - 100);
    // Modal
    ctx.fillStyle = "rgba(8,10,16,0.95)";
    ctx.fillRect(m.x1, m.y1, m.x2 - m.x1, m.y2 - m.y1);
    ctx.strokeStyle = c.color;
    ctx.lineWidth = 1;
    ctx.strokeRect(m.x1, m.y1, m.x2 - m.x1, m.y2 - m.y1);
    // Header
    ctx.fillStyle = c.color;
    ctx.font = "600 20px 'JetBrains Mono', monospace";
    ctx.fillText(c.name, m.x1 + 24, m.y1 + 42);
    // Iter 360: cluster_count_subtitle under the name (parity w/
    // Orbit's drill header above and cv2 359). Same zone aggregates
    // that the user sees in the FILES + TOPO cluster zones.
    ctx.fillStyle = "#aaa";
    ctx.font = "10px 'JetBrains Mono', monospace";
    // Iter 408: extension breakdown appended inline (parity w/ Orbit
    // drill above).
    try {
      let _sub = clusterCountSubtitle(c);
      if (c.files && c.files.length) {
        const _ec = new Map();
        for (const _f of c.files) {
          const _i = _f.lastIndexOf(".");
          const _ext = (_i > 0 ? _f.slice(_i).toLowerCase() : "(none)");
          _ec.set(_ext, (_ec.get(_ext) || 0) + 1);
        }
        const _sorted = [..._ec.entries()].sort((a, b) => b[1] - a[1]);
        const _top = _sorted.slice(0, 3)
          .map(([e, n]) => e + " ×" + n);
        let _es = _top.join(", ");
        if (_sorted.length > 3) {
          _es += "  + " + (_sorted.length - 3) + " more";
        }
        if (_es) _sub = _sub + "   ·   " + _es;
      }
      ctx.fillText(_sub, m.x1 + 24, m.y1 + 60);
    } catch (_) { /* never block drill header */ }
    ctx.fillStyle = "#888";
    ctx.font = "11px 'JetBrains Mono', monospace";
    // Iter 370: surface V = peek (Iter 357 added inside-drill V key).
    // Iter 433: byte total for the selected branch (parity w/ Orbit
    // drill above and cv2 433).
    let _selBsfxT = "";
    if (this.drillSelected.size > 0) {
      let _sb = 0, _sbOK = true;
      for (const _f of this.drillSelected) {
        const _m = _META.get(c.name + "/" + _f);
        if (_m && _m.size != null) _sb += _m.size;
        else { _sbOK = false; break; }
      }
      if (_sbOK && _sb > 0) _selBsfxT = ", " + formatSize(_sb);
    }
    const hint = this.drillSelected.size
      ? `${this.drillSelected.size} selected${_selBsfxT}   ·   pinch to drag   ·   V = peek   ·   palm to close`
      : `point + dwell to select   ·   pinch a row to drag   ·   V = peek   ·   palm to close`;
    ctx.fillText(hint, m.x1 + 24, m.y1 + 78);
    // Iter 385: empty-folder placeholder + user-cluster delete hint
    // (parity w/ Orbit's drill modal above and cv2).
    if (!c.files || !c.files.length) {
      ctx.save();
      ctx.fillStyle = "#888";
      ctx.font = "14px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      const _midX = (m.x1 + m.x2) / 2;
      const _midY = (m.y1 + m.y2) / 2;
      ctx.fillText("(empty folder)", _midX, _midY);
      if (c._customRect) {
        ctx.fillStyle = "#7cd6ff";
        ctx.font = "11px 'JetBrains Mono', monospace";
        ctx.fillText("press '-' to delete this cluster",
                     _midX, _midY + 24);
      }
      ctx.restore();
    }
    // Rows
    for (const row of this.drillRows()) {
      const sel = this.drillSelected.has(row.file);
      ctx.fillStyle = sel ? "rgba(124,214,255,0.18)" : "rgba(255,255,255,0.04)";
      ctx.fillRect(row.x1, row.y1, row.x2 - row.x1, row.y2 - row.y1);
      if (sel) {
        ctx.strokeStyle = "#7cd6ff";
        ctx.lineWidth = 1;
        ctx.strokeRect(row.x1, row.y1, row.x2 - row.x1, row.y2 - row.y1);
      }
      // Checkbox
      const bx = row.x1 + 14, by = row.y1 + 10;
      ctx.fillStyle = sel ? "#7cd6ff" : "#444";
      ctx.fillRect(bx, by, 12, 12);
      if (sel) {
        ctx.strokeStyle = "#000";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(bx + 2, by + 6); ctx.lineTo(bx + 5, by + 9); ctx.lineTo(bx + 10, by + 3);
        ctx.stroke();
      }
      // File type dot
      ctx.fillStyle = c.color;
      ctx.fillRect(row.x1 + 36, row.y1 + 12, 8, 8);
      // Name
      ctx.fillStyle = "#ddd";
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.fillText(row.file, row.x1 + 52, row.y1 + 21);
      const meta = _META.get(row.cluster.name + "/" + row.file);
      if (meta) {
        ctx.fillStyle = "#777";
        ctx.font = "10px 'JetBrains Mono', monospace";
        ctx.textAlign = "right";
        const sizeText = formatSize(meta.size) +
                       (meta.mtime ? "   " + formatTimeAgo(meta.mtime) : "");
        ctx.fillText(sizeText, row.x2 - 12, row.y1 + 21);
        // Iter 355: dup ≡ + verified ✓ glyphs (same treatment as
        // Orbit's drill rows above so the two 3D modes read the
        // same way when drilled into a cluster).
        const sizeW = ctx.measureText(sizeText).width;
        let glyphX = row.x2 - 16 - sizeW - 4;
        ctx.font = "600 13px 'JetBrains Mono', monospace";
        if (meta.sha && _dupShaSetLazy().has(meta.sha)) {
          ctx.fillStyle = "#7cd6ff";
          ctx.fillText("≡", glyphX, row.y1 + 21);
          glyphX -= 16;
        }
        if (meta.verified) {
          ctx.fillStyle = "#a0ff7c";
          ctx.fillText("✓", glyphX, row.y1 + 21);
        }
        ctx.textAlign = "left";
      }
    }
    // Dwell ring on fingertip
    if (this.rowDwellPt && this.rowDwellProg > 0.01) {
      const p = this.rowDwellPt;
      ctx.strokeStyle = "#7cd6ff";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 18, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * this.rowDwellProg);
      ctx.stroke();
    }
  },
};

// ============================================================ PAINT mode
const Paint = {
  strokes: [[]],
  cursor: null,
  cursorW: 4,             // last-known brush width (drives cursor preview ring)
  COLORS: ["#7cd6ff", "#a0ff7c", "#ffd07c", "#ff7c8a", "#ff7cd6", "#ffffff"],
  // Iter 116: persisted across reloads, clamped against COLORS.length so a
  // stale index from an older palette can never crash.
  colorIdx: (() => {
    const raw = parseInt(Prefs.get("paintColorIdx", "0"), 10);
    return Number.isFinite(raw) && raw >= 0 && raw < 6 ? raw : 0;
  })(),
  lastIsFist: false,
  // Iter 255: ghosts of recently-undone strokes. Each undo pushes the
  // popped stroke here with a startMs; render fades them out over
  // GHOST_LIFE_MS so the user sees WHAT just got undone instead of
  // a silent disappearance. Cleared as entries age past the window.
  undoGhosts: [],
  GHOST_LIFE_MS: 420,
  _pushGhost(stroke) {
    if (!stroke || stroke.length < 2) return;
    this.undoGhosts.push({ stroke, startMs: performance.now() });
  },

  // Iter 246: trace a stroke as a mid-point quadratic curve instead of
  // straight lineTo segments between every sample. Each interior sample
  // becomes a control point, with the curve passing through the midpoint
  // between consecutive samples — the classic "smooth handwriting"
  // technique. Endpoints stay anchored to the first/last sample so
  // strokes don't drift away from where the user actually pointed.
  _tracePath(ictx, s) {
    if (s.length < 2) return;
    ictx.beginPath();
    ictx.moveTo(s[0].x, s[0].y);
    if (s.length === 2) {
      ictx.lineTo(s[1].x, s[1].y);
      return;
    }
    for (let i = 1; i < s.length - 1; i++) {
      const mx = (s[i].x + s[i + 1].x) * 0.5;
      const my = (s[i].y + s[i + 1].y) * 0.5;
      ictx.quadraticCurveTo(s[i].x, s[i].y, mx, my);
    }
    ictx.lineTo(s[s.length - 1].x, s[s.length - 1].y);
  },

  update(hands) {
    // Iter 387: one-shot toast on first PaintMode entry per session
    // when strokes were restored from localStorage (Iter 324). Makes
    // the paint-persistence feature discoverable without needing a
    // draw to verify. Parity w/ cv2 386. Counts the strokes that
    // came back (not the trailing empty slot _paintRestore appends).
    if (!this._restoredAnnounced) {
      const _rn = this._restoredCount || 0;
      if (_rn > 0) {
        Toasts.push("restored " + _rn + " paint stroke"
                    + (_rn === 1 ? "" : "s"),
                    "#a0ff7c", 1800);
      }
      this._restoredAnnounced = true;
    }
    Pinch.update("L", hands.L); Pinch.update("R", hands.R);
    // Pick whichever hand is active (right priority)
    let lms = hands.R || hands.L;
    this.cursor = null;
    if (!lms) return;
    const tip = lmToScreen(lms, 8);
    this.cursor = tip;
    const f = fingerStates(lms);
    const onlyIndex = f[1] && !f[2] && !f[3] && !f[4];
    const twoFingers = f[1] && f[2] && !f[3] && !f[4];
    const palm = isPalm(lms);
    const fist = isFist(lms);

    // Brush width from pinch ratio. Wider open = thicker, near-pinch = thin.
    // r in [0.45, 1.4]; map to width in [2, 10].
    const r = pinchRatio(lms);
    const wt = Math.max(0, Math.min(1, (r - 0.45) / 0.95));
    this.cursorW = 2 + 8 * wt;
    // Iter 251: brush opacity from pinch ratio. Compounds with width
    // so a fully-open hand draws a bold opaque ribbon; tight pinch
    // produces a faint hairline. Alpha is captured at stroke start
    // (matches how width is captured) so a single stroke reads as a
    // single ribbon — the user gets a NEW pinch ratio for each new
    // stroke, not a midline alpha shift inside one.
    this.cursorA = 0.35 + 0.65 * wt;

    // Color picker: tip in top palette area
    const PALETTE_Y = 80, SIZE = 28, GAP = 6;
    const PALETTE_X0 = W / 2 - (this.COLORS.length * (SIZE + GAP) - GAP) / 2;
    for (let i = 0; i < this.COLORS.length; i++) {
      const x = PALETTE_X0 + i * (SIZE + GAP);
      if (tip.x >= x && tip.x <= x + SIZE && tip.y >= PALETTE_Y && tip.y <= PALETTE_Y + SIZE) {
        if (this.colorIdx !== i) {
          SFX.click();
          this.colorIdx = i;
          Prefs.set("paintColorIdx", i);
        }
      }
    }

    if (palm) {
      // Iter 253: AUTO-SAVE BEFORE CLEAR. Palm wipes the canvas; if
      // there's anything worth saving, drop a PNG into source first so
      // the gesture isn't unrecoverably destructive. The user can
      // re-import via the saved paint_<ts>.png if they wanted to keep
      // it. Only fires on the rising edge of palm (when strokes still
      // exist) — subsequent palm frames see empty strokes and skip.
      if (this.strokes.length > 1 || this.strokes[0].length) {
        SFX.click();
        try { _savePaintLayerToSource("auto-saved"); }
        catch (_) { /* save best-effort; never block the clear */ }
      }
      this.strokes = [[]]; return;
    }
    if (fist) {
      if (!this.lastIsFist && this.strokes.length > 1) {
        // Iter 255: capture the about-to-be-popped stroke as a ghost
        // so it fades out instead of vanishing instantly. Same pop
        // semantics as before (drop the trailing slot, push a fresh
        // empty to receive future dots); _pushGhost no-ops on empty
        // or single-point pops.
        const popped = this.strokes.pop();
        this.strokes.push([]);
        this._pushGhost(popped);
        // Iter 374: count paint-stroke undos in the UN stats cell
        // (parity w/ cv2 373). Was previously invisible — a paint-
        // only session read as zero undo activity.
        Stats.bump("undo");
        SFX.click();
      }
      this.lastIsFist = true; return;
    }
    this.lastIsFist = false;
    if (onlyIndex) {
      const cur = this.strokes[this.strokes.length - 1];
      // Iter 349: bump PT stats cell on the rising edge of a new
      // stroke (cur was empty, this dot starts it). Parity w/ cv2.
      if (cur.length === 0) Stats.bump("paint");
      cur.push({ x: tip.x, y: tip.y, c: this.COLORS[this.colorIdx],
                 w: this.cursorW, a: this.cursorA });
      // Iter 261: subtle particle trail along the brush tip while
      // drawing — parity w/ cv2 PaintMode.update which already emits
      // self.parts.trail(p, color, n=1). Gives the cursor a fading
      // comet that reads as ink flow, matching the Minority Report
      // sketch aesthetic the project's chasing.
      Particles.trail(tip.x, tip.y, this.COLORS[this.colorIdx]);
    } else if (twoFingers) {
      // pause -> start new stroke segment
      if (this.strokes[this.strokes.length - 1].length) this.strokes.push([]);
    }
  },

  render() {
    // Palette
    const SIZE = 28, GAP = 6;
    const PALETTE_X0 = W / 2 - (this.COLORS.length * (SIZE + GAP) - GAP) / 2;
    const PALETTE_Y = 80;
    for (let i = 0; i < this.COLORS.length; i++) {
      const x = PALETTE_X0 + i * (SIZE + GAP);
      // Soft halo behind selected swatch
      if (i === this.colorIdx) {
        ctx.save();
        ctx.shadowColor = this.COLORS[i];
        ctx.shadowBlur = 16;
        ctx.fillStyle = this.COLORS[i];
        ctx.fillRect(x, PALETTE_Y, SIZE, SIZE);
        ctx.restore();
        ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
        ctx.strokeRect(x - 1, PALETTE_Y - 1, SIZE + 2, SIZE + 2);
      } else {
        ctx.fillStyle = this.COLORS[i];
        ctx.fillRect(x, PALETTE_Y, SIZE, SIZE);
      }
    }
    // Glow halo pass first (low alpha, wider stroke) so the foreground line
    // reads sharp on top.
    // Iter 251: per-stroke alpha modulates both the glow halo and the
    // foreground line so a faint pinch produces a faint ribbon end-
    // to-end. Default to 1 for legacy strokes that predate the field.
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    for (const s of this.strokes) {
      if (s.length < 2) continue;
      const sa = (s[0].a != null) ? s[0].a : 1;
      ctx.strokeStyle = s[0].c;
      ctx.globalAlpha = 0.35 * sa;
      ctx.lineWidth = (s[0].w || 4) + 6;
      this._tracePath(ctx, s);
      ctx.stroke();
    }
    ctx.restore();
    // Foreground stroke
    ctx.save();
    for (const s of this.strokes) {
      if (s.length < 2) continue;
      const sa = (s[0].a != null) ? s[0].a : 1;
      ctx.strokeStyle = s[0].c;
      ctx.globalAlpha = sa;
      ctx.lineWidth = s[0].w || 4;
      this._tracePath(ctx, s);
      ctx.stroke();
    }
    ctx.restore();
    // Iter 255: fade-out ghosts of recently-undone strokes. Drawn AFTER
    // the live strokes so they overlay correctly during the fade; aged
    // entries are culled in-place. Uses the same trace path + alpha
    // pipeline as live strokes so the ghost matches what was there.
    if (this.undoGhosts.length) {
      const now = performance.now();
      const surviving = [];
      ctx.save();
      ctx.lineCap = "round"; ctx.lineJoin = "round";
      for (const g of this.undoGhosts) {
        const age = now - g.startMs;
        if (age >= this.GHOST_LIFE_MS) continue;
        const t = age / this.GHOST_LIFE_MS;
        const fade = 1 - t;
        const s = g.stroke;
        if (!s || s.length < 2) continue;
        const sa = (s[0].a != null) ? s[0].a : 1;
        ctx.strokeStyle = s[0].c;
        ctx.lineWidth = (s[0].w || 4) + 6 * t;   // slightly fattens as it dissolves
        ctx.globalAlpha = sa * fade * 0.85;
        this._tracePath(ctx, s);
        ctx.stroke();
        surviving.push(g);
      }
      ctx.restore();
      this.undoGhosts = surviving;
    }
    // Cursor preview: filled disc + outer ring sized to current width
    if (this.cursor) {
      const col = this.COLORS[this.colorIdx];
      // Inner filled dot (brush color, low alpha)
      ctx.globalAlpha = 0.55;
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(this.cursor.x, this.cursor.y, this.cursorW / 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;
      // Outer ring shows where the brush will land
      ctx.strokeStyle = col;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(this.cursor.x, this.cursor.y, this.cursorW + 4, 0, Math.PI * 2);
      ctx.stroke();
    }
    // Mode legend (left). Compact, monospace, matches the rest of the HUD.
    // Iter 378: panel grew 18px to fit the new "K save" row (parity
    // w/ cv2 377). Brush readout shifted down with the panel.
    ctx.fillStyle = "rgba(0,0,0,0.55)";
    fillRound(20, 130, 240, 140, 8);
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    strokeRound(20.5, 130.5, 239, 139, 8);
    ctx.fillStyle = "#888";
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.fillText("PAINT",          32, 150);
    ctx.fillStyle = "#dcdcdc";
    ctx.fillText("index           draw",      32, 172);
    ctx.fillText("two fingers     new stroke", 32, 190);
    ctx.fillText("fist / Z        undo",      32, 208);
    ctx.fillText("palm / Shift+Z  clear all", 32, 226);
    // Iter 378: surface K (global screenshot key) in the PaintMode
    // legend — in PAINT it saves the bare paint canvas as a PNG in
    // source, previously findable only in the global Help overlay.
    ctx.fillText("K               save as PNG", 32, 244);
    // Iter 369: live "brush Xpx" readout in the current paint color
    // so the user sees WHERE in the 2-10px range their pinch sits
    // without having to draw a test stroke. Parity w/ cv2 368.
    ctx.fillStyle = "#666";
    ctx.fillText("brush", 32, 262);
    ctx.fillStyle = this.COLORS[this.colorIdx] || "#dcdcdc";
    ctx.fillText(Math.round(this.cursorW) + "px", 78, 262);
    ctx.fillStyle = "#666";
    ctx.fillText("(pinch = thinner)", 120, 262);
  },
};

// ============================================================ tabs draw
// Iter 194: small count that goes in each tab's bottom-right corner.
// FILES shows source size (immediate inbox); ORBIT and TOPO show total
// non-trash files in the workspace; PAINT shows the brushstroke count.
function _modeCount(idx) {
  try {
    if (idx === 0) {
      const src = CLUSTER_DEFS.find(c => c.name === "source");
      return src ? src.files.length : 0;
    }
    if (idx === 1 || idx === 2) {
      let n = 0;
      for (const c of CLUSTER_DEFS) {
        if (c.kind !== "trash" && c.files) n += c.files.length;
      }
      return n;
    }
    // Iter 481: only count actual committed strokes (>=2 samples), not
    // the trailing empty in-progress buffer that Paint.strokes always
    // carries. Was over-counting by 1 — a fresh PAINT mode entry with
    // zero strokes still read "1" in the tab badge.
    if (idx === 3) {
      return Paint.strokes.reduce(
        (a, s) => a + (s && s.length >= 2 ? 1 : 0), 0);
    }
  } catch (e) {
    return null;
  }
  return null;
}

function drawTabs() {
  // Bar background
  ctx.fillStyle = "rgba(0,0,0,0.55)";
  ctx.fillRect(0, 0, W, 80);
  ctx.strokeStyle = "rgba(255,255,255,0.08)";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, 80); ctx.lineTo(W, 80); ctx.stroke();
  // Tabs
  ctx.textAlign = "center";
  const rects = tabRects();
  // Sliding tab indicator (Iter 100): a glowing cyan bar that eases from
  // the old tab's x-range to the new one. Renders before tab fills so the
  // accent rect on the destination tab covers it cleanly at slide end.
  if (rects.length && TabSlide.fromIdx >= 0 && TabSlide.fromIdx < rects.length) {
    const elapsed = TabSlide.t0 < 0 ? TabSlide.dur : performance.now() - TabSlide.t0;
    const raw = Math.max(0, Math.min(1, elapsed / TabSlide.dur));
    const e = 1 - Math.pow(1 - raw, 3);   // easeOutCubic
    const a = rects[TabSlide.fromIdx];
    const b = rects[TabSlide.toIdx] || a;
    const sx1 = a.x1 + (b.x1 - a.x1) * e;
    const sx2 = a.x2 + (b.x2 - a.x2) * e;
    const sy = a.y2;
    // Solid 3px bar
    ctx.fillStyle = "rgba(124, 214, 255, 0.85)";
    ctx.fillRect(sx1, sy - 3, sx2 - sx1, 3);
    // Soft glow halo
    ctx.save();
    ctx.shadowColor = "rgba(124, 214, 255, 0.85)";
    ctx.shadowBlur = 12;
    ctx.fillStyle = "rgba(124, 214, 255, 0.55)";
    ctx.fillRect(sx1, sy - 3, sx2 - sx1, 3);
    ctx.restore();
  }
  for (let i = 0; i < rects.length; i++) {
    const r = rects[i];
    const sel = (i === modeIdx);
    ctx.fillStyle = sel ? "#7cd6ff" : "rgba(255,255,255,0.04)";
    ctx.fillRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1);
    ctx.strokeStyle = sel ? "#7cd6ff" : "rgba(255,255,255,0.20)";
    ctx.lineWidth = 1;
    ctx.strokeRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1);
    ctx.fillStyle = sel ? "#000" : "#ddd";
    ctx.font = "600 12px 'JetBrains Mono', monospace";
    ctx.fillText(r.name, r.cx, r.cy + 4);
    // Small keyboard-shortcut hint in the top-right corner of each tab.
    ctx.font = "9px 'JetBrains Mono', monospace";
    ctx.fillStyle = sel ? "rgba(0,0,0,0.55)" : "rgba(255,255,255,0.40)";
    ctx.textAlign = "right";
    ctx.fillText(String(i + 1), r.x2 - 6, r.y1 + 12);
    // Iter 194: count badge in the bottom-right corner — always-on
    // scope so the user knows the size of each mode's workload
    // without entering it.
    const n = _modeCount(i);
    if (n != null) {
      const countStr = n < 1000 ? String(n) : (Math.floor(n / 1000) + "k");
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.fillStyle = sel ? "rgba(0,0,0,0.60)" : "rgba(124,214,255,0.85)";
      ctx.fillText(countStr, r.x2 - 6, r.y2 - 8);
    }
    ctx.textAlign = "center";
    // Dwell progress under the tab
    if (tabDwellTarget === i && tabDwellProg > 0) {
      ctx.fillStyle = "#7cd6ff";
      ctx.fillRect(r.x1, r.y2 - 2, (r.x2 - r.x1) * tabDwellProg, 2);
    }
  }
  ctx.textAlign = "left";
}

// ============================================================ hand draw
// Per-hand index-tip trail (last 14 samples). Drives the fading "scanning
// beam" line behind each pointing index. Parity port from cv2's tip_trail.
const _TIP_TRAIL = { L: [], R: [] };
const _TIP_TRAIL_MAX = 14;

function drawHand(lms, label) {
  if (!lms) {
    // Decay the trail when the hand disappears so it doesn't snap from old
    // positions to new on the next detection.
    if (_TIP_TRAIL[label].length) _TIP_TRAIL[label].shift();
    return;
  }
  // Append index-tip + cull.
  const tip = lmToScreen(lms, 8);
  const trail = _TIP_TRAIL[label];
  trail.push(tip);
  if (trail.length > _TIP_TRAIL_MAX) trail.shift();
  // Render trail FIRST so the hand skeleton sits on top of its own tail.
  for (let i = 1; i < trail.length; i++) {
    const a = i / trail.length;
    ctx.strokeStyle = `rgba(124, 214, 255, ${(0.6 * a).toFixed(3)})`;
    ctx.lineWidth = Math.max(1, 5 * a);
    ctx.beginPath();
    ctx.moveTo(trail[i - 1].x, trail[i - 1].y);
    ctx.lineTo(trail[i].x, trail[i].y);
    ctx.stroke();
  }

  ctx.strokeStyle = "rgba(124, 214, 255, 0.55)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) {
    const pa = lmToScreen(lms, a), pb = lmToScreen(lms, b);
    ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y);
  }
  ctx.stroke();
  for (let i = 0; i < 21; i++) {
    const p = lmToScreen(lms, i);
    const big = (i === 4 || i === 8);
    const r = Pinch.on[label] && big ? 7 : (big ? 5 : 2.5);
    ctx.fillStyle = Pinch.on[label] && big ? "#fff" : "#7cd6ff";
    ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI * 2); ctx.fill();
  }
  const t = lmToScreen(lms, 4), ix = lmToScreen(lms, 8);
  ctx.strokeStyle = Pinch.on[label] ? "rgba(255,255,255,0.9)" : "rgba(124,214,255,0.35)";
  ctx.lineWidth = Pinch.on[label] ? 2 : 1;
  ctx.beginPath(); ctx.moveTo(t.x, t.y); ctx.lineTo(ix.x, ix.y); ctx.stroke();
}

// ============================================================ MediaPipe
let handLm = null, faceLm = null, visionRoot = null;
// showMesh persisted across reloads (Iter 96) — same pattern as face_iron/privacy/style.
let showMesh = Prefs.get("show_mesh", "false") === "true", showMask = false;
// Hand-debug strip toggle (Iter 108) — parity with cv2 Iter 107. Default
// ON so newcomers can see ratio/state/conf; D-key flips and persists.
let showHandDebug = Prefs.get("showHandDebug", "true") === "true";
// Iter 168: holographic floor grid toggle. Default ON because it's the
// signature Minority-Report visual, but G flips and persists for users
// who want a cleaner 3D scene.
let showFloor = Prefs.get("showFloor", "true") === "true";

async function initVision() {
  statusEl.textContent = "loading mediapipe…";
  visionRoot = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.9/wasm"
  );
  // Iter 241: stricter detection confidence (parity w/ cv2 Iter 240)
  // so MediaPipe itself rejects more ghost fits. Tracking confidence
  // stays low so a real hand mid-motion doesn't drop. Downstream
  // result-filter (below) adds the geometry + span gate.
  handLm = await HandLandmarker.createFromOptions(visionRoot, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.70,
    minTrackingConfidence: 0.45,
  });
  statusEl.textContent = "ready";
}
async function ensureFaceLm() {
  if (faceLm) return;
  faceLm = await FaceLandmarker.createFromOptions(visionRoot, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numFaces: 1,
  });
}

async function startCam() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 1280, height: 720, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise(r => video.onloadedmetadata = r);
  await video.play();
}

// ============================================================ mouse fallback
// Lets the demo work without a webcam: left-click = pinch, drag = drag,
// release = drop. Right-click drag rotates ORBIT/TOPO camera. Wheel zooms.
// Clicks on the top tab strip switch modes. The synth hand fills hands.R so
// every mode's existing pinch-drag logic just works.
const Mouse = {
  pos: null,
  down: false,            // left button currently held
  lastDownT: 0,           // performance.now() of last LMB-up, for a 1-frame "released" synth hand
  rmb: false,
  rmbStart: null,         // {x, y}
  rmbStartYP: null,       // {yaw, pitch}
};
function _currentCameraMode() {
  return MODES[modeIdx] === "ORBIT" ? Orbit
       : MODES[modeIdx] === "TOPO"  ? Topo
       : null;
}
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("mousedown", (e) => {
  const pos = { x: e.clientX, y: e.clientY };
  Mouse.pos = pos;
  // Click-outside closes any open overlay before anything else. Cards
  // dimensions match what Help.render / History.render draw.
  if (Help.visible || History.visible) {
    const helpW = Math.min(880, W - 80), helpH = Math.min(620, H - 80);
    const histW = Math.min(720, W - 80), histH = Math.min(680, H - 80);
    const insideHelp = Help.visible &&
      pos.x >= (W - helpW) / 2 && pos.x <= (W + helpW) / 2 &&
      pos.y >= (H - helpH) / 2 && pos.y <= (H + helpH) / 2;
    const insideHist = History.visible &&
      pos.x >= (W - histW) / 2 && pos.x <= (W + histW) / 2 &&
      pos.y >= (H - histH) / 2 && pos.y <= (H + histH) / 2;
    if (!insideHelp && !insideHist) {
      Help.visible = false;
      History.visible = false;
      SFX.click();
      return;
    }
    // Click inside the card: consume the event so it doesn't also trigger
    // a tab-swap or pinch-start.
    return;
  }
  if (e.button === 0) {
    // Iter 198: TIMELINE scrubber — if the mousedown lands on or near the
    // strip's handle/track, capture the drag here so it doesn't fall
    // through to the pinch/lasso path. Wins over LASSO so a lasso-armed
    // user can still scrub.
    if (modeIdx === 0 && Timeline.onMouseDown(pos)) {
      return;
    }
    // Iter 298: when CLUSTER-DRAW is armed (via '+' key), LMB-down
    // starts the rect; mousemove updates the end point; mouseup
    // finalizes. Tab strip still wins so user can bail by tab-switch.
    // Iter 322: also skip if the click landed on a source row, an
    // existing zone, or the source panel chrome — those are normal
    // grab/dispatch surfaces. Mirrors the hand-pinch exclusion
    // (ClusterDraw.tickHand) so mouse + hand behave identically.
    if (ClusterDraw.armed && modeIdx === 0) {
      for (let i = 0; i < MODES.length; i++) {
        const r = tabRects()[i];
        if (pos.x >= r.x1 && pos.x <= r.x2 && pos.y >= r.y1 && pos.y <= r.y2) {
          setModeIdx(i);
          return;
        }
      }
      const hit = Files.hitTest(pos);
      let inZone = false;
      for (const z of Files.zoneRects()) {
        if (pos.x >= z.x1 && pos.x <= z.x2
            && pos.y >= z.y1 && pos.y <= z.y2) {
          inZone = true; break;
        }
      }
      const sr = Files.sourceRect();
      const inSourcePanel = pos.x >= sr.x1 && pos.x <= sr.x2
                         && pos.y >= sr.y1 && pos.y <= sr.y2;
      if (hit || inZone || inSourcePanel) {
        // Fall through to the normal mouse pinch path — don't draw
        // a cluster over an existing surface.
      } else {
        ClusterDraw.drawing = true;
        ClusterDraw.start = { x: pos.x, y: pos.y };
        ClusterDraw.end = { x: pos.x, y: pos.y };
        return;
      }
    }
    // Iter 187: when LASSO is armed, the LMB starts the freeform polygon
    // instead of feeding the syntheticHand pinch path. Tab strip still
    // wins so the user can switch out of FILES while armed.
    if (Lasso.active && modeIdx === 0) {
      for (let i = 0; i < MODES.length; i++) {
        const r = tabRects()[i];
        if (pos.x >= r.x1 && pos.x <= r.x2 && pos.y >= r.y1 && pos.y <= r.y2) {
          setModeIdx(i);
          return;
        }
      }
      Lasso.drawing = true;
      Lasso.points = [{ x: pos.x, y: pos.y }];
      return;
    }
    // Tab strip hit-test first (a click swaps mode, doesn't pinch)
    for (let i = 0; i < MODES.length; i++) {
      const r = tabRects()[i];
      if (pos.x >= r.x1 && pos.x <= r.x2 && pos.y >= r.y1 && pos.y <= r.y2) {
        setModeIdx(i);
        return;
      }
    }
    Mouse.down = true;
  } else if (e.button === 2) {
    const m = _currentCameraMode();
    if (m) { Mouse.rmb = true; Mouse.rmbStart = pos; Mouse.rmbStartYP = { yaw: m.yaw, pitch: m.pitch }; }
  }
});
addEventListener("mousemove", (e) => {
  Mouse.pos = { x: e.clientX, y: e.clientY };
  IdleHint.mark();
  // Iter 198: scrubber drag updates the playhead without re-running
  // any of the pointer/lasso paths.
  if (Timeline.onMouseMove(Mouse.pos)) return;
  // Iter 298: update cluster-draw rectangle while dragging.
  if (ClusterDraw.drawing) {
    ClusterDraw.end = { x: Mouse.pos.x, y: Mouse.pos.y };
  }
  // Iter 187: feed the lasso polygon while drawing. Throttle by min
  // 3px distance from the last sample so we don't pile up redundant
  // points at sub-pixel mouse motion.
  if (Lasso.drawing) {
    const last = Lasso.points[Lasso.points.length - 1];
    if (!last || Math.hypot(Mouse.pos.x - last.x, Mouse.pos.y - last.y) >= 3) {
      Lasso.points.push({ x: Mouse.pos.x, y: Mouse.pos.y });
    }
  }
  if (Mouse.rmb && Mouse.rmbStart && Mouse.rmbStartYP) {
    const m = _currentCameraMode();
    if (m) {
      const dx = Mouse.pos.x - Mouse.rmbStart.x;
      const dy = Mouse.pos.y - Mouse.rmbStart.y;
      m.yaw   = Mouse.rmbStartYP.yaw   + dx * 0.008;
      m.pitch = Math.max(-1.3, Math.min(1.3, Mouse.rmbStartYP.pitch + dy * 0.005));
    }
  }
});
addEventListener("mouseup", (e) => {
  if (e.button === 0) {
    // Iter 198: end the scrubber drag first so a release-near-x1
    // properly snaps the playhead back to off.
    if (Timeline.onMouseUp()) return;
    // Iter 298: finalize cluster-draw on mouseup. The shared
    // ClusterDraw.finalize() handles min-size check, auto-naming,
    // CLUSTER_DEFS push, persistence, and FSA subdir creation —
    // same path the hand-pinch driver (Iter 300) uses.
    if (ClusterDraw.drawing) {
      ClusterDraw.finalize();
      return;
    }
    // Iter 187: commit the lasso on release before the regular mouse
    // bookkeeping. Commit walks visible rows and tags any whose center
    // sits inside the polygon.
    if (Lasso.drawing) { Lasso.commit(); return; }
    Mouse.down = false; Mouse.lastDownT = performance.now();
  }
  else if (e.button === 2) { Mouse.rmb = false; Mouse.rmbStart = null; Mouse.rmbStartYP = null; }
});
canvas.addEventListener("wheel", (e) => {
  const m = _currentCameraMode();
  if (!m) return;
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.10 : 0.90;
  m.zoom = Math.max(0.3, Math.min(4.0, m.zoom * factor));
}, { passive: false });

// Build a 21-landmark fake hand at the cursor that the existing pinchRatio +
// finger-state code reads naturally. Pinching close = thumb-tip(4) and
// index-tip(8) collapsed; not-pinching = spread apart. Two fingers (index +
// middle) "up" so we don't trigger palm/fist/point camera actions on release.
function syntheticHand(cx, cy, pinching) {
  const r = videoRect();
  const nx = 1 - (cx - r.ox) / r.w;
  const ny = (cy - r.oy) / r.h;
  // span in normalized y so videoRect scales it
  const span = 0.10;
  const wY = ny + span * 0.5;
  const mcpY = ny - span * 0.5;
  // Pinch separation in normalized x
  const dx = pinching ? 0.008 : 0.045;
  const lm = new Array(21);
  for (let i = 0; i < 21; i++) lm[i] = { x: nx, y: ny, z: 0 };
  lm[0]  = { x: nx,         y: wY,   z: 0 };   // wrist
  lm[9]  = { x: nx,         y: mcpY, z: 0 };   // middle MCP
  lm[4]  = { x: nx + dx,    y: ny,   z: 0 };   // thumb tip (mirrored x → cursor LEFT)
  lm[3]  = { x: nx + dx + 0.012, y: ny + 0.015, z: 0 }; // thumb IP
  lm[8]  = { x: nx - dx,    y: ny - 0.001, z: 0 };  // index tip (cursor RIGHT after mirror)
  lm[6]  = { x: nx - dx,    y: ny + 0.020, z: 0 };  // index PIP (lower)
  // Middle finger "up" so combined with index → not POINT, not PALM, not FIST.
  lm[12] = { x: nx - dx * 0.4, y: ny - 0.018, z: 0 };
  lm[10] = { x: nx - dx * 0.4, y: ny + 0.020, z: 0 };
  // Ring + pinky tucked
  lm[16] = { x: nx + 0.005, y: ny + 0.020, z: 0 };
  lm[14] = { x: nx + 0.005, y: ny + 0.005, z: 0 };
  lm[20] = { x: nx + 0.010, y: ny + 0.020, z: 0 };
  lm[18] = { x: nx + 0.010, y: ny + 0.005, z: 0 };
  return lm;
}
function applyMouseFallback(hands) {
  if (!Mouse.pos) return;
  if (Mouse.down) {
    hands.R = syntheticHand(Mouse.pos.x, Mouse.pos.y, true);
  } else if (performance.now() - Mouse.lastDownT < 220) {
    // One short window after release: feed not-pinching synth hand so the
    // mode's drop dispatch sees a clean release.
    hands.R = syntheticHand(Mouse.pos.x, Mouse.pos.y, false);
  }
}

// ============================================================ help overlay
// A single in-app reference panel toggled by '?' (or 'h'). Replaces the need
// to dig through the README to remember the gesture vocabulary.
// Full ActivityLog audit-trail overlay. Toggled by L. Renders up to ~22 of
// the most recent entries from the persisted log (Iter 68) -- effectively
// the full visible history because LOG_CAP is 50 but real-world sessions
// rarely hit that.
const History = {
  visible: false,
  // Iter 282: live filter input. '/' arms (filterActive=true), typed
  // chars narrow visible rows by file/from/to substring match, ESC
  // clears + closes the input, Enter commits and stops swallowing keys.
  filter: "",
  filterActive: false,
  render() {
    if (!this.visible) return;
    ctx.fillStyle = "rgba(0,0,0,0.78)";
    ctx.fillRect(0, 0, W, H);
    const cardW = Math.min(720, W - 80);
    const cardH = Math.min(680, H - 80);
    const x = (W - cardW) / 2;
    const y = (H - cardH) / 2;
    ctx.save();
    ctx.shadowColor = "rgba(124, 214, 255, 0.4)";
    ctx.shadowBlur = 26;
    ctx.fillStyle = "rgba(8, 10, 16, 0.96)";
    fillRound(x, y, cardW, cardH, 14);
    ctx.restore();
    ctx.strokeStyle = "rgba(124, 214, 255, 0.6)";
    ctx.lineWidth = 1.5;
    strokeRound(x + 0.5, y + 0.5, cardW - 1, cardH - 1, 14);
    // Title
    ctx.fillStyle = "#7cd6ff";
    ctx.font = "600 20px 'JetBrains Mono', monospace";
    ctx.fillText("activity history", x + 28, y + 38);
    ctx.fillStyle = "#666";
    ctx.font = "11px 'JetBrains Mono', monospace";
    // Iter 467: list all three close keys (was just "L or ?") — ESC
    // closes too but was undocumented. Parity w/ the Help-overlay
    // close-hint refresh above.
    ctx.fillText("press L / ? / ESC to close   ·   '/' to filter",
                 x + cardW - 330, y + 38);
    // Iter 282: apply filter — substring match (case-insensitive) on
    // any filename in the row, or on from/to cluster names. Empty
    // filter shows everything. Hoisted ABOVE the chip render so the
    // chip can append a live (N/M) count (Iter 475, parity w/ source
    // filter chip Iter 456).
    const f = this.filter;
    const allItems = ActivityLog.items;
    const items = f
      ? allItems.filter(it =>
          (it.fromName || "").toLowerCase().includes(f) ||
          (it.toName || "").toLowerCase().includes(f) ||
          (it.files || []).some(fn => (fn || "").toLowerCase().includes(f)))
      : allItems;

    // Iter 282: filter chip — visible whenever a filter is active OR
    // armed (so the caret has somewhere to live during typing).
    if (this.filter || this.filterActive) {
      const caret = (this.filterActive
                     && (Math.floor(performance.now() / 500) % 2 === 0))
                  ? "_" : "";
      // Iter 475: append live "(N/M)" narrowing count after caret so
      // user sees how many history rows survived the filter without
      // scanning. Parity w/ source filter chip (Iter 456). Skipped on
      // empty buffer (N==M is noise).
      // Iter 492: also skip when items.length == allItems.length
      // (filter matches every row — same suppression as Iter 491
      // for the source filter chip).
      let _hf = "";
      if (this.filter && items.length !== allItems.length) {
        _hf = " (" + items.length + "/" + allItems.length + ")";
      }
      const chip = "filter: " + this.filter + caret + _hf;
      ctx.font = "11px 'JetBrains Mono', monospace";
      const cw = ctx.measureText(chip).width;
      ctx.fillStyle = "rgba(124, 214, 255, 0.12)";
      fillRound(x + 28, y + 50, cw + 16, 20, 5);
      ctx.strokeStyle = "rgba(124, 214, 255, 0.55)";
      ctx.lineWidth = 1;
      strokeRound(x + 28.5, y + 50.5, cw + 15, 19, 5);
      ctx.fillStyle = "#7cd6ff";
      ctx.fillText(chip, x + 36, y + 64);
    }
    if (!items.length) {
      ctx.fillStyle = "#888";
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.fillText(
        f ? "no rows match '" + f + "'" : "no recorded activity yet",
        x + 28, y + 100);
      return;
    }
    const headOff = (this.filter || this.filterActive) ? 28 : 0;
    const rowH = 26;
    const maxRows = Math.floor((cardH - 78 - headOff) / rowH);
    const now = Date.now();
    ctx.font = "11px 'JetBrains Mono', monospace";
    for (let i = 0; i < Math.min(items.length, maxRows); i++) {
      const it = items[i];
      const ry = y + 72 + headOff + i * rowH;
      // Zebra rows for readability
      if (i % 2 === 0) {
        ctx.fillStyle = "rgba(255,255,255,0.025)";
        ctx.fillRect(x + 16, ry - 14, cardW - 32, rowH - 2);
      }
      const trash = it.kind === "trash";
      ctx.fillStyle = trash ? "#ff9aa3" : "#dcdcdc";
      const fLabel = (it.files.length > 1
        ? it.files.length + " files"
        : (it.files[0] || ""));
      ctx.fillText(fLabel.slice(0, 28), x + 28, ry);
      ctx.fillStyle = "#888";
      const arrow = trash ? "-> trash" : "-> " + it.toName;
      ctx.fillText(arrow, x + 320, ry);
      ctx.fillStyle = "#666";
      ctx.textAlign = "right";
      const age = formatTimeAgo(it.ts);
      ctx.fillText(age, x + cardW - 24, ry);
      ctx.textAlign = "left";
    }
    if (items.length > maxRows) {
      ctx.fillStyle = "#666";
      // Iter 504: grammatical singular/plural — "+1 older entry" vs
      // "+N older entries".
      const _oe = items.length - maxRows;
      const _ow = _oe === 1 ? "entry" : "entries";
      ctx.fillText("+ " + _oe + " older " + _ow,
                   x + 28, y + cardH - 22);
    }
  },
};

const Help = {
  visible: false,
  sections: [
    {
      title: "MODES",
      items: [
        ["1 / 2 / 3 / 4", "switch to Files / Orbit / Topo / Paint"],
        ["TAB", "next mode"],
      ],
    },
    {
      title: "GESTURES — files / orbit / topo",
      items: [
        ["pinch", "grab a file / folder"],
        ["pinch + drag", "carry a file to a cluster"],
        ["release pinch", "drop on the hovered cluster"],
        ["release with motion", "flick — throws toward the aimed cluster"],
        ["palm (any hand)", "pan / clear paint"],
        ["both palms", "zoom (Orbit / Topo)"],
        ["fist (held 0.7s)", "reset 3D view (Orbit / Topo)"],
        ["point + dwell 0.6s", "drill into a folder / switch tab"],
        ["point at top/bottom edge", "scroll long file lists"],
      ],
    },
    {
      title: "GESTURES — paint",
      items: [
        ["index", "draw"],
        ["two fingers", "pause / new stroke"],
        ["fist", "undo last stroke"],
        ["palm", "clear all"],
        ["pinch tighter", "thinner brush"],
      ],
    },
    {
      title: "KEYS",
      items: [
        ["O", "open a real workspace folder (Chrome / Edge)"],
        ["Shift+O", "eject current workspace, back to demo mode"],
        ["Z", "undo last move (paint: last stroke)"],
        ["Shift+Z", "undo all (paint: clear all)"],
        ["I", "iron-man helmet overlay"],
        ["P", "privacy mosaic over your face"],
        ["S", "style overlay (scanlines + vignette)"],
        ["R", "reset / re-scatter current mode"],
        ["X", "cycle Files sort (name / size / mtime)"],
        ["F", "filter source files by name (Files mode)"],
        ["V", "peek file content (text / image) under cursor — also works inside ORBIT/TOPO drill"],
        ["A", "auto-sort source by extension affinity (Shift+Z undoes all)"],
        ["Q", "lasso: drag a freeform polygon over source rows to tag them"],
        ["Y", "lock / unlock hovered source file (blocks accidental grab)"],
        ["*", "pin / unpin source row (floats to top across reloads)"],
        ["+", "arm cluster-draw — next mouse/pinch drag in empty space adds a custom drop zone"],
        ["-", "delete the hovered custom cluster (only when empty)"],
        ["Shift+A", "auto-sort dry-run preview (A confirms, ESC cancels)"],
        ["two-pinch", "both hands pinch same source row -> duplicate"],
        ["K", "screenshot the canvas into source as a PNG"],
        ["B", "beam hovered source file to all other air-control tabs"],
        ["Shift+B", "pair with cv2 LAN endpoint (URL on clipboard) — B then also POSTs to /upload"],
        ["C", "copy file content to clipboard (text body / image / name)"],
        ["N", "download hovered file (or pinch + flick to bottom edge)"],
        ["T", "tag / untag source file for batch dispatch (pinch any tagged file moves all)"],
        ["Shift+T", "tag all currently visible source files (honors F filter)"],
        ["drag-drop", "drop OS files on the page to import them into source"],
        ["Shift+drop", "drop OS files with Shift held to BEAM them out instead of importing"],
        ["Shift+S", "share hovered file via OS share sheet (Web Share API)"],
        ["[ / ]", "decrease / increase camera feed opacity"],
        ["/", "toggle UI sound"],
        ["D", "toggle hand-debug strip"],
        ["G", "toggle holographic floor grid (Orbit / Topo)"],
        ["? or H", "this overlay"],
        ["L", "full activity history (persisted)"],
        ["Shift+L", "clear persisted history"],
        ["E", "copy activity history to clipboard"],
        ["ESC", "close help / history / trash modal · cancel grab / paint stroke"],
      ],
    },
    {
      title: "MOUSE FALLBACK",
      items: [
        ["left-drag", "pinch + drag"],
        ["right-drag", "rotate camera"],
        ["wheel", "zoom"],
      ],
    },
  ],
  render() {
    if (!this.visible) return;
    // Full backdrop
    ctx.fillStyle = "rgba(0,0,0,0.78)";
    ctx.fillRect(0, 0, W, H);
    // Centered card
    const cardW = Math.min(880, W - 80);
    const cardH = Math.min(620, H - 80);
    const x = (W - cardW) / 2;
    const y = (H - cardH) / 2;
    ctx.save();
    ctx.shadowColor = "rgba(124, 214, 255, 0.4)";
    ctx.shadowBlur = 26;
    ctx.fillStyle = "rgba(8, 10, 16, 0.96)";
    fillRound(x, y, cardW, cardH, 14);
    ctx.restore();
    ctx.strokeStyle = "rgba(124, 214, 255, 0.6)";
    ctx.lineWidth = 1.5;
    strokeRound(x + 0.5, y + 0.5, cardW - 1, cardH - 1, 14);
    // Title
    ctx.fillStyle = "#7cd6ff";
    ctx.font = "600 20px 'JetBrains Mono', monospace";
    ctx.fillText("air-control — reference", x + 28, y + 38);
    ctx.fillStyle = "#666";
    ctx.font = "11px 'JetBrains Mono', monospace";
    // Iter 467: list all three close keys (was just "? or H") — ESC
    // also closes but was undocumented in the hint, sending users
    // hunting for the modal-dismiss key. Parity w/ cv2 (which already
    // surfaces 4: '? / H / / / Esc'; web's '/' is mute-only, so 3).
    ctx.fillText("press ? / H / ESC to close",
                 x + cardW - 230, y + 38);

    // Two-column layout
    const colW = (cardW - 80) / 2;
    const cols = [[], []];
    // Distribute sections across two columns by section count, alternating.
    for (let i = 0; i < this.sections.length; i++) {
      cols[i < 3 ? 0 : 1].push(this.sections[i]);
    }
    for (let ci = 0; ci < 2; ci++) {
      let cy = y + 78;
      const cx = x + 28 + ci * (colW + 24);
      for (const sec of cols[ci]) {
        ctx.fillStyle = "#a0ff7c";
        ctx.font = "600 11px 'JetBrains Mono', monospace";
        ctx.fillText(sec.title, cx, cy);
        cy += 8;
        ctx.fillStyle = "rgba(124, 214, 255, 0.3)";
        ctx.fillRect(cx, cy, colW, 1);
        cy += 14;
        ctx.font = "12px 'JetBrains Mono', monospace";
        for (const [key, desc] of sec.items) {
          ctx.fillStyle = "#ffd07c";
          ctx.fillText(key, cx, cy);
          ctx.fillStyle = "#dcdcdc";
          ctx.fillText(desc, cx + 170, cy);
          cy += 18;
        }
        cy += 14;
      }
    }
  },
};

// Iter 253: shared PAINT-strokes-to-source helper. Rasterises just the
// brush layer onto a transparent canvas (no camera / HUD / palette /
// cursor / legend) and writes it into source as paint_<ts>.png. Used
// by both the K screenshot key (Iter 244) and the palm-clear auto-
// save path (Iter 253) so palm wipes never destroy work without a
// recoverable artifact landing in source.
function _savePaintLayerToSource(reason) {
  if (!Paint.strokes.some(s => s.length >= 2)) return;
  const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const name = "paint_" + stamp + ".png";
  const off = document.createElement("canvas");
  off.width = canvas.width;
  off.height = canvas.height;
  const octx = off.getContext("2d");
  octx.lineCap = "round";
  octx.lineJoin = "round";
  // Glow + foreground passes mirror Paint.render so the saved PNG
  // visually matches what was on canvas (minus the camera/HUD).
  octx.save();
  octx.globalCompositeOperation = "lighter";
  for (const s of Paint.strokes) {
    if (s.length < 2) continue;
    const sa = (s[0].a != null) ? s[0].a : 1;
    octx.strokeStyle = s[0].c;
    octx.globalAlpha = 0.35 * sa;
    octx.lineWidth = (s[0].w || 4) + 6;
    Paint._tracePath(octx, s);
    octx.stroke();
  }
  octx.restore();
  octx.save();
  for (const s of Paint.strokes) {
    if (s.length < 2) continue;
    const sa = (s[0].a != null) ? s[0].a : 1;
    octx.strokeStyle = s[0].c;
    octx.globalAlpha = sa;
    octx.lineWidth = s[0].w || 4;
    Paint._tracePath(octx, s);
    octx.stroke();
  }
  octx.restore();

  const prefix = reason ? (reason + " ") : "saved ";
  // Iter 474: count strokes baked into the PNG so the toast can read
  // "saved paint_X.png (8.2 KB, 12 strokes)" — surfaces how much
  // ink-work just got captured. Empty trailing buffer is excluded
  // (length < 2).
  const _strokeN = Paint.strokes.reduce(
    (a, s) => a + (s && s.length >= 2 ? 1 : 0), 0);
  const _strokeSfx = _strokeN
    ? ", " + _strokeN + " stroke" + (_strokeN === 1 ? "" : "s")
    : "";
  off.toBlob(async (blob) => {
    if (!blob) {
      Toasts.push("paint save failed (toBlob null)", "#ff7c8a", 1500);
      return;
    }
    const src = CLUSTER_DEFS.find(c => c.name === "source");
    if (!WS.handle) {
      if (src && !src.files.includes(name)) {
        src.files.push(name);
        _META.set("source/" + name,
                  { size: blob.size, mtime: Date.now() });
      }
      Files.applySort();
      // Iter 394: include the written byte size so the confirmation
      // tells the user how big the capture turned out. Parity w/ cv2.
      Toasts.push(prefix + "(demo) " + name
                  + " (" + formatSize(blob.size) + _strokeSfx + ")",
                  "#a0ff7c", 1500);
      // Iter 262: same green-row flash + autoscroll as BEAM-in
      // (Iter 248) so the user sees WHERE the saved file landed in
      // the source list. Without this, PAINT auto-save / K save
      // silently appended a row that could be off-screen.
      try { _flashRecvRow(name); } catch (_) {}
      try { _autoScrollSourceTo(name); } catch (_) {}
      return;
    }
    const f = new File([blob], name, { type: "image/png" });
    const final = await importBlobToSource(f).catch(() => null);
    if (final) {
      if (src && !src.files.includes(final)) src.files.push(final);
      Files.applySort();
      if (Orbit.initialized) Orbit.rebuildNodes();
      if (Topo.initialized)  Topo.rebuildNodes();
      Toasts.push(prefix + final
                  + " (" + formatSize(blob.size) + _strokeSfx + ")",
                  "#a0ff7c", 1500);
      try { _flashRecvRow(final); } catch (_) {}
      try { _autoScrollSourceTo(final); } catch (_) {}
    } else {
      Toasts.push("paint save failed", "#ff7c8a", 1500);
    }
  }, "image/png");
}

// ============================================================ keys
addEventListener("keydown", async (e) => {
  const k = e.key.toLowerCase();
  // Iter 170: Files filter input — when active, alphanumeric keystrokes
  // feed the filter buffer instead of falling through to mode shortcuts.
  // Triggered by 'F' in FILES mode; Esc clears+closes; Backspace removes.
  if (Files.filterActive) {
    if (e.key === "Escape") {
      // Iter 453: surface the filter text that was just cleared so
      // ESC confirms what state got dropped. Silent if filter was
      // empty (user just opened F and bailed). Parity w/ cv2 453.
      const _wasIn = Files.filter;
      Files.filterActive = false;
      Files.filter = "";
      if (_wasIn) {
        Toasts.push("filter cleared (was '" + _wasIn + "')",
                    "#888", 1200);
      }
      SFX.click();
      e.preventDefault();
      return;
    }
    if (e.key === "Enter" || e.key === "Tab") {
      Files.filterActive = false;
      SFX.click();
      e.preventDefault();
      return;
    }
    if (e.key === "Backspace") {
      Files.filter = Files.filter.slice(0, -1);
      e.preventDefault();
      return;
    }
    if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) {
      // Only accept printable single-char keys.
      Files.filter += e.key.toLowerCase();
      e.preventDefault();
      return;
    }
  }
  // Iter 282: History filter intercept. Mirrors the Files filter chain
  // — '/' while the L overlay is open arms the buffer, typed chars
  // narrow the visible rows, Enter commits + closes the input,
  // Backspace deletes, Esc clears + closes. While armed, all printable
  // keys feed the filter (so '/' inside the buffer doesn't toggle
  // sound mute, etc.).
  if (History.visible && History.filterActive) {
    if (e.key === "Escape") {
      History.filterActive = false;
      History.filter = "";
      SFX.click();
      e.preventDefault();
      return;
    }
    if (e.key === "Enter" || e.key === "Tab") {
      History.filterActive = false;
      SFX.click();
      e.preventDefault();
      return;
    }
    if (e.key === "Backspace") {
      History.filter = History.filter.slice(0, -1);
      e.preventDefault();
      return;
    }
    if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) {
      History.filter += e.key.toLowerCase();
      e.preventDefault();
      return;
    }
  }
  if (History.visible && e.key === "/" && !e.ctrlKey && !e.metaKey
      && !e.altKey) {
    // Arm filter input. Don't fall through to the global "/" handler
    // (which would toggle sound mute).
    History.filterActive = true;
    SFX.click();
    e.preventDefault();
    return;
  }
  // ESC: universal "close whatever modal is open". Falls through to no-op
  // when nothing is open so the browser's default Esc behavior still works
  // for the user (e.g. exiting fullscreen).
  if (e.key === "Escape") {
    let consumed = false;
    if (Help.visible)    { Help.visible = false; consumed = true; }
    if (History.visible) {
      // Iter 282: ESC inside the History overlay should close the
      // filter input first (handled by the filter intercept above
      // when filterActive); the layered fall-through here closes the
      // overlay itself. Reset filter state on close so a re-opened
      // overlay starts fresh.
      History.visible = false;
      History.filterActive = false;
      History.filter = "";
      consumed = true;
    }
    if (Preview.visible) { Preview.close(); consumed = true; }
    // Iter 187: cancel an in-progress lasso BEFORE the filter/tag layers
    // so a mid-draw user pressing Esc abandons the polygon without
    // also wiping their pre-existing filter or tags.
    if (Lasso.cancel())  { consumed = true; }
    // Iter 198: reset the Timeline scrubber to off when ESC fires and
    // it's currently filtering. Sits between lasso and filter so a
    // single ESC clears the scrub before falling through to text.
    if (Timeline.playhead > 0) { Timeline.reset(); consumed = true; }
    if (Files.filter)    {
      // Iter 453: surface the filter text that was cleared (parity
      // w/ filter-input ESC above + cv2).
      const _wfOuter = Files.filter;
      Files.filter = "";
      Toasts.push("filter cleared (was '" + _wfOuter + "')",
                  "#888", 1200);
      consumed = true;
    }
    if (Files.tagged.size) {
      // Iter 454: name the count + bytes that were cleared so ESC
      // tag-drop matches the verbosity of filter-clear/timeline-off
      // recall toasts. Previously the web ESC chain dropped tags
      // silently — cv2 has always toasted; this closes the gap.
      const _ntc = Files.tagged.size;
      const _srcTC = CLUSTER_DEFS.find(c => c.name === "source");
      let _tcb2 = 0;
      let _tcbOK = true;
      if (_srcTC) {
        for (const _f of Files.tagged) {
          const _m = _META.get(_srcTC.name + "/" + _f);
          if (_m && _m.size != null) _tcb2 += _m.size;
          else { _tcbOK = false; break; }
        }
      } else {
        _tcbOK = false;
      }
      const _tcbSfx = (_tcbOK && _tcb2 > 0)
        ? ", " + formatSize(_tcb2)
        : "";
      Files.tagged.clear();
      Toasts.push("tags cleared (" + _ntc + _tcbSfx + ")",
                  "#888", 1200);
      consumed = true;
    }
    // Iter 264: cancel an active auto-sort dry-run BEFORE the trash
    // confirm block — ESC during a dry-run should pop the preview
    // without unrelated side effects (no toast, just cleared).
    if (Files._dryRunPlan) {
      Files._dryRunPlan = null;
      Files._dryRunUntil = 0;
      consumed = true;
    }
    // Iter 298: cancel an armed cluster-draw without committing
    // anything to CLUSTER_DEFS.
    if (ClusterDraw.armed || ClusterDraw.drawing) {
      ClusterDraw.armed = false;
      ClusterDraw.drawing = false;
      ClusterDraw.start = null;
      ClusterDraw.end = null;
      consumed = true;
    }
    if (pendingTrash.active) {
      // Iter 160: tag the ESC cancel like the palm/timeout paths do,
      // so the three trash-cancel reasons (palm / timeout / esc) all
      // read uniformly in the toast.
      pendingTrash.active = false;
      Toasts.push("trash cancelled (esc)", "#888", 1100);
      consumed = true;
    }
    // Iter 112: panic-cancel any in-flight pinch grab (Files / Orbit / Topo).
    // Releases the file without dispatching — useful when the user
    // accidentally pinched the wrong thing and doesn't want a flick to
    // resolve the cancel.
    // Iter 479: name the file in the cancel toast so user has a
    // concrete confirmation of WHAT just got released (parity w/ ESC
    // filter/timeline/tags recall toasts that name the dropped state).
    // Cv2 has the same Iter 479 enhancement. Only emit once even if
    // multiple modes had stale grab refs (shouldn't happen but defensive).
    let _gcMsg = null;
    for (const m of [Files, Orbit, Topo]) {
      if (m && m.grab) {
        if (_gcMsg == null) {
          const _gn = m.grab.file || "?";
          const _gb = (m.grab.bonusFiles && m.grab.bonusFiles.length) || 0;
          _gcMsg = "grab cancelled ('" + _gn + "'"
                 + (_gb ? "  + " + _gb : "") + ")";
        }
        m.grab = null;
        consumed = true;
      }
    }
    if (_gcMsg) Toasts.push(_gcMsg, "#888", 1200);
    // Iter 129: also close the active paint stroke (parity w/ cv2 Iter 128).
    // The just-drawn segment stays on the canvas; the next index-down
    // gesture starts a fresh stroke instead of extending the previous one.
    if (Paint && Paint.strokes.length &&
        Paint.strokes[Paint.strokes.length - 1].length) {
      Paint.strokes.push([]);
      consumed = true;
    }
    if (consumed) { SFX.click(); return; }
  }
  // '?' is Shift+/ -- match e.key directly for the shifted form.
  if (e.key === "?" || k === "h") {
    Help.visible = !Help.visible;
    if (Help.visible) History.visible = false;
    SFX.click();
    return;
  }
  if (k === "e") {
    // Copy persisted ActivityLog to clipboard as plain text. One row
    // per dispatch: ISO timestamp, kind, source -> destination, files.
    const items = ActivityLog.items;
    if (!items.length) {
      Toasts.push("nothing to copy", "#888", 1200);
      SFX.click();
      return;
    }
    const lines = ["timestamp\tkind\tfrom -> to\tfiles"];
    for (const it of items) {
      const ts = new Date(it.ts).toISOString();
      const arrow = it.kind === "trash"
        ? it.fromName + " -> trash"
        : it.fromName + " -> " + it.toName;
      lines.push([ts, it.kind, arrow, it.files.join(", ")].join("\t"));
    }
    const text = lines.join("\n");
    try {
      await navigator.clipboard.writeText(text);
      Toasts.push("copied " + items.length + " row" + (items.length === 1 ? "" : "s"),
                  "#a0ff7c", 1500);
      SFX.click();
    } catch {
      Toasts.push("clipboard write failed", "#ff7c8a", 1800);
      SFX.click();
    }
    return;
  }
  if (k === "l") {
    if (e.shiftKey) {
      // Shift+L = clear the persisted activity log (housekeeping / privacy).
      const n = ActivityLog.items.length;
      ActivityLog.items = [];
      ActivityLog._persist();
      Toasts.push("history cleared (" + n + ")", "#ffd07c", 1500);
      SFX.click();
    } else {
      History.visible = !History.visible;
      if (History.visible) Help.visible = false;
      // Iter 282: reset filter state on close so a re-opened overlay
      // starts fresh.
      if (!History.visible) {
        History.filterActive = false;
        History.filter = "";
      }
      SFX.click();
    }
    return;
  }
  // Iter 151: face-overlay toggles emit a toast + click so each press gets
  // an audible/visible "registered" cue (matches the pattern already used
  // by '/' mute and 'D' hand-debug). Pill / wireframe still visualises
  // the persistent state — the toast just confirms the keypress.
  if      (k === "m") {
    showMesh = !showMesh;
    Prefs.set("show_mesh", showMesh);
    if (showMesh) await ensureFaceLm();
    Toasts.push("face mesh: " + (showMesh ? "on" : "off"), "#7cd6ff", 900);
    SFX.click();
  }
  else if (k === "f") {
    // Iter 170: F now opens the FILES-mode filter input. The privacy
    // overlay alias dropped — P remains the canonical privacy key.
    // If we're not in FILES, jump there first so filter has something to
    // narrow.
    if (modeIdx !== 0) setModeIdx(0);
    Files.filterActive = true;
    SFX.click();
  }
  else if (k === "v") {
    // Iter 171: 'peek' the file currently under cursor / fingertip.
    // Shows first 8 KB of text, or an image thumbnail, in a modal.
    await Preview.tryPeekAtCursor();
    SFX.click();
  }
  else if (k === "q") {
    // Iter 187: arm LASSO multi-tag — next LMB-drag becomes a freeform
    // polygon; releasing tags every visible source row whose center
    // is inside. Esc cancels mid-draw.
    Lasso.arm();
  }
  else if (k === "b") {
    // Iter 222: Shift+B pairs the web tab with a cv2 LAN-share endpoint
    // read from the clipboard. The user starts B on cv2, the URL chip
    // and QR card pop up; they copy the URL (or read it off the chip),
    // come to web, hit Shift+B with the URL on the clipboard, and the
    // web's regular B-key beam now ALSO POSTs to that LAN /upload in
    // addition to the BroadcastChannel fanout. Real cross-stack
    // transfer in one keystroke pair.
    if (e.shiftKey) {
      // Iter 223: if the clipboard doesn't look like an http URL AND a
      // pairing is already saved, treat Shift+B as 'UNPAIR'. Lets the
      // user clear a stale pairing without opening dev tools.
      const existing = Prefs.get("lan_endpoint", "");
      try {
        const txt = (await navigator.clipboard.readText()).trim();
        if (!/^https?:\/\/[^\s]+/i.test(txt)) {
          if (existing) {
            Prefs.set("lan_endpoint", "");
            setLanPairBadge(null);
            Toasts.push("unpaired (was " + existing + ")",
                        "#ffd07c", 1800);
            SFX.click();
          } else {
            Toasts.push("pair: clipboard isn't an http(s) URL",
                        "#888", 1500);
            SFX.click();
          }
          return;
        }
        // Normalise: trailing slash so we can append '/upload' cleanly.
        const endpoint = txt.endsWith("/") ? txt : (txt + "/");
        // Iter 444: skip the persisted re-pair when the clipboard
        // URL already matches the saved endpoint — tells the user
        // it's a no-op instead of silently rewriting localStorage.
        if (endpoint === existing) {
          Toasts.push("already paired with " + endpoint,
                      "#888", 1500);
          SFX.click();
          return;
        }
        Prefs.set("lan_endpoint", endpoint);
        setLanPairBadge(endpoint);
        // Iter 445: distinguish replacing an existing pair from
        // setting a fresh one — surfaces "you just overwrote what
        // you had paired" so the user can intentionally re-pair w/
        // a new server vs accidentally clobbering the old one.
        if (existing && existing !== endpoint) {
          Toasts.push("switched pair: " + existing + " → " + endpoint,
                      "#ffd07c", 2200);
        } else {
          Toasts.push("paired with " + endpoint, "#a0ff7c", 1800);
        }
        SFX.armed && SFX.armed();
      } catch (err) {
        Toasts.push("pair: clipboard read failed (" +
                    (err && err.message || err) + ")", "#ff7c8a", 1800);
        SFX.click();
      }
      return;
    }
    // Iter 207: BROADCAST BEAM — send the source file under the pointer
    // to every other air-control tab on the same origin via the
    // BroadcastChannel API. No backend; works as long as the receiving
    // tab is open in the same browser. Useful for hand-off between two
    // monitors / windows.
    // Iter 211: B during a pinch carry beams the in-flight file
    // instead. Compound gesture — same key, related semantic. After
    // the beam fires the grab is cancelled cleanly so the user isn't
    // stuck holding a phantom file.
    if (modeIdx !== 0) {
      Toasts.push("beam: switch to FILES mode first", "#888", 1100);
      SFX.click(); return;
    }
    if (!_BEAM_CH) {
      Toasts.push("beam: BroadcastChannel unsupported in this browser",
                  "#888", 1500);
      SFX.click(); return;
    }
    // Iter 211: prefer the in-flight carry over hit-test if a grab is
    // active and the source-of-grab is source.
    // Iter 225: when no pointer hovers a source row (e.g. remote/headless
    // session with no hand tracking and cursor parked off-canvas), fall
    // back to a selection in this order:
    //   tagged set non-empty -> first tagged source file
    //   else                 -> first visible source row
    // Lets B work as a pure keyboard command without requiring the user
    // to move the cursor onto the panel just to fire the beam.
    let hit = null, hitPos = null;
    if (Files.grab && Files.grab.from
        && Files.grab.from.name === "source" && Files.grab.file) {
      hit = { file: Files.grab.file, from: Files.grab.from };
      hitPos = { x: Files.grab.x, y: Files.grab.y };
    } else {
      const ptrs = [];
      for (const p of (_LAST_HAND_PTRS || [])) ptrs.push(p);
      if (Mouse.pos) ptrs.push(Mouse.pos);
      for (const p of ptrs) {
        const h = Files.hitTest(p);
        if (h) { hit = h; hitPos = p; break; }
      }
      if (!hit || hit.from.name !== "source") {
        const src = CLUSTER_DEFS.find(c => c.name === "source");
        if (src) {
          // Prefer a tagged file — user has explicitly designated it.
          let pick = null;
          for (const f of Files.tagged) {
            if (src.files.includes(f)) { pick = f; break; }
          }
          // Else first visible (post-filter, post-sort) source file.
          if (!pick) {
            const visible = Files.visibleSourceFiles(src);
            pick = visible[0] || null;
          }
          if (pick) {
            hit = { file: pick, from: src };
            const r = Files.sourceRect();
            hitPos = { x: (r.x1 + r.x2) / 2, y: (r.y1 + r.y2) / 2 };
          }
        }
      }
    }
    if (!hit || hit.from.name !== "source") {
      Toasts.push("beam: source is empty (T to tag, or pinch a file first)",
                  "#888", 1500);
      SFX.click(); return;
    }
    // Iter 215: BEAM honours FILE LOCK. Same protection that Iter 200
    // wired into the pinch-grab path; without this gate a locked
    // .env / .key could still be flicked off to another tab.
    if (Files.locked.has(hit.file)) {
      Toasts.push("beam: '" + hit.file + "' is locked", "#ffd07c", 1500);
      SFX.click(); return;
    }
    // Resolve the file blob. Workspace path: read via FSA. Demo path:
    // synthesize a placeholder blob so the receiver still gets *something*
    // identifiable on the other end (its name + a tiny payload).
    (async () => {
      const name = hit.file;
      let blob = null;
      let type = "";
      try {
        if (WS.handle && WS.subs.source) {
          const fh = await WS.subs.source.getFileHandle(name);
          const f  = await fh.getFile();
          blob = f;
          type = f.type || "";
        } else {
          // Demo: tiny placeholder so the receiver gets a real file with
          // a sensible name; size won't match real disk size but the
          // round-trip still works for the gesture demo.
          blob = new Blob(
            ["beam placeholder: " + name + "\n"],
            { type: "text/plain" });
          type = "text/plain";
        }
        const buf = await blob.arrayBuffer();
        // Iter 231: include sender id so receivers can route a
        // beam-ack reply back; register the in-flight beam for the
        // aggregating delivery toast.
        const peersExpected = _beamPeerCount();
        if (peersExpected > 0) {
          _registerBeamInflight(name, peersExpected);
        }
        // Iter 280: compute SHA-256 of the outbound payload and
        // attach as `sha` field. Receiver re-hashes the inbound
        // blob and warns on mismatch — content verification
        // primitive that future LAN-routed BEAM paths can lean on.
        // Best-effort; if crypto.subtle is unavailable the beam
        // still goes out with sha=null (receiver just skips verify).
        let shaHex = null;
        try {
          if (typeof crypto !== "undefined" && crypto.subtle) {
            const dig = await crypto.subtle.digest("SHA-256", buf);
            shaHex = [...new Uint8Array(dig)]
              .map(b => b.toString(16).padStart(2, "0")).join("");
          }
        } catch (_) { /* leave shaHex null */ }
        _BEAM_CH.postMessage({
          kind: "beam", name, type, data: buf, from: _BEAM_PEER_ID,
          sha: shaHex,
        });
        // Iter 222: if Shift+B has paired this tab with a cv2 LAN
        // endpoint, POST the file to that endpoint's /upload as well
        // so the BEAM reaches the cv2 workstation, not just other web
        // tabs. Fire-and-forget — failures show as a toast but don't
        // block the BroadcastChannel fanout that already succeeded.
        const lanEndpoint = Prefs.get("lan_endpoint", "");
        if (lanEndpoint) {
          (async () => {
            try {
              const fd = new FormData();
              fd.append("file", blob, name);
              // Iter 281: send the sender-side SHA-256 as a request
              // header so cv2 can verify the bytes that landed match
              // what was sent. cv2 echoes back X-Content-SHA256-Match;
              // we warn on "false" (real corruption / truncation).
              const _headers = {};
              if (shaHex) _headers["X-Content-SHA256"] = shaHex;
              const r = await fetch(lanEndpoint + "upload", {
                method: "POST", body: fd, headers: _headers,
              });
              if (r.ok) {
                // Iter 281: check verification result from cv2.
                try {
                  const matchHdr = r.headers.get("x-content-sha256-match");
                  if (matchHdr === "false") {
                    Toasts.push("⚠ LAN beam hash mismatch on "
                                + name + " (HTTP transit corruption)",
                                "#ff7c8a", 3500);
                  }
                } catch (_) {}
                // Iter 233: read Content-Location and resolve against
                // the POST URL so the result is a fully-qualified
                // share URL regardless of whether the endpoint is a
                // LAN IP, ngrok tunnel, or cloudflared host. Then
                // copy to clipboard so the user can paste anywhere.
                let shareUrl = null;
                try {
                  const loc = r.headers.get("content-location");
                  if (loc) shareUrl = new URL(loc, lanEndpoint).toString();
                } catch (_) {}
                if (shareUrl) {
                  try {
                    await navigator.clipboard.writeText(shareUrl);
                    Toasts.push("share URL copied: " +
                                shareUrl.replace(/^https?:\/\//, ""),
                                "#a0ff7c", 2200);
                  } catch (_) {
                    Toasts.push("LAN beam ok: " + shareUrl,
                                "#a0ff7c", 2000);
                  }
                } else {
                  Toasts.push("LAN beam: " + name + " -> " + lanEndpoint,
                              "#a0ff7c", 1800);
                }
              } else {
                Toasts.push("LAN beam failed (" + r.status + ")",
                            "#ff7c8a", 1800);
              }
            } catch (err) {
              Toasts.push("LAN beam unreachable: " + lanEndpoint,
                          "#ff7c8a", 1800);
            }
          })();
        }
        // FX: arc from the pointer (or source-row mid as fallback) out
        // to the top-right corner so the user sees the file physically
        // leave the canvas toward 'other tabs out there'.
        // Iter 266: in ORBIT/TOPO modes the FILES source-rect coords
        // are off-screen, so the arc would start from nowhere. Fall
        // back to the projected 3D source-cluster center in that case
        // — parallels the inbound 3D pulse (Iter 257) so outbound and
        // inbound now both read in 3D.
        const _r = Files.sourceRect();
        const _src = CLUSTER_DEFS.find(c => c.name === "source");
        const _in3D = MODES[modeIdx] === "ORBIT"
                   || MODES[modeIdx] === "TOPO";
        let fromX, fromY;
        if (hitPos) {
          fromX = hitPos.x; fromY = hitPos.y;
        } else if (_in3D && _src && _src._x != null && _src._y != null) {
          fromX = _src._x; fromY = _src._y;
        } else {
          fromX = (_r.x1 + _r.x2) / 2;
          fromY = (_r.y1 + _r.y2) / 2;
        }
        BeamFX.emit({
          fromX, fromY,
          toX: W - 40, toY: 40,
          label: name.slice(0, 20),
          dir: "out",
        });
        // Iter 229: include peer count in the toast so the user knows
        // if the beam went somewhere or into the void.
        const peers = _beamPeerCount();
        const peerSuffix = peers > 0
          ? " (-> " + peers + " tab" + (peers === 1 ? "" : "s") + ")"
          : " (no other tabs heard)";
        // Iter 415: also surface payload size in the beam-out toast so
        // the user sees how much they just pushed (parity w/ dispatch
        // / trash / undo / import byte-context toasts).
        const _beamBytes = (blob && blob.size)
          || (buf && buf.byteLength)
          || 0;
        const _beamBsz = _beamBytes > 0
          ? "  ·  " + formatSize(_beamBytes)
          : "";
        Toasts.push("beam out: " + name + peerSuffix + _beamBsz,
                    peers > 0 ? "#7cd6ff" : "#ffd07c", 1700);
        SFX.click();
        // Iter 213: also log the outbound beam to ActivityLog so 'sent
        // X to another tab' shows up in the L history overlay.
        try {
          ActivityLog.push("source", "(beam-out)", [name], "move");
        } catch (e) { /* logging is best-effort */ }
        // Iter 211: if a grab was in flight we just consumed it via B
        // — cancel the grab so the carry chip doesn't sit on screen
        // waiting for a release. Tag set is also cleared (matches the
        // normal dispatch cleanup convention).
        if (Files.grab && Files.grab.from
            && Files.grab.from.name === "source"
            && Files.grab.file === name) {
          Files.grab = null;
          Files.tagged.clear();
        }
      } catch (err) {
        Toasts.push("beam out failed: " + (err && err.message || err),
                    "#ff7c8a", 1800);
        SFX.click();
      }
    })();
  }
  else if (k === "k") {
    // Iter 205: SCREENSHOT TO SOURCE — save the current canvas as a PNG
    // and drop it into source so the user can tag/lock/flick it like any
    // other file. In demo mode (no FSA workspace) the filename is added
    // to the in-memory cluster only; with a workspace, the PNG hits disk
    // via the existing importBlobToSource pipeline.
    //
    // Iter 244: in PAINT mode, save just the brush strokes onto a
    // transparent layer named paint_<ts>.png. Parity with cv2 Iter 234,
    // which writes the bare paint backing layer. The camera feed,
    // palette swatches, cursor preview, mode legend, and HUD chrome
    // are all omitted so the result is a clean, reusable stroke
    // artifact instead of a full-viewport screenshot.
    // Iter 253: PAINT branch delegates to _savePaintLayerToSource so
    // the K key and the palm-clear auto-save (Paint.update) share a
    // single PNG-export code path. Non-PAINT modes keep the full-
    // viewport screenshot behaviour (camera + HUD baked in).
    const isPaintMode = MODES[modeIdx] === "PAINT";
    const hasStrokes = isPaintMode && Paint.strokes.some(s => s.length >= 2);
    if (isPaintMode && hasStrokes) {
      _savePaintLayerToSource("saved");
      SFX.click();
      return;
    }
    // Iter 490: explicit hint when K fires in PAINT with no strokes
    // so the fallthrough to full-viewport screenshot reads as
    // intentional ('no strokes — saved full canvas instead' rather
    // than user wondering why paint_X.png didn't appear). Pre-toast
    // the hint; the actual saved toast still follows below.
    if (isPaintMode && !hasStrokes) {
      Toasts.push("K: no paint strokes — saving full canvas",
                  "#888", 1500);
    }
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    const name = "screenshot_" + stamp + ".png";
    canvas.toBlob(async (blob) => {
      if (!blob) {
        Toasts.push("screenshot failed (toBlob null)", "#ff7c8a", 1500);
        SFX.click(); return;
      }
      const src = CLUSTER_DEFS.find(c => c.name === "source");
      if (!WS.handle) {
        // Demo mode: register filename in source only — no disk write.
        if (src && !src.files.includes(name)) {
          src.files.push(name);
          // Synthesize a meta entry so age brightness + timeline strip
          // place the new file at "now" instead of treating it as undated.
          _META.set("source/" + name,
                    { size: blob.size, mtime: Date.now() });
        }
        Files.applySort();
        // Iter 394: include the written byte size in K-save toast.
        Toasts.push("saved (demo) " + name
                    + " (" + formatSize(blob.size) + ")",
                    "#a0ff7c", 1500);
        SFX.click();
        // Iter 262: BEAM-in-style arrival flash + autoscroll so the
        // user sees WHERE the screenshot landed in source instead of
        // silently appending it (potentially off-screen).
        try { _flashRecvRow(name); } catch (_) {}
        try { _autoScrollSourceTo(name); } catch (_) {}
        return;
      }
      const f = new File([blob], name, { type: "image/png" });
      const final = await importBlobToSource(f).catch(() => null);
      if (final) {
        if (src && !src.files.includes(final)) src.files.push(final);
        Files.applySort();
        if (Orbit.initialized) Orbit.rebuildNodes();
        if (Topo.initialized)  Topo.rebuildNodes();
        Toasts.push("saved " + final
                    + " (" + formatSize(blob.size) + ")",
                    "#a0ff7c", 1500);
        SFX.click();
        try { _flashRecvRow(final); } catch (_) {}
        try { _autoScrollSourceTo(final); } catch (_) {}
      } else {
        Toasts.push("screenshot save failed", "#ff7c8a", 1500);
        SFX.click();
      }
    }, "image/png");
  }
  else if (k === "-" || k === "_") {
    // Iter 302: delete the hovered (or last-created) custom cluster
    // IF it's empty. Non-empty clusters warn — the user has to clear
    // them first by pinch-grabbing the files out. Keeps the destructive
    // action from silently dropping the user's work. Stock clusters
    // (no _customRect) are never deletable through this path.
    if (modeIdx !== 0) {
      Toasts.push("cluster-delete: switch to FILES mode first",
                  "#888", 1100);
      SFX.click(); return;
    }
    // Find a custom cluster under any pointer (hand tip or mouse);
    // fall back to the most recently appended custom one.
    const ptrs = [];
    for (const p of (_LAST_HAND_PTRS || [])) ptrs.push(p);
    if (Mouse.pos) ptrs.push(Mouse.pos);
    let victim = null;
    for (const p of ptrs) {
      for (const z of Files.zoneRects()) {
        if (!z.cluster._customRect) continue;
        if (p.x >= z.x1 && p.x <= z.x2
            && p.y >= z.y1 && p.y <= z.y2) {
          victim = z.cluster;
          break;
        }
      }
      if (victim) break;
    }
    if (!victim) {
      for (let i = CLUSTER_DEFS.length - 1; i >= 0; i--) {
        if (CLUSTER_DEFS[i]._customRect) { victim = CLUSTER_DEFS[i]; break; }
      }
    }
    if (!victim) {
      Toasts.push("cluster-delete: no custom clusters to remove",
                  "#888", 1300);
      SFX.click(); return;
    }
    if (victim.files && victim.files.length) {
      // Iter 309: Shift+- (e.key === "_") force-deletes by moving
      // contents to trash first. Plain '-' still refuses so a stray
      // press doesn't sweep work into the bin without confirmation.
      if (e.key === "_") {
        const trash = CLUSTER_DEFS.find(c => c.kind === "trash");
        const batch = victim.files.slice();
        // Iter 402: capture batch bytes BEFORE the move loop so the
        // confirmation toast can report how much actually hit trash
        // (parity w/ cv2 402). Uses cached _META entries so this is
        // O(N) over the batch with no disk hits.
        let _batchBytes = 0;
        let _batchHasSize = false;
        for (const _bf of batch) {
          const _bm = _META.get(victim.name + "/" + _bf);
          if (_bm && _bm.size != null) {
            _batchBytes += _bm.size;
            _batchHasSize = true;
          }
        }
        for (const f of batch) {
          victim.files = victim.files.filter(x => x !== f);
          if (trash && !trash.files.includes(f)) trash.files.push(f);
        }
        if (trash) {
          ActivityLog.push(victim.name, "trash", batch, "trash");
          UndoStack.push(victim, trash, batch, "trash");
          DeltaBadges.push(victim, -batch.length);
          DeltaBadges.push(trash, +batch.length);
          if (WS.handle) {
            enqueueOp("force-delete-cluster", async () => {
              for (const f of batch) {
                try { await realTrash(victim.name, f); }
                catch (_) {}
              }
            });
          }
        }
        const _bsz = _batchHasSize ? ", " + formatSize(_batchBytes) : "";
        Toasts.push("force-removed " + victim.name + " ("
                    + batch.length + _bsz + " -> trash, Z to undo)",
                    "#ff7c8a", 2400);
      } else {
        // Iter 401: include total bytes so user sees how much would
        // hit the trash if they confirm with Shift+- (parity w/ cv2).
        let _szSuffix = "";
        try {
          const _vb = clusterTotalBytes(victim);
          if (_vb != null) _szSuffix = ", " + formatSize(_vb);
        } catch (_) {}
        Toasts.push("'" + victim.name + "' has "
                    + victim.files.length
                    + " file(s)" + _szSuffix
                    + " — Shift+- to force-delete (to trash)",
                    "#ffd07c", 2600);
        SFX.click(); return;
      }
    }
    // Iter 383: burst + shockwave at the victim's rect center before
    // splicing — mirrors the Iter 382 creation FX so the cluster's
    // lifecycle bookends visually. Cluster color for empty delete,
    // red for force-delete to telegraph the destructive intent.
    try {
      const _rc = victim._customRect;
      if (_rc) {
        const _cx = (_rc.x1 + _rc.x2) / 2;
        const _cy = (_rc.y1 + _rc.y2) / 2;
        const _r1 = Math.max(60, Math.min(180,
          Math.max(_rc.x2 - _rc.x1, _rc.y2 - _rc.y1) / 2));
        const _delCol = (e.key === "_") ? "#ff7c8a" : victim.color;
        Particles.burst(_cx, _cy, _delCol, 24);
        Shockwave.push(_cx, _cy, _delCol,
          { r1: _r1, life: 560, width: 2.5 });
      }
    } catch (_) { /* never block delete on FX failure */ }
    const idx = CLUSTER_DEFS.indexOf(victim);
    if (idx >= 0) CLUSTER_DEFS.splice(idx, 1);
    _persistUserClusters();
    Toasts.push("removed " + victim.name, victim.color, 1500);
    SFX.click();
    return;
  }
  else if (k === "+" || k === "=") {
    // Iter 298: arm CLUSTER-DRAW mode. Next mouse drag in FILES mode
    // defines a custom drop zone that gets added to CLUSTER_DEFS
    // with a _customRect so zoneRects honors the drawn position.
    // ESC clears the armed state without drawing.
    if (modeIdx !== 0) {
      Toasts.push("cluster-draw: switch to FILES mode first",
                  "#888", 1100);
      SFX.click(); return;
    }
    // Iter 447: mid-draw + press should CANCEL the in-flight rect,
    // not silently flip armed off while leaving the release to still
    // commit the already-drawn rectangle. Three-state machine:
    // drawing → cancel, armed → disarm, idle → arm. Parity w/ cv2.
    if (ClusterDraw.drawing) {
      ClusterDraw.drawing = false;
      ClusterDraw.armed = false;
      ClusterDraw.start = null;
      ClusterDraw.end = null;
      ClusterDraw.drawingHand = null;
      Toasts.push("cluster-draw cancelled", "#888", 900);
    } else {
      ClusterDraw.armed = !ClusterDraw.armed;
      if (ClusterDraw.armed) {
        Toasts.push("cluster-draw armed - drag a rect (ESC cancels)",
                    "#ff7cd6", 2200);
      } else {
        Toasts.push("cluster-draw off", "#888", 900);
      }
    }
    SFX.click();
    return;
  }
  else if (k === "*") {
    // Iter 272: PIN / UNPIN hovered source file. Pinned files float
    // to the top of source regardless of sort mode, with a small ★
    // glyph on the right edge. Pointer-first; fall back to first
    // tagged or first visible row so * works without hand tracking.
    if (modeIdx !== 0) {
      Toasts.push("pin: switch to FILES mode first", "#888", 1100);
      SFX.click(); return;
    }
    const hit = _pointerOrFallback({
      sourceOnly: true, fallbackTagged: true, fallbackVisible: true,
    });
    if (!hit) {
      Toasts.push("pin: source is empty", "#888", 1100);
      SFX.click(); return;
    }
    // Iter 463: also append the file's size to the pin/unpin toast so
    // the user sees "what I just pinned" with weight context. Helps
    // recall ("oh that 4 MB log") and parity-extends the byte-context
    // arc to the pin toast layer. Quiet skip when _META missing.
    const _pinMeta = _META.get("source/" + hit.file);
    const _pinSz = (_pinMeta && _pinMeta.size != null)
      ? "  (" + formatSize(_pinMeta.size) + ")" : "";
    if (Files.pinned.has(hit.file)) {
      Files.pinned.delete(hit.file);
      // Iter 391: include total-pinned count so a user batch-pinning
      // sees the count climb (or drop) without scanning the source
      // header pin chip. Parity w/ cv2 391.
      const _t = Files.pinned.size;
      Toasts.push(_t
        ? "unpinned '" + hit.file + "'" + _pinSz + " (" + _t + " total)"
        : "unpinned '" + hit.file + "'" + _pinSz,
        "#888", 1200);
    } else {
      Files.pinned.add(hit.file);
      Toasts.push("pinned '" + hit.file + "'" + _pinSz + " to top ("
                  + Files.pinned.size + " total)",
                  "#ffd07c", 1200);
    }
    Prefs.set("pinned", [...Files.pinned]);
    Files.applySort();
    SFX.click();
    return;
  }
  else if (k === "y") {
    // Iter 200: FILE LOCK — toggle protection on the source file under
    // any pointer. Locked files refuse the pinch grab so a stray hand
    // can't fling them; press Y again to unlock.
    if (modeIdx !== 0) {
      Toasts.push("lock: switch to FILES mode first", "#888", 1100);
      SFX.click(); return;
    }
    // Iter 226: pointer first, then fall back to tagged or first
    // visible source row so Y is keyboard-friendly for remote sessions.
    const hit = _pointerOrFallback({
      sourceOnly: true, fallbackTagged: true, fallbackVisible: true,
    });
    if (!hit) {
      Toasts.push("lock: source is empty", "#888", 1100);
      SFX.click(); return;
    }
    // Iter 217: update the persistent override sets so the Y press
    // survives a reload. State machine:
    //   was locked   -> goal unlock. Drop from manuallyLocked; if the
    //                    heuristic would re-lock, add to manuallyUnlocked.
    //   was unlocked -> goal lock. Drop from manuallyUnlocked; if the
    //                    heuristic wouldn't auto-lock, add to manuallyLocked.
    const name = hit.file;
    const dot = name.lastIndexOf(".");
    const ext = dot >= 0 ? name.slice(dot).toLowerCase() : "";
    const sens = SENSITIVE_EXTENSIONS.has(ext);
    const wasLocked = Files.locked.has(name);
    // Iter 464: append file size to the lock/unlock toast so the user
    // sees what they just protected with weight context (parallel to
    // Iter 463 pin toast). Quiet skip on missing _META.
    const _lkMeta = _META.get("source/" + name);
    const _lkSz = (_lkMeta && _lkMeta.size != null)
      ? "  (" + formatSize(_lkMeta.size) + ")" : "";
    if (wasLocked) {
      Files.manuallyLocked.delete(name);
      if (sens) Files.manuallyUnlocked.add(name);
      Files.locked.delete(name);
      // Iter 392: include current locked-total so batch-locking
      // surfaces the running count (parity w/ Iter 391 pin pattern).
      const _t = Files.locked.size;
      Toasts.push(_t
        ? "unlocked '" + name + "'" + _lkSz + " (" + _t + " total)"
        : "unlocked '" + name + "'" + _lkSz,
        "#7cd6ff", 1200);
    } else {
      Files.manuallyUnlocked.delete(name);
      if (!sens) Files.manuallyLocked.add(name);
      Files.locked.add(name);
      Toasts.push("locked '" + name + "'" + _lkSz + " ("
                  + Files.locked.size + " total)",
                  "#ffd07c", 1200);
    }
    // Persist so the next page load honours this Y press.
    Prefs.set("manually_locked",   [...Files.manuallyLocked].sort());
    Prefs.set("manually_unlocked", [...Files.manuallyUnlocked].sort());
    SFX.click();
  }
  else if (k === "a") {
    // Iter 184: AUTO-SORT (parity w/ cv2 Iter 183). One keystroke flows
    // every source file to its highest-affinity cluster in a staggered
    // visual cascade. Files with no affinity stay in source. Groups by
    // destination so each destination becomes one UndoStack entry —
    // Z reverses one group, Shift+Z reverses the whole sort in one go.
    if (modeIdx !== 0) {
      Toasts.push("auto-sort: switch to FILES mode first", "#888", 1100);
      SFX.click(); return;
    }
    const src = CLUSTER_DEFS.find(c => c.name === "source");
    if (!src || !src.files.length) {
      Toasts.push("auto-sort: source already empty", "#888", 1100);
      SFX.click(); return;
    }
    // Iter 264: Shift+A = DRY RUN. Compute the plan, stash it for
    // the renderer, but do NOT commit. User confirms with a plain A
    // (which falls through to the normal path below) or cancels with
    // ESC. Lets users see WHERE files will land before triggering a
    // bulk dispatch they'd then need to undo.
    if (e.shiftKey) {
      const dryPlan = new Map();
      let dryLocked = 0, drySkipped = 0;
      for (const f of src.files) {
        if (Files.locked.has(f)) { dryLocked++; continue; }
        const sug = Files.suggestTarget(f, src);
        if (!sug) { drySkipped++; continue; }
        dryPlan.set(f, sug);
      }
      Files._dryRunPlan = dryPlan;
      Files._dryRunUntil = performance.now() + Files.DRY_RUN_LIFE_MS;
      const parts = [];
      if (dryLocked) parts.push(dryLocked + " locked");
      if (drySkipped) parts.push(drySkipped + " no affinity");
      const tail = parts.length ? " (" + parts.join(", ") + ")" : "";
      // Iter 417: byte total of the planned moves (same byte-context
      // arc as post-commit Iter 406). Pre-summed from _META so size
      // info is available even before the dispatch resolves on disk.
      let _dryBytes = 0;
      let _dryBytesOK = true;
      for (const _f of dryPlan.keys()) {
        const _m = _META.get("source/" + _f);
        if (_m && _m.size != null) _dryBytes += _m.size;
        else { _dryBytesOK = false; break; }
      }
      const _dryBsz = (_dryBytesOK && _dryBytes > 0)
        ? ", " + formatSize(_dryBytes)
        : "";
      Toasts.push(
        "auto-sort dry-run: " + dryPlan.size + " would move" + _dryBsz
        + tail + "  (A to confirm, ESC to cancel)",
        "#7cd6ff", Math.min(4000, Files.DRY_RUN_LIFE_MS - 200));
      SFX.click();
      return;
    }
    // Plain A: clear any pending dry-run plan since we're about to
    // commit the real thing — keeps the preview lines from lingering
    // over the cascade animation.
    Files._dryRunPlan = null;
    Files._dryRunUntil = 0;
    // file -> destination cluster (or null = no affinity, leave in source)
    // Iter 202: AUTO-SORT respects FILE LOCKs. Without this filter the A
    // key would bypass the protection that Iter 200 wires into manual
    // pinch grabs.
    const plan = new Map();
    let skipped = 0;
    let lockedN = 0;
    for (const f of src.files) {
      if (Files.locked.has(f)) { lockedN++; continue; }
      const sug = Files.suggestTarget(f, src);
      if (!sug) { skipped++; continue; }
      plan.set(f, sug);
    }
    if (!plan.size) {
      const parts = [];
      if (skipped) parts.push(skipped + " kept");
      if (lockedN) parts.push(lockedN + " locked");
      const detail = parts.length ? " (" + parts.join(", ") + ")" : "";
      Toasts.push("auto-sort: no affinity match" + detail, "#888", 1300);
      SFX.click(); return;
    }
    // Group files by destination so each dst becomes one undo entry.
    const byDst = new Map();
    for (const [f, dst] of plan) {
      if (!byDst.has(dst)) byDst.set(dst, []);
      byDst.get(dst).push(f);
    }
    const srcRect = Files.sourceRect();
    const fromX = (srcRect.x1 + srcRect.x2) / 2;
    const fromY = (srcRect.y1 + srcRect.y2) / 2;
    const zones = Files.zoneRects();
    let i = 0;
    let totalMoved = 0;
    // Iter 406: sum bytes across the whole auto-sort pass so the
    // summary toast can report the total volume that just flew. Pre-
    // loop accumulation since _metaTransferOnMove rekeys the entry
    // mid-iteration.
    let totalBytes = 0;
    let totalBytesOK = true;
    for (const [, batch] of byDst) {
      for (const f of batch) {
        const m = _META.get(src.name + "/" + f);
        if (m && m.size != null) totalBytes += m.size;
        else { totalBytesOK = false; break; }
      }
      if (!totalBytesOK) break;
    }
    for (const [dst, batch] of byDst) {
      // Visual move + UndoStack push (matches the regular dispatch path)
      for (const f of batch) {
        src.files = src.files.filter(x => x !== f);
        if (!dst.files.includes(f)) dst.files.push(f);
        _metaTransferOnMove(src, dst, f);
      }
      ActivityLog.push(src.name, dst.name, batch, "move");
      UndoStack.push(src, dst, batch, "move");
      Pulses.push(src, dst);
      Stats.bump("move", batch.length);
      DeltaBadges.push(src, -batch.length);
      DeltaBadges.push(dst, +batch.length);
      // Per-group flight + shockwave so the eye sees a cascade rather
      // than a teleport — stagger life so they don't all land at once.
      const zone = zones.find(z => z.cluster === dst);
      if (zone) {
        const dcx = (zone.x1 + zone.x2) / 2;
        const dcy = (zone.y1 + zone.y2) / 2;
        // Stagger lifetime in ms so flights trail apart as a wave.
        // Flights.push expects ms (it does `opts.life || 420`).
        const life = 550 + 100 * i;
        Flights.push({
          file: batch.length === 1 ? batch[0] : (batch.length + " files"),
          color: dst.color,
          x: fromX, y: fromY, tx: dcx, ty: dcy,
          life,
        });
        Shockwave.push(dcx, dcy, dst.color);
        Particles.burst(dcx, dcy, dst.color, 18 + 4 * batch.length, null);
      }
      // Real FS move when a workspace is attached.
      if (WS.handle) enqueueOp("auto-sort", async () => {
        for (const f of batch) {
          try { await realMove(src.name, dst.name, f); } catch (e) {}
        }
      });
      flashCluster(dst, 900);
      totalMoved += batch.length;
      i++;
    }
    SFX.drop(totalMoved);
    const tailParts = [];
    if (skipped) tailParts.push(skipped + " kept");
    if (lockedN) tailParts.push(lockedN + " locked");
    // Iter 406: include total bytes when the pre-loop scan got a
    // complete size for every moved file. Skipped on partial coverage
    // (rather than under-reporting) since auto-sort is high-volume
    // and a wrong number reads worse than no number.
    const _byteSuffix = (totalBytesOK && totalBytes > 0)
      ? " (" + formatSize(totalBytes) + ")"
      : "";
    Toasts.push(
      "auto-sort: " + totalMoved + " moved" + _byteSuffix +
      (tailParts.length ? ", " + tailParts.join(", ") : "") +
      "  (Z = undo group, Shift+Z = undo all)",
      "#7cd6ff", 2000);
    if (Orbit.initialized) Orbit.rebuildNodes();
    if (Topo.initialized)  Topo.rebuildNodes();
  }
  else if (k === "t") {
    // Iter 175: tag/untag hovered source file for batch dispatch.
    // Only source rows are tag-eligible (the dispatch logic assumes a
    // single source cluster, mirroring how desktop file managers handle
    // multi-select across folders).
    // Iter 176: Shift+T = tag ALL currently visible source files (honors
    // the F filter). Press again to clear them.
    if (modeIdx !== 0) {
      Toasts.push("tag: switch to FILES mode first", "#888", 1100);
      SFX.click(); return;
    }
    if (e.shiftKey) {
      const src = CLUSTER_DEFS.find(c => c.name === "source");
      const visible = Files.visibleSourceFiles(src);
      // If every visible file is already tagged, the second press clears.
      const allTagged = visible.length && visible.every(f => Files.tagged.has(f));
      // Iter 422: track newly-tagged files in this Shift+T pass so the
      // toast can report bytes (parity w/ lasso commit Iter 421 + cv2).
      const newlyShiftT = [];
      if (allTagged) {
        for (const f of visible) Files.tagged.delete(f);
      } else {
        for (const f of visible) {
          if (!Files.tagged.has(f)) newlyShiftT.push(f);
          Files.tagged.add(f);
        }
      }
      const n = Files.tagged.size;
      let _stBsfx = "";
      if (!allTagged && newlyShiftT.length) {
        let _b = 0, _ok = true;
        for (const _f of newlyShiftT) {
          const _m = _META.get(src.name + "/" + _f);
          if (_m && _m.size != null) _b += _m.size;
          else { _ok = false; break; }
        }
        if (_ok && _b > 0) _stBsfx = ", " + formatSize(_b);
      }
      Toasts.push(allTagged ? "tags cleared from visible (" + visible.length + ")"
                            : "tagged " + visible.length + " visible"
                              + _stBsfx + " (total " + n + ")",
                  "#7cd6ff", 1200);
      SFX.click();
      return;
    }
    // Iter 226: pointer first; if none, tag the first UNTAGGED visible
    // source row so repeated T presses without a pointer tag sequentially
    // (rather than thrashing one row in and out of the set).
    let hit = null;
    const ptrs2 = [];
    for (const p of (_LAST_HAND_PTRS || [])) ptrs2.push(p);
    if (Mouse.pos) ptrs2.push(Mouse.pos);
    for (const p of ptrs2) {
      const h = Files.hitTest(p);
      if (h) { hit = h; break; }
    }
    if (!hit) {
      const src = CLUSTER_DEFS.find(c => c.name === "source");
      if (src) {
        const visible = Files.visibleSourceFiles(src);
        const pick = visible.find(f => !Files.tagged.has(f)) || null;
        if (pick) hit = { file: pick, from: src };
      }
      if (!hit) {
        Toasts.push("tag: source is empty (Shift+T = all visible)",
                    "#888", 1300);
        SFX.click(); return;
      }
    }
    if (hit.from.name !== "source") {
      Toasts.push("tag: source files only", "#888", 1100);
      SFX.click(); return;
    }
    // Iter 465: name the file + include size + show running total —
    // mirrors the pin/lock toast shape (Iter 463/464) so all three
    // single-row toggles read consistently. Previously "1 file tagged"
    // was vague — couldn't tell WHICH file flipped on a multi-hover
    // session and didn't carry weight context.
    const _wasTagged = Files.tagged.has(hit.file);
    if (_wasTagged) Files.tagged.delete(hit.file);
    else Files.tagged.add(hit.file);
    const _tgMeta = _META.get("source/" + hit.file);
    const _tgSz = (_tgMeta && _tgMeta.size != null)
      ? "  (" + formatSize(_tgMeta.size) + ")" : "";
    const _verb = _wasTagged ? "untagged" : "tagged";
    const n = Files.tagged.size;
    Toasts.push(_verb + " '" + hit.file + "'" + _tgSz
                + " (total " + n + ")",
                "#7cd6ff", 1100);
    SFX.click();
  }
  else if (k === "n") {
    // Iter 174: download hovered file to OS Downloads. Pairs with the
    // pinch+flick-to-bottom-edge gesture for keyboard parity.
    // Iter 176: honors the tag set — if the hovered file is tagged
    // (or there are tags but we hit empty space and at least one tag is
    // present), download the whole batch in turn.
    if (modeIdx !== 0) {
      Toasts.push("download: switch to FILES mode first", "#888", 1100);
      SFX.click();
      return;
    }
    const ptrs = [];
    for (const p of (_LAST_HAND_PTRS || [])) ptrs.push(p);
    if (Mouse.pos) ptrs.push(Mouse.pos);
    let hit = null;
    for (const p of ptrs) {
      hit = Files.hitTest(p);
      if (hit) break;
    }
    // Decide which files to send: hovered alone, OR the tag batch if
    // hovered is tagged, OR fall back to the tag batch when there's no
    // hover but tags exist.
    // Iter 227: also fall back to first visible source row so download
    // is keyboard-only viable.
    const src = CLUSTER_DEFS.find(c => c.name === "source");
    let batch = [];
    let fromCluster = null;
    if (hit && hit.from.name === "source" && Files.tagged.has(hit.file)) {
      batch = [...Files.tagged]; fromCluster = src;
    } else if (hit) {
      batch = [hit.file]; fromCluster = hit.from;
    } else if (Files.tagged.size) {
      batch = [...Files.tagged]; fromCluster = src;
    } else if (src) {
      const visible = Files.visibleSourceFiles(src);
      if (visible.length) { batch = [visible[0]]; fromCluster = src; }
    }
    if (!batch.length) {
      Toasts.push("download: source is empty (or tag with T)",
                  "#888", 1300);
      SFX.click();
      return;
    }
    // Iter 423: when downloading a batch, suppress per-file toasts
    // and fire a single summary instead (per-file would stack into
    // an unreadable 5-toast column on a tagged batch download).
    const _isBatch = batch.length > 1;
    let _dlTotal = 0;
    let _dlOK = 0;
    for (const f of batch) {
      const sz = await downloadFile(fromCluster, f,
                                    _isBatch ? { quiet: true } : undefined);
      if (sz != null) { _dlTotal += sz; _dlOK++; }
    }
    if (_isBatch && _dlOK > 0) {
      Toasts.push("downloaded " + _dlOK + " of " + batch.length
                  + "  ·  " + formatSize(_dlTotal),
                  "#a0ff7c", 1800);
    }
    SFX.click();
  }
  else if (k === "c") {
    // Iter 173: copy hovered file CONTENT to the system clipboard.
    // Text -> clipboard string. Image -> clipboard image (browsers that
    // support ClipboardItem with PNG/JPEG). Anything else falls back to
    // copying the filename so something useful lands on the clipboard.
    if (modeIdx !== 0) {
      Toasts.push("copy: switch to FILES mode first", "#888", 1100);
      SFX.click();
      return;
    }
    // Iter 227: pointer first; fall back to tagged set / first visible
    // source row so C works keyboard-only.
    const hit = _pointerOrFallback({
      sourceOnly: false, fallbackTagged: true, fallbackVisible: true,
    });
    if (!hit) {
      Toasts.push("copy: source is empty (or tag with T)", "#888", 1300);
      SFX.click();
      return;
    }
    const { from: cluster, file } = hit;
    if (!WS.handle || !WS.subs[cluster.name]) {
      try { await navigator.clipboard.writeText(file); } catch {}
      // Iter 494: ellipsis on truncation (parity w/ Iter 493 auto-
      // lock toast pattern; previously the hard 28-char slice left
      // long names like "veryLongFileNameWithoutAnExtens" looking
      // arbitrarily chopped). Same fix on the binary branch below.
      const _shN = file.length > 38
        ? file.slice(0, 37) + "…" : file;
      Toasts.push("copied filename (no workspace): " + _shN,
                  "#ffd07c", 1500);
      SFX.click();
      return;
    }
    try {
      const fh = await WS.subs[cluster.name].getFileHandle(file);
      const f = await fh.getFile();
      const ext = (file.includes(".") ? file.split(".").pop() : "").toLowerCase();
      const IMG_EXT = new Set(["png", "jpg", "jpeg", "gif", "webp", "bmp"]);
      const TEXT_EXT = new Set([
        "txt", "md", "py", "js", "ts", "tsx", "jsx", "json", "yaml", "yml",
        "csv", "html", "css", "log", "xml", "sh", "bat", "ini", "toml",
        "rs", "go", "java", "c", "cpp", "h", "hpp", "rb", "php"]);
      if (IMG_EXT.has(ext) && navigator.clipboard && window.ClipboardItem) {
        const item = new ClipboardItem({ [f.type || "image/png"]: f });
        await navigator.clipboard.write([item]);
        // Iter 424: byte size on the image copy toast for consistency
        // with the text-copy branch above (which already reports size).
        Toasts.push("copied image: " + file
                    + "  ·  " + formatSize(f.size),
                    "#a0ff7c", 1500);
      } else if (TEXT_EXT.has(ext) || (f.type && f.type.startsWith("text/"))) {
        // Cap at 1 MB so we don't try to flush a multi-meg log into the
        // OS clipboard.
        const slice = f.size > 1_000_000 ? f.slice(0, 1_000_000) : f;
        const txt = await slice.text();
        await navigator.clipboard.writeText(txt);
        Toasts.push("copied " + formatSize(slice.size) + " of " + file,
                    "#a0ff7c", 1500);
      } else {
        await navigator.clipboard.writeText(file);
        // Iter 494: ellipsis on truncation (see no-workspace branch above).
        const _shB = file.length > 38
          ? file.slice(0, 37) + "…" : file;
        Toasts.push("copied filename (binary): " + _shB,
                    "#ffd07c", 1500);
      }
    } catch (err) {
      Toasts.push("copy failed: " + (err.message || err), "#ff7c8a", 2200);
    }
    SFX.click();
  }
  else if (k === "p") {
    // Privacy overlay (canonical key). Was aliased on 'F' pre-Iter 170.
    // Iter 486: when enabling privacy also disables a previously-on
    // iron overlay (they're mutually exclusive), surface that in the
    // toast so the swap isn't silent. Same fix mirrored to I below.
    const _wasIron = Face.iron;
    Face.privacy = !Face.privacy;
    if (Face.privacy) { Face.iron = false; await ensureFaceLm(); }
    Prefs.set("face_privacy", Face.privacy);
    Prefs.set("face_iron", Face.iron);
    const _ironOff = _wasIron && !Face.iron;
    Toasts.push("privacy: " + (Face.privacy ? "on" : "off")
                + (_ironOff ? "  (iron-man off)" : ""),
                "#7cd6ff", 900);
    SFX.click();
  }
  else if (k === "i") {
    // Iter 486: same mutual-exclusion surfacing as P above.
    const _wasPriv = Face.privacy;
    Face.iron = !Face.iron;
    if (Face.iron) { Face.privacy = false; await ensureFaceLm(); }
    Prefs.set("face_iron", Face.iron);
    Prefs.set("face_privacy", Face.privacy);
    const _privOff = _wasPriv && !Face.privacy;
    Toasts.push("iron-man: " + (Face.iron ? "on" : "off")
                + (_privOff ? "  (privacy off)" : ""),
                "#7cd6ff", 900);
    SFX.click();
  }
  else if (k === "s" && e.shiftKey) {
    // Iter 179: Shift+S = share the hovered file via the OS share sheet
    // (navigator.share). Falls back to download when the API isn't
    // available — handy on desktop Firefox / older browsers.
    if (modeIdx !== 0) {
      Toasts.push("share: switch to FILES mode first", "#888", 1100);
      SFX.click();
      return;
    }
    // Iter 227: pointer first; fall back to tagged / first visible
    // source so share works keyboard-only.
    const hit = _pointerOrFallback({
      sourceOnly: false, fallbackTagged: true, fallbackVisible: true,
    });
    if (!hit) {
      Toasts.push("share: source is empty (or tag with T)", "#888", 1300);
      SFX.click();
      return;
    }
    if (!WS.handle || !WS.subs[hit.from.name]) {
      Toasts.push("share: open a workspace first (press O)", "#ffd07c", 1500);
      SFX.click();
      return;
    }
    try {
      const fh = await WS.subs[hit.from.name].getFileHandle(hit.file);
      const f = await fh.getFile();
      const data = { files: [f], title: hit.file };
      if (navigator.canShare && navigator.canShare(data)) {
        try {
          await navigator.share(data);
          // Iter 470: include payload size so user sees what just
          // went out via the OS share sheet — matches download / beam
          // / copy byte-context (Iter 423/415/424).
          const _shsz = (f && f.size != null)
            ? "  ·  " + formatSize(f.size) : "";
          Toasts.push("shared: " + hit.file + _shsz,
                      "#a0ff7c", 1500);
        } catch (err) {
          // User cancelled the share sheet is also an AbortError; treat
          // that quietly. Other errors get surfaced.
          if (err && err.name !== "AbortError") {
            Toasts.push("share failed: " + (err.message || err), "#ff7c8a", 2200);
          }
        }
      } else {
        // Fallback path: download. At least the user gets the file out.
        Toasts.push("share API unavailable — falling back to download",
                    "#ffd07c", 1800);
        await downloadFile(hit.from, hit.file);
      }
    } catch (err) {
      Toasts.push("share read failed: " + (err.message || err), "#ff7c8a", 2200);
    }
    SFX.click();
  }
  else if (k === "s") {
    Face.style = !Face.style;
    Prefs.set("face_style", Face.style);
    if (Face.style) await ensureFaceLm();
    Toasts.push("style: " + (Face.style ? "on" : "off"), "#7cd6ff", 900);
    SFX.click();
  }
  else if (k === "r") {
    // Always re-scatter the 3D layouts, ease-reset the cameras, and
    // clear paint strokes. The eased camera reset (Iter 106) mirrors
    // cv2's R-key behaviour in OrbitMode — without it the layout
    // snapped to home while the user's yaw/pitch/zoom kept their
    // pre-reset view, which felt half-finished.
    // Iter 393: push ghosts before clearing paint so R fades the
    // canvas instead of snapping to black (matches the Shift+Z
    // bulk-wipe path which already ghosts via Iter 255). Parity w/
    // cv2 393.
    for (const _s of Paint.strokes) Paint._pushGhost(_s);
    Topo.layoutClusters(true); Orbit.layout(true); Paint.strokes = [[]];
    Orbit.resetView(); Topo.resetView();
    // In pure demo mode (no FSA workspace open), R also restores the
    // original demo file lists so the user isn't stuck after trashing
    // everything. The _DEMO_FILES snapshot is the same one used by
    // Shift+O eject in Iter 67.
    if (!WS.handle) {
      // Iter 470: count files restored and surface them in the toast
      // ('demo files restored: 5 across 4 clusters') so user sees the
      // restore did something. Previously a silent count made the
      // toast feel like a confirmation without payload.
      let _resN = 0;
      let _resC = 0;
      for (const c of CLUSTER_DEFS) {
        const _src = (_DEMO_FILES[c.name] || []);
        c.files = _src.slice();
        if (_src.length) { _resN += _src.length; _resC++; }
      }
      Files.applySort();
      if (Orbit.initialized) Orbit.rebuildNodes();
      if (Topo.initialized)  Topo.rebuildNodes();
      const _resSfx = _resN
        ? ": " + _resN + " across " + _resC + " cluster"
          + (_resC === 1 ? "" : "s")
        : "";
      Toasts.push("demo files restored" + _resSfx,
                  "#ffd07c", 1300);
    } else {
      // Iter 144: feedback for the no-demo path so R isn't silent in a
      // real workspace. Camera reset + layout re-scatter still happened.
      Toasts.push("layouts re-scattered  ·  view reset", "#7cd6ff", 1100);
    }
    SFX.click();
  }
  else if (k === "o") {
    // Open a real workspace folder (Chrome/Edge File System Access).
    // Shift+O ejects the current workspace and returns to demo mode.
    if (e.shiftKey) await ejectWorkspace();
    else            await pickWorkspace();
  }
  else if (k === "z") {
    // In Paint mode Z undoes the last stroke (matching the fist gesture);
    // in every other mode it undoes the last file op via UndoStack.
    if (MODES[modeIdx] === "PAINT") {
      const before = Paint.strokes.length;
      if (e.shiftKey) {
        // Shift+Z = clear all strokes.
        // Iter 255: ghost every cleared stroke so the canvas fades out
        // gracefully instead of snapping black on a Shift+Z bulk wipe.
        for (const s of Paint.strokes) Paint._pushGhost(s);
        Paint.strokes = [[]];
        // Iter 150: same fix as cv2 — drop the misleading "paint cleared
        // (0)" toast when there was nothing on the canvas to begin with.
        const n = Math.max(0, before - 1);
        Toasts.push(n ? "paint cleared (" + n + ")" : "paint already empty",
                    "#ffd07c", 1300);
      } else if (Paint.strokes.length > 1) {
        // Iter 255: capture the popped stroke as a fade-out ghost
        // (matches the fist-undo path).
        const popped = Paint.strokes.pop();
        Paint._pushGhost(popped);
        // Keep the trailing "current stroke" slot for incoming dots.
        Paint.strokes.push([]);
        // Iter 374: count Z-key paint undos in UN (same as fist).
        Stats.bump("undo");
      } else {
        Toasts.push("nothing to undo", "#888", 1200);
      }
      SFX.click();
    } else if (e.shiftKey) {
      // Shift+Z = drain the whole undo stack in one pass.
      let n = UndoStack.size();
      if (n === 0) {
        Toasts.push("nothing to undo", "#888", 1200);
        SFX.click();
      } else {
        // Iter 469: pre-sum bytes that will be restored across the
        // whole stack so the bulk-summary toast reports volume too
        // ('undid 5 ops, 24.6 MB'). Each op carries files keyed by
        // op.to.name (or trashCluster for trash kind) — match the
        // single-undo paths above. Quiet skip on missing meta.
        let _bub = 0;
        let _bubOK = true;
        const _trashCluster = CLUSTER_DEFS.find(c => c.kind === "trash");
        for (const _op of UndoStack.items) {
          const _hostName = _op.kind === "trash"
            ? (_trashCluster && _trashCluster.name)
            : _op.to.name;
          if (!_hostName) { _bubOK = false; break; }
          for (const _f of _op.files) {
            const _m = _META.get(_hostName + "/" + _f);
            if (_m && _m.size != null) _bub += _m.size;
            else { _bubOK = false; break; }
          }
          if (!_bubOK) break;
        }
        while (UndoStack.size()) await undoLast();
        const _bubSfx = (_bubOK && _bub > 0)
          ? ", " + formatSize(_bub) : "";
        Toasts.push("undid " + n + " op" + (n === 1 ? "" : "s")
                    + _bubSfx,
                    "#a0ff7c", 1500);
      }
    } else {
      await undoLast();
    }
  }
  else if (k === "tab") { e.preventDefault(); setModeIdx((modeIdx + 1) % MODES.length); SFX.modeSwitch(); ModeWipe.fire(); }
  else if (k === "1") { if (modeIdx !== 0) { SFX.modeSwitch(); ModeWipe.fire(); } setModeIdx(0); }
  else if (k === "2") { if (modeIdx !== 1) { SFX.modeSwitch(); ModeWipe.fire(); } setModeIdx(1); }
  else if (k === "3") { if (modeIdx !== 2) { SFX.modeSwitch(); ModeWipe.fire(); } setModeIdx(2); }
  else if (k === "4") { if (modeIdx !== 3) { SFX.modeSwitch(); ModeWipe.fire(); } setModeIdx(3); }
  else if (k === "/") {
    // Iter 436: play click both before and after the toggle so EITHER
    // direction gets one audible click — pre-click sounds when
    // going-to-mute (last sound you'll hear), post-click sounds when
    // going-to-unmute (confirms audio is back). Parity w/ cv2.
    SFX.click();
    SFX.muted = !SFX.muted;
    Prefs.set("muted", SFX.muted);
    refreshMutedBadge();
    Toasts.push(SFX.muted ? "sound: off" : "sound: on", "#7cd6ff", 900);
    if (!SFX.muted) SFX.click();
  }
  else if (k === "x") {
    Files.cycleSort();
    // Iter 390: include the implicit direction so users don't have
    // to guess whether mtime sorts newest or oldest first. Parity w/
    // cv2 — same direction labels.
    const _dirMap = { name: "A-Z", size: "largest first",
                      mtime: "newest first" };
    const _dir = _dirMap[Files.sortMode] || "";
    Toasts.push(_dir ? "sort: " + Files.sortMode + "  (" + _dir + ")"
                     : "sort: " + Files.sortMode,
                "#ffd07c", 1300);
    SFX.click();
  }
  else if (k === "d") {
    // Iter 108: toggle hand-debug strip (parity w/ cv2 Iter 107).
    showHandDebug = !showHandDebug;
    Prefs.set("showHandDebug", showHandDebug);
    Toasts.push("hand debug: " + (showHandDebug ? "on" : "off"), "#7cd6ff", 1100);
    SFX.click();
  }
  else if (k === "g") {
    // Iter 168: toggle holographic floor grid (Orbit + Topo). On by default
    // since it's the signature look; off for users who want a cleaner scene.
    showFloor = !showFloor;
    Prefs.set("showFloor", showFloor);
    Toasts.push("grid floor: " + (showFloor ? "on" : "off"), "#7cd6ff", 1100);
    SFX.click();
  }
  else if (k === "[" || k === "]") {
    // Camera opacity adjust. Range 0.05 .. 0.95. Persisted via Prefs.
    const step = (k === "[") ? -0.10 : +0.10;
    const cur = parseFloat(video.style.opacity || "0.20");
    const next = Math.max(0.05, Math.min(0.95, cur + step));
    // Iter 487: skip the persisted-write when the clamp held — a key
    // repeat at min/max was thrashing localStorage with identical
    // writes every frame. Toast + click still fire so the user sees
    // the '(min)'/'(max)' tag and knows the press registered. Parity
    // w/ cv2 Iter 443 brightness clamp skip.
    if (next !== cur) {
      video.style.opacity = next.toFixed(2);
      Prefs.set("camOpacity", next.toFixed(2));
    }
    // Iter 156: tag '(min)' / '(max)' when the clamp held so the user
    // knows further presses won't move the value.
    let tag = "";
    if (next === cur && step < 0) tag = "  (min)";
    else if (next === cur && step > 0) tag = "  (max)";
    Toasts.push("cam: " + Math.round(next * 100) + "%" + tag, "#7cd6ff", 700);
    SFX.click();
  }
});

// ============================================================ face overlay
function drawFaceMesh(lms) {
  const r = videoRect();
  const tess = FaceLandmarker.FACE_LANDMARKS_TESSELATION;
  ctx.strokeStyle = "rgba(124, 214, 255, 0.45)";
  ctx.lineWidth = 0.6;
  ctx.beginPath();
  for (const e of tess) {
    const a = lms[e.start], b = lms[e.end];
    ctx.moveTo(r.ox + (1 - a.x) * r.w, r.oy + a.y * r.h);
    ctx.lineTo(r.ox + (1 - b.x) * r.w, r.oy + b.y * r.h);
  }
  ctx.stroke();
}

function drawFaceMask(lms) {
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (const p of lms) {
    const mx = 1 - p.x;
    if (mx < minX) minX = mx; if (mx > maxX) maxX = mx;
    if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
  }
  const pad = 0.06;
  minX = Math.max(0, minX - pad); maxX = Math.min(1, maxX + pad);
  minY = Math.max(0, minY - pad); maxY = Math.min(1, maxY + pad);
  const r = videoRect();
  const x = r.ox + minX * r.w;
  const y = r.oy + minY * r.h;
  const w = (maxX - minX) * r.w;
  const h = (maxY - minY) * r.h;
  if (w <= 4 || h <= 4) return;
  const blocks = 10;
  const bh = Math.max(2, Math.round(blocks * h / w));
  const tmp = document.createElement("canvas");
  tmp.width = blocks; tmp.height = bh;
  const tctx = tmp.getContext("2d");
  // Sample from the raw video (un-mirrored). We have to take (1-maxX)..(1-minX)
  // since landmark x is in raw video space.
  tctx.save();
  tctx.translate(blocks, 0); tctx.scale(-1, 1);
  const vw = video.videoWidth, vh = video.videoHeight;
  tctx.drawImage(video,
    (1 - maxX) * vw, minY * vh, (maxX - minX) * vw, (maxY - minY) * vh,
    0, 0, blocks, bh);
  tctx.restore();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(tmp, x, y, w, h);
  ctx.imageSmoothingEnabled = true;
}

// Face-mesh landmark indices that trace the outer face oval (ordered).
const FACE_OVAL = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];

function fxy(lms, i) {
  const r = videoRect();
  return [r.ox + (1 - lms[i].x) * r.w, r.oy + lms[i].y * r.h];
}

function drawIronMan(lms) {
  // Face oval, slightly expanded outward.
  const oval = FACE_OVAL.map(i => fxy(lms, i));
  let cx = 0, cy = 0;
  for (const [x, y] of oval) { cx += x; cy += y; }
  cx /= oval.length; cy /= oval.length;
  const grown = oval.map(([x, y]) => [cx + (x - cx) * 1.12, cy + (y - cy) * 1.12]);

  // Red helmet body
  ctx.fillStyle = "rgb(200, 30, 30)";
  ctx.beginPath();
  ctx.moveTo(grown[0][0], grown[0][1]);
  for (let i = 1; i < grown.length; i++) ctx.lineTo(grown[i][0], grown[i][1]);
  ctx.closePath();
  ctx.fill();
  // Rim
  ctx.strokeStyle = "rgb(110, 16, 16)";
  ctx.lineWidth = 3;
  ctx.stroke();

  // Gold T-plate from forehead to upper lip
  const forehead  = fxy(lms, 10);
  const noseTip   = fxy(lms, 1);
  const upperLip  = fxy(lms, 0);
  const eyeL      = fxy(lms, 33);
  const eyeR      = fxy(lms, 263);
  const halfW = Math.max(8, Math.abs(eyeL[0] - eyeR[0]) * 0.22);
  ctx.fillStyle = "rgb(240, 200, 50)";
  ctx.beginPath();
  ctx.moveTo(noseTip[0] - halfW * 2, forehead[1] + 4);
  ctx.lineTo(noseTip[0] + halfW * 2, forehead[1] + 4);
  ctx.lineTo(noseTip[0] + halfW,     upperLip[1] - 4);
  ctx.lineTo(noseTip[0] - halfW,     upperLip[1] - 4);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = "rgb(180, 130, 20)";
  ctx.lineWidth = 2;
  ctx.stroke();

  // Eye slits with halo
  for (const [innerI, outerI] of [[133, 33], [362, 263]]) {
    const [ix, iy] = fxy(lms, innerI);
    const [ox, oy] = fxy(lms, outerI);
    const dx = ox - ix, dy = oy - iy;
    const len = Math.max(1, Math.hypot(dx, dy));
    const nx = -dy / len, ny = dx / len;
    const thick = Math.max(4, len * 0.18);
    ctx.fillStyle = "rgb(220, 240, 255)";
    ctx.beginPath();
    ctx.moveTo(ix + nx * thick * 0.4, iy + ny * thick * 0.4);
    ctx.lineTo(ix - nx * thick * 0.4, iy - ny * thick * 0.4);
    ctx.lineTo(ox - nx * thick,       oy - ny * thick);
    ctx.lineTo(ox + nx * thick,       oy + ny * thick);
    ctx.closePath();
    ctx.fill();
    // Halo around outer corner
    const halo = ctx.createRadialGradient(ox, oy, 0, ox, oy, len * 0.45);
    halo.addColorStop(0,   "rgba(170, 220, 255, 0.45)");
    halo.addColorStop(1,   "rgba(170, 220, 255, 0)");
    ctx.fillStyle = halo;
    ctx.beginPath(); ctx.arc(ox, oy, len * 0.45, 0, Math.PI * 2); ctx.fill();
  }
}

// Style mode: cinematic overlay on top of the scene.
function drawHandBloom(lms) {
  if (!lms) return;
  ctx.strokeStyle = "rgba(255, 165, 80, 0.45)";
  ctx.lineWidth = 5;
  ctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) {
    const pa = lmToScreen(lms, a), pb = lmToScreen(lms, b);
    ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y);
  }
  ctx.stroke();
  // Bright fingertip halo
  for (const i of [4, 8]) {
    const p = lmToScreen(lms, i);
    const g = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, 18);
    g.addColorStop(0, "rgba(255, 220, 200, 0.7)");
    g.addColorStop(1, "rgba(255, 220, 200, 0)");
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(p.x, p.y, 18, 0, Math.PI * 2); ctx.fill();
  }
}

function drawVignette() {
  const g = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.3,
                                     W / 2, H / 2, Math.max(W, H) * 0.75);
  g.addColorStop(0, "rgba(0,0,0,0)");
  g.addColorStop(1, "rgba(0,0,0,0.55)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);
}

function drawScanline(t) {
  const y = ((t * 0.16) % 1) * H;
  ctx.fillStyle = "rgba(255, 255, 255, 0.04)";
  ctx.fillRect(0, y, W, 3);
}

// Bottom strip showing each hand's detection + pinch state. Mirrors the
// air_control.py debug panel so you can see at a glance whether MediaPipe
// is picking up both hands and whether your pinch_ratio crossed 0.48.
// Pinch confidence rings -- shrink as the pinch tightens, snap to a bright
// dot once Pinch.on flips. Gives the user clear feedback that they are about
// to pinch (no more "I thought I was pinching but the system didn't notice").
function drawPinchRings(hands) {
  for (const lab of ["L", "R"]) {
    const lms = hands[lab];
    if (!lms) continue;
    const r = pinchRatio(lms);
    // Only render when finger/thumb are within a meaningful approach band.
    if (r > 0.95 && !Pinch.on[lab]) continue;
    const p = pinchPoint(lms);
    const closed = Pinch.on[lab];
    // Map r=0.95 (far) -> radius 24, r=0.48 (ON) -> radius 8.
    // Once closed, lock to inner radius for a clean steady mark.
    const t = closed ? 1 : Math.max(0, Math.min(1, (0.95 - r) / (0.95 - 0.48)));
    const radius = closed ? 8 : (24 - 16 * t);
    // Stroke color: cool white when far, brightens to accent cyan as you
    // tighten, flips to green once closed (matches the "PINCH" debug color).
    const col = closed ? "rgba(160, 255, 124, 0.95)"
                       : `rgba(${Math.round(220 - 70 * t)}, ${Math.round(230 - 16 * t)}, 255, ${(0.45 + 0.45 * t).toFixed(2)})`;
    ctx.strokeStyle = col;
    ctx.lineWidth = closed ? 2.5 : (1 + 1.5 * t);
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
    ctx.stroke();
    if (closed) {
      // Solid inner dot when fully closed.
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 2.4, 0, Math.PI * 2);
      ctx.fill();
    } else if (t > 0.5) {
      // Progress arc on the outer ring as we approach the threshold.
      ctx.strokeStyle = "rgba(124, 214, 255, 0.85)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(p.x, p.y, radius + 4, -Math.PI / 2,
              -Math.PI / 2 + Math.PI * 2 * t);
      ctx.stroke();
    }
  }
}

function drawHandDebug(hands) {
  const PW = 560, PH = 26;
  const px = W / 2 - PW / 2;
  // Sit above the HTML footer hint (HTML occupies roughly H-44..H-18).
  const py = H - 100;
  ctx.fillStyle = "rgba(0,0,0,0.6)";
  fillRound(px, py, PW, PH, 6);
  ctx.strokeStyle = "rgba(255,255,255,0.08)";
  ctx.lineWidth = 1;
  strokeRound(px + 0.5, py + 0.5, PW - 1, PH - 1, 6);
  ctx.font = "11px 'JetBrains Mono', monospace";
  let x = px + 16;
  for (const lab of ["L", "R"]) {
    const lms = hands[lab];
    if (!lms) {
      ctx.fillStyle = "#666";
      ctx.fillText(`${lab}  (no hand)`, x, py + 17);
    } else {
      const r = pinchRatio(lms);
      const state = Pinch.on[lab]   ? "PINCH" :
                    isPalm(lms)     ? "PALM"  :
                    isFist(lms)     ? "FIST"  :
                    isPoint(lms)    ? "POINT" : "—";
      const col = Pinch.on[lab] ? "#a0ff7c" : "#7cd6ff";
      const conf = HandConf[lab] || 0;
      const confPct = Math.round(conf * 100);
      // Iter 109: split into two spans so low confidence reads as a red
      // tail without re-tinting the whole line. ratio/state stay in the
      // pinch-aware base colour; conf gets adaptive green/gold/red.
      ctx.fillStyle = col;
      const head = `${lab}  ratio ${r.toFixed(2)}   ${state}   conf `;
      ctx.fillText(head, x, py + 17);
      const headW = ctx.measureText(head).width;
      ctx.fillStyle = conf >= 0.7 ? "#a0ff7c"
                     : conf >= 0.5 ? "#ffd07c"
                     : "#ff7c8a";
      ctx.fillText(`${confPct}%`, x + headW, py + 17);
    }
    x += PW / 2;
  }
}

// Slim banner under the top tabs telling you whether real disk ops are armed.
// Without an open workspace, FILES/ORBIT/TOPO moves only update the visual
// model -- nothing on disk changes. This makes that state unmistakable.
function drawWorkspaceBanner() {
  const px = W / 2 - 220, py = 78, pw = 440, ph = 24;
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.textAlign = "center";
  if (WS.handle) {
    let total = 0, totalBytes = 0, anyBytes = false;
    for (const c of CLUSTER_DEFS) {
      total += c.files.length;
      const b = clusterTotalBytes(c);
      if (b != null) { totalBytes += b; anyBytes = true; }
    }
    ctx.fillStyle = "rgba(160, 255, 124, 0.10)";
    fillRound(px, py, pw, ph, 6);
    ctx.strokeStyle = "rgba(160, 255, 124, 0.30)";
    ctx.lineWidth = 1;
    strokeRound(px + 0.5, py + 0.5, pw - 1, ph - 1, 6);
    ctx.fillStyle = "#a0ff7c";
    const sizeBit = anyBytes ? ` · ${formatSize(totalBytes)}` : "";
    // Iter 501: grammatical singular/plural — "1 file" vs "N files"
    // instead of "1 files" in the workspace HUD chip.
    const _wsW = total === 1 ? "file" : "files";
    ctx.fillText(`workspace: ${WS.handle.name} · ${total} ${_wsW}${sizeBit} · moves hit disk`,
                 W / 2, py + 16);
    // Refresh-in-flight pip on the right edge. A small breathing dot during
    // the (cheap) auto-poll, brighter cyan during an explicit refresh.
    if (_autoRefreshBusy) {
      const breath = 0.5 + 0.5 * Math.sin(performance.now() / 180);
      ctx.fillStyle = "rgba(124, 214, 255, " + (0.4 + 0.6 * breath).toFixed(3) + ")";
      ctx.beginPath();
      ctx.arc(px + pw - 14, py + ph / 2, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
  } else {
    ctx.fillStyle = "rgba(255, 200, 80, 0.10)";
    fillRound(px, py, pw, ph, 6);
    ctx.strokeStyle = "rgba(255, 200, 80, 0.35)";
    ctx.lineWidth = 1;
    strokeRound(px + 0.5, py + 0.5, pw - 1, ph - 1, 6);
    ctx.fillStyle = "#ffd07c";
    ctx.fillText("no workspace · press  O  to pick a folder for real moves",
                 W / 2, py + 16);
  }
  ctx.textAlign = "left";
}

// Top-right mode badges (matches air_control.py HUD): IRON / PRIVACY / STYLE.
function drawModeBadges() {
  const badges = [];
  if (Face.iron)    badges.push({ label: "IRON  I",    bg: "#c8323c" });
  if (Face.privacy) badges.push({ label: "PRIVACY  P", bg: "#5a5a78" });
  if (Face.style)   badges.push({ label: "STYLE  S",   bg: "#a050d8" });
  let x = W - 28;
  const y = 28, h = 36;
  ctx.font = "600 11px 'JetBrains Mono', monospace";
  ctx.textAlign = "center";
  for (const b of badges) {
    const w = 100;
    x -= w;
    ctx.fillStyle = b.bg;
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#fff";
    ctx.fillText(b.label, x + w / 2, y + 22);
    x -= 8;
  }
  ctx.textAlign = "left";
}

// ============================================================ main loop
let lastT = performance.now();
let fps = 0;

async function loop() {
  const now = performance.now();
  const dt = Math.min(50, now - lastT);
  lastT = now;
  fps = fps * 0.9 + (1000 / Math.max(1, dt)) * 0.1;
  fpsEl.textContent = fps.toFixed(0) + " fps";
  // Adaptive color cue (Iter 102): green ≥30, gold 20-29, red <20.
  // Cheap visual hint that perf is degrading without needing the chart open.
  fpsEl.style.color = fps >= 30 ? "var(--green)"
                    : fps >= 20 ? "var(--gold)"
                    : "var(--red)";
  FpsChart.push(fps);
  // Mirror the undo-stack depth into the bottom HUD hint.
  {
    const n = UndoStack.size();
    undoCountEl.textContent = n > 0 ? ("[" + n + "]") : "";
  }
  // Dynamic document.title -- helps when several tabs are open. Avoid
  // rewriting on every frame (browsers throttle title changes); only
  // touch it when the rendered string actually changes.
  {
    const wsBadge = WS.handle ? " · ws" : "";
    const wanted = MODES[modeIdx] + wsBadge + " · air-control";
    if (document.title !== wanted) document.title = wanted;
  }

  let hands = { L: null, R: null };
  if (video.readyState >= 2 && handLm) {
    const res = handLm.detectForVideo(video, now);
    hands = classifyHands(res.landmarks, res.handednesses);
  }
  if (hands.L || hands.R) IdleHint.mark();
  // Iter 243: surface post-filter hand count in the HUD chip so the
  // user can tell at a glance whether MediaPipe is locked onto their
  // hands. Mouse fallback below is intentionally NOT included in the
  // count — the chip reflects camera-tracked hands only.
  {
    const n = (hands.L ? 1 : 0) + (hands.R ? 1 : 0);
    const el = document.getElementById("hands-badge");
    if (el) {
      el.textContent = "hands " + n + "/2";
      el.classList.remove("hands-0", "hands-1", "hands-2");
      el.classList.add("hands-" + n);
    }
  }
  // Mouse fallback: synth a right-hand pinch at the cursor when LMB is held.
  // Overrides whatever the camera saw on the right so the user can test
  // without a webcam or while no one is in view.
  applyMouseFallback(hands);
  // Iter 171: snapshot fingertip positions for Preview.tryPeekAtCursor.
  _LAST_HAND_PTRS = [];
  if (hands.L) _LAST_HAND_PTRS.push(lmToScreen(hands.L, 8));
  if (hands.R) _LAST_HAND_PTRS.push(lmToScreen(hands.R, 8));
  // Face mesh runs whenever ANY face overlay needs it.
  const wantFace = showMesh || showMask || Face.iron || Face.privacy || Face.style;
  let faceRes = null;
  if (wantFace && faceLm && video.readyState >= 2) {
    if (firstFaceAttemptT === 0) firstFaceAttemptT = performance.now();
    faceRes = faceLm.detectForVideo(video, now);
  }
  if (faceRes && faceRes.faceLandmarks && faceRes.faceLandmarks.length) {
    lastFaceT = performance.now();
  }
  refreshNoFaceBadge();

  updateTabs(hands);
  updateTrash(hands);

  ctx.clearRect(0, 0, W, H);

  // Face overlays — iron / privacy are mutually exclusive (both cover the face);
  // style mesh + legacy 'M' / 'F' debug overlays layer on top freely.
  if (faceRes && faceRes.faceLandmarks && faceRes.faceLandmarks.length) {
    const lms = faceRes.faceLandmarks[0];
    if (Face.iron)            drawIronMan(lms);
    else if (Face.privacy || showMask) drawFaceMask(lms);
    if (Face.style || showMesh) drawFaceMesh(lms);
  }

  const mode = MODES[modeIdx];
  // Iter 300: drive cluster-draw from the hand pinch each frame
  // before FilesMode.update, so a pinch in empty space starts a
  // cluster rect instead of falling through to a grab attempt.
  // FilesMode.update already early-skips when ClusterDraw is in the
  // middle of drawing via the hand path (handled in update gating
  // below — pinch over a row is what starts a grab, and ClusterDraw
  // only kicks in for pinches that DON'T hit a row).
  ClusterDraw.tickHand(hands);
  if (!pendingTrash.active) {
    if (mode === "FILES")      Files.update(hands);
    else if (mode === "ORBIT") Orbit.update(hands, dt);
    else if (mode === "TOPO")  Topo.update(hands, dt);
    else if (mode === "PAINT") Paint.update(hands);
  }

  if (mode === "FILES")      Files.render();
  else if (mode === "ORBIT") Orbit.render();
  else if (mode === "TOPO")  Topo.render();
  else if (mode === "PAINT") Paint.render();
  // Iter 196: timeline strip rides at the bottom of the source panel in
  // FILES mode. Renders after the panel so its dots overlay the footer
  // padding reserved by _sourceLayout (padBot bumped to 54).
  if (mode === "FILES") Timeline.render();

  // +/- delta badges floating above receiving / source clusters. Resolver
  // depends on the active mode -- Files uses 2D zone rects, Orbit / Topo
  // project the cluster's 3D pos.
  DeltaBadges.render((cluster) => {
    if (mode === "FILES") {
      if (cluster.name === "source") {
        const r = Files.sourceRect();
        return { x: (r.x1 + r.x2) / 2, y: (r.y1 + r.y2) / 2 };
      }
      for (const z of Files.zoneRects()) {
        if (z.cluster === cluster) {
          return { x: (z.x1 + z.x2) / 2, y: (z.y1 + z.y2) / 2 };
        }
      }
      return null;
    }
    if (mode === "ORBIT") {
      const p = Orbit.project(cluster.pos3);
      return { x: p.x, y: p.y };
    }
    if (mode === "TOPO") {
      return { x: cluster._x, y: cluster._y };
    }
    return null;
  });

  // Hand bloom pass FIRST when style is on, so the crisp skeleton sits on top.
  if (Face.style) { drawHandBloom(hands.L); drawHandBloom(hands.R); }
  drawHand(hands.L, "L");
  drawHand(hands.R, "R");

  // Cinematic style overlays at the very end (over everything below the HUD).
  if (Face.style) { drawVignette(); drawScanline(now); }

  // Drag motion trail — emit a small fading dot at whichever mode is currently
  // carrying something, so the cursor leaves a color-coded comet behind it.
  const _carry = (mode === "FILES" && Files.grab) ||
                 (mode === "ORBIT" && Orbit.grab) ||
                 (mode === "TOPO" && Topo.grab) || null;
  if (_carry) {
    const cx = _carry.x ?? (_carry.node && _carry.node.x);
    const cy = _carry.y ?? (_carry.node && _carry.node.y);
    const cFrom = _carry.from || _carry.fromCluster || (_carry.node && _carry.node.cluster);
    if (cx != null && cy != null) {
      const col = (cFrom && cFrom.color) || "#7cd6ff";
      if (Math.random() < 0.65) Particles.trail(cx, cy, col);
    }
  }

  // Flight ghosts + particles + shockwave rings + cluster pulses
  Flights.update(dt);
  Particles.update(dt);
  Shockwave.update(dt);
  Pulses.update(dt);
  Shockwave.render();      // rings under the cards/particles so they read clean
  Flights.render();
  Particles.render();

  drawHudFrame();
  drawTabs();
  drawModeBadges();
  drawWorkspaceBanner();
  Stats.render();
  FpsChart.render();
  ActivityLog.render();
  drawPinchRings(hands);
  if (showHandDebug) drawHandDebug(hands);
  Toasts.render();
  drawTrashModal();
  ModeWipe.render();
  IdleHint.render();
  // Iter 207: BROADCAST BEAM arcs sit just under the lasso so an
  // in-progress beam doesn't get hidden by mid-draw lasso ink, but
  // above the file-mode chrome so the line crosses the canvas cleanly.
  BeamFX.update();
  BeamFX.render();
  // Iter 187: LASSO polygon sits above mode content + toasts so it stays
  // visible while drawing, but below the modal overlays (help / history /
  // preview) so opening one of those during a lasso doesn't get obscured.
  Lasso.render();
  // Iter 298: in-progress cluster-draw rectangle. Renders above mode
  // chrome but below modals so a Help/History pop covers it cleanly.
  // Also shows an "armed" hint when the mode is set but no drag is
  // in flight yet (so user knows to start dragging).
  if (ClusterDraw.armed || ClusterDraw.drawing) {
    if (ClusterDraw.drawing && ClusterDraw.start && ClusterDraw.end) {
      const s = ClusterDraw.start, ep = ClusterDraw.end;
      const rx1 = Math.min(s.x, ep.x), ry1 = Math.min(s.y, ep.y);
      const rx2 = Math.max(s.x, ep.x), ry2 = Math.max(s.y, ep.y);
      ctx.save();
      // Iter 418: real-time min-size warning so user knows whether
      // the in-flight rect would pass the 60x60 gate before release
      // (parity w/ cv2; previously the only signal was the rejection
      // toast after they let go).
      const _cwD = rx2 - rx1;
      const _chD = ry2 - ry1;
      const _tooSmall = _cwD < 60 || _chD < 60;
      const _rectCol = _tooSmall ? "#ffd07c" : "#ff7cd6";
      const _rectFill = _tooSmall
        ? "rgba(255, 208, 124, 0.12)"
        : "rgba(255, 124, 214, 0.12)";
      ctx.fillStyle = _rectFill;
      fillRound(rx1, ry1, _cwD, _chD, 10);
      ctx.strokeStyle = _rectCol;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 6]);
      ctx.lineDashOffset = -((performance.now() / 32) % 12);
      strokeRound(rx1 + 0.5, ry1 + 0.5, _cwD - 1, _chD - 1, 10);
      ctx.setLineDash([]);
      ctx.fillStyle = _rectCol;
      ctx.font = "600 11px 'JetBrains Mono', monospace";
      const _cap = _tooSmall
        ? `new cluster  ${_cwD}x${_chD}  (too small - min 60x60)`
        : `new cluster  ${_cwD}x${_chD}`;
      ctx.fillText(_cap, rx1 + 10, ry1 + 22);
      ctx.restore();
    } else if (ClusterDraw.armed) {
      ctx.save();
      ctx.fillStyle = "rgba(255, 124, 214, 0.85)";
      ctx.font = "600 12px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText("CLUSTER-DRAW armed - drag a rect (ESC cancels)",
                   W / 2, H - 60);
      ctx.textAlign = "left";
      ctx.restore();
    }
  }
  // Iter 189: HOVER TOOLTIP sits above lasso so a parked pointer always
  // gets its tip on top, even mid-lasso (the lasso suppresses itself).
  HoverTip.tick();
  HoverTip.render();
  Help.render();
  History.render();
  Preview.render();
  Boot.render();
  // Iter 290: backfill SHA-256 for source files lacking _META.sha
  // on idle ticks (throttled to 1 file / 1.5s) so the dup-detection
  // system (Iter 287/289) covers the entire source set, not just
  // files that arrived after the verification system landed. Fire
  // and forget — _tickIdleHashBackfill self-throttles + self-gates.
  _tickIdleHashBackfill();
  // Iter 324: persist PAINT strokes to localStorage so a refresh /
  // accidental close doesn't blow away in-progress work. Self-throttled
  // (only writes when strokes actually changed AND not more than once
  // every 2s). Restore happens once at boot below.
  _paintSaveLazy();

  requestAnimationFrame(loop);
}

// Iter 324: PAINT strokes persistence (localStorage). Key holds a v1
// JSON snapshot {v, strokes}; size-capped at 200KB to stay well under
// the per-origin localStorage budget. Restore is a single-shot at
// boot; saves are lazy (only when the serialized blob actually
// changes), throttled to once every 2s.
const _PAINT_SAVE_KEY = "aircontrol.paint.strokes";
const _PAINT_SAVE_INTERVAL_MS = 2000;
const _PAINT_SAVE_MAX_BYTES = 200 * 1024;
let _paintLastSavedHash = "";
let _paintLastSavedAt = 0;
function _paintSerialize() {
  // Skip the trailing empty stroke buffer (current in-progress slot
  // with zero samples) — restoring it would just look like a fresh
  // empty pen so it's noise.
  const out = [];
  for (const s of Paint.strokes) {
    if (s && s.length) out.push(s);
  }
  return JSON.stringify({ v: 1, strokes: out });
}
function _paintSaveLazy() {
  if (typeof Paint === "undefined" || !Paint.strokes) return;
  const now = performance.now();
  if (now - _paintLastSavedAt < _PAINT_SAVE_INTERVAL_MS) return;
  let s;
  try { s = _paintSerialize(); } catch (_) { return; }
  if (s === _paintLastSavedHash) {
    _paintLastSavedAt = now;
    return;
  }
  if (s.length > _PAINT_SAVE_MAX_BYTES) {
    // Too big to safely round-trip; skip but don't update hash so
    // we retry once strokes shrink (palm-clear, fist-undo, etc.).
    _paintLastSavedAt = now;
    return;
  }
  try {
    localStorage.setItem(_PAINT_SAVE_KEY, s);
    _paintLastSavedHash = s;
    _paintLastSavedAt = now;
  } catch (_) {
    // Quota exceeded or storage unavailable; back off until next tick.
    _paintLastSavedAt = now;
  }
}
function _paintRestore() {
  if (typeof Paint === "undefined" || !Paint.strokes) return;
  try {
    const raw = localStorage.getItem(_PAINT_SAVE_KEY);
    if (!raw) return;
    const obj = JSON.parse(raw);
    if (!obj || obj.v !== 1 || !Array.isArray(obj.strokes)) return;
    // Append a fresh empty stroke buffer at the end (Paint.update
    // appends samples to strokes[strokes.length - 1]; without this
    // the restored stroke would get extended instead of a new one
    // starting on the next pen-down).
    Paint.strokes = obj.strokes.concat([[]]);
    // Iter 387: stash the restored count for the first-update toast
    // (announcement is gated until Paint.update sees them).
    Paint._restoredCount = obj.strokes.length;
    Paint._restoredAnnounced = false;
    _paintLastSavedHash = raw;
  } catch (_) { /* corrupt data; skip */ }
}

// Iter 290: idle SHA backfill state.
const _IDLE_HASH_INTERVAL_MS = 1500;
const _IDLE_HASH_MAX_BYTES = 16 * 1024 * 1024;
let _idleHashLast = 0;
let _idleHashInFlight = false;
async function _tickIdleHashBackfill() {
  if (_idleHashInFlight) return;
  if (!WS.handle || !WS.subs) return;
  if (typeof crypto === "undefined" || !crypto.subtle) return;
  const now = performance.now();
  if (now - _idleHashLast < _IDLE_HASH_INTERVAL_MS) return;
  // Iter 312: walk ALL non-trash clusters (was source-only). Source
  // is checked first so user-facing rows hash first; archive/keep/
  // custom-clusters get their turn once source is fully cached. This
  // lets cross-cluster dedup work (e.g. warn on auto-sort when a
  // target already holds a byte-equal copy).
  let target = null;
  let targetCluster = null;
  for (const c of CLUSTER_DEFS) {
    if (c.kind === "trash") continue;
    const sub = WS.subs[c.name];
    if (!sub) continue;
    for (const fn of c.files) {
      const meta = _META.get(c.name + "/" + fn);
      if (!meta || meta.sha == null) {
        target = fn;
        targetCluster = c;
        break;
      }
    }
    if (target) break;
  }
  if (!target || !targetCluster) return;
  _idleHashInFlight = true;
  _idleHashLast = now;
  try {
    const fh = await WS.subs[targetCluster.name].getFileHandle(target);
    const f = await fh.getFile();
    const k = targetCluster.name + "/" + target;
    const prev = _META.get(k) || {};
    if (f.size > _IDLE_HASH_MAX_BYTES) {
      // Permanently skip; sentinel so we never retry this session.
      _META.set(k, { ...prev, sha: "" });
    } else {
      const buf = await f.arrayBuffer();
      const dig = await crypto.subtle.digest("SHA-256", buf);
      const hex = [...new Uint8Array(dig)]
        .map(b => b.toString(16).padStart(2, "0")).join("");
      _META.set(k, { ...prev, sha: hex });
    }
  } catch (_) {
    // Transient read failure (file moved/deleted between tick and
    // open). Don't mark; next pass will retry against whatever
    // the cluster lists look like then.
  } finally {
    _idleHashInFlight = false;
  }
}

// ============================================================ boot
(async () => {
  try {
    await startCam();
    await initVision();
    // If any face-dependent overlay was persisted on (Iter 92/93/96), eagerly
    // load the face landmarker now so it works immediately after boot instead
    // of waiting for the user to re-toggle the key.
    if (showMesh || Face.iron || Face.privacy || Face.style) {
      ensureFaceLm().catch(() => {});
    }
    Topo.layoutClusters(true);
    Orbit.layout(true);
    ActivityLog.init();
    // Iter 324: restore persisted PAINT strokes (if any) so a reload
    // doesn't wipe in-progress work. Quiet on missing/empty/corrupt.
    _paintRestore();
    // Restore last camera opacity (Iter 71). Default matches CSS 0.20.
    {
      const saved = parseFloat(Prefs.get("camOpacity", "0.20"));
      if (!Number.isNaN(saved)) video.style.opacity = saved.toFixed(2);
    }
    refreshMutedBadge();
    refreshModeHint();
    loading.classList.add("hidden");
    Boot.begin();
    // Iter 115: surface the help overlay automatically on first ever
    // launch so a new user sees the gesture / key vocabulary without
    // having to know to press '?'. Stamped once and never again.
    if (Prefs.get("hasLaunched", "false") !== "true") {
      Help.visible = true;
      Prefs.set("hasLaunched", "true");
    }
    requestAnimationFrame(loop);
    // Best-effort: silently re-attach to the last-used workspace if the
    // user previously granted persistent permission. Runs after the boot
    // animation kicks in so it doesn't delay first paint.
    tryRestoreWorkspace().catch(() => {});
    // Iter 223: restore the LAN-pair breadcrumb chip if a previous
    // session paired this tab to a cv2 endpoint.
    setLanPairBadge(Prefs.get("lan_endpoint", "") || null);
  } catch (e) {
    loading.textContent = "boot failed: " + (e.message || e);
    console.error(e);
  }
})();
