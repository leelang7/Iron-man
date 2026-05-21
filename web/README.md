# air-control / web

Browser-native gesture file control. Same vocabulary as `air_control.py`,
different aesthetic — pure black canvas, JetBrains Mono, four viz modes,
holographic grid floor — and runs entirely in Chrome / Edge with
MediaPipe Tasks Vision (GPU).

Real disk operations are wired in via the File System Access API. Press
`O`, pick a workspace folder, and every move / trash / undo hits the
real filesystem. Without a workspace it stays in pure-demo mode and
nothing on disk changes.

## Run

From the repo root:

```
serve_web.bat
```

Then open <http://localhost:8000> in Chrome or Edge.

(Why a server? Browser ES modules + MediaPipe WASM both fail under `file://`.)

Grant the page camera permission when prompted. Press `?` in-app for the
full reference card.

## Modes

Tabs at the top, switched by index-finger dwell, `TAB`, or `1`-`4`:

- **FILES** — fixed left/right panels. Source list on the left, target
  zones on the right. Pinch + drag a file chip across. Flick-release
  throws it along the velocity vector even when the cursor isn't over
  a zone.
- **ORBIT** — 3D folders floating in space on a holographic grid floor.
  Palm to pan, both palms to zoom, fist (0.7 s) to reset, point + dwell
  to drill in.
- **TOPO** — 3D force-directed network of files orbiting their cluster
  centers. Same camera gestures as Orbit. Drag a node to a new cluster
  to move the underlying file.
- **PAINT** — variable-width brush driven by pinch ratio, neon glow,
  fist undo, palm clear.

Every dispatch fires shockwave rings, connection-line pulses, +/-
delta badges over the affected clusters, a stacked-card carry visual
when multi-file, a synthesized "drop" tone, and an activity-feed entry
that lingers for 30 s.

## Gestures

| Gesture              | Effect                                                  |
| -------------------- | ------------------------------------------------------- |
| pinch                | grab a file / folder                                    |
| pinch + drag         | carry a file to a cluster                               |
| release pinch        | drop on the hovered cluster                             |
| release with motion  | flick — throws toward the cluster the velocity aims at  |
| palm (any hand)      | pan camera (Orbit / Topo) or clear (Paint)              |
| both palms           | zoom (Orbit / Topo)                                     |
| fist (held 0.7 s)    | reset 3D view (Orbit / Topo) or undo stroke (Paint)     |
| point + dwell 0.6 s  | drill into a folder or switch tab                       |
| point at top/bottom edge | scroll long file lists                              |

The trash cluster requires a two-hand fist confirm within 3 seconds —
the rim and countdown bar saturate red in the final 30 % of the window
so it's hard to miss.

## Keys

### File operations (FILES mode)

| Key       | Effect                                                  |
| --------- | ------------------------------------------------------- |
| `F`       | filter source list by name — type to narrow, Esc clears |
| `V`       | peek file under cursor (text head / image thumbnail)    |
| `A`       | auto-sort source by extension affinity (Shift+Z undoes all) |
| `C`       | copy file content to clipboard (text body / image / name) |
| `N`       | download hovered (or tagged batch) to OS Downloads      |
| `Shift+S` | share hovered file via OS share sheet (Web Share API)   |
| `T`       | tag / untag hovered source file for batch dispatch      |
| `Shift+T` | tag every currently visible source file (honors `F` filter) |
| `Q`       | lasso: drag a freeform polygon over source rows to tag them |
| `Y`       | lock / unlock hovered source file (blocks accidental grab) |
| two-pinch | both hands pinch same source row within ~0.25s → duplicate with `(copy)` suffix |
| `K`       | screenshot the canvas into source as a PNG              |
| `B`       | beam hovered source file to all other air-control tabs (same browser, BroadcastChannel) |
| `Shift+B` | pair with cv2 LAN-share endpoint (URL on clipboard) — B then also POSTs to `/upload` |
| drag-drop | drop OS files onto the page to import them into source  |
| Shift+drop | drop OS files with Shift held → BEAM them to peers + paired LAN instead of importing |

### Workspace + history

| Key       | Effect                                                  |
| --------- | ------------------------------------------------------- |
| `O`       | open a real workspace folder (Chrome / Edge FSA)        |
| `Shift+O` | eject workspace, return to demo files                   |
| `Z`       | undo last move (also restores from trash)               |
| `Shift+Z` | undo every op on the stack                              |
| `L`       | activity history overlay (persisted across reloads)     |
| `Shift+L` | clear persisted activity history                        |
| `E`       | copy activity history to clipboard (tab-separated)      |
| `X`       | cycle Files sort: name -> size -> mtime                 |

### Modes + overlays

| Key       | Effect                                                  |
| --------- | ------------------------------------------------------- |
| `1`/`2`/`3`/`4` | jump to Files / Orbit / Topo / Paint (persisted)  |
| `TAB`     | next mode                                               |
| `R`       | reset / re-scatter current mode + ease cam back to home |
| `G`       | toggle holographic floor grid (Orbit / Topo)            |
| `I`       | iron-man helmet overlay (mutually exclusive with `P`)   |
| `P`       | privacy mosaic over your face                           |
| `S`       | style overlay (scanlines + vignette)                    |
| `M`       | face-mesh tesselation wireframe                         |
| `D`       | toggle hand-debug strip (pinch ratio / state / conf%)   |
| `[` / `]` | decrease / increase camera feed opacity                 |
| `/`       | toggle UI sound effects                                 |
| `?` / `H` | in-app help overlay                                     |
| `ESC`     | layered cancel: help / history / preview / trash / grab / paint stroke |

### Gestures (file-flow specific)

- **Pinch + drag** any source row → carry to a target cluster (already classic).
- **Pinch + drag toward bottom edge** with downward velocity → file downloads
  to the OS Downloads folder. A glowing `↓ DROP HERE TO DOWNLOAD` tray
  appears while you carry and lights up near the edge.
- **Pinch any tagged file** → the whole tagged batch rides along on the
  same dispatch (move / trash / download). Drag chip shows a stacked
  card visual + `+ N more`.
- **SUGGESTED magnet halo** lights up the target cluster that already
  holds the most files of the same extension as the one you're carrying.

## What persists

State carried across reloads via `localStorage` (key prefix `aircontrol.`):

- active mode, Files sort, paint color, camera opacity, sound-muted flag
- face overlay toggles (`I` / `P` / `S` / `M`)
- hand-debug strip visibility (`D`), holographic floor visibility (`G`)
- activity history (capped to 50 entries; render shows newest 6)
- last picked workspace folder (handle stored in IndexedDB; auto-re-attaches
  if browser still has permission)
- a `hasLaunched` flag — present after first ever launch so the help
  overlay only auto-opens once

Note: the Files filter buffer (`F`) and tag set (`T` / `Shift+T`) are
session-local — they reset on reload so a fresh page never starts with
a partially-filtered or partially-tagged source list.

## Mouse fallback

If MediaPipe doesn't detect hands (no webcam, no light, you're behind
the camera): left-drag = pinch + drag, right-drag = rotate camera,
wheel = zoom.

## What's where

- `index.html` — DOM scaffolding (video, canvas, HUD bars, sounds)
- `style.css`  — pure black, JetBrains Mono, thin-rule HUD chrome
- `app.js`     — MediaPipe Tasks (hands + lazy face mesh) + canvas
                 render + four mode classes + dispatch / undo /
                 audio / shockwaves / pulses / boot sequence

## Models

Pulled from Google's MediaPipe CDN on first load. No bundling needed.

- `hand_landmarker.task` — 21 landmarks × up to 2 hands
- `face_landmarker.task` — 478 landmarks (only loaded if `M` / `I` /
  `P` / `S` toggles need it)

## Real disk ops

Press `O` to pick a workspace folder. The page will:

1. Create `source/`, `archive/`, `keep/`, and `trash/` subfolders if
   they're missing.
2. List each subfolder's contents and cache `(size, mtime)` per file
   so cluster subtitles can show "12.3 MB · 8 files · 3m".
3. Every move dispatch calls `moveFile()` via FSA on a serialised
   queue. Trash goes to `workspace/trash/` rather than the OS recycle
   bin (the browser has no path to the OS bin).
4. `Z` is fully reversible: it pulls trashed files back to their
   original cluster from `workspace/trash/` and reverses moves with a
   normal `moveFile`.

The cv2 track (`../air_control.py`) is the heavyweight twin — it uses
`shutil.move` and `send2trash` for real OS-level Recycle Bin support,
and adds Iron-Man helmet rendering, hand-bloom glow, idle attractor
camera spin, and a winsound SFX layer.
