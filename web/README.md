# air-control / web

Visual-only track. Separate from `air_control.py`. Same gesture vocabulary,
different aesthetic (data-viz network on pure black, monospace), and runs
entirely in the browser with MediaPipe Tasks Vision (GPU).

No real file operations — files are nodes in a force-directed graph and
"move" only on screen. The Python track stays the canonical one for actual
disk control.

## Run

From the repo root:

```
serve_web.bat
```

Then open <http://localhost:8000> in Chrome or Edge.

(Why a server? Browser ES modules + MediaPipe WASM both fail under `file://`.)

Grant the page camera permission when prompted.

## Controls

| Key  | Effect                                                    |
| ---- | --------------------------------------------------------- |
| `M`  | Toggle face mesh tesselation wireframe                    |
| `F`  | Toggle face mosaic mask (privacy)                         |
| `R`  | Re-scatter the layout                                     |

Pinch (either hand) + drag a file node onto a different cluster center to
visually move it. Open the pinch to drop. The cluster the node lands
nearest becomes its new parent.

## What's where

- `index.html` — DOM scaffolding (video, canvas, HUD)
- `style.css`  — pure black, JetBrains Mono, thin-rule HUD
- `app.js`     — MediaPipe Tasks (hands + lazy face mesh) + canvas render
                 + cluster layout + pinch detection (hand-span ratio)

## Models

Pulled from Google's MediaPipe CDN on first load. No bundling needed.

- `hand_landmarker.task` — 21 landmarks × up to 2 hands
- `face_landmarker.task` — 478 landmarks (only loaded if `M` or `F`)

## Next, if you want it for real

To make moves actually hit disk: keep this frontend, add a tiny
FastAPI/Flask backend that exposes `POST /move` and `POST /trash`,
connect via `fetch()` on drop. The browser stays the renderer; Python
does the side effects (like air_control.py already does).
