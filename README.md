# Auto Multi-Crop GC: Sub-pixel Edge Fitting & Web UI

Auto Multi-Crop GC auto-segments and crops individual photos from multi-photo scan sheets. It features RANSAC sub-pixel edge detection, perspective correction, quality-control flagging, EfficientNetV2 AI orientation detection, and an interactive dual-tab Web UI.

---

## 🔀 Two Modes / Versions

This repository provides **two complete, independent ways** to run the pipeline:

| Version | Entrypoint | Where Processing Runs | Best For |
| :--- | :--- | :--- | :--- |
| **1. Local Python CLI & Server** | `photo_cropper.py` + `preview.html` | Local Python (`opencv-python` + `numpy`) reading/writing directly to disk | Large local batches (e.g., 100+ 600 DPI scans; ~25–45s for 100 photos) |
| **2. 100% Client-Side Browser SPA** | `web/index.html` (and hosted at [`gerry-chen.com/auto-multi-crop-gc`](https://gerry-chen.com/auto-multi-crop-gc)) | Entirely in-browser via **OpenCV.js WASM** + **ONNX Runtime Web** (WebGPU / WASM) | Zero-install usage, sharing as a static web app, and full privacy (photos never leave your device) |

---

## ✨ Features

- **Automatic Multi-Photo Detection**: Automatically detects multiple photos per scanned sheet using morphological segmentation and contour analysis.
- **RANSAC Sub-Pixel Edge Refinement**: Uses Sobel gradient magnitude rays and RANSAC outlier-resistant 2D line fitting to tightly snap crop boundaries to real photo edges while ignoring scanbed background artifacts.
- **Perspective Transform & Edge Preservation**: Flattens non-rectangular or angled scans via 4-point homography warping, with configurable margin expansion (`--margin` in CLI, **Margin** input in Browser SPA) to preserve 100% of photo edges.
- **EfficientNetV2 AI Auto-Rotation Engine ("Up is Up")**: Uses a 98.13% accurate EfficientNetV2 ONNX vision model specifically trained for 4-way 90° image orientation classification to automatically rotate cropped photos upright.
- **Quality Control & Flagging Engine**: Automatically detects non-orthogonal corners or extreme skewing and flags problematic crops for review.
- **Interactive Dual-Tab Web Application**:
  - **Tab 1 (📐 1. Crop Quad Editor)**: Pan/zoom canvas to inspect full scan beds, drag corners/edges/boxes, add/delete crops, **🧲 Snap to Edges** (RANSAC refinement of rough manual quads), **🔄 Re-Detect Scan**, toggle Sobel edge points, save JSON, export debug overlays, and re-crop photos.
  - **Tab 2 (🖼️ 2. Cropped Photo Gallery)**: Dedicated orientation & rotation workspace displaying a responsive thumbnail grid of all cropped photos with instant, zero-latency in-browser CSS rotation controls (`↺ 90° CCW` and `↻ 90° CW`), batch rotation save, and **🤖 Auto-Rotate All** AI button.

---

## 📂 Project Structure

```text
Auto-Multi-Crop-GC/
├── photo_cropper.py          # Mode 1: Python CLI & local HTTP server backend (OpenCV + NumPy)
├── preview.html              # Mode 1: Thin HTML5 Web UI served by photo_cropper.py
├── web/                      # Mode 2: 100% client-side static Browser SPA
│   ├── index.html            #   Dual-tab SPA shell, welcome dropzone, & controls
│   ├── styles.css            #   Dark-mode UI & floating canvas tooltip styles
│   ├── app.js                #   Main-thread state, canvas interactions, ZIP/folder export
│   ├── cv-worker.js          #   OpenCV.js WASM worker (detect, RANSAC snap, warp, rotate)
│   └── ort-worker.js         #   ONNX Runtime Web worker (WebGPU/WASM + Cache API for 80.6 MB model)
├── crops_manifest.json       # Example manifest containing detected quad coordinates
├── LICENSE                   # CC BY-NC-SA 4.0 License & Third-Party Attributions
└── README.md
```

When running **Mode 1 (Python)** locally, it reads/writes:
- `ScanOldPhotos/` — Input raw scan files (`.jpg`, `.jpeg`, `.png`)
- `ScanOldPhotosCropped/` — Exported individual cropped photos
- `ScanOldPhotosDebug/` — Generated visual debug overlays
- `orientation_duarte.onnx` — EfficientNetV2 ONNX model (auto-downloaded on first run)

---

## 🌐 Mode 2: Client-Side Browser SPA (`web/`)

No Python, no backend, and no installation required:
- **Live Hosted Version**: [https://gerry-chen.com/auto-multi-crop-gc](https://gerry-chen.com/auto-multi-crop-gc)
- **Run Locally**: Serve `web/` with any static HTTP server:
  ```bash
  python3 -m http.server 8000 --directory web
  ```
  Then open `http://localhost:8000`.

### Browser SPA Capabilities
- **Input**: Drag-and-drop a folder or image files, use **📁 Select Scan Folder** / **🖼️ Select Image Files**, **📄 Import Manifest JSON**, or click **✨ Load Demo Scan** to test with a synthetic 3-photo scan.
- **Editor Controls**:
  - **Drag corner**, **drag edge** (translates both endpoints), or **drag inside box** (translates the whole quad) with hover highlights & cursor tooltips.
  - **Pan**: Middle-click + drag, `Shift` + Left-click + drag, or Left-click + drag on empty background.
  - **Zoom**: Mouse wheel (zooms toward cursor) or `🔍+` / `🔍-` / `Fit`.
  - **🧲 Snap to Edges**: Runs RANSAC sub-pixel edge fitting on rough manual quads (selected quad, or all quads on the current scan).
  - **🔄 Re-Detect Scan**: Re-runs full contour detection + RANSAC refinement on the active scan.
  - **Undo**: `Ctrl+Z` / `Cmd+Z`.
- **AI Auto-Rotate**: Lazily downloads `orientation_model_v2_0.9882.onnx` (80.6 MB) from HuggingFace on first click, caches it in the browser Cache API, and runs inference via WebGPU (with WASM fallback).
- **Export**: Download `crops_manifest.json`, download cropped photos or debug overlays as `.zip` (`fflate`), or save directly to a local folder via the File System Access API (Chromium).

---

## 🚀 Mode 1: Python CLI Usage

Requires **Python 3.8+** and `opencv-python` + `numpy`:

```bash
pip install opencv-python numpy
```

Run the core script using python:

```bash
# Run the complete pipeline (Detect -> Crop -> Auto-Rotate -> Debug -> Web Server)
python photo_cropper.py --all

# Run individual pipeline stages
python photo_cropper.py --detect       # Detect photos & generate crops_manifest.json
python photo_cropper.py --crop         # Export cropped photos to ScanOldPhotosCropped/
python photo_cropper.py --auto-rotate  # Auto-detect orientation & rotate cropped photos
python photo_cropper.py --debug        # Generate visual debug images in ScanOldPhotosDebug/
python photo_cropper.py --server       # Launch Web UI on http://localhost:8000

# Custom Options
python photo_cropper.py --server --port 8080   # Custom HTTP server port
python photo_cropper.py --crop --margin 4        # Set crop edge expansion margin in pixels
```

### Python Web Editor Controls (`preview.html`)
- **Pan Viewport**: Click and drag on empty canvas area.
- **Zoom**: Mouse wheel or `🔍+` / `🔍-` toolbar buttons.
- **Corner Adjustment**: Click and drag any white corner handle on a selected photo quad.
- **Undo Edit**: Press `Ctrl+Z` (or `Cmd+Z` on Mac) or click **↩️ Undo**.
- **Save JSON Only**: Click **💾 Save JSON Only** to save corner modifications to `crops_manifest.json`.
- **Export Debug Overlays**: Click **🖼️ Export Debug Overlays** to generate annotated debug images.
- **Save & Re-Crop All**: Click **✂️ Save & Re-Crop All** to export high-quality cropped JPEG images.
- **Gallery Mode & Batch Save**: Click `↺` or `↻` on any thumbnail for instant CSS rotation; click **💾 Apply & Save Rotations** to persist all rotations to disk in one batch.

---

## 📄 License & Usage Rights

This project is licensed under the **[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](LICENSE)**.

- **Non-Commercial**: Allowed for personal, academic, educational, and open non-commercial use with attribution.
- **No Commercial Use**: Commercial use of any sort (in original or modified form) is strictly prohibited.
- **ShareAlike**: Derivative works must be distributed under the exact same CC BY-NC-SA 4.0 license.
- **Third-Party Attribution**: Includes DuarteBarbosa EfficientNetV2 model weights (MIT License). See [LICENSE](LICENSE) for full legal text and third-party notices.
