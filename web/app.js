import { zipSync } from 'https://cdn.jsdelivr.net/npm/fflate@0.8.2/esm/browser.js';

// State
let manifestData = { scans: {} };
const scanFiles = new Map(); // scanName -> File | Blob
const scanDebugPoints = new Map(); // scanName -> Array<[x, y]>
const croppedBlobs = new Map(); // photoId -> Blob
const croppedUrls = new Map(); // photoId -> ObjectURL

let currentScanName = null;
let scanImage = new Image();
let scanImageUrl = null;
let imageLoaded = false;
let activeTab = 'editor';
let pendingRotations = {};
let showDebugOverlay = false;

// Undo History
let historyStack = [];

// Viewport Pan & Zoom
let scale = 1.0;
let panX = 0;
let panY = 0;

// Selection, Hover & Drag State
let selectedPhotoIdx = -1;
let hoverTarget = null; // { type: 'corner' | 'edge' | 'box', photoIdx, index }
let dragState = null;   // { mode: 'pan' | 'corner' | 'edge' | 'box', ... }
let lastMousePos = null; // { x, y } relative to canvas
let currentFilter = 'all';

// Task / Cancellation
let activeCancelFlag = false;
let toastTimer = null;

// DOM Elements
const canvas = document.getElementById('cropCanvas');
const ctx = canvas.getContext('2d');
const container = document.getElementById('canvas-container');
const canvasTooltip = document.getElementById('canvas-tooltip');
const welcomeOverlay = document.getElementById('welcome-overlay');
const dropzoneCard = document.getElementById('dropzone-card');

// Workers (RPC wrapper)
function createWorkerClient(scriptPath, onEvent) {
  const worker = new Worker(scriptPath);
  let nextId = 1;
  const pending = new Map();

  worker.onmessage = (e) => {
    const data = e.data;
    if (data && data.type && !data.id) {
      if (onEvent) onEvent(data);
      return;
    }
    const entry = pending.get(data.id);
    if (!entry) return;
    pending.delete(data.id);
    if (data.ok) entry.resolve(data.result);
    else entry.reject(new Error(data.error || 'Worker error'));
  };

  worker.onerror = (err) => {
    for (const entry of pending.values()) {
      entry.reject(new Error(err.message || 'Worker crashed'));
    }
    pending.clear();
  };

  return {
    call(action, payload, transfer = []) {
      const id = nextId++;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        worker.postMessage({ id, action, payload }, transfer);
      });
    }
  };
}

const cvWorker = createWorkerClient('cv-worker.js?v=4');
const ortWorker = createWorkerClient('ort-worker.js?v=4', (evt) => {
  if (evt.type === 'modelProgress') {
    if (evt.stage === 'download') {
      const mbLoaded = (evt.loaded / (1024 * 1024)).toFixed(1);
      const mbTotal = evt.total ? (evt.total / (1024 * 1024)).toFixed(1) : '80.6';
      const pct = evt.total ? Math.round((evt.loaded / evt.total) * 100) : 0;
      setProgress(pct, `Downloading EfficientNetV2 ONNX model (${mbLoaded} / ${mbTotal} MB)...`);
    } else if (evt.stage === 'cache') {
      setProgress(100, 'Loading cached EfficientNetV2 ONNX model...');
    } else if (evt.stage === 'initializing') {
      setProgress(100, 'Initializing ONNX Runtime session...');
    }
  }
});

// Show Directory Picker buttons only on supported browsers
if (typeof window.showDirectoryPicker === 'function') {
  document.getElementById('save-folder-sidebar-btn').style.display = 'inline-flex';
  document.getElementById('save-folder-gallery-btn').style.display = 'inline-flex';
}

function showToast(msg) {
  const toast = document.getElementById('toast');
  toast.innerText = msg;
  toast.style.display = 'block';
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.style.display = 'none';
  }, 3800);
}

function setProgress(percent, text) {
  const banner = document.getElementById('progress-banner');
  const fill = document.getElementById('progress-fill');
  const label = document.getElementById('progress-text');
  banner.classList.add('visible');
  fill.style.width = `${Math.max(0, Math.min(100, percent))}%`;
  label.innerText = text;
}

function hideProgress() {
  document.getElementById('progress-banner').classList.remove('visible');
}

function cancelActiveTask() {
  activeCancelFlag = true;
  showToast('Cancelling after current item...');
}

function getCropMargin() {
  const val = parseInt(document.getElementById('crop-margin-input')?.value ?? '2', 10);
  return Number.isFinite(val) ? Math.max(0, Math.min(50, val)) : 2;
}

function setCroppedBlob(photoId, blob) {
  const oldUrl = croppedUrls.get(photoId);
  if (oldUrl) URL.revokeObjectURL(oldUrl);
  croppedBlobs.set(photoId, blob);
  croppedUrls.set(photoId, URL.createObjectURL(blob));
}

function getAllPhotos() {
  const photos = [];
  for (const scanName of Object.keys(manifestData.scans)) {
    for (const photo of manifestData.scans[scanName].photos) {
      photos.push({ ...photo, scanName });
    }
  }
  return photos;
}

function findPhotoById(photoId) {
  for (const scanName of Object.keys(manifestData.scans)) {
    for (const photo of manifestData.scans[scanName].photos) {
      if (photo.id === photoId) return { scanName, photo };
    }
  }
  return null;
}

function updateGalleryBadge() {
  document.getElementById('gallery-count-badge').innerText = getAllPhotos().length;
}

function switchTab(tab) {
  activeTab = tab;
  document.getElementById('tab-editor').classList.toggle('active', tab === 'editor');
  document.getElementById('tab-gallery').classList.toggle('active', tab === 'gallery');
  document.getElementById('editor-view').style.display = tab === 'editor' ? 'flex' : 'none';
  document.getElementById('gallery-view').style.display = tab === 'gallery' ? 'flex' : 'none';

  if (tab === 'gallery') {
    renderGallery();
  } else {
    resizeCanvas();
    draw();
  }
}

function saveStateToHistory() {
  if (historyStack.length > 25) historyStack.shift();
  historyStack.push(JSON.stringify(manifestData));
}

function undo() {
  if (historyStack.length === 0) {
    showToast('Nothing to undo');
    return;
  }
  manifestData = JSON.parse(historyStack.pop());
  renderScanList();
  updateGalleryBadge();
  draw();
  if (activeTab === 'gallery') renderGallery();
  showToast('↩️ Undid last edit');
}

document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    undo();
  }
});

// File Input & Drag-Drop Handlers
function triggerFolderInput() {
  document.getElementById('folder-input').click();
}

function triggerFilesInput() {
  document.getElementById('files-input').click();
}

function triggerManifestInput() {
  document.getElementById('manifest-input').click();
}

document.getElementById('folder-input').addEventListener('change', async (e) => {
  const files = Array.from(e.target.files || []);
  e.target.value = '';
  await handleIncomingFiles(files);
});

document.getElementById('files-input').addEventListener('change', async (e) => {
  const files = Array.from(e.target.files || []);
  e.target.value = '';
  await handleIncomingFiles(files);
});

document.getElementById('manifest-input').addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  e.target.value = '';
  if (!file) return;
  try {
    const text = await file.text();
    const parsed = JSON.parse(text);
    if (!parsed || typeof parsed !== 'object' || !parsed.scans) {
      throw new Error('Invalid crops_manifest.json format');
    }
    saveStateToHistory();
    manifestData = parsed;
    renderScanList();
    updateGalleryBadge();
    const firstScan = Object.keys(manifestData.scans).find((n) => scanFiles.has(n)) || Object.keys(manifestData.scans)[0];
    if (firstScan) selectScan(firstScan);
    if (scanFiles.size > 0) {
      await recropAllPhotos();
    } else {
      showToast('✅ Imported manifest JSON (load scan images to crop)');
    }
  } catch (err) {
    showToast('❌ Failed to import JSON: ' + err.message);
  }
});

// Global Drag & Drop on Welcome & App Body
async function collectDroppedFiles(dataTransfer) {
  const files = [];
  const items = Array.from(dataTransfer.items || []);

  async function readEntry(entry) {
    if (entry.isFile) {
      const f = await new Promise((resolve) => entry.file(resolve));
      files.push(f);
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      let batch;
      do {
        batch = await new Promise((resolve) => reader.readEntries(resolve));
        for (const child of batch) await readEntry(child);
      } while (batch.length > 0);
    }
  }

  const entries = items.map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
  if (entries.length > 0) {
    for (const entry of entries) await readEntry(entry);
  } else {
    files.push(...Array.from(dataTransfer.files || []));
  }
  return files;
}

['dragenter', 'dragover'].forEach((evtName) => {
  document.body.addEventListener(evtName, (e) => {
    e.preventDefault();
    dropzoneCard.classList.add('drag-over');
  });
});

['dragleave', 'drop'].forEach((evtName) => {
  document.body.addEventListener(evtName, (e) => {
    e.preventDefault();
    dropzoneCard.classList.remove('drag-over');
  });
});

document.body.addEventListener('drop', async (e) => {
  const files = await collectDroppedFiles(e.dataTransfer);
  if (files.length > 0) {
    await handleIncomingFiles(files);
  }
});

async function handleIncomingFiles(files) {
  const imageFiles = files
    .filter((f) => /\.(jpe?g|png|webp|bmp)$/i.test(f.name) || f.type.startsWith('image/'))
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));

  const jsonFile = files.find((f) => f.name.toLowerCase().endsWith('.json'));
  if (jsonFile && imageFiles.length === 0) {
    const text = await jsonFile.text();
    manifestData = JSON.parse(text);
    renderScanList();
    updateGalleryBadge();
    showToast('✅ Imported manifest JSON');
    return;
  }

  if (imageFiles.length === 0) {
    showToast('No supported image files found');
    return;
  }

  welcomeOverlay.classList.add('hidden');
  await processScans(imageFiles);
}

async function processScans(fileList) {
  activeCancelFlag = false;
  const margin = getCropMargin();
  setProgress(2, 'Loading OpenCV.js WASM...');

  try {
    await cvWorker.call('init');

    for (let i = 0; i < fileList.length; i++) {
      if (activeCancelFlag) break;
      const file = fileList[i];
      scanFiles.set(file.name, file);

      const pctBase = Math.round((i / fileList.length) * 100);
      setProgress(pctBase, `Detecting & cropping ${file.name} (${i + 1}/${fileList.length})...`);

      // If manifest already has this scan (e.g., imported JSON), preserve its quads; otherwise detect
      if (!manifestData.scans[file.name]) {
        const detectBitmap = await createImageBitmap(file);
        const detected = await cvWorker.call(
          'detect',
          { bitmap: detectBitmap, fileName: file.name, margin },
          [detectBitmap]
        );
        scanDebugPoints.set(file.name, detected.debugPoints);
        manifestData.scans[file.name] = {
          width: detected.width,
          height: detected.height,
          photo_count: detected.photos.length,
          photos: detected.photos
        };
      }

      const scanInfo = manifestData.scans[file.name];
      if (scanInfo.photos.length > 0) {
        const cropBitmap = await createImageBitmap(file);
        const jobs = scanInfo.photos.map((p) => ({
          photoId: p.id,
          corners: p.corners,
          rotation: p.rotation || 0
        }));
        const cropped = await cvWorker.call(
          'cropBatch',
          { bitmap: cropBitmap, jobs, margin: 0 },
          [cropBitmap]
        );
        for (const item of cropped) {
          setCroppedBlob(item.photoId, item.blob);
        }
      }

      renderScanList();
      updateGalleryBadge();
      if (!currentScanName) {
        selectScan(file.name);
      } else if (currentScanName === file.name) {
        draw();
      }
    }

    setProgress(100, 'Done!');
    setTimeout(hideProgress, 600);
    if (activeTab === 'gallery') renderGallery();
    showToast(`✅ Processed ${fileList.length} scan(s), found ${getAllPhotos().length} photos`);
  } catch (err) {
    hideProgress();
    showToast('❌ Processing failed: ' + err.message);
    console.error(err);
  }
}

/**
 * Generates a realistic synthetic flatbed scan (2400x3100) with 3 angled photos
 * for instant zero-setup testing of both RANSAC detection and AI orientation.
 */
async function loadDemoScan() {
  welcomeOverlay.classList.add('hidden');
  setProgress(10, 'Generating synthetic demo scan...');

  const W = 2400;
  const H = 3100;
  const demoCanvas = new OffscreenCanvas(W, H);
  const dctx = demoCanvas.getContext('2d');

  // Off-white flatbed scanner bed background
  dctx.fillStyle = '#f2f1ed';
  dctx.fillRect(0, 0, W, H);

  // Subtle scanner noise lines
  dctx.fillStyle = 'rgba(0,0,0,0.015)';
  for (let y = 0; y < H; y += 6) {
    dctx.fillRect(0, y, W, 1);
  }

  function drawFramedPhoto(cx, cy, pw, ph, angleDeg, drawScene) {
    dctx.save();
    dctx.translate(cx, cy);
    dctx.rotate((angleDeg * Math.PI) / 180);

    // Subtle drop shadow on scanner bed
    dctx.fillStyle = 'rgba(0, 0, 0, 0.14)';
    dctx.fillRect(-pw / 2 + 6, -ph / 2 + 6, pw, ph);

    // White photo paper border
    dctx.fillStyle = '#ffffff';
    dctx.fillRect(-pw / 2, -ph / 2, pw, ph);

    // Clip inner photo area
    const b = 18;
    dctx.beginPath();
    dctx.rect(-pw / 2 + b, -ph / 2 + b, pw - 2 * b, ph - 2 * b);
    dctx.clip();
    drawScene(dctx, -pw / 2 + b, -ph / 2 + b, pw - 2 * b, ph - 2 * b);
    dctx.restore();
  }

  // Photo 1: Upright Landscape (sky, sun, mountains, lake)
  drawFramedPhoto(1200, 720, 1500, 980, -3.5, (c, x, y, w, h) => {
    const sky = c.createLinearGradient(0, y, 0, y + h * 0.6);
    sky.addColorStop(0, '#1d4ed8');
    sky.addColorStop(1, '#93c5fd');
    c.fillStyle = sky;
    c.fillRect(x, y, w, h * 0.62);

    // Sun
    c.fillStyle = '#fde047';
    c.beginPath();
    c.arc(x + w * 0.78, y + h * 0.22, 85, 0, Math.PI * 2);
    c.fill();

    // Mountains
    c.fillStyle = '#334155';
    c.beginPath();
    c.moveTo(x, y + h * 0.62);
    c.lineTo(x + w * 0.25, y + h * 0.28);
    c.lineTo(x + w * 0.52, y + h * 0.62);
    c.lineTo(x + w * 0.75, y + h * 0.34);
    c.lineTo(x + w, y + h * 0.62);
    c.closePath();
    c.fill();

    // Lake/meadow
    c.fillStyle = '#15803d';
    c.fillRect(x, y + h * 0.62, w, h * 0.38);
  });

  // Photo 2: Portrait rotated 90° CW on scanbed (person/face)
  drawFramedPhoto(660, 2150, 960, 1260, 4.2, (c, x, y, w, h) => {
    c.save();
    c.translate(x + w / 2, y + h / 2);
    c.rotate(Math.PI / 2);
    const rw = h, rh = w;
    const rx = -rw / 2, ry = -rh / 2;

    c.fillStyle = '#e0f2fe';
    c.fillRect(rx, ry, rw, rh);

    // Shoulders
    c.fillStyle = '#1e3a8a';
    c.beginPath();
    c.ellipse(0, ry + rh * 0.92, rw * 0.34, rh * 0.28, 0, 0, Math.PI * 2);
    c.fill();

    // Head
    c.fillStyle = '#fdba74';
    c.beginPath();
    c.arc(0, ry + rh * 0.42, 130, 0, Math.PI * 2);
    c.fill();

    // Hair / Hat
    c.fillStyle = '#451a03';
    c.beginPath();
    c.arc(0, ry + rh * 0.36, 132, Math.PI, Math.PI * 2);
    c.fill();

    // Eyes & Smile
    c.fillStyle = '#0f172a';
    c.beginPath();
    c.arc(-45, ry + rh * 0.41, 14, 0, Math.PI * 2);
    c.arc(45, ry + rh * 0.41, 14, 0, Math.PI * 2);
    c.fill();
    c.strokeStyle = '#9a3412';
    c.lineWidth = 8;
    c.beginPath();
    c.arc(0, ry + rh * 0.46, 48, 0.2, Math.PI - 0.2);
    c.stroke();
    c.restore();
  });

  // Photo 3: House & Tree rotated 180° on scanbed
  drawFramedPhoto(1760, 2150, 920, 1180, -2.8, (c, x, y, w, h) => {
    c.save();
    c.translate(x + w / 2, y + h / 2);
    c.rotate(Math.PI);
    const rx = -w / 2, ry = -h / 2;

    c.fillStyle = '#bae6fd';
    c.fillRect(rx, ry, w, h * 0.68);
    c.fillStyle = '#22c55e';
    c.fillRect(rx, ry + h * 0.68, w, h * 0.32);

    // House
    c.fillStyle = '#fef3c7';
    c.fillRect(rx + w * 0.22, ry + h * 0.42, w * 0.42, h * 0.28);
    c.fillStyle = '#dc2626';
    c.beginPath();
    c.moveTo(rx + w * 0.18, ry + h * 0.42);
    c.lineTo(rx + w * 0.43, ry + h * 0.22);
    c.lineTo(rx + w * 0.68, ry + h * 0.42);
    c.closePath();
    c.fill();

    // Tree
    c.fillStyle = '#78350f';
    c.fillRect(rx + w * 0.77, ry + h * 0.52, 38, h * 0.18);
    c.fillStyle = '#166534';
    c.beginPath();
    c.arc(rx + w * 0.79, ry + h * 0.44, 110, 0, Math.PI * 2);
    c.fill();
    c.restore();
  });

  const blob = await demoCanvas.convertToBlob({ type: 'image/jpeg', quality: 0.92 });
  const demoFile = new File([blob], 'demo_scan_1.jpg', { type: 'image/jpeg' });
  await processScans([demoFile]);
}

function setFilter(filter) {
  currentFilter = filter;
  document.getElementById('filter-all').classList.toggle('active', filter === 'all');
  document.getElementById('filter-flagged').classList.toggle('active', filter === 'flagged');
  renderScanList();
}

function renderScanList() {
  const listEl = document.getElementById('scan-list');
  listEl.innerHTML = '';

  for (const name of Object.keys(manifestData.scans)) {
    const scan = manifestData.scans[name];
    const isFlagged = scan.photos.some((p) => p.flagged);
    if (currentFilter === 'flagged' && !isFlagged) continue;

    const item = document.createElement('div');
    item.className = `scan-item ${name === currentScanName ? 'active' : ''}`;
    item.onclick = () => selectScan(name);

    const badgeClass = isFlagged ? 'badge-warning' : 'badge-success';
    const badgeText = isFlagged ? 'FLAGGED' : `${scan.photos.length} Photos`;

    item.innerHTML = `
      <div>
        <div class="scan-name" title="${name}">${name}</div>
        <div class="scan-meta">${scan.width} x ${scan.height} px</div>
      </div>
      <span class="badge ${badgeClass}">${badgeText}</span>
    `;
    listEl.appendChild(item);
  }
}

function selectScan(name) {
  currentScanName = name;
  selectedPhotoIdx = -1;
  imageLoaded = false;
  renderScanList();

  const scan = manifestData.scans[name];
  document.getElementById('current-scan-title').innerText = `${name} (${scan.photos.length} Photos)`;

  const file = scanFiles.get(name);
  if (!file) {
    draw();
    showToast(`No image file loaded for ${name}`);
    return;
  }

  if (scanImageUrl) URL.revokeObjectURL(scanImageUrl);
  scanImageUrl = URL.createObjectURL(file);
  scanImage = new Image();
  scanImage.onload = () => {
    imageLoaded = true;
    resetZoom();
  };
  scanImage.src = scanImageUrl;
}

function resizeCanvas() {
  if (activeTab !== 'editor') return;
  canvas.width = container.clientWidth;
  canvas.height = container.clientHeight;
  draw();
}
window.addEventListener('resize', resizeCanvas);

function resetZoom() {
  if (!imageLoaded || activeTab !== 'editor') return;
  resizeCanvas();
  const cw = container.clientWidth;
  const ch = container.clientHeight;
  scale = Math.min(cw / scanImage.width, ch / scanImage.height) * 0.92;
  panX = (cw - scanImage.width * scale) / 2;
  panY = (ch - scanImage.height * scale) / 2;
  draw();
}

function zoomIn() {
  scale *= 1.2;
  draw();
}

function zoomOut() {
  scale /= 1.2;
  draw();
}

function toggleDebugOverlay() {
  showDebugOverlay = !showDebugOverlay;
  document.getElementById('debug-toggle-btn').classList.toggle('active-toggle', showDebugOverlay);
  draw();
}

function imgToCanvas(x, y) {
  return { x: x * scale + panX, y: y * scale + panY };
}

function canvasToImg(x, y) {
  return { x: (x - panX) / scale, y: (y - panY) / scale };
}

function draw() {
  if (activeTab !== 'editor') return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!imageLoaded || !currentScanName) {
    updateInfoCard();
    return;
  }

  ctx.drawImage(scanImage, panX, panY, scanImage.width * scale, scanImage.height * scale);
  const scan = manifestData.scans[currentScanName];

  if (showDebugOverlay) {
    const pts = scanDebugPoints.get(currentScanName) || [];
    ctx.fillStyle = '#ef4444';
    for (const pt of pts) {
      const cp = imgToCanvas(pt[0], pt[1]);
      ctx.fillRect(cp.x - 1.5, cp.y - 1.5, 3, 3);
    }
  }

  scan.photos.forEach((photo, pIdx) => {
    const isSelected = pIdx === selectedPhotoIdx;
    const corners = photo.corners.map((c) => imgToCanvas(c[0], c[1]));

    ctx.beginPath();
    ctx.moveTo(corners[0].x, corners[0].y);
    for (let i = 1; i < 4; i++) ctx.lineTo(corners[i].x, corners[i].y);
    ctx.closePath();

    if (isSelected) {
      ctx.fillStyle = 'rgba(56, 189, 248, 0.25)';
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
    } else if (photo.flagged) {
      ctx.fillStyle = 'rgba(245, 158, 11, 0.18)';
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.5;
    } else {
      ctx.fillStyle = 'rgba(34, 197, 94, 0.15)';
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 1.5;
    }
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = isSelected ? '#38bdf8' : (photo.flagged ? '#f59e0b' : '#22c55e');
    ctx.font = 'bold 13px sans-serif';
    ctx.fillText(`Photo ${pIdx + 1}`, corners[0].x + 8, corners[0].y - 8);

    // Highlight hovered or dragged edge
    const activeEdgeIdx =
      dragState?.mode === 'edge' && dragState.photoIdx === pIdx
        ? dragState.index
        : !dragState && hoverTarget?.type === 'edge' && hoverTarget.photoIdx === pIdx
          ? hoverTarget.index
          : -1;
    if (activeEdgeIdx >= 0) {
      const p1 = corners[activeEdgeIdx];
      const p2 = corners[(activeEdgeIdx + 1) % 4];
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 4;
      ctx.stroke();
    }

    const activeCornerIdx =
      dragState?.mode === 'corner' && dragState.photoIdx === pIdx
        ? dragState.index
        : !dragState && hoverTarget?.type === 'corner' && hoverTarget.photoIdx === pIdx
          ? hoverTarget.index
          : -1;

    corners.forEach((pt, hIdx) => {
      if (hIdx === activeCornerIdx) {
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 10, 0, Math.PI * 2);
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, isSelected || hIdx === activeCornerIdx ? 6 : 4, 0, Math.PI * 2);
      ctx.fillStyle = isSelected || hIdx === activeCornerIdx ? '#ffffff' : (photo.flagged ? '#f59e0b' : '#22c55e');
      ctx.fill();
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });
  });

  updateInfoCard();
}

function updateInfoCard() {
  const card = document.getElementById('info-card');
  if (selectedPhotoIdx < 0 || !currentScanName || !manifestData.scans[currentScanName]?.photos[selectedPhotoIdx]) {
    card.style.display = 'none';
    return;
  }
  const photo = manifestData.scans[currentScanName].photos[selectedPhotoIdx];
  card.style.display = 'block';

  document.getElementById('info-photo-id').innerText = photo.id;
  document.getElementById('info-status').innerText = photo.flagged ? 'FLAGGED' : 'VALID';
  document.getElementById('info-status').style.color = photo.flagged ? 'var(--warning)' : 'var(--success)';

  const thumb = document.getElementById('info-crop-thumb');
  const cropUrl = croppedUrls.get(photo.id);
  if (thumb && cropUrl) {
    thumb.src = cropUrl;
    thumb.style.display = 'block';
  } else if (thumb) {
    thumb.style.display = 'none';
  }

  const c = photo.corners;
  const w = Math.round(Math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1]));
  const h = Math.round(Math.hypot(c[3][0] - c[0][0], c[3][1] - c[0][1]));
  document.getElementById('info-size').innerText = `${w} x ${h} px`;
  document.getElementById('info-aspect').innerText = (Math.max(w, h) / Math.max(1, Math.min(w, h))).toFixed(2);

  const flagRow = document.getElementById('info-flag-row');
  if (photo.flagged && photo.flag_reasons?.length > 0) {
    flagRow.style.display = 'flex';
    document.getElementById('info-flag-reason').innerText = photo.flag_reasons.join(', ');
  } else {
    flagRow.style.display = 'none';
  }
}

function recomputePhotoFlags(photo) {
  const c = photo.corners;
  const vecs = [];
  for (let i = 0; i < 4; i++) {
    const p1 = c[i];
    const p2 = c[(i + 1) % 4];
    const vx = p2[0] - p1[0];
    const vy = p2[1] - p1[1];
    const norm = Math.max(1e-5, Math.hypot(vx, vy));
    vecs.push([vx / norm, vy / norm]);
  }
  let flagged = false;
  const reasons = [];
  for (let i = 0; i < 4; i++) {
    const v1 = vecs[i];
    const prev = vecs[(i + 3) % 4];
    const v2 = [-prev[0], -prev[1]];
    const dot = Math.max(-1, Math.min(1, v1[0] * v2[0] + v1[1] * v2[1]));
    const ang = (Math.acos(dot) * 180) / Math.PI;
    if (Math.abs(ang - 90) > 10) {
      flagged = true;
      reasons.push(`Corner ${i + 1} angle (${ang.toFixed(1)}°) deviates from 90°`);
    }
  }
  photo.flagged = flagged;
  photo.flag_reasons = reasons;
}

function distToSegment(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-6) return Math.hypot(px - x1, py - y1);
  const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / lenSq));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function getPhotoTestOrder(photos) {
  const order = [];
  if (selectedPhotoIdx >= 0 && selectedPhotoIdx < photos.length) {
    order.push(selectedPhotoIdx);
  }
  for (let i = photos.length - 1; i >= 0; i--) {
    if (i !== selectedPhotoIdx) order.push(i);
  }
  return order;
}

function hitTestCanvas(mouseX, mouseY) {
  if (!currentScanName || !manifestData.scans[currentScanName]) return null;
  const photos = manifestData.scans[currentScanName].photos;
  const order = getPhotoTestOrder(photos);

  // 1. Corners
  for (const pIdx of order) {
    const corners = photos[pIdx].corners;
    for (let hIdx = 0; hIdx < 4; hIdx++) {
      const pt = imgToCanvas(corners[hIdx][0], corners[hIdx][1]);
      if (Math.hypot(mouseX - pt.x, mouseY - pt.y) <= 11) {
        return { type: 'corner', photoIdx: pIdx, index: hIdx };
      }
    }
  }

  // 2. Edges
  for (const pIdx of order) {
    const corners = photos[pIdx].corners.map((c) => imgToCanvas(c[0], c[1]));
    for (let eIdx = 0; eIdx < 4; eIdx++) {
      const p1 = corners[eIdx];
      const p2 = corners[(eIdx + 1) % 4];
      if (distToSegment(mouseX, mouseY, p1.x, p1.y, p2.x, p2.y) <= 8) {
        return { type: 'edge', photoIdx: pIdx, index: eIdx };
      }
    }
  }

  // 3. Inside box
  for (const pIdx of order) {
    const corners = photos[pIdx].corners.map((c) => imgToCanvas(c[0], c[1]));
    if (pointInPolygon({ x: mouseX, y: mouseY }, corners)) {
      return { type: 'box', photoIdx: pIdx, index: -1 };
    }
  }

  return null;
}

function getEdgeResizeCursor(photoIdx, edgeIdx) {
  const photos = manifestData.scans[currentScanName]?.photos;
  if (!photos || !photos[photoIdx]) return 'move';
  const c = photos[photoIdx].corners;
  const p1 = c[edgeIdx];
  const p2 = c[(edgeIdx + 1) % 4];
  // Normal angle in degrees (0 = horizontal, 90 = vertical)
  let deg = (Math.atan2(-(p2[0] - p1[0]), p2[1] - p1[1]) * 180) / Math.PI;
  deg = ((deg % 180) + 180) % 180;
  if (deg < 22.5 || deg >= 157.5) return 'ew-resize';
  if (deg < 67.5) return 'nesw-resize';
  if (deg < 112.5) return 'ns-resize';
  return 'nwse-resize';
}

function updateHoverUI(mouseX, mouseY, shiftKey) {
  const CORNER_LABELS = ['TL', 'TR', 'BR', 'BL'];
  const EDGE_LABELS = ['Top', 'Right', 'Bottom', 'Left'];
  let tooltipText = '';
  let cursor = 'grab';

  if (dragState?.mode === 'pan') {
    cursor = 'grabbing';
    tooltipText = 'Panning view';
  } else if (shiftKey && !dragState) {
    cursor = 'grab';
    tooltipText = 'Drag to pan';
  } else {
    const target = dragState
      ? { type: dragState.mode, photoIdx: dragState.photoIdx, index: dragState.index }
      : hoverTarget;

    if (target?.type === 'corner') {
      cursor = 'move';
      tooltipText = `Drag corner (${CORNER_LABELS[target.index] || target.index + 1})`;
    } else if (target?.type === 'edge') {
      cursor = getEdgeResizeCursor(target.photoIdx, target.index);
      tooltipText = `Drag edge (${EDGE_LABELS[target.index] || target.index + 1})`;
    } else if (target?.type === 'box') {
      cursor = dragState ? 'grabbing' : 'grab';
      tooltipText = `Drag to move Photo ${target.photoIdx + 1}`;
    }
  }

  container.style.cursor = cursor;
  if (tooltipText && mouseX !== null && mouseY !== null) {
    canvasTooltip.innerText = tooltipText;
    canvasTooltip.style.display = 'block';
    const maxX = Math.max(8, container.clientWidth - canvasTooltip.offsetWidth - 8);
    const maxY = Math.max(8, container.clientHeight - canvasTooltip.offsetHeight - 8);
    canvasTooltip.style.left = `${Math.min(maxX, Math.max(8, mouseX + 14))}px`;
    canvasTooltip.style.top = `${Math.min(maxY, Math.max(8, mouseY + 14))}px`;
  } else {
    canvasTooltip.style.display = 'none';
  }
}

function sameHoverTarget(a, b) {
  if (a === b) return true;
  if (!a || !b) return false;
  return a.type === b.type && a.photoIdx === b.photoIdx && a.index === b.index;
}

canvas.addEventListener('auxclick', (e) => {
  if (e.button === 1) e.preventDefault();
});

canvas.addEventListener('mousedown', (e) => {
  if (activeTab !== 'editor' || !currentScanName) return;
  if (e.button !== 0 && e.button !== 1) return;
  e.preventDefault();

  const rect = canvas.getBoundingClientRect();
  const mouseX = e.clientX - rect.left;
  const mouseY = e.clientY - rect.top;
  lastMousePos = { x: mouseX, y: mouseY };

  // Middle-click or Shift+Left-click always pans
  if (e.button === 1 || (e.button === 0 && e.shiftKey)) {
    dragState = {
      mode: 'pan',
      wasPanOverride: true,
      startMouseX: mouseX,
      startMouseY: mouseY,
      startPanX: panX,
      startPanY: panY,
      moved: false
    };
    updateHoverUI(mouseX, mouseY, e.shiftKey);
    return;
  }

  const hit = hitTestCanvas(mouseX, mouseY);
  if (hit) {
    selectedPhotoIdx = hit.photoIdx;
    const photo = manifestData.scans[currentScanName].photos[hit.photoIdx];
    const imgPt = canvasToImg(mouseX, mouseY);
    dragState = {
      mode: hit.type,
      photoIdx: hit.photoIdx,
      index: hit.index,
      startMouseX: mouseX,
      startMouseY: mouseY,
      startImgX: imgPt.x,
      startImgY: imgPt.y,
      origCorners: photo.corners.map((c) => [...c]),
      moved: false,
      historySaved: false
    };
    draw();
    updateHoverUI(mouseX, mouseY, e.shiftKey);
    return;
  }

  dragState = {
    mode: 'pan',
    wasPanOverride: false,
    startMouseX: mouseX,
    startMouseY: mouseY,
    startPanX: panX,
    startPanY: panY,
    moved: false
  };
  updateHoverUI(mouseX, mouseY, e.shiftKey);
});

async function finishDrag() {
  if (!dragState) return;
  // Clear dragState synchronously BEFORE any await so a handle can never stay stuck
  const finished = dragState;
  dragState = null;

  if (lastMousePos) {
    hoverTarget = hitTestCanvas(lastMousePos.x, lastMousePos.y);
    updateHoverUI(lastMousePos.x, lastMousePos.y, false);
  } else {
    container.style.cursor = 'grab';
    canvasTooltip.style.display = 'none';
  }

  if (finished.mode === 'pan') {
    if (!finished.moved && !finished.wasPanOverride) {
      selectedPhotoIdx = -1;
      draw();
    }
    return;
  }

  if (finished.moved && currentScanName) {
    const photo = manifestData.scans[currentScanName]?.photos[finished.photoIdx];
    if (photo) {
      renderScanList();
      try {
        await recropSinglePhoto(currentScanName, photo);
      } catch (err) {
        console.error('Re-crop after drag failed:', err);
      }
      updateInfoCard();
    }
  }
}

window.addEventListener('mousemove', (e) => {
  if (activeTab !== 'editor') return;

  if (dragState && e.buttons === 0) {
    finishDrag();
    return;
  }

  const rect = canvas.getBoundingClientRect();
  const mouseX = e.clientX - rect.left;
  const mouseY = e.clientY - rect.top;

  if (dragState) {
    lastMousePos = { x: mouseX, y: mouseY };
    const dx = mouseX - dragState.startMouseX;
    const dy = mouseY - dragState.startMouseY;

    if (!dragState.moved && Math.hypot(dx, dy) > 1.5) {
      dragState.moved = true;
      if (dragState.mode !== 'pan' && !dragState.historySaved) {
        saveStateToHistory();
        dragState.historySaved = true;
      }
    }

    if (dragState.mode === 'pan') {
      panX = dragState.startPanX + dx;
      panY = dragState.startPanY + dy;
      draw();
    } else if (currentScanName) {
      const photo = manifestData.scans[currentScanName]?.photos[dragState.photoIdx];
      if (!photo) return;
      const imgPt = canvasToImg(mouseX, mouseY);
      const dImgX = imgPt.x - dragState.startImgX;
      const dImgY = imgPt.y - dragState.startImgY;

      if (dragState.mode === 'corner') {
        photo.corners[dragState.index] = [
          Math.round(imgPt.x * 100) / 100,
          Math.round(imgPt.y * 100) / 100
        ];
      } else if (dragState.mode === 'edge') {
        const i1 = dragState.index;
        const i2 = (dragState.index + 1) % 4;
        photo.corners[i1] = [
          Math.round((dragState.origCorners[i1][0] + dImgX) * 100) / 100,
          Math.round((dragState.origCorners[i1][1] + dImgY) * 100) / 100
        ];
        photo.corners[i2] = [
          Math.round((dragState.origCorners[i2][0] + dImgX) * 100) / 100,
          Math.round((dragState.origCorners[i2][1] + dImgY) * 100) / 100
        ];
      } else if (dragState.mode === 'box') {
        photo.corners = dragState.origCorners.map(([ox, oy]) => [
          Math.round((ox + dImgX) * 100) / 100,
          Math.round((oy + dImgY) * 100) / 100
        ]);
      }

      recomputePhotoFlags(photo);
      draw();
    }

    updateHoverUI(mouseX, mouseY, e.shiftKey);
    return;
  }

  // Hover detection when not dragging
  const inside = mouseX >= 0 && mouseY >= 0 && mouseX <= rect.width && mouseY <= rect.height;
  if (!inside) {
    if (hoverTarget) {
      hoverTarget = null;
      draw();
    }
    canvasTooltip.style.display = 'none';
    lastMousePos = null;
    return;
  }

  lastMousePos = { x: mouseX, y: mouseY };
  const nextHover = e.shiftKey ? null : hitTestCanvas(mouseX, mouseY);
  if (!sameHoverTarget(hoverTarget, nextHover)) {
    hoverTarget = nextHover;
    draw();
  }
  updateHoverUI(mouseX, mouseY, e.shiftKey);
});

window.addEventListener('mouseup', () => {
  if (dragState) finishDrag();
});

window.addEventListener('blur', () => {
  if (dragState) finishDrag();
});

canvas.addEventListener('mouseleave', () => {
  if (!dragState) {
    lastMousePos = null;
    if (hoverTarget) {
      hoverTarget = null;
      draw();
    }
    canvasTooltip.style.display = 'none';
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Shift' && activeTab === 'editor' && lastMousePos && !dragState) {
    updateHoverUI(lastMousePos.x, lastMousePos.y, true);
  }
});

document.addEventListener('keyup', (e) => {
  if (e.key === 'Shift' && activeTab === 'editor' && lastMousePos && !dragState) {
    hoverTarget = hitTestCanvas(lastMousePos.x, lastMousePos.y);
    draw();
    updateHoverUI(lastMousePos.x, lastMousePos.y, false);
  }
});

container.addEventListener('wheel', (e) => {
  if (activeTab !== 'editor') return;
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const mouseX = e.clientX - rect.left;
  const mouseY = e.clientY - rect.top;
  const zoomFactor = e.deltaY < 0 ? 1.12 : 0.89;
  const newScale = Math.max(0.05, Math.min(20, scale * zoomFactor));
  panX = mouseX - ((mouseX - panX) / scale) * newScale;
  panY = mouseY - ((mouseY - panY) / scale) * newScale;
  scale = newScale;
  draw();
}, { passive: false });

function pointInPolygon(pt, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x, yi = poly[i].y;
    const xj = poly[j].x, yj = poly[j].y;
    const intersect = (yi > pt.y) !== (yj > pt.y) && pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

async function recropSinglePhoto(scanName, photo) {
  const file = scanFiles.get(scanName);
  if (!file) return;
  const bitmap = await createImageBitmap(file);
  const cropped = await cvWorker.call(
    'cropBatch',
    {
      bitmap,
      jobs: [{ photoId: photo.id, corners: photo.corners, rotation: photo.rotation || 0 }],
      margin: 0
    },
    [bitmap]
  );
  for (const item of cropped) {
    setCroppedBlob(item.photoId, item.blob);
  }
}

async function addPhotoCrop() {
  if (!currentScanName) return;
  saveStateToHistory();
  const scan = manifestData.scans[currentScanName];
  const cx = scan.width / 2;
  const cy = scan.height / 2;
  const w = Math.min(1200, Math.round(scan.width * 0.4));
  const h = Math.min(800, Math.round(scan.height * 0.3));

  const newCorners = [
    [cx - w / 2, cy - h / 2],
    [cx + w / 2, cy - h / 2],
    [cx + w / 2, cy + h / 2],
    [cx - w / 2, cy + h / 2]
  ];

  const baseName = currentScanName.replace(/\.[^/.]+$/, '');
  let idx = scan.photos.length + 1;
  while (scan.photos.some((p) => p.id === `${baseName}_photo_${idx}`)) idx++;

  const newPhoto = {
    id: `${baseName}_photo_${idx}`,
    corners: newCorners,
    flagged: false,
    flag_reasons: [],
    rotation: 0,
    rotation_method: ''
  };

  scan.photos.push(newPhoto);
  selectedPhotoIdx = scan.photos.length - 1;
  await recropSinglePhoto(currentScanName, newPhoto);
  draw();
  renderScanList();
  updateGalleryBadge();
  showToast('➕ Added new photo crop');
}

function deleteSelectedCrop() {
  if (!currentScanName || selectedPhotoIdx < 0) return;
  saveStateToHistory();
  const scan = manifestData.scans[currentScanName];
  const removed = scan.photos.splice(selectedPhotoIdx, 1)[0];
  if (removed) {
    croppedBlobs.delete(removed.id);
    const oldUrl = croppedUrls.get(removed.id);
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    croppedUrls.delete(removed.id);
  }
  selectedPhotoIdx = -1;
  draw();
  renderScanList();
  updateGalleryBadge();
  showToast('🗑️ Deleted crop polygon');
}

async function snapSelectedOrScanQuads() {
  if (!currentScanName) {
    showToast('Select a scan first');
    return;
  }
  const file = scanFiles.get(currentScanName);
  const scan = manifestData.scans[currentScanName];
  if (!file || !scan || scan.photos.length === 0) {
    showToast('No quads or scan image available to snap');
    return;
  }

  const targetPhotos = selectedPhotoIdx >= 0 ? [scan.photos[selectedPhotoIdx]] : scan.photos;
  const margin = getCropMargin();
  saveStateToHistory();
  setProgress(15, `Snapping ${targetPhotos.length} quad(s) to photo edges...`);

  try {
    await cvWorker.call('init');
    const bitmap = await createImageBitmap(file);
    const quads = targetPhotos.map((p) => ({ photoId: p.id, corners: p.corners }));
    const { refinedPhotos, debugPoints } = await cvWorker.call(
      'refineQuads',
      { bitmap, quads, margin, searchRadius: 35, maxDisplacement: 50.0 },
      [bitmap]
    );

    const refinedMap = new Map(refinedPhotos.map((r) => [r.photoId, r]));
    for (const p of targetPhotos) {
      const ref = refinedMap.get(p.id);
      if (ref) {
        p.corners = ref.corners;
        p.flagged = ref.flagged;
        p.flag_reasons = ref.flag_reasons;
      }
    }
    scanDebugPoints.set(currentScanName, debugPoints);

    setProgress(70, `Re-cropping ${targetPhotos.length} snapped photo(s)...`);
    const cropBitmap = await createImageBitmap(file);
    const jobs = targetPhotos.map((p) => ({
      photoId: p.id,
      corners: p.corners,
      rotation: p.rotation || 0
    }));
    const cropped = await cvWorker.call('cropBatch', { bitmap: cropBitmap, jobs, margin: 0 }, [cropBitmap]);
    for (const item of cropped) {
      setCroppedBlob(item.photoId, item.blob);
    }

    hideProgress();
    renderScanList();
    draw();
    if (activeTab === 'gallery') renderGallery();
    showToast(`🧲 Snapped ${targetPhotos.length} quad(s) to photo edges`);
  } catch (err) {
    hideProgress();
    showToast('❌ Snap failed: ' + err.message);
  }
}

async function redetectCurrentScan() {
  if (!currentScanName) {
    showToast('Select a scan first');
    return;
  }
  const file = scanFiles.get(currentScanName);
  if (!file) {
    showToast(`No image file loaded for ${currentScanName}`);
    return;
  }

  const margin = getCropMargin();
  saveStateToHistory();
  setProgress(15, `Re-detecting photos in ${currentScanName}...`);

  try {
    await cvWorker.call('init');
    const oldScan = manifestData.scans[currentScanName];
    if (oldScan) {
      for (const p of oldScan.photos) {
        croppedBlobs.delete(p.id);
        const oldUrl = croppedUrls.get(p.id);
        if (oldUrl) URL.revokeObjectURL(oldUrl);
        croppedUrls.delete(p.id);
      }
    }

    const detectBitmap = await createImageBitmap(file);
    const detected = await cvWorker.call(
      'detect',
      { bitmap: detectBitmap, fileName: currentScanName, margin },
      [detectBitmap]
    );
    scanDebugPoints.set(currentScanName, detected.debugPoints);
    manifestData.scans[currentScanName] = {
      width: detected.width,
      height: detected.height,
      photo_count: detected.photos.length,
      photos: detected.photos
    };

    if (detected.photos.length > 0) {
      setProgress(65, `Cropping ${detected.photos.length} detected photo(s)...`);
      const cropBitmap = await createImageBitmap(file);
      const jobs = detected.photos.map((p) => ({
        photoId: p.id,
        corners: p.corners,
        rotation: p.rotation || 0
      }));
      const cropped = await cvWorker.call('cropBatch', { bitmap: cropBitmap, jobs, margin: 0 }, [cropBitmap]);
      for (const item of cropped) {
        setCroppedBlob(item.photoId, item.blob);
      }
    }

    selectedPhotoIdx = -1;
    hideProgress();
    renderScanList();
    updateGalleryBadge();
    draw();
    if (activeTab === 'gallery') renderGallery();
    showToast(`🔄 Re-detected ${detected.photos.length} photo(s) in ${currentScanName}`);
  } catch (err) {
    hideProgress();
    showToast('❌ Re-detect failed: ' + err.message);
  }
}

async function recropAllPhotos() {
  const scanNames = Object.keys(manifestData.scans).filter((n) => scanFiles.has(n));
  if (scanNames.length === 0) {
    showToast('No scan files loaded');
    return;
  }
  activeCancelFlag = false;
  const margin = getCropMargin();

  try {
    await cvWorker.call('init');
    for (let i = 0; i < scanNames.length; i++) {
      if (activeCancelFlag) break;
      const name = scanNames[i];
      const scanInfo = manifestData.scans[name];
      setProgress(Math.round((i / scanNames.length) * 100), `Re-cropping ${name} (${i + 1}/${scanNames.length})...`);
      if (scanInfo.photos.length === 0) continue;

      const bitmap = await createImageBitmap(scanFiles.get(name));
      const jobs = scanInfo.photos.map((p) => ({
        photoId: p.id,
        corners: p.corners,
        rotation: p.rotation || 0
      }));
      const cropped = await cvWorker.call('cropBatch', { bitmap, jobs, margin }, [bitmap]);
      for (const item of cropped) {
        setCroppedBlob(item.photoId, item.blob);
      }
    }
    setProgress(100, 'Re-crop complete!');
    setTimeout(hideProgress, 600);
    updateInfoCard();
    if (activeTab === 'gallery') renderGallery();
    showToast('✅ All photos successfully cropped!');
  } catch (err) {
    hideProgress();
    showToast('❌ Re-crop failed: ' + err.message);
  }
}

async function rotateSelectedPhoto(deg) {
  if (selectedPhotoIdx < 0 || !currentScanName) return;
  const photo = manifestData.scans[currentScanName].photos[selectedPhotoIdx];
  const blob = croppedBlobs.get(photo.id);
  if (!blob) return;

  const bitmap = await createImageBitmap(blob);
  const { blob: rotatedBlob } = await cvWorker.call('rotate', { bitmap, angle: deg }, [bitmap]);
  setCroppedBlob(photo.id, rotatedBlob);
  photo.rotation = ((photo.rotation || 0) + deg + 360) % 360;
  photo.rotation_method = 'manual';
  updateInfoCard();
  showToast(`✅ Rotated ${photo.id} by ${deg}°`);
}

function renderGallery() {
  const grid = document.getElementById('gallery-grid');
  if (!grid) return;

  const query = (document.getElementById('gallery-search')?.value || '').toLowerCase();
  const photos = getAllPhotos();
  updateGalleryBadge();

  const filtered = photos.filter((p) => p.id.toLowerCase().includes(query) || p.scanName.toLowerCase().includes(query));
  document.getElementById('gallery-status-label').innerText = `Showing ${filtered.length} of ${photos.length} Cropped Photos`;

  grid.innerHTML = '';
  const ccwIconSvg = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>`;
  const cwIconSvg = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/></svg>`;

  for (const photo of filtered) {
    const card = document.createElement('div');
    card.className = 'gallery-card';

    const savedRot = photo.rotation || 0;
    const pendingDelta = pendingRotations[photo.id] || 0;
    const visualAngle = ((savedRot + pendingDelta) % 360 + 360) % 360;

    const method = photo.rotation_method || '';
    let methodIcon = '✅';
    if (method === 'efficientnet_v2' || method === 'mobilenet_v2') methodIcon = '🧠 EfficientNet';
    else if (method === 'manual') methodIcon = '✋ Manual';

    const hasPending = (pendingDelta % 360) !== 0;
    const rotBadgeText = hasPending
      ? `✋ Pending (${visualAngle}°)`
      : savedRot > 0
        ? `${methodIcon} (${savedRot}°)`
        : `${methodIcon} Upright`;

    const imgUrl = croppedUrls.get(photo.id) || '';

    card.innerHTML = `
      <div class="gallery-img-wrapper">
        <button class="mini-rot-btn rot-ccw" title="Rotate 90° CCW">${ccwIconSvg}</button>
        <button class="mini-rot-btn rot-cw" title="Rotate 90° CW">${cwIconSvg}</button>
        <img id="thumb-${photo.id}" src="${imgUrl}" alt="${photo.id}" style="transform: rotate(${pendingDelta}deg); transition: transform 0.15s ease-in-out;">
      </div>
      <div class="gallery-card-footer">
        <div class="gallery-photo-id" title="${photo.id}">${photo.id}</div>
        <span class="rot-badge" id="badge-${photo.id}">${rotBadgeText}</span>
      </div>
    `;

    card.querySelector('.rot-ccw').onclick = (e) => {
      e.stopPropagation();
      rotateGalleryPhoto(photo.id, -90);
    };
    card.querySelector('.rot-cw').onclick = (e) => {
      e.stopPropagation();
      rotateGalleryPhoto(photo.id, 90);
    };

    grid.appendChild(card);
  }

  updateSaveRotationsButton();
}

function rotateGalleryPhoto(photoId, deg) {
  const currentDelta = pendingRotations[photoId] || 0;
  const newDelta = (currentDelta + deg) % 360;
  pendingRotations[photoId] = newDelta;

  const found = findPhotoById(photoId);
  const savedRot = found ? (found.photo.rotation || 0) : 0;
  const visualAngle = ((savedRot + newDelta) % 360 + 360) % 360;

  const thumbEl = document.getElementById(`thumb-${photoId}`);
  if (thumbEl) {
    thumbEl.style.transform = `rotate(${newDelta}deg)`;
    thumbEl.style.transition = 'transform 0.15s ease-in-out';
  }

  const badgeEl = document.getElementById(`badge-${photoId}`);
  if (badgeEl) {
    const hasPending = (newDelta % 360) !== 0;
    const method = found ? (found.photo.rotation_method || 'manual') : 'manual';
    let methodIcon = '✋ Manual';
    if (method === 'efficientnet_v2' || method === 'mobilenet_v2') methodIcon = '🧠 EfficientNet';
    badgeEl.innerText = hasPending
      ? `✋ Pending (${visualAngle}°)`
      : savedRot > 0
        ? `${methodIcon} (${savedRot}°)`
        : `${methodIcon} Upright`;
  }

  updateSaveRotationsButton();
}

function updateSaveRotationsButton() {
  const modifiedCount = Object.keys(pendingRotations).filter((id) => (pendingRotations[id] % 360) !== 0).length;
  const saveBtn = document.getElementById('save-rotations-btn');
  if (!saveBtn) return;
  if (modifiedCount > 0) {
    saveBtn.style.display = 'inline-flex';
    saveBtn.innerText = `💾 Apply (${modifiedCount}) Rotations`;
  } else {
    saveBtn.style.display = 'none';
  }
}

async function applyAndSaveRotations() {
  const entries = Object.entries(pendingRotations).filter(([, deg]) => (deg % 360) !== 0);
  if (entries.length === 0) return;

  setProgress(10, `Applying ${entries.length} manual rotations...`);
  try {
    for (let i = 0; i < entries.length; i++) {
      const [photoId, deg] = entries[i];
      const blob = croppedBlobs.get(photoId);
      const found = findPhotoById(photoId);
      if (!blob || !found) continue;

      const bitmap = await createImageBitmap(blob);
      const { blob: rotatedBlob } = await cvWorker.call('rotate', { bitmap, angle: deg }, [bitmap]);
      setCroppedBlob(photoId, rotatedBlob);
      found.photo.rotation = ((found.photo.rotation || 0) + deg + 360) % 360;
      found.photo.rotation_method = 'manual';
      setProgress(Math.round(((i + 1) / entries.length) * 100), `Applied rotation ${i + 1}/${entries.length}`);
    }
    pendingRotations = {};
    hideProgress();
    renderGallery();
    showToast(`✅ Applied rotations to ${entries.length} photo(s)`);
  } catch (err) {
    hideProgress();
    showToast('❌ Failed to apply rotations: ' + err.message);
  }
}

async function autoRotateAll() {
  const photos = getAllPhotos().filter((p) => croppedBlobs.has(p.id));
  if (photos.length === 0) {
    showToast('No cropped photos available to auto-rotate');
    return;
  }

  activeCancelFlag = false;
  setProgress(0, 'Preparing EfficientNetV2 ONNX model...');

  try {
    const { provider } = await ortWorker.call('init');
    let rotatedCount = 0;

    for (let i = 0; i < photos.length; i++) {
      if (activeCancelFlag) break;
      const item = photos[i];
      const blob = croppedBlobs.get(item.id);
      if (!blob) continue;

      setProgress(
        Math.round((i / photos.length) * 100),
        `Classifying orientation (${provider.toUpperCase()}) ${i + 1}/${photos.length}: ${item.id}`
      );

      const bitmap = await createImageBitmap(blob);
      const { angle } = await ortWorker.call('classify', { bitmap }, [bitmap]);

      const found = findPhotoById(item.id);
      if (found) {
        found.photo.rotation_method = 'efficientnet_v2';
        if (angle !== 0) {
          const rotBitmap = await createImageBitmap(blob);
          const { blob: rotatedBlob } = await cvWorker.call('rotate', { bitmap: rotBitmap, angle }, [rotBitmap]);
          setCroppedBlob(item.id, rotatedBlob);
          found.photo.rotation = ((found.photo.rotation || 0) + angle) % 360;
          rotatedCount++;
        }
      }
    }

    setProgress(100, `Auto-rotate complete (${rotatedCount} rotated)`);
    setTimeout(hideProgress, 700);
    if (activeTab === 'gallery') renderGallery();
    else updateInfoCard();
    showToast(`✅ Auto-rotated ${rotatedCount} of ${photos.length} photo(s) via ${provider.toUpperCase()}`);
  } catch (err) {
    hideProgress();
    showToast('❌ Auto-rotate failed: ' + err.message);
    console.error(err);
  }
}

// Exports: Manifest JSON, Debug Overlays ZIP, Cropped Photos ZIP, Directory Save
function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadManifestJson() {
  const jsonStr = JSON.stringify(manifestData, null, 2);
  const blob = new Blob([jsonStr], { type: 'application/json' });
  triggerDownload(blob, 'crops_manifest.json');
  showToast('💾 Downloaded crops_manifest.json');
}

async function downloadCroppedZip() {
  const photos = getAllPhotos().filter((p) => croppedBlobs.has(p.id));
  if (photos.length === 0) {
    showToast('No cropped photos to download');
    return;
  }

  setProgress(10, `Packaging ${photos.length} cropped photos into ZIP...`);
  try {
    const zipEntries = {};
    for (let i = 0; i < photos.length; i++) {
      const p = photos[i];
      const blob = croppedBlobs.get(p.id);
      zipEntries[`${p.id}.jpg`] = new Uint8Array(await blob.arrayBuffer());
    }
    zipEntries['crops_manifest.json'] = new TextEncoder().encode(JSON.stringify(manifestData, null, 2));

    const zipped = zipSync(zipEntries, { level: 0 });
    const zipBlob = new Blob([zipped], { type: 'application/zip' });
    triggerDownload(zipBlob, 'cropped_photos.zip');
    hideProgress();
    showToast(`📦 Downloaded ${photos.length} cropped photos (ZIP)`);
  } catch (err) {
    hideProgress();
    showToast('❌ ZIP export failed: ' + err.message);
  }
}

async function exportDebugOverlaysZip() {
  const scanNames = Object.keys(manifestData.scans).filter((n) => scanFiles.has(n));
  if (scanNames.length === 0) {
    showToast('No scans loaded for debug export');
    return;
  }

  setProgress(5, 'Rendering debug overlays...');
  try {
    const zipEntries = {};
    const colors = ['#22c55e', '#f59e0b', '#06b6d4', '#ec4899'];

    for (let i = 0; i < scanNames.length; i++) {
      const name = scanNames[i];
      const scanInfo = manifestData.scans[name];
      const bitmap = await createImageBitmap(scanFiles.get(name));
      const s = Math.min(1, 1200 / Math.max(bitmap.width, bitmap.height));
      const dw = Math.max(1, Math.round(bitmap.width * s));
      const dh = Math.max(1, Math.round(bitmap.height * s));

      const dbgCanvas = new OffscreenCanvas(dw, dh);
      const dctx = dbgCanvas.getContext('2d');
      dctx.drawImage(bitmap, 0, 0, dw, dh);
      bitmap.close();

      // Draw Sobel edge points
      const pts = scanDebugPoints.get(name) || [];
      dctx.fillStyle = '#ef4444';
      for (const pt of pts) {
        dctx.fillRect(pt[0] * s - 1, pt[1] * s - 1, 2, 2);
      }

      // Draw quads
      scanInfo.photos.forEach((photo, idx) => {
        const col = colors[idx % colors.length];
        dctx.strokeStyle = col;
        dctx.lineWidth = 2;
        dctx.beginPath();
        photo.corners.forEach((c, cIdx) => {
          if (cIdx === 0) dctx.moveTo(c[0] * s, c[1] * s);
          else dctx.lineTo(c[0] * s, c[1] * s);
        });
        dctx.closePath();
        dctx.stroke();

        dctx.fillStyle = col;
        dctx.font = 'bold 16px sans-serif';
        dctx.fillText(`P${idx + 1}`, photo.corners[0][0] * s + 6, photo.corners[0][1] * s + 20);
      });

      const blob = await dbgCanvas.convertToBlob({ type: 'image/jpeg', quality: 0.9 });
      const baseName = name.replace(/\.[^/.]+$/, '');
      zipEntries[`debug_${baseName}.jpg`] = new Uint8Array(await blob.arrayBuffer());
      setProgress(Math.round(((i + 1) / scanNames.length) * 100), `Rendered debug ${i + 1}/${scanNames.length}`);
    }

    const zipped = zipSync(zipEntries, { level: 0 });
    triggerDownload(new Blob([zipped], { type: 'application/zip' }), 'debug_overlays.zip');
    hideProgress();
    showToast('🖼️ Exported debug overlays (ZIP)');
  } catch (err) {
    hideProgress();
    showToast('❌ Debug export failed: ' + err.message);
  }
}

async function saveCroppedToDirectory() {
  if (typeof window.showDirectoryPicker !== 'function') {
    showToast('Directory picker not supported in this browser; use Download ZIP instead');
    return;
  }
  const photos = getAllPhotos().filter((p) => croppedBlobs.has(p.id));
  if (photos.length === 0) {
    showToast('No cropped photos to save');
    return;
  }

  try {
    const dirHandle = await window.showDirectoryPicker({ mode: 'readwrite' });
    setProgress(5, `Saving ${photos.length} photos to folder...`);

    for (let i = 0; i < photos.length; i++) {
      const p = photos[i];
      const fileHandle = await dirHandle.getFileHandle(`${p.id}.jpg`, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(croppedBlobs.get(p.id));
      await writable.close();
      setProgress(Math.round(((i + 1) / photos.length) * 100), `Saved ${i + 1}/${photos.length}: ${p.id}.jpg`);
    }

    const manifestHandle = await dirHandle.getFileHandle('crops_manifest.json', { create: true });
    const mWritable = await manifestHandle.createWritable();
    await mWritable.write(JSON.stringify(manifestData, null, 2));
    await mWritable.close();

    hideProgress();
    showToast(`✅ Saved ${photos.length} photos & crops_manifest.json to folder`);
  } catch (err) {
    hideProgress();
    if (err.name !== 'AbortError') {
      showToast('❌ Folder save failed: ' + err.message);
    }
  }
}

// Expose handlers for inline HTML attributes
Object.assign(window, {
  switchTab,
  triggerFolderInput,
  triggerFilesInput,
  triggerManifestInput,
  loadDemoScan,
  cancelActiveTask,
  setFilter,
  undo,
  downloadManifestJson,
  exportDebugOverlaysZip,
  recropAllPhotos,
  downloadCroppedZip,
  saveCroppedToDirectory,
  toggleDebugOverlay,
  addPhotoCrop,
  deleteSelectedCrop,
  snapSelectedOrScanQuads,
  redetectCurrentScan,
  zoomIn,
  zoomOut,
  resetZoom,
  rotateSelectedPhoto,
  renderGallery,
  applyAndSaveRotations,
  autoRotateAll,
  rotateGalleryPhoto
});
