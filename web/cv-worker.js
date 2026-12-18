/* eslint-disable no-restricted-globals */
/**
 * Web Worker for OpenCV.js (WASM) photo detection, RANSAC sub-pixel quad refinement,
 * perspective cropping, and image rotation.
 */

const OPENCV_URL = 'https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.js';
const SCANNER_BORDER_MARGIN = 15;

let cvReadyPromise = null;
let cv = null;

function ensureCV() {
  if (cvReadyPromise) return cvReadyPromise;
  cvReadyPromise = new Promise((resolve, reject) => {
    let done = false;
    const finish = (instance) => {
      if (done) return;
      done = true;
      cv = instance || self.cv;
      if (cv && typeof cv.then === 'function') {
        delete cv.then;
      }
      resolve();
    };

    self.Module = {
      onRuntimeInitialized() {
        finish(self.cv);
      }
    };

    try {
      self.importScripts(OPENCV_URL);
      const raw = self.cv;
      if (typeof raw === 'function') {
        Promise.resolve(raw()).then(finish, reject);
      } else if (raw && typeof raw.Mat === 'function') {
        finish(raw);
      } else if (raw && typeof raw.then === 'function') {
        raw.then(finish, reject);
      } else if (raw) {
        const prev = raw.onRuntimeInitialized;
        raw.onRuntimeInitialized = () => {
          if (prev) prev();
          finish(raw);
        };
      }
    } catch (err) {
      reject(err);
    }
  });
  return cvReadyPromise;
}

/**
 * Orders 4 corners as [Top-Left, Top-Right, Bottom-Right, Bottom-Left].
 */
function orderCorners(pts) {
  let tl = pts[0], br = pts[0], tr = pts[0], bl = pts[0];
  let minSum = Infinity, maxSum = -Infinity;
  let minDiff = Infinity, maxDiff = -Infinity;

  for (const p of pts) {
    const s = p[0] + p[1];
    const d = p[1] - p[0]; // np.diff(pts, axis=1) is y - x
    if (s < minSum) { minSum = s; tl = p; }
    if (s > maxSum) { maxSum = s; br = p; }
    if (d < minDiff) { minDiff = d; tr = p; }
    if (d > maxDiff) { maxDiff = d; bl = p; }
  }
  return [
    [tl[0], tl[1]],
    [tr[0], tr[1]],
    [br[0], br[1]],
    [bl[0], bl[1]]
  ];
}

/**
 * Expands a 4-corner polygon outward from its centroid by `margin` pixels.
 */
function expandQuadCorners(corners, margin = 2) {
  const pts = orderCorners(corners);
  if (margin === 0) return pts;

  let cx = 0, cy = 0;
  for (const p of pts) { cx += p[0]; cy += p[1]; }
  cx /= 4;
  cy /= 4;

  return pts.map(([x, y]) => {
    const vx = x - cx;
    const vy = y - cy;
    const dist = Math.hypot(vx, vy);
    if (dist > 1e-5) {
      return [x + (vx / dist) * margin, y + (vy / dist) * margin];
    }
    return [x, y];
  });
}

function rotatedRectBoxPoints(rect) {
  if (cv.RotatedRect && typeof cv.RotatedRect.points === 'function') {
    return cv.RotatedRect.points(rect).map((p) => [p.x, p.y]);
  }
  const angleRad = (rect.angle * Math.PI) / 180.0;
  const b = Math.cos(angleRad) * 0.5;
  const a = Math.sin(angleRad) * 0.5;
  const cx = rect.center.x;
  const cy = rect.center.y;
  const w = rect.size.width;
  const h = rect.size.height;
  return [
    [cx - a * h - b * w, cy + b * h - a * w],
    [cx + a * h - b * w, cy - b * h - a * w],
    [cx + a * h + b * w, cy - b * h + a * w],
    [cx - a * h + b * w, cy + b * h + a * w]
  ];
}

function cvFitLinePoints(points, distType) {
  const flat = new Float32Array(points.length * 2);
  for (let i = 0; i < points.length; i++) {
    flat[i * 2] = points[i][0];
    flat[i * 2 + 1] = points[i][1];
  }
  const ptsMat = cv.matFromArray(points.length, 1, cv.CV_32FC2, flat);
  const lineMat = new cv.Mat();
  try {
    cv.fitLine(ptsMat, lineMat, distType, 0, 0.01, 0.01);
    const d = lineMat.data32F;
    return [d[0], d[1], d[2], d[3]];
  } finally {
    ptsMat.delete();
    lineMat.delete();
  }
}

/**
 * Fits a 2D line [vx, vy, x0, y0] through points using RANSAC outlier rejection.
 */
function fitLineRansac(points, inlierThreshold = 2.0, maxIterations = 500) {
  const n = points.length;
  if (n < 4) {
    if (n >= 2) {
      return cvFitLinePoints(points, cv.DIST_L2);
    }
    return null;
  }

  let bestInliers = [];
  let bestCount = -1;

  for (let iter = 0; iter < maxIterations; iter++) {
    const i1 = Math.floor(Math.random() * n);
    let i2 = Math.floor(Math.random() * (n - 1));
    if (i2 >= i1) i2 += 1;

    const p1 = points[i1];
    const p2 = points[i2];
    const vx = p2[0] - p1[0];
    const vy = p2[1] - p1[1];
    const normV = Math.hypot(vx, vy);
    if (normV < 1e-5) continue;

    const A = -vy / normV;
    const B = vx / normV;
    const C = -(A * p1[0] + B * p1[1]);

    const inliers = [];
    for (let k = 0; k < n; k++) {
      const dist = Math.abs(A * points[k][0] + B * points[k][1] + C);
      if (dist <= inlierThreshold) {
        inliers.push(points[k]);
      }
    }

    if (inliers.length > bestCount) {
      bestCount = inliers.length;
      bestInliers = inliers;
    }
  }

  if (bestInliers.length >= 4) {
    return cvFitLinePoints(bestInliers, cv.DIST_L2);
  }
  return cvFitLinePoints(points, cv.DIST_L1);
}

function clamp(v, minV, maxV) {
  return Math.max(minV, Math.min(maxV, v));
}

/**
 * Refines a 4-corner polygon using RANSAC sub-pixel Sobel gradient line fitting.
 */
function refineQuadRansac(grayMat, approxQuad, searchRadius = 12, borderMargin = 10, maxDisplacement = 18.0) {
  const ordered = orderCorners(approxQuad);
  const h = grayMat.rows;
  const w = grayMat.cols;

  for (let i = 0; i < 4; i++) {
    ordered[i][0] = clamp(ordered[i][0], borderMargin, w - 1 - borderMargin);
    ordered[i][1] = clamp(ordered[i][1], borderMargin, h - 1 - borderMargin);
  }

  const gx = new cv.Mat();
  const gy = new cv.Mat();
  const mag = new cv.Mat();
  const lines = [];
  const sampledEdgePoints = [];

  try {
    cv.Sobel(grayMat, gx, cv.CV_32F, 1, 0, 3, 1, 0, cv.BORDER_DEFAULT);
    cv.Sobel(grayMat, gy, cv.CV_32F, 0, 1, 3, 1, 0, cv.BORDER_DEFAULT);
    cv.magnitude(gx, gy, mag);

    const magData = mag.data32F;
    const grayData = grayMat.data;

    let cx = 0, cy = 0;
    for (const p of ordered) { cx += p[0]; cy += p[1]; }
    cx /= 4;
    cy /= 4;

    for (let i = 0; i < 4; i++) {
      const p1 = ordered[i];
      const p2 = ordered[(i + 1) % 4];
      const dx = p2[0] - p1[0];
      const dy = p2[1] - p1[1];
      const segLength = Math.hypot(dx, dy);
      const numSamples = Math.max(15, Math.floor(segLength / 4.0));

      let nx = -dy;
      let ny = dx;
      const nLen = Math.max(1e-5, Math.hypot(nx, ny));
      nx /= nLen;
      ny /= nLen;

      const midX = (p1[0] + p2[0]) / 2.0;
      const midY = (p1[1] + p2[1]) / 2.0;
      if (nx * (midX - cx) + ny * (midY - cy) < 0) {
        nx = -nx;
        ny = -ny;
      }

      const edgePts = [];
      for (let sIdx = 0; sIdx < numSamples; sIdx++) {
        const t = numSamples > 1 ? 0.05 + (0.9 * sIdx) / (numSamples - 1) : 0.5;
        const spX = p1[0] + t * dx;
        const spY = p1[1] + t * dy;

        let bestPt = null;
        let bestMag = -1.0;

        for (let offset = -searchRadius; offset <= searchRadius; offset++) {
          const ex = Math.round(spX + nx * offset);
          const ey = Math.round(spY + ny * offset);
          if (ex >= borderMargin && ex < w - borderMargin && ey >= borderMargin && ey < h - borderMargin) {
            const idx = ey * w + ex;
            const m = magData[idx];
            const g = grayData[idx];
            if (m > 25.0 && g > 110 && m > bestMag) {
              bestMag = m;
              bestPt = [ex, ey];
            }
          }
        }

        if (bestPt !== null) {
          edgePts.push(bestPt);
          sampledEdgePoints.push(bestPt);
        }
      }

      const lineParams = fitLineRansac(edgePts, 2.0, 500);
      if (lineParams !== null) {
        lines.push(lineParams);
      } else {
        lines.push([dx, dy, p1[0], p1[1]]);
      }
    }

    const refinedCorners = [];
    for (let i = 0; i < 4; i++) {
      const [vx1, vy1, x1, y1] = lines[i];
      const [vx2, vy2, x2, y2] = lines[(i + 3) % 4];
      const A1 = vy1, B1 = -vx1, C1 = vy1 * x1 - vx1 * y1;
      const A2 = vy2, B2 = -vx2, C2 = vy2 * x2 - vx2 * y2;
      const det = A1 * B2 - A2 * B1;

      if (Math.abs(det) > 1e-3) {
        const ix = (C1 * B2 - C2 * B1) / det;
        const iy = (A1 * C2 - A2 * C1) / det;
        const dist = Math.hypot(ix - ordered[i][0], iy - ordered[i][1]);
        if (dist < maxDisplacement) {
          refinedCorners.push([ix, iy]);
        } else {
          refinedCorners.push([ordered[i][0], ordered[i][1]]);
        }
      } else {
        refinedCorners.push([ordered[i][0], ordered[i][1]]);
      }
    }

    return { corners: refinedCorners, sampledEdgePoints };
  } finally {
    gx.delete();
    gy.delete();
    mag.delete();
  }
}

function bitmapToCanvasMat(imageBitmap, targetW, targetH) {
  const canvas = new OffscreenCanvas(targetW, targetH);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(imageBitmap, 0, 0, targetW, targetH);
  const imgData = ctx.getImageData(0, 0, targetW, targetH);
  return cv.matFromImageData(imgData);
}

function computeQcFlags(cornersOrd) {
  let flagged = false;
  const reasons = [];
  const vecs = [];

  for (let i = 0; i < 4; i++) {
    const p1 = cornersOrd[i];
    const p2 = cornersOrd[(i + 1) % 4];
    const vx = p2[0] - p1[0];
    const vy = p2[1] - p1[1];
    const norm = Math.max(1e-5, Math.hypot(vx, vy));
    vecs.push([vx / norm, vy / norm]);
  }

  for (let i = 0; i < 4; i++) {
    const v1 = vecs[i];
    const prev = vecs[(i + 3) % 4];
    const v2 = [-prev[0], -prev[1]];
    const dot = clamp(v1[0] * v2[0] + v1[1] * v2[1], -1.0, 1.0);
    const ang = (Math.acos(dot) * 180.0) / Math.PI;
    if (Math.abs(ang - 90.0) > 10.0) {
      flagged = true;
      reasons.push(`Corner ${i + 1} angle (${ang.toFixed(1)}°) deviates from 90°`);
    }
  }

  return { flagged, reasons: Array.from(new Set(reasons)) };
}

/**
 * Detects individual photo quadrilaterals in a scan ImageBitmap.
 */
async function detectPhotosInImage(imageBitmap, fileName, margin = 2) {
  await ensureCV();
  const origW = imageBitmap.width;
  const origH = imageBitmap.height;
  const maxDimOrig = Math.max(origW, origH);

  // Downscale to mid (<= 2000px) on OffscreenCanvas before touching WASM heap
  const scaleMid = Math.min(1.0, 2000.0 / maxDimOrig);
  const midW = Math.max(1, Math.round(origW * scaleMid));
  const midH = Math.max(1, Math.round(origH * scaleMid));

  const scaleSmall = Math.min(1.0, 1200.0 / maxDimOrig);
  const smallW = Math.max(1, Math.round(origW * scaleSmall));
  const smallH = Math.max(1, Math.round(origH * scaleSmall));

  const midRgba = bitmapToCanvasMat(imageBitmap, midW, midH);
  const grayMid = new cv.Mat();
  const smallRgba = new cv.Mat();
  const graySmall = new cv.Mat();
  const blur = new cv.Mat();
  const thresh = new cv.Mat();
  const kernelClean = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5));
  const threshClean = new cv.Mat();
  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();

  try {
    cv.cvtColor(midRgba, grayMid, cv.COLOR_RGBA2GRAY);
    cv.resize(midRgba, smallRgba, new cv.Size(smallW, smallH), 0, 0, cv.INTER_AREA);
    cv.cvtColor(smallRgba, graySmall, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(graySmall, blur, new cv.Size(5, 5), 0);
    cv.threshold(blur, thresh, 232, 255, cv.THRESH_BINARY_INV);
    cv.morphologyEx(thresh, threshClean, cv.MORPH_OPEN, kernelClean);

    const bmSmall = Math.max(2, Math.round(SCANNER_BORDER_MARGIN * scaleSmall));
    for (let y = 0; y < smallH; y++) {
      const rowOffset = y * smallW;
      if (y < bmSmall || y >= smallH - bmSmall) {
        threshClean.data.fill(0, rowOffset, rowOffset + smallW);
      } else {
        threshClean.data.fill(0, rowOffset, rowOffset + bmSmall);
        threshClean.data.fill(0, rowOffset + smallW - bmSmall, rowOffset + smallW);
      }
    }

    cv.findContours(threshClean, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

    const minArea = smallH * smallW * 0.02;
    const rawContours = [];
    for (let i = 0; i < contours.size(); i++) {
      const c = contours.get(i);
      if (cv.contourArea(c) > minArea) {
        rawContours.push(c);
      } else {
        c.delete();
      }
    }

    const bmMid = Math.max(5, Math.round(SCANNER_BORDER_MARGIN * scaleMid));
    const photoQuads = [];
    const allDebugPoints = [];

    for (const c of rawContours) {
      const hull = new cv.Mat();
      try {
        const area = cv.contourArea(c);
        cv.convexHull(c, hull);
        const hullArea = Math.max(1.0, cv.contourArea(hull));
        const solidity = area / hullArea;
        const rect = cv.minAreaRect(c);
        const rw = rect.size.width;
        const rh = rect.size.height;
        const aspect = Math.max(rw, rh) / Math.max(1.0, Math.min(rw, rh));

        const boxesToRefine = [];

        if ((solidity < 0.88 && aspect > 1.8) || area > smallH * smallW * 0.28) {
          const mask = cv.Mat.zeros(smallH, smallW, cv.CV_8UC1);
          const cVec = new cv.MatVector();
          cVec.push_back(c);
          cv.drawContours(mask, cVec, -1, new cv.Scalar(255), -1);
          cVec.delete();

          let splitFound = false;
          try {
            for (const kSize of [15, 21, 27, 35]) {
              const kernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(kSize, kSize));
              const eroded = new cv.Mat();
              const subCnts = new cv.MatVector();
              const subHier = new cv.Mat();
              try {
                cv.erode(mask, eroded, kernel, new cv.Point(-1, -1), 2);
                cv.findContours(eroded, subCnts, subHier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

                const subValid = [];
                for (let j = 0; j < subCnts.size(); j++) {
                  const sc = subCnts.get(j);
                  if (cv.contourArea(sc) > smallH * smallW * 0.01) {
                    subValid.push(sc);
                  } else {
                    sc.delete();
                  }
                }

                if (subValid.length > 1) {
                  splitFound = true;
                  for (const sc of subValid) {
                    const subMask = cv.Mat.zeros(smallH, smallW, cv.CV_8UC1);
                    const scVec = new cv.MatVector();
                    scVec.push_back(sc);
                    cv.drawContours(subMask, scVec, -1, new cv.Scalar(255), -1);
                    scVec.delete();

                    const subRestored = new cv.Mat();
                    const rcnts = new cv.MatVector();
                    const rhier = new cv.Mat();
                    try {
                      cv.dilate(subMask, subRestored, kernel, new cv.Point(-1, -1), 2);
                      cv.findContours(subRestored, rcnts, rhier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
                      if (rcnts.size() > 0) {
                        const rc0 = rcnts.get(0);
                        boxesToRefine.push(rotatedRectBoxPoints(cv.minAreaRect(rc0)));
                        rc0.delete();
                      }
                    } finally {
                      subMask.delete();
                      subRestored.delete();
                      rcnts.delete();
                      rhier.delete();
                    }
                  }
                }

                for (const sc of subValid) sc.delete();
                if (splitFound) break;
              } finally {
                kernel.delete();
                eroded.delete();
                subCnts.delete();
                subHier.delete();
              }
            }
          } finally {
            mask.delete();
          }

          if (!splitFound) {
            boxesToRefine.push(rotatedRectBoxPoints(rect));
          }
        } else {
          boxesToRefine.push(rotatedRectBoxPoints(rect));
        }

        for (const approxBox of boxesToRefine) {
          const approxMid = approxBox.map(([x, y]) => [(x / scaleSmall) * scaleMid, (y / scaleSmall) * scaleMid]);
          const { corners: refMid, sampledEdgePoints } = refineQuadRansac(grayMid, approxMid, 12, bmMid);
          const refOrig = refMid.map(([x, y]) => [x / scaleMid, y / scaleMid]);
          const expanded = expandQuadCorners(refOrig, margin);
          photoQuads.push(expanded);
          for (const pt of sampledEdgePoints) {
            allDebugPoints.push([
              Math.round((pt[0] / scaleMid) * 10) / 10,
              Math.round((pt[1] / scaleMid) * 10) / 10
            ]);
          }
        }
      } finally {
        hull.delete();
        c.delete();
      }
    }

    const baseName = fileName.replace(/\.[^/.]+$/, '');
    const photos = photoQuads.map((q, idx) => {
      const rounded = q.map(([x, y]) => [Math.round(x * 100) / 100, Math.round(y * 100) / 100]);
      const cornersOrd = orderCorners(rounded);
      const { flagged, reasons } = computeQcFlags(cornersOrd);
      return {
        id: `${baseName}_photo_${idx + 1}`,
        corners: cornersOrd,
        flagged,
        flag_reasons: reasons,
        rotation: 0,
        rotation_method: ''
      };
    });

    return {
      width: origW,
      height: origH,
      photos,
      debugPoints: allDebugPoints
    };
  } finally {
    midRgba.delete();
    grayMid.delete();
    smallRgba.delete();
    graySmall.delete();
    blur.delete();
    thresh.delete();
    kernelClean.delete();
    threshClean.delete();
    contours.delete();
    hierarchy.delete();
    imageBitmap.close();
  }
}

/**
 * Crops a single photo quad from a scan ImageBitmap using a tight bounding-box sub-region
 * to minimize WASM heap usage on high-DPI scans.
 */
async function cropPhotoFromScan(imageBitmap, corners, margin = 0, rotationDeg = 0) {
  await ensureCV();
  const origW = imageBitmap.width;
  const origH = imageBitmap.height;

  let pts = orderCorners(corners);
  if (margin > 0) {
    pts = expandQuadCorners(pts, margin);
  }

  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of pts) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }

  const pad = 20;
  const sx = Math.max(0, Math.floor(minX - pad));
  const sy = Math.max(0, Math.floor(minY - pad));
  const ex = Math.min(origW, Math.ceil(maxX + pad));
  const ey = Math.min(origH, Math.ceil(maxY + pad));
  const sw = Math.max(1, ex - sx);
  const sh = Math.max(1, ey - sy);

  const localPts = pts.map(([x, y]) => [x - sx, y - sy]);
  const [tl, tr, br, bl] = localPts;

  const widthA = Math.hypot(br[0] - bl[0], br[1] - bl[1]);
  const widthB = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]);
  const maxWidth = Math.max(1, Math.round(Math.max(widthA, widthB)));

  const heightA = Math.hypot(tr[0] - br[0], tr[1] - br[1]);
  const heightB = Math.hypot(tl[0] - bl[0], tl[1] - bl[1]);
  const maxHeight = Math.max(1, Math.round(Math.max(heightA, heightB)));

  const srcCanvas = new OffscreenCanvas(sw, sh);
  const srcCtx = srcCanvas.getContext('2d', { willReadFrequently: true });
  srcCtx.drawImage(imageBitmap, sx, sy, sw, sh, 0, 0, sw, sh);
  const srcImgData = srcCtx.getImageData(0, 0, sw, sh);

  const srcMat = cv.matFromImageData(srcImgData);
  const srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
    tl[0], tl[1],
    tr[0], tr[1],
    br[0], br[1],
    bl[0], bl[1]
  ]);
  const dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
    0, 0,
    maxWidth - 1, 0,
    maxWidth - 1, maxHeight - 1,
    0, maxHeight - 1
  ]);
  const M = cv.getPerspectiveTransform(srcTri, dstTri);
  const warped = new cv.Mat();
  let finalMat = warped;
  let rotatedMat = null;

  try {
    const interpFlag = cv.INTER_LANCZOS4 !== undefined ? cv.INTER_LANCZOS4 : cv.INTER_CUBIC;
    cv.warpPerspective(srcMat, warped, M, new cv.Size(maxWidth, maxHeight), interpFlag, cv.BORDER_REPLICATE, new cv.Scalar());

    const normAngle = ((rotationDeg % 360) + 360) % 360;
    if (normAngle !== 0) {
      rotatedMat = new cv.Mat();
      if (normAngle === 90) cv.rotate(warped, rotatedMat, cv.ROTATE_90_CLOCKWISE);
      else if (normAngle === 180) cv.rotate(warped, rotatedMat, cv.ROTATE_180);
      else if (normAngle === 270) cv.rotate(warped, rotatedMat, cv.ROTATE_90_COUNTERCLOCKWISE);
      finalMat = rotatedMat;
    }

    const outW = finalMat.cols;
    const outH = finalMat.rows;
    const outCanvas = new OffscreenCanvas(outW, outH);
    const outCtx = outCanvas.getContext('2d');
    const outImgData = new ImageData(new Uint8ClampedArray(finalMat.data), outW, outH);
    outCtx.putImageData(outImgData, 0, 0);

    return await outCanvas.convertToBlob({ type: 'image/jpeg', quality: 0.95 });
  } finally {
    srcMat.delete();
    srcTri.delete();
    dstTri.delete();
    M.delete();
    warped.delete();
    if (rotatedMat) rotatedMat.delete();
  }
}

/**
 * Fast lossless-dimension 90/180/270 rotation using OffscreenCanvas.
 */
async function rotateBitmapToBlob(imageBitmap, angleCw) {
  try {
    const norm = ((angleCw % 360) + 360) % 360;
    const w = imageBitmap.width;
    const h = imageBitmap.height;
    const outW = norm === 90 || norm === 270 ? h : w;
    const outH = norm === 90 || norm === 270 ? w : h;

    const canvas = new OffscreenCanvas(outW, outH);
    const ctx = canvas.getContext('2d');
    ctx.translate(outW / 2, outH / 2);
    ctx.rotate((norm * Math.PI) / 180);
    ctx.drawImage(imageBitmap, -w / 2, -h / 2);
    return await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.95 });
  } finally {
    imageBitmap.close();
  }
}

/**
 * Refines existing rough quads on a scan ImageBitmap using RANSAC Sobel sub-pixel edge fitting.
 */
async function refineQuadsInImage(imageBitmap, quads, margin = 2, searchRadius = 35, maxDisplacement = 50.0) {
  await ensureCV();
  const origW = imageBitmap.width;
  const origH = imageBitmap.height;
  const maxDimOrig = Math.max(origW, origH);

  const scaleMid = Math.min(1.0, 2000.0 / maxDimOrig);
  const midW = Math.max(1, Math.round(origW * scaleMid));
  const midH = Math.max(1, Math.round(origH * scaleMid));
  const bmMid = Math.max(5, Math.round(SCANNER_BORDER_MARGIN * scaleMid));

  const midRgba = bitmapToCanvasMat(imageBitmap, midW, midH);
  const grayMid = new cv.Mat();

  try {
    cv.cvtColor(midRgba, grayMid, cv.COLOR_RGBA2GRAY);
    const refinedPhotos = [];
    const allDebugPoints = [];

    for (const q of quads) {
      const approxMid = q.corners.map(([x, y]) => [x * scaleMid, y * scaleMid]);
      const { corners: refMid, sampledEdgePoints } = refineQuadRansac(
        grayMid,
        approxMid,
        searchRadius,
        bmMid,
        maxDisplacement
      );
      const refOrig = refMid.map(([x, y]) => [x / scaleMid, y / scaleMid]);
      const expanded = expandQuadCorners(refOrig, margin);
      const rounded = expanded.map(([x, y]) => [Math.round(x * 100) / 100, Math.round(y * 100) / 100]);
      const cornersOrd = orderCorners(rounded);
      const { flagged, reasons } = computeQcFlags(cornersOrd);

      refinedPhotos.push({
        photoId: q.photoId,
        corners: cornersOrd,
        flagged,
        flag_reasons: reasons
      });

      for (const pt of sampledEdgePoints) {
        allDebugPoints.push([
          Math.round((pt[0] / scaleMid) * 10) / 10,
          Math.round((pt[1] / scaleMid) * 10) / 10
        ]);
      }
    }

    return { refinedPhotos, debugPoints: allDebugPoints };
  } finally {
    midRgba.delete();
    grayMid.delete();
    imageBitmap.close();
  }
}

self.onmessage = async (e) => {
  const { id, action, payload } = e.data;
  try {
    if (action === 'init') {
      await ensureCV();
      self.postMessage({ id, ok: true, result: { ready: true } });
    } else if (action === 'detect') {
      const result = await detectPhotosInImage(payload.bitmap, payload.fileName, payload.margin);
      self.postMessage({ id, ok: true, result });
    } else if (action === 'refineQuads') {
      const result = await refineQuadsInImage(
        payload.bitmap,
        payload.quads,
        payload.margin,
        payload.searchRadius,
        payload.maxDisplacement
      );
      self.postMessage({ id, ok: true, result });
    } else if (action === 'cropBatch') {
      const { bitmap, jobs, margin } = payload;
      const results = [];
      try {
        for (const job of jobs) {
          const blob = await cropPhotoFromScan(bitmap, job.corners, margin, job.rotation || 0);
          results.push({ photoId: job.photoId, blob });
        }
      } finally {
        bitmap.close();
      }
      self.postMessage({ id, ok: true, result: results });
    } else if (action === 'rotate') {
      const blob = await rotateBitmapToBlob(payload.bitmap, payload.angle);
      self.postMessage({ id, ok: true, result: { blob } });
    } else {
      throw new Error(`Unknown cv-worker action: ${action}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.message || String(err) });
  }
};
