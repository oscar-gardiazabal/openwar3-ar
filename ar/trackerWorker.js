/* Dedicated Web Worker for AR tracking (3x3 legacy JSARToolKit + 4x4 ArUco).
 * Keeps image preprocessing, contour detection, and POSIT off OpenWar3's main WebGL thread.
 */
self.window = self;
importScripts("./svd.js", "./posit1.js", "./cv.js", "./aruco.js");

let detector4x4 = null;
let detector3x3 = null;
let byId4x4 = null;
let byId3x3 = null;
let posit = null;
let positFocal = 0;
let markerWorldSize = 1500 / 16.8;
let activeBoardKind = "auto";

function quadArea(corners) {
  let area = 0;
  for (let i = 0; i < 4; i++) {
    const a = corners[i];
    const b = corners[(i + 1) % 4];
    area += a.x * b.y - b.x * a.y;
  }
  return Math.abs(area) * 0.5;
}

// Convert 3x3 rotation matrix (column-major array of 9) to normalized quaternion [x, y, z, w].
function mat3ToQuat(m00, m10, m20, m01, m11, m21, m02, m12, m22) {
  const trace = m00 + m11 + m22;
  let x, y, z, w;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1.0) * 2;
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }
  const len = Math.hypot(x, y, z, w) || 1;
  return [x / len, y / len, z / len, w / len];
}

function quatDot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

function decomposeCandidate(R, T, info) {
  const tz = T[2];
  if (!Number.isFinite(tz) || tz <= 10 || tz > 50000) return null;
  // Convert right-handed POSIT (+Z away) -> camera space (+Z toward viewer): S*M*S, S=diag(1,1,-1)
  const r00 = R[0][0], r01 = R[0][1], r02 = -R[0][2];
  const r10 = R[1][0], r11 = R[1][1], r12 = -R[1][2];
  const r20 = -R[2][0], r21 = -R[2][1], r22 = R[2][2];
  const ox = -info.wx;
  const oy = -info.wy;
  const px = r00 * ox + r01 * oy + T[0];
  const py = r10 * ox + r11 * oy + T[1];
  const pz = r20 * ox + r21 * oy - T[2];
  const q = mat3ToQuat(r00, r10, r20, r01, r11, r21, r02, r12, r22);
  return { pos: [px, py, pz], quat: q };
}

self.onmessage = (ev) => {
  const msg = ev.data;
  if (!msg) return;

  if (msg.type === "init") {
    markerWorldSize = msg.markerWorldSize;
    byId4x4 = msg.byId4x4;
    byId3x3 = msg.byId3x3;
    self.AR.DICTIONARIES["ARGE_ARUCO_CIRCULAR_120"] = {
      nBits: 16,
      tau: 2,
      codeList: msg.argeCodes,
    };
    self.AR.DICTIONARIES["ARGE_LEGACY_3X3_120"] = {
      nBits: 9,
      tau: 1,
      codeList: msg.legacyCodes,
    };
    detector4x4 = new self.AR.Detector({
      dictionaryName: "ARGE_ARUCO_CIRCULAR_120",
      maxHammingDistance: 2,
    });
    detector3x3 = new self.AR.Detector({
      dictionaryName: "ARGE_LEGACY_3X3_120",
      maxHammingDistance: 1,
    });
    activeBoardKind = "auto";
    self.postMessage({ type: "ready" });
    return;
  }

  if (msg.type === "reset") {
    activeBoardKind = "auto";
    return;
  }

  if (msg.type !== "frame" || !detector3x3 || !detector4x4) return;

  const t0 = performance.now();
  const { width, height, hasPose, smoothQuat } = msg;
  const px = new Uint8ClampedArray(msg.buffer);

  // Min-channel grayscale keeps green/blue/red/black ink dark against white paper.
  for (let i = 0; i < px.length; i += 4) {
    const r = px[i];
    const g = px[i + 1];
    const b = px[i + 2];
    const m = r < g ? (r < b ? r : b) : (g < b ? g : b);
    px[i] = px[i + 1] = px[i + 2] = m;
  }

  const img = { data: px, width, height };
  const origAT = self.CV && self.CV.adaptiveThreshold;
  if (self.CV && origAT) {
    self.CV.adaptiveThreshold = (src, dst) => origAT(src, dst, 7, 7);
  }

  let markers = [];
  let lookup = byId4x4;
  let boardTag = "4×4";
  try {
    if (activeBoardKind === "3x3") {
      markers = detector3x3.detect(img);
      lookup = byId3x3;
      boardTag = "3×3";
      if (!markers.length) activeBoardKind = "auto";
    } else if (activeBoardKind === "4x4") {
      markers = detector4x4.detect(img);
      lookup = byId4x4;
      boardTag = "4×4";
      if (!markers.length) activeBoardKind = "auto";
    } else {
      const m3 = detector3x3.detect(img);
      const m4 = detector4x4.detect(img);
      if (m3.length >= m4.length) {
        markers = m3;
        lookup = byId3x3;
        boardTag = "3×3";
        if (m3.length >= 3) activeBoardKind = "3x3";
      } else {
        markers = m4;
        lookup = byId4x4;
        boardTag = "4×4";
        if (m4.length >= 3) activeBoardKind = "4x4";
      }
    }
  } finally {
    if (self.CV && origAT) self.CV.adaptiveThreshold = origAT;
  }

  const detectMs = Math.round(performance.now() - t0);
  if (!markers.length) {
    self.postMessage({ type: "pose", ok: false, count: 0, boardTag, detectMs });
    return;
  }

  if (!posit || Math.abs(positFocal - width) > 1) {
    posit = new self.POS.Posit(markerWorldSize, width);
    positFocal = width;
  }

  const ests = [];
  for (let i = 0; i < markers.length; i++) {
    const mk = markers[i];
    const info = lookup[mk.id];
    if (!info) continue;
    const pts = mk.corners.map((c) => ({ x: c.x - width * 0.5, y: height * 0.5 - c.y }));
    let pose = null;
    try {
      pose = posit.pose(pts);
    } catch {
      continue;
    }
    if (!pose || !pose.bestRotation || !pose.bestTranslation) continue;

    let best = decomposeCandidate(pose.bestRotation, pose.bestTranslation, info);
    if (!best) continue;
    let chosenErr = Math.max(0, pose.bestError || 0);

    if (hasPose && smoothQuat && pose.alternativeRotation && pose.alternativeTranslation) {
      const altErr = Math.max(0, pose.alternativeError ?? chosenErr);
      const bestSim = Math.abs(quatDot(best.quat, smoothQuat));
      const alt = decomposeCandidate(pose.alternativeRotation, pose.alternativeTranslation, info);
      if (alt) {
        const altSim = Math.abs(quatDot(alt.quat, smoothQuat));
        if (altSim > bestSim + 0.08 && altErr <= Math.max(2.5, chosenErr * 3)) {
          best = alt;
          chosenErr = altErr;
        }
      }
    }

    const area = quadArea(mk.corners);
    const weight = Math.max(0.1, area / (1 + chosenErr * 0.05));
    ests.push({ id: mk.id, pos: best.pos, quat: best.quat, weight });
  }

  if (!ests.length) {
    self.postMessage({ type: "pose", ok: false, count: 0, boardTag, detectMs });
    return;
  }

  // Median-distance outlier rejection when >= 4 markers are visible
  let filtered = ests;
  if (ests.length >= 4) {
    let cx = 0, cy = 0, cz = 0;
    for (const e of ests) {
      cx += e.pos[0];
      cy += e.pos[1];
      cz += e.pos[2];
    }
    cx /= ests.length;
    cy /= ests.length;
    cz /= ests.length;
    const dists = ests.map((e) => Math.hypot(e.pos[0] - cx, e.pos[1] - cy, e.pos[2] - cz));
    const sorted = dists.slice().sort((a, b) => a - b);
    const median = sorted[sorted.length >> 1];
    const cutoff = Math.max(250, median * 2.5);
    const kept = ests.filter((_, idx) => dists[idx] <= cutoff);
    if (kept.length >= 2) filtered = kept;
  }

  let ax = 0, ay = 0, az = 0;
  let qx = 0, qy = 0, qz = 0, qw = 0;
  let wSum = 0;
  filtered.sort((a, b) => b.weight - a.weight);
  const refQ = hasPose && smoothQuat ? smoothQuat : filtered[0].quat;
  for (const e of filtered) {
    ax += e.pos[0] * e.weight;
    ay += e.pos[1] * e.weight;
    az += e.pos[2] * e.weight;
    const sign = quatDot(e.quat, refQ) < 0 ? -e.weight : e.weight;
    qx += e.quat[0] * sign;
    qy += e.quat[1] * sign;
    qz += e.quat[2] * sign;
    qw += e.quat[3] * sign;
    wSum += e.weight;
  }
  const qLen = Math.hypot(qx, qy, qz, qw) || 1;
  self.postMessage({
    type: "pose",
    ok: true,
    boardTag,
    count: filtered.length,
    ids: filtered.slice(0, 6).map((e) => e.id),
    pos: [ax / wSum, ay / wSum, az / wSum],
    quat: [qx / qLen, qy / qLen, qz / qLen, qw / qLen],
    detectMs,
  });
};
