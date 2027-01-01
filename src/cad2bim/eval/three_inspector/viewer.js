import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

const DATA = window.__INSPECTOR_DATA__;
const $ = (id) => document.getElementById(id);

const CAT_COLORS = {
  wall: '#e6dfd4',
  column: '#b7bec6',
  beam: '#8090a1',
  slab: '#cdd3da',
  foundation: '#687078',
  roof: '#a65341',
  door: '#9a653b',
  window: '#6fc3ee',
  stair: '#c9a67d',
  railing: '#22313f',
};

const DIFF_COLORS = {
  exact: '#179b5b',
  minor: '#e08e00',
  covered: '#2ea89b',
  major: '#d63932',
  extra: '#8b46f5',
  missing: '#0b93b8',
  no_ref: '#9aa4b2',
};

const STATUS_CN = {
  exact: '精确',
  minor: '轻偏',
  covered: '拆合覆盖',
  major: '大偏',
  extra: '多出',
  missing: '缺失',
  no_ref: '无答案',
};

const TOTAL_ELEMENTS = (DATA.pred?.items?.length || 0) + (DATA.ref?.items?.length || 0);
const LARGE_MODEL = TOTAL_ELEMENTS > 3500;
const LARGE_EDGE_PRIORITY_CATS = new Set(['railing', 'window', 'stair']);
const LARGE_EDGE_VISIBLE_CAP = 2500;
const BASE_HINT_TEXT = '左键旋转 · 右键平移 · 滚轮缩放 · C 或 Alt+单击选点评价 · ←/→ 切件 · I 独显 · R 重置';
const REVIEW_HINT_TEXT = '📍 评价模式已开启：直接单击模型任意大概位置（含缺失空白处）即可插针评价 · Esc 退出 · 拖动仍可正常旋转';

function escHtml(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}

function shortTime(iso) {
  if (!iso) return '—';
  return String(iso).replace('T', ' ').replace(/([+-]\d{2}:\d{2}|Z)$/, '');
}

const state = {
  mode: 'pred',
  diffColor: false,
  railHighlight: false,
  showEdges: !LARGE_MODEL,
  gridDisassembly: false,
  darkTheme: false,
  showRefGhost: true,
  floorExplode: 0,
  elemExplode: 0,
  clipPct: 100,
  refOpacity: 0.35,
  activeStoreys: new Set(DATA.storeys.map((s) => s.id)),
  activeCats: new Set(DATA.catOrder),
  statusFilter: 'all',
  sortBy: 'err',
  searchText: '',
  selectedKey: null, // "pred:idx" or "ref:idx"
  isolated: false,
  filteredRows: [],
  reviewMode: false,
  reviewNotes: [],
  activeNoteId: null,
  draftNote: null,
};

// ---------------- Base64 binary decode ----------------
function b64ToF32(b64) {
  if (!b64) return new Float32Array(0);
  const bin = atob(b64);
  const buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  return new Float32Array(buf.buffer);
}
function b64ToU32(b64) {
  if (!b64) return new Uint32Array(0);
  const bin = atob(b64);
  const buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  return new Uint32Array(buf.buffer);
}

const predV = b64ToF32(DATA.pred.v);
const predF = b64ToU32(DATA.pred.f);
const refV = b64ToF32(DATA.ref.v);
const refF = b64ToU32(DATA.ref.f);

// ---------------- Procedural architectural PBR textures ----------------
function makeCanvasTex(size, drawFn, repeatX = 1, repeatY = 1) {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  drawFn(ctx, size);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function addNoise(ctx, size, alpha = 12, seedInit = 42) {
  const img = ctx.getImageData(0, 0, size, size);
  const d = img.data;
  let s = seedInit;
  const rand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  for (let i = 0; i < d.length; i += 4) {
    const n = (rand() - 0.5) * 2 * alpha;
    d[i] = Math.min(255, Math.max(0, d[i] + n));
    d[i + 1] = Math.min(255, Math.max(0, d[i + 1] + n));
    d[i + 2] = Math.min(255, Math.max(0, d[i + 2] + n));
  }
  ctx.putImageData(img, 0, 0);
}

const TEX = {
  wall: makeCanvasTex(256, (ctx, s) => {
    ctx.fillStyle = '#ebe5dc';
    ctx.fillRect(0, 0, s, s);
    ctx.strokeStyle = 'rgba(130,118,104,0.10)';
    ctx.lineWidth = 1;
    for (let y = 0; y < s; y += 32) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(s, y); ctx.stroke();
      const off = (y / 32) % 2 === 0 ? 0 : 32;
      for (let x = off; x < s; x += 64) {
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y + 32); ctx.stroke();
      }
    }
    addNoise(ctx, s, 9, 101);
  }, 2, 2),
  concrete: makeCanvasTex(256, (ctx, s) => {
    ctx.fillStyle = '#bcc3ca';
    ctx.fillRect(0, 0, s, s);
    ctx.strokeStyle = 'rgba(65,75,85,0.14)';
    ctx.lineWidth = 2;
    ctx.strokeRect(1, 1, s - 2, s - 2);
    ctx.beginPath(); ctx.moveTo(0, s / 2); ctx.lineTo(s, s / 2); ctx.stroke();
    ctx.fillStyle = 'rgba(55,65,75,0.18)';
    for (const px of [48, 208]) {
      for (const py of [64, 192]) {
        ctx.beginPath(); ctx.arc(px, py, 3, 0, Math.PI * 2); ctx.fill();
      }
    }
    addNoise(ctx, s, 14, 202);
  }, 1, 1),
  beam: makeCanvasTex(256, (ctx, s) => {
    ctx.fillStyle = '#8493a3';
    ctx.fillRect(0, 0, s, s);
    ctx.strokeStyle = 'rgba(30,45,60,0.18)';
    ctx.lineWidth = 2;
    for (let x = 0; x < s; x += 64) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, s); ctx.stroke();
    }
    addNoise(ctx, s, 11, 303);
  }, 2, 1),
  slab: makeCanvasTex(256, (ctx, s) => {
    ctx.fillStyle = '#d1d6dc';
    ctx.fillRect(0, 0, s, s);
    ctx.strokeStyle = 'rgba(90,100,115,0.12)';
    ctx.lineWidth = 1;
    for (let i = 0; i < s; i += 64) {
      ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, s); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(s, i); ctx.stroke();
    }
    addNoise(ctx, s, 10, 404);
  }, 3, 3),
  wood: makeCanvasTex(256, (ctx, s) => {
    ctx.fillStyle = '#9c663b';
    ctx.fillRect(0, 0, s, s);
    for (let y = 0; y < s; y += 3) {
      const shade = Math.sin(y * 0.14) * 10 + Math.cos(y * 0.05) * 8;
      ctx.fillStyle = `rgba(${shade > 0 ? 255 : 40},${shade > 0 ? 210 : 22},${shade > 0 ? 160 : 10},0.08)`;
      ctx.fillRect(0, y, s, 2);
    }
    ctx.strokeStyle = 'rgba(55,30,12,0.28)';
    ctx.lineWidth = 3;
    ctx.strokeRect(18, 18, s - 36, s - 36);
    addNoise(ctx, s, 8, 505);
  }, 1, 1),
  roof: makeCanvasTex(256, (ctx, s) => {
    ctx.fillStyle = '#a85341';
    ctx.fillRect(0, 0, s, s);
    for (let y = 0; y < s; y += 24) {
      ctx.fillStyle = 'rgba(60,20,12,0.16)';
      ctx.fillRect(0, y, s, 3);
      const off = (y / 24) % 2 === 0 ? 0 : 16;
      for (let x = off; x < s; x += 32) {
        ctx.fillStyle = 'rgba(255,215,195,0.08)';
        ctx.fillRect(x + 2, y + 4, 28, 14);
        ctx.fillStyle = 'rgba(55,18,12,0.16)';
        ctx.fillRect(x, y, 2, 24);
      }
    }
    addNoise(ctx, s, 10, 606);
  }, 3, 3),
  stair: makeCanvasTex(256, (ctx, s) => {
    ctx.fillStyle = '#cfb089';
    ctx.fillRect(0, 0, s, s);
    ctx.fillStyle = 'rgba(120,85,50,0.16)';
    for (let y = 0; y < s; y += 32) ctx.fillRect(0, y, s, 3);
    addNoise(ctx, s, 10, 707);
  }, 2, 2),
};

function createMaterialLibrary() {
  const mkStd = (opts) => new THREE.MeshStandardMaterial({ side: THREE.DoubleSide, ...opts });
  return {
    wall: mkStd({ map: TEX.wall, color: 0xffffff, roughness: 0.88, metalness: 0.02 }),
    wall_parapet: mkStd({ map: TEX.wall, color: 0xe6dfd6, roughness: 0.85, metalness: 0.03 }),
    wall_lintel: mkStd({ map: TEX.wall, color: 0xe3d8c9, roughness: 0.86, metalness: 0.02 }),
    wall_sill: mkStd({ map: TEX.wall, color: 0xd9cfc1, roughness: 0.86, metalness: 0.02 }),
    column: mkStd({ map: TEX.concrete, color: 0xffffff, roughness: 0.70, metalness: 0.05 }),
    beam: mkStd({ map: TEX.beam, color: 0xffffff, roughness: 0.68, metalness: 0.08 }),
    slab: mkStd({ map: TEX.slab, color: 0xffffff, roughness: 0.64, metalness: 0.04 }),
    foundation: mkStd({ map: TEX.concrete, color: 0x767f88, roughness: 0.92, metalness: 0.03 }),
    roof: mkStd({ map: TEX.roof, color: 0xffffff, roughness: 0.62, metalness: 0.04 }),
    door: mkStd({ map: TEX.wood, color: 0xffffff, roughness: 0.52, metalness: 0.06 }),
    stair: mkStd({ map: TEX.stair, color: 0xffffff, roughness: 0.68, metalness: 0.04 }),
    mullion: mkStd({ color: 0x263442, roughness: 0.30, metalness: 0.82 }),
    glass: new THREE.MeshPhysicalMaterial({
      color: 0x76c7f2,
      transparent: true,
      opacity: 0.38,
      roughness: 0.06,
      metalness: 0.12,
      reflectivity: 0.95,
      clearcoat: 1.0,
      clearcoatRoughness: 0.05,
      envMapIntensity: 1.45,
      depthWrite: false,
      side: THREE.DoubleSide,
    }),
    railing: new THREE.MeshStandardMaterial({
      color: 0x243444,
      roughness: 0.24,
      metalness: 0.86,
      envMapIntensity: 1.35,
      side: THREE.DoubleSide,
    }),
    railing_glass: new THREE.MeshPhysicalMaterial({
      color: 0x8ad6f5,
      transparent: true,
      opacity: 0.45,
      roughness: 0.08,
      metalness: 0.10,
      clearcoat: 1.0,
      depthWrite: false,
      side: THREE.DoubleSide,
    }),
    railing_hi: new THREE.MeshStandardMaterial({
      color: 0xff5a1f,
      emissive: 0x5c1900,
      roughness: 0.25,
      metalness: 0.4,
      side: THREE.DoubleSide,
    }),
    edge_dark: new THREE.LineBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.36 }),
    edge_frame: new THREE.LineBasicMaterial({ color: 0x162433, transparent: true, opacity: 0.90 }),
    edge_rail: new THREE.LineBasicMaterial({ color: 0x0f172a, transparent: true, opacity: 0.95 }),
    edge_rail_hi: new THREE.LineBasicMaterial({ color: 0xffea00, transparent: true, opacity: 1.0 }),
    edge_sel: new THREE.LineBasicMaterial({ color: 0xff5a1f, transparent: true, opacity: 1.0 }),
    sel_highlight: new THREE.MeshStandardMaterial({
      color: 0xff7b29,
      emissive: 0x441a00,
      roughness: 0.38,
      metalness: 0.15,
      side: THREE.DoubleSide,
    }),
  };
}

// ---------------- Renderer, Scene, Lights ----------------
const canvas = $('canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.04;
renderer.localClippingEnabled = true;

const pmrem = new THREE.PMREMGenerator(renderer);
const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

const scenePred = new THREE.Scene();
const sceneRef = new THREE.Scene();
scenePred.environment = envTex;
sceneRef.environment = envTex;

const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 999);
const MAT = createMaterialLibrary();
const MAT_DIFF = {};
for (const [k, hex] of Object.entries(DIFF_COLORS)) {
  MAT_DIFF[k] = new THREE.MeshStandardMaterial({
    color: hex,
    roughness: 0.58,
    metalness: 0.08,
    side: THREE.DoubleSide,
  });
}
const MAT_REF_GHOST = new THREE.MeshStandardMaterial({
  color: 0x0e8ab0,
  transparent: true,
  opacity: state.refOpacity,
  roughness: 0.45,
  metalness: 0.05,
  depthWrite: false,
  side: THREE.DoubleSide,
});
const MAT_GHOST_WIRE = new THREE.LineBasicMaterial({ color: 0x06b6d4, transparent: true, opacity: 0.95 });

function applyTheme() {
  const bg = state.darkTheme ? 0x11161d : 0xedf1f6;
  scenePred.background = new THREE.Color(bg);
  sceneRef.background = new THREE.Color(bg);
  document.body.classList.toggle('dark', state.darkTheme);
  $('btn-theme').textContent = state.darkTheme ? '亮色' : '深色';
}

const spanX = (DATA.bboxMm[3] - DATA.bboxMm[0]) / 1000;
const spanY = (DATA.bboxMm[4] - DATA.bboxMm[1]) / 1000;
const spanZ = (DATA.bboxMm[5] - DATA.bboxMm[2]) / 1000;
const maxSpan = Math.max(spanX, spanY, spanZ, 8);

function setupStudio(scn) {
  const hemi = new THREE.HemisphereLight(0xf8fbff, 0xc7beb2, 0.95);
  hemi.position.set(0, maxSpan * 2, 0);
  scn.add(hemi);

  const sun = new THREE.DirectionalLight(0xfff8ee, 1.55);
  sun.position.set(maxSpan * 1.1, maxSpan * 1.5, maxSpan * 0.9);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  const sd = maxSpan * 1.15;
  sun.shadow.camera.left = -sd;
  sun.shadow.camera.right = sd;
  sun.shadow.camera.top = sd;
  sun.shadow.camera.bottom = -sd;
  sun.shadow.camera.near = 0.5;
  sun.shadow.camera.far = maxSpan * 6;
  sun.shadow.bias = -0.0005;
  scn.add(sun);

  const fill = new THREE.DirectionalLight(0xd9e8ff, 0.55);
  fill.position.set(-maxSpan * 1.0, maxSpan * 0.7, -maxSpan * 0.9);
  scn.add(fill);

  const gridSz = Math.ceil(maxSpan * 2.8 / 2) * 2;
  const grid = new THREE.GridHelper(gridSz, Math.min(80, gridSz), 0x8a99ad, 0xcad3df);
  grid.position.y = (DATA.bboxMm[2] < 0 ? 0 : (DATA.bboxMm[2] - DATA.originMm[2]) / 1000) - 0.004;
  scn.add(grid);

  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(gridSz, gridSz),
    new THREE.ShadowMaterial({ opacity: 0.12 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = grid.position.y;
  ground.receiveShadow = true;
  scn.add(ground);
  return { grid, ground };
}
setupStudio(scenePred);
setupStudio(sceneRef);
applyTheme();

const camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 0.05, 800);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.07;

const rootPred = new THREE.Group();
const rootRef = new THREE.Group();
const rootRefOverlay = new THREE.Group();
const dimGroup = new THREE.Group();
const pinGroupPred = new THREE.Group();
const pinGroupRef = new THREE.Group();
scenePred.add(rootPred);
scenePred.add(rootRefOverlay);
scenePred.add(dimGroup);
scenePred.add(pinGroupPred);
sceneRef.add(rootRef);
sceneRef.add(pinGroupRef);

// ---------------- Build element meshes ----------------
const storeyIndex = Object.fromEntries(DATA.storeys.map((s, i) => [s.id, i]));
const predEntries = [];
const refEntries = [];
const refOverlayEntries = [];

function materialFor(rec, isRefOverlay) {
  if (isRefOverlay && !state.diffColor) return MAT_REF_GHOST;
  if (rec.cat === 'wall') {
    if (rec.sub === 'parapet') return MAT.wall_parapet;
    if (rec.sub === 'lintel') return MAT.wall_lintel;
    if (rec.sub === 'sill') return MAT.wall_sill;
    return MAT.wall;
  }
  if (rec.cat === 'window') {
    return rec.sub === 'mullion' ? MAT.mullion : MAT.glass;
  }
  if (rec.cat === 'railing') {
    return rec.sub === 'glass_rail' ? MAT.railing_glass : MAT.railing;
  }
  return MAT[rec.cat] || MAT.wall;
}

function ensureEdges(e) {
  if (e.edges || e.isRefOverlay || e.rec.vc >= 18000) return e.edges;
  const edgeThresh = e.rec.cat === 'railing' ? 12 : (e.rec.cat === 'window' ? 18 : 26);
  const eGeo = new THREE.EdgesGeometry(e.mesh.geometry, edgeThresh);
  const eMat = e.rec.cat === 'railing' ? MAT.edge_rail : (e.rec.cat === 'window' ? MAT.edge_frame : MAT.edge_dark);
  const edges = new THREE.LineSegments(eGeo, eMat);
  e.mesh.add(edges);
  e.edges = edges;
  return edges;
}

function buildEntry(rec, vArr, fArr, idx, role, isRefOverlay = false) {
  const geo = new THREE.BufferGeometry();
  const pos = vArr.subarray(rec.vo, rec.vo + rec.vc * 3);
  const ind = fArr.subarray(rec.fo, rec.fo + rec.fc);
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setIndex(new THREE.BufferAttribute(ind, 1));
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  geo.computeBoundingSphere();

  // 简易世界盒平面 UV，使墙/柱/梁/木门/屋面纹理比例统一协调
  const uv = new Float32Array(rec.vc * 2);
  const norm = geo.attributes.normal;
  for (let i = 0; i < rec.vc; i++) {
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    const nx = Math.abs(norm.getX(i)), ny = Math.abs(norm.getY(i)), nz = Math.abs(norm.getZ(i));
    if (ny >= nx && ny >= nz) {
      uv[i * 2] = x * 0.4; uv[i * 2 + 1] = z * 0.4;
    } else if (nx >= nz) {
      uv[i * 2] = z * 0.4; uv[i * 2 + 1] = y * 0.4;
    } else {
      uv[i * 2] = x * 0.4; uv[i * 2 + 1] = y * 0.4;
    }
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));

  const baseMat = materialFor(rec, isRefOverlay);
  const mesh = new THREE.Mesh(geo, baseMat);
  const isGlass = (rec.cat === 'window' && rec.sub !== 'mullion') || (rec.cat === 'railing' && rec.sub === 'glass_rail');
  mesh.castShadow = !isGlass && !isRefOverlay;
  mesh.receiveShadow = !isGlass && !isRefOverlay;
  if (isGlass) mesh.renderOrder = 3;

  const center = new THREE.Vector3();
  geo.boundingBox.getCenter(center);
  const size = new THREE.Vector3();
  geo.boundingBox.getSize(size);
  mesh.userData = { key: `${role}:${idx}`, role, idx };

  const entry = {
    key: `${role}:${idx}`,
    role,
    idx,
    rec,
    isRefOverlay,
    mesh,
    edges: null,
    baseMat,
    center,
    size,
    box: geo.boundingBox.clone(),
    floorIdx: storeyIndex[rec.storey] ?? 0,
    gridOffset: new THREE.Vector3(),
  };

  // 小中规模模型预生成轮廓线；大规模模型（>3500 件）按需懒生成并缓存，避免初始化卡顿
  if (!LARGE_MODEL && !isRefOverlay && rec.vc < 18000) {
    ensureEdges(entry);
  }
  return entry;
}

function buildOverlayEntry(refEntry) {
  // 复用 refEntries[i].mesh.geometry，避免重复计算法线、UV 与双倍显存占用
  const rec = refEntry.rec;
  const baseMat = materialFor(rec, true);
  const mesh = new THREE.Mesh(refEntry.mesh.geometry, baseMat);
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  mesh.userData = { key: refEntry.key, role: 'ref', idx: refEntry.idx };
  return {
    key: refEntry.key,
    role: 'ref',
    idx: refEntry.idx,
    rec,
    isRefOverlay: true,
    mesh,
    edges: null,
    baseMat,
    center: refEntry.center.clone(),
    size: refEntry.size.clone(),
    box: refEntry.box.clone(),
    floorIdx: refEntry.floorIdx,
    gridOffset: new THREE.Vector3(),
  };
}

const predCatCounts = Object.create(null);
const refCatCounts = Object.create(null);
DATA.pred.items.forEach((rec, i) => {
  const e = buildEntry(rec, predV, predF, i, 'pred', false);
  predEntries.push(e);
  rootPred.add(e.mesh);
  predCatCounts[rec.cat] = (predCatCounts[rec.cat] || 0) + 1;
});
DATA.ref.items.forEach((rec, i) => {
  const e = buildEntry(rec, refV, refF, i, 'ref', false);
  refEntries.push(e);
  rootRef.add(e.mesh);
  refCatCounts[rec.cat] = (refCatCounts[rec.cat] || 0) + 1;
  const ov = buildOverlayEntry(e);
  refOverlayEntries.push(ov);
  rootRefOverlay.add(ov.mesh);
});

// 启用剖切平面到材质
function updateClipMaterials() {
  const active = state.clipPct < 100;
  const arr = active ? [clipPlane] : [];
  for (const m of Object.values(MAT)) {
    if (m.clippingPlanes !== undefined) m.clippingPlanes = arr;
  }
  for (const m of Object.values(MAT_DIFF)) m.clippingPlanes = arr;
  MAT_REF_GHOST.clippingPlanes = arr;
  const zMin = (DATA.bboxMm[2] - DATA.originMm[2]) / 1000;
  const zMax = (DATA.bboxMm[5] - DATA.originMm[2]) / 1000;
  const curZ = zMin + (zMax - zMin + 0.5) * (state.clipPct / 100);
  clipPlane.constant = curZ;
  $('val-clip').textContent = active ? `${Math.round(DATA.originMm[2] + curZ * 1000)} mm` : '关闭';
}

// ---------------- Disassembly grid layout ----------------
function computeGridOffsets(entries) {
  const byCat = new Map();
  for (const e of entries) {
    if (!e.mesh.visible) continue;
    if (!byCat.has(e.rec.cat)) byCat.set(e.rec.cat, []);
    byCat.get(e.rec.cat).push(e);
  }
  let rowZ = -Math.max(spanY * 0.5, 4);
  for (const cat of DATA.catOrder) {
    const arr = byCat.get(cat);
    if (!arr || !arr.length) continue;
    arr.sort((a, b) => (a.floorIdx - b.floorIdx) || String(a.rec.id).localeCompare(String(b.rec.id)));
    const cols = Math.max(4, Math.ceil(Math.sqrt(arr.length * 1.6)));
    let maxRowD = 0;
    let curX = 0;
    const rowItems = [];
    const gap = 1.25;
    const flushRow = () => {
      const startX = -curX * 0.5;
      for (const it of rowItems) {
        it.e.gridOffset.set(
          (startX + it.x + it.w * 0.5) - it.e.center.x,
          -it.e.box.min.y,
          (rowZ + maxRowD * 0.5) - it.e.center.z
        );
      }
      rowZ += maxRowD + 1.8;
      rowItems.length = 0;
      curX = 0;
      maxRowD = 0;
    };
    for (let i = 0; i < arr.length; i++) {
      const e = arr[i];
      const w = Math.max(0.8, e.size.x);
      const d = Math.max(0.8, e.size.z);
      if (rowItems.length >= cols) flushRow();
      rowItems.push({ e, x: curX, w, d });
      curX += w + gap;
      maxRowD = Math.max(maxRowD, d);
    }
    if (rowItems.length) flushRow();
    rowZ += 1.6;
  }
}

// ---------------- Visibility, materials, transforms ----------------
const dimLabels = [];

function elementVisible(e) {
  if (state.isolated) {
    return e.key === state.selectedKey || ((state.showRefGhost || state.mode === 'split') && isMatchedGhost(e));
  }
  if (!state.activeStoreys.has(e.rec.storey)) return false;
  if (!state.activeCats.has(e.rec.cat)) return false;
  if (state.statusFilter !== 'all') {
    const st = e.rec.match?.status || 'no_ref';
    if (state.statusFilter === 'missing') {
      return e.role === 'ref' && st === 'missing';
    }
    if (state.statusFilter === 'covered') {
      return st === 'covered';
    }
    if (e.role === 'pred' && st !== state.statusFilter) return false;
  }
  return true;
}

function isMatchedGhost(e) {
  if (!state.selectedKey) return false;
  const [role, idxStr] = state.selectedKey.split(':');
  const idx = Number(idxStr);
  if (role === 'pred' && e.role === 'ref') {
    return DATA.pred.items[idx]?.match?.ref_idx === e.idx;
  }
  if (role === 'ref' && e.role === 'pred') {
    return DATA.ref.items[idx]?.match?.pred_idx === e.idx;
  }
  return false;
}

function offsetForEntry(e) {
  const out = new THREE.Vector3(0, 0, 0);
  if (state.isolated) return out;
  if (state.gridDisassembly) {
    out.copy(e.gridOffset);
    return out;
  }
  if (state.floorExplode > 0) {
    out.y += e.floorIdx * state.floorExplode * 3.8;
  }
  if (state.elemExplode > 0) {
    const dir = new THREE.Vector3(e.center.x, Math.max(0.2, e.center.y * 0.45), e.center.z);
    if (dir.lengthSq() < 1e-4) dir.set(1, 0.2, 0);
    dir.normalize();
    const catBias = { roof: 1.6, slab: 1.0, beam: 1.15, column: 0.9, wall: 1.05, window: 1.35, door: 1.25, stair: 0.7, railing: 1.5, foundation: -0.9 }[e.rec.cat] ?? 1.0;
    out.addScaledVector(dir, state.elemExplode * maxSpan * 0.65 * Math.abs(catBias));
    if (catBias < 0) out.y -= state.elemExplode * 3.0;
  }
  return out;
}

function updateScene() {
  const showPred = state.mode === 'pred' || state.mode === 'split' || state.mode === 'overlay';
  const showRefSplit = state.mode === 'ref' || state.mode === 'split';
  const showRefOverlay = state.mode === 'overlay' || (state.isolated && state.showRefGhost);

  rootPred.visible = showPred;
  rootRef.visible = showRefSplit;
  rootRefOverlay.visible = showRefOverlay;

  $('split-divider').style.display = state.mode === 'split' ? 'block' : 'none';
  $('badge-left').style.display = state.mode === 'split' ? 'block' : 'none';
  $('badge-right').style.display = state.mode === 'split' ? 'block' : 'none';
  $('row-ref-op').style.display = state.mode === 'overlay' ? 'flex' : 'none';

  let largeEdgeCapped = false;
  const applyList = (entries, isOv, sideShown) => {
    let visibleCount = 0;
    for (const e of entries) {
      e.mesh.visible = elementVisible(e);
      if (isOv && state.isolated && state.showRefGhost) {
        e.mesh.visible = isMatchedGhost(e);
      }
      if (e.mesh.visible) visibleCount++;
    }
    const allowAllLazyEdges = !LARGE_MODEL || visibleCount <= LARGE_EDGE_VISIBLE_CAP;
    if (LARGE_MODEL && !isOv && sideShown && state.showEdges && !allowAllLazyEdges) {
      largeEdgeCapped = true;
    }

    for (const e of entries) {
      const isSel = e.key === state.selectedKey && !isOv;
      const forceEdge = isSel || (state.isolated && e.mesh.visible) || (state.railHighlight && e.rec.cat === 'railing');
      const wantEdge = !isOv && e.mesh.visible && (
        forceEdge || (state.showEdges && (allowAllLazyEdges || LARGE_EDGE_PRIORITY_CATS.has(e.rec.cat)))
      );
      if (wantEdge && sideShown && !e.edges) {
        ensureEdges(e);
      }

      if (isSel) {
        e.mesh.material = MAT.sel_highlight;
        if (e.edges) e.edges.material = MAT.edge_sel;
      } else if (state.railHighlight && e.rec.cat === 'railing') {
        e.mesh.material = MAT.railing_hi;
        if (e.edges) e.edges.material = MAT.edge_rail_hi;
      } else if (state.diffColor && (state.mode === 'overlay' || state.mode === 'pred' || state.mode === 'split') && !isOv) {
        const st = e.rec.match?.status || (e.role === 'ref' ? 'missing' : 'no_ref');
        e.mesh.material = MAT_DIFF[st] || MAT_DIFF.no_ref;
        if (e.edges) e.edges.material = MAT.edge_dark;
      } else if (isOv) {
        const st = e.rec.match?.status || 'missing';
        e.mesh.material = (state.diffColor && (st === 'missing' || st === 'covered')) ? (MAT_DIFF[st] || MAT_REF_GHOST) : MAT_REF_GHOST;
      } else {
        e.mesh.material = e.baseMat;
        if (e.edges) {
          e.edges.material = e.rec.cat === 'railing' ? MAT.edge_rail : (e.rec.cat === 'window' ? MAT.edge_frame : MAT.edge_dark);
        }
      }
      if (e.edges) e.edges.visible = wantEdge;
    }
  };

  applyList(predEntries, false, showPred);
  applyList(refEntries, false, showRefSplit);
  applyList(refOverlayEntries, true, showRefOverlay);

  if (state.reviewMode) {
    $('hint').textContent = REVIEW_HINT_TEXT;
  } else if (LARGE_MODEL) {
    const suffix = largeEdgeCapped
      ? ' · 大模型加速：当前全楼仅显示窗/栏/梯棱线（单选楼层可显示全量棱线）'
      : ` · 大模型按需棱线模式（${TOTAL_ELEMENTS.toLocaleString()} 件）`;
    $('hint').textContent = BASE_HINT_TEXT + suffix;
  } else {
    $('hint').textContent = BASE_HINT_TEXT;
  }

  if (state.gridDisassembly) {
    if (state.mode === 'ref') computeGridOffsets(refEntries);
    else computeGridOffsets(predEntries);
  }
  for (const e of predEntries) e.mesh.position.copy(offsetForEntry(e));
  for (const e of refEntries) e.mesh.position.copy(offsetForEntry(e));
  for (const e of refOverlayEntries) {
    if (state.isolated && state.showRefGhost && isMatchedGhost(e)) {
      e.mesh.position.set(0, 0, 0);
    } else {
      e.mesh.position.copy(offsetForEntry(e));
    }
  }

  MAT_REF_GHOST.opacity = state.refOpacity;
  rebuildDimensions();
  rebuildReviewPins();
}

// ---------------- 3D CAD dimension lines & labels ----------------
function clearDimGroup() {
  while (dimGroup.children.length) {
    const ch = dimGroup.children.pop();
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material && ch.material !== MAT_GHOST_WIRE && !Object.values(MAT).includes(ch.material)) {
      ch.material.dispose();
    }
  }
  dimLabels.length = 0;
  $('labels-layer').innerHTML = '';
}

function addDimLine(a, b, colorHex, text, cls) {
  const mat = new THREE.LineBasicMaterial({ color: colorHex, depthTest: false, transparent: true, opacity: 0.96 });
  const dir = new THREE.Vector3().subVectors(b, a);
  const len = dir.length();
  if (len < 1e-3) return;
  dir.normalize();
  const up = Math.abs(dir.y) > 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
  const tick = new THREE.Vector3().crossVectors(dir, up).normalize().multiplyScalar(Math.min(0.18, Math.max(0.06, len * 0.05)));
  const pts = [
    a, b,
    a.clone().sub(tick), a.clone().add(tick),
    b.clone().sub(tick), b.clone().add(tick),
  ];
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const line = new THREE.LineSegments(geo, mat);
  line.renderOrder = 20;
  dimGroup.add(line);

  const mid = a.clone().add(b).multiplyScalar(0.5);
  const div = document.createElement('div');
  div.className = `dim-label ${cls}`;
  div.textContent = text;
  $('labels-layer').appendChild(div);
  dimLabels.push({ pos: mid, el: div });
}

function rebuildDimensions() {
  clearDimGroup();
  if (!state.selectedKey) return;
  const [role, idxStr] = state.selectedKey.split(':');
  const idx = Number(idxStr);
  const entry = role === 'pred' ? predEntries[idx] : refEntries[idx];
  if (!entry) return;

  const off = entry.mesh.position;
  const bMin = entry.box.min.clone().add(off);
  const bMax = entry.box.max.clone().add(off);
  const pad = Math.min(0.45, Math.max(0.14, Math.max(entry.size.x, entry.size.y, entry.size.z) * 0.08));

  // X (东西), Z (南北), Y (高度) 三向尺寸标注线
  const sx = entry.rec.size_mm[0];
  const sy = entry.rec.size_mm[1];
  const sz = entry.rec.size_mm[2];
  addDimLine(
    new THREE.Vector3(bMin.x, bMin.y, bMax.z + pad),
    new THREE.Vector3(bMax.x, bMin.y, bMax.z + pad),
    0xf97316, `X: ${sx} mm`, 'l'
  );
  addDimLine(
    new THREE.Vector3(bMax.x + pad, bMin.y, bMin.z),
    new THREE.Vector3(bMax.x + pad, bMin.y, bMax.z),
    0x22c55e, `Y: ${sy} mm`, 'w'
  );
  addDimLine(
    new THREE.Vector3(bMin.x - pad, bMin.y, bMax.z + pad),
    new THREE.Vector3(bMin.x - pad, bMax.y, bMax.z + pad),
    0x38bdf8, `H: ${sz} mm`, 'h'
  );

  // 如果存在匹配参考构件，画出青色对照线框
  if (role === 'pred' && state.showRefGhost) {
    const ri = entry.rec.match?.ref_idx;
    if (ri >= 0 && refEntries[ri]) {
      const re = refEntries[ri];
      const wGeo = new THREE.EdgesGeometry(re.mesh.geometry, 15);
      const wire = new THREE.LineSegments(wGeo, MAT_GHOST_WIRE);
      wire.position.copy(re.mesh.position);
      wire.renderOrder = 15;
      dimGroup.add(wire);
    }
  }
}

function updateProjectedLabels() {
  if (!dimLabels.length) return;
  const w = window.innerWidth;
  const h = window.innerHeight;
  const viewW = state.mode === 'split' ? w * 0.5 : w;
  const tmp = new THREE.Vector3();
  for (const item of dimLabels) {
    tmp.copy(item.pos).project(camera);
    if (tmp.z > 1 || tmp.z < -1) {
      item.el.style.display = 'none';
      continue;
    }
    const sx = (tmp.x * 0.5 + 0.5) * viewW + (state.mode === 'split' && state.selectedKey?.startsWith('ref:') ? viewW : 0);
    const sy = (-tmp.y * 0.5 + 0.5) * h;
    item.el.style.display = 'block';
    item.el.style.left = `${sx}px`;
    item.el.style.top = `${sy}px`;
  }
}

// ---------------- Camera flight ----------------
function fitBox(box, factor = 1.45) {
  const c = new THREE.Vector3();
  const s = new THREE.Vector3();
  box.getCenter(c);
  box.getSize(s);
  const dist = Math.max(2.6, Math.max(s.x, s.y, s.z) * factor + 1.2);
  const dir = new THREE.Vector3(0.85, 0.62, 0.95).normalize();
  controls.target.copy(c);
  camera.position.copy(c).addScaledVector(dir, dist);
  controls.update();
}

function resetCamera() {
  const b = new THREE.Box3(
    new THREE.Vector3(-spanX * 0.5, 0, -spanY * 0.5),
    new THREE.Vector3(spanX * 0.5, Math.max(spanZ, 3), spanY * 0.5)
  );
  fitBox(b, 1.38);
}

// ---------------- Selection & Inspector ----------------
function fmtDiff(v, tol = 50, warnTol = 200, unit = 'mm') {
  if (v === undefined || v === null) return { text: '—', cls: '' };
  const sign = v > 0 ? '+' : '';
  const a = Math.abs(v);
  const cls = a <= tol ? 'ok' : (a <= warnTol ? 'warn' : 'bad');
  return { text: `${sign}${v} ${unit}`, cls };
}

function renderInspector() {
  const body = $('inspector-body');
  if (!state.selectedKey) {
    $('step-label').textContent = '未选中构件';
    body.innerHTML = '点击任意三维构件，或使用底部「上一个 / 下一个」逐个拆开检视；选中后会在模型周围自动画出三向毫米尺寸线。';
    return;
  }
  const [role, idxStr] = state.selectedKey.split(':');
  const idx = Number(idxStr);
  const entry = role === 'pred' ? predEntries[idx] : refEntries[idx];
  if (!entry) return;
  const r = entry.rec;
  const m = r.match || {};
  const catCn = DATA.catLabels[r.cat] || r.cat;
  const posInList = state.filteredRows.findIndex((x) => x.key === state.selectedKey);
  $('step-label').textContent = `${posInList >= 0 ? `${posInList + 1}/${state.filteredRows.length} · ` : ''}${r.name}`;

  let html = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
      <b style="font-family:var(--mono);font-size:12px">${escHtml(r.name)}</b>
      <span class="badge ${m.status || 'no_ref'}">${STATUS_CN[m.status] || '—'}</span>
    </div>
    <div class="meta-kv" style="margin-bottom:8px">
      <span class="k">来源</span><span class="v">${role === 'pred' ? '我方转换模型' : '参考答案'}</span>
      <span class="k">类别 / 类</span><span class="v">${escHtml(catCn)} · ${escHtml(r.cls)}${r.sub && r.sub !== 'default' ? ` (${escHtml(r.sub)})` : ''}</span>
      <span class="k">楼层</span><span class="v">${escHtml(r.storey)}${r.raw_storey && r.raw_storey !== r.storey ? ` (${escHtml(r.raw_storey)})` : ''}</span>
      <span class="k">闭合 / 面数</span><span class="v">${r.wt ? '闭合实体' : '非闭合/薄片'} · ${r.tris} 面</span>
      <span class="k">转向角</span><span class="v">${r.angle}°</span>
    </div>`;

  if (m.status === 'covered') {
    const covPct = typeof m.covRatio === 'number' ? Math.round(m.covRatio * 100) : 0;
    const coverIds = Array.isArray(m.cover_ids) && m.cover_ids.length
      ? m.cover_ids
      : (m.ref_id ? [m.ref_id] : (m.pred_id ? [m.pred_id] : []));
    const dirLabel = role === 'pred'
      ? '已由参考答案拆分/合并构件覆盖'
      : '已由我方拆分/合并构件覆盖';
    html += `
      <div style="margin-bottom:8px;padding:7px 9px;border-radius:7px;background:rgba(15,157,138,0.10);border:1px solid rgba(15,157,138,0.35);color:var(--covered);font-size:11px;line-height:1.5">
        <div><b>${dirLabel}（覆盖率 ${covPct}%）</b></div>
        ${coverIds.length ? `<div style="margin-top:3px;font-family:var(--mono);font-size:10px;color:var(--text)">关联覆盖构件：${escHtml(coverIds.join(', '))}</div>` : ''}
        <div style="margin-top:2px;font-size:10px;color:var(--muted)">依据官方规则同类构件可拆分或合并，此件不计为多建或缺失。</div>
      </div>
      <table class="dim-table">
        <thead><tr><th>尺寸项</th><th>数值</th></tr></thead>
        <tbody>
          <tr><td>长 L (定向)</td><td>${r.dim_l} mm</td></tr>
          <tr><td>宽/厚 W (定向)</td><td>${r.dim_w} mm</td></tr>
          <tr><td>高 H</td><td>${r.dim_h} mm</td></tr>
          <tr><td>X 范围</td><td>${r.min_mm[0]} ~ ${r.max_mm[0]}</td></tr>
          <tr><td>Y 范围</td><td>${r.min_mm[1]} ~ ${r.max_mm[1]}</td></tr>
          <tr><td>Z 范围</td><td>${r.min_mm[2]} ~ ${r.max_mm[2]}</td></tr>
          <tr><td>体积</td><td>${r.vol_m3.toFixed(5)} m³</td></tr>
          <tr><td>表面积</td><td>${r.area_m2} m²</td></tr>
        </tbody>
      </table>`;
  } else if (role === 'pred' && m.ref_idx >= 0 && DATA.ref.items[m.ref_idx]) {
    const ref = DATA.ref.items[m.ref_idx];
    const dl = fmtDiff(m.dL), dw = fmtDiff(m.dW), dh = fmtDiff(m.dH);
    const dz0 = fmtDiff(m.dZ0), dz1 = fmtDiff(m.dZ1);
    const dx = fmtDiff(m.dX), dy = fmtDiff(m.dY), dz = fmtDiff(m.dZ);
    const dv = fmtDiff(m.dVol, 0.01, 0.1, 'm³');
    html += `
      <div style="font-size:10px;color:var(--muted);margin-bottom:4px">对应答案：<span style="font-family:var(--mono)">${escHtml(ref.name)}</span> · IoU ${m.iou} · 中心距 ${m.dist} mm</div>
      <table class="dim-table">
        <thead><tr><th>尺寸项</th><th>我方</th><th>答案</th><th>差值</th></tr></thead>
        <tbody>
          <tr><td>长 L</td><td>${r.dim_l}</td><td>${ref.dim_l}</td><td class="${dl.cls}">${dl.text}</td></tr>
          <tr><td>宽/厚 W</td><td>${r.dim_w}</td><td>${ref.dim_w}</td><td class="${dw.cls}">${dw.text}</td></tr>
          <tr><td>高 H</td><td>${r.dim_h}</td><td>${ref.dim_h}</td><td class="${dh.cls}">${dh.text}</td></tr>
          <tr><td>底标高 Z₀</td><td>${r.min_mm[2]}</td><td>${ref.min_mm[2]}</td><td class="${dz0.cls}">${dz0.text}</td></tr>
          <tr><td>顶标高 Z₁</td><td>${r.max_mm[2]}</td><td>${ref.max_mm[2]}</td><td class="${dz1.cls}">${dz1.text}</td></tr>
          <tr><td>中心 X 偏</td><td>${r.ctr_mm[0]}</td><td>${ref.ctr_mm[0]}</td><td class="${dx.cls}">${dx.text}</td></tr>
          <tr><td>中心 Y 偏</td><td>${r.ctr_mm[1]}</td><td>${ref.ctr_mm[1]}</td><td class="${dy.cls}">${dy.text}</td></tr>
          <tr><td>中心 Z 偏</td><td>${r.ctr_mm[2]}</td><td>${ref.ctr_mm[2]}</td><td class="${dz.cls}">${dz.text}</td></tr>
          <tr><td>体积</td><td>${r.vol_m3.toFixed(4)}</td><td>${ref.vol_m3.toFixed(4)}</td><td class="${dv.cls}">${dv.text}${m.dVolPct !== null ? ` (${m.dVolPct > 0 ? '+' : ''}${m.dVolPct}%)` : ''}</td></tr>
          <tr><td>表面积 m²</td><td>${r.area_m2}</td><td>${ref.area_m2}</td><td>${(r.area_m2 - ref.area_m2).toFixed(3)}</td></tr>
        </tbody>
      </table>`;
  } else {
    html += `
      <table class="dim-table">
        <thead><tr><th>尺寸项</th><th>数值</th></tr></thead>
        <tbody>
          <tr><td>长 L (定向)</td><td>${r.dim_l} mm</td></tr>
          <tr><td>宽/厚 W (定向)</td><td>${r.dim_w} mm</td></tr>
          <tr><td>高 H</td><td>${r.dim_h} mm</td></tr>
          <tr><td>X 范围</td><td>${r.min_mm[0]} ~ ${r.max_mm[0]}</td></tr>
          <tr><td>Y 范围</td><td>${r.min_mm[1]} ~ ${r.max_mm[1]}</td></tr>
          <tr><td>Z 范围</td><td>${r.min_mm[2]} ~ ${r.max_mm[2]}</td></tr>
          <tr><td>体积</td><td>${r.vol_m3.toFixed(5)} m³</td></tr>
          <tr><td>表面积</td><td>${r.area_m2} m²</td></tr>
        </tbody>
      </table>`;
    if (role === 'pred' && m.status === 'extra') {
      html += `<div style="margin-top:6px;color:var(--extra);font-size:11px">参考答案中未匹配到同类别近距构件（疑似多出或命名/类别表达不同）。</div>`;
    }
    if (role === 'ref' && m.status === 'missing') {
      html += `<div style="margin-top:6px;color:var(--miss);font-size:11px">我方模型中未匹配到对应构件（漏建或未覆盖）。</div>`;
    }
  }
  body.innerHTML = html;
}

function selectKey(key, focusCam = false) {
  if (key && key.startsWith('ref:') && state.mode === 'pred' && DATA.hasRef) {
    setMode('overlay');
  }
  state.selectedKey = key;
  updateScene();
  renderInspector();
  highlightListSelection();
  if (focusCam && key) {
    const [role, idxStr] = key.split(':');
    const entry = role === 'pred' ? predEntries[Number(idxStr)] : refEntries[Number(idxStr)];
    if (entry) {
      const b = entry.box.clone().translate(entry.mesh.position);
      fitBox(b, 2.25);
    }
  }
}

// ---------------- UI: Storey / Cat / KPI / List ----------------
function buildChips() {
  const sWrap = $('storey-chips');
  sWrap.innerHTML = '';
  for (const s of DATA.storeys) {
    const chip = document.createElement('span');
    chip.className = 'chip' + (state.activeStoreys.has(s.id) ? ' on' : '');
    chip.title = `标高 ${s.elev_mm} mm · 双击仅看此层`;
    chip.innerHTML = `<span>${escHtml(s.id)}</span><span class="cnt">${s.pred}${DATA.hasRef ? `/${s.ref}` : ''}</span>`;
    chip.onclick = () => {
      if (state.activeStoreys.has(s.id)) state.activeStoreys.delete(s.id);
      else state.activeStoreys.add(s.id);
      buildChips(); updateScene(); rebuildPartList();
    };
    chip.ondblclick = (ev) => {
      ev.stopPropagation();
      state.activeStoreys = new Set([s.id]);
      buildChips(); updateScene(); rebuildPartList();
    };
    sWrap.appendChild(chip);
  }

  const cWrap = $('cat-chips');
  cWrap.innerHTML = '';
  for (const cat of DATA.catOrder) {
    const pCnt = predCatCounts[cat] || 0;
    const rCnt = refCatCounts[cat] || 0;
    if (!pCnt && !rCnt) continue;
    const chip = document.createElement('span');
    chip.className = 'chip' + (state.activeCats.has(cat) ? ' on' : '');
    chip.innerHTML = `<i class="dot" style="background:${CAT_COLORS[cat] || '#999'}"></i><span>${DATA.catLabels[cat]}</span><span class="cnt">${pCnt}${DATA.hasRef ? `/${rCnt}` : ''}</span>`;
    chip.onclick = () => {
      if (state.activeCats.has(cat)) state.activeCats.delete(cat);
      else state.activeCats.add(cat);
      buildChips(); updateScene(); rebuildPartList();
    };
    cWrap.appendChild(chip);
  }
}

function buildLegend() {
  const wrap = $('legend');
  const items = state.diffColor
    ? [['精确 ≤50mm', DIFF_COLORS.exact], ['轻偏', DIFF_COLORS.minor], ['拆合覆盖', DIFF_COLORS.covered], ['大偏', DIFF_COLORS.major], ['多出', DIFF_COLORS.extra], ['缺失', DIFF_COLORS.missing]]
    : [['墙', CAT_COLORS.wall], ['柱', CAT_COLORS.column], ['梁', CAT_COLORS.beam], ['板', CAT_COLORS.slab], ['屋面', CAT_COLORS.roof], ['门(木)', CAT_COLORS.door], ['窗(玻璃)', CAT_COLORS.window], ['楼梯', CAT_COLORS.stair], ['栏杆(金属)', CAT_COLORS.railing]];
  wrap.innerHTML = items.map(([t, c]) => `<span class="leg-item"><i class="leg-dot" style="background:${c}"></i>${t}</span>`).join('');
}

function buildKpis() {
  if (!DATA.hasRef) {
    $('sec-summary').style.display = 'none';
    return;
  }
  const s = DATA.summary;
  const covTotal = s.covered ?? ((s.covered_pred || 0) + (s.covered_ref || 0));
  const covTip = `拆分/合并覆盖：我方 ${s.covered_pred || 0} 件 · 参考 ${s.covered_ref || 0} 件`;
  $('kpi-grid').innerHTML = `
    <div class="kpi ok" data-st="exact" title="1-to-1 精确匹配"><b>${s.exact}</b><small>精确</small></div>
    <div class="kpi warn" data-st="minor" title="1-to-1 轻微偏差"><b>${s.minor}</b><small>轻偏</small></div>
    <div class="kpi covered" data-st="covered" title="${escHtml(covTip)}"><b>${covTotal}</b><small>拆合覆盖</small></div>
    <div class="kpi bad" data-st="major" title="1-to-1 较大偏差"><b>${s.major}</b><small>大偏</small></div>
    <div class="kpi extra" data-st="extra" title="我方疑似多出"><b>${s.extra}</b><small>多出</small></div>
    <div class="kpi miss" data-st="missing" title="参考答案缺失"><b>${s.missing}</b><small>缺失</small></div>`;
  for (const el of $('kpi-grid').querySelectorAll('.kpi')) {
    el.onclick = () => {
      state.statusFilter = el.dataset.st;
      $('filter-status').value = el.dataset.st;
      if (el.dataset.st === 'missing' && state.mode === 'pred') setMode('overlay');
      if (el.dataset.st === 'covered' && (s.covered_pred || 0) === 0 && (s.covered_ref || 0) > 0 && state.mode === 'pred') {
        setMode('overlay');
      }
      rebuildPartList();
      updateScene();
    };
  }
}

function rebuildPartList() {
  const q = state.searchText.trim().toLowerCase();
  const basePool = state.statusFilter === 'missing'
    ? refEntries
    : (state.statusFilter === 'covered'
      ? predEntries.concat(refEntries)
      : (state.mode === 'ref' ? refEntries : predEntries.concat(state.statusFilter === 'all' ? refEntries.filter((r) => r.rec.match?.status === 'missing') : [])));

  const rows = basePool.filter((e) => {
    if (!state.activeStoreys.has(e.rec.storey)) return false;
    if (!state.activeCats.has(e.rec.cat)) return false;
    if (state.statusFilter !== 'all' && (e.rec.match?.status || 'no_ref') !== state.statusFilter) return false;
    if (q) {
      const hay = `${e.rec.name} ${DATA.catLabels[e.rec.cat]} ${e.rec.storey} ${e.rec.cls}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (state.sortBy === 'err') {
    rows.sort((a, b) => (b.rec.match?.maxErr ?? -1) - (a.rec.match?.maxErr ?? -1));
  } else if (state.sortBy === 'vol') {
    rows.sort((a, b) => b.rec.vol_m3 - a.rec.vol_m3);
  } else {
    rows.sort((a, b) => String(a.rec.name).localeCompare(String(b.rec.name)));
  }

  state.filteredRows = rows;
  $('list-count').textContent = `${rows.length} 项`;
  const listEl = $('part-list');
  const shown = rows.slice(0, 350);
  listEl.innerHTML = shown.map((e) => {
    const r = e.rec;
    const m = r.match || {};
    const st = m.status || 'no_ref';
    const errTxt = st === 'covered'
      ? (typeof m.covRatio === 'number' ? `覆${Math.round(m.covRatio * 100)}%` : STATUS_CN.covered)
      : (m.maxErr !== undefined ? `Δ${m.maxErr}mm` : (STATUS_CN[st] || st));
    const sel = e.key === state.selectedKey ? ' selected' : '';
    return `<div class="part-row${sel}" data-key="${e.key}">
      <div class="part-main">
        <div class="part-name">${escHtml(r.name)}</div>
        <div class="part-sub">${escHtml(r.storey)} · ${escHtml(DATA.catLabels[r.cat])} · ${Math.round(r.dim_l)}×${Math.round(r.dim_w)}×${Math.round(r.dim_h)}mm</div>
      </div>
      <span class="badge ${st}">${errTxt}</span>
    </div>`;
  }).join('') + (rows.length > shown.length ? `<div style="padding:5px 7px;color:var(--muted);font-size:10px;text-align:center">已显示前 ${shown.length} / ${rows.length} 项，可用搜索或筛选缩小范围</div>` : '');

  for (const row of listEl.querySelectorAll('.part-row')) {
    row.onclick = () => selectKey(row.dataset.key, true);
  }
}

function highlightListSelection() {
  for (const row of $('part-list').querySelectorAll('.part-row')) {
    row.classList.toggle('selected', row.dataset.key === state.selectedKey);
    if (row.dataset.key === state.selectedKey) {
      row.scrollIntoView({ block: 'nearest' });
    }
  }
}

function stepSelect(delta) {
  const rows = state.filteredRows;
  if (!rows.length) return;
  const cur = rows.findIndex((x) => x.key === state.selectedKey);
  const next = cur < 0 ? 0 : (cur + delta + rows.length) % rows.length;
  selectKey(rows[next].key, true);
}

function setMode(m) {
  if ((m === 'ref' || m === 'split' || m === 'overlay') && !DATA.hasRef) return;
  state.mode = m;
  for (const b of document.querySelectorAll('#mode-bar button[data-mode]')) {
    b.classList.toggle('active', b.dataset.mode === m);
  }
  rebuildPartList();
  updateScene();
}

function auditPillCls(st) {
  const s = String(st || '').toUpperCase();
  if (!s) return '';
  if (s === 'PASS' || s === 'OK' || s === 'CLEAN') return 'ok';
  if (s.includes('WARN') || s.includes('MEDIUM')) return 'warn';
  return 'bad';
}

function renderHeaderAndProvenance() {
  const prov = DATA.provenance || null;
  const em = DATA.evalMetrics || null;
  const nav = DATA.nav || null;

  const metaEl = $('hdr-meta');
  if (metaEl) {
    const pills = [];
    if (prov?.runId) pills.push(`<span class="meta-pill run">批次 ${escHtml(prov.runId)}</span>`);
    if (prov?.generatedAt) pills.push(`<span class="meta-pill" title="转换生成时间: ${escHtml(prov.generatedAt)}">转换 ${escHtml(shortTime(prov.generatedAt))}</span>`);
    if (prov?.inspectorGeneratedAt) pills.push(`<span class="meta-pill" title="检视生成时间: ${escHtml(prov.inspectorGeneratedAt)}">检视 ${escHtml(shortTime(prov.inspectorGeneratedAt))}</span>`);
    if (em && typeof em.approxTotalScore100 === 'number') {
      const scCls = em.approxTotalScore100 >= 75 ? 'ok' : (em.approxTotalScore100 >= 55 ? 'warn' : 'bad');
      pills.push(`<span class="meta-pill ${scCls}" title="全三角面 STRtree 精确 50mm 双向表面 F1 均分">精确50mm ${em.approxTotalScore100.toFixed(1)}</span>`);
    }
    if (em && typeof em.officialApproxScore100 === 'number') {
      const oCls = em.officialApproxScore100 >= 80 ? 'ok' : (em.officialApproxScore100 >= 60 ? 'warn' : 'bad');
      pills.push(`<span class="meta-pill ${oCls}" title="依据 instruction.md 官方口径（门窗洞口法向 120mm，栏杆 20cm 净空连续防护）">官方口径 ${em.officialApproxScore100.toFixed(1)}</span>`);
    }
    if (em && typeof em.coverageScore100 === 'number') {
      const cCls = em.coverageScore100 >= 80 ? 'ok' : (em.coverageScore100 >= 60 ? 'warn' : 'bad');
      pills.push(`<span class="meta-pill ${cCls}" title="Many-to-Many 拆分/合并无关实例覆盖 F1 均分">拆合覆盖 ${em.coverageScore100.toFixed(1)}</span>`);
    }
    if (em?.bimEdit3Axis && typeof em.bimEdit3Axis.overall_3axis_score === 'number') {
      const ax = em.bimEdit3Axis;
      const axCls = ax.overall_3axis_score >= 75 ? 'ok' : (ax.overall_3axis_score >= 55 ? 'warn' : 'bad');
      pills.push(`<span class="meta-pill ${axCls}" title="BIM-Edit 几何/语义/拓扑三轴均分">三轴 ${ax.overall_3axis_score.toFixed(1)}</span>`);
    }
    if (em?.crossDisciplineAudit?.status) {
      const st = em.crossDisciplineAudit.status;
      pills.push(`<span class="meta-pill ${auditPillCls(st)}">自检 ${escHtml(st)}</span>`);
    }
    metaEl.innerHTML = pills.join('');
  }

  const navEl = $('nav-cases');
  if (navEl && nav && ((nav.cases && nav.cases.length > 1) || nav.indexHref)) {
    const links = [];
    if (nav.indexHref) {
      links.push(`<a class="nav-btn index-link" href="${escHtml(nav.indexHref)}" target="_top">总览</a>`);
    }
    for (const c of (nav.cases || [])) {
      const active = c.active ? ' active' : '';
      const sc = typeof c.score === 'number' ? ` ${c.score.toFixed(0)}` : '';
      links.push(`<a class="nav-btn${active}" href="${escHtml(c.href)}" title="切换到题 ${escHtml(c.case_id)}">${escHtml(c.case_id)}${escHtml(sc)}</a>`);
    }
    navEl.innerHTML = links.join('');
    navEl.classList.add('show');
  }

  const secProv = $('sec-provenance');
  const provBody = $('prov-body');
  if (secProv && provBody && (prov || em)) {
    const rows = [];
    if (prov?.generatedAt) rows.push(['转换时间', `${prov.generatedAt}${prov.generatedAtSource && prov.generatedAtSource !== 'unknown' ? ` (${prov.generatedAtSource})` : ''}`]);
    if (prov?.runId) rows.push(['批次号', prov.runId]);
    if (prov?.inspectorGeneratedAt) rows.push(['检视时间', prov.inspectorGeneratedAt]);
    if (prov?.ifcPath) rows.push(['IFC 路径', prov.ifcPath]);
    if (prov?.evidencePolicy || prov?.elapsedSeconds != null) {
      const pol = prov.evidencePolicy || '—';
      const el = typeof prov.elapsedSeconds === 'number' ? `${prov.elapsedSeconds.toFixed(1)}s` : '—';
      rows.push(['策略 / 耗时', `${pol} · ${el}`]);
    }
    if (em && (typeof em.approxTotalScore100 === 'number' || typeof em.officialApproxScore100 === 'number')) {
      const pTxt = typeof em.approxTotalScore100 === 'number' ? em.approxTotalScore100.toFixed(2) : '—';
      const oTxt = typeof em.officialApproxScore100 === 'number' ? em.officialApproxScore100.toFixed(2) : '—';
      rows.push(['精确 / 官方', `50mm ${pTxt} · 官方 ${oTxt}`]);
    }
    if (em && (typeof em.coverageScore100 === 'number' || typeof em.instanceApproxScore100 === 'number')) {
      const cTxt = typeof em.coverageScore100 === 'number' ? em.coverageScore100.toFixed(2) : '—';
      const iTxt = typeof em.instanceApproxScore100 === 'number' ? em.instanceApproxScore100.toFixed(2) : '—';
      rows.push(['覆盖 / 实例', `拆合覆盖 ${cTxt} · 1-to-1 ${iTxt}`]);
    }
    if (em?.bimEdit3Axis && typeof em.bimEdit3Axis.overall_3axis_score === 'number') {
      const ax = em.bimEdit3Axis;
      rows.push(['3-Axis', `总 ${ax.overall_3axis_score.toFixed(1)} (几${ax.geometry_score?.toFixed(0) ?? '-'} 语${ax.semantic_score?.toFixed(0) ?? '-'} 拓${ax.topology_score?.toFixed(0) ?? '-'})`]);
    }
    if (em?.crossDisciplineAudit?.status) {
      const au = em.crossDisciplineAudit;
      const sm = au.summary || {};
      rows.push(['跨专业自检', `${au.status} (H:${sm.high_count ?? 0} M:${sm.medium_count ?? 0} L:${sm.low_count ?? 0})`]);
    }
    if (rows.length) {
      provBody.innerHTML = `<div class="meta-kv">${rows.map(([k, v]) => `<span class="k">${escHtml(k)}</span><span class="v" title="${escHtml(v)}">${escHtml(v)}</span>`).join('')}</div>`;
      secProv.style.display = 'block';
    }
  }
}

function syncTopbarOffset() {
  const tb = $('topbar');
  if (!tb) return;
  const bottom = Math.ceil(tb.getBoundingClientRect().bottom);
  document.documentElement.style.setProperty('--panel-top', `${Math.max(66, bottom + 8)}px`);
}

// ---------------- Event bindings ----------------
$('hdr-title').textContent = DATA.title;
$('hdr-sub').textContent = DATA.subtitle;
$('btn-edges').classList.toggle('active', state.showEdges);
if (LARGE_MODEL) {
  $('btn-edges').title = '大模型自适应模式：点击为当前可见楼层按需生成并缓存建筑棱线';
}
renderHeaderAndProvenance();
if (!DATA.hasRef) {
  for (const m of ['ref', 'split', 'overlay']) {
    const b = document.querySelector(`#mode-bar button[data-mode="${m}"]`);
    if (b) b.disabled = true;
  }
  $('btn-diff').disabled = true;
}
for (const b of document.querySelectorAll('#mode-bar button[data-mode]')) {
  b.onclick = () => setMode(b.dataset.mode);
}
$('btn-diff').onclick = () => { state.diffColor = !state.diffColor; $('btn-diff').classList.toggle('active', state.diffColor); buildLegend(); updateScene(); };
$('btn-rail-hi').onclick = () => { state.railHighlight = !state.railHighlight; $('btn-rail-hi').classList.toggle('active', state.railHighlight); updateScene(); };
$('btn-edges').onclick = () => { state.showEdges = !state.showEdges; $('btn-edges').classList.toggle('active', state.showEdges); updateScene(); };
$('btn-grid-mode').onclick = () => { state.gridDisassembly = !state.gridDisassembly; $('btn-grid-mode').classList.toggle('active', state.gridDisassembly); updateScene(); };
$('btn-theme').onclick = () => { state.darkTheme = !state.darkTheme; applyTheme(); };
$('btn-reset').onclick = () => resetCamera();
$('btn-toggle-left').onclick = () => $('left-panel').classList.toggle('collapsed-left');
$('btn-toggle-right').onclick = () => $('right-panel').classList.toggle('collapsed-right');
$('btn-ghost-ref').onclick = () => { state.showRefGhost = !state.showRefGhost; $('btn-ghost-ref').classList.toggle('active', state.showRefGhost); updateScene(); };
$('btn-ghost-ref').classList.toggle('active', state.showRefGhost);

$('btn-all-storeys').onclick = () => { state.activeStoreys = new Set(DATA.storeys.map((s) => s.id)); buildChips(); updateScene(); rebuildPartList(); };
$('btn-all-cats').onclick = () => { state.activeCats = new Set(DATA.catOrder); buildChips(); updateScene(); rebuildPartList(); };

$('sl-floor-exp').oninput = (e) => { state.floorExplode = Number(e.target.value) / 100; $('val-floor-exp').textContent = `${e.target.value}%`; updateScene(); };
$('sl-elem-exp').oninput = (e) => { state.elemExplode = Number(e.target.value) / 100; $('val-elem-exp').textContent = `${e.target.value}%`; updateScene(); };
$('sl-clip').oninput = (e) => { state.clipPct = Number(e.target.value); updateClipMaterials(); };
$('sl-ref-op').oninput = (e) => { state.refOpacity = Number(e.target.value) / 100; $('val-ref-op').textContent = `${e.target.value}%`; updateScene(); };

$('search-box').oninput = (e) => { state.searchText = e.target.value; rebuildPartList(); };
$('filter-status').onchange = (e) => { state.statusFilter = e.target.value; rebuildPartList(); updateScene(); };
$('sort-by').onchange = (e) => { state.sortBy = e.target.value; rebuildPartList(); };

$('btn-prev').onclick = () => stepSelect(-1);
$('btn-next').onclick = () => stepSelect(1);
$('btn-isolate').onclick = () => {
  if (!state.selectedKey && state.filteredRows.length) selectKey(state.filteredRows[0].key, false);
  state.isolated = !state.isolated;
  $('btn-isolate').classList.toggle('active', state.isolated);
  updateScene();
  if (state.isolated && state.selectedKey) selectKey(state.selectedKey, true);
};
$('btn-restore').onclick = () => {
  state.isolated = false;
  state.gridDisassembly = false;
  state.floorExplode = 0;
  state.elemExplode = 0;
  state.clipPct = 100;
  $('btn-isolate').classList.remove('active');
  $('btn-grid-mode').classList.remove('active');
  $('sl-floor-exp').value = '0'; $('val-floor-exp').textContent = '0%';
  $('sl-elem-exp').value = '0'; $('val-elem-exp').textContent = '0%';
  $('sl-clip').value = '100';
  updateClipMaterials();
  updateScene();
  resetCamera();
};

// ---------------- 3D Spatial Review & Feedback Pin System ----------------
const CASE_ID = String(DATA.provenance?.caseId || DATA.title?.match(/\b(\d{3})\b/)?.[1] || 'case');
const RUN_ID = String(DATA.provenance?.runId || 'latest');
const REVIEW_STORAGE_KEY = `cad2bim_review_notes_v1:${RUN_ID}:${CASE_ID}`;
const reviewPinLabels = [];
let toastTimer = null;

function showReviewToast(msg) {
  const el = $('review-toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2600);
}

function threeLocalToBimMm(pt) {
  return [
    Math.round(DATA.originMm[0] + pt.x * 1000),
    Math.round(DATA.originMm[1] - pt.z * 1000),
    Math.round(DATA.originMm[2] + pt.y * 1000),
  ];
}

function bimMmToThreeLocal(mm) {
  return new THREE.Vector3(
    (mm[0] - DATA.originMm[0]) / 1000,
    (mm[2] - DATA.originMm[2]) / 1000,
    -(mm[1] - DATA.originMm[1]) / 1000
  );
}

function inferStoreyForZ(zMm) {
  if (!DATA.storeys || !DATA.storeys.length) return 'UNK';
  let best = DATA.storeys[0].id;
  let bestScore = Infinity;
  for (const s of DATA.storeys) {
    const z0 = typeof s.z_min_mm === 'number' ? s.z_min_mm : s.elev_mm;
    const z1 = typeof s.z_max_mm === 'number' ? s.z_max_mm : (s.elev_mm + 3500);
    if (zMm >= z0 - 150 && zMm <= z1 + 150) {
      const mid = 0.5 * (z0 + z1);
      const sc = Math.abs(zMm - mid);
      if (sc < bestScore) { bestScore = sc; best = s.id; }
    }
  }
  if (bestScore < Infinity) return best;
  let nearest = DATA.storeys[0].id;
  let nd = Infinity;
  for (const s of DATA.storeys) {
    const d = Math.abs(zMm - (s.elev_mm ?? 0));
    if (d < nd) { nd = d; nearest = s.id; }
  }
  return nearest;
}

function pointToBboxDistMm(ptMm, minMm, maxMm) {
  const dx = Math.max(0, minMm[0] - ptMm[0], ptMm[0] - maxMm[0]);
  const dy = Math.max(0, minMm[1] - ptMm[1], ptMm[1] - maxMm[1]);
  const dz = Math.max(0, minMm[2] - ptMm[2], ptMm[2] - maxMm[2]);
  return Math.round(Math.sqrt(dx * dx + dy * dy + dz * dz));
}

function summarizeElementForFeedback(entry, distMm = 0) {
  const r = entry.rec;
  const m = r.match || {};
  const info = {
    key: entry.key,
    role: entry.role,
    id: r.id,
    name: r.name,
    cat: r.cat,
    cat_cn: DATA.catLabels[r.cat] || r.cat,
    cls: r.cls,
    storey: r.storey,
    dist_mm: distMm,
    size_mm: [Math.round(r.dim_l), Math.round(r.dim_w), Math.round(r.dim_h)],
    min_mm: r.min_mm.map((v) => Math.round(v)),
    max_mm: r.max_mm.map((v) => Math.round(v)),
    status: m.status || 'no_ref',
  };
  if (m.ref_name) info.ref_name = m.ref_name;
  if (m.maxErr !== undefined) info.max_err_mm = m.maxErr;
  if (m.dL !== undefined) info.delta_mm = { dL: m.dL, dW: m.dW, dH: m.dH, dZ0: m.dZ0, dZ1: m.dZ1 };
  return info;
}

function findNearbyElements(ptMm, excludeKey = null, radiusMm = 1800) {
  const collect = (entries, limit) => {
    const hits = [];
    for (const e of entries) {
      if (e.key === excludeKey) continue;
      const d = pointToBboxDistMm(ptMm, e.rec.min_mm, e.rec.max_mm);
      if (d <= radiusMm) hits.push({ e, d });
    }
    hits.sort((a, b) => a.d - b.d);
    return hits.slice(0, limit).map(({ e, d }) => summarizeElementForFeedback(e, d));
  };
  return {
    pred: collect(predEntries, 5),
    ref: DATA.hasRef ? collect(refEntries, 3) : [],
  };
}

function loadReviewNotes() {
  try {
    const raw = window.localStorage.getItem(REVIEW_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        state.reviewNotes = parsed;
      }
    }
  } catch (_) {}
  if (state.reviewNotes.length > 0) {
    notifyParentReviewSync();
  }
}

function saveReviewNotes() {
  try {
    window.localStorage.setItem(REVIEW_STORAGE_KEY, JSON.stringify(state.reviewNotes));
  } catch (_) {}
  notifyParentReviewSync();
}

function notifyParentReviewSync() {
  try {
    if (window.parent && window.parent !== window) {
      window.parent.postMessage({
        type: 'CAD2BIM_REVIEW_UPDATE',
        case_id: CASE_ID,
        run_id: RUN_ID,
        ifc_path: DATA.provenance?.ifcPath || '',
        notes: state.reviewNotes,
      }, '*');
    }
  } catch (_) {}
}

window.addEventListener('message', (ev) => {
  const msg = ev.data;
  if (!msg || typeof msg !== 'object') return;
  if (msg.type === 'CAD2BIM_REVIEW_LOAD' && msg.case_id === CASE_ID && Array.isArray(msg.notes)) {
    const existingIds = new Set(state.reviewNotes.map((x) => x.id));
    let merged = false;
    for (const n of msg.notes) {
      if (n && n.point_mm && !existingIds.has(n.id)) {
        state.reviewNotes.push(n);
        existingIds.add(n.id);
        merged = true;
      }
    }
    if (merged) {
      try {
        window.localStorage.setItem(REVIEW_STORAGE_KEY, JSON.stringify(state.reviewNotes));
      } catch (_) {}
      renderReviewList();
      rebuildReviewPins();
    }
  } else if (msg.type === 'CAD2BIM_REVIEW_FOCUS' && msg.case_id === CASE_ID && msg.note_id) {
    focusReviewNote(msg.note_id);
  }
});

function pinWorldPosForNote(note) {
  const localPt = bimMmToThreeLocal(note.point_mm);
  if (note.hit_element?.key) {
    const [role, idxStr] = note.hit_element.key.split(':');
    const entry = role === 'pred' ? predEntries[Number(idxStr)] : refEntries[Number(idxStr)];
    if (entry) return localPt.add(entry.mesh.position);
  }
  if (!state.isolated && !state.gridDisassembly && state.floorExplode > 0) {
    const fIdx = storeyIndex[note.storey] ?? 0;
    localPt.y += fIdx * state.floorExplode * 3.8;
  }
  return localPt;
}

function clearPinGroup(grp) {
  while (grp.children.length) {
    const ch = grp.children.pop();
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material) ch.material.dispose();
  }
}

function addPinMeshToGroup(grp, pos, colorHex, isActive) {
  const r = Math.min(0.32, Math.max(0.11, maxSpan * 0.008)) * (isActive ? 1.35 : 1.0);
  const stemH = r * 3.6;
  const mat = new THREE.MeshBasicMaterial({ color: colorHex, depthTest: false, transparent: true, opacity: 0.95 });

  const sphere = new THREE.Mesh(new THREE.SphereGeometry(r, 14, 12), mat);
  sphere.position.set(pos.x, pos.y + stemH, pos.z);
  sphere.renderOrder = 30;
  grp.add(sphere);

  const stemGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(pos.x, pos.y, pos.z),
    new THREE.Vector3(pos.x, pos.y + stemH, pos.z),
  ]);
  const stemMat = new THREE.LineBasicMaterial({ color: colorHex, depthTest: false, transparent: true, opacity: 0.95 });
  const stem = new THREE.Line(stemGeo, stemMat);
  stem.renderOrder = 29;
  grp.add(stem);

  const ringGeo = new THREE.RingGeometry(r * 0.75, r * 1.45, 24);
  ringGeo.rotateX(-Math.PI / 2);
  const ringMat = new THREE.MeshBasicMaterial({ color: colorHex, side: THREE.DoubleSide, depthTest: false, transparent: true, opacity: 0.78 });
  const ring = new THREE.Mesh(ringGeo, ringMat);
  ring.position.set(pos.x, pos.y + 0.02, pos.z);
  ring.renderOrder = 28;
  grp.add(ring);

  return new THREE.Vector3(pos.x, pos.y + stemH + r * 1.4, pos.z);
}

function rebuildReviewPins() {
  clearPinGroup(pinGroupPred);
  clearPinGroup(pinGroupRef);
  reviewPinLabels.length = 0;
  const layer = $('review-pins-layer');
  if (layer) layer.innerHTML = '';

  const allPins = state.reviewNotes.slice();
  if (state.draftNote) allPins.push({ ...state.draftNote, _isDraft: true });

  allPins.forEach((note, idx) => {
    const isDraft = Boolean(note._isDraft);
    const isActive = isDraft || note.id === state.activeNoteId;
    const sev = note.severity || 'medium';
    const colorHex = note.resolved ? 0x138a52 : (sev === 'high' ? 0xdc2626 : (sev === 'low' ? 0x0284c7 : 0xea580c));
    const worldPos = pinWorldPosForNote(note);

    const tipPos = addPinMeshToGroup(pinGroupPred, worldPos, colorHex, isActive);
    if (DATA.hasRef) {
      addPinMeshToGroup(pinGroupRef, worldPos, colorHex, isActive);
    }

    if (!layer) return;
    const tag = document.createElement('div');
    const sevCls = note.resolved ? 'resolved' : `sev-${sev}`;
    tag.className = `review-pin-tag ${sevCls}${isActive ? ' active-pin' : ''}`;
    const numLabel = isDraft ? 'NEW' : `#${idx + 1}`;
    const shortTxt = isDraft ? '编辑中...' : (note.issue_type || note.comment || '').slice(0, 14);
    tag.innerHTML = `<span>${escHtml(numLabel)}</span>${shortTxt ? `<span class="pin-txt">${escHtml(shortTxt)}</span>` : ''}`;
    tag.title = isDraft ? '当前正在编辑的新评价' : `#${idx + 1} [${note.storey}] ${note.comment}`;
    if (!isDraft) {
      tag.onclick = (ev) => {
        ev.stopPropagation();
        focusReviewNote(note.id);
      };
    }
    layer.appendChild(tag);
    reviewPinLabels.push({ pos: tipPos, el: tag, side: note.viewport_side || 'both' });
  });

  updateReviewButtonBadge();
}

function updateReviewPinProjection() {
  if (!reviewPinLabels.length) return;
  const w = window.innerWidth;
  const h = window.innerHeight;
  const viewW = state.mode === 'split' ? w * 0.5 : w;
  const tmp = new THREE.Vector3();
  for (const item of reviewPinLabels) {
    tmp.copy(item.pos).project(camera);
    if (tmp.z > 1 || tmp.z < -1 || tmp.x < -1 || tmp.x > 1 || tmp.y < -1 || tmp.y > 1) {
      item.el.style.display = 'none';
      continue;
    }
    const xOff = (state.mode === 'split' && item.side === 'ref') ? viewW : 0;
    const sx = (tmp.x * 0.5 + 0.5) * viewW + xOff;
    const sy = (-tmp.y * 0.5 + 0.5) * h;
    item.el.style.display = 'inline-flex';
    item.el.style.left = `${sx}px`;
    item.el.style.top = `${sy}px`;
  }
}

function updateReviewButtonBadge() {
  const n = state.reviewNotes.length;
  const btn = $('btn-review-mode');
  if (btn) {
    btn.textContent = n > 0 ? `📍 选点评价 (${n})` : '📍 选点评价';
    btn.classList.toggle('active', state.reviewMode);
  }
  const cntEl = $('review-count');
  if (cntEl) cntEl.textContent = `${n} 条`;
}

function setReviewMode(on) {
  state.reviewMode = Boolean(on);
  document.body.classList.toggle('review-mode', state.reviewMode);
  updateReviewButtonBadge();
  updateScene();
  if (state.reviewMode) {
    showReviewToast('已开启选点评价：直接点击模型任意大概位置即可反馈问题');
  }
}

function positionPopoverNear(clientX, clientY) {
  const pop = $('review-popover');
  const pw = 330;
  const ph = 310;
  const left = Math.max(12, Math.min(window.innerWidth - pw - 12, clientX + 16));
  const top = Math.max(66, Math.min(window.innerHeight - ph - 62, clientY - 40));
  pop.style.left = `${left}px`;
  pop.style.top = `${top}px`;
}

function openReviewPopover(draft, clientX, clientY, editingNoteId = null) {
  state.draftNote = { ...draft, _editingId: editingNoteId };
  const pop = $('review-popover');
  $('rpop-title').textContent = editingNoteId ? '✏️ 编辑位置评价' : '📍 新增位置评价';
  const [bx, by, bz] = draft.point_mm;
  const hitTxt = draft.hit_element
    ? `命中：${draft.hit_element.name}（${draft.hit_element.cat_cn} · ${STATUS_CN[draft.hit_element.status] || draft.hit_element.status}）`
    : `空白/缺口位置（周围 1.8m 内发现我方 ${draft.nearby.pred.length} 件${DATA.hasRef ? ` / 答案 ${draft.nearby.ref.length} 件` : ''}）`;
  $('rpop-loc').innerHTML = `题 <b>${escHtml(CASE_ID)}</b> · 楼层 <b>${escHtml(draft.storey)}</b> · 坐标 (${bx}, ${by}, ${bz}) mm<br>${escHtml(hitTxt)}`;

  const selIssue = draft.issue_type || '';
  for (const b of $('rpop-tags').querySelectorAll('.rtag-btn')) {
    b.classList.toggle('on', b.dataset.issue === selIssue);
  }
  const sev = draft.severity || 'medium';
  for (const rad of pop.querySelectorAll('input[name="rpop-sev"]')) {
    rad.checked = rad.value === sev;
  }
  $('rpop-comment').value = draft.comment || '';
  positionPopoverNear(clientX, clientY);
  pop.classList.add('open');
  rebuildReviewPins();
  setTimeout(() => $('rpop-comment').focus(), 20);
}

function closeReviewPopover() {
  state.draftNote = null;
  $('review-popover').classList.remove('open');
  rebuildReviewPins();
}

function commitReviewPopover() {
  if (!state.draftNote) return;
  const pop = $('review-popover');
  const comment = $('rpop-comment').value.trim();
  const activeTag = $('rpop-tags').querySelector('.rtag-btn.on');
  const issueType = activeTag ? activeTag.dataset.issue : '';
  const sevRadio = pop.querySelector('input[name="rpop-sev"]:checked');
  const severity = sevRadio ? sevRadio.value : 'medium';

  if (!comment && !issueType) {
    showReviewToast('请至少填写一句问题描述或选择一个问题标签');
    $('rpop-comment').focus();
    return;
  }

  const finalComment = comment || `${issueType}（请核查此处几何与 CAD 对应关系）`;
  const editingId = state.draftNote._editingId;
  if (editingId) {
    const target = state.reviewNotes.find((n) => n.id === editingId);
    if (target) {
      target.issue_type = issueType || '其他建议';
      target.severity = severity;
      target.comment = finalComment;
      target.updated_at = new Date().toISOString();
      state.activeNoteId = target.id;
    }
  } else {
    const note = {
      id: `FB-${CASE_ID}-${Date.now().toString(36).toUpperCase()}`,
      case_id: CASE_ID,
      run_id: RUN_ID,
      created_at: new Date().toISOString(),
      storey: state.draftNote.storey,
      point_mm: state.draftNote.point_mm,
      issue_type: issueType || '其他建议',
      severity,
      comment: finalComment,
      resolved: false,
      viewer_mode: state.mode,
      viewport_side: state.draftNote.viewport_side || 'pred',
      camera: {
        pos: [Number(camera.position.x.toFixed(3)), Number(camera.position.y.toFixed(3)), Number(camera.position.z.toFixed(3))],
        target: [Number(controls.target.x.toFixed(3)), Number(controls.target.y.toFixed(3)), Number(controls.target.z.toFixed(3))],
      },
      hit_element: state.draftNote.hit_element,
      nearby: state.draftNote.nearby,
    };
    state.reviewNotes.push(note);
    state.activeNoteId = note.id;
  }

  saveReviewNotes();
  closeReviewPopover();
  renderReviewList();
  rebuildReviewPins();
  // 自动展开右栏以便看到反馈记录
  $('right-panel').classList.remove('collapsed-right');
  showReviewToast(editingId ? '✅ 已更新评价' : `✅ 已记录第 #${state.reviewNotes.length} 条位置评价`);
}

function focusReviewNote(noteId) {
  const note = state.reviewNotes.find((n) => n.id === noteId);
  if (!note) return;
  state.activeNoteId = note.id;
  if (note.camera && Array.isArray(note.camera.pos) && Array.isArray(note.camera.target)) {
    camera.position.set(note.camera.pos[0], note.camera.pos[1], note.camera.pos[2]);
    controls.target.set(note.camera.target[0], note.camera.target[1], note.camera.target[2]);
    controls.update();
  } else {
    const p = pinWorldPosForNote(note);
    const box3 = new THREE.Box3(p.clone().addScalar(-2), p.clone().addScalar(2));
    fitBox(box3, 1.5);
  }
  if (note.hit_element?.key) {
    selectKey(note.hit_element.key, false);
  } else {
    rebuildReviewPins();
  }
  renderReviewList();
}

function renderReviewList() {
  const wrap = $('review-list');
  if (!wrap) return;
  updateReviewButtonBadge();
  if (!state.reviewNotes.length) {
    wrap.innerHTML = `<div style="padding:8px;color:var(--muted);font-size:11px;line-height:1.5">
      点击顶部 <b>「📍 选点评价」</b>（或按 <b>C</b> 键 / <b>Alt+单击</b>），直接点三维模型上任意大概位置即可留下问题反馈。
    </div>`;
    return;
  }
  const sevCn = { high: '高', medium: '中', low: '低' };
  wrap.innerHTML = state.reviewNotes.map((n, idx) => {
    const activeCls = n.id === state.activeNoteId ? ' active' : '';
    const pillCls = n.resolved ? 'resolved' : `sev-${n.severity || 'medium'}`;
    const hitLbl = n.hit_element ? `${n.hit_element.name} (${n.hit_element.cat_cn})` : '空白/缺口位置';
    return `<div class="rev-card${activeCls}" data-nid="${escHtml(n.id)}">
      <div class="rev-card-top">
        <div>
          <span class="rev-pill ${pillCls}">#${idx + 1} ${escHtml(sevCn[n.severity] || '中')}</span>
          <span class="badge" style="margin-left:3px">${escHtml(n.issue_type || '建议')}</span>
        </div>
        <span class="rev-card-meta">${escHtml(n.storey)} · (${n.point_mm[0]},${n.point_mm[1]},${n.point_mm[2]})</span>
      </div>
      <div class="rev-card-text">${escHtml(n.comment)}</div>
      <div class="rev-card-meta">${escHtml(hitLbl)}</div>
      <div class="rev-card-acts">
        <button type="button" data-act="edit" data-nid="${escHtml(n.id)}">编辑</button>
        <button type="button" data-act="toggle" data-nid="${escHtml(n.id)}">${n.resolved ? '标为待修' : '已确认'}</button>
        <button type="button" data-act="del" data-nid="${escHtml(n.id)}">删除</button>
      </div>
    </div>`;
  }).join('');

  for (const card of wrap.querySelectorAll('.rev-card')) {
    card.onclick = (ev) => {
      const btn = ev.target.closest('button[data-act]');
      const nid = card.dataset.nid;
      if (!btn) {
        focusReviewNote(nid);
        return;
      }
      ev.stopPropagation();
      const act = btn.dataset.act;
      const note = state.reviewNotes.find((x) => x.id === nid);
      if (!note) return;
      if (act === 'del') {
        state.reviewNotes = state.reviewNotes.filter((x) => x.id !== nid);
        if (state.activeNoteId === nid) state.activeNoteId = null;
        saveReviewNotes(); renderReviewList(); rebuildReviewPins();
        showReviewToast('已删除该条评价');
      } else if (act === 'toggle') {
        note.resolved = !note.resolved;
        saveReviewNotes(); renderReviewList(); rebuildReviewPins();
      } else if (act === 'edit') {
        focusReviewNote(nid);
        openReviewPopover(note, window.innerWidth * 0.5 - 160, window.innerHeight * 0.35, nid);
      }
    };
  }
}

function buildFeedbackMarkdown(notes) {
  const sevCn = { high: '高(必改)', medium: '中(优化)', low: '低(建议)' };
  const lines = [
    `## CAD2BIM 三维检验人工反馈（题 ${CASE_ID} · 批次 ${RUN_ID}）`,
    `- 导出时间：${new Date().toLocaleString('zh-CN')}`,
    `- 来源 IFC：\`${DATA.provenance?.ifcPath || ''}\``,
    `- 问题总数：${notes.length} 条（请结合以下精确坐标、楼层及邻近构件溯源 CAD 图元并给出修改意见）`,
    '',
  ];
  notes.forEach((n, idx) => {
    const [x, y, z] = n.point_mm;
    lines.push(`### #${idx + 1} [${n.issue_type || '问题'}]（严重度：${sevCn[n.severity] || n.severity} · 楼层：${n.storey}${n.resolved ? ' · 已确认' : ''}）`);
    lines.push(`- **人工评价**：${n.comment}`);
    lines.push(`- **点击空间坐标 (BIM 全局 mm)**：\`X=${x}, Y=${y}, Z=${z}\`（视口模式：\`${n.viewer_mode || 'pred'}\`）`);
    if (n.hit_element) {
      const h = n.hit_element;
      const errStr = h.delta_mm
        ? ` | 差值 dL=${h.delta_mm.dL}, dW=${h.delta_mm.dW}, dH=${h.delta_mm.dH}, dZ0=${h.delta_mm.dZ0}, dZ1=${h.delta_mm.dZ1}`
        : '';
      lines.push(`- **直接命中构件**：\`${h.name}\`（${h.role === 'pred' ? '我方' : '答案'} · ${h.cat_cn}/${h.cls} · ${h.storey} · 状态 \`${h.status}\` · 尺寸 ${h.size_mm.join('×')}mm · 范围 X[${h.min_mm[0]},${h.max_mm[0]}] Y[${h.min_mm[1]},${h.max_mm[1]}] Z[${h.min_mm[2]},${h.max_mm[2]}]${errStr}）`);
    } else {
      lines.push('- **直接命中构件**：无（点击在空白/缺口区域）');
    }
    if (n.nearby?.pred?.length) {
      const nearP = n.nearby.pred.map((p) => `\`${p.name}\`(${p.cat_cn},${p.storey},${p.status},距${p.dist_mm}mm)`).join('、');
      lines.push(`- **附近我方构件（≤1.8m）**：${nearP}`);
    }
    if (n.nearby?.ref?.length) {
      const nearR = n.nearby.ref.map((r) => `\`${r.name}\`(${r.cat_cn},${r.storey},${r.status},距${r.dist_mm}mm)`).join('、');
      lines.push(`- **附近参考构件（≤1.8m）**：${nearR}`);
    }
    lines.push('');
  });
  return lines.join('\n');
}

function copyTextReliably(text, successMsg) {
  const showFallback = () => {
    $('copy-fallback-text').value = text;
    $('copy-fallback-modal').classList.add('open');
    setTimeout(() => { $('copy-fallback-text').select(); }, 30);
  };
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    navigator.clipboard.writeText(text).then(
      () => showReviewToast(successMsg),
      () => {
        try {
          const ta = document.createElement('textarea');
          ta.value = text;
          ta.style.position = 'fixed';
          ta.style.opacity = '0';
          document.body.appendChild(ta);
          ta.select();
          const ok = document.execCommand('copy');
          document.body.removeChild(ta);
          if (ok) showReviewToast(successMsg);
          else showFallback();
        } catch (_) {
          showFallback();
        }
      }
    );
  } else {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      document.body.removeChild(ta);
      if (ok) showReviewToast(successMsg);
      else showFallback();
    } catch (_) {
      showFallback();
    }
  }
}

function exportReviewJson() {
  if (!state.reviewNotes.length) {
    showReviewToast('当前还没有评价记录，请先在模型上选点评价');
    return;
  }
  const payload = {
    schema_version: 1,
    kind: 'cad2bim_3d_review_feedback',
    exported_at: new Date().toISOString(),
    run_id: RUN_ID,
    cases: [{
      case_id: CASE_ID,
      ifc_path: DATA.provenance?.ifcPath || '',
      notes: state.reviewNotes,
    }],
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `review_feedback_${CASE_ID}_${RUN_ID}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  showReviewToast(`💾 已导出 review_feedback_${CASE_ID}_${RUN_ID}.json（${state.reviewNotes.length} 条）`);
}

function pickReviewLocationAtEvent(ev) {
  const w = window.innerWidth;
  const h = window.innerHeight;
  let nx, ny, targets, side = 'pred';
  if (state.mode === 'split') {
    const rightHalf = ev.clientX >= w * 0.5;
    side = rightHalf ? 'ref' : 'pred';
    nx = ((rightHalf ? ev.clientX - w * 0.5 : ev.clientX) / (w * 0.5)) * 2 - 1;
    ny = -(ev.clientY / h) * 2 + 1;
    targets = (rightHalf ? refEntries : predEntries).filter((e) => e.mesh.visible).map((e) => e.mesh);
  } else {
    side = state.mode === 'ref' ? 'ref' : 'pred';
    nx = (ev.clientX / w) * 2 - 1;
    ny = -(ev.clientY / h) * 2 + 1;
    const pool = state.mode === 'ref' ? refEntries : predEntries.concat(state.mode === 'overlay' ? refOverlayEntries : []);
    targets = pool.filter((e) => e.mesh.visible).map((e) => e.mesh);
  }
  raycaster.setFromCamera(new THREE.Vector2(nx, ny), camera);
  const hits = raycaster.intersectObjects(targets, false);

  let localPt = null;
  let hitElement = null;
  let storey = 'UNK';

  if (hits.length) {
    const topHit = hits[0];
    const key = topHit.object.userData.key;
    const [role, idxStr] = key.split(':');
    const entry = role === 'pred' ? predEntries[Number(idxStr)] : refEntries[Number(idxStr)];
    localPt = topHit.point.clone().sub(topHit.object.position);
    if (entry) {
      hitElement = summarizeElementForFeedback(entry, 0);
      storey = entry.rec.storey || inferStoreyForZ(threeLocalToBimMm(localPt)[2]);
      selectKey(key, false);
    }
  } else {
    // 未点中实体时，投射到当前楼层水平面（考虑分层炸开偏移），允许直接在缺失空白处插针评价
    let planeY = controls.target.y;
    let explodeYOffset = 0;
    if (state.activeStoreys.size === 1) {
      const onlySid = Array.from(state.activeStoreys)[0];
      const stObj = DATA.storeys.find((s) => s.id === onlySid);
      if (stObj) {
        explodeYOffset = (!state.isolated && !state.gridDisassembly && state.floorExplode > 0)
          ? ((storeyIndex[onlySid] ?? 0) * state.floorExplode * 3.8)
          : 0;
        planeY = (stObj.elev_mm - DATA.originMm[2]) / 1000 + explodeYOffset;
      }
    }
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -planeY);
    const inter = new THREE.Vector3();
    const maxRayDist = Math.max(20, maxSpan * 2.5);
    if (raycaster.ray.intersectPlane(plane, inter) && inter.distanceTo(controls.target) <= maxRayDist) {
      localPt = inter.clone();
      localPt.y -= explodeYOffset;
    } else {
      const closest = new THREE.Vector3();
      raycaster.ray.closestPointToPoint(controls.target, closest);
      localPt = closest;
      localPt.y -= explodeYOffset;
    }
  }

  const pointMm = threeLocalToBimMm(localPt);
  if (storey === 'UNK') storey = inferStoreyForZ(pointMm[2]);
  const nearby = findNearbyElements(pointMm, hitElement?.key || null, 1800);
  openReviewPopover({
    point_mm: pointMm,
    storey,
    viewport_side: side,
    hit_element: hitElement,
    nearby,
    issue_type: hitElement ? '' : '漏建/缺失',
    severity: 'medium',
    comment: '',
  }, ev.clientX, ev.clientY, null);
}

// 绑定选点评价 UI 事件
$('btn-review-mode').onclick = () => setReviewMode(!state.reviewMode);
const btnRevSel = $('btn-review-selected');
if (btnRevSel) {
  btnRevSel.onclick = () => {
    if (!state.selectedKey) {
      setReviewMode(true);
      showReviewToast('请先在 3D 视图中点击任意位置或构件进行评价');
      return;
    }
    const [role, idxStr] = state.selectedKey.split(':');
    const entry = role === 'pred' ? predEntries[Number(idxStr)] : refEntries[Number(idxStr)];
    if (!entry) return;
    const ptMm = entry.rec.ctr_mm.map((v) => Math.round(v));
    const hitEl = summarizeElementForFeedback(entry, 0);
    const nearby = findNearbyElements(ptMm, entry.key, 1800);
    openReviewPopover({
      point_mm: ptMm,
      storey: entry.rec.storey || inferStoreyForZ(ptMm[2]),
      viewport_side: role,
      hit_element: hitEl,
      nearby,
      issue_type: '',
      severity: 'medium',
      comment: '',
    }, window.innerWidth * 0.5 - 160, window.innerHeight * 0.32, null);
  };
}
$('rpop-close').onclick = () => closeReviewPopover();
$('rpop-cancel').onclick = () => closeReviewPopover();
$('rpop-save').onclick = () => commitReviewPopover();
for (const b of $('rpop-tags').querySelectorAll('.rtag-btn')) {
  b.onclick = () => {
    const wasOn = b.classList.contains('on');
    for (const o of $('rpop-tags').querySelectorAll('.rtag-btn')) o.classList.remove('on');
    if (!wasOn) b.classList.add('on');
  };
}
$('rpop-comment').addEventListener('keydown', (ev) => {
  if ((ev.ctrlKey || ev.metaKey) && ev.key === 'Enter') {
    ev.preventDefault();
    commitReviewPopover();
  } else if (ev.key === 'Escape') {
    ev.preventDefault();
    closeReviewPopover();
  }
});
$('btn-review-copy').onclick = () => {
  if (!state.reviewNotes.length) {
    showReviewToast('当前还没有评价记录，请先在模型上选点评价');
    return;
  }
  const md = buildFeedbackMarkdown(state.reviewNotes);
  copyTextReliably(md, `📋 已复制 ${state.reviewNotes.length} 条位置评价，直接粘贴发给 AI 即可定位修改！`);
};
$('btn-review-export').onclick = () => exportReviewJson();
$('btn-review-import').onclick = () => $('review-import-file').click();
$('review-import-file').onchange = (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const obj = JSON.parse(String(reader.result || '{}'));
      let imported = [];
      if (Array.isArray(obj.cases)) {
        const match = obj.cases.find((c) => String(c.case_id) === CASE_ID);
        if (match && Array.isArray(match.notes)) imported = match.notes;
      } else if (Array.isArray(obj.notes)) {
        imported = obj.notes;
      }
      if (!imported.length) {
        showReviewToast(`该 JSON 中未找到题 ${CASE_ID} 的评价记录`);
        return;
      }
      const existingIds = new Set(state.reviewNotes.map((x) => x.id));
      let added = 0;
      for (const n of imported) {
        if (n && n.point_mm && !existingIds.has(n.id)) {
          state.reviewNotes.push(n);
          added++;
        }
      }
      saveReviewNotes(); renderReviewList(); rebuildReviewPins();
      showReviewToast(`📂 已导入 ${added} 条评价记录`);
    } catch (_) {
      showReviewToast('JSON 文件格式解析失败');
    }
  };
  reader.readAsText(file, 'utf-8');
  ev.target.value = '';
};
$('btn-review-clear').onclick = () => {
  if (!state.reviewNotes.length) return;
  if (!window.confirm(`确认清空题 ${CASE_ID} 的全部 ${state.reviewNotes.length} 条评价记录？`)) return;
  state.reviewNotes = [];
  state.activeNoteId = null;
  saveReviewNotes(); renderReviewList(); rebuildReviewPins();
  showReviewToast('已清空当前题评价记录');
};
$('copy-modal-close').onclick = () => $('copy-fallback-modal').classList.remove('open');
$('copy-modal-btn').onclick = () => {
  copyTextReliably($('copy-fallback-text').value, '📋 已复制到剪贴板');
};

// 点击拾取构件或选点评价（兼容并排双视口）
const raycaster = new THREE.Raycaster();
let downPos = null;
canvas.addEventListener('pointerdown', (ev) => {
  if (ev.button !== 0) { downPos = null; return; }
  downPos = { x: ev.clientX, y: ev.clientY };
});
canvas.addEventListener('pointerup', (ev) => {
  if (ev.button !== 0 || !downPos || Math.hypot(ev.clientX - downPos.x, ev.clientY - downPos.y) > 5) return;
  if (state.reviewMode || ev.altKey) {
    pickReviewLocationAtEvent(ev);
    return;
  }
  const w = window.innerWidth;
  const h = window.innerHeight;
  let nx, ny, targets;
  if (state.mode === 'split') {
    const rightHalf = ev.clientX >= w * 0.5;
    nx = ((rightHalf ? ev.clientX - w * 0.5 : ev.clientX) / (w * 0.5)) * 2 - 1;
    ny = -(ev.clientY / h) * 2 + 1;
    targets = (rightHalf ? refEntries : predEntries).filter((e) => e.mesh.visible).map((e) => e.mesh);
  } else {
    nx = (ev.clientX / w) * 2 - 1;
    ny = -(ev.clientY / h) * 2 + 1;
    const pool = state.mode === 'ref' ? refEntries : predEntries.concat(state.mode === 'overlay' ? refOverlayEntries : []);
    targets = pool.filter((e) => e.mesh.visible).map((e) => e.mesh);
  }
  raycaster.setFromCamera(new THREE.Vector2(nx, ny), camera);
  const hits = raycaster.intersectObjects(targets, false);
  if (hits.length) {
    selectKey(hits[0].object.userData.key, false);
  }
});

window.addEventListener('keydown', (ev) => {
  const tag = ev.target?.tagName;
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || ev.target?.isContentEditable) return;
  if (ev.key === 'Escape') {
    if ($('review-popover').classList.contains('open')) closeReviewPopover();
    else if (state.reviewMode) setReviewMode(false);
  } else if (ev.key === 'c' || ev.key === 'C') {
    setReviewMode(!state.reviewMode);
  } else if (ev.key === 'ArrowRight') stepSelect(1);
  else if (ev.key === 'ArrowLeft') stepSelect(-1);
  else if (ev.key === 'i' || ev.key === 'I') $('btn-isolate').click();
  else if (ev.key === 'r' || ev.key === 'R') resetCamera();
});

// ---------------- Render loop ----------------
function resize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setSize(w, h, false);
  syncTopbarOffset();
}
window.addEventListener('resize', resize);
resize();

loadReviewNotes();
buildChips();
buildLegend();
buildKpis();
updateClipMaterials();
rebuildPartList();
renderReviewList();
updateScene();
resetCamera();
try {
  if (window.parent && window.parent !== window) {
    window.parent.postMessage({
      type: 'CAD2BIM_REVIEW_READY',
      case_id: CASE_ID,
      run_id: RUN_ID,
      local_count: state.reviewNotes.length,
    }, '*');
  }
} catch (_) {}

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setScissorTest(state.mode === 'split');
  if (state.mode === 'split') {
    const hw = Math.floor(w * 0.5);
    camera.aspect = hw / h;
    camera.updateProjectionMatrix();

    renderer.setViewport(0, 0, hw, h);
    renderer.setScissor(0, 0, hw, h);
    renderer.render(scenePred, camera);

    renderer.setViewport(hw, 0, w - hw, h);
    renderer.setScissor(hw, 0, w - hw, h);
    renderer.render(sceneRef, camera);
  } else {
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setViewport(0, 0, w, h);
    renderer.render(state.mode === 'ref' ? sceneRef : scenePred, camera);
  }
  updateProjectedLabels();
  updateReviewPinProjection();
}
animate();
