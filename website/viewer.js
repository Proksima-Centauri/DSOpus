import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const $ = id => document.getElementById(id);
const canvas = $('sceneCanvas'), status = $('viewerStatus'), empty = $('viewerEmpty');
const select = $('sceneSelect'), scale = $('sceneScale'), nav = $('sceneNav'), preset = $('scenePreset');
const messages = {
  pl: { waiting: 'Sceny 3D pojawią się po opublikowaniu modeli.', loading: 'Ładowanie sceny…', error: 'Nie udało się wczytać sceny 3D.', webgl: 'Przeglądarka nie obsługuje WebGL.' },
  en: { waiting: '3D scenes will appear when models are published.', loading: 'Loading scene…', error: 'The 3D scene could not be loaded.', webgl: 'WebGL is unavailable in this browser.' }
};
let message = 'waiting';
function updateMessage() {
  const lang = document.documentElement.lang === 'en' ? 'en' : 'pl';
  status.textContent = messages[lang][message];
}
new MutationObserver(updateMessage).observe(document.documentElement, { attributes: true, attributeFilter: ['lang'] });
function announce(key) { message = key; updateMessage(); }

let renderer, world, camera, orbit, root, volumeGroup, grid, imageSurface;
let stars = [], volumes = [], radius = 1, baseBounds, normal = new THREE.Vector3(0,0,1);
let imageUp = new THREE.Vector3(0,1,0), observer = null, speed = 1, loadId = 0;
const clock = new THREE.Clock(), keys = new Set(), loader = new GLTFLoader();
const tmp = new THREE.Vector3(), right = new THREE.Vector3(), forward = new THREE.Vector3();
const rotation = new THREE.Quaternion();
let dragging = false, pointerX = 0, pointerY = 0;

function init() {
  if (renderer) return true;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  } catch (_) { announce('webgl'); return false; }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  world = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(55, 1, 0.001, 1000);
  orbit = new OrbitControls(camera, canvas);
  orbit.enabled = nav.selectedIndex === 0;
  orbit.enableDamping = true;
  orbit.dampingFactor = 0.12;
  world.add(new THREE.AmbientLight(0xffffff, 1.5));
  const light = new THREE.DirectionalLight(0xffffff, 2);
  light.position.set(3, 5, 4); world.add(light);
  new ResizeObserver(resize).observe(canvas);
  resize();
  requestAnimationFrame(frame);
  return true;
}
function resize() {
  if (!renderer) return;
  const w = Math.max(1, canvas.clientWidth), h = Math.max(1, canvas.clientHeight);
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
}
function disposeObject(object) {
  const materials = new Set(), textures = new Set();
  object.traverse(o => {
    if (!o.isMesh && !o.isLineSegments && !o.isPoints) return;
    o.geometry?.dispose();
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      if (!m) continue;
      materials.add(m);
      for (const value of Object.values(m)) if (value?.isTexture) textures.add(value);
    }
  });
  materials.forEach(m => m.dispose()); textures.forEach(t => t.dispose());
}
function clearScene() {
  if (root) { world.remove(root); disposeObject(root); root = null; }
  if (grid) { world.remove(grid); grid.geometry.dispose(); grid.material.dispose(); grid = null; }
  stars = []; volumes = []; observer = null; imageSurface = null;
}
function nodeName(o) {
  let name = '';
  for (let p = o; p && p !== root; p = p.parent) name += ' ' + p.name;
  return name;
}
// Derive the observation direction and up vector from the image UVs.
function imageOrientation(mesh) {
  const g = mesh.geometry, p = g?.attributes.position, uv = g?.attributes.uv;
  if (!p || !uv || p.count < 3) return null;
  const index = g.index;
  const count = index ? index.count : p.count;
  for (let i = 0; i + 2 < Math.min(count, 300); i += 3) {
    const ids = [0,1,2].map(k => index ? index.getX(i+k) : i+k);
    const points = ids.map(j => new THREE.Vector3().fromBufferAttribute(p,j).applyMatrix4(mesh.matrixWorld));
    const tex = ids.map(j => new THREE.Vector2().fromBufferAttribute(uv,j));
    const a = points[1].clone().sub(points[0]), b = points[2].clone().sub(points[0]);
    const du1 = tex[1].x-tex[0].x, dv1 = tex[1].y-tex[0].y;
    const du2 = tex[2].x-tex[0].x, dv2 = tex[2].y-tex[0].y;
    const det = du1*dv2-du2*dv1;
    if (Math.abs(det) < 1e-12) continue;
    const u = a.clone().multiplyScalar(dv2).addScaledVector(b,-dv1).divideScalar(det);
    const v = b.clone().multiplyScalar(du1).addScaledVector(a,-du2).divideScalar(det);
    const n = new THREE.Vector3().crossVectors(v,u);
    if (n.lengthSq() < 1e-30) continue;
    n.normalize();
    const up = v.clone().negate().addScaledVector(n, v.dot(n)).normalize();
    return { n, up };
  }
  return null;
}
// DSOpus exports each catalogue star as eight triangles. Keep its position
// and relative brightness while limiting its display size near the image.
function sizeCatalogueStars(imageRadius) {
  for (const mesh of stars) {
    const position = mesh.geometry?.attributes.position;
    if (!mesh.isMesh || !position || mesh.geometry.index || position.count % 24) continue;
    const center = new THREE.Vector3(), point = new THREE.Vector3();
    for (let first = 0; first < position.count; first += 24) {
      center.set(0,0,0);
      for (let j = 0; j < 24; j++) center.add(point.fromBufferAttribute(position,first+j));
      center.multiplyScalar(1/24);
      let r = 0;
      for (let j = 0; j < 24; j++) r = Math.max(r, point.fromBufferAttribute(position,first+j).distanceTo(center));
      const factor = Math.min(1, imageRadius * 0.0015 / Math.max(r, 1e-20));
      for (let j = 0; j < 24; j++) {
        point.fromBufferAttribute(position,first+j).sub(center).multiplyScalar(factor).add(center);
        position.setXYZ(first+j,point.x,point.y,point.z);
      }
    }
    position.needsUpdate = true;
    mesh.geometry.computeBoundingBox(); mesh.geometry.computeBoundingSphere();
  }
}
function install(gltf) {
  clearScene();
  root = new THREE.Group();
  volumeGroup = new THREE.Group();
  root.add(gltf.scene, volumeGroup);
  root.updateMatrixWorld(true);
  const meshes = [];
  gltf.scene.traverse(o => { if (o.isMesh || o.isPoints || o.isLineSegments) meshes.push(o); });
  let orientation = null;
  for (const mesh of meshes) {
    if (/gaia[ _-]*stars|\bstars\b/i.test(nodeName(mesh))) stars.push(mesh);
    else {
      volumes.push(mesh);
      if (!orientation && mesh.isMesh) orientation = imageOrientation(mesh);
    }
  }
  normal.copy(orientation?.n || new THREE.Vector3(0,0,1));
  imageUp.copy(orientation?.up || new THREE.Vector3(0,1,0));
  // Preserve world transforms while moving image meshes into the depth group.
  for (const mesh of volumes) volumeGroup.attach(mesh);
  root.updateMatrixWorld(true);
  // Catalogue stars can span thousands of parsecs while the image occupies
  // a tiny part of that range. Frame the image, keeping stars at true scale.
  baseBounds = new THREE.Box3();
  for (const mesh of volumes) baseBounds.expandByObject(mesh);
  if (baseBounds.isEmpty()) baseBounds.setFromObject(root);
  if (gltf.parser.json.asset?.generator === 'DSOpus') {
    sizeCatalogueStars(baseBounds.getSize(new THREE.Vector3()).length() * 0.5);
    // The exported dust weights can be zero across the observed nebula.
    // Retain a sharp image surface for views close to the observation axis.
    const layers = volumes.filter(o => o.isMesh && /image[ _-]*volume/i.test(nodeName(o)));
    if (layers.length) {
      const layer = layers[Math.floor(layers.length / 2)];
      imageSurface = layer.clone();
      imageSurface.geometry = layer.geometry.clone();
      imageSurface.geometry.deleteAttribute('color');
      imageSurface.material = layer.material.clone();
      imageSurface.material.vertexColors = false;
      imageSurface.material.transparent = true;
      imageSurface.material.depthWrite = false;
      imageSurface.renderOrder = 50;
      volumeGroup.add(imageSurface);
    }
  }
  if (baseBounds.isEmpty()) { disposeObject(root); root = null; throw Error('Empty model'); }
  const obs = gltf.parser.json.asset?.extras?.observerPosition;
  observer = Array.isArray(obs) && obs.length === 3 ? new THREE.Vector3(...obs) : null;
  const center = baseBounds.getCenter(new THREE.Vector3());
  volumeGroup.userData.center = center;
  world.add(root);
  applyDepth(); applyScale();
  empty.hidden = true;
}
function applyDepth() {
  if (!root || !volumeGroup.userData.center) return;
  const factor = $('showDepth').checked ? 1 : 0.00001;
  const n = normal, c = volumeGroup.userData.center, k = factor-1;
  const m = new THREE.Matrix4().set(
    1+k*n.x*n.x,k*n.x*n.y,k*n.x*n.z,0,
    k*n.y*n.x,1+k*n.y*n.y,k*n.y*n.z,0,
    k*n.z*n.x,k*n.z*n.y,1+k*n.z*n.z,0, 0,0,0,1);
  volumeGroup.matrixAutoUpdate = false;
  volumeGroup.matrix.makeTranslation(c.x,c.y,c.z).multiply(m)
    .multiply(new THREE.Matrix4().makeTranslation(-c.x,-c.y,-c.z));
  volumeGroup.matrixWorldNeedsUpdate = true;
}
function applyScale() {
  if (!root) return;
  const center = baseBounds.getCenter(new THREE.Vector3());
  const size = baseBounds.getSize(new THREE.Vector3());
  const max = Math.max(size.x,size.y,size.z,1e-15);
  root.scale.set(1,1,1);
  if (scale.selectedIndex === 1) {
    root.scale.set(...[size.x,size.y,size.z].map(v => 2 / Math.max(v,max*1e-6)));
  }
  root.position.copy(center).multiply(root.scale).negate();
  root.updateMatrixWorld(true);
  const bounds = baseBounds.clone().applyMatrix4(root.matrixWorld);
  radius = Math.max(bounds.getSize(new THREE.Vector3()).length()*0.5, 1e-7);
  camera.near = Math.max(radius*0.01, 1e-10);
  camera.far = Math.max(radius*10000, 1);
  camera.updateProjectionMatrix();
  if (grid) { world.remove(grid); grid.geometry.dispose(); grid.material.dispose(); }
  grid = new THREE.GridHelper(radius*2, 20, 0x777eb0, 0x444b69);
  const imageNormal = normal.clone().applyNormalMatrix(new THREE.Matrix3().getNormalMatrix(root.matrixWorld));
  grid.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0), imageNormal);
  grid.visible = $('showGrid').checked; world.add(grid);
  setPreset(0);
}
function directionInWorld(v) {
  return v.clone().multiply(root.scale).normalize();
}
function setPreset(which) {
  if (!root) return;
  // Normals transform by the inverse transpose under cube normalization.
  const front = normal.clone().applyNormalMatrix(new THREE.Matrix3().getNormalMatrix(root.matrixWorld));
  const up = directionInWorld(imageUp);
  up.addScaledVector(front, -up.dot(front)).normalize();
  const side = new THREE.Vector3().crossVectors(up,front).normalize();
  const dirs = [front,front,front.clone().negate(),side.clone().negate(),side,up,up.clone().negate(),front];
  const dir = dirs[which] || front;
  camera.up.copy((which === 5 || which === 6) ? front.clone().multiplyScalar(which === 5 ? -1 : 1) : up);
  const fitDistance = radius * 1.9 / Math.min(1, camera.aspect);
  camera.position.copy(dir).multiplyScalar(fitDistance);
  if (which === 7 && observer) camera.position.copy(observer).applyMatrix4(root.matrixWorld);
  if (camera.position.lengthSq() < 1e-20) camera.position.copy(front).multiplyScalar(radius*2.7);
  camera.far = Math.max(radius*10000, camera.position.length()*4, 1);
  camera.updateProjectionMatrix();
  camera.lookAt(0,0,0);
  orbit.target.set(0,0,0);
  orbit.minDistance = radius*0.0001; orbit.maxDistance = Math.max(radius*10000,camera.position.length()*2);
  orbit.update();
  if (nav.selectedIndex === 1) canvas.focus({preventScroll:true});
}
function visibility() {
  stars.forEach(o => o.visible = $('showStars').checked);
  volumes.forEach(o => o.visible = $('showVolume').checked);
  if (grid) grid.visible = $('showGrid').checked;
}
function frame() {
  const dt = Math.min(clock.getDelta(), 0.05);
  if (root && imageSurface) {
    const n = normal.clone().applyNormalMatrix(new THREE.Matrix3().getNormalMatrix(root.matrixWorld));
    camera.getWorldDirection(forward);
    const angle = Math.acos(THREE.MathUtils.clamp(Math.abs(forward.dot(n)), 0, 1));
    const t = THREE.MathUtils.clamp((angle - 8*Math.PI/180) / (32*Math.PI/180), 0, 1);
    const blend = nav.selectedIndex === 1 ? 0 : 1 - t*t*(3-2*t);
    imageSurface.visible = $('showVolume').checked && blend > 0.001;
    imageSurface.material.opacity = blend;
    for (const layer of volumes) layer.visible = $('showVolume').checked && blend < 0.999;
  }
  if (root && nav.selectedIndex === 1) {
    camera.getWorldDirection(forward);
    right.crossVectors(forward,camera.up).normalize();
    const step = radius*0.7*speed*dt*(keys.has('Shift') ? 4 : 1);
    if (keys.has('w')) camera.position.addScaledVector(forward,step);
    if (keys.has('s')) camera.position.addScaledVector(forward,-step);
    if (keys.has('d')) camera.position.addScaledVector(right,step);
    if (keys.has('a')) camera.position.addScaledVector(right,-step);
    if (keys.has('e')) camera.position.addScaledVector(camera.up,step);
    if (keys.has('q')) camera.position.addScaledVector(camera.up,-step);
  } else if (root) orbit.update();
  renderer.render(world,camera);
  requestAnimationFrame(frame);
}
async function load(url) {
  const id = ++loadId;
  if (!init()) return;
  clearScene();
  empty.hidden = false;
  announce('loading');
  try {
    const gltf = await loader.loadAsync(url);
    if (id !== loadId) { disposeObject(gltf.scene); return; }
    install(gltf); visibility(); preset.selectedIndex = 0;
    empty.hidden = true;
  } catch (_) {
    if (id !== loadId) return;
    announce('error'); empty.hidden = false;
  }
}
scale.addEventListener('change', () => { if (root) applyScale(); });
nav.addEventListener('change', () => {
  keys.clear(); dragging = false;
  if (!orbit) return;
  orbit.enabled = nav.selectedIndex === 0;
  if (!orbit.enabled) canvas.focus({preventScroll:true});
  else {
    camera.getWorldDirection(tmp);
    orbit.target.copy(camera.position).addScaledVector(tmp,radius);
    orbit.update();
  }
});
preset.addEventListener('change', () => {
  setPreset(preset.selectedIndex);
  preset.selectedIndex = 0;
});
for (const id of ['showStars','showVolume','showGrid','showDepth']) $(id).addEventListener('change', () => {
  applyDepth(); visibility();
});
canvas.addEventListener('pointerdown', e => {
  if (nav.selectedIndex !== 1 || !root) return;
  canvas.focus({preventScroll:true}); dragging = true;
  pointerX = e.clientX; pointerY = e.clientY; canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointermove', e => {
  if (!dragging || nav.selectedIndex !== 1) return;
  const dx = e.clientX-pointerX, dy = e.clientY-pointerY;
  pointerX=e.clientX; pointerY=e.clientY;
  camera.rotateOnWorldAxis(camera.up, -dx*0.003);
  camera.getWorldDirection(forward);
  right.crossVectors(forward,camera.up).normalize();
  const pitch = -dy*0.003;
  rotation.setFromAxisAngle(right,pitch);
  tmp.copy(forward).applyQuaternion(rotation);
  if (Math.abs(tmp.dot(camera.up)) < 0.995) camera.rotateOnWorldAxis(right,pitch);
});
for (const event of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(event, () => { dragging = false; });
canvas.addEventListener('wheel', e => {
  if (nav.selectedIndex !== 1 || !root) return;
  e.preventDefault(); speed = THREE.MathUtils.clamp(speed*Math.exp(-e.deltaY*0.001),0.001,1000);
}, {passive:false});
canvas.addEventListener('keydown', e => {
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (nav.selectedIndex === 1 && ['w','a','s','d','q','e','Shift'].includes(key)) {
    e.preventDefault(); keys.add(key);
  }
});
window.addEventListener('keyup', e => keys.delete(e.key.length === 1 ? e.key.toLowerCase() : e.key));
window.addEventListener('blur', () => { keys.clear(); dragging = false; });
canvas.addEventListener('blur', () => { keys.clear(); dragging = false; });

const modelBase = new URL('./website/models/', document.baseURI);
fetch(new URL('manifest.json', modelBase)).then(r => r.ok ? r.json() : []).then(items => {
  if (!Array.isArray(items)) return;
  const scenes = items.flatMap(item => {
    if (!item || typeof item.file !== 'string' || typeof item.title !== 'string') return [];
    const url = new URL(item.file, modelBase);
    return url.origin === location.origin && url.pathname.startsWith(modelBase.pathname) && /\.glb$/i.test(url.pathname)
      ? [{url:url.href, title:item.title}] : [];
  });
  if (!scenes.length) return;
  select.replaceChildren(...scenes.map((item,i) => new Option(item.title,String(i))));
  select.disabled = false;
  select.addEventListener('change', () => load(scenes[select.selectedIndex].url));
  load(scenes[0].url);
}).catch(() => { announce('error'); empty.hidden = false; });
