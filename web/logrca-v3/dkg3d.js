import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
const PALETTE = [
  ['service', '#55d6c2'],
  ['pod', '#86b9ff'],
  ['container', '#a88bff'],
  ['database', '#ffc56e'],
  ['queue', '#ff8b9b'],
  ['host', '#71d5ed'],
  ['process', '#a8d88c'],
];

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const safeHtml = value => String(value ?? 'không có dữ liệu').replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[char]));

function stableHash(value) {
  let hash = 2166136261;
  for (const char of String(value)) hash = Math.imul(hash ^ char.charCodeAt(0), 16777619);
  return hash >>> 0;
}

function typeColor(node) {
  const kind = String(node.gnn0_type || node.type || '').toLowerCase();
  const found = PALETTE.find(([key]) => kind.includes(key));
  if (found) return new THREE.Color(found[1]);
  return new THREE.Color(['#69cdd0', '#8ca7e8', '#95c5a1', '#d2a4d5'][stableHash(kind) % 4]);
}

function makeForceLayout(nodes, edges, rootScores, previous = new Map()) {
  const ids = nodes.map(node => node.id);
  const positions = new Map();
  const rootNode = nodes.filter(node => node.role === 'candidate')
    .sort((a, b) => (rootScores[b.id] ?? -1) - (rootScores[a.id] ?? -1))[0];
  let seed = 1729;
  const random = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  for (const id of ids) {
    positions.set(id, previous.get(id)?.clone() || new THREE.Vector3(
      (random() - 0.5) * 2.8, (random() - 0.5) * 2.8, (random() - 0.5) * 2.8,
    ));
  }
  const links = edges.filter(edge => positions.has(edge.src) && positions.has(edge.dst));
  const fixed = new Set(rootNode ? [rootNode.id] : []);
  if (rootNode) positions.get(rootNode.id).set(0, 0, 0);
  const repulsion = Math.min(0.11, 0.035 + 8 / Math.max(80, ids.length * ids.length));
  for (let iteration = 0; iteration < 100; iteration++) {
    const forces = new Map(ids.map(id => [id, new THREE.Vector3()]));
    for (let i = 0; i < ids.length; i++) {
      for (let j = i + 1; j < ids.length; j++) {
        const a = positions.get(ids[i]);
        const b = positions.get(ids[j]);
        const delta = a.clone().sub(b);
        const distanceSq = Math.max(0.04, delta.lengthSq());
        delta.normalize().multiplyScalar(repulsion / distanceSq);
        forces.get(ids[i]).add(delta);
        forces.get(ids[j]).sub(delta);
      }
    }
    for (const edge of links) {
      const delta = positions.get(edge.dst).clone().sub(positions.get(edge.src));
      const distance = Math.max(0.001, delta.length());
      const desired = Number(edge.weight) > 0 ? clamp(1.25 / Math.sqrt(Number(edge.weight)), 0.65, 1.8) : 1.25;
      const force = delta.normalize().multiplyScalar((distance - desired) * 0.018);
      forces.get(edge.src).add(force);
      forces.get(edge.dst).sub(force);
    }
    for (const id of ids) {
      if (fixed.has(id)) continue;
      const position = positions.get(id);
      // Gentle centering keeps disconnected evidence near the DKG component without inventing links.
      forces.get(id).addScaledVector(position, -0.0018);
      position.addScaledVector(forces.get(id), 0.72);
    }
  }
  return { positions, rootId: rootNode?.id || null };
}

function quadraticSamples(start, end, samples = 18) {
  const midpoint = start.clone().add(end).multiplyScalar(0.5);
  const outward = midpoint.lengthSq() > 0.02 ? midpoint.clone().normalize() : new THREE.Vector3(0, 1, 0);
  const control = midpoint.add(outward.multiplyScalar(0.24));
  const curve = new THREE.QuadraticBezierCurve3(start, control, end);
  return { curve, points: curve.getPoints(samples) };
}

export class DKG3D {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.stage = canvas.closest('.graph-stage');
    this.callbacks = callbacks;
    this.tooltip = this.stage.querySelector('#graphTooltip');
    this.status = this.stage.querySelector('#graph3dStatus');
    this.fpsOutput = this.stage.querySelector('#graphFps');
    this.zoomOutput = this.stage.querySelector('#graphZoom');
    this.compassNeedle = this.stage.querySelector('#graphCompassNeedle');
    this.dragStart = null;
    this.dragMoved = false;
    this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.reducedEffects = this.reducedMotion;
    this.autoRotate = !this.reducedMotion;
    this.active = false;
    this.layoutMode = 'semantic';
    this.frame = 0;
    this.nodes = [];
    this.edges = [];
    this.positions = new Map();
    this.nodeIndex = new Map();
    this.edgePaths = new Map();
    this.visibleNodeIds = new Set();
    this.visibleEdgeIds = new Set();
    this.currentNodeIds = new Set();
    this.focusedNodeIds = null;
    this.selectedNode = null;
    this.selectedEdge = null;
    this.rootScores = {};
    this.impactScores = {};
    this.eventOrder = {};
    this.playhead = 0;
    this.pointer = new THREE.Vector2();
    this.raycaster = new THREE.Raycaster();
    this.raycaster.params.Line.threshold = 0.065;
    this.lastInteraction = 0;
    this.lastFrame = performance.now();
    this.fpsFrames = 0;
    this.fpsStart = performance.now();
    this.fps = 0;
    this.previousSignature = '';
    this.lastStatus = '';

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#0b131b');
    this.camera = new THREE.PerspectiveCamera(48, 1, 0.1, 80);
    this.camera.position.set(0, 0.35, 4.8);
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      alpha: false,
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    const gl = this.renderer.getContext();
    const debugInfo = gl.getExtension('WEBGL_debug_renderer_info');
    this.rendererName = debugInfo ? gl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL) : '';
    this.softwareRenderer = /swiftshader|llvmpipe|software raster/i.test(this.rendererName);
    this.renderer.setPixelRatio(this.softwareRenderer ? 0.8 : Math.min(window.devicePixelRatio || 1, 1.75));
    if (this.softwareRenderer) this.reducedEffects = true;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.1;
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.enablePan = true;
    this.controls.minDistance = 1.8;
    this.controls.maxDistance = 18;
    this.controls.autoRotate = this.autoRotate;
    this.controls.autoRotateSpeed = 0.25;
    this.controls.target.set(0, 0, 0);
    this.controls.addEventListener('start', () => {
      this.lastInteraction = performance.now();
      this.controls.autoRotate = false;
    });
    this.controls.addEventListener('end', () => {
      this.lastInteraction = performance.now();
    });

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.65, 0.45, 0.72);
    this.composer.addPass(this.bloomPass);

    this.world = new THREE.Group();
    this.scene.add(this.world);
    this.addLights();
    this.rootRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.17, 0.016, 8, 48),
      new THREE.MeshBasicMaterial({ color: '#ff4658', transparent: true, opacity: 0.9 }),
    );
    this.world.add(this.rootRing);
    this.selectedRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.13, 0.009, 8, 40),
      new THREE.MeshBasicMaterial({ color: '#ffe18a', transparent: true, opacity: 0.95 }),
    );
    this.world.add(this.selectedRing);
    this.selectedRing.visible = false;
    this.nodeGeometry = new THREE.SphereGeometry(0.075, 14, 10);
    this.nodeMaterial = new THREE.MeshStandardMaterial({
      color: '#ffffff',
      roughness: 0.28,
      metalness: 0.2,
      emissive: '#5bc4d0',
      emissiveIntensity: 0.28,
      vertexColors: true,
    });
    this.nodeMesh = new THREE.InstancedMesh(this.nodeGeometry, this.nodeMaterial, 1);
    this.nodeMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.nodeMesh.count = 0;
    this.world.add(this.nodeMesh);
    this.requestedEdges = new THREE.LineSegments(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.74 }),
    );
    this.inferredEdges = new THREE.LineSegments(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.72 }),
    );
    this.world.add(this.requestedEdges, this.inferredEdges);
    this.particleMesh = new THREE.InstancedMesh(
      new THREE.SphereGeometry(0.025, 7, 5),
      new THREE.MeshBasicMaterial({ color: '#ffffff', vertexColors: true, toneMapped: false }),
      1,
    );
    this.particleMesh.count = 0;
    this.world.add(this.particleMesh);
    this.labelGroup = new THREE.Group();
    this.world.add(this.labelGroup);
    this.labelSprites = new Map();
    this.light = null;
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(this.stage);
    window.addEventListener('resize', this.resize);
    canvas.addEventListener('pointerdown', event => {
      this.dragStart = { x: event.clientX, y: event.clientY };
      this.dragMoved = false;
    });
    canvas.addEventListener('pointermove', event => this.pointerMove(event));
    canvas.addEventListener('pointerleave', () => this.hideTooltip());
    canvas.addEventListener('click', event => this.click(event));
    canvas.addEventListener('dblclick', event => this.doubleClick(event));
    canvas.addEventListener('keydown', event => this.keydown(event));
    canvas.tabIndex = 0;
    canvas.addEventListener('webglcontextlost', event => {
      event.preventDefault();
      this.setStatus('WebGL bị mất ngữ cảnh. Đang chuyển về chế độ 2D.');
      this.callbacks.onFallback?.();
    });
    this.resize();
    this.setStatus('Đang chờ DKG của sự cố.');
  }

  addLights() {
    this.scene.add(new THREE.AmbientLight('#98b8d8', 1.05));
    const key = new THREE.PointLight('#50d9d4', 22, 18);
    key.position.set(3.2, 2.8, 4.5);
    this.scene.add(key);
  }

  resize = () => {
    const width = Math.max(1, this.stage.clientWidth);
    const height = Math.max(1, this.stage.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    this.composer.setSize(width, height);
  };

  setActive(active) {
    this.active = active;
    if (active) {
      this.resize();
      if (!this.frame) this.frame = requestAnimationFrame(this.animate);
    } else if (this.frame) {
      cancelAnimationFrame(this.frame);
      this.frame = 0;
    }
  }

  setStatus(message) {
    if (message === this.lastStatus) return;
    this.lastStatus = message;
    if (!this.status) return;
    this.status.textContent = message;
    this.status.hidden = !message;
  }

  clear() {
    this.nodes = [];
    this.edges = [];
    this.previousSignature = '';
    this.positions.clear();
    this.nodeIndex.clear();
    this.visibleNodeIds.clear();
    this.visibleEdgeIds.clear();
    this.edgePaths.clear();
    this.nodeMesh.count = 0;
    this.requestedEdges.geometry.dispose();
    this.requestedEdges.geometry = new THREE.BufferGeometry();
    this.inferredEdges.geometry.dispose();
    this.inferredEdges.geometry = new THREE.BufferGeometry();
    this.particleMesh.count = 0;
    for (const sprite of this.labelSprites.values()) {
      this.labelGroup.remove(sprite);
      sprite.material.map?.dispose();
      sprite.material.dispose();
    }
    this.labelSprites.clear();
    this.selectedRing.visible = false;
    this.rootRing.visible = false;
    this.renderer.clear(true, true, true);
    if (this.frame) cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.layoutReady = false;
    this.setStatus('');
    this.renderer.setClearColor('#0b131b', 1);
    this.renderer.clear(true, true, true);
  }

  update(data) {
    const signature = `${data.nodes.map(node => node.id).join('\u001f')}|${data.edges.map(edge => edge.id).join('\u001f')}|${this.layoutMode}`;
    this.nodes = data.nodes;
    this.edges = data.edges;
    this.visibleNodeIds = data.visibleNodeIds;
    this.visibleEdgeIds = data.visibleEdgeIds;
    this.currentNodeIds = data.currentNodeIds;
    this.focusedNodeIds = data.focusedNodeIds;
    this.selectedNode = data.selectedNode;
    this.selectedEdge = data.selectedEdge;
    this.rootScores = data.rootScores;
    this.impactScores = data.impactScores;
    this.eventOrder = data.eventOrder;
    this.playhead = data.playhead;
    this.renderer.setClearColor('#0b131b', 1);

    if (signature !== this.previousSignature) {
      this.previousSignature = signature;
      const layout = makeForceLayout(this.nodes, this.edges, this.rootScores, this.positions);
      if(this.layoutMode==='semantic'&&data.layered){
        const {positions,width,height}=data.layered;
        const scale=4/Math.max(width,height);
        this.positions=new Map(this.nodes.map(node=>{
          const p=positions[node.id];
          return [node.id,new THREE.Vector3((p.x-width/2)*scale,(height/2-p.y)*scale,0)];
        }));
      }else this.positions = layout.positions;
      this.rootId = layout.rootId;
      this.layoutReady = true;
      this.rebuildNodes();
      this.rebuildEdges();
      this.rebuildLabels();
    } else if (this.selectedEdge !== this.lastBuiltSelectedEdge
      || this.visibleEdgeIds.size !== this.lastBuiltVisibleEdgeCount
      || [...this.visibleEdgeIds].some(id => !this.lastBuiltVisibleEdgeIds?.has(id))) {
      this.rebuildEdges();
    }
    this.updateNodes();
    this.updateLabels();
    this.renderer.render(this.scene, this.camera);
    const tooLarge = this.nodes.length > 300 || this.visibleEdgeIds.size > 1500;
    this.bloomPass.enabled = !this.reducedEffects && !tooLarge && !this.softwareRenderer;
    this.bloomPass.strength = 0.65;
    const effectNote = tooLarge ? ' · bloom off (large graph)' : '';
    const rendererNote = this.softwareRenderer ? ' · SwiftShader: bloom off, scale 0.8' : '';
    this.setStatus(`${this.nodes.length} node · ${this.visibleEdgeIds.size} cạnh đang thấy${effectNote}${rendererNote}`);
    if (this.active && this.nodes.length && !this.frame) this.frame = requestAnimationFrame(this.animate);
  }

  rebuildNodes() {
    this.nodeIndex = new Map(this.nodes.map((node, index) => [node.id, index]));
    const replacement = new THREE.InstancedMesh(this.nodeGeometry, this.nodeMaterial, Math.max(1, this.nodes.length));
    replacement.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    replacement.count = this.nodes.length;
    this.world.remove(this.nodeMesh);
    this.nodeMesh.dispose?.();
    this.nodeMesh = replacement;
    this.world.add(this.nodeMesh);
    this.updateNodes();
  }

  rebuildEdges() {
    const solidPositions = [];
    const solidColors = [];
    const dashedPositions = [];
    const dashedColors = [];
    this.edgePaths.clear();
    const active = this.edges.filter(edge => this.visibleEdgeIds.has(edge.id));
    for (const edge of active) {
      const start = this.positions.get(edge.src);
      const end = this.positions.get(edge.dst);
      if (!start || !end) continue;
      const { curve, points } = quadraticSamples(start, end);
      this.edgePaths.set(edge.id, { edge, curve, points });
      const inferred = edge.provenance === 'inferred';
      const fault = edgeFault(edge);
      const selected = edge.id === this.selectedEdge;
      const color = new THREE.Color(selected ? '#ffe18a' : fault ? '#ff5967' : inferred ? '#dfab62' : '#6dd9e7');
      const positions = inferred ? dashedPositions : solidPositions;
      const colors = inferred ? dashedColors : solidColors;
      for (let i = 0; i < points.length - 1; i++) {
        if (inferred && i % 2) continue;
        const a = points[i];
        const b = points[i + 1];
        positions.push(a.x, a.y, a.z, b.x, b.y, b.z);
        colors.push(color.r, color.g, color.b, color.r, color.g, color.b);
      }
    }
    this.replaceLineGeometry(this.requestedEdges, solidPositions, solidColors);
    this.replaceLineGeometry(this.inferredEdges, dashedPositions, dashedColors);
    this.particleMesh.count = active.length * 2;
    this.particleEdges = active.filter(edge => this.edgePaths.has(edge.id));
    this.particleMesh.instanceMatrix.needsUpdate = true;
    this.lastBuiltSelectedEdge = this.selectedEdge;
    this.lastBuiltVisibleEdgeCount = this.visibleEdgeIds.size;
    this.lastBuiltVisibleEdgeIds = new Set(this.visibleEdgeIds);
  }

  replaceLineGeometry(lines, positions, colors) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    lines.geometry.dispose();
    lines.geometry = geometry;
  }

  rebuildLabels() {
    for (const sprite of this.labelSprites.values()) {
      this.labelGroup.remove(sprite);
      sprite.material.map?.dispose();
      sprite.material.dispose();
    }
    this.labelSprites.clear();
    for (const node of this.nodes) {
      const canvas = document.createElement('canvas');
      canvas.width = 512;
      canvas.height = 96;
      const context = canvas.getContext('2d');
      context.font = '600 40px Segoe UI, sans-serif';
      const name = String(node.name || node.id);
      const width = Math.min(500, context.measureText(name).width + 34);
      canvas.width = Math.ceil(width + 8);
      context.font = '600 40px Segoe UI, sans-serif';
      context.fillStyle = 'rgba(5, 14, 23, .86)';
      context.beginPath();
      context.roundRect(4, 8, width, 78, 20);
      context.fill();
      context.strokeStyle = '#4b8797';
      context.lineWidth = 3;
      context.stroke();
      context.fillStyle = '#e9fbff';
      context.fillText(name.slice(0, 32), 20, 59, width - 32);
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
        map: texture,
        transparent: true,
        depthTest: false,
        sizeAttenuation: true,
      }));
      sprite.scale.set(canvas.width / canvas.height * .24, .24, 1);
      sprite.userData.nodeId = node.id;
      this.labelGroup.add(sprite);
      this.labelSprites.set(node.id, sprite);
    }
  }

  updateNodes() {
    const matrix = new THREE.Matrix4();
    const position = new THREE.Vector3();
    const color = new THREE.Color();
    const scale = new THREE.Vector3();
    const quaternion = new THREE.Quaternion();
    const selected = this.selectedNode;
    const neighborhood = new Set(selected ? [selected] : []);
    if (selected) {
      for (const edge of this.edges) {
        if (!this.visibleEdgeIds.has(edge.id)) continue;
        if (edge.src === selected) neighborhood.add(edge.dst);
        if (edge.dst === selected) neighborhood.add(edge.src);
      }
    }

    this.nodes.forEach((node, index) => {
      const at = this.positions.get(node.id) || new THREE.Vector3();
      const visible = this.visibleNodeIds.has(node.id)
        && (!this.focusedNodeIds || this.focusedNodeIds.has(node.id));
      const rawScores = [node.fault_score, this.rootScores[node.id] ?? node.root_score,
        this.impactScores[node.id] ?? node.impact_score].map(Number).filter(Number.isFinite);
      const suspicion = rawScores.length ? Math.max(...rawScores.map(value => clamp(value, 0, 1))) : 0.5;
      const emphasis = selected === node.id ? 1.55 : neighborhood.has(node.id) ? 1.12 : 1;
      const radius = visible ? (0.72 + suspicion * 0.68) * emphasis : 0;
      scale.setScalar(radius);
      matrix.compose(at, quaternion, scale);
      this.nodeMesh.setMatrixAt(index, matrix);
      color.copy(typeColor(node));
      if(Number.isFinite(this.rootScores[node.id])){
        color.lerp(new THREE.Color('#f28b7f'),clamp(this.rootScores[node.id],0,1));
      }
      if(node.tpAffected)color.lerp(new THREE.Color('#efaf63'),0.65);
      if (selected && !neighborhood.has(node.id)) color.multiplyScalar(0.22);
      if (this.currentNodeIds.has(node.id)) color.lerp(new THREE.Color('#fff1a8'), 0.35);
      this.nodeMesh.setColorAt(index, color);
    });
    this.nodeMesh.instanceMatrix.needsUpdate = true;
    if (this.nodeMesh.instanceColor) this.nodeMesh.instanceColor.needsUpdate = true;
    const explicit=this.nodes.some(node=>typeof node.t2Root==='boolean');
    const root=explicit?this.nodes.find(node=>node.t2Root)?.id:this.rootId;
    this.rootRing.visible = Boolean(root && this.visibleNodeIds.has(root));
    if (root && this.positions.has(root)) this.rootRing.position.copy(this.positions.get(root));
    this.selectedRing.visible = Boolean(selected && this.positions.has(selected));
    if (this.selectedRing.visible) this.selectedRing.position.copy(this.positions.get(selected));
  }

  updateLabels() {
    const cameraDirection = this.controls.target.clone().sub(this.camera.position).normalize();
    const candidates = [];
    for (const node of this.nodes) {
      const sprite = this.labelSprites.get(node.id);
      const position = this.positions.get(node.id);
      if (!sprite || !position) continue;
      const visible = this.visibleNodeIds.has(node.id)
        && (!this.focusedNodeIds || this.focusedNodeIds.has(node.id));
      sprite.position.copy(position);
      if(this.layoutMode==='semantic')sprite.position.y-=.17;
      const facing = position.clone().sub(this.camera.position).normalize().dot(cameraDirection);
      if (visible && (facing > 0.18 || node.id === this.selectedNode)) candidates.push({ sprite, node, facing });
      sprite.visible = false;
    }
    candidates.sort((a, b) => b.facing - a.facing);
    for (const item of candidates.slice(0, 36)) item.sprite.visible = true;
    const selected = this.labelSprites.get(this.selectedNode);
    if (selected) selected.visible = this.visibleNodeIds.has(this.selectedNode);
  }

  animate = now => {
    this.frame = 0;
    if (!this.active) return;
    const delta = Math.min(0.05, Math.max(0.001, (now - this.lastFrame) / 1000));
    this.lastFrame = now;
    const idle = now - this.lastInteraction > 1800;
    this.controls.autoRotate = this.autoRotate && idle && !this.selectedNode && !this.reducedMotion;
    this.controls.update();
    this.rootRing.scale.setScalar(this.reducedEffects ? 1 : 1 + Math.sin(now * 0.0022) * 0.12);
    this.selectedRing.scale.setScalar(this.reducedEffects ? 1 : 1 + Math.sin(now * 0.003) * 0.06);
    if (this.reducedEffects) this.particleMesh.count = 0;
    else this.updateParticles(now);
    this.updateLabels();
    if (this.reducedEffects || this.softwareRenderer) this.renderer.render(this.scene, this.camera);
    else this.composer.render(delta);
    this.updateHud(now);
    if (this.nodes.length) this.frame = requestAnimationFrame(this.animate);
  };

  updateParticles(now) {
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    let index = 0;
    for (const edge of this.particleEdges || []) {
      const path = this.edgePaths.get(edge.id);
      if (!path) continue;
      const evidence = edge.evidence || [];
      const order = evidence.map(row => this.eventOrder[String(row.event_id)]).filter(Number.isFinite);
      const offset = order.length ? Math.min(...order) * 0.025 : 0;
      const phase = ((now * 0.00022 + offset + this.playhead * 0.08) % 1 + 1) % 1;
      for (let direction = 0; direction < 2; direction++) {
        const t = direction === 0 ? phase : 1 - phase;
        dummy.position.copy(path.curve.getPoint(t));
        dummy.scale.setScalar(1);
        dummy.updateMatrix();
        this.particleMesh.setMatrixAt(index, dummy.matrix);
        color.set(direction === 0 ? '#66f4df' : '#ffb86b');
        this.particleMesh.setColorAt(index, color);
        index++;
      }
    }
    this.particleMesh.count = index;
    this.particleMesh.instanceMatrix.needsUpdate = true;
    if (this.particleMesh.instanceColor) this.particleMesh.instanceColor.needsUpdate = true;
  }

  updateHud(now) {
    this.fpsFrames++;
    if (now - this.fpsStart >= 1000) {
      this.fps = Math.round(this.fpsFrames * 1000 / (now - this.fpsStart));
      this.fpsFrames = 0;
      this.fpsStart = now;
      this.fpsOutput.textContent = `FPS ${this.fps}`;
    }
    const distance = this.camera.position.distanceTo(this.controls.target);
    this.zoomOutput.textContent = `${Math.round(640 / distance)}%`;
    this.compassNeedle.style.transform = `rotate(${THREE.MathUtils.radToDeg(this.controls.getAzimuthalAngle())}deg)`;
  }

  setLayout(mode) {
    if (!['semantic', 'force'].includes(mode) || this.layoutMode === mode) return;
    this.layoutMode = mode;
    this.previousSignature = '';
    this.callbacks.onLayoutChange?.(mode);
  }

  setReducedEffects(reduced) {
    this.reducedEffects = Boolean(reduced);
    this.bloomPass.enabled = !this.reducedEffects && !this.softwareRenderer;
  }

  setAutoRotate(enabled) {
    this.autoRotate = Boolean(enabled);
    if (!enabled) this.controls.autoRotate = false;
    this.lastInteraction = performance.now();
  }

  reset() {
    this.cameraFlight=null;
    this.controls.target.set(0, 0, 0);
    this.camera.position.set(0, 0.35, 4.8);
    this.camera.up.set(0, 1, 0);
    this.controls.update();
    this.lastInteraction = performance.now();
    this.callbacks.onReset?.();
  }

  flyTo(id, duration = 760) {
    const target = this.positions.get(id);
    if (!target) return false;
    const startPosition = this.camera.position.clone();
    const startTarget = this.controls.target.clone();
    const direction = startPosition.clone().sub(startTarget).normalize();
    const endTarget = target.clone();
    const endPosition = endTarget.clone().add(direction.multiplyScalar(
      clamp(startPosition.distanceTo(startTarget) * 0.72, 3.8, 5.2),
    ));
    const began = performance.now();
    const flight=Symbol();
    this.cameraFlight=flight;
    this.lastInteraction = began;
    const animateFlight = now => {
      if(this.cameraFlight!==flight)return;
      const progress = clamp((now - began) / duration, 0, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      this.controls.target.lerpVectors(startTarget, endTarget, eased);
      this.camera.position.lerpVectors(startPosition, endPosition, eased);
      this.controls.update();
      if (progress < 1) requestAnimationFrame(animateFlight);
    };
    requestAnimationFrame(animateFlight);
    return true;
  }

  async downloadPng() {
    const oldSize = this.renderer.getSize(new THREE.Vector2());
    const oldRatio = this.renderer.getPixelRatio();
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(1920, 1080, false);
    this.composer.setSize(1920, 1080);
    if (this.reducedEffects || this.softwareRenderer) this.renderer.render(this.scene, this.camera);
    else this.composer.render();
    await new Promise(resolve => requestAnimationFrame(resolve));
    const blob = await new Promise(resolve => this.canvas.toBlob(resolve, 'image/png'));
    this.renderer.setPixelRatio(oldRatio);
    this.renderer.setSize(oldSize.x, oldSize.y, false);
    this.composer.setSize(oldSize.x, oldSize.y);
    if (!blob) {
      this.setStatus('Không thể xuất PNG từ WebGL canvas.');
      return;
    }
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'logrca-dkg-3d-1920x1080.png';
    link.click();
    URL.revokeObjectURL(url);
  }

  pointerMove(event) {
    if (this.dragStart && Math.hypot(event.clientX - this.dragStart.x, event.clientY - this.dragStart.y) > 6) {
      this.dragMoved = true;
    }
    const rect = this.canvas.getBoundingClientRect();
    this.pointer.set(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObject(this.nodeMesh, false).find(item => {
      const node = this.nodes[item.instanceId];
      return node && this.visibleNodeIds.has(node.id)
        && (!this.focusedNodeIds || this.focusedNodeIds.has(node.id));
    });
    if (hit && hit.instanceId != null) {
      const node = this.nodes[hit.instanceId];
      this.canvas.style.cursor = 'pointer';
      this.showNodeTooltip(node, event);
      return;
    }
    const edge = this.findEdgeAt(event.clientX, event.clientY);
    if (edge) {
      this.canvas.style.cursor = 'pointer';
      this.showEdgeTooltip(edge, event);
    } else {
      this.canvas.style.cursor = 'grab';
      this.hideTooltip();
    }
  }

  findEdgeAt(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    let nearest = null;
    let distance = 9 * 9;
    const first = new THREE.Vector3();
    const second = new THREE.Vector3();
    for (const [id, path] of this.edgePaths) {
      if (!this.visibleEdgeIds.has(id)) continue;
      for (let i = 0; i < path.points.length - 1; i++) {
        first.copy(path.points[i]).project(this.camera);
        second.copy(path.points[i + 1]).project(this.camera);
        const ax = rect.left + (first.x + 1) * rect.width / 2;
        const ay = rect.top + (1 - first.y) * rect.height / 2;
        const bx = rect.left + (second.x + 1) * rect.width / 2;
        const by = rect.top + (1 - second.y) * rect.height / 2;
        const dx = bx - ax;
        const dy = by - ay;
        const t = clamp(((clientX - ax) * dx + (clientY - ay) * dy) / (dx * dx + dy * dy || 1), 0, 1);
        const current = (clientX - ax - t * dx) ** 2 + (clientY - ay - t * dy) ** 2;
        if (current < distance) {
          distance = current;
          nearest = path.edge;
        }
      }
    }
    return nearest;
  }

  showNodeTooltip(node, event) {
    const rows = [
      ['Kiểu', node.gnn0_type || node.type || 'không có dữ liệu'],
      ['Fault', node.fault_score ?? 'không có dữ liệu'],
      ['Root', this.rootScores[node.id] ?? node.root_score ?? 'không có dữ liệu'],
      ['Impact', this.impactScores[node.id] ?? node.impact_score ?? 'không có dữ liệu'],
    ];
    this.showTooltip(`<b>${safeHtml(node.name || node.id)}</b>${rows.map(([key, value]) => `<small>${key}: ${safeHtml(value)}</small>`).join('')}`, event);
  }

  showEdgeTooltip(edge, event) {
    const status = edge.status ?? edge.response?.['http.response.status_code'] ?? 'không có dữ liệu';
    const latency = edge.latency_ms ?? edge.duration_ms ?? edge.response?.duration_ms ?? 'không có dữ liệu';
    this.showTooltip(`<b>${safeHtml(edge.protocol || edge.kind || edge.rel || 'Quan hệ')}</b>${[
      ['Trạng thái', status],
      ['Độ trễ', latency],
      ['Nguồn', edge.provenance || 'không có dữ liệu'],
    ].map(([key, value]) => `<small>${key}: ${safeHtml(value)}</small>`).join('')}`, event);
  }

  showTooltip(content, event) {
    this.tooltip.innerHTML = content;
    this.tooltip.hidden = false;
    const rect = this.stage.getBoundingClientRect();
    this.tooltip.style.left = `${clamp(event.clientX - rect.left + 12, 8, rect.width - 210)}px`;
    this.tooltip.style.top = `${clamp(event.clientY - rect.top + 10, 48, rect.height - 100)}px`;
  }

  hideTooltip() {
    this.tooltip.hidden = true;
  }

  click(event) {
    if (event.detail > 1) return;
    if (this.dragMoved) {
      this.dragStart = null;
      this.dragMoved = false;
      return;
    }
    this.dragStart = null;
    this.pointerMove(event);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObject(this.nodeMesh, false).find(item => {
      const node = this.nodes[item.instanceId];
      return node && this.visibleNodeIds.has(node.id)
        && (!this.focusedNodeIds || this.focusedNodeIds.has(node.id));
    });
    if (hit && hit.instanceId != null) {
      const node = this.nodes[hit.instanceId];
      this.callbacks.onSelectNode?.(node.id);
      this.flyTo(node.id);
      return;
    }
    const edge = this.findEdgeAt(event.clientX, event.clientY);
    if (edge) {
      this.callbacks.onSelectEdge?.(edge);
      return;
    }
    this.callbacks.onClear?.();
  }

  doubleClick(event) {
    this.pointerMove(event);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObject(this.nodeMesh, false).find(item => {
      const node = this.nodes[item.instanceId];
      return node && this.visibleNodeIds.has(node.id)
        && (!this.focusedNodeIds || this.focusedNodeIds.has(node.id));
    });
    if (hit && hit.instanceId != null) this.callbacks.onFocusNode?.(this.nodes[hit.instanceId].id, 2);
  }

  keydown(event) {
    if (event.key === 'r' || event.key === 'R') this.reset();
    const offset = this.camera.position.clone().sub(this.controls.target);
    if (event.key === '+' || event.key === '=') {
      offset.multiplyScalar(0.9);
      this.camera.position.copy(this.controls.target).add(offset);
    }
    if (event.key === '-' || event.key === '_') {
      offset.multiplyScalar(1.1);
      this.camera.position.copy(this.controls.target).add(offset);
    }
    if (event.key.startsWith('Arrow')) {
      const spherical = new THREE.Spherical().setFromVector3(offset);
      spherical.theta += event.key === 'ArrowLeft' ? 0.12 : event.key === 'ArrowRight' ? -0.12 : 0;
      spherical.phi += event.key === 'ArrowUp' ? -0.12 : event.key === 'ArrowDown' ? 0.12 : 0;
      spherical.phi = clamp(spherical.phi, 0.12, Math.PI - 0.12);
      this.camera.position.copy(this.controls.target).add(new THREE.Vector3().setFromSpherical(spherical));
    }
    if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '=', '-', '_', 'r', 'R'].includes(event.key)) {
      event.preventDefault();
      this.controls.update();
    }
  }

  getCamera() {
    const position = this.camera.position;
    const target = this.controls.target;
    return {
      position: { x: position.x, y: position.y, z: position.z },
      target: { x: target.x, y: target.y, z: target.z },
      distance: position.distanceTo(target),
      zoom: this.camera.zoom,
    };
  }

  getNodeScreenPosition(id) {
    const point = this.positions.get(id);
    if (!point) return null;
    const projected = point.clone().project(this.camera);
    const rect = this.canvas.getBoundingClientRect();
    return { x: rect.left + (projected.x + 1) * rect.width / 2,
      y: rect.top + (1 - projected.y) * rect.height / 2 };
  }

  dispose() {
    this.setActive(false);
    this.resizeObserver.disconnect();
    window.removeEventListener('resize', this.resize);
    this.controls.dispose();
    this.composer.dispose();
    this.renderer.dispose();
  }
}

function edgeFault(edge) {
  const status = Number(edge.status ?? edge.response?.['http.response.status_code']);
  return Boolean(edge.error || edge.is_fault || edge.fault || status >= 400);
}
