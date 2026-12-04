// The 3D viewport (three.js). Renders only when something changes, so it costs nothing while idle and
// leaves the GPU to the engine.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

export type Mode = "textured" | "clay" | "quads" | "uv";

interface Loaded {
  root: THREE.Object3D;
  meshes: THREE.Mesh[];
  originals: Map<THREE.Mesh, THREE.Material | THREE.Material[]>;
  wire?: THREE.LineSegments;
}

function checkerTexture(): THREE.CanvasTexture {
  const n = 16, px = 1024, c = document.createElement("canvas");
  c.width = c.height = px;
  const g = c.getContext("2d")!;
  const cell = px / n;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      // Hue runs along U and lightness along V, so a flipped or rotated island shows at a glance.
      const hue = (i / n) * 300;
      const light = (i + j) % 2 ? 78 : 40 + (j / n) * 10;
      g.fillStyle = `hsl(${hue}, ${(i + j) % 2 ? 25 : 45}%, ${light}%)`;
      g.fillRect(i * cell, (n - 1 - j) * cell, cell, cell);
    }
  }
  g.fillStyle = "rgba(0,0,0,0.55)";
  g.font = `600 ${cell * 0.38}px sans-serif`;
  g.textAlign = "center";
  g.textBaseline = "middle";
  for (let i = 0; i < n; i += 2) {
    for (let j = 0; j < n; j += 2) g.fillText(`${String.fromCharCode(65 + i / 2)}${j / 2 + 1}`, (i + 0.5) * cell, (n - 1 - j + 0.5) * cell);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  t.flipY = false; // glTF UV convention, as the loader's textures
  return t;
}

export class ViewerCore {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(35, 1, 0.001, 1000);
  readonly controls: OrbitControls;
  private loader = new GLTFLoader();
  private cache = new Map<string, Promise<Loaded>>();
  private model: Loaded | null = null;
  private collision: Loaded | null = null;
  private quadLines: THREE.LineSegments | null = null;
  private grid: THREE.Object3D | null = null;
  private mode: Mode = "textured";
  private showWire = false;
  private clay = new THREE.MeshStandardMaterial({ color: 0x8f949f, roughness: 0.7, metalness: 0 });
  private checker = new THREE.MeshStandardMaterial({ roughness: 0.85, metalness: 0 });
  private lineMat = new THREE.LineBasicMaterial({ color: 0x20253a, transparent: true, opacity: 0.85 });
  private frame = 0;
  private ro: ResizeObserver;
  bbox = new THREE.Box3();

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.appendChild(this.renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();
    const key = new THREE.DirectionalLight(0xffffff, 1.2);
    key.position.set(2, 3, 2.5);
    this.scene.add(key);

    this.checker.map = checkerTexture();
    for (const m of [this.clay, this.checker]) {
      m.polygonOffset = true;
      m.polygonOffsetFactor = 1;
      m.polygonOffsetUnits = 1;
    }

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.addEventListener("change", () => this.render());
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(host);
    this.resize();
  }

  private load(url: string): Promise<Loaded> {
    let p = this.cache.get(url);
    if (!p) {
      p = this.loader.loadAsync(url).then((g) => {
        const meshes: THREE.Mesh[] = [];
        const originals = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
        g.scene.traverse((o) => {
          const m = o as THREE.Mesh;
          if (m.isMesh) {
            meshes.push(m);
            originals.set(m, m.material);
          }
        });
        return { root: g.scene, meshes, originals };
      });
      this.cache.set(url, p);
    }
    return p;
  }

  /** Show the model at `url`. Returns its triangle count. */
  async show(url: string, fit: boolean): Promise<number> {
    const l = await this.load(url);
    if (this.model) this.scene.remove(this.model.root);
    this.model = l;
    this.scene.add(l.root);
    this.bbox.setFromObject(l.root);
    if (fit) this.fit();
    this.applyMode();
    return l.meshes.reduce((a, m) => a + (m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count) / 3, 0);
  }

  async setCollision(url: string | null) {
    if (this.collision) this.scene.remove(this.collision.root);
    this.collision = null;
    if (url) {
      const l = await this.load(url);
      for (const m of l.meshes) {
        m.material = new THREE.MeshBasicMaterial({ color: 0x4fd18b, transparent: true, opacity: 0.22, depthWrite: false });
        if (!m.children.length) {
          const e = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry, 1),
            new THREE.LineBasicMaterial({ color: 0x4fd18b, transparent: true, opacity: 0.9 }));
          m.add(e);
        }
      }
      this.collision = l;
      this.scene.add(l.root);
    }
    this.render();
  }

  /** The quad edges of LOD0, drawn over the clay in "quads" mode. */
  setQuads(positions: number[], edges: number[]) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    g.setIndex(edges);
    this.quadLines = new THREE.LineSegments(g, this.lineMat);
    this.applyMode();
  }

  setMode(mode: Mode, triangleWire: boolean) {
    this.mode = mode;
    this.showWire = triangleWire;
    this.applyMode();
  }

  private applyMode() {
    const l = this.model;
    if (!l) return;
    for (const m of l.meshes) {
      const orig = l.originals.get(m)! as THREE.MeshStandardMaterial;
      if (this.mode === "textured") m.material = orig;
      else if (this.mode === "uv") m.material = this.checker;
      else {
        this.clay.normalMap = this.mode === "clay" ? orig.normalMap ?? null : null;
        this.clay.needsUpdate = true;
        m.material = this.clay;
      }
    }
    if (this.quadLines) this.scene.remove(this.quadLines);
    if (l.wire) {
      l.root.remove(l.wire);
      l.wire = undefined;
    }
    if (this.mode === "quads") {
      if (!this.showWire && this.quadLines) this.scene.add(this.quadLines);
      else {
        const geos = l.meshes.map((m) => m.geometry);
        if (geos.length) {
          l.wire = new THREE.LineSegments(new THREE.WireframeGeometry(geos[0]), this.lineMat);
          l.meshes[0].parent?.add(l.wire);
          l.wire.position.copy(l.meshes[0].position);
          l.wire.quaternion.copy(l.meshes[0].quaternion);
          l.wire.scale.copy(l.meshes[0].scale);
        }
      }
    }
    this.render();
  }

  setGrid(on: boolean) {
    if (this.grid) this.scene.remove(this.grid);
    this.grid = null;
    if (on && !this.bbox.isEmpty()) {
      // 10 cm cells (1 cm under 20 cm, 1 m over 5 m), so the grid reads as a ruler.
      const size = this.bbox.getSize(new THREE.Vector3());
      const span = Math.max(size.x, size.z, size.y);
      const cell = span < 0.2 ? 0.01 : span > 5 ? 1 : 0.1;
      const n = Math.max(4, Math.ceil((span * 2.4) / cell / 2) * 2);
      const grid = new THREE.GridHelper(n * cell, n, 0x3a4256, 0x262b36);
      (grid.material as THREE.Material).transparent = true;
      (grid.material as THREE.Material).opacity = 0.8;
      grid.position.y = this.bbox.min.y;
      this.grid = grid;
      this.scene.add(grid);
    }
    this.render();
  }

  gridCell(): number {
    const size = this.bbox.getSize(new THREE.Vector3());
    const span = Math.max(size.x, size.z, size.y);
    return span < 0.2 ? 0.01 : span > 5 ? 1 : 0.1;
  }

  fit() {
    const c = this.bbox.getCenter(new THREE.Vector3());
    const r = this.bbox.getBoundingSphere(new THREE.Sphere()).radius || 1;
    const d = r / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2)) * 1.08;
    const dir = new THREE.Vector3(0.75, 0.42, 1).normalize();
    this.camera.position.copy(c).addScaledVector(dir, d);
    this.camera.near = d / 100;
    this.camera.far = d * 100;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(c);
    this.controls.update();
    this.render();
  }

  private resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.render();
  }

  render() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.renderer.render(this.scene, this.camera);
    });
  }

  dispose() {
    this.ro.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
