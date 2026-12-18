import * as THREE from 'three'
import { toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js'
import type { PlateMesh, ShapeMesh } from '../api'
import { SectionTool, type CapStyle } from './section'

export type ViewName = 'iso' | 'front' | 'top' | 'right'

export interface FacePick {
  part: string
  faceId: number
  /** Set in edge-picking mode: the B-rep edge under the cursor (faceId is then -1). */
  edgeId?: number
  /** Where the ray hit the part, world mm. */
  point?: [number, number, number]
  /** Outward world-space surface normal at `point` (facing toward camera). */
  normal?: [number, number, number]
}

export type PickMode = 'face' | 'edge'

export interface PartStyle {
  color: number
  opacity?: number
  pickable?: boolean
  cap: Omit<CapStyle, 'angle'>
}

export interface SceneBounds {
  center: THREE.Vector3
  radius: number
}

interface PartEntry {
  data: ShapeMesh
  group: THREE.Group
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>
  edges: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>
  base: THREE.Color
  faceColors: Map<number, THREE.Color>
  faceRanges: Map<number, [start: number, count: number]>
  faceOfVertex: Uint32Array
  edgeOfSegment: Uint32Array
}

const HOVER = new THREE.Color(0xffc266)
const SELECT = new THREE.Color(0xff9a1f)
const HIGHLIGHT = new THREE.Color(0xf2b25c)
const FOV = 35
const VIEWS: Record<ViewName, [theta: number, phi: number]> = {
  iso: [-Math.PI / 4 - 0.25, 1.08],
  front: [-Math.PI / 2, Math.PI / 2],
  top: [-Math.PI / 2, 0.001],
  right: [0, Math.PI / 2],
}

/** Three.js viewport: left-drag orbits, right- or middle-drag pans, the wheel zooms toward the cursor. Per-B-rep-face
 *  and edge picking, and a section tool. Scene units are mm, Z up (the print bed is Z = 0). */
export class Viewer {
  onSelect?: (pick: FacePick | null) => void
  /** Called in Character Paint Mode when the user clicks on a mesh surface (`smart_fill` / `bucket` / `pick`). */
  onPaintPoint?: (pick: FacePick, altPick?: boolean) => Promise<void> | void
  /** Called when the user finishes a continuous 3D drag stroke in `brush` or `height_range` mode (single atomic Undo step). */
  onPaintStroke?: (points: [number, number, number][]) => Promise<void> | void
  /** Optional Shift+Wheel callback in Paint Mode to adjust active brush size / crease angle / height band. */
  onPaintWheel?: (deltaY: number) => void
  /** Called while the section handle is dragged, with the plane's movement along its normal in mm. */
  onSectionDrag?: (deltaMm: number) => void
  /** What a click picks: B-rep faces (default) or edges (for blends). */
  pickMode: PickMode = 'face'
  /** When true, left-click / brush-drag on a sculpt paints filament colors instead of regular selection. */
  paintMode = false
  paintTool: 'smart_fill' | 'brush' | 'height_range' | 'bucket' | 'pick' = 'smart_fill'
  paintRadiusMm = 4.0
  paintBandMm = 5.0
  paintColorHex = '#f5f7fa'

  private el: HTMLElement
  private renderer: THREE.WebGLRenderer
  private scene = new THREE.Scene()
  private persp = new THREE.PerspectiveCamera(FOV, 1, 0.1, 1e5)
  private ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, -1e5, 1e5)
  private cam: THREE.Camera = this.persp
  private orbit = { target: new THREE.Vector3(), r: 400, theta: VIEWS.iso[0], phi: VIEWS.iso[1] }
  private parts = new Map<string, PartEntry>()
  private refs = new Map<string, THREE.Group>() // references: see-through, never picked
  private plateMode = false // the Plates tab: the assembly is hidden and one print plate is shown instead
  private plateGroup: THREE.Group | null = null
  private shownBefore = new Map<string, boolean>() // part / reference visibility to restore when leaving plate mode
  private hover: FacePick | null = null
  private selected: FacePick | null = null
  private highlight: { part: string; faces: Set<number> } | null = null
  private raycaster = new THREE.Raycaster()
  private triScene = new THREE.Scene()
  private triCam = new THREE.PerspectiveCamera(35, 1, 0.1, 20)
  private section: SectionTool
  private sectionOn = false
  private edgeHoverGroup = new THREE.Group()
  private edgeMarkGroup = new THREE.Group()
  private paintCursorGroup = new THREE.Group()
  private paintTrailGroup = new THREE.Group()
  private paintRingOuter!: THREE.LineLoop<THREE.BufferGeometry, THREE.LineBasicMaterial>
  private paintRingInner!: THREE.LineLoop<THREE.BufferGeometry, THREE.LineBasicMaterial>
  private paintDot!: THREE.Mesh<THREE.CircleGeometry, THREE.MeshBasicMaterial>
  private abort = new AbortController()
  private frame = 0
  private resizeObs: ResizeObserver

  constructor(el: HTMLElement) {
    this.el = el
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, stencil: true })
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    this.renderer.setPixelRatio(dpr)
    this.renderer.setClearColor(0x000000, 0)
    this.renderer.localClippingEnabled = true
    el.prepend(this.renderer.domElement)
    for (const c of [this.persp, this.ortho, this.triCam]) c.up.set(0, 0, 1)

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x3c4855, 2.2))
    const key = new THREE.DirectionalLight(0xffffff, 2.4)
    key.position.set(5, -7, 9)
    const fill = new THREE.DirectionalLight(0xffffff, 0.9)
    fill.position.set(-6, 5, 3)
    this.scene.add(key, fill)

    this.section = new SectionTool(dpr)
    this.initPaintCursor()
    this.scene.add(
      this.section.caps,
      this.section.gizmo,
      this.edgeHoverGroup,
      this.edgeMarkGroup,
      this.paintTrailGroup,
      this.paintCursorGroup,
    )

    const axes: [THREE.Vector3, number][] = [
      [new THREE.Vector3(1, 0, 0), 0xd94a3a],
      [new THREE.Vector3(0, 1, 0), 0x3aa856],
      [new THREE.Vector3(0, 0, 1), 0x3a7bd9],
    ]
    for (const [d, c] of axes) this.triScene.add(new THREE.ArrowHelper(d, new THREE.Vector3(), 1, c, 0.32, 0.16))

    this.resizeObs = new ResizeObserver(() => this.resize())
    this.resizeObs.observe(el)
    this.bindInput()
    this.resize()
    this.loop()
  }

  dispose() {
    cancelAnimationFrame(this.frame)
    this.abort.abort()
    this.resizeObs.disconnect()
    clearGroup(this.paintTrailGroup)
    clearGroup(this.paintCursorGroup)
    for (const name of [...this.parts.keys()]) this.removePart(name)
    for (const id of [...this.refs.keys()]) this.removeReference(id)
    this.renderer.dispose()
    this.renderer.domElement.remove()
  }

  private initPaintCursor() {
    const segs = 48
    const ptsOuter: THREE.Vector3[] = []
    const ptsInner: THREE.Vector3[] = []
    for (let i = 0; i < segs; i++) {
      const a = (i / segs) * Math.PI * 2
      const cs = Math.cos(a)
      const sn = Math.sin(a)
      ptsOuter.push(new THREE.Vector3(cs * 1.04, sn * 1.04, 0))
      ptsInner.push(new THREE.Vector3(cs, sn, 0))
    }
    this.paintRingOuter = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(ptsOuter),
      new THREE.LineBasicMaterial({ color: 0x0b0e14, depthTest: false, transparent: true, opacity: 0.85 }),
    )
    this.paintRingInner = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(ptsInner),
      new THREE.LineBasicMaterial({ color: 0xf5f7fa, depthTest: false, transparent: true, opacity: 0.98 }),
    )
    this.paintDot = new THREE.Mesh(
      new THREE.CircleGeometry(1, 16),
      new THREE.MeshBasicMaterial({ color: 0xf5f7fa, depthTest: false, transparent: true, opacity: 0.9, side: THREE.DoubleSide }),
    )
    this.paintRingOuter.renderOrder = 10
    this.paintRingInner.renderOrder = 11
    this.paintDot.renderOrder = 11
    this.paintRingOuter.raycast = NO_RAYCAST
    this.paintRingInner.raycast = NO_RAYCAST
    this.paintDot.raycast = NO_RAYCAST
    this.paintCursorGroup.add(this.paintRingOuter, this.paintRingInner, this.paintDot)
    this.paintCursorGroup.visible = false
  }

  /** Sync 3D paint cursor ring size, active filament color, and visibility. */
  syncPaintCursor() {
    if (!this.paintMode) {
      this.paintCursorGroup.visible = false
      clearGroup(this.paintTrailGroup)
      return
    }
    const col = /^#[0-9a-f]{6}$/i.test(this.paintColorHex) ? new THREE.Color(this.paintColorHex) : new THREE.Color(0xf5f7fa)
    this.paintRingInner.material.color.copy(col)
    this.paintDot.material.color.copy(col)
    const r =
      this.paintTool === 'brush'
        ? Math.max(0.5, this.paintRadiusMm)
        : this.paintTool === 'height_range'
          ? Math.max(0.8, this.paintBandMm * 0.5)
          : 1.35
    this.paintRingOuter.scale.setScalar(r)
    this.paintRingInner.scale.setScalar(r)
    const dotR = Math.min(0.42, r * 0.24)
    this.paintDot.scale.setScalar(dotR)
  }

  private updatePaintCursor(pick: FacePick | null) {
    if (!this.paintMode || !pick?.point) {
      this.paintCursorGroup.visible = false
      return
    }
    this.syncPaintCursor()
    const nArr = pick.normal ?? [0, 0, 1]
    const n = new THREE.Vector3(nArr[0], nArr[1], nArr[2]).normalize()
    if (n.lengthSq() < 0.25) n.set(0, 0, 1)
    this.paintCursorGroup.position.set(
      pick.point[0] + n.x * 0.12,
      pick.point[1] + n.y * 0.12,
      pick.point[2] + n.z * 0.12,
    )
    this.paintCursorGroup.quaternion.setFromUnitVectors(Z_UP, n)
    this.paintCursorGroup.visible = true
  }

  private stampPaintPreview(pick: FacePick) {
    if (!pick.point) return
    const r = Math.max(0.5, this.paintRadiusMm)
    const col = /^#[0-9a-f]{6}$/i.test(this.paintColorHex) ? new THREE.Color(this.paintColorHex) : new THREE.Color(0xf5f7fa)
    const nArr = pick.normal ?? [0, 0, 1]
    const n = new THREE.Vector3(nArr[0], nArr[1], nArr[2]).normalize()
    if (n.lengthSq() < 0.25) n.set(0, 0, 1)
    const dab = new THREE.Mesh(
      new THREE.CircleGeometry(r * 0.92, 24),
      new THREE.MeshBasicMaterial({
        color: col,
        transparent: true,
        opacity: 0.72,
        depthTest: false,
        side: THREE.DoubleSide,
      }),
    )
    dab.position.set(
      pick.point[0] + n.x * 0.08,
      pick.point[1] + n.y * 0.08,
      pick.point[2] + n.z * 0.08,
    )
    dab.quaternion.setFromUnitVectors(Z_UP, n)
    dab.renderOrder = 9
    dab.raycast = NO_RAYCAST
    this.paintTrailGroup.add(dab)
  }

  // ---------- parts ----------

  addPart(data: ShapeMesh, style: PartStyle) {
    this.removePart(data.name)
    const positions: number[] = []
    const normals: number[] = []
    const indices: number[] = []
    const faceIds: number[] = []
    const faceRanges = new Map<number, [number, number]>()
    const faceColors = new Map<number, THREE.Color>()
    const base = new THREE.Color(style.color)
    let hasAllNormals = data.faces.length > 0
    for (const f of data.faces) {
      const start = positions.length / 3
      for (const v of f.positions) positions.push(v) // no spread: topology surfaces have ~10⁵ values
      if (f.normals && f.normals.length === f.positions.length) {
        for (const n of f.normals) normals.push(n)
      } else {
        hasAllNormals = false
      }
      for (const i of f.indices) indices.push(i + start)
      const count = f.positions.length / 3
      for (let i = 0; i < count; i++) faceIds.push(f.id)
      faceRanges.set(f.id, [start, count])
      if (f.color && /^#[0-9a-f]{6}$/i.test(f.color)) {
        faceColors.set(f.id, new THREE.Color(f.color))
      }
    }
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
    geo.setIndex(indices)
    if (hasAllNormals && normals.length === positions.length) {
      geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3))
    } else {
      geo.computeVertexNormals()
    }
    const colors = new Float32Array(positions.length)
    for (const f of data.faces) {
      const range = faceRanges.get(f.id)
      if (!range) continue
      const c = faceColors.get(f.id) ?? base
      const [start, count] = range
      for (let i = start; i < start + count; i++) c.toArray(colors, i * 3)
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3))

    const opacity = style.opacity ?? 1
    const isSculptMesh = data.faces.length > 0 && data.faces.every((f) => f.type === 'mesh')
    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      metalness: isSculptMesh ? 0.05 : 0.2,
      roughness: isSculptMesh ? 0.42 : 0.55,
      transparent: opacity < 1,
      opacity,
      depthWrite: opacity >= 1,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    })
    const mesh = new THREE.Mesh(geo, mat)
    if (style.pickable === false) mesh.raycast = NO_RAYCAST

    const seg: number[] = []
    const edgeOfSegment: number[] = []
    for (const e of data.edges) {
      const p = e.points
      for (let i = 0; i + 5 < p.length; i += 3) {
        seg.push(p[i], p[i + 1], p[i + 2], p[i + 3], p[i + 4], p[i + 5])
        edgeOfSegment.push(e.id)
      }
    }
    const edgeGeo = new THREE.BufferGeometry()
    edgeGeo.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3))
    const edges = new THREE.LineSegments(edgeGeo, new THREE.LineBasicMaterial({ color: 0x2a3138, transparent: true, opacity: opacity < 1 ? 0.35 : 0.8 }))
    edges.raycast = () => {}

    const group = new THREE.Group()
    group.add(mesh, edges)
    group.userData.part = data.name
    this.scene.add(group)
    const entry: PartEntry = { data, group, mesh, edges, base, faceColors, faceRanges, faceOfVertex: Uint32Array.from(faceIds),
      edgeOfSegment: Uint32Array.from(edgeOfSegment) }
    this.parts.set(data.name, entry)
    if (this.plateMode) { group.visible = false; this.shownBefore.set(`part:${data.name}`, true) }
    this.applyClipping(entry)
    if (this.highlight?.part === data.name) for (const f of this.highlight.faces) this.paint({ part: data.name, faceId: f })

    const angle = this.parts.size % 2 ? 45 : 135
    this.section.addPart(data.name, geo, { ...style.cap, angle })
  }

  // ---------- references ----------

  /** A reference file's meshes, shown see-through in its colour with its creases outlined; never picked. */
  setReference(id: string, parts: { positions: Float32Array; indices: Uint32Array }[], color: string, visible: boolean) {
    this.removeReference(id)
    const group = new THREE.Group()
    const c = new THREE.Color(color)
    let tris = 0
    for (const p of parts) {
      const geo = new THREE.BufferGeometry()
      geo.setAttribute('position', new THREE.BufferAttribute(p.positions, 3))
      geo.setIndex(new THREE.BufferAttribute(p.indices, 1))
      geo.computeVertexNormals()
      const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
        color: c, metalness: 0.1, roughness: 0.6, transparent: true, opacity: 0.38, depthWrite: false, side: THREE.DoubleSide,
      }))
      mesh.raycast = NO_RAYCAST
      mesh.renderOrder = 2
      group.add(mesh)
      tris += p.indices.length / 3
      if (tris <= 400_000) { // creases: cheap enough below this, and they show the shape through the tint
        const lines = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 30),
          new THREE.LineBasicMaterial({ color: c.clone().multiplyScalar(0.55), transparent: true, opacity: 0.7 }))
        lines.raycast = () => {}
        lines.renderOrder = 3
        group.add(lines)
      }
    }
    group.visible = visible && !this.plateMode
    if (this.plateMode) this.shownBefore.set(`ref:${id}`, visible)
    group.userData.reference = id
    this.scene.add(group)
    this.refs.set(id, group)
  }

  setReferenceVisible(id: string, visible: boolean) {
    const g = this.refs.get(id)
    if (!g) return
    if (this.plateMode) this.shownBefore.set(`ref:${id}`, visible)
    else g.visible = visible
  }

  referenceIds(): string[] {
    return [...this.refs.keys()]
  }

  removeReference(id: string) {
    const g = this.refs.get(id)
    if (!g) return
    this.scene.remove(g)
    g.traverse((o) => {
      const m = o as THREE.Mesh
      if (m.geometry) m.geometry.dispose()
      const mat = m.material as THREE.Material | undefined
      mat?.dispose()
    })
    this.refs.delete(id)
  }

  // ---------- print plates ----------

  /** Plate mode hides the assembly (and references) so a print plate can be shown; leaving it restores them. */
  setPlateMode(on: boolean) {
    if (on === this.plateMode) return
    this.plateMode = on
    if (on) {
      this.shownBefore.clear()
      for (const [name, p] of this.parts) { this.shownBefore.set(`part:${name}`, p.group.visible); this.setVisible(name, false) }
      for (const [id, g] of this.refs) { this.shownBefore.set(`ref:${id}`, g.visible); g.visible = false }
    } else {
      this.setPlate(null)
      for (const [name] of this.parts) this.setVisible(name, this.shownBefore.get(`part:${name}`) ?? true)
      for (const [id, g] of this.refs) g.visible = this.shownBefore.get(`ref:${id}`) ?? g.visible
      this.shownBefore.clear()
    }
  }

  /** One print plate: the bed (see-through, with a 32 mm grid), the purge tower's spot and the plate's parts in their colours;
   *  nothing on it is picked. */
  setPlate(plate: PlateMesh | null) {
    if (this.plateGroup) {
      this.scene.remove(this.plateGroup)
      this.plateGroup.traverse((o) => {
        const m = o as THREE.Mesh
        m.geometry?.dispose()
        ;(m.material as THREE.Material | undefined)?.dispose()
      })
      this.plateGroup = null
    }
    if (!plate) return
    const group = new THREE.Group()
    const [w, d] = plate.bed
    // See-through, so orbiting underneath shows the faces that print on the bed (a lid's top, an inlay). Its top sits
    // just below Z = 0 so it never fights with those faces.
    const bed = new THREE.Mesh(new THREE.BoxGeometry(w, d, 1), new THREE.MeshStandardMaterial({ color: 0x5b6470,
      roughness: 0.9, transparent: true, opacity: 0.35, depthWrite: false, side: THREE.DoubleSide }))
    bed.position.set(w / 2, d / 2, -0.55)
    const grid: number[] = []
    for (let x = 32; x < w; x += 32) grid.push(x, 0, 0.02, x, d, 0.02)
    for (let y = 32; y < d; y += 32) grid.push(0, y, 0.02, w, y, 0.02)
    const gridGeo = new THREE.BufferGeometry()
    gridGeo.setAttribute('position', new THREE.Float32BufferAttribute(grid, 3))
    group.add(bed, new THREE.LineSegments(gridGeo, new THREE.LineBasicMaterial({ color: 0x6c7682 })))
    if (plate.tower) {
      const [tx, ty] = plate.tower
      const t = plate.tower_size
      const ring = new THREE.BufferGeometry()
      ring.setAttribute('position', new THREE.Float32BufferAttribute([tx, ty, 0.05, tx + t, ty, 0.05, tx + t, ty + t, 0.05, tx, ty + t, 0.05], 3))
      const outline = new THREE.LineLoop(ring, new THREE.LineDashedMaterial({ color: 0xe0a030, dashSize: 3, gapSize: 2 }))
      outline.computeLineDistances()
      group.add(outline)
    }
    for (const o of plate.objects) {
      for (const p of o.parts) {
        const raw = new THREE.BufferGeometry()
        raw.setAttribute('position', new THREE.BufferAttribute(p.positions, 3))
        raw.setIndex(new THREE.BufferAttribute(p.indices, 1))
        const edges = new THREE.EdgesGeometry(raw, 30)
        const geo = toCreasedNormals(raw, Math.PI / 6)
        raw.dispose()
        const c = new THREE.Color(p.color ?? '#c8c2b4')
        const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: c, metalness: 0.2, roughness: 0.55,
          polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }))
        mesh.raycast = NO_RAYCAST
        const lines = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0x2a3138, transparent: true, opacity: 0.8 }))
        lines.raycast = () => {}
        group.add(mesh, lines)
      }
    }
    for (const o of group.children) o.raycast = () => {}
    this.scene.add(group)
    this.plateGroup = group
  }

  partNames(): string[] {
    return [...this.parts.keys()]
  }

  removePart(name: string) {
    const p = this.parts.get(name)
    if (!p) return
    this.section.removePart(name)
    this.scene.remove(p.group)
    p.mesh.geometry.dispose()
    p.mesh.material.dispose()
    p.edges.geometry.dispose()
    p.edges.material.dispose()
    this.parts.delete(name)
    if (this.selected?.part === name) this.select(null)
    if (this.hover?.part === name) this.hover = null
  }

  setVisible(name: string, visible: boolean) {
    const p = this.parts.get(name)
    if (!p) return
    p.group.visible = visible
    this.section.setPartVisible(name, visible)
  }

  bounds(): SceneBounds {
    const box = new THREE.Box3()
    for (const p of this.parts.values()) if (p.group.visible) box.expandByObject(p.group)
    for (const g of this.refs.values()) if (g.visible) box.expandByObject(g)
    if (this.plateGroup) box.expandByObject(this.plateGroup)
    if (box.isEmpty()) return { center: new THREE.Vector3(), radius: 100 }
    const s = box.getBoundingSphere(new THREE.Sphere())
    return { center: s.center, radius: s.radius }
  }

  /** Unit vector the camera is looking along. */
  viewDir() {
    return this.orbit.target.clone().sub(this.persp.position).normalize()
  }

  // ---------- overlays ----------

  /** Edges picked for a blend (polylines, world mm), drawn over the part; the active list is orange. Null clears. */
  setEdgeMarks(lines: number[][][] | null) {
    clearGroup(this.edgeMarkGroup)
    for (const pts of lines ?? []) {
      if (pts.length < 2) continue
      const geo = new THREE.BufferGeometry().setFromPoints(pts.map((q) => new THREE.Vector3(q[0], q[1], q[2])))
      const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: 0xff9a1f, depthTest: false, transparent: true, linewidth: 2 }))
      line.renderOrder = 7
      this.edgeMarkGroup.add(line)
      const ends = new THREE.BufferGeometry().setFromPoints([pts[0], pts[pts.length - 1]].map((q) => new THREE.Vector3(q[0], q[1], q[2])))
      const dots = new THREE.Points(ends, new THREE.PointsMaterial({ color: 0xff9a1f, size: Math.max(this.bounds().radius * 0.016, 0.5), depthTest: false, transparent: true }))
      dots.renderOrder = 7
      this.edgeMarkGroup.add(dots)
    }
  }

  // ---------- section ----------

  setSection(on: boolean) {
    this.sectionOn = on
    this.section.setEnabled(on)
    for (const p of this.parts.values()) this.applyClipping(p)
  }

  setSectionPlane(normal: THREE.Vector3, point: THREE.Vector3) {
    const b = this.bounds()
    this.section.setPlane(normal, point, b.center, b.radius)
  }

  setSectionPlaneVisible(show: boolean) {
    this.section.setShowPlane(show)
  }

  private applyClipping(p: PartEntry) {
    const planes = this.sectionOn ? [this.section.plane] : null
    for (const m of [p.mesh.material, p.edges.material]) {
      m.clippingPlanes = planes
      m.needsUpdate = true
    }
  }

  // ---------- selection ----------

  select(pick: FacePick | null) {
    const prev = this.selected
    this.selected = pick
    if (prev) this.paint(prev)
    if (pick) this.paint(pick)
    this.onSelect?.(pick)
  }

  /** Drop the selection and hover without telling onSelect (after a pick that was not a selection). */
  clearPick() {
    const prev = this.selected
    this.selected = null
    if (prev) this.paint(prev)
    this.setHover(null)
  }

  /** Tint a group of faces (e.g. every face a feature produced) without changing the selection. */
  setHighlight(part: string | null, faceIds: number[] = []) {
    const prev = this.highlight
    this.highlight = part ? { part, faces: new Set(faceIds) } : null
    if (prev) for (const f of prev.faces) this.paint({ part: prev.part, faceId: f })
    if (this.highlight) for (const f of this.highlight.faces) this.paint({ part: this.highlight.part, faceId: f })
  }

  private setHover(pick: FacePick | null) {
    if (same(pick, this.hover)) return
    const prev = this.hover
    this.hover = pick
    if (prev) this.paint(prev)
    if (pick) this.paint(pick)
    clearGroup(this.edgeHoverGroup)
    const p = pick?.edgeId != null ? this.parts.get(pick.part) : undefined
    const poly = p?.data.edges.find((e) => e.id === pick!.edgeId)
    if (poly) {
      const line = new THREE.Line(new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(poly.points, 3)),
        new THREE.LineBasicMaterial({ color: 0xff9a1f, depthTest: false, transparent: true }))
      line.renderOrder = 8
      this.edgeHoverGroup.add(line)
    }
  }

  private paint(pick: FacePick) {
    const p = this.parts.get(pick.part)
    const range = p?.faceRanges.get(pick.faceId)
    if (!p || !range) return
    const lit = this.highlight?.part === pick.part && this.highlight.faces.has(pick.faceId)
    const isSculptMesh = p.data.faces.length > 0 && p.data.faces.every((f) => f.type === 'mesh')
    const faceBase = p.faceColors.get(pick.faceId) ?? p.base
    let color: THREE.Color
    if (isSculptMesh) {
      // Never flood a full organic character body bright orange on hover/select; keep true filament colors visible.
      if (this.paintMode) color = faceBase
      else if (same(pick, this.selected)) color = faceBase.clone().lerp(SELECT, 0.22)
      else if (same(pick, this.hover)) color = faceBase.clone().lerp(new THREE.Color(0xffffff), 0.08)
      else if (lit) color = faceBase.clone().lerp(HIGHLIGHT, 0.22)
      else color = faceBase
    } else {
      color = same(pick, this.selected) ? SELECT : same(pick, this.hover) ? HOVER : lit ? HIGHLIGHT : faceBase
    }
    const attr = p.mesh.geometry.getAttribute('color') as THREE.BufferAttribute
    const [start, count] = range
    for (let i = start; i < start + count; i++) attr.setXYZ(i, color.r, color.g, color.b)
    attr.needsUpdate = true
  }

  private setRay(clientX: number, clientY: number) {
    const r = this.renderer.domElement.getBoundingClientRect()
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1)
    this.raycaster.setFromCamera(ndc, this.cam)
  }

  private pickAt(clientX: number, clientY: number): FacePick | null {
    this.setRay(clientX, clientY)
    if (this.pickMode === 'edge') return this.pickEdge(clientX)
    const meshes = [...this.parts.values()].filter((p) => p.group.visible && p.mesh.raycast !== NO_RAYCAST).map((p) => p.mesh)
    for (const hit of this.raycaster.intersectObjects(meshes, false)) {
      if (this.sectionOn && this.section.plane.distanceToPoint(hit.point) < 0) continue
      const entry = [...this.parts.values()].find((p) => p.mesh === hit.object)
      if (entry && hit.face) {
        const wn = hit.face.normal.clone().transformDirection(hit.object.matrixWorld)
        if (wn.dot(this.raycaster.ray.direction) > 0) wn.negate()
        return {
          part: entry.data.name,
          faceId: entry.faceOfVertex[hit.face.a],
          point: [hit.point.x, hit.point.y, hit.point.z],
          normal: [wn.x, wn.y, wn.z],
        }
      }
    }
    return null
  }

  /** The B-rep edge nearest the cursor (within a few pixels), on a pickable part, not hidden behind it. */
  private pickEdge(_clientX: number): FacePick | null {
    const px = (2 * this.halfHeight()) / Math.max(1, this.el.clientHeight)
    this.raycaster.params.Line = { threshold: 5 * px }
    const meshes = [...this.parts.values()].filter((p) => p.group.visible && p.mesh.raycast !== NO_RAYCAST)
    const front = this.raycaster.intersectObjects(meshes.map((p) => p.mesh), false)[0]
    let best: { entry: PartEntry; hit: THREE.Intersection } | null = null
    for (const entry of meshes) {
      const hits: THREE.Intersection[] = []
      THREE.LineSegments.prototype.raycast.call(entry.edges, this.raycaster, hits)
      for (const h of hits) {
        if (front && h.distance > front.distance + 8 * px) continue // behind the surface
        if (this.sectionOn && this.section.plane.distanceToPoint(h.point) < 0) continue
        if (!best || (h.distanceToRay ?? 0) < (best.hit.distanceToRay ?? 0)) best = { entry, hit: h }
      }
    }
    if (!best || best.hit.index == null) return null
    const p = best.hit.point
    return { part: best.entry.data.name, faceId: -1, edgeId: best.entry.edgeOfSegment[best.hit.index >> 1], point: [p.x, p.y, p.z] }
  }

  private overHandle(clientX: number, clientY: number) {
    if (!this.sectionOn) return false
    this.setRay(clientX, clientY)
    return this.section.hitsHandle(this.raycaster)
  }

  /** Converts a mouse movement into plane travel along its normal, using the normal's on-screen direction. */
  private handleDrag(dx: number, dy: number) {
    const n = this.section.plane.normal
    const L = this.section.handleLength
    const a = this.section.gizmoCenter.clone().project(this.cam)
    const b = this.section.gizmoCenter.clone().addScaledVector(n, L).project(this.cam)
    const w = this.el.clientWidth
    const h = this.el.clientHeight
    const sx = ((b.x - a.x) * w) / 2
    const sy = (-(b.y - a.y) * h) / 2
    const len2 = sx * sx + sy * sy
    const delta = len2 > 400 ? ((dx * sx + dy * sy) / len2) * L : (-dy * 2 * this.halfHeight()) / h
    this.onSectionDrag?.(delta)
  }

  // ---------- camera ----------

  fit() {
    const b = this.bounds()
    this.orbit.target.copy(b.center)
    this.orbit.r = (b.radius / Math.sin(THREE.MathUtils.degToRad(FOV / 2))) * 1.1
    this.updateCam()
  }

  setView(v: ViewName) {
    ;[this.orbit.theta, this.orbit.phi] = VIEWS[v]
    this.updateCam()
  }

  /** Look straight at the section plane from its kept side's viewing direction. */
  viewNormalToSection() {
    const n = this.section.plane.normal
    this.orbit.phi = Math.acos(THREE.MathUtils.clamp(-n.z, -1, 1))
    this.orbit.phi = THREE.MathUtils.clamp(this.orbit.phi, 0.001, Math.PI - 0.001)
    this.orbit.theta = Math.atan2(-n.y, -n.x)
    this.orbit.target.copy(this.section.gizmoCenter)
    this.updateCam()
  }

  setOrtho(on: boolean) {
    this.cam = on ? this.ortho : this.persp
    this.updateCam()
  }

  private updateCam() {
    const o = this.orbit
    const s = Math.sin(o.phi)
    const off = new THREE.Vector3(o.r * s * Math.cos(o.theta), o.r * s * Math.sin(o.theta), o.r * Math.cos(o.phi))
    const w = this.el.clientWidth || 1
    const h = this.el.clientHeight || 1
    for (const c of [this.persp, this.ortho]) {
      c.position.copy(o.target).add(off)
      c.lookAt(o.target)
    }
    this.persp.aspect = w / h
    this.persp.near = o.r / 200
    this.persp.far = o.r * 50
    this.persp.updateProjectionMatrix()
    const fh = this.halfHeight()
    Object.assign(this.ortho, { left: (-fh * w) / h, right: (fh * w) / h, top: fh, bottom: -fh })
    this.ortho.updateProjectionMatrix()
  }

  private halfHeight() {
    return this.orbit.r * Math.tan(THREE.MathUtils.degToRad(FOV / 2))
  }

  private resize() {
    this.renderer.setSize(this.el.clientWidth, this.el.clientHeight, false)
    this.updateCam()
  }

  private rotate(dx: number, dy: number) {
    this.orbit.theta -= dx * 0.008
    this.orbit.phi = THREE.MathUtils.clamp(this.orbit.phi - dy * 0.008, 0.001, Math.PI - 0.001)
    this.updateCam()
  }

  private pan(dx: number, dy: number) {
    const wpp = (2 * this.halfHeight()) / (this.el.clientHeight || 1)
    const right = new THREE.Vector3().setFromMatrixColumn(this.persp.matrix, 0)
    const up = new THREE.Vector3().setFromMatrixColumn(this.persp.matrix, 1)
    this.orbit.target.addScaledVector(right, -dx * wpp).addScaledVector(up, dy * wpp)
    this.updateCam()
  }

  /** Zoom toward the point under the cursor: the target slides toward it as the camera closes in. */
  private zoomAt(factor: number, clientX: number, clientY: number) {
    const r = this.renderer.domElement.getBoundingClientRect()
    const before = this.orbit.r
    const next = THREE.MathUtils.clamp(before * factor, 1, 1e5)
    const wpp = (2 * this.halfHeight()) / (r.height || 1)
    const dx = (clientX - r.left - r.width / 2) * wpp
    const dy = (clientY - r.top - r.height / 2) * wpp
    const right = new THREE.Vector3().setFromMatrixColumn(this.persp.matrix, 0)
    const up = new THREE.Vector3().setFromMatrixColumn(this.persp.matrix, 1)
    const k = 1 - next / before
    this.orbit.target.addScaledVector(right, dx * k).addScaledVector(up, -dy * k)
    this.orbit.r = next
    this.updateCam()
  }

  // ---------- input ----------

  private bindInput() {
    const cv = this.renderer.domElement
    const opts = { signal: this.abort.signal }
    const btn = { L: false, M: false, R: false }
    const names = ['L', 'M', 'R'] as const
    let last: [number, number] | null = null
    let moved = 0
    let clickStart = false
    let draggingHandle = false
    let brushDragging = false
    let strokePoints: [number, number, number][] = []

    cv.addEventListener('contextmenu', (e) => e.preventDefault(), opts)
    cv.addEventListener('mousedown', (e) => {
      const b = names[e.button]
      if (!b) return
      e.preventDefault()
      btn[b] = true
      last = [e.clientX, e.clientY]
      if (b === 'L' && !btn.M) {
        draggingHandle = this.overHandle(e.clientX, e.clientY)
        moved = 0
        if (
          this.paintMode &&
          (this.paintTool === 'brush' || this.paintTool === 'height_range') &&
          !draggingHandle &&
          !e.altKey &&
          !e.metaKey &&
          !e.ctrlKey
        ) {
          const hit = this.pickAt(e.clientX, e.clientY)
          if (hit?.point) {
            brushDragging = true
            clickStart = false
            strokePoints = [hit.point]
            clearGroup(this.paintTrailGroup)
            this.stampPaintPreview(hit)
            this.updatePaintCursor(hit)
            return
          }
        }
        clickStart = !draggingHandle
      }
    }, opts)
    window.addEventListener('mouseup', (e) => {
      const b = names[e.button]
      if (!b) return
      if (b === 'L' && brushDragging) {
        brushDragging = false
        const pts = strokePoints
        strokePoints = []
        if (pts.length > 0) {
          const done = this.onPaintStroke
            ? this.onPaintStroke(pts)
            : this.onPaintPoint?.({ part: '', faceId: 0, point: pts[0] })
          Promise.resolve(done).finally(() => clearGroup(this.paintTrailGroup))
        } else {
          clearGroup(this.paintTrailGroup)
        }
      } else if (b === 'L' && clickStart && !btn.M && moved < 4 && e.target === cv) {
        const hit = this.pickAt(e.clientX, e.clientY)
        if (this.paintMode && hit?.point) this.onPaintPoint?.(hit, e.altKey)
        else this.select(hit)
      }
      btn[b] = false
      if (b === 'L') {
        clickStart = false
        draggingHandle = false
      }
      if (!btn.L && !btn.M && !btn.R) last = null
    }, opts)
    window.addEventListener('mousemove', (e) => {
      if (!last) {
        if (e.target !== cv) return
        const onHandle = this.overHandle(e.clientX, e.clientY)
        const pick = onHandle ? null : this.pickAt(e.clientX, e.clientY)
        this.setHover(pick)
        this.updatePaintCursor(pick)
        cv.style.cursor = onHandle ? 'grab' : this.paintMode && pick ? 'crosshair' : pick ? 'pointer' : ''
        return
      }
      const dx = e.clientX - last[0]
      const dy = e.clientY - last[1]
      last = [e.clientX, e.clientY]
      moved += Math.abs(dx) + Math.abs(dy)
      if (brushDragging) {
        const hit = this.pickAt(e.clientX, e.clientY)
        this.updatePaintCursor(hit)
        if (hit?.point && strokePoints.length < 600) {
          const prev = strokePoints[strokePoints.length - 1]
          const dist = Math.hypot(hit.point[0] - prev[0], hit.point[1] - prev[1], hit.point[2] - prev[2])
          if (dist >= Math.max(0.45, this.paintRadiusMm * 0.32)) {
            strokePoints.push(hit.point)
            this.stampPaintPreview(hit)
          }
        }
        return
      }
      this.paintCursorGroup.visible = false
      if (draggingHandle) {
        cv.style.cursor = 'grabbing'
        this.handleDrag(dx, dy)
      } else if (btn.L) this.rotate(dx, dy)
      else if (btn.R || btn.M) this.pan(dx, dy)
    }, opts)
    cv.addEventListener('mouseleave', () => {
      this.setHover(null)
      this.paintCursorGroup.visible = false
    }, opts)
    cv.addEventListener('wheel', (e) => {
      e.preventDefault()
      if (this.paintMode && e.shiftKey && this.onPaintWheel) {
        this.onPaintWheel(e.deltaY)
        return
      }
      this.zoomAt(Math.exp(e.deltaY * 0.0012), e.clientX, e.clientY)
    }, { ...opts, passive: false })
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') this.select(null)
    }, opts)
  }

  // ---------- render ----------

  private loop = () => {
    const w = this.el.clientWidth
    const h = this.el.clientHeight
    const r = this.renderer
    r.setViewport(0, 0, w, h)
    r.render(this.scene, this.cam)
    const s = 78
    r.setScissorTest(true)
    r.setScissor(w - s - 6, 6, s, s)
    r.setViewport(w - s - 6, 6, s, s)
    this.triCam.position.copy(this.persp.position).sub(this.orbit.target).setLength(4.4)
    this.triCam.lookAt(0, 0, 0)
    r.autoClear = false
    r.clearDepth()
    r.render(this.triScene, this.triCam)
    r.autoClear = true
    r.setScissorTest(false)
    this.frame = requestAnimationFrame(this.loop)
  }
}

function clearGroup(group: THREE.Group) {
  for (const child of [...group.children]) {
    group.remove(child)
    child.traverse((n) => {
      const m = n as THREE.Mesh
      m.geometry?.dispose()
      ;(m.material as THREE.Material | undefined)?.dispose()
    })
  }
}

function same(a: FacePick | null, b: FacePick | null) {
  return !!a && !!b && a.part === b.part && a.faceId === b.faceId && a.edgeId === b.edgeId
}

const Z_UP = new THREE.Vector3(0, 0, 1)
const NO_RAYCAST = () => {}
