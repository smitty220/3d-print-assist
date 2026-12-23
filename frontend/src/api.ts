// The backend API (proxied at /api). Every change to the design is an op; the endpoints here wrap the common ones.
import type { Sketch, SolveReport } from './sketch/model'

export type Vec3 = [number, number, number]

// ---------- meshes (for the viewer) ----------

export interface FaceMesh {
  id: number
  type: string
  area: number
  centroid: Vec3
  positions: number[]
  normals?: number[]
  indices: number[]
  color?: string | null
  normal: Vec3 | null
  axis_origin?: Vec3 | null
  axis_dir?: Vec3 | null
  radius: number | null
}

export interface EdgePolyline {
  id: number
  points: number[]
}

export interface ShapeMesh {
  name: string
  units: 'mm'
  bbox_min: Vec3
  bbox_max: Vec3
  faces: FaceMesh[]
  edges: EdgePolyline[]
  face_names?: (string | null)[]
}

export interface PartState {
  bodies: { id: string; name: string; color: string | null; mesh: ShapeMesh }[]
  volume: number
  mass: number
  rev: number
  built_rev: number
  building?: boolean
  stale: boolean
  failed: boolean
}

// ---------- the model tree ----------

export type Status = 'ok' | 'warn' | 'fail' | 'skipped' | 'stale'
export type ParamValue = number | string | boolean | number[][] | number[][][]

export interface ParamNode {
  name: string
  quantity: 'length' | 'angle' | 'ratio' | 'count' | 'bool' | 'text'
  expr: string
  value: number | string | null
  comment: string
  relation: boolean
  status: Status
  error: string | null
  users: string[] // node keys: "feature:F1", "sketch:S1", "param:top_d"
  inputs: string[]
}

export interface FacePick { name: string | null; at: number[]; normal: number[]; area: number }
export interface EdgePick { at: number[]; tangent: number[]; length: number; faces: string[]; points: number[][] }

export interface FeatureNode {
  id: string
  kind: string
  label: string
  index: number
  body: string
  status: Status
  message: string | null
  error: string | null
  locked: boolean
  suppressed: boolean
  params: Record<string, ParamValue>
  exprs: Record<string, string>
  refs: Record<string, string>
  edges: EdgePick[]
  faces: FacePick[]
  inputs: string[]
  driven: Record<string, number | string>
}

export interface Placement {
  kind: 'plane' | 'face'
  plane: 'XY' | 'XZ' | 'YZ'
  face: FacePick | null
  offset: number
  offset_expr: string | null
  rotation: number
  flip: boolean
}

export interface SketchNode {
  id: string
  name: string
  status: Status
  error: string | null
  placement: Placement
  dof: number | null
  used_by: string[]
  inputs: string[]
}

export interface FileState {
  open: boolean
  slug?: string
  name?: string
  dirty?: boolean
  recovery?: boolean
  undo?: string | null
  redo?: string | null
}

export interface DoctorAction {
  id: string
  label: string
  summary: string
  kind: 'instant' | 'ai' | 'view'
  tool: string
  target_id: string
  params: Record<string, unknown>
  safe_auto: boolean
  ai_prompt: string
}

export interface DoctorIssue {
  id: string
  code: string
  severity: 'warn' | 'fail'
  title: string
  detail: string
  target_id: string
  slicer_tip: string
  actions: DoctorAction[]
}

export interface ToolRecommendation {
  id: string
  title: string
  reason: string
  category: 'repair' | 'finish' | 'inspect' | 'workflow'
  action: DoctorAction
}

export interface DoctorReport {
  score: number
  grade: 'ready' | 'attention' | 'blocked'
  summary: string
  mode: CreationMode
  has_geometry: boolean
  can_auto_fix_count: number
  issues: DoctorIssue[]
  advisor: ToolRecommendation[]
  metrics: Record<string, unknown>
}

export interface DoctorFixResult {
  applied: string[]
  message: string
  score_before?: number
  score_after?: number
  can_undo?: boolean
  undo_label?: string | null
  tree: Tree
  checks: Checks
  doctor: DoctorReport
}

export interface DesignInfo { slug: string; name: string; modified: number; thumbnail: boolean; recovery: boolean }

export interface Version { id: string; at: string; message: string }

export type CreationMode = 'engineer' | 'character'

export interface SculptPrep {
  target_height_mm: number
  flatten_bottom_mm: number
  base_style: 'none' | 'round' | 'oval' | 'square'
  base_height_mm: number
  base_margin_mm: number
  base_text?: string
  base_text_style?: 'emboss' | 'deboss' | 'inlay'
  base_text_font?: string
  base_text_slot?: number
  keychain_loop: boolean
  keychain_hole_mm: number
  flexi_segments: number
  flexi_axis: 'auto' | 'x' | 'y'
  flexi_start_pct: number
  flexi_end_pct: number
  flexi_clearance_mm: number
  flexi_angle_deg: number
  magnet_hole: 'none' | 'bottom' | 'back'
  magnet_dia_mm: number
  magnet_depth_mm: number
  hollow_cavity: boolean
  hollow_wall_mm: number
  rotate_x: number
  rotate_y: number
  rotate_z: number
  max_colors: number
  color_mode?: 'auto' | 'single' | 'multicolor'
  print_cleanup?: 'auto' | 'off' | 'gentle' | 'strong'
}

export interface SculptPaintState {
  id: string
  name: string
  triangles: number
  palette: Record<string, string>
  slot_counts: Record<string, number>
  can_undo: boolean
  has_custom_paint: boolean
  painted_triangles?: number
  picked_filament?: number
}

export interface SculptEstimateSlot {
  slot: number
  color: string
  surface_pct: number
  grams: number
  purge_grams: number
  layers: number
  swaps_saved_if_removed: number
  purge_g_saved_if_removed: number
}

export interface SculptPrintEstimate {
  changer: 'single' | 'mmu' | 'ams' | 'toolchanger'
  model_g: number
  solid_g: number
  purge_g: number
  total_g: number
  swaps: number
  layers: number
  multicolor_layers: number
  time_s: number
  cost: number
  slots: SculptEstimateSlot[]
  assumptions: {
    infill_pct: number
    walls: number
    top_bottom_layers: number
    layer_mm: number
    nozzle_mm: number
    density_kg_m3: number
    price_per_kg: number
  }
  tips: string[]
}

export interface SculptMesh {
  id: string
  name: string
  source_file: string
  concept_id: string
  filament: number | null
  color: string | null
  prep: SculptPrep
  watertight: boolean
  triangles: number
  volume_mm3: number
}

export interface MlJob {
  active: boolean
  kind: 'painting' | 'sculpting' | ''
  stage: string
  progress_pct: number
  detail: string
  started_at: number
}

export interface MlStatus {
  ready: boolean
  painter_ready: boolean
  sculptor_ready: boolean
  tex_painter_ready?: boolean
  blender_ready?: boolean
  engine_dir: string
  disk_gb: number
  installing: boolean
  stage: string
  progress_pct: number
  detail: string
  error: string
  job?: MlJob
  hardware: {
    os_name: string
    arch: string
    accelerator: 'cuda' | 'mps' | 'vulkan' | 'cpu'
    gpu_name: string
    ram_gb: number
    vram_gb: number
    tier: 'high' | 'balanced' | 'fast'
    painter_label: string
    sculptor_label: string
    estimated_download_gb: number
  }
}

export interface Tree {
  name: string
  slug: string
  dirty: boolean
  undo: string | null
  redo: string | null
  rev: number
  built_rev: number
  building?: boolean
  mode: 'manual' | 'auto'
  creation_mode?: CreationMode
  direct_build?: boolean
  pending: string[]
  pending_count: number
  stale: boolean
  failed: boolean
  exportable: boolean
  rollback: number | null
  params: ParamNode[]
  features: FeatureNode[]
  sketches: SketchNode[]
  bodies: BodyNode[]
  sculpts?: SculptMesh[]
  errors: Record<string, string>
  filaments: Filament[]
  variants: Variant[]
  colorways: Colorway[]
  references: Reference[]
  print_layout?: { items: number; plates: number } // the print layout's size; worked out only in the Plates tab
}

/** What the AI understood, shown before it builds: a 2D drawing, summary, assumptions and questions. */
export interface Concept {
  id: string
  title: string
  summary: string
  svg: string
  mode?: CreationMode
  image_file?: string
  draft_glb_file?: string
  has_4view_2d?: boolean
  reference_photos?: string[]
  views?: string[]
  assumptions: string[]
  questions: string[]
  actor: string
  status: 'pending' | 'approved' | 'revise'
  note: string
  created: number
  answered: number | null
}

/** A file beside the design to look at and copy features from; never built or printed. */
export interface Reference {
  id: string
  name: string
  file: string
  plate: number | null
  visible: boolean
  place: 'on_bed' | 'as_in_file'
  x: number
  y: number
  z: number
  rotate_z: number
  scale: number
  color: string
}

export interface ReferenceInfo extends Reference {
  error?: string
  triangles?: number
  plates?: string[]
  part_count?: number
  bounds?: { min: number[]; max: number[]; size: number[] }
  parts?: { name: string; triangles: number; size: number[]; volume: number | null }[]
}

export interface LayoutObject { id: string; name: string; bodies: string[]; solids: number; box: number[]; copy?: number }
export interface LayoutReport {
  bed: [number, number] | null
  plates: { plate: number; name: string; tower: [number, number] | null; objects: LayoutObject[] }[]
  problems: string[]
  unplaced: { body: string; index: number; center: number[]; size: number[] }[]
}
export interface PlateMesh {
  plate: number
  bed: [number, number]
  tower: [number, number] | null
  tower_size: number
  objects: { id: string; name: string; copy: number; box: number[]; parts: { body: string; color: string | null; positions: Float32Array; indices: Uint32Array }[] }[]
}

export interface ReferenceMesh { id: string; color: string; parts: { name: string; positions: Float32Array; indices: Uint32Array }[] }

const decode = <T extends Float32Array | Uint32Array>(b64: string, Arr: { new (b: ArrayBuffer): T }): T => {
  const bin = atob(b64)
  const bytes = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
  return new Arr(bytes.buffer)
}

export interface BodyNode {
  id: string
  name: string
  color: string | null // what it shows in: its filament's colour, else its own
  own_color: string | null
  filament: number | null
  status: Status
  features: string[]
  fed_by: string[] // features on other bodies that put shapes into this one (split, inlay text)
}

export interface Filament { slot: number; name: string; color: string; material: string; nozzle: number }
export interface Variant { id: string; name: string; overrides: Record<string, string> }
export interface Colorway { id: string; name: string; colors: Record<string, string>; names: Record<string, string> }

// ---------- catalog ----------

export interface ParamSpec {
  name: string
  label: string
  quantity: 'length' | 'ratio' | 'angle' | 'count' | 'choice' | 'bool' | 'text' | 'profile' | 'profiles'
  default: ParamValue
  min: number | null
  max: number | null
  choices: string[]
  help: string
}

export interface RefSpec { role: string; label: string; kinds: string[]; target: 'feature' | 'sketch' }

export interface FeatureSpec {
  kind: string
  label: string
  group: string
  summary: string
  params: ParamSpec[]
  refs: RefSpec[]
}

export interface Finding {
  stage: string
  code: string
  title: string
  status: 'ok' | 'warn' | 'fail'
  detail: string
  value: number | null
  quantity: string | null
  refs: string[]
  points: Vec3[]
}

export interface Checks { part: Finding[]; counts: Record<'ok' | 'warn' | 'fail', number>; stale: boolean }

export interface CheckpointSummary {
  undo_id: string
  restore_id: string
  before_hash: string
  after_hash: string
  first_seq: number
  last_seq: number
  label: string
  changes?: { id: string; label: string; seq: number }[]
}

export interface Activity { actor: string; text: string; at: number; ok: boolean; checkpoint?: CheckpointSummary | null }

export interface ChatEntry {
  role: 'user' | 'assistant' | 'tool' | 'error'
  text: string
  tool: string | null
  ok: boolean
  at: number
  checkpoint?: CheckpointSummary | null
}

export interface ModelOption { id: string; label: string }

export interface AiStatus {
  model: string
  key: boolean
  mode: 'mcp' | 'api'
  creation_mode?: CreationMode
  direct_build?: boolean
  character_multicolor?: boolean
  provider?: string
  settings_provider?: string
  settings_model?: string
  available_models?: Record<string, ModelOption[]>
  models_refreshing?: boolean
  models_refreshed_at?: number | null
  ml_job?: MlJob
  design_hash?: string
  active_checkpoint_seq?: number | null
  chat: {
    running: boolean
    log: ChatEntry[]
    tokens: Record<string, number>
    elapsed_s?: number
    idle_s?: number
    current_step?: string | null
    steps?: number
    queued?: number
  }
}

export interface FontInfo { name: string; styles: string[]; license: string; source: string }
export interface ImageInfo { id: string; file: string; prompt: string; model: string; actor: string; created: number }

export interface Printer { id: string; name: string; bed: Vec3; nozzles: { dia: number; slots: number }[] }
export interface SlicerInfo { id: string; name: string; installed: boolean }

export interface Project {
  slug: string
  name: string
  settings: {
    update_mode: 'manual' | 'auto'
    printer: string
    slicer?: string
    ai_mode: 'mcp' | 'api'
    ai_provider?: 'auto' | 'agy' | 'gemini' | 'anthropic'
    ai_model?: string
    creation_mode?: CreationMode
    direct_build?: boolean
    character_multicolor?: boolean
  }
  design: { sketches: (Sketch & { report?: SolveReport | null })[] }
}

export type Op = Record<string, unknown> & { op: string }

// ---------- calls ----------

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`
    try {
      const body = await r.json()
      if (body.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch { /* not JSON */ }
    throw new Error(detail)
  }
  return r.json() as Promise<T>
}

const get = <T>(path: string) => fetch(`/api${path}`).then((r) => json<T>(r))
const send = <T>(method: string, path: string, body?: unknown) =>
  fetch(`/api${path}`, { method, headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
    .then((r) => json<T>(r))

type Changed = { made: (string | null)[]; tree: Tree }

export const api = {
  project: () => get<Project>('/project'),
  projects: () => get<DesignInfo[]>('/projects'),
  thumbnailUrl: (slug: string, v = 0) => `/api/projects/${encodeURIComponent(slug)}/thumbnail?v=${v}`,
  deleteProject: (slug: string) => send<{ trashed: string }>('DELETE', `/projects/${encodeURIComponent(slug)}`),
  file: () => get<FileState>('/file'),
  save: (message = '') => send<FileState>('POST', '/file/save', { message }),
  saveAs: (name: string) => send<FileState>('POST', '/file/save-as', { name }),
  rename: (name: string) => send<FileState>('POST', '/file/rename', { name }),
  revert: () => send<FileState>('POST', '/file/revert'),
  recover: (keep: boolean) => send<FileState>('POST', '/file/recover', { keep }),
  close: () => send<FileState>('POST', '/file/close'),
  reveal: () => send<{ path: string }>('POST', '/file/reveal'),
  undo: () => send<{ undone: string; tree: Tree }>('POST', '/undo'),
  redo: () => send<{ redone: string; tree: Tree }>('POST', '/redo'),
  restoreVersion: (id: string) => send<{ tree: Tree }>('POST', `/history/${id}/restore`),
  createProject: (name: string, creation_mode: CreationMode = 'engineer') =>
    send<Project>('POST', '/projects', { name, creation_mode }),
  openProject: (slug: string) => send<Project>('POST', `/projects/${encodeURIComponent(slug)}/open`),
  history: () => get<Version[]>('/history'),
  printers: () => get<Printer[]>('/printers'),
  slicers: () => get<SlicerInfo[]>('/slicers'),
  sendToSlicer: (slicer?: string, fmt: '3mf' | 'stl' | 'step' = '3mf') =>
    send<{ slicer: string; path: string }>('POST', '/export/send-to', { slicer, fmt }),
  createPrinter: (p: { name: string; bed: [number, number, number]; nozzle_dia?: number; slots?: number }) =>
    send<Printer>('POST', '/printers', p),
  settings: (s: Partial<Project['settings']>) => send<Project['settings']>('PUT', '/settings', s),
  catalog: () => get<FeatureSpec[]>('/features/catalog'),
  fonts: () => get<FontInfo[]>('/fonts'),

  tree: () => get<Tree>('/tree'),
  part: () => get<PartState>('/part'),
  update: () => send<Tree>('POST', '/update'),
  checks: () => get<Checks>('/checks'),
  activity: (since = 0) => get<Activity[]>(`/activity?since=${since}`),

  ops: (ops: Op[], message = '') => send<Changed>('POST', '/ops', { ops, message }),
  setParameter: (p: { name: string; expr: string; quantity?: string; comment?: string }) => send<Changed>('POST', '/parameters', p),
  deleteParameter: (name: string) => send<Changed>('DELETE', `/parameters/${encodeURIComponent(name)}`),
  addFeature: (f: Record<string, unknown>) => send<Changed>('POST', '/features', f),
  editFeature: (id: string, patch: Record<string, unknown>) => send<Changed>('PATCH', `/features/${id}`, patch),
  deleteFeature: (id: string) => send<Changed>('DELETE', `/features/${id}`),
  toggleEdge: (id: string, body: string, index: number) => send<Changed>('POST', `/features/${id}/edges`, { body, index }),
  toggleFace: (id: string, body: string, index: number) => send<Changed>('POST', `/features/${id}/faces`, { body, index }),
  pickFace: (body: string, face: number) => get<FacePick>(`/pick/face?body=${body}&face=${face}`),
  sketch: (id: string) => get<Sketch & { report?: SolveReport | null }>(`/sketches/${id}`),
  addSketch: (s: Record<string, unknown>) => send<Changed>('POST', '/sketches', s),
  putSketch: (id: string, s: Partial<Sketch> & { placement?: Placement }) =>
    send<Changed & { sketch: Sketch & { report?: SolveReport | null } }>('PUT', `/sketches/${id}`, s),
  deleteSketch: (id: string) => send<Changed>('DELETE', `/sketches/${id}`),
  editBody: (id: string, patch: Record<string, unknown>) => send<Changed>('PATCH', `/bodies/${id}`, patch),
  deleteBody: (id: string) => send<Changed>('DELETE', `/bodies/${id}`),
  rollback: (index: number | null) => send<Changed>('PUT', '/rollback', { index }),
  evalExpr: (expr: string) => send<{ value?: number; error?: string }>('POST', '/expr/eval', { expr }),
  concepts: () => get<Concept[]>('/concepts'),
  conceptPictureUrl: (id: string) => `/api/concepts/${encodeURIComponent(id)}/picture`,
  answerConcept: (id: string, decision: 'approve' | 'revise', note: string) =>
    send<Concept>('POST', `/concepts/${id}/answer`, { decision, note }),
  mlStatus: () => get<MlStatus>('/ml/status'),
  mlSetup: (components: ('painter' | 'sculptor')[] = ['painter', 'sculptor']) =>
    send<MlStatus>('POST', '/ml/setup', { components }),
  mlCancel: () => send<MlStatus>('POST', '/ml/cancel'),
  characterDesign: (body: {
    title: string
    prompt: string
    summary?: string
    reference_photos?: string[]
    turnaround?: boolean
    from_concept_id?: string
    repaint?: boolean
    regenerate_ortho?: boolean
    style?: string
    wait_s?: number
  }) => send<Concept | { status: 'running' | 'done' | 'error'; id?: string; result?: Concept; error?: string }>('POST', '/character/design', body),
  characterJob: (wait_s = 0) =>
    get<{ status: 'idle' | 'running' | 'done' | 'error'; job: MlJob; result: { sculpt?: SculptMesh; tree?: Tree } | Concept | null; error: string }>(`/character/job?wait_s=${wait_s}`),
  characterSculpt: (body: {
    concept_id?: string
    name?: string
    prompt?: string
    reference_photos?: string[]
    target_height_mm?: number
    flatten_bottom_mm?: number
    base_style?: 'none' | 'round' | 'oval' | 'square'
    base_height_mm?: number
    base_text?: string
    base_text_style?: 'emboss' | 'deboss' | 'inlay'
    base_text_font?: string
    base_text_slot?: number
    keychain_loop?: boolean
    flexi_segments?: number
    flexi_axis?: 'auto' | 'x' | 'y'
    flexi_start_pct?: number
    flexi_end_pct?: number
    flexi_clearance_mm?: number
    flexi_angle_deg?: number
    magnet_hole?: 'none' | 'bottom' | 'back'
    magnet_dia_mm?: number
    magnet_depth_mm?: number
    hollow_cavity?: boolean
    hollow_wall_mm?: number
    multicolor?: boolean
    color?: string | null
    wait_s?: number
  }) => send<{ sculpt?: SculptMesh; tree?: Tree; status?: 'running' | 'done' | 'error'; job?: MlJob; result?: { sculpt: SculptMesh; tree: Tree }; error?: string }>('POST', '/character/sculpt', body),
  updateSculptPrep: (id: string, patch: Partial<SculptPrep> & { name?: string; color?: string | null; filament?: number | null }) =>
    send<{ sculpt: SculptMesh; tree: Tree }>('POST', `/sculpts/${encodeURIComponent(id)}/prep`, patch),
  deleteSculpt: (id: string) => send<{ deleted: string; tree: Tree }>('DELETE', `/sculpts/${encodeURIComponent(id)}`),
  sculptEstimate: (
    sid?: string | null,
    opts?: { infill_pct?: number; walls?: number; price_per_kg?: number },
  ) => {
    const q = new URLSearchParams()
    if (sid) q.set('sid', sid)
    if (opts?.infill_pct !== undefined) q.set('infill_pct', String(opts.infill_pct))
    if (opts?.walls !== undefined) q.set('walls', String(opts.walls))
    if (opts?.price_per_kg !== undefined) q.set('price_per_kg', String(opts.price_per_kg))
    const qs = q.toString()
    return get<SculptPrintEstimate>(`/sculpts/estimate${qs ? `?${qs}` : ''}`)
  },
  sculptPaint: (id: string) => get<SculptPaintState>(`/sculpts/${encodeURIComponent(id)}/paint`),
  sculptPaintStroke: (
    id: string,
    body: {
      mode: 'smart_fill' | 'brush' | 'height_range' | 'bucket' | 'gap_fill' | 'smooth_seams' | 'pick' | 'merge'
      hit_point?: Vec3
      hit_points?: Vec3[]
      filament: number
      from_filament?: number
      crease_deg?: number
      radius_mm?: number
      band_mm?: number
      same_color_only?: boolean
    },
  ) => send<{ paint: SculptPaintState; part?: PartState }>('POST', `/sculpts/${encodeURIComponent(id)}/paint/stroke`, body),
  sculptPaintPalette: (id: string, palette: Record<string, string>) =>
    send<{ paint: SculptPaintState; part: PartState }>('POST', `/sculpts/${encodeURIComponent(id)}/paint/palette`, { palette }),
  sculptPaintUndo: (id: string) =>
    send<{ paint: SculptPaintState; part: PartState }>('POST', `/sculpts/${encodeURIComponent(id)}/paint/undo`),
  sculptPaintReset: (id: string) =>
    send<{ paint: SculptPaintState; part: PartState }>('POST', `/sculpts/${encodeURIComponent(id)}/paint/reset`),
  sculptPaintAi: (id: string) =>
    send<{ status?: 'running' | 'done' | 'error'; sculpt?: SculptMesh; tree?: Tree; result?: { sculpt: SculptMesh; tree: Tree }; error?: string }>('POST', `/sculpts/${encodeURIComponent(id)}/paint/ai?wait_s=0`),
  images: () => get<ImageInfo[]>('/images'),
  imageUrl: (id: string) => `/api/images/${encodeURIComponent(id)}`,
  uploadImage: (file: File, note = '') => {
    const form = new FormData()
    form.append('file', file)
    const qs = note ? `?note=${encodeURIComponent(note)}` : ''
    return fetch(`/api/images/upload${qs}`, { method: 'POST', body: form }).then((r) => json<ImageInfo>(r))
  },
  deleteImage: (id: string) => send<{ deleted: string }>('DELETE', `/images/${encodeURIComponent(id)}`),
  addReference: (file: File, newDesign: boolean) => {
    const form = new FormData()
    form.append('file', file)
    return fetch(`/api/references?new_design=${newDesign}`, { method: 'POST', body: form }).then((r) => json<Changed>(r))
  },
  references: () => get<ReferenceInfo[]>('/references'),
  referenceMesh: async (id: string): Promise<ReferenceMesh> => {
    const r = await get<{ id: string; color: string; parts: { name: string; positions: string; indices: string }[] }>(`/references/${id}/mesh`)
    return { ...r, parts: r.parts.map((p) => ({ name: p.name, positions: decode(p.positions, Float32Array), indices: decode(p.indices, Uint32Array) })) }
  },
  layout: () => get<LayoutReport>('/layout'),
  doctor: () => get<DoctorReport>('/doctor'),
  doctorFix: (body: { action_id?: string; target_id?: string; params?: Record<string, unknown>; fix_all_safe?: boolean }) =>
    send<DoctorFixResult>('POST', '/doctor/fix', body),
  renderUrl: (view = 'sheet', size = 1200, bust?: string | number) =>
    `/api/render?view=${encodeURIComponent(view)}&size=${size}${bust !== undefined ? `&t=${encodeURIComponent(String(bust))}` : ''}`,
  plateMesh: async (n: number): Promise<PlateMesh> => {
    type Raw = Omit<PlateMesh, 'objects'> & { objects: { id: string; name: string; copy: number; box: number[]; parts: { body: string; color: string | null; positions: string; indices: string }[] }[] }
    const r = await get<Raw>(`/layout/plates/${n}/mesh`)
    return { ...r, objects: r.objects.map((o) => ({ ...o, parts: o.parts.map((p) => ({ ...p, positions: decode(p.positions, Float32Array), indices: decode(p.indices, Uint32Array) })) })) }
  },
  importFile: (file: File, newDesign: boolean) => {
    const form = new FormData()
    form.append('file', file)
    return fetch(`/api/import?new_design=${newDesign}`, { method: 'POST', body: form }).then((r) => json<Changed>(r))
  },
  exportUrl: (fmt: '3mf' | 'stl' | 'step') => `/api/export/${fmt}`,
  exportFile: async (fmt: '3mf' | 'stl' | 'step') => {
    const r = await fetch(`/api/export/${fmt}`)
    if (!r.ok) await json(r)
    const name = /filename="?([^";]+)"?/.exec(r.headers.get('Content-Disposition') ?? '')?.[1] ?? `design.${fmt}`
    return { blob: await r.blob(), name, saved: r.headers.get('X-Saved-Path') ?? '' }
  },
  exportBatch: async (fmt: '3mf' | 'stl' | 'step', rows: { variant?: string | null; colorway?: string | null }[] = []) => {
    const r = await fetch('/api/export/batch', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ fmt, rows }) })
    if (!r.ok) await json(r)
    const name = /filename="([^"]+)"/.exec(r.headers.get('Content-Disposition') ?? '')?.[1] ?? 'designs.zip'
    return { blob: await r.blob(), name, saved: r.headers.get('X-Saved-Path') ?? '' }
  },
  revertAi: () => send<{ reverted: string; tree: Tree; design_hash?: string; active_seq?: number | null }>('POST', '/revert-ai'),
  restoreCheckpoint: (cpId: string, target: 'before' | 'after' = 'before') =>
    send<{ checkpoint_id: string; target: 'before' | 'after'; label: string; restored: string; design_hash: string; active_seq: number | null; tree: Tree }>(
      'POST',
      `/checkpoints/${encodeURIComponent(cpId)}/restore`,
      { target },
    ),

  aiStatus: (refresh?: boolean) => get<AiStatus>(refresh ? '/ai/status?refresh=true' : '/ai/status'),
  chat: (message: string) => send<AiStatus['chat']>('POST', '/ai/chat', { message }),
  chatCancel: () => send<AiStatus['chat']>('POST', '/ai/chat/cancel'),
  chatReset: () => send<AiStatus['chat']>('POST', '/ai/chat/reset'),
}
