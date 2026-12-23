// The 3D view: the last good build, one mesh per body. While the model is out of date (or a feature failed) it dims and
// says so. Clicks select faces, pick faces/edges for features, or smart-fill / brush-paint Character Mode sculpts.
import { useEffect, useId, useRef, useState } from 'react'
import * as THREE from 'three'
import { api, type PartState, type PlateMesh, type Reference, type SculptPaintState, type Vec3 } from '../api'
import { Icon } from '../ui/icons'
import { Spinner } from '../ui/Spinner'
import { Viewer, type FacePick, type ViewName } from '../viewer/Viewer'

const BODY_COLORS = [0xcfc8b8, 0xc9a227, 0x8fb8de, 0xc07a45, 0x9fd18c]
const DEFAULT_PALETTE: Record<string, string> = {
  '1': '#527292',
  '2': '#ece6d6',
  '3': '#f5f7fa',
  '4': '#1d2128',
  '5': '#e8c15a',
  '6': '#3b82f6',
  '7': '#9333ea',
  '8': '#14b8a6',
}
const hex = (c: string | null, i: number) => (c && /^#[0-9a-f]{6}$/i.test(c) ? parseInt(c.slice(1), 16) : BODY_COLORS[i % BODY_COLORS.length])

interface Props {
  part: PartState | null
  references: Reference[]
  stale: number // features waiting for an update
  failed: string | null // why the last update stopped
  highlight: string | null // feature id whose faces to tint
  edgeMarks: number[][][] | null
  picking: 'faces' | 'edges' | null
  onPick: (pick: FacePick | null) => void
  onUpdate: () => void
  plateMode?: boolean // the Plates tab: show a print plate instead of the assembly
  plate?: PlateMesh | null // the plate to show (null while it loads)
  hasDesign?: boolean
  hasSheet?: boolean
  hasPhotos?: boolean
  canvasView?: 'model' | 'design' | 'sheet' | 'photos'
  onCanvasView?: (v: 'model' | 'design' | 'sheet' | 'photos') => void
  activeSculptId?: string | null
  aiPainting?: boolean
  onPartUpdated?: (part: PartState) => void
  onAiPaint?: (sid: string) => void
  children?: React.ReactNode // dialogs float over the view
}

export function ViewportPane({
  part, references, stale, failed, highlight, edgeMarks, picking, onPick, onUpdate,
  plateMode = false, plate = null, hasDesign = false, hasSheet = false, hasPhotos = false, canvasView = 'model', onCanvasView,
  activeSculptId = null, aiPainting = false, onPartUpdated, onAiPaint, children,
}: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const viewer = useRef<Viewer | null>(null)
  const paintBarRef = useRef<HTMLDivElement>(null)
  const fitted = useRef(false)
  const onPickRef = useRef(onPick)
  onPickRef.current = onPick
  const [section, setSection] = useState<'X' | 'Y' | 'Z' | null>(null)
  const [ortho, setOrtho] = useState(false)

  // Character Mode 3D Smart-Fill / Brush / Height-Range / Gap-Fill Paint state
  const [paintOpen, setPaintOpen] = useState(false)
  const [paintTool, setPaintTool] = useState<'smart_fill' | 'brush' | 'height_range' | 'bucket' | 'pick'>('smart_fill')
  const [paintSlot, setPaintSlot] = useState<number>(1)
  const [extraSlots, setExtraSlots] = useState<number>(0)
  const [creaseDeg, setCreaseDeg] = useState<number>(26)
  const [radiusMm, setRadiusMm] = useState<number>(3.5)
  const [bandMm, setBandMm] = useState<number>(5.0)
  const [sameColorOnly, setSameColorOnly] = useState<boolean>(false)
  const [paintState, setPaintState] = useState<SculptPaintState | null>(null)
  const [paintingBusy, setPaintingBusy] = useState(false)
  const [paintStatus, setPaintStatus] = useState('')
  const sliderId = useId()
  const colorPickerId = useId()

  const canPaint = Boolean(activeSculptId) && !plateMode && canvasView === 'model'
  const paintActive = paintOpen && canPaint

  // Keep latest paint config accessible inside the Three.js click/drag callbacks
  const paintCfgRef = useRef({
    activeSculptId, paintTool, paintSlot, creaseDeg, radiusMm, bandMm, sameColorOnly, aiPainting, onPartUpdated,
  })
  paintCfgRef.current = {
    activeSculptId, paintTool, paintSlot, creaseDeg, radiusMm, bandMm, sameColorOnly, aiPainting, onPartUpdated,
  }
  const paintBusyRef = useRef(false)

  useEffect(() => {
    const v = new Viewer(ref.current!)
    v.onSelect = (p) => onPickRef.current(p)
    v.onPaintWheel = (deltaY) => {
      const dir = deltaY < 0 ? 1 : -1
      const tool = paintCfgRef.current.paintTool
      if (tool === 'smart_fill') setCreaseDeg((c) => Math.max(10, Math.min(60, c + dir * 2)))
      else if (tool === 'brush') setRadiusMm((r) => Math.max(0.5, Math.min(18, Math.round((r + dir * 0.5) * 2) / 2)))
      else if (tool === 'height_range') setBandMm((b) => Math.max(1.0, Math.min(30, Math.round((b + dir * 0.5) * 2) / 2)))
    }
    v.onPaintPoint = async (pick, altPick = false) => {
      const {
        activeSculptId: sid, paintTool: curTool, paintSlot: filament,
        creaseDeg: cd, radiusMm: rm, bandMm: bm, sameColorOnly: lockCol,
        aiPainting: autoBusy, onPartUpdated: notify,
      } = paintCfgRef.current
      if (!sid || !pick.point || paintBusyRef.current || autoBusy) return
      const mode = altPick ? 'pick' : curTool
      paintBusyRef.current = true
      setPaintingBusy(true)
      try {
        const res = await api.sculptPaintStroke(sid, {
          mode,
          hit_point: pick.point as Vec3,
          filament,
          crease_deg: cd,
          radius_mm: rm,
          band_mm: bm,
          same_color_only: lockCol,
        })
        setPaintState(res.paint)
        if (mode === 'pick') {
          const picked = res.paint.picked_filament ?? 1
          setPaintSlot(picked)
          setExtraSlots((prev) => Math.max(prev, picked))
          if (curTool === 'pick') setPaintTool('smart_fill')
          setPaintStatus(`Picked Extruder Slot ${picked}`)
        } else {
          if (res.part) notify?.(res.part)
          const n = res.paint.painted_triangles ?? 0
          setPaintStatus(n > 0 ? `Painted ${n.toLocaleString()} triangles with Slot ${filament}` : 'No triangles changed')
        }
      } catch (err) {
        setPaintStatus(err instanceof Error ? err.message : 'Paint failed')
      } finally {
        paintBusyRef.current = false
        setPaintingBusy(false)
      }
    }
    v.onPaintStroke = async (points) => {
      const {
        activeSculptId: sid, paintTool: curTool, paintSlot: filament,
        creaseDeg: cd, radiusMm: rm, bandMm: bm, sameColorOnly: lockCol,
        aiPainting: autoBusy, onPartUpdated: notify,
      } = paintCfgRef.current
      if (!sid || !points.length || paintBusyRef.current || autoBusy) return
      const strokeMode = curTool === 'height_range' ? 'height_range' : 'brush'
      paintBusyRef.current = true
      setPaintingBusy(true)
      try {
        const res = await api.sculptPaintStroke(sid, {
          mode: strokeMode,
          hit_point: points[0] as Vec3,
          hit_points: points as Vec3[],
          filament,
          crease_deg: cd,
          radius_mm: rm,
          band_mm: bm,
          same_color_only: lockCol,
        })
        setPaintState(res.paint)
        if (res.part) notify?.(res.part)
        const n = res.paint.painted_triangles ?? 0
        const label = strokeMode === 'height_range' ? 'Height band' : 'Brush stroke'
        setPaintStatus(n > 0 ? `${label} painted ${n.toLocaleString()} triangles with Slot ${filament}` : 'No triangles changed')
      } catch (err) {
        setPaintStatus(err instanceof Error ? err.message : 'Paint stroke failed')
      } finally {
        paintBusyRef.current = false
        setPaintingBusy(false)
      }
    }
    viewer.current = v
    return () => { v.dispose(); viewer.current = null }
  }, [])

  const realPalette = paintState?.palette ?? {}
  const activeSlotKeys = Object.keys(realPalette)
    .map(Number)
    .filter((n) => n >= 1 && n <= 8)
    .sort((a, b) => a - b)
  const countSlotKeys = Object.keys(paintState?.slot_counts ?? {})
    .filter((k) => Number(k) >= 1 && (paintState?.slot_counts?.[k] ?? 0) > 0)
    .map(Number)
  const baseMaxSlot = Math.max(1, ...activeSlotKeys, ...countSlotKeys)
  const totalShownSlots = Math.min(8, Math.max(baseMaxSlot, extraSlots))
  const palette = { ...DEFAULT_PALETTE, ...realPalette }
  const slotNumbers = Array.from({ length: totalShownSlots }, (_, i) => i + 1)
  const activeHex = palette[String(paintSlot)] ?? DEFAULT_PALETTE[String(paintSlot)] ?? '#527292'

  useEffect(() => {
    const v = viewer.current
    if (!v) return
    v.paintMode = paintActive
    v.paintTool = paintTool
    v.paintRadiusMm = radiusMm
    v.paintBandMm = bandMm
    v.paintColorHex = activeHex
    v.syncPaintCursor()
  }, [paintActive, paintTool, radiusMm, bandMm, activeHex])

  // Pre-fetch current sculpt paint palette whenever active sculpt or mesh revision changes (and when Paint opens),
  // clearing stale state immediately on sculpt switch and retrying once so swatches ALWAYS show the model's real colors!
  useEffect(() => {
    setPaintState((prev) => (prev && prev.id !== activeSculptId ? null : prev))
    setExtraSlots(0)
    if (!activeSculptId) return
    let live = true
    const load = (attempt = 0) => {
      api.sculptPaint(activeSculptId)
        .then((st) => {
          if (live) {
            setPaintState(st)
            const keys = Object.keys(st.palette ?? {}).map(Number).filter((n) => n >= 1 && n <= 8)
            const mx = Math.max(1, ...keys)
            setPaintSlot((cur) => (cur > mx ? mx : cur))
          }
        })
        .catch(() => {
          if (live && attempt === 0) setTimeout(() => { if (live) load(1) }, 350)
        })
    }
    load(0)
    return () => { live = false }
  }, [activeSculptId, part?.rev, paintActive])

  // Roving-tabindex keyboard fallback for the Paint toolbar ONLY when native `focusgroup` is unsupported
  useEffect(() => {
    const bar = paintBarRef.current
    if (!bar || !paintActive || 'focusGroup' in HTMLElement.prototype) return
    const items = () => [...bar.querySelectorAll<HTMLElement>('button, input')]
    const list = items()
    list.forEach((el, i) => { el.tabIndex = i === 0 ? 0 : -1 })
    const onFocusIn = (e: FocusEvent) => {
      const target = e.target as HTMLElement | null
      const cur = items()
      if (target && cur.includes(target)) cur.forEach((el) => { el.tabIndex = el === target ? 0 : -1 })
    }
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      if (target instanceof HTMLInputElement && target.type === 'range') return
      const cur = items()
      const idx = target ? cur.indexOf(target) : -1
      if (idx < 0) return
      const rtl = getComputedStyle(bar).direction === 'rtl'
      let next = -1
      if (e.key === 'ArrowRight') next = (idx + (rtl ? -1 : 1) + cur.length) % cur.length
      else if (e.key === 'ArrowLeft') next = (idx + (rtl ? 1 : -1) + cur.length) % cur.length
      else if (e.key === 'Home') next = 0
      else if (e.key === 'End') next = cur.length - 1
      if (next >= 0) {
        e.preventDefault()
        cur[next]?.focus()
      }
    }
    bar.addEventListener('focusin', onFocusIn)
    bar.addEventListener('keydown', onKeyDown)
    return () => {
      bar.removeEventListener('focusin', onFocusIn)
      bar.removeEventListener('keydown', onKeyDown)
    }
  }, [paintActive, paintTool])

  // Bodies: replace the meshes whenever a new build arrives.
  useEffect(() => {
    const v = viewer.current
    if (!v || !part) return
    const ids = new Set(part.bodies.map((b) => b.id))
    for (const id of v.partNames()) if (!ids.has(id)) v.removePart(id)
    part.bodies.forEach((b, i) => v.addPart({ ...b.mesh, name: b.id }, { color: hex(b.color, i), cap: { fill: 0xe3c79a, line: 0x6b4d1e } }))
    if (!fitted.current && part.bodies.length) {
      fitted.current = true
      setTimeout(() => viewer.current?.fit(), 120) // after the layout settles
    }
  }, [part])

  // References: fetch a reference's meshes when it is added or placed differently; visibility needs no fetch.
  const loaded = useRef(new Map<string, string>())
  useEffect(() => {
    const v = viewer.current
    if (!v) return
    const ids = new Set(references.map((r) => r.id))
    for (const id of v.referenceIds()) if (!ids.has(id)) { v.removeReference(id); loaded.current.delete(id) }
    for (const r of references) {
      const key = JSON.stringify([r.file, r.plate, r.place, r.x, r.y, r.z, r.rotate_z, r.scale, r.color])
      if (loaded.current.get(r.id) === key) { v.setReferenceVisible(r.id, r.visible); continue }
      loaded.current.set(r.id, key)
      api.referenceMesh(r.id).then((m) => {
        if (loaded.current.get(r.id) !== key || !viewer.current) return // placed again meanwhile
        viewer.current.setReference(r.id, m.parts, m.color, r.visible)
        if (!fitted.current) { fitted.current = true; viewer.current.fit() } // nothing else in view yet: show it
      }).catch(() => loaded.current.delete(r.id))
    }
  }, [references])

  useEffect(() => {
    const v = viewer.current
    if (!v || !part) return
    v.setHighlight(null)
    if (!highlight) return
    for (const b of part.bodies) {
      const faces = (b.mesh.face_names ?? []).flatMap((n, i) => (n && (n === highlight || n.startsWith(highlight + '.')) ? [i] : []))
      if (faces.length) { v.setHighlight(b.id, faces); break }
    }
  }, [highlight, part])

  // Plates tab: the assembly steps aside for one print plate; the view frames each plate when it first shows.
  const plateShown = useRef<number | null>(null)
  useEffect(() => {
    const v = viewer.current
    if (!v) return
    v.setPlateMode(plateMode)
    if (!plateMode) { plateShown.current = null; v.fit() }
  }, [plateMode])
  useEffect(() => {
    const v = viewer.current
    if (!v || !plateMode) return
    v.setPlate(plate)
    if (plate && plateShown.current !== plate.plate) { plateShown.current = plate.plate; v.setView('iso'); v.fit() }
  }, [plate, plateMode])

  useEffect(() => { viewer.current?.setEdgeMarks(edgeMarks) }, [edgeMarks])
  useEffect(() => { if (viewer.current) viewer.current.pickMode = picking === 'edges' ? 'edge' : 'face' }, [picking])
  useEffect(() => { viewer.current?.setOrtho(ortho) }, [ortho])
  useEffect(() => {
    const v = viewer.current
    if (!v) return
    v.setSection(!!section)
    if (section) {
      const b = v.bounds()
      const n = section === 'X' ? new THREE.Vector3(1, 0, 0) : section === 'Y' ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1)
      v.setSectionPlane(n, b.center)
      v.onSectionDrag = () => {}
    }
  }, [section, part])

  async function onSlotColorChange(nextHex: string) {
    if (!activeSculptId) return
    setPaintState((prev) => (prev ? { ...prev, palette: { ...prev.palette, [String(paintSlot)]: nextHex } } : prev))
    try {
      const res = await api.sculptPaintPalette(activeSculptId, { [String(paintSlot)]: nextHex })
      setPaintState(res.paint)
      if (res.part) onPartUpdated?.(res.part)
      setPaintStatus(`Updated Slot ${paintSlot} color to ${nextHex}`)
    } catch { /* ignore */ }
  }

  async function onPaintGapFill() {
    if (!activeSculptId || paintingBusy || aiPainting) return
    setPaintingBusy(true)
    try {
      const res = await api.sculptPaintStroke(activeSculptId, {
        mode: 'gap_fill',
        filament: paintSlot,
      })
      setPaintState(res.paint)
      if (res.part) onPartUpdated?.(res.part)
      const n = res.paint.painted_triangles ?? 0
      setPaintStatus(n > 0 ? `Gap Fill cleaned ${n.toLocaleString()} stray triangles` : 'No stray gaps or speckles found')
    } finally {
      setPaintingBusy(false)
    }
  }

  async function onPaintSmoothSeams() {
    if (!activeSculptId || paintingBusy || aiPainting) return
    setPaintingBusy(true)
    try {
      const res = await api.sculptPaintStroke(activeSculptId, {
        mode: 'smooth_seams',
        filament: paintSlot,
      })
      setPaintState(res.paint)
      if (res.part) onPartUpdated?.(res.part)
      setPaintStatus('Smoothed color seams with exact isocontour cutting')
    } finally {
      setPaintingBusy(false)
    }
  }

  async function onPaintUndo() {
    if (!activeSculptId || !paintState?.can_undo || paintingBusy) return
    setPaintingBusy(true)
    try {
      const res = await api.sculptPaintUndo(activeSculptId)
      setPaintState(res.paint)
      onPartUpdated?.(res.part)
      setPaintStatus('Undid last paint stroke')
    } finally {
      setPaintingBusy(false)
    }
  }

  async function onPaintReset() {
    if (!activeSculptId || paintingBusy) return
    setPaintingBusy(true)
    try {
      const res = await api.sculptPaintReset(activeSculptId)
      setPaintState(res.paint)
      onPartUpdated?.(res.part)
      setPaintStatus('Reset paint to default colors')
    } finally {
      setPaintingBusy(false)
    }
  }

  const dim = stale > 0 || !!failed
  const view = (n: ViewName) => () => viewer.current?.setView(n)
  return (
    <section className={`vp${dim ? ' stale' : ''}${picking || paintActive ? ' picking' : ''}`} ref={ref} aria-label="3D view">
      <div className="vtools">
        {(hasDesign || hasSheet || hasPhotos) && onCanvasView && (
          <div className="grp" role="group" aria-label="Canvas view">
            <button type="button" aria-pressed={canvasView === 'model'} onClick={() => onCanvasView('model')}>Model</button>
            {hasDesign && (
              <button type="button" aria-pressed={canvasView === 'design'} onClick={() => onCanvasView('design')}>Design</button>
            )}
            {hasSheet && (
              <button type="button" aria-pressed={canvasView === 'sheet'} onClick={() => onCanvasView('sheet')} title="8-view 3D model verification sheet (Front, Back, Left, Right, Hero, Top, Bottom Z=0 & Specs)">3D Check</button>
            )}
            {hasPhotos && (
              <button type="button" aria-pressed={canvasView === 'photos'} onClick={() => onCanvasView('photos')}>Photos</button>
            )}
          </div>
        )}
        {canPaint && (
          <div className="grp" role="group" aria-label="3D Paint">
            <button type="button" aria-pressed={paintOpen} onClick={() => setPaintOpen((v) => !v)} title="Interactive 3D Smart Fill, drag Brush, and filament slot tools">
              Paint
            </button>
            {onAiPaint && activeSculptId && (
              <button
                type="button"
                aria-disabled={paintingBusy || aiPainting}
                onClick={() => { if (!paintingBusy && !aiPainting) onAiPaint(activeSculptId) }}
                title="Auto-paint 3D MMU3/AMS filament colors from all 4 orthographic views of the 2D Design Document"
              >
                {aiPainting ? 'Auto-Painting…' : 'Auto Paint'}
              </button>
            )}
          </div>
        )}
        <span className="spacer" />
        <div className="grp">
          <button type="button" onClick={view('iso')}>Iso</button><button type="button" onClick={view('front')}>Front</button>
          <button type="button" onClick={view('top')}>Top</button><button type="button" onClick={view('right')}>Right</button>
          <button type="button" onClick={() => viewer.current?.fit()}>Fit</button>
          <button type="button" aria-pressed={ortho} onClick={() => setOrtho(!ortho)}>Ortho</button>
        </div>
        <div className="grp" role="group" aria-label="Section">
          {(['X', 'Y', 'Z'] as const).map((a) => (
            <button type="button" key={a} aria-pressed={section === a} onClick={() => setSection(section === a ? null : a)}>Cut {a}</button>
          ))}
        </div>
      </div>
      {dim && (
        <div className={`banner${failed ? ' bad' : ''}`} role="status">
          <Icon name={failed ? 'fail' : 'bolt'} size={15} fill={failed ? 'none' : 'currentColor'} />
          <span>{failed ? `Update stopped: ${failed} · showing the last good part` : `Out of date · ${stale} to update · showing the last update`}</span>
          {stale > 0 && <button type="button" className="btn primary sm" onClick={onUpdate}>Update</button>}
        </div>
      )}
      {picking && <div className="pickhint">Picking {picking}: click on the part</div>}
      {paintActive && !picking && (
        <>
          <div className="pickhint">
            {paintTool === 'smart_fill'
              ? 'Smart Fill: click any eye, brow, button, or fur puff to fill up to its 3D groove (Shift+Wheel adjusts angle · Alt+Click picks slot)'
              : paintTool === 'brush'
                ? 'Brush: drag across the sculpt with automatic sub-triangle edge refinement (Shift+Wheel resizes · Alt+Click picks slot)'
                : paintTool === 'height_range'
                  ? 'Height Range: click or drag vertically to paint a razor-straight horizontal Z-band (Shift+Wheel adjusts band height)'
                  : paintTool === 'pick'
                    ? 'Eyedropper: click any surface on the 3D sculpt to select its filament slot'
                    : 'Bucket: click any connected colored region to swap its filament slot (drag to orbit)'}
          </div>
          <div
            ref={paintBarRef}
            className="paint-bar"
            role="toolbar"
            aria-label="3D Paint tools"
            {...({ focusgroup: 'toolbar wrap' } as Record<string, string>)}
          >
            <div className="paint-grp" role="group" aria-label="Paint mode">
              <button type="button" aria-pressed={paintTool === 'smart_fill'} onClick={() => setPaintTool('smart_fill')} title="1-click 3D valley & crease-guided smart fill">
                Smart Fill
              </button>
              <button type="button" aria-pressed={paintTool === 'brush'} onClick={() => setPaintTool('brush')} title="Adaptive sub-triangle 3D surface brush">
                Brush
              </button>
              <button type="button" aria-pressed={paintTool === 'height_range'} onClick={() => setPaintTool('height_range')} title="Horizontal Z-height band stripe & belt painter">
                Height
              </button>
              <button type="button" aria-pressed={paintTool === 'bucket'} onClick={() => setPaintTool('bucket')} title="Recolor an entire connected painted region">
                Bucket
              </button>
              <button type="button" aria-pressed={paintTool === 'pick'} onClick={() => setPaintTool('pick')} title="Eyedropper: pick filament slot from sculpt (or Alt+Click)">
                Pick
              </button>
            </div>
            <span className="paint-sep" role="separator" aria-orientation="vertical" />
            <div className="paint-grp swatches" role="group" aria-label="Filament slots">
              {slotNumbers.map((s) => {
                const col = palette[String(s)] ?? DEFAULT_PALETTE[String(s)]
                const h = col.replace('#', '')
                const lum = h.length === 6
                  ? 0.299 * parseInt(h.slice(0, 2), 16) + 0.587 * parseInt(h.slice(2, 4), 16) + 0.114 * parseInt(h.slice(4, 6), 16)
                  : 100
                const lightSwatch = lum > 175
                return (
                  <button
                    key={s}
                    type="button"
                    className={`swatch${lightSwatch ? ' light' : ''}`}
                    aria-pressed={paintSlot === s}
                    aria-label={`Extruder ${s} (${col})`}
                    title={`Extruder ${s} (${col})`}
                    style={{ '--sw': col } as React.CSSProperties}
                    onClick={() => setPaintSlot(s)}
                  >
                    {s}
                  </button>
                )
              })}
              {slotNumbers.length < 8 && (
                <button
                  type="button"
                  aria-label="Add filament slot"
                  title="Unlock next AMS/MMU filament slot (up to 8)"
                  onClick={() => {
                    const next = Math.min(8, slotNumbers.length + 1)
                    setExtraSlots(next)
                    setPaintSlot(next)
                  }}
                >
                  +
                </button>
              )}
              <label className="color-pick" htmlFor={colorPickerId} title={`Change Extruder ${paintSlot} color`}>
                <span className="sr-only">Extruder {paintSlot} color</span>
                <input
                  id={colorPickerId}
                  type="color"
                  value={activeHex}
                  onChange={(e) => onSlotColorChange(e.target.value)}
                />
              </label>
            </div>
            {(paintTool === 'smart_fill' || paintTool === 'brush' || paintTool === 'height_range') && (
              <>
                <span className="paint-sep" role="separator" aria-orientation="vertical" />
                <div
                  className="paint-slider-wrap"
                  role="group"
                  aria-label={paintTool === 'smart_fill' ? 'Crease angle' : paintTool === 'brush' ? 'Brush radius' : 'Height band'}
                >
                  <label htmlFor={sliderId}>
                    {paintTool === 'smart_fill'
                      ? `Crease ${creaseDeg}°`
                      : paintTool === 'brush'
                        ? `Size ${radiusMm.toFixed(1)} mm`
                        : `Band ${bandMm.toFixed(1)} mm`}
                  </label>
                  <input
                    id={sliderId}
                    className="paint-slider"
                    type="range"
                    min={paintTool === 'smart_fill' ? 10 : paintTool === 'brush' ? 0.5 : 1.0}
                    max={paintTool === 'smart_fill' ? 60 : paintTool === 'brush' ? 18 : 30}
                    step={paintTool === 'smart_fill' ? 2 : 0.5}
                    value={paintTool === 'smart_fill' ? creaseDeg : paintTool === 'brush' ? radiusMm : bandMm}
                    aria-valuetext={
                      paintTool === 'smart_fill'
                        ? `${creaseDeg} degrees`
                        : paintTool === 'brush'
                          ? `${radiusMm.toFixed(1)} millimetres`
                          : `${bandMm.toFixed(1)} millimetres`
                    }
                    onChange={(e) => {
                      const v = parseFloat(e.target.value)
                      if (paintTool === 'smart_fill') setCreaseDeg(v)
                      else if (paintTool === 'brush') setRadiusMm(v)
                      else setBandMm(v)
                    }}
                  />
                  {(paintTool === 'brush' || paintTool === 'height_range') && (
                    <button
                      type="button"
                      aria-pressed={sameColorOnly}
                      onClick={() => setSameColorOnly((prev) => !prev)}
                      title="Edge Lock: paint only within the starting filament color without spilling across existing color borders"
                    >
                      Edge Lock
                    </button>
                  )}
                </div>
              </>
            )}
            <span className="paint-sep" role="separator" aria-orientation="vertical" />
            <div className="paint-grp" role="group" aria-label="Paint actions">
              <button
                type="button"
                aria-disabled={paintingBusy || aiPainting}
                onClick={() => { if (!paintingBusy && !aiPainting) onPaintGapFill() }}
                title="Gap Fill: absorb tiny isolated color speckles & micro-slivers across the sculpt to eliminate wasteful filament swaps"
              >
                Gap Fill
              </button>
              <button
                type="button"
                aria-disabled={paintingBusy || aiPainting}
                onClick={() => { if (!paintingBusy && !aiPainting) onPaintSmoothSeams() }}
                title="Smooth Seams: cut exact watertight vector contours along all color borders to eliminate staircase sawtooths"
              >
                Smooth Seams
              </button>
              <button
                type="button"
                aria-disabled={!paintState?.can_undo || paintingBusy || aiPainting}
                onClick={() => { if (!aiPainting) onPaintUndo() }}
                title="Undo last paint stroke"
              >
                Undo
              </button>
              <button
                type="button"
                aria-disabled={paintingBusy || aiPainting}
                onClick={() => { if (!aiPainting) onPaintReset() }}
                title="Reset to automatic colors"
              >
                Reset
              </button>
              {onAiPaint && activeSculptId && (
                <button
                  type="button"
                  aria-disabled={paintingBusy || aiPainting}
                  onClick={() => { if (!paintingBusy && !aiPainting) onAiPaint(activeSculptId) }}
                  title="Geometry-conditioned 3D Auto-Paint (Hunyuan3D-Paint + Sub-Triangle UV Contour Split + Exact Graph-Cut)"
                >
                  {aiPainting ? 'Auto-Painting…' : 'Auto 3D Paint'}
                </button>
              )}
            </div>
          </div>
          <p className={paintStatus ? 'paint-status-pill' : 'sr-only'} role="status">{paintStatus}</p>
        </>
      )}
      {!plateMode && part && !part.bodies.length && !references.length && <div className="empty">Nothing built yet: start with a sketch, then extrude it — or ask the AI.</div>}
      {children}
      <div className="vinfo">{plateMode
        ? (plate ? `Plate ${plate.plate} · ${plate.objects.length} object${plate.objects.length === 1 ? '' : 's'}` : <span className="spin-row"><Spinner size={12} decorative /> Laying out…</span>)
        : (() => {
            if (!part) return ''
            const bbs = part.bodies.map((b) => b.mesh).filter((m) => m?.bbox_min && m?.bbox_max)
            let dims = ''
            if (bbs.length) {
              const mn = [0, 1, 2].map((i) => Math.min(...bbs.map((m) => m.bbox_min[i])))
              const mx = [0, 1, 2].map((i) => Math.max(...bbs.map((m) => m.bbox_max[i])))
              dims = `${(mx[0] - mn[0]).toFixed(0)} × ${(mx[1] - mn[1]).toFixed(0)} × ${(mx[2] - mn[2]).toFixed(0)} mm · `
            }
            return `${dims}${(part.volume / 1000).toFixed(1)} cm³ · ${(part.mass * 1000).toFixed(0)} g solid`
          })()}</div>
    </section>
  )
}
