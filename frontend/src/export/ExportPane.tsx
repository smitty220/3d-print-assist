// Color & Export: the printer, the filament palette (one per printer slot), which filament each body prints in,
// the variants table (sizes) and colorways (colour sets), the print checks, and the files: one now, or every
// variant in every colorway in one zip.
import { useEffect, useId, useRef, useState } from 'react'
import type { Checks, Colorway, DoctorAction, DoctorReport, Finding, FontInfo, Op, PartState, Printer, SculptPrintEstimate, SlicerInfo, Tree, Variant } from '../api'
import { api } from '../api'
import { Icon } from '../ui/icons'
import { Spinner } from '../ui/Spinner'
import { PrintDoctor } from './PrintDoctor'

interface Props {
  tree: Tree
  checks: Checks | null
  doctor: DoctorReport | null
  doctorBusyId: string | null
  doctorMessage: string | null
  onRunDoctorAction: (action: DoctorAction) => void
  onFixAllSafe: () => void
  onRefreshDoctor: () => void
  onOpenDesign?: (conceptId?: string) => void
  onOpen3dCheck?: () => void
  onUndo?: () => void
  printers: Printer[]
  printer: string
  onPrinter: (id: string) => void
  slicers: SlicerInfo[]
  slicer: string
  onSlicer: (id: string) => void
  onAddPrinter?: (p: { name: string; bed: [number, number, number]; nozzle_dia: number; slots: number }) => Promise<void>
  onOps: (ops: Op[], message: string) => void
  preview: string | null // the colorway shown in the view
  onPreview: (id: string | null) => void
  onError: (msg: string) => void
  onFixCheck?: (finding: Finding) => void
  aiBusy?: boolean
  fixingCheckKey?: string | null
  fonts?: FontInfo[]
  partRev?: number
  onSculptUpdated?: (part?: PartState) => void
}

const MARK = { ok: ['ok', 'var(--ok)'], warn: ['warn', 'var(--warn)'], fail: ['fail', 'var(--bad)'] } as const
const CHANGER_LABEL: Record<SculptPrintEstimate['changer'], string> = {
  single: 'Single extruder',
  mmu: 'MMU3',
  ams: 'AMS',
  toolchanger: 'Toolchanger',
}
const DEFAULT_FONTS = ['Bebas Neue', 'Lato', 'Marcellus', 'Space Mono', 'Pacifico', 'Allerta Stencil']
type Fmt = '3mf' | 'stl' | 'step'

function formatDuration(sec: number): string {
  const m = Math.max(1, Math.round(sec / 60))
  if (m < 60) return `${m}m`
  const h = Math.floor(m / 60)
  const rem = m % 60
  return rem ? `${h}h ${rem}m` : `${h}h`
}

/** A colour swatch that commits when the picker closes, not on every drag step. */
function ColorInput({ value, label, onCommit }: { value: string; label: string; onCommit: (c: string) => void }) {
  const ref = useRef<HTMLInputElement>(null)
  const commit = useRef(onCommit)
  useEffect(() => { commit.current = onCommit })
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const on = () => { if (el.value !== value) commit.current(el.value) }
    el.addEventListener('change', on)
    return () => el.removeEventListener('change', on)
  }, [value])
  return <input ref={ref} type="color" className="swatch-in" aria-label={label} defaultValue={value} key={value} />
}

/** A text box that commits on blur or Enter. */
function Field({ value, label, onCommit, placeholder, className }: { value: string; label: string; onCommit: (v: string) => void; placeholder?: string; className?: string }) {
  return (
    <input aria-label={label} className={className} defaultValue={value} key={value} placeholder={placeholder} spellCheck={false}
      onBlur={(e) => { if (e.target.value !== value) onCommit(e.target.value) }}
      onKeyDown={(e) => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur() }} />
  )
}

export function ExportPane({
  tree,
  checks,
  doctor,
  doctorBusyId,
  doctorMessage,
  onRunDoctorAction,
  onFixAllSafe,
  onRefreshDoctor,
  onOpenDesign,
  onOpen3dCheck,
  onUndo,
  printers,
  printer,
  onPrinter,
  slicers,
  slicer,
  onSlicer,
  onAddPrinter,
  onOps,
  preview,
  onPreview,
  onError,
  onFixCheck,
  aiBusy,
  fixingCheckKey,
  fonts = [],
  partRev = 0,
  onSculptUpdated,
}: Props) {
  const why = tree.stale ? 'Update the model first' : tree.failed ? 'A feature failed: fix it first' : null
  const prof = printers.find((p) => p.id === printer)
  const slots = prof ? prof.nozzles.reduce((n, z) => n + z.slots, 0) : 4
  const free = Array.from({ length: slots }, (_, i) => i + 1).find((s) => !tree.filaments.some((f) => f.slot === s))
  const [fmt, setFmt] = useState<Fmt>('3mf')
  const [busy, setBusy] = useState(false)
  const [sendMenu, setSendMenu] = useState(false)
  const [sending, setSending] = useState<string | null>(null)
  const activeSlicer = slicers.find((s) => s.id === slicer) ?? slicers.find((s) => s.installed) ?? slicers[0]
  const anySlicerInstalled = slicers.some((s) => s.installed)

  // Character Mode sculpt estimator, palette & finishing state
  const sculpts = tree.sculpts ?? []
  const hasSculpts = sculpts.length > 0
  const isSculptOnly = hasSculpts && tree.features.length === 0 && tree.sketches.length === 0 && tree.params.length === 0
  const [selectedSculptId, setSelectedSculptId] = useState<string>(sculpts[0]?.id ?? '')
  const activeSculpt = sculpts.find((s) => s.id === selectedSculptId) ?? sculpts[0] ?? null
  const [infillPct, setInfillPct] = useState<number>(15)
  const [pricePerKg, setPricePerKg] = useState<number>(25)
  const [estimate, setEstimate] = useState<SculptPrintEstimate | null>(null)
  const [estLoading, setEstLoading] = useState(false)
  const [estNonce, setEstNonce] = useState(0)
  const [sculptBusy, setSculptBusy] = useState(false)
  const [sculptMsg, setSculptMsg] = useState<string | null>(null)
  const [baseTextDraft, setBaseTextDraft] = useState<string>(activeSculpt?.prep.base_text ?? '')
  const infillId = useId()
  const priceId = useId()
  const heightId = useId()
  const nameplateId = useId()
  const fontId = useId()
  const textSlotId = useId()
  const keychainId = useId()
  const hollowId = useId()

  useEffect(() => {
    setBaseTextDraft(activeSculpt?.prep.base_text ?? '')
  }, [activeSculpt?.id, activeSculpt?.prep.base_text])

  useEffect(() => {
    if (!activeSculpt) {
      setEstimate(null)
      return
    }
    let live = true
    setEstLoading(true)
    api
      .sculptEstimate(activeSculpt.id, { infill_pct: infillPct, price_per_kg: pricePerKg })
      .then((res) => { if (live) setEstimate(res) })
      .catch(() => {})
      .finally(() => { if (live) setEstLoading(false) })
    return () => { live = false }
  }, [activeSculpt?.id, tree.rev, partRev, printer, infillPct, pricePerKg, estNonce])

  async function onSculptSlotColor(slot: number, nextHex: string) {
    if (!activeSculpt || sculptBusy) return
    setSculptBusy(true)
    try {
      const res = await api.sculptPaintPalette(activeSculpt.id, { [String(slot)]: nextHex })
      setSculptMsg(`Updated Slot ${slot} colour to ${nextHex}`)
      onSculptUpdated?.(res.part)
      setEstNonce((n) => n + 1)
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e))
    } finally {
      setSculptBusy(false)
    }
  }

  async function onMergeSculptSlot(fromSlot: number, toSlot: number) {
    if (!activeSculpt || sculptBusy || fromSlot === toSlot) return
    setSculptBusy(true)
    try {
      const res = await api.sculptPaintStroke(activeSculpt.id, {
        mode: 'merge',
        from_filament: fromSlot,
        filament: toSlot,
      })
      const n = res.paint.painted_triangles ?? 0
      setSculptMsg(`Merged Slot ${fromSlot} → Slot ${toSlot} (${n.toLocaleString()} faces · undoable in Paint)`)
      onSculptUpdated?.(res.part)
      setEstNonce((x) => x + 1)
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e))
    } finally {
      setSculptBusy(false)
    }
  }

  async function patchSculptPrep(patch: Record<string, unknown>, message: string) {
    if (!activeSculpt || sculptBusy) return
    setSculptBusy(true)
    try {
      await api.updateSculptPrep(activeSculpt.id, patch)
      setSculptMsg(message)
      onSculptUpdated?.()
      setEstNonce((x) => x + 1)
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e))
    } finally {
      setSculptBusy(false)
    }
  }

  const fontNames = fonts.length > 0 ? fonts.map((f) => f.name) : DEFAULT_FONTS
  const exportFmts = isSculptOnly ? (['3mf', 'stl'] as const) : (['3mf', 'stl', 'step'] as const)

  async function sendOrDownload(s: SlicerInfo) {
    if (!anySlicerInstalled) {
      const a = document.createElement('a')
      a.href = api.exportUrl('3mf')
      a.download = ''
      a.click()
      return
    }
    setSending(s.name)
    try {
      await api.sendToSlicer(s.id, '3mf')
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e))
    } finally {
      setSending(null)
    }
  }
  const [addingPrinter, setAddingPrinter] = useState(false)
  const [pName, setPName] = useState('')
  const [pX, setPX] = useState('256')
  const [pY, setPY] = useState('256')
  const [pZ, setPZ] = useState('256')
  const [pNozzle, setPNozzle] = useState('0.4')
  const [pSlots, setPSlots] = useState('1')
  const count = Math.max(tree.variants.length, 1) * Math.max(tree.colorways.length, 1)

  async function batch() {
    setBusy(true)
    try {
      const { blob, name } = await api.exportBatch(fmt)
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = name
      a.click()
      setTimeout(() => URL.revokeObjectURL(url), 5000)
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const instantFixForCheck = (code: string): DoctorAction | null => {
    if (!doctor) return null
    for (const iss of doctor.issues) {
      if (iss.code === code) {
        const inst = iss.actions.find((a) => a.kind === 'instant')
        if (inst) return inst
      }
    }
    return null
  }

  return (
    <div className="exportpane">
      <PrintDoctor
        doctor={doctor}
        rev={tree.rev}
        busyActionId={doctorBusyId}
        lastMessage={doctorMessage}
        canUndo={Boolean(tree.undo)}
        aiBusy={aiBusy}
        onRunFix={onRunDoctorAction}
        onFixAllSafe={onFixAllSafe}
        onOpenDesign={onOpenDesign}
        onOpen3dCheck={onOpen3dCheck}
        onUndo={onUndo}
        onRefresh={onRefreshDoctor}
      />

      <h2>Printer</h2>
      <div className="xfield">
        <select aria-label="Printer profile" value={printer} onChange={(e) => onPrinter(e.target.value)}>
          {printers.map((p) => <option key={p.id} value={p.id}>{p.name} · {p.bed.join(' × ')} mm · {p.nozzles.reduce((n, z) => n + z.slots, 0)} slots</option>)}
        </select>
        {onAddPrinter && !addingPrinter && (
          <button className="btn sm" type="button" onClick={() => setAddingPrinter(true)}>+ Custom printer</button>
        )}
        {onAddPrinter && addingPrinter && (
          <div className="xfield" style={{ gap: 6, padding: 8, border: '1px solid var(--line)', borderRadius: 6, background: 'var(--panel-2)' }}>
            <input aria-label="Custom printer name" placeholder="Printer name (e.g. Prusa XL)" value={pName} onChange={(e) => setPName(e.target.value)} />
            <div className="row" style={{ gap: 4 }}>
              <input aria-label="Bed X (mm)" type="number" min={10} placeholder="X" value={pX} onChange={(e) => setPX(e.target.value)} style={{ width: '100%' }} />
              <input aria-label="Bed Y (mm)" type="number" min={10} placeholder="Y" value={pY} onChange={(e) => setPY(e.target.value)} style={{ width: '100%' }} />
              <input aria-label="Bed Z (mm)" type="number" min={10} placeholder="Z" value={pZ} onChange={(e) => setPZ(e.target.value)} style={{ width: '100%' }} />
            </div>
            <div className="row" style={{ gap: 4 }}>
              <input aria-label="Nozzle diameter (mm)" type="number" step="0.05" min={0.1} placeholder="Nozzle mm" value={pNozzle} onChange={(e) => setPNozzle(e.target.value)} style={{ width: '100%' }} />
              <input aria-label="Filament slots" type="number" min={1} max={16} placeholder="Slots" value={pSlots} onChange={(e) => setPSlots(e.target.value)} style={{ width: '100%' }} />
            </div>
            <div className="row" style={{ gap: 6 }}>
              <button className="btn sm primary" type="button" onClick={async () => {
                const x = Number(pX), y = Number(pY), z = Number(pZ), dia = Number(pNozzle), s = Number(pSlots)
                if (!pName.trim() || !(x > 0 && y > 0 && z > 0 && dia > 0 && s >= 1)) {
                  onError('Enter a printer name, positive bed dimensions, nozzle size, and slots >= 1.')
                  return
                }
                await onAddPrinter({ name: pName.trim(), bed: [x, y, z], nozzle_dia: dia, slots: s })
                setAddingPrinter(false); setPName('')
              }}>Save</button>
              <button className="btn sm" type="button" onClick={() => setAddingPrinter(false)}>Cancel</button>
            </div>
          </div>
        )}
      </div>

      {activeSculpt && (
        <section className="est-card" aria-label="Print Estimate and Sculpt Palette">
          <div className="est-head">
            <h2>Print Estimate &amp; Palette</h2>
            {estimate && <span className="est-badge">{CHANGER_LABEL[estimate.changer]} · {slots} slots</span>}
          </div>
          {sculpts.length > 1 && (
            <select
              aria-label="Select sculpt"
              value={activeSculpt.id}
              onChange={(e) => setSelectedSculptId(e.target.value)}
            >
              {sculpts.map((s) => <option key={s.id} value={s.id}>{s.id} · {s.name}</option>)}
            </select>
          )}
          <div className="est-controls">
            <div className="est-ctrl">
              <label htmlFor={infillId}>Infill</label>
              <select id={infillId} value={infillPct} onChange={(e) => setInfillPct(Number(e.target.value))}>
                {[10, 15, 20, 30, 100].map((p) => <option key={p} value={p}>{p}%</option>)}
              </select>
            </div>
            <div className="est-ctrl">
              <label htmlFor={priceId}>Spool $/kg</label>
              <input
                id={priceId}
                type="number"
                min={0}
                max={300}
                step={1}
                value={pricePerKg}
                onChange={(e) => setPricePerKg(Math.max(0, Number(e.target.value) || 0))}
              />
            </div>
            {estLoading && <Spinner size={12} decorative />}
          </div>
          {estimate && (
            <>
              <div className="est-kpis">
                <div className="est-kpi" title={`Model ${estimate.model_g} g + Purge ${estimate.purge_g} g (Solid: ${estimate.solid_g} g)`}>
                  <span className="est-kpi-lbl">Filament</span>
                  <b>{estimate.total_g.toFixed(0)} g</b>
                  <span className="est-kpi-sub">{estimate.model_g.toFixed(0)}g + {estimate.purge_g.toFixed(0)}g purge</span>
                </div>
                <div className="est-kpi" title={`${estimate.swaps.toLocaleString()} filament changes across ${estimate.layers} layers`}>
                  <span className="est-kpi-lbl">Swaps</span>
                  <b>{estimate.swaps.toLocaleString()}</b>
                  <span className="est-kpi-sub">{estimate.layers} layers</span>
                </div>
                <div className="est-kpi">
                  <span className="est-kpi-lbl">Est. Time</span>
                  <b>{formatDuration(estimate.time_s)}</b>
                  <span className="est-kpi-sub">{estimate.multicolor_layers} multi-color</span>
                </div>
                <div className="est-kpi">
                  <span className="est-kpi-lbl">Est. Cost</span>
                  <b>${estimate.cost.toFixed(2)}</b>
                  <span className="est-kpi-sub">${estimate.assumptions.price_per_kg}/kg</span>
                </div>
              </div>

              {estimate.slots.length > slots && (
                <div className="dmsg warn est-warn" role="alert">
                  <Icon name="warn" size={13} color="var(--warn)" width={2.2} />
                  <span>
                    Uses <b>{estimate.slots.length} colours</b>, but {prof?.name ?? 'this printer'} has <b>{slots}</b> slot{slots === 1 ? '' : 's'}. Merge an accent below to fit.
                  </span>
                </div>
              )}

              <ul className="est-slots" role="list" aria-label="Active sculpt colours">
                {estimate.slots.map((sl) => (
                  <li key={sl.slot} className="est-slot-row">
                    <div className="est-slot-top">
                      <span className="slot" title={`Slot ${sl.slot}`}>{sl.slot}</span>
                      <ColorInput
                        value={sl.color}
                        label={`Sculpt slot ${sl.slot} colour`}
                        onCommit={(c) => onSculptSlotColor(sl.slot, c)}
                      />
                      <b className="est-slot-pct">{sl.surface_pct.toFixed(1)}% · {(sl.grams + sl.purge_grams).toFixed(0)}g</b>
                      {estimate.slots.length > 1 && (
                        <select
                          className="est-merge-sel"
                          aria-label={`Merge slot ${sl.slot} into another colour`}
                          disabled={sculptBusy}
                          value=""
                          title={
                            sl.swaps_saved_if_removed > 0
                              ? `Merging Slot ${sl.slot} saves ~${sl.swaps_saved_if_removed} swaps (~${sl.purge_g_saved_if_removed.toFixed(0)} g purge)`
                              : `Merge all Slot ${sl.slot} triangles into another slot`
                          }
                          onChange={(e) => {
                            const target = Number(e.target.value)
                            if (target > 0 && target !== sl.slot) onMergeSculptSlot(sl.slot, target)
                          }}
                        >
                          <option value="">
                            {sl.purge_g_saved_if_removed >= 5 ? `Merge (−${sl.purge_g_saved_if_removed.toFixed(0)}g)` : 'Merge…'}
                          </option>
                          {estimate.slots
                            .filter((other) => other.slot !== sl.slot)
                            .map((other) => (
                              <option key={other.slot} value={other.slot}>
                                → Slot {other.slot} ({other.surface_pct.toFixed(0)}%)
                              </option>
                            ))}
                        </select>
                      )}
                    </div>
                    <div className="est-slot-sub nm">
                      {sl.grams.toFixed(1)}g model{sl.purge_grams > 0 ? ` + ${sl.purge_grams.toFixed(1)}g purge` : ''} · {sl.layers} layers
                    </div>
                  </li>
                ))}
              </ul>

              {estimate.tips.length > 0 && (
                <ul className="est-tips" role="list">
                  {estimate.tips.map((tip, i) => <li key={i}>{tip}</li>)}
                </ul>
              )}
            </>
          )}
          <div className="est-live" role="status" aria-live="polite">
            {sculptMsg && <span className="nm">{sculptMsg}</span>}
          </div>
        </section>
      )}

      {activeSculpt && (
        <section className="finish-card" aria-label="Character Finishing and Display Base">
          <div className="est-head">
            <h2>Finishing &amp; Display Base</h2>
            {sculptBusy && <Spinner size={12} decorative />}
          </div>
          <div className="finish-row">
            <label htmlFor={heightId}>Height (mm)</label>
            <div className="finish-presets" role="group" aria-label="Target height presets">
              {[80, 120, 150, 180].map((h) => (
                <button
                  key={h}
                  type="button"
                  className="btn sm"
                  aria-pressed={Math.round(activeSculpt.prep.target_height_mm) === h}
                  disabled={sculptBusy}
                  onClick={() => patchSculptPrep({ target_height_mm: h }, `Scaled ${activeSculpt.name} to ${h} mm tall`)}
                >
                  {h}
                </button>
              ))}
              <input
                id={heightId}
                className="finish-num"
                type="number"
                min={20}
                max={350}
                step={5}
                key={`${activeSculpt.id}-${activeSculpt.prep.target_height_mm}`}
                defaultValue={Math.round(activeSculpt.prep.target_height_mm || 80)}
                disabled={sculptBusy}
                onBlur={(e) => {
                  const v = Number(e.target.value)
                  if (v >= 15 && Math.abs(v - activeSculpt.prep.target_height_mm) >= 0.5) {
                    patchSculptPrep({ target_height_mm: v }, `Scaled ${activeSculpt.name} to ${v} mm tall`)
                  }
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.nativeEvent.isComposing) (e.target as HTMLInputElement).blur()
                }}
              />
            </div>
          </div>

          <div className="finish-row">
            <span>Display base</span>
            <div className="finish-seg" role="group" aria-label="Display base style">
              {(['none', 'round', 'oval', 'square'] as const).map((st) => (
                <button
                  key={st}
                  type="button"
                  className="btn sm"
                  aria-pressed={activeSculpt.prep.base_style === st}
                  disabled={sculptBusy}
                  onClick={() =>
                    patchSculptPrep(
                      { base_style: st, ...(st !== 'none' && activeSculpt.prep.base_height_mm < 2 ? { base_height_mm: 3.0 } : {}) },
                      st === 'none' ? 'Removed display base' : `Added ${st} display base`,
                    )
                  }
                >
                  {st === 'none' ? 'None' : st[0].toUpperCase() + st.slice(1)}
                </button>
              ))}
            </div>
          </div>

          {activeSculpt.prep.base_style !== 'none' && (
            <div className="nameplate-box">
              <div className="finish-field">
                <label htmlFor={nameplateId}>Nameplate text</label>
                <div className="row" style={{ gap: 4 }}>
                  <input
                    id={nameplateId}
                    type="text"
                    maxLength={28}
                    placeholder="e.g. GRINCH 2026"
                    value={baseTextDraft}
                    disabled={sculptBusy}
                    onChange={(e) => setBaseTextDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && !e.nativeEvent.isComposing) {
                        e.preventDefault()
                        patchSculptPrep(
                          { base_text: baseTextDraft.trim() },
                          baseTextDraft.trim() ? `Updated nameplate to "${baseTextDraft.trim()}"` : 'Cleared nameplate text',
                        )
                      }
                    }}
                  />
                  <button
                    type="button"
                    className="btn sm primary"
                    disabled={sculptBusy || baseTextDraft.trim() === (activeSculpt.prep.base_text ?? '').trim()}
                    onClick={() =>
                      patchSculptPrep(
                        { base_text: baseTextDraft.trim() },
                        baseTextDraft.trim() ? `Updated nameplate to "${baseTextDraft.trim()}"` : 'Cleared nameplate text',
                      )
                    }
                  >
                    Apply
                  </button>
                </div>
              </div>
              <div className="finish-row">
                <span>Lettering</span>
                <div className="finish-seg" role="group" aria-label="Nameplate lettering style">
                  {([
                    ['emboss', 'Raised'],
                    ['deboss', 'Engraved'],
                    ['inlay', 'Color Inlay'],
                  ] as const).map(([val, lbl]) => (
                    <button
                      key={val}
                      type="button"
                      className="btn sm"
                      aria-pressed={(activeSculpt.prep.base_text_style ?? 'emboss') === val}
                      disabled={sculptBusy}
                      onClick={() => patchSculptPrep({ base_text_style: val }, `Set nameplate style to ${lbl}`)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
              <div className="nameplate-grid">
                <div className="finish-field">
                  <label htmlFor={fontId}>Font</label>
                  <select
                    id={fontId}
                    value={activeSculpt.prep.base_text_font || fontNames[0] || 'Bebas Neue'}
                    disabled={sculptBusy}
                    onChange={(e) => patchSculptPrep({ base_text_font: e.target.value }, `Set nameplate font to ${e.target.value}`)}
                  >
                    {fontNames.map((fn) => <option key={fn} value={fn}>{fn}</option>)}
                  </select>
                </div>
                <div className="finish-field">
                  <label htmlFor={textSlotId}>Text colour</label>
                  <select
                    id={textSlotId}
                    value={activeSculpt.prep.base_text_slot ?? 2}
                    disabled={sculptBusy}
                    onChange={(e) => patchSculptPrep({ base_text_slot: Number(e.target.value) }, `Set nameplate text to Slot ${e.target.value}`)}
                  >
                    {Array.from({ length: Math.max(slots, estimate?.slots.length ?? 2, 2) }, (_, i) => i + 1).map((sl) => (
                      <option key={sl} value={sl}>Slot {sl}</option>
                    ))}
                  </select>
                </div>
              </div>
            </div>
          )}

          <div className="finish-checks">
            <label className="finish-chk" htmlFor={keychainId}>
              <input
                id={keychainId}
                type="checkbox"
                checked={Boolean(activeSculpt.prep.keychain_loop)}
                disabled={sculptBusy}
                onChange={(e) => patchSculptPrep({ keychain_loop: e.target.checked }, e.target.checked ? 'Added keychain loop' : 'Removed keychain loop')}
              />
              <span>Keychain loop</span>
            </label>
            <label className="finish-chk" htmlFor={hollowId}>
              <input
                id={hollowId}
                type="checkbox"
                checked={Boolean(activeSculpt.prep.hollow_cavity)}
                disabled={sculptBusy}
                onChange={(e) => patchSculptPrep({ hollow_cavity: e.target.checked }, e.target.checked ? 'Enabled hollow cavity' : 'Disabled hollow cavity')}
              />
              <span>Hollow cavity</span>
            </label>
          </div>
        </section>
      )}

      {!isSculptOnly && (
        <>
          <h2>Filaments</h2>
          <ul className="palette">
            {tree.filaments.map((f) => (
              <li key={f.slot}>
                <span className="slot" title={`Slot ${f.slot}`}>{f.slot}</span>
                <ColorInput value={f.color} label={`Slot ${f.slot} colour`} onCommit={(c) => onOps([{ op: 'set_filament', slot: f.slot, color: c }], `Slot ${f.slot} colour`)} />
                <Field className="grow" value={f.name} label={`Slot ${f.slot} name`} placeholder="name (Matte Black)"
                  onCommit={(v) => onOps([{ op: 'set_filament', slot: f.slot, name: v }], `Name slot ${f.slot}`)} />
                <Field className="mat" value={f.material} label={`Slot ${f.slot} material`}
                  onCommit={(v) => onOps([{ op: 'set_filament', slot: f.slot, material: v }], `Slot ${f.slot} material`)} />
                {prof && prof.nozzles.length > 1 && (
                  <select aria-label={`Slot ${f.slot} nozzle`} value={f.nozzle} onChange={(e) => onOps([{ op: 'set_filament', slot: f.slot, nozzle: Number(e.target.value) }], `Slot ${f.slot} nozzle`)}>
                    {prof.nozzles.map((_, i) => <option key={i} value={i}>{i === 0 ? 'Left' : i === 1 ? 'Right' : `Nozzle ${i + 1}`}</option>)}
                  </select>
                )}
                <button className="x" aria-label={`Remove slot ${f.slot}`} onClick={() => onOps([{ op: 'delete_filament', slot: f.slot }], `Remove slot ${f.slot}`)}>×</button>
              </li>
            ))}
          </ul>
          {free != null
            ? <button className="btn sm" onClick={() => onOps([{ op: 'set_filament', slot: free, color: free === 1 ? '#1a1a1a' : '#c9a227' }], `Add filament slot ${free}`)}>+ Filament (slot {free})</button>
            : <p className="note">All {slots} slots of the {prof?.name ?? 'printer'} are used.</p>}

          <h2>Bodies</h2>
          <ul className="palette">
            {tree.bodies.map((b) => (
              <li key={b.id}>
                <span className="sw" style={{ background: b.color ?? 'var(--body)' }} />
                <Field className="grow" value={b.name} label={`${b.id} name`} onCommit={(v) => onOps([{ op: 'edit_body', id: b.id, name: v }], `Rename ${b.id}`)} />
                <select aria-label={`${b.name} filament`} value={b.filament ?? ''}
                  onChange={(e) => onOps([{ op: 'edit_body', id: b.id, filament: e.target.value ? Number(e.target.value) : null }], `${b.name} filament`)}>
                  <option value="">no filament</option>
                  {tree.filaments.map((f) => <option key={f.slot} value={f.slot}>{f.slot} · {f.name || f.color}</option>)}
                </select>
              </li>
            ))}
          </ul>
          {tree.bodies.length === 1 && <p className="note">One body prints in one colour. Split it, inlay text, or add a body to print in more.</p>}

          <h2>Variants</h2>
          {tree.variants.map((v) => <VariantCard key={v.id} v={v} tree={tree} onOps={onOps} />)}
          <button className="btn sm" onClick={() => onOps([{ op: 'set_variant', name: `Variant ${tree.variants.length + 1}` }], 'Add variant')}
            disabled={!tree.params.length} title={tree.params.length ? undefined : 'Add parameters first: a variant changes their values'}>+ Variant</button>

          <h2>Colorways</h2>
          {tree.colorways.map((c) => <ColorwayCard key={c.id} c={c} tree={tree} onOps={onOps} shown={preview === c.id} onPreview={onPreview} />)}
          <button className="btn sm" disabled={!tree.filaments.length} title={tree.filaments.length ? undefined : 'Add filaments first'}
            onClick={() => onOps([{ op: 'set_colorway', name: `Colorway ${tree.colorways.length + 1}` }], 'Add colorway')}>+ Colorway</button>
        </>
      )}

      <h2>Print checks</h2>
      {checks?.stale && <p className="note">These are for the last update.</p>}
      <ul className="checks" role="list">
        {(checks?.part ?? []).map((f, i) => {
          const needsFix = f.status !== 'ok'
          const key = `${f.code}:${f.title}`
          const isFixing = Boolean(aiBusy && fixingCheckKey === key)
          const instantFix = needsFix ? instantFixForCheck(f.code) : null
          const instantKey = instantFix ? `${instantFix.id}:${instantFix.target_id}` : ''
          const instantRunning = Boolean(instantFix && doctorBusyId === instantKey)
          return (
            <li key={`${f.code}-${i}`} className={`check-item ${f.status}`}>
              <Icon name={MARK[f.status][0]} size={14} color={MARK[f.status][1]} width={2} />
              <div className="check-body">
                <div className="check-head">
                  <b>{f.title}</b>
                  {needsFix && (
                    <span className="check-head-acts">
                      {instantFix && (
                        <button
                          type="button"
                          className="btn sm doctor-act-btn instant"
                          disabled={Boolean(doctorBusyId)}
                          aria-label={`${instantFix.label}: ${f.title}`}
                          title={instantFix.summary}
                          onClick={() => onRunDoctorAction(instantFix)}
                        >
                          {instantRunning ? <Spinner size={11} decorative /> : <Icon name="bolt" size={11} width={2.2} />}
                          <span>{instantRunning ? 'Fixing…' : instantFix.label}</span>
                        </button>
                      )}
                      {onFixCheck && (
                        <button
                          type="button"
                          className={`btn sm fix-check-btn ${f.status}`}
                          disabled={Boolean(aiBusy)}
                          aria-label={`Ask AI to fix ${f.title}`}
                          title={aiBusy ? 'AI is currently working…' : `Prompt AI to fix ${f.title}`}
                          onClick={() => onFixCheck(f)}
                        >
                          {isFixing ? <Spinner size={11} decorative /> : <Icon name="wrench" size={11} width={2} />}
                          <span>{isFixing ? 'Fixing…' : instantFix ? 'Ask AI' : 'Fix It'}</span>
                        </button>
                      )}
                    </span>
                  )}
                </div>
                <div className="nm">{f.detail}</div>
              </div>
            </li>
          )
        })}
        {!checks?.part.length && <li className="nm">Nothing built yet.</li>}
      </ul>

      <h2>Export</h2>
      {why && <p className="dmsg stale">{why}</p>}
      {!!tree.print_layout?.items && (
        <p className="note">3MF exports the {tree.print_layout.plates} print plates (see the Plates tab); STL and STEP stay assembled.</p>
      )}
      <div className="exports">
        {exportFmts.map((f) => (
          why ? <button key={f} className="btn" disabled>{f.toUpperCase()}</button>
            : <a key={f} className={`btn${f === '3mf' ? ' primary' : ''}`} href={api.exportUrl(f)} download>{f.toUpperCase()}</a>
        ))}
      </div>
      <div className="fmenu" style={{ marginTop: 6 }}>
        <div className="row" style={{ gap: 4 }}>
          <button
            type="button"
            className="btn"
            style={{ flex: 1 }}
            disabled={!!why || !!sending || (anySlicerInstalled && !activeSlicer?.installed)}
            title={!anySlicerInstalled
              ? `Download 3MF for ${activeSlicer?.name ?? 'slicer'} (headless server)`
              : activeSlicer?.installed ? `Export 3MF and open in ${activeSlicer.name}` : `${activeSlicer?.name ?? 'Slicer'} not found in /Applications`}
            onClick={() => activeSlicer && (setSendMenu(false), sendOrDownload(activeSlicer))}
          >
            {sending && <Spinner size={13} decorative />}
            {sending ? `Opening ${sending}…` : anySlicerInstalled ? `Send to ${activeSlicer?.name ?? 'Slicer'}` : `Download 3MF (${activeSlicer?.name ?? 'Slicer'})`}
          </button>
          <button
            type="button"
            className="btn"
            aria-label="Choose slicer"
            aria-expanded={sendMenu}
            disabled={!!why || !!sending}
            onClick={() => setSendMenu((v) => !v)}
          >
            ▾
          </button>
        </div>
        {sendMenu && !why && (
          <div className="fdrop" role="menu" style={{ width: '100%', top: 'auto', bottom: 'calc(100% + 4px)' }}>
            {slicers.map((s) => (
              <button
                key={s.id}
                type="button"
                role="menuitem"
                disabled={anySlicerInstalled && !s.installed}
                title={!anySlicerInstalled ? `Download 3MF for ${s.name}` : s.installed ? `Export 3MF and open in ${s.name}` : `${s.name} not found in /Applications`}
                onClick={() => {
                  setSendMenu(false)
                  onSlicer(s.id)
                  sendOrDownload(s)
                }}
              >
                <span>{s.name}</span>
                <span className="nm" style={{ marginLeft: 'auto' }}>{!anySlicerInstalled ? '3MF' : s.installed ? 'Open' : 'not installed'}</span>
              </button>
            ))}
          </div>
        )}
      </div>
      {(tree.variants.length > 0 || tree.colorways.length > 0) && (
        <div className="row batch">
          <select aria-label="Batch format" value={fmt} onChange={(e) => setFmt(e.target.value as Fmt)}>
            {(['3mf', 'stl', 'step'] as const).map((f) => <option key={f} value={f}>{f.toUpperCase()}</option>)}
          </select>
          <button className="btn primary" disabled={busy || tree.stale} onClick={batch}
            title={tree.stale ? 'Update the model first' : 'Every variant in every colorway, in one zip'}>
            {busy && <Spinner size={13} decorative />}
            {busy ? 'Building…' : `Export all ${count} (zip)`}
          </button>
        </div>
      )}
      <p className="note">3MF files open directly in {activeSlicer?.name ?? 'PrusaSlicer, OrcaSlicer, or Bambu Studio'} with all painted
        filament slots and colours preserved. Files are also saved in the design's <code>exports</code> folder.</p>
    </div>
  )
}

function VariantCard({ v, tree, onOps }: { v: Variant; tree: Tree; onOps: Props['onOps'] }) {
  const set = (overrides: Record<string, string>, msg: string) => onOps([{ op: 'set_variant', id: v.id, overrides }], msg)
  const unused = tree.params.filter((p) => !(p.name in v.overrides))
  return (
    <div className="card">
      <div className="row">
        <Field className="grow strong" value={v.name} label="Variant name" onCommit={(name) => onOps([{ op: 'set_variant', id: v.id, name }], `Rename ${v.name}`)} />
        <button className="x" aria-label={`Delete ${v.name}`} onClick={() => onOps([{ op: 'delete_variant', id: v.id }], `Delete ${v.name}`)}>×</button>
      </div>
      {Object.entries(v.overrides).map(([name, expr]) => {
        const p = tree.params.find((x) => x.name === name)
        return (
          <div key={name} className="row ov">
            <span className="pn">{name}</span>
            <Field className="grow mono" value={expr} label={`${v.name} ${name}`} placeholder={p?.expr}
              onCommit={(x) => set({ ...v.overrides, [name]: x }, `${v.name}: ${name} = ${x}`)} />
            <span className="nm" title="The design's value">{p?.expr}</span>
            <button className="x" aria-label={`Drop ${name}`} onClick={() => { const o = { ...v.overrides }; delete o[name]; set(o, `${v.name}: drop ${name}`) }}>×</button>
          </div>
        )
      })}
      {unused.length > 0 && (
        <select aria-label={`Vary a parameter in ${v.name}`} value="" onChange={(e) => {
          const p = tree.params.find((x) => x.name === e.target.value)
          if (p) set({ ...v.overrides, [p.name]: p.expr }, `${v.name}: vary ${p.name}`)
        }}>
          <option value="">+ vary a parameter…</option>
          {unused.map((p) => <option key={p.name} value={p.name}>{p.name} ({p.expr})</option>)}
        </select>
      )}
    </div>
  )
}

function ColorwayCard({ c, tree, onOps, shown, onPreview }: { c: Colorway; tree: Tree; onOps: Props['onOps']; shown: boolean; onPreview: (id: string | null) => void }) {
  const setColor = (slot: number, color: string | null) => {
    const colors = { ...c.colors }
    if (color) colors[slot] = color
    else delete colors[slot]
    onOps([{ op: 'set_colorway', id: c.id, colors }], `${c.name}: slot ${slot}`)
  }
  return (
    <div className={`card${shown ? ' shown' : ''}`}>
      <div className="row">
        <Field className="grow strong" value={c.name} label="Colorway name" onCommit={(name) => onOps([{ op: 'set_colorway', id: c.id, name }], `Rename ${c.name}`)} />
        <button className={`pill${shown ? ' on' : ''}`} onClick={() => onPreview(shown ? null : c.id)} title="Show these colours in the view">
          <Icon name="eye" size={13} />{shown ? 'Shown' : 'Show'}
        </button>
        <button className="x" aria-label={`Delete ${c.name}`} onClick={() => { if (shown) onPreview(null); onOps([{ op: 'delete_colorway', id: c.id }], `Delete ${c.name}`) }}>×</button>
      </div>
      <div className="row slots">
        {tree.filaments.map((f) => {
          const own = c.colors[f.slot]
          return (
            <span key={f.slot} className={`cw${own ? '' : ' same'}`} title={own ? `Slot ${f.slot}: ${own}` : `Slot ${f.slot}: as the palette`}>
              <span className="slot">{f.slot}</span>
              <ColorInput value={own ?? f.color} label={`${c.name} slot ${f.slot}`} onCommit={(x) => setColor(f.slot, x)} />
              {own && <button className="x" aria-label={`Slot ${f.slot} as the palette`} onClick={() => setColor(f.slot, null)}>×</button>}
            </span>
          )
        })}
      </div>
    </div>
  )
}
