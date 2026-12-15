// Print Doctor + Smart Tool Advisor + 1-click deterministic fixes + native <dialog> 8-View Turnaround Viewer.
import { useEffect, useId, useRef, useState } from 'react'
import { api, type DoctorAction, type DoctorReport } from '../api'
import { Icon } from '../ui/icons'
import { Spinner } from '../ui/Spinner'

interface Props {
  doctor: DoctorReport | null
  rev: number
  busyActionId: string | null
  lastMessage: string | null
  canUndo: boolean
  aiBusy?: boolean
  onRunFix: (action: DoctorAction) => void
  onFixAllSafe: () => void
  onUndo?: () => void
  onRefresh: () => void
}

const GRADE_META = {
  ready: { label: 'Ready to print', icon: 'ok', cls: 'ok' },
  attention: { label: 'Needs attention', icon: 'warn', cls: 'warn' },
  blocked: { label: 'Print blocked', icon: 'fail', cls: 'fail' },
} as const

const CAT_LABEL: Record<string, string> = {
  repair: 'Repair',
  finish: 'Finish',
  inspect: 'Inspect',
  workflow: 'Workflow',
}

function formatParams(params: Record<string, unknown>): string {
  const entries = Object.entries(params).filter(([, v]) => v !== undefined && v !== null)
  if (!entries.length) return ''
  return entries.map(([k, v]) => `${k}=${typeof v === 'string' ? v : JSON.stringify(v)}`).join(' · ')
}

export function PrintDoctor({
  doctor,
  rev,
  busyActionId,
  lastMessage,
  canUndo,
  aiBusy,
  onRunFix,
  onFixAllSafe,
  onUndo,
  onRefresh,
}: Props) {
  const headingId = useId()
  const dialogTitleId = useId()
  const dialogRef = useRef<HTMLDialogElement>(null)
  const [sheetOpen, setSheetOpen] = useState(false)
  const [sheetLoading, setSheetLoading] = useState(false)
  const [sheetNonce, setSheetNonce] = useState(0)

  const openSheet = () => {
    setSheetNonce((n) => n + 1)
    setSheetLoading(true)
    setSheetOpen(true)
  }

  useEffect(() => {
    const dlg = dialogRef.current
    if (!dlg) return
    if (sheetOpen && !dlg.open) {
      dlg.showModal()
    } else if (!sheetOpen && dlg.open) {
      dlg.close()
    }
  }, [sheetOpen])

  if (!doctor) {
    return (
      <section className="doctor-card" aria-labelledby={headingId}>
        <div className="doctor-head">
          <h2 id={headingId}>Print Doctor</h2>
          <span className="nm spin-row"><Spinner size={12} decorative /> Scanning…</span>
        </div>
      </section>
    )
  }

  const meta = GRADE_META[doctor.grade]
  const anyBusy = Boolean(busyActionId)
  const hasSculpts = Number(doctor.metrics?.sculpt_count ?? 0) > 0

  const handleAction = (act: DoctorAction) => {
    if (act.kind === 'view') {
      openSheet()
      return
    }
    onRunFix(act)
  }

  return (
    <section className={`doctor-card grade-${meta.cls}`} aria-labelledby={headingId}>
      <div className="doctor-head">
        <div className="doctor-title-row">
          <h2 id={headingId}>Print Doctor</h2>
          <span className={`doctor-score ${meta.cls}`} title={`Printability health score: ${doctor.score}/100`}>
            <Icon name={meta.icon} size={12} width={2.2} />
            <span>{doctor.score}/100</span>
          </span>
        </div>
        <div className="doctor-head-acts">
          {hasSculpts && (
            <button
              type="button"
              className="btn sm"
              onClick={openSheet}
              title="Inspect Front, Back, Left, Right + 3/4 Hero, Top, Bottom Z=0 & Printability Spec"
            >
              <Icon name="eye" size={12} width={2} />
              <span>8-View Sheet</span>
            </button>
          )}
          <button
            type="button"
            className="btn sm icon-only"
            onClick={onRefresh}
            disabled={anyBusy}
            aria-label="Re-scan Print Doctor"
            title="Re-scan model"
          >
            <Icon name="refresh" size={12} width={2} />
          </button>
        </div>
      </div>

      <p className="doctor-summary">{doctor.summary}</p>

      {doctor.can_auto_fix_count > 0 && (
        <div className="doctor-bulk-bar">
          <button
            type="button"
            className="btn primary sm doctor-fix-all"
            disabled={anyBusy}
            onClick={onFixAllSafe}
          >
            {busyActionId === '__all__' ? <Spinner size={12} decorative /> : <Icon name="bolt" size={12} width={2.2} />}
            <span>
              {busyActionId === '__all__'
                ? 'Applying safe fixes…'
                : `Fix All Safe Issues (${doctor.can_auto_fix_count})`}
            </span>
          </button>
          <span className="nm">Instant · texture-safe · undoable</span>
        </div>
      )}

      <div className="doctor-live" role="status" aria-live="polite" aria-atomic="true">
        {lastMessage && (
          <div className="doctor-toast">
            <span className="doctor-toast-msg">{lastMessage}</span>
            {canUndo && onUndo && (
              <button
                type="button"
                className="btn sm"
                disabled={anyBusy}
                onClick={onUndo}
                aria-label="Undo last Print Doctor fix"
              >
                <Icon name="undo" size={11} width={2.2} />
                <span>Undo</span>
              </button>
            )}
          </div>
        )}
      </div>

      {doctor.issues.length > 0 && (
        <ul className="doctor-issues" role="list">
          {doctor.issues.map((iss) => (
            <li key={iss.id} className={`doctor-issue ${iss.severity}`}>
              <div className="doctor-issue-head">
                <Icon
                  name={iss.severity === 'fail' ? 'fail' : 'warn'}
                  size={13}
                  color={iss.severity === 'fail' ? 'var(--bad)' : 'var(--warn)'}
                  width={2.2}
                />
                <div className="doctor-issue-text">
                  <b>{iss.title}</b>
                  <p className="nm">{iss.detail}</p>
                  {iss.slicer_tip && <p className="doctor-tip">Slicer tip: {iss.slicer_tip}</p>}
                </div>
              </div>
              {iss.actions.length > 0 && (
                <div className="doctor-issue-actions">
                  {iss.actions.map((act) => {
                    const key = `${act.id}:${act.target_id}`
                    const isRunning = busyActionId === key
                    const disabled = act.kind === 'ai' ? Boolean(aiBusy || anyBusy) : anyBusy
                    return (
                      <button
                        key={key}
                        type="button"
                        className={`btn sm doctor-act-btn ${act.kind === 'instant' ? 'instant' : 'ai'}`}
                        disabled={disabled}
                        aria-label={`${act.label} — ${iss.title}`}
                        title={act.summary}
                        onClick={() => handleAction(act)}
                      >
                        {isRunning ? (
                          <Spinner size={11} decorative />
                        ) : (
                          <Icon name={act.kind === 'instant' ? 'bolt' : 'wrench'} size={11} width={2.2} />
                        )}
                        <span>{isRunning ? 'Applying…' : act.label}</span>
                      </button>
                    )
                  })}
                </div>
              )}
            </li>
          ))}
        </ul>
      )}

      {doctor.advisor.length > 0 && (
        <details className="doctor-disclosure" open={doctor.issues.length === 0}>
          <summary className="doctor-disclosure-summary">
            <span>Smart Tool Advisor</span>
            <span className="doctor-pill">{doctor.advisor.length}</span>
          </summary>
          <ul className="doctor-advisor" role="list">
            {doctor.advisor.map((rec) => {
              const act = rec.action
              const key = `${act.id}:${act.target_id}`
              const isRunning = busyActionId === key
              const disabled = act.kind === 'ai' ? Boolean(aiBusy || anyBusy) : anyBusy
              const paramHint = formatParams(act.params)
              return (
                <li key={rec.id} className="doctor-rec">
                  <div className="doctor-rec-body">
                    <div className="doctor-rec-top">
                      <b>{rec.title}</b>
                      <span className={`doctor-cat ${rec.category}`}>{CAT_LABEL[rec.category] ?? rec.category}</span>
                    </div>
                    <p className="nm">{rec.reason}</p>
                    {paramHint && <code className="doctor-params">{act.tool}({paramHint})</code>}
                  </div>
                  <button
                    type="button"
                    className={`btn sm doctor-act-btn ${act.kind === 'instant' ? 'instant' : act.kind === 'view' ? 'view' : 'ai'}`}
                    disabled={disabled}
                    aria-label={`${act.label}: ${rec.title}`}
                    title={act.summary}
                    onClick={() => handleAction(act)}
                  >
                    {isRunning ? (
                      <Spinner size={11} decorative />
                    ) : (
                      <Icon
                        name={act.kind === 'instant' ? 'bolt' : act.kind === 'view' ? 'eye' : 'wrench'}
                        size={11}
                        width={2.2}
                      />
                    )}
                    <span>{isRunning ? 'Running…' : act.label}</span>
                  </button>
                </li>
              )
            })}
          </ul>
        </details>
      )}

      <dialog
        ref={dialogRef}
        className="sheet-dialog"
        aria-labelledby={dialogTitleId}
        onClose={() => setSheetOpen(false)}
        onClick={(e) => {
          if (e.target === dialogRef.current) setSheetOpen(false)
        }}
      >
        <div className="sheet-dialog-head">
          <h2 id={dialogTitleId}>8-View Verification Sheet (Front · Back · Left · Right · Hero · Top · Bottom · Spec)</h2>
          <button
            type="button"
            className="btn sm"
            onClick={() => setSheetOpen(false)}
            aria-label="Close 8-View Sheet"
          >
            ✕ Close
          </button>
        </div>
        <div className="sheet-dialog-body">
          {sheetOpen && (
            <>
              {sheetLoading && (
                <div className="sheet-dialog-loading" role="status">
                  <Spinner size={18} decorative />
                  <span>Rendering 8-view studio verification sheet…</span>
                </div>
              )}
              <img
                src={api.renderUrl('sheet', 1200, `${rev}-${sheetNonce}`)}
                alt="8-view 3D verification sheet showing Front, Back, Left Side, Right Side, 3/4 Hero, Top, Bottom Z=0 Bed Contact, and Printability Summary"
                onLoad={() => setSheetLoading(false)}
                onError={() => setSheetLoading(false)}
              />
            </>
          )}
        </div>
      </dialog>
    </section>
  )
}
