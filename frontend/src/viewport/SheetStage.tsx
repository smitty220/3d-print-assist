// Full-canvas 8-View 3D Verification Sheet (Front · Back · Left · Right · 3/4 Hero · Top · Bottom Z=0 · Spec).
// Lives directly in the main viewport bar alongside Model and Design (never buried inside a tiny scrolled popup).
import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { api } from '../api'
import { Spinner } from '../ui/Spinner'

interface Props {
  rev: number
  hasDesign?: boolean
  designLabel?: string
  onOpenDesign?: () => void
  onClose: () => void
}

export function SheetStage({ rev, hasDesign, designLabel, onOpenDesign, onClose }: Props) {
  const [expanded, setExpanded] = useState(false)
  const [loading, setLoading] = useState(true)
  const [nonce, setNonce] = useState(0)

  const src = api.renderUrl('sheet', 1400, `${rev}-${nonce}`)

  useEffect(() => {
    setLoading(true)
  }, [rev, nonce])

  useEffect(() => {
    if (!expanded) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        setExpanded(false)
      }
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [expanded])

  return (
    <section className="concept is-char sheet-stage" aria-label="3D Model 8-View Check">
      <div className="dhead">
        <h2>3D Model 8-View Check</h2>
        <span className="chip">Front · Back · Left · Right · Hero · Top · Bottom Z=0 · Spec</span>
        <span className="spacer" />
        {hasDesign && onOpenDesign && (
          <button
            type="button"
            className="btn sm"
            onClick={onOpenDesign}
            title="Switch to the 2D Design Document"
          >
            {designLabel || '2D Design'}
          </button>
        )}
        <button
          type="button"
          className="btn sm"
          onClick={() => setNonce((n) => n + 1)}
          title="Re-render 3D 8-view sheet"
        >
          ↻ Refresh
        </button>
        <button
          type="button"
          className="btn"
          onClick={() => setExpanded((v) => !v)}
          title="Show full screen (Esc or double-click to exit)"
        >
          ⛶ Full screen
        </button>
        <button type="button" className="x" onClick={onClose} aria-label="Back to 3D Model" title="Back to 3D Model">
          ×
        </button>
      </div>
      <div className="sheet-stage-body" onDoubleClick={() => setExpanded(true)} title="Double-click for full screen">
        {loading && (
          <div className="sheet-dialog-loading" role="status">
            <Spinner size={18} decorative />
            <span>Rendering 8-view 3D verification sheet…</span>
          </div>
        )}
        <img
          src={src}
          alt="3D model 8-view verification sheet showing Front, Back, Left Side, Right Side, 3/4 Hero, Top, Bottom Z=0 Bed Contact, and Printability Summary"
          onLoad={() => setLoading(false)}
          onError={() => setLoading(false)}
        />
      </div>
      {expanded && createPortal(
        <div
          className="cdraw-fullscreen"
          role="dialog"
          aria-label="Full screen 3D Model 8-View Check"
          onDoubleClick={() => setExpanded(false)}
        >
          <button
            type="button"
            className="btn cdraw-exit"
            onClick={() => setExpanded(false)}
            title="Exit full screen (Esc)"
          >
            ✕ Exit full screen
          </button>
          <img
            src={src}
            alt="Full screen 3D model 8-view verification sheet"
          />
        </div>,
        document.body,
      )}
    </section>
  )
}
