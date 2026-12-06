// Accessible copy button with Async Clipboard API + WKWebView/HTTP fallback and status live region.
import { useEffect, useRef, useState } from 'react'
import { Icon } from './icons'

let lastAnnounced = ''

function legacyCopy(text: string): boolean {
  const previousFocus = document.activeElement as HTMLElement | null
  const field = document.createElement('textarea')
  field.value = text
  field.setAttribute('readonly', '')
  field.style.cssText = 'position:fixed;inset-block-start:0;inset-inline-start:0;opacity:0;pointer-events:none'
  document.body.append(field)
  field.select()
  try {
    return document.execCommand('copy')
  } catch {
    return false
  } finally {
    field.remove()
    previousFocus?.focus?.({ preventScroll: true })
  }
}

export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (!text) return false
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text)
      return true
    } catch {
      return legacyCopy(text)
    }
  }
  return legacyCopy(text)
}

export function CopyButton({ text, label = 'Copy text' }: { text: string; label?: string }) {
  const [state, setState] = useState<'idle' | 'copied' | 'failed'>('idle')
  const [tip, setTip] = useState('')
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current)
  }, [])

  const onCopy = async () => {
    const ok = await copyTextToClipboard(text)
    if (timer.current) clearTimeout(timer.current)
    let msg = ok ? 'Copied' : 'Copy failed'
    if (msg === lastAnnounced) msg += '\u00A0'
    lastAnnounced = msg
    setState(ok ? 'copied' : 'failed')
    setTip(msg)
    timer.current = setTimeout(() => {
      setState('idle')
      setTip('')
      timer.current = null
    }, 1800)
  }

  return (
    <span className="copy-wrap">
      <button
        type="button"
        className="copy-btn"
        aria-label={label}
        title={label}
        data-copied={state === 'copied' ? '' : undefined}
        data-failed={state === 'failed' ? '' : undefined}
        onClick={onCopy}
      >
        <Icon name={state === 'copied' ? 'ok' : 'copy'} size={13} width={2} />
      </button>
      <span className="copy-tip" role="status">{tip}</span>
    </span>
  )
}
