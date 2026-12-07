'use client'

import { useEffect, useState, type ReactNode } from 'react'
import { CalendarDays, CheckCircle2, XCircle } from 'lucide-react'
import { cx } from '../../lib/format'

export const ORG_TZ = 'Asia/Kolkata'

/** Today's date in the organisation's time zone: iso YYYY-MM-DD, label "4 December 2026", day folder DD-MM-YYYY. */
export function istToday(now = new Date()) {
  const parts = Object.fromEntries(new Intl.DateTimeFormat('en-GB', { timeZone: ORG_TZ, year: 'numeric', month: '2-digit', day: '2-digit' })
    .formatToParts(now).map((p) => [p.type, p.value]))
  const iso = `${parts.year}-${parts.month}-${parts.day}`
  const label = new Intl.DateTimeFormat('en-GB', { timeZone: ORG_TZ, day: 'numeric', month: 'long', year: 'numeric', weekday: 'long' }).format(now)
  return { iso, label, dayFolder: `${parts.day}-${parts.month}-${parts.year}` }
}

/** Re-renders when the date changes at midnight IST (the page may stay open all day). */
export function useIstToday() {
  const [t, setT] = useState(() => istToday())
  useEffect(() => {
    const id = setInterval(() => setT((cur) => { const n = istToday(); return n.iso === cur.iso ? cur : n }), 60_000)
    return () => clearInterval(id)
  }, [])
  return t
}

export function formatDate(iso: string) {
  if (!iso) return '—'
  const [y, m, d] = iso.split('-').map(Number)
  return new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' }).format(new Date(Date.UTC(y, m - 1, d)))
}

/** The Captured Date field of the analysis pages: today's date (Asia/Kolkata), filled in automatically, read-only.
 *  The result is filed under this date (S3 day folder of the video report). */
export function DateField() {
  const t = useIstToday()
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <span id="analysis-date-label" className="text-[11px] font-medium uppercase tracking-wide text-fg-3">Captured Date</span>
      <div aria-labelledby="analysis-date-label" role="textbox" aria-readonly="true"
        className="flex h-9 items-center gap-2 rounded-md border border-line bg-panel-2 px-3 text-[13px] text-fg">
        <CalendarDays className="size-4 text-fg-3" aria-hidden />
        <time dateTime={t.iso}>{t.label}</time>
      </div>
    </div>
  )
}

export type Wear = 'uniform' | 'non_uniform'

export const WEAR_TEXT: Record<Wear, string> = { uniform: 'UNIFORM DETECTED', non_uniform: 'UNIFORM NOT DETECTED' }

export function WearBadge({ wear }: { wear: Wear }) {
  const ok = wear === 'uniform'
  const Icon = ok ? CheckCircle2 : XCircle
  return (
    <span className={cx('inline-flex items-center gap-1 rounded-sm px-1.5 py-0.5 text-[11px] font-semibold tracking-wide',
      ok ? 'bg-ok-bg text-ok' : 'bg-crit-bg text-crit')}>
      <Icon className="size-3.5" aria-hidden />{WEAR_TEXT[wear]}
    </span>
  )
}

export function Stat({ label, value, tone, hint }: { label: string; value: ReactNode; tone?: 'ok' | 'crit'; hint?: ReactNode }) {
  return (
    <div className="min-w-0 rounded-md border border-line bg-panel-2 px-3 py-2.5">
      <div className="truncate text-[11px] uppercase tracking-wide text-fg-3">{label}</div>
      <div className={cx('tabular text-[22px] font-semibold leading-tight', tone === 'ok' ? 'text-ok' : tone === 'crit' ? 'text-crit' : 'text-fg')}>{value}</div>
      {hint && <div className="truncate text-[11px] text-fg-3">{hint}</div>}
    </div>
  )
}

export function pct(v: number | null | undefined) {
  return v == null ? '—' : `${Number.isInteger(v) ? v : v.toFixed(1)}%`
}

/** Persons / uniform detected / not detected / compliance - the same four figures on every page. */
export function PersonStats({ persons, uniform, nonUniform, compliance }: { persons: number; uniform: number; nonUniform: number; compliance: number | null }) {
  return (
    <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
      <Stat label="Persons detected" value={persons} />
      <Stat label="Uniform detected" value={uniform} tone="ok" />
      <Stat label="Uniform not detected" value={nonUniform} tone={nonUniform ? 'crit' : undefined} />
      <Stat label="Uniform compliance" value={pct(compliance)} tone={compliance == null ? undefined : compliance >= 100 ? 'ok' : 'crit'} />
    </div>
  )
}

/** Simple determinate progress bar with a short status line. */
export function Progress({ value, label }: { value: number; label: string }) {
  const p = Math.round(Math.max(0, Math.min(1, value)) * 100)
  return (
    <div className="flex flex-col gap-1.5" role="status" aria-live="polite">
      <div className="flex items-center justify-between text-[12px]"><span className="text-fg-2">{label}</span><span className="tabular text-fg-3">{p}%</span></div>
      <div className="h-2 overflow-hidden rounded-full bg-panel-2" role="progressbar" aria-valuenow={p} aria-valuemin={0} aria-valuemax={100}>
        <div className="h-full bg-info transition-[width] duration-500" style={{ width: `${p}%` }} />
      </div>
    </div>
  )
}

/** A 404 whose message is FastAPI's bare "Not Found" means the route itself is missing: the API process is older
 *  than this page (it was started before an update and not restarted). Say so instead of "Not Found". */
export function explainLoadError(e: Error): Error {
  return e.message === 'Not Found'
    ? new Error('The analysis server is running an older version of the application. Restart the backend (uvicorn) and reload this page.')
    : e
}
