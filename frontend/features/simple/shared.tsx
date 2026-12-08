'use client'

import { Fragment, useEffect, useState, type ReactNode } from 'react'
import { CheckCircle2, ChevronRight, HelpCircle, XCircle } from 'lucide-react'
import type { S3Card, Verdict } from '../../api/types'
import { Field, Input, Select } from '../../components/ui/primitives'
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

/** DD-MM-YYYY day folder of an ISO date (YYYY-MM-DD). */
export const dayFolder = (iso: string) => { const [y, m, d] = iso.split('-'); return `${d}-${m}-${y}` }

/** Captured Date of the analysis page: today (Asia/Kolkata) pre-selected; the user may pick an earlier day. */
export function CaptureDateField({ value, onChange, hint }: { value: string; onChange: (iso: string) => void; hint?: ReactNode }) {
  const t = useIstToday()
  return (
    <Field label="Captured Date" htmlFor="captured-date" hint={hint}>
      <Input id="captured-date" type="date" value={value} max={t.iso} required className="h-9"
        onChange={(e) => onChange(e.target.value || t.iso)} />
    </Field>
  )
}

/** Optional store (= configured S3 cart). "No store" is always allowed: the job runs without it. */
export function StoreField({ cards, value, onChange, hint }: { cards: S3Card[]; value: string; onChange: (v: string) => void; hint?: ReactNode }) {
  return (
    <Field label="Store (optional)" htmlFor="store" hint={hint}>
      <Select id="store" value={value} onChange={(e) => onChange(e.target.value)} className="h-9">
        <option value="">No store</option>
        {cards.map((c) => <option key={c.card_id} value={String(c.card_id)}>{c.store_name ? `${c.store_name} · ` : ''}Card {c.card_id}</option>)}
      </Select>
    </Field>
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

/** `hint` is accepted but no longer shown (2026-12-08: no description lines). */
export function Stat({ label, value, tone }: { label: string; value: ReactNode; tone?: 'ok' | 'crit'; hint?: ReactNode }) {
  return (
    <div className="min-w-0 rounded-md border border-line bg-panel-2 px-3 py-2.5">
      <div className="truncate text-[11px] uppercase tracking-wide text-fg-3">{label}</div>
      <div className={cx('tabular text-[22px] font-semibold leading-tight', tone === 'ok' ? 'text-ok' : tone === 'crit' ? 'text-crit' : 'text-fg')}>{value}</div>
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

/** The one OVERALL figure of a result: the backend's compliance % (persons with uniform detected / persons checked). */
export function OverallScore({ compliance, persons, uniform, nonUniform }: { compliance: number | null; persons: number; uniform: number; nonUniform: number }) {
  const tone = compliance == null ? 'text-fg-2' : compliance >= 100 ? 'text-ok' : compliance > 0 ? 'text-warn' : 'text-crit'
  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-2 rounded-lg border border-line bg-panel-2 px-4 py-3" role="status">
      <div>
        <div className="text-[11px] font-medium uppercase tracking-wide text-fg-3">Overall uniform detected</div>
        <div className={cx('tabular text-[34px] font-semibold leading-none', tone)}>{pct(compliance)}</div>
      </div>
      <div className="flex flex-wrap gap-x-5 gap-y-1 text-[13px] text-fg-2">
        <span><b className="tabular text-fg">{persons}</b> {persons === 1 ? 'person' : 'persons'} checked</span>
        <span><b className="tabular text-ok">{uniform}</b> uniform detected</span>
        <span><b className={cx('tabular', nonUniform ? 'text-crit' : 'text-fg')}>{nonUniform}</b> uniform not detected</span>
      </div>
    </div>
  )
}

const VERDICT_STYLE: Record<Verdict['verdict'], { cls: string; Icon: typeof CheckCircle2 }> = {
  yes: { cls: 'border-ok/50 bg-ok-bg text-ok', Icon: CheckCircle2 },
  no: { cls: 'border-crit/50 bg-crit-bg text-crit', Icon: XCircle },
  not_assessed: { cls: 'border-line-strong bg-panel-2 text-fg-2', Icon: HelpCircle },
}

/** The ONE result of an image or a video, large, at the top: the backend's verdict (backend/analysis/verdict.py). */
export function VerdictBanner({ verdict }: { verdict: Verdict | null | undefined }) {
  if (!verdict) return null
  const { cls, Icon } = VERDICT_STYLE[verdict.verdict]
  return (
    <div className={cx('flex items-center gap-3 rounded-lg border-2 px-5 py-4', cls)} role="status" aria-live="polite">
      <Icon className="size-9 shrink-0" aria-hidden />
      <span className="text-[26px] font-bold leading-tight tracking-tight sm:text-[30px]">{verdict.label}</span>
    </div>
  )
}

/** The verdict of one frame / screenshot, small. */
export function VerdictBadge({ verdict }: { verdict: Verdict | null | undefined }) {
  if (!verdict) return <span className="text-[12px] text-fg-3">Not analysed</span>
  const { cls, Icon } = VERDICT_STYLE[verdict.verdict]
  return (
    <span className={cx('inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[13px] font-semibold', cls)}>
      <Icon className="size-4" aria-hidden />{verdict.label}
    </span>
  )
}

/** "1:05" / "1:02:03" for a position in a video, in seconds. */
export function clock(sec: number | null | undefined) {
  if (sec == null) return '—'
  const s = Math.floor(sec), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60
  return h ? `${h}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}` : `${m}:${String(r).padStart(2, '0')}`
}

/** One analysed image / screenshot: thumbnail, detected percentage, and the score(s) the model gave. */
export function ShotCard({ src, href, title, detected, scores, scoreLabel, note, verdict }: {
  src: string | null; href?: string | null; title: string; detected: number | null; scores: { label: string; value: string }[]; scoreLabel: string; note?: string
  /** added 2026-12-08: shown under the image when given (undefined = not shown) */
  verdict?: Verdict | null
}) {
  return (
    <article className="flex min-w-0 flex-col overflow-hidden rounded-md border border-line bg-panel">
      {src ? (
        <a href={href ?? src} target="_blank" rel="noreferrer" title="Open full size" className="block bg-video">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={src} alt={`${title}: green boxes = uniform detected, red boxes = uniform not detected`} loading="lazy"
            className="block aspect-video w-full object-contain" />
        </a>
      ) : <div className="flex aspect-video items-center justify-center bg-video text-[12px] text-fg-3">No image</div>}
      <div className="flex flex-col gap-1.5 p-2.5">
        {verdict !== undefined && <div><VerdictBadge verdict={verdict} /></div>}
        <div className="flex items-baseline justify-between gap-2">
          <span className="truncate text-[13px] font-medium text-fg-2" title={title}>{title}</span>
          <span className="shrink-0 text-right">
            <span className="block text-[10px] uppercase tracking-wide text-fg-3">Detected</span>
            <span className={cx('tabular text-[18px] font-semibold leading-tight', detected == null ? 'text-fg-3' : detected >= 100 ? 'text-ok' : detected > 0 ? 'text-warn' : 'text-crit')}>{pct(detected)}</span>
          </span>
        </div>
        {scores.length > 0 ? (
          <div className="flex flex-wrap items-center gap-1 text-[11px]">
            <span className="text-fg-3">{scoreLabel}</span>
            {scores.map((sc) => <span key={sc.label} className="tabular rounded-sm bg-panel-2 px-1.5 py-0.5 text-fg">{sc.label} {sc.value}</span>)}
          </div>
        ) : <span className="text-[11px] text-fg-3">{note ?? 'No score'}</span>}
      </div>
    </article>
  )
}

/** Technical details of a result: collapsed (hidden) by default. */
export function Details({ children }: { children: ReactNode }) {
  return (
    <details className="group rounded-md border border-line bg-panel-2/40">
      <summary className="flex cursor-pointer list-none items-center gap-1.5 px-3 py-2 text-[12px] font-medium text-fg-2 hover:text-fg">
        <ChevronRight className="size-3.5 transition-transform group-open:rotate-90" aria-hidden /> Details
      </summary>
      <div className="flex flex-col gap-2 border-t border-line px-3 py-2.5 text-[12px] text-fg-2">{children}</div>
    </details>
  )
}

/** label: value rows inside Details. */
export function DetailRows({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-4 gap-y-1">
      {rows.map(([k, v]) => <Fragment key={k}><dt className="text-fg-3">{k}</dt><dd className="min-w-0 break-words text-fg">{v}</dd></Fragment>)}
    </dl>
  )
}
