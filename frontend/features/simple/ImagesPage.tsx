'use client'

import Link from 'next/link'
import { useState } from 'react'
import { FileVideo, ImageIcon } from 'lucide-react'
import { url } from '../../api/client'
import { Api } from '../../api/endpoints'
import { useQuery } from '../../hooks/useQuery'
import { Field, PageHeader, Select } from '../../components/ui/primitives'
import { EmptyState, ErrorState } from '../../components/ui/states'
import { cx } from '../../lib/format'
import { explainLoadError, formatDate, pct, useIstToday } from './shared'

/** Images: every annotated image already saved by the analyses (image results and video screenshots), newest first.
 *  Read-only - the figures are the backend's (GET /api/dashboard). Click an image to open its result. */
export default function ImagesPage() {
  const today = useIstToday()
  const [date, setDate] = useState('')
  const d = date === 'today' ? today.iso : date
  const q = useQuery(`dashboard:${d}:`, () => Api.dashboard({ date: d || undefined }), { poll: 10000 })
  const r = q.data
  const dates = r ? Array.from(new Set([today.iso, ...r.dates])) : [today.iso]
  const tiles = (r?.items ?? []).filter((i) => i.status === 'completed').flatMap((i) => i.evidence.map((e, k) => ({ i, e, k })))

  return (
    <div className="flex flex-col gap-3">
      <PageHeader title="Images" description="Annotated images of your analyses: green boxes = uniform detected, red boxes = uniform not detected." />
      <div className="flex flex-wrap items-end gap-3 rounded-md border border-line bg-panel px-3.5 py-2.5">
        <Field label="Date" htmlFor="img-date">
          <Select id="img-date" value={date} onChange={(e) => setDate(e.target.value)} className="min-w-48">
            <option value="">All dates</option>
            <option value="today">Today · {formatDate(today.iso)}</option>
            {dates.filter((x) => x !== today.iso).map((x) => <option key={x} value={x}>{formatDate(x)}</option>)}
          </Select>
        </Field>
        {r && <span className="ml-auto text-[12px] text-fg-3">{tiles.length} image{tiles.length === 1 ? '' : 's'}</span>}
      </div>
      {q.error && !r ? <ErrorState error={explainLoadError(q.error)} onRetry={q.refetch} title="The images could not be loaded" />
        : !r ? <div className="py-10 text-center text-[13px] text-fg-3">Loading images…</div>
          : !tiles.length ? (
            <EmptyState title={d ? `No images on ${formatDate(d)}` : 'No images yet'}
              body={<>Run a job in <Link className="underline" href="/analysis">Analysis</Link>.</>} />
          ) : (
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-4">
              {tiles.map(({ i, e, k }) => (
                <Link key={`${i.id}-${k}`} href={i.link} className="group flex min-w-0 flex-col overflow-hidden rounded-md border border-line bg-panel hover:border-line-strong">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={url(e)} alt={`Annotated image of ${i.name}`} loading="lazy" className="block aspect-video w-full bg-video object-contain" />
                  <div className="flex items-center gap-2 p-2.5 text-[12px]">
                    {i.type === 'image' ? <ImageIcon className="size-3.5 shrink-0 text-fg-3" aria-hidden /> : <FileVideo className="size-3.5 shrink-0 text-fg-3" aria-hidden />}
                    <span className="min-w-0 flex-1 truncate text-fg-2" title={i.name}>{i.name}</span>
                    <span className={cx('tabular shrink-0 font-semibold', i.compliance == null ? 'text-fg-3' : i.compliance >= 100 ? 'text-ok' : i.compliance > 0 ? 'text-warn' : 'text-crit')}
                      title="Uniform detected (persons with uniform ÷ persons checked)">{pct(i.compliance)}</span>
                  </div>
                </Link>
              ))}
            </div>
          )}
    </div>
  )
}
