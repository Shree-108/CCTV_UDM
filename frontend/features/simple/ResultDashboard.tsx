'use client'

import Link from 'next/link'
import { useRouter, useSearchParams } from 'next/navigation'
import { useEffect, useState } from 'react'
import { FileVideo, ImageIcon, LayoutDashboard } from 'lucide-react'
import { url } from '../../api/client'
import { Api } from '../../api/endpoints'
import type { DashboardItem } from '../../api/types'
import { useQuery } from '../../hooks/useQuery'
import { Badge, Button, Field, PageHeader, Panel, Select } from '../../components/ui/primitives'
import { DataTable } from '../../components/ui/table'
import { EmptyState, ErrorState } from '../../components/ui/states'
import { PersonStats, formatDate, pct, useIstToday, explainLoadError } from './shared'

const TYPE_LABEL: Record<DashboardItem['type'], string> = { image: 'Image', video: 'Video' }

/** Result Dashboard: every image and video analysis, counted in persons, updated automatically. */
export default function ResultDashboard() {
  const router = useRouter()
  const params = useSearchParams()
  // links of the previous dashboard: ?job=<video job> opens that video's result
  useEffect(() => { const j = params.get('job'); if (j) router.replace(`/analysis/video?job=${j}`) }, [params, router])
  const today = useIstToday()
  const [date, setDate] = useState<string>('today')
  const [type, setType] = useState<'' | 'image' | 'video'>('')
  const d = date === 'today' ? today.iso : date
  const q = useQuery(`dashboard:${d}:${type}`, () => Api.dashboard({ date: d || undefined, type: type || undefined }), { poll: 4000 })
  const r = q.data
  const [selected, setSelected] = useState<string | null>(null)
  const sel = r?.items.find((i) => i.id === selected) ?? r?.items.find((i) => i.status === 'completed' && i.evidence.length) ?? null
  const dates = r ? Array.from(new Set([today.iso, ...r.dates])) : [today.iso]

  return (
    <div className="flex flex-col gap-3">
      <PageHeader title="Results Dashboard" description="Image and video analyses are added here automatically as soon as they finish." />
      <div className="flex flex-wrap items-end gap-3 rounded-md border border-line bg-panel px-3.5 py-2.5">
        <Field label="Date" htmlFor="dd">
          <Select id="dd" value={date} onChange={(e) => { setDate(e.target.value); setSelected(null) }} className="min-w-48">
            <option value="today">Today · {formatDate(today.iso)}</option>
            {dates.filter((x) => x !== today.iso).map((x) => <option key={x} value={x}>{formatDate(x)}</option>)}
            <option value="">All dates</option>
          </Select>
        </Field>
        <Field label="Analysis type" htmlFor="dt">
          <Select id="dt" value={type} onChange={(e) => { setType(e.target.value as typeof type); setSelected(null) }}>
            <option value="">Images and videos</option>
            <option value="image">Images</option>
            <option value="video">Videos</option>
          </Select>
        </Field>
        {r && (r.summary.processing > 0) && <Badge tone="info" dot>{r.summary.processing} analysis{r.summary.processing === 1 ? '' : 'es'} in progress</Badge>}
      </div>

      {q.error && !r ? <ErrorState error={explainLoadError(q.error)} onRetry={q.refetch} title="The results could not be loaded" /> : !r ? (
        <div className="py-10 text-center text-[13px] text-fg-3">Loading results…</div>
      ) : (
        <>
          <PersonStats persons={r.summary.persons} uniform={r.summary.uniform} nonUniform={r.summary.non_uniform} compliance={r.summary.compliance} />
          <p className="text-[11px] text-fg-3">
            {r.summary.analyses} completed analys{r.summary.analyses === 1 ? 'is' : 'es'} ({r.summary.images} image{r.summary.images === 1 ? '' : 's'}, {r.summary.videos} video{r.summary.videos === 1 ? '' : 's'})
            {d ? ` on ${formatDate(d)}` : ''}. Compliance = persons with uniform detected ÷ persons checked. In videos each person is counted once.
          </p>
          <div className="grid gap-3 xl:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
            <Panel title="Analyses" icon={LayoutDashboard} noPad subtitle="Click a row to see its annotated evidence">
              <DataTable rows={r.items} rowKey={(i) => i.id} dense pageSize={12} selectedKey={sel?.id ?? null} onRowClick={(i) => setSelected(i.id)}
                empty={<EmptyState compact title={d ? `No analyses on ${formatDate(d)}` : 'No analyses yet'}
                  body={<>Upload a file in <Link className="underline" href="/analysis/image">Image Analysis</Link> or <Link className="underline" href="/analysis/video">Video Analysis</Link>.</>} />}
                columns={[
                  { key: 'date', header: 'Date', cell: (i) => <span className="whitespace-nowrap text-fg-2">{formatDate(i.date)}</span>, sortValue: (i) => i.created_at },
                  { key: 'type', header: 'Type', cell: (i) => <span className="inline-flex items-center gap-1 text-fg-2">{i.type === 'image' ? <ImageIcon className="size-3.5" aria-hidden /> : <FileVideo className="size-3.5" aria-hidden />}{TYPE_LABEL[i.type]}</span>, sortValue: (i) => i.type },
                  { key: 'name', header: 'File', cell: (i) => <span className="block max-w-48 truncate text-fg" title={i.name}>{i.name}</span>, sortValue: (i) => i.name },
                  { key: 'p', header: 'Persons', align: 'right', cell: (i) => (i.status === 'completed' ? <span className="tabular">{i.persons}</span> : '—'), sortValue: (i) => i.persons },
                  { key: 'u', header: 'Uniform detected', align: 'right', cell: (i) => (i.status === 'completed' ? <span className="tabular text-ok">{i.uniform}</span> : '—'), sortValue: (i) => i.uniform },
                  { key: 'n', header: 'Not detected', align: 'right', cell: (i) => (i.status === 'completed' ? <span className={i.non_uniform ? 'tabular text-crit' : 'tabular'}>{i.non_uniform}</span> : '—'), sortValue: (i) => i.non_uniform },
                  { key: 'c', header: 'Compliance', align: 'right', cell: (i) => <ItemStatus i={i} />, sortValue: (i) => i.compliance ?? -1 },
                ]} />
            </Panel>
            <Evidence item={sel} />
          </div>
        </>
      )}
    </div>
  )
}

function ItemStatus({ i }: { i: DashboardItem }) {
  if (i.status === 'processing') return <Badge tone="info" dot>{Math.round(i.progress * 100)}%</Badge>
  if (i.status === 'failed') return <Badge tone="crit" title={i.error ?? ''}>failed</Badge>
  return <span className="tabular font-medium">{pct(i.compliance)}</span>
}

function Evidence({ item }: { item: DashboardItem | null }) {
  if (!item) {
    return <Panel title="Annotated evidence"><p className="py-6 text-center text-[12px] text-fg-3">Select an analysis to see its annotated images.</p></Panel>
  }
  return (
    <Panel title="Annotated evidence" subtitle={`${TYPE_LABEL[item.type]} · ${item.name}`}
      actions={<Link href={item.link}><Button size="sm" variant="ghost">Open</Button></Link>}>
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-[12px] text-fg-2">
          <span>Date <b className="text-fg">{formatDate(item.date)}</b></span>
          <span>Persons <b className="text-fg">{item.persons}</b></span>
          <span>Uniform detected <b className="text-ok">{item.uniform}</b></span>
          <span>Uniform not detected <b className={item.non_uniform ? 'text-crit' : 'text-fg'}>{item.non_uniform}</b></span>
          <span>Compliance <b className="text-fg">{pct(item.compliance)}</b></span>
        </div>
        {item.status !== 'completed' ? <p className="text-[12px] text-fg-3">{item.status === 'processing' ? 'Still being analysed…' : item.error ?? 'The analysis failed.'}</p>
          : item.evidence.length ? (
            <div className={item.evidence.length > 1 ? 'grid grid-cols-2 gap-2' : ''}>
              {item.evidence.map((e) => (
                <a key={e} href={url(e)} target="_blank" rel="noreferrer" title="Open full size">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={url(e)} alt="Annotated evidence: green = uniform detected, red = uniform not detected" loading="lazy"
                    className="block aspect-video w-full rounded-md border border-line bg-video object-contain" />
                </a>
              ))}
            </div>
          ) : <p className="text-[12px] text-fg-3">No annotated image was saved for this analysis.</p>}
        {item.counting === 'per_screenshot_max' && (
          <p className="text-[11px] text-fg-3">Analysed before persons were linked across screenshots: persons = the most people seen in one screenshot.</p>
        )}
      </div>
    </Panel>
  )
}
