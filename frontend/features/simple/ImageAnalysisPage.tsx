'use client'

import Link from 'next/link'
import { ImageIcon } from 'lucide-react'
import { url } from '../../api/client'
import { Api } from '../../api/endpoints'
import type { Area } from '../../api/types'
import { invalidate, useQuery } from '../../hooks/useQuery'
import { Panel } from '../../components/ui/primitives'
import { ErrorState } from '../../components/ui/states'
import { DetailRows, Details, OverallScore, ShotCard, VerdictBanner, WEAR_TEXT, type Wear, explainLoadError, pct } from './shared'

export const IMAGE_ACCEPT = 'image/jpeg,image/png,image/bmp,image/webp,.jpg,.jpeg,.png,.bmp,.webp'
export const isImage = (f: File) => f.type.startsWith('image/') || /\.(jpe?g|png|bmp|webp)$/i.test(f.name)
const FULL_FRAME: Area = { rect: [0, 0, 1, 1], roi: null, label: 'Full frame', layout: '1x1', cell: 0 }

/** Image job: upload -> analyse (the saved camera / store area when it fits this image, otherwise the whole image).
 *  Returns the analysis id. The request is unchanged: POST /api/analyses takes only the media and the area. */
export async function runImage(f: File): Promise<string> {
  const m = await Api.upload(f)
  if (m.kind !== 'image') throw new Error('This file is a video. Switch to Video Analysis for videos.')
  const st = await Api.settings().catch(() => null)
  const p = st?.roi_preset
  const area = p && (p.layout === m.suggested_layout || p.layout === 'custom') ? p : FULL_FRAME
  const a = await Api.analyse(m.id, area)
  invalidate('dashboard'); invalidate('overview')
  return a.id
}

/** Result of one image: overall figure (backend compliance), the image with its detected % and per-person scores,
 *  technical details collapsed. */
export function ImageResult({ id }: { id: string }) {
  const q = useQuery(`analysis:${id}`, () => Api.analysis(id), { poll: 0 })
  const item = useQuery(`dashboard-item:${id}`, () => Api.dashboardItem(id), { poll: 0 })
  const a = q.data?.id === id ? q.data : undefined
  const it = item.data?.id === id ? item.data : undefined
  if (q.error) return <Panel><ErrorState error={explainLoadError(q.error)} title="This analysis could not be loaded" /></Panel>
  if (!a) return <Panel><div className="py-10 text-center text-[13px] text-fg-3">Loading result…</div></Panel>
  if (a.state !== 'done') {
    return <Panel><ErrorState error={new Error(a.error ?? `Analysis ${a.state}`)} title="The analysis did not complete" /></Panel>
  }
  const judged = a.persons.filter((p) => p.label === 'uniform' || p.label === 'non_uniform')
  const notAssessed = a.persons.length - judged.length
  const annotated = a.files?.annotated ? url(a.files.annotated) : null
  return (
    <Panel title="Result" icon={ImageIcon}>
      <div className="flex flex-col gap-3">
        {/* 2026-12-08: the verdict first, then the annotated image (ROI, boxes, labels, confidence) */}
        <VerdictBanner verdict={a.verdict} />
        <ShotCard src={annotated} title={a.filename} detected={it?.compliance ?? null} scoreLabel="Confidence"
          scores={judged.map((p) => ({ label: `P${p.track_id}`, value: pct(Math.round(p.confidence * 1000) / 10) }))}
          note={a.persons.length ? 'No person with a visible upper body' : 'No person detected'} />
        <OverallScore compliance={it?.compliance ?? null} persons={it?.persons ?? judged.length}
          uniform={it?.uniform ?? 0} nonUniform={it?.non_uniform ?? 0} />
        <Details>
          <ul className="flex flex-col gap-1">
            {judged.map((p) => (
              <li key={p.track_id}>Person {p.track_id}: <b className={p.label === 'uniform' ? 'text-ok' : 'text-crit'}>{WEAR_TEXT[p.label as Wear]}</b>
                {' '}· confidence in this result {pct(Math.round(p.confidence * 1000) / 10)} · person detector {pct(Math.round(p.det_confidence * 1000) / 10)}</li>
            ))}
          </ul>
          <DetailRows rows={[
            ['Not assessed', notAssessed ? `${notAssessed} (upper body not visible: hidden, too far or cut off — not counted)` : '0'],
            ['Camera area', a.area?.label ?? '—'],
            ['Model', a.model_version ?? a.classifier ?? '—'],
            ['Processing time', a.processing_sec != null ? `${a.processing_sec.toFixed(1)} s` : '—'],
            ['Analysis ID', a.id],
          ]} />
          <Link href="/results" className="text-info hover:underline">Open in Result</Link>
        </Details>
      </div>
    </Panel>
  )
}
