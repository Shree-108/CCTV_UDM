'use client'

import Link from 'next/link'
import { useEffect, useState } from 'react'
import { FileVideo } from 'lucide-react'
import { ApiError, url } from '../../api/client'
import { Api } from '../../api/endpoints'
import type { UniformCompliance } from '../../api/types'
import { invalidate, useQuery } from '../../hooks/useQuery'
import { useApp } from '../../stores/app'
import { Panel } from '../../components/ui/primitives'
import { ErrorState } from '../../components/ui/states'
import { DetailRows, Details, OverallScore, Progress, ShotCard, VerdictBanner, clock, dayFolder, explainLoadError } from './shared'

export const VIDEO_ACCEPT = 'video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm,.mp4,.mov,.avi,.mkv,.m4v,.webm'
export const isVideo = (f: File) => f.type.startsWith('video/') || /\.(mp4|mov|avi|mkv|m4v|webm)$/i.test(f.name)

/** NVR export names carry the recording start (YYYYMMDD_YYYYMMDDhhmmss_...): used when present, never invented. */
function nvrStart(name: string): string | undefined {
  const m = /^\d{8}_(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})_\d{14}_/.exec(name)
  return m ? `${m[1]}-${m[2]}-${m[3]}T${m[4]}:${m[5]}:${m[6]}` : undefined
}

/**
 * Video job (quick sampled analysis, unchanged request): upload -> POST /api/extractions with random screenshots
 * across the video and run_detection. `capturedIso` = the page's Captured Date (the S3 report's day folder);
 * `cardId` = the optional store - omitted when none is chosen (the job still runs). Returns the job id.
 */
export async function runVideo(f: File, capturedIso: string, cardId: number | null, toast: ReturnType<typeof useApp>['toast']): Promise<string> {
  const m = await Api.upload(f)
  if (m.kind !== 'video') throw new Error('This file is an image. Switch to Image Analysis for images.')
  const st = await Api.settings().catch(() => null)
  const rec = nvrStart(m.filename)
  const day = dayFolder(capturedIso)
  try {
    const j = await Api.startExtraction({
      media_id: m.id, sampling_strategy: 'random_segments', include_initial: false, run_detection: true,
      sample_count: st?.settings.extraction_default_sample_count ?? 4,
      card_id: cardId ?? undefined,
      recording_start_time: rec, s3_day: rec ? undefined : day,
      captured_date: day,
    })
    if (j.reused) toast({ tone: 'info', title: 'Already analysed', body: 'This video was analysed before — showing that result.' })
    invalidate('dashboard')
    return j.id
  } catch (e) {
    const d = e instanceof ApiError ? (e.detail as { job_id?: string } | undefined) : undefined
    if (d?.job_id) return d.job_id
    throw e
  }
}

/** Result of one video: overall figure (backend compliance, each person counted once), one card per screenshot,
 *  technical details collapsed. */
export function VideoResult({ id }: { id: string }) {
  const [poll, setPoll] = useState(1500)
  const q = useQuery(`dashboard-item:${id}`, () => Api.dashboardItem(id), { poll })
  const it = q.data?.id === id ? q.data : undefined
  const done = it?.status === 'completed'
  const shots = useQuery(done ? `compliance:${id}` : null, () => Api.uniformCompliance(id))
  const runs = useQuery(done ? `detruns:${id}` : null, () => Api.detectionRuns(id))
  useEffect(() => {
    if (it && it.status !== 'processing') { setPoll(0); invalidate('dashboard') }
  }, [it?.status]) // eslint-disable-line react-hooks/exhaustive-deps
  if (q.error && !it) return <Panel><ErrorState error={explainLoadError(q.error)} title="This analysis could not be loaded" /></Panel>
  if (!it) return <Panel><div className="py-8 text-center text-[13px] text-fg-3">Loading…</div></Panel>
  const run = runs.data?.runs[0]
  return (
    <Panel title={it.status === 'processing' ? 'Analysing…' : 'Result'} icon={FileVideo}>
      {it.status === 'processing' ? (
        <Progress value={it.progress} label={it.progress < 0.5 ? 'Reading the video and taking screenshots across it…' : 'Detecting people and checking their uniform…'} />
      ) : it.status === 'failed' ? (
        <ErrorState error={new Error(it.error ?? 'The analysis failed.')} title="The video could not be analysed" />
      ) : (
        <div className="flex flex-col gap-3">
          {/* 2026-12-08: the video's verdict first (Uniform Detected when at least 1 of the 4 frames is), then the frames */}
          <VerdictBanner verdict={shots.data?.overall_verdict} />
          {shots.data ? (
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              {shots.data.records.map((r, i) => <Screenshot key={r.image_id} n={i + 1} r={r} />)}
            </div>
          ) : shots.error ? <p className="text-[13px] text-fg-3">The frames could not be loaded.</p>
            : <p className="text-[13px] text-fg-3">Loading frames…</p>}
          <OverallScore compliance={it.compliance} persons={it.persons} uniform={it.uniform} nonUniform={it.non_uniform} />
          <Details>
            <DetailRows rows={[
              ['Counting', it.counting === 'unique' ? 'Each person is counted once, even when seen in several screenshots' : 'Recorded before persons were linked: the most people seen in one screenshot'],
              ['Not assessed', it.not_assessed ? `${it.not_assessed} (upper body not visible — not counted)` : '0'],
              ['Screenshots', shots.data ? String(shots.data.records.length) : '—'],
              ['Model', run?.model_version ?? '—'],
              ['Job ID', id],
            ]} />
            <div className="flex flex-wrap gap-3">
              {shots.data?.csv_url && <a href={url(shots.data.csv_url)} className="text-info hover:underline">Download CSV</a>}
              <Link href={`/results/technical?job=${id}`} className="text-info hover:underline">Technical view</Link>
            </div>
          </Details>
        </div>
      )}
    </Panel>
  )
}

type Shot = UniformCompliance['records'][number]

/** One screenshot: its annotated image, the % of its judged persons with uniform detected (from the stored per-person
 *  results), and the backend's confidence score text (P(uniform) per person) exactly as written in the CSV. */
function Screenshot({ n, r }: { n: number; r: Shot }) {
  const ev = useQuery(`evidence:${r.evidence_url}`, () => Api.screenshotEvidence(r.evidence_url))
  const people = ev.data?.people ?? []
  const u = people.filter((p) => p.type === 'uniform_shirt').length
  const judged = u + people.filter((p) => p.type === 'not_uniform').length
  const text = r.row['confidence score'] ?? ''
  const scores = !text ? [] : text.includes('Person ')
    ? text.split(';').map((s) => s.trim()).filter(Boolean).map((s) => { const [k, v] = s.split(':'); return { label: k.replace('Person ', 'P'), value: (v ?? '').trim() } })
    : [{ label: 'P1', value: text }]
  const failed = r.processing_status && r.processing_status !== 'ok'
  return (
    <ShotCard src={r.annotated_url ? url(r.annotated_url) : r.thumb_url ? url(r.thumb_url) : null}
      href={r.annotated_url ? url(r.annotated_url) : r.original_url ? url(r.original_url) : null}
      title={`Frame ${n} · at ${r.frame_at_sec != null ? clock(r.frame_at_sec) : r.row['Time Stamp'] || '—'}`}
      verdict={r.verdict ?? null}
      detected={ev.data && judged ? (100 * u) / judged : null} scores={scores} scoreLabel="Uniform score"
      note={failed ? 'Could not be analysed' : ev.data && !people.length ? 'No person detected' : ev.data ? 'No person with a visible upper body' : 'Loading…'} />
  )
}
