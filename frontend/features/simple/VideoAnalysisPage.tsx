'use client'

import Link from 'next/link'
import { useRouter, useSearchParams } from 'next/navigation'
import { useEffect, useState } from 'react'
import { ExternalLink, FileVideo, RotateCcw } from 'lucide-react'
import { ApiError, url } from '../../api/client'
import { Api } from '../../api/endpoints'
import { invalidate, useQuery } from '../../hooks/useQuery'
import { useApp } from '../../stores/app'
import { Button, PageHeader, Panel } from '../../components/ui/primitives'
import { ErrorState } from '../../components/ui/states'
import { DropZone } from '../analysis/common'
import { DateField, PersonStats, Progress, istToday, explainLoadError } from './shared'

const ACCEPT = 'video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm,.mp4,.mov,.avi,.mkv,.m4v,.webm'

/** NVR export names carry the recording start (YYYYMMDD_YYYYMMDDhhmmss_...): used when present, never invented. */
function nvrStart(name: string): string | undefined {
  const m = /^\d{8}_(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})_\d{14}_/.exec(name)
  return m ? `${m[1]}-${m[2]}-${m[3]}T${m[4]}:${m[5]}:${m[6]}` : undefined
}

/**
 * Video Analysis: Date (today, automatic) + upload. The analysis starts by itself when the upload completes: screenshots
 * spread across the video (one random frame from each equal part) -> person detection -> uniform decision per person ->
 * the same person across screenshots is linked (same place + same clothing) and counted once. The result is saved and
 * appears in the Result Dashboard; the daily CSV report is filed under today's date for the configured cart.
 */
export default function VideoAnalysisPage() {
  const router = useRouter()
  const params = useSearchParams()
  const { toast } = useApp()
  const jobId = params.get('job')
  const [busy, setBusy] = useState<null | 'upload' | 'start'>(null)
  const [error, setError] = useState<Error | null>(null)
  // links of the previous page to full-video analyses (?analysis=, ?media=, ?setup=, ?mode=full) keep working
  useEffect(() => {
    if (['analysis', 'media', 'setup'].some((k) => params.has(k)) || params.get('mode') === 'full') {
      const rest = new URLSearchParams(params); rest.delete('mode')
      router.replace(`/analysis/video/full${rest.size ? `?${rest}` : ''}`)
    }
  }, [params, router])

  const onFile = async (f: File) => {
    setError(null)
    if (!f.type.startsWith('video/') && !/\.(mp4|mov|avi|mkv|m4v|webm)$/i.test(f.name)) {
      setError(new Error(`"${f.name}" is not a video. Upload an MP4, MOV, AVI, MKV, M4V or WEBM file.`))
      return
    }
    setBusy('upload')
    try {
      const m = await Api.upload(f)
      if (m.kind !== 'video') throw new Error('This file is an image. Use Image Analysis for images.')
      setBusy('start')
      const [st, cards] = await Promise.all([Api.settings().catch(() => null), Api.s3OutputCards().catch(() => null)])
      const list = cards?.cards ?? []
      const rec = nvrStart(m.filename)
      const today = istToday()
      try {
        const j = await Api.startExtraction({
          media_id: m.id, sampling_strategy: 'random_segments', include_initial: false, run_detection: true,
          sample_count: st?.settings.extraction_default_sample_count ?? 4,
          // the report's cart: the configured one (only when exactly one is configured - never guessed)
          card_id: list.length === 1 ? list[0].card_id : undefined,
          recording_start_time: rec, s3_day: rec ? undefined : today.dayFolder,
          // the Captured Date shown on the page: the report is filed under this day in S3
          captured_date: today.dayFolder,
        })
        if (j.reused) toast({ tone: 'info', title: 'Already analysed', body: 'This video was analysed before — showing that result.' })
        invalidate('dashboard')
        router.push(`/analysis/video?job=${j.id}`)
      } catch (e) {
        const d = e instanceof ApiError ? (e.detail as { job_id?: string } | undefined) : undefined
        if (d?.job_id) router.push(`/analysis/video?job=${d.job_id}`)
        else throw e
      }
    } catch (e) {
      setError(e as Error)
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col gap-3">
      <PageHeader title="Video Analysis" description="Upload a CCTV video. People are detected across the video and each person is checked for the prescribed black-and-white vertically striped uniform."
        actions={jobId && <Button variant="ghost" icon={RotateCcw} onClick={() => router.push('/analysis/video')}>Analyse another video</Button>} />
      <Panel>
        <div className="flex flex-col gap-3">
          <div className="max-w-xs"><DateField /></div>
          {!jobId && (
            <DropZone accept={ACCEPT} onFile={onFile} busy={busy !== null} label={busy === 'start' ? 'STARTING ANALYSIS…' : 'DROP CCTV VIDEO'}
              formats={['MP4', 'AVI', 'MOV', 'MKV', 'M4V', 'WEBM']} hint="or click to browse · the analysis starts automatically" />
          )}
          {error && <ErrorState compact error={error} title="The video could not be analysed" onRetry={() => setError(null)} />}
        </div>
      </Panel>
      {jobId && <VideoResult id={jobId} />}
    </div>
  )
}

function VideoResult({ id }: { id: string }) {
  const [poll, setPoll] = useState(1500)
  const q = useQuery(`dashboard-item:${id}`, () => Api.dashboardItem(id), { poll })
  const it = q.data?.id === id ? q.data : undefined
  const runs = useQuery(it?.status === 'completed' ? `detruns:${id}` : null, () => Api.detectionRuns(id))
  useEffect(() => {
    if (it && it.status !== 'processing') { setPoll(0); invalidate('dashboard') }
  }, [it?.status]) // eslint-disable-line react-hooks/exhaustive-deps
  if (q.error && !it) return <Panel><ErrorState error={explainLoadError(q.error)} title="This analysis could not be loaded" /></Panel>
  if (!it) return <Panel><div className="py-8 text-center text-[13px] text-fg-3">Loading…</div></Panel>
  const s3 = runs.data?.runs[0]?.s3_output
  return (
    <Panel title={it.status === 'processing' ? 'Analysing…' : 'Result'} icon={FileVideo} subtitle={it.name}
      actions={<Link href="/results"><Button size="sm" variant="ghost" icon={ExternalLink}>Results Dashboard</Button></Link>}>
      {it.status === 'processing' ? (
        <Progress value={it.progress} label={it.progress < 0.5 ? 'Reading the video and taking screenshots across it…' : 'Detecting people and checking their uniform…'} />
      ) : it.status === 'failed' ? (
        <ErrorState error={new Error(it.error ?? 'The analysis failed.')} title="The video could not be analysed" />
      ) : (
        <div className="flex flex-col gap-3">
          <PersonStats persons={it.persons} uniform={it.uniform} nonUniform={it.non_uniform} compliance={it.compliance} />
          {it.persons === 0 && <p className="text-[13px] text-fg-2">No person could be checked in the analysed parts of this video.</p>}
          {it.evidence.length > 0 && (
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              {it.evidence.map((e) => (
                <a key={e} href={url(e)} target="_blank" rel="noreferrer" title="Open full size">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={url(e)} alt="Annotated screenshot: green boxes = uniform detected, red boxes = uniform not detected"
                    className="block aspect-video w-full rounded-md border border-line bg-video object-contain" />
                </a>
              ))}
            </div>
          )}
          <p className="text-[11px] text-fg-3">
            Each person is counted once, even when seen in several screenshots.
            {it.not_assessed > 0 && ` ${it.not_assessed} more ${it.not_assessed === 1 ? 'person was' : 'people were'} seen without a visible upper body and not counted.`}
          </p>
          {s3?.state === 'failed' && <ReportRetry runId={runs.data!.runs[0].id} jobId={id} error={s3.error} />}
        </div>
      )}
    </Panel>
  )
}

/** The daily CSV report could not be saved to S3: the only action left to the user. */
function ReportRetry({ runId, jobId, error }: { runId: string; jobId: string; error?: string | null }) {
  const { toast } = useApp()
  const [busy, setBusy] = useState(false)
  const retry = async () => {
    setBusy(true)
    try { await Api.retryS3Output(runId); invalidate(`detruns:${jobId}`) }
    catch (e) { toast({ tone: 'crit', title: 'Could not retry', body: (e as Error).message }) }
    finally { setBusy(false) }
  }
  return (
    <div className="flex flex-wrap items-center gap-2 rounded-md border border-warn/40 bg-warn-bg px-3 py-2 text-[12px] text-warn" role="alert">
      <span className="min-w-0 flex-1"><b>The result is saved, but the daily CSV report could not be uploaded.</b> {error ?? ''}</span>
      <Button size="sm" icon={RotateCcw} loading={busy} onClick={retry}>Retry upload</Button>
    </div>
  )
}
