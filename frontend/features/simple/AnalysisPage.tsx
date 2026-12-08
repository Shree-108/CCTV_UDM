'use client'

import { useRouter, useSearchParams } from 'next/navigation'
import { useEffect, useState } from 'react'
import { FileVideo, ImageIcon, Play, RotateCcw, X } from 'lucide-react'
import { Api } from '../../api/endpoints'
import { useQuery } from '../../hooks/useQuery'
import { useApp } from '../../stores/app'
import { Button, PageHeader, Panel } from '../../components/ui/primitives'
import { ErrorState } from '../../components/ui/states'
import { DropZone } from '../analysis/common'
import { OverviewStats } from '../overview/OverviewPage'
import { IMAGE_ACCEPT, ImageResult, isImage, runImage } from './ImageAnalysisPage'
import { VIDEO_ACCEPT, VideoResult, isVideo, runVideo } from './VideoAnalysisPage'
import { CaptureDateField, StoreField, istToday } from './shared'

export type Mode = 'image' | 'video'

/**
 * Analysis: ONE drop box for an image or a video (2026-12-08). The file type decides the request, which is the
 * existing one: an image -> POST /api/analyses (analysed at once), a video -> POST /api/extractions (4 random
 * screenshots, detection, daily S3 / CSV reports). Inputs: Captured Date (today pre-selected), Store (optional).
 *
 * Kept URLs: /analysis/image?analysis=<id> and /analysis/video?job=<id> open a result (links of the dashboard).
 */
export default function AnalysisPage({ mode: fixed }: { mode?: Mode }) {
  const router = useRouter()
  const params = useSearchParams()
  const { toast } = useApp()
  const analysisId = params.get('analysis')
  const jobId = params.get('job')
  const [captured, setCaptured] = useState(() => istToday().iso)
  const [store, setStore] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<Error | null>(null)
  const cards = useQuery('s3-cards', () => Api.s3OutputCards().catch(() => ({ bucket: '', output_folder: '', cards: [] })))

  // old links of the video page to full-video analyses (?analysis=, ?media=, ?setup=, ?mode=full) keep working
  useEffect(() => {
    if (fixed === 'video' && (['analysis', 'media', 'setup'].some((k) => params.has(k)) || params.get('mode') === 'full')) {
      const rest = new URLSearchParams(params); rest.delete('mode')
      router.replace(`/analysis/video/full${rest.size ? `?${rest}` : ''}`)
    }
  }, [fixed, params, router])

  const kind: Mode | null = file ? (isImage(file) ? 'image' : 'video') : null
  const pick = (f: File) => {
    setError(null)
    if (!isImage(f) && !isVideo(f)) {
      setError(new Error(`"${f.name}" is not an image or a video. Please choose a JPG, PNG or WEBP image, or an MP4, MOV, AVI, MKV or WEBM video.`))
      return
    }
    setFile(f)
  }
  const run = async () => {
    if (!file) return
    setBusy(true); setError(null)
    try {
      if (isImage(file)) {
        const id = await runImage(file)
        router.push(`/analysis/image?analysis=${id}`)
      } else {
        const id = await runVideo(file, captured, store ? Number(store) : null, toast)
        router.push(`/analysis/video?job=${id}`)
      }
      setFile(null)
    } catch (e) {
      setError(e as Error)
    } finally {
      setBusy(false)
    }
  }

  const showing = (fixed !== 'video' && analysisId) || (fixed !== 'image' && jobId)
  const list = cards.data?.cards ?? []
  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col gap-3">
      <PageHeader title="Analysis"
        actions={showing && <Button variant="ghost" icon={RotateCcw} onClick={() => router.push('/analysis')}>New analysis</Button>} />
      <OverviewStats />
      {!showing && (
        <Panel>
          <div className="flex flex-col gap-4">
            <div className="grid gap-3 sm:max-w-xl sm:grid-cols-2">
              <CaptureDateField value={captured} onChange={setCaptured} />
              <StoreField cards={list} value={store} onChange={setStore} />
            </div>
            {file ? (
              <div className="flex flex-wrap items-center gap-3 rounded-lg border border-line bg-panel-2 px-4 py-4">
                {kind === 'image' ? <ImageIcon className="size-6 text-info" aria-hidden /> : <FileVideo className="size-6 text-info" aria-hidden />}
                <div className="min-w-0 flex-1">
                  <div className="truncate text-[15px] font-medium text-fg" title={file.name}>{file.name}</div>
                  <div className="text-[13px] text-fg-3">{kind === 'image' ? 'Image' : 'Video'} · {(file.size / 1048576).toFixed(1)} MB</div>
                </div>
                <Button variant="ghost" icon={X} disabled={busy} onClick={() => setFile(null)}>Remove</Button>
              </div>
            ) : (
              <DropZone accept={`${IMAGE_ACCEPT},${VIDEO_ACCEPT}`} onFile={pick} busy={busy}
                label="Drop image or video here, or click to choose"
                formats={['JPG', 'JPEG', 'PNG', 'WEBP', 'MP4', 'MOV', 'AVI', 'MKV', 'WEBM']} />
            )}
            <div>
              <Button variant="primary" size="lg" icon={Play} loading={busy} disabled={!file || busy} onClick={run}>
                {busy ? (kind === 'image' ? 'Checking…' : 'Uploading…') : 'Check uniform'}
              </Button>
            </div>
            {error && <ErrorState compact error={error} title="This file could not be checked" onRetry={() => setError(null)} />}
          </div>
        </Panel>
      )}
      {fixed !== 'video' && analysisId && <ImageResult id={analysisId} />}
      {fixed !== 'image' && jobId && <VideoResult id={jobId} />}
    </div>
  )
}
