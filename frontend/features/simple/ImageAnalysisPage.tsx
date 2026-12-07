'use client'

import Link from 'next/link'
import { useRouter, useSearchParams } from 'next/navigation'
import { useState } from 'react'
import { ExternalLink, ImageIcon, Loader2, RotateCcw } from 'lucide-react'
import { url } from '../../api/client'
import { Api } from '../../api/endpoints'
import type { Area, Media } from '../../api/types'
import { invalidate, useQuery } from '../../hooks/useQuery'
import { Button, PageHeader, Panel } from '../../components/ui/primitives'
import { ErrorState } from '../../components/ui/states'
import { DropZone } from '../analysis/common'
import { DateField, PersonStats, WearBadge, type Wear, explainLoadError } from './shared'

const ACCEPT = 'image/jpeg,image/png,image/bmp,image/webp,.jpg,.jpeg,.png,.bmp,.webp'
const FULL_FRAME: Area = { rect: [0, 0, 1, 1], roi: null, label: 'Full frame', layout: '1x1', cell: 0 }

/** Image Analysis: Date (today, automatic) + upload. The analysis starts by itself when the upload completes. */
export default function ImageAnalysisPage() {
  const router = useRouter()
  const params = useSearchParams()
  const analysisId = params.get('analysis')
  const [busy, setBusy] = useState<null | 'upload' | 'analyse'>(null)
  const [error, setError] = useState<Error | null>(null)
  const [preview, setPreview] = useState<Media | null>(null)

  const onFile = async (f: File) => {
    setError(null)
    if (!f.type.startsWith('image/') && !/\.(jpe?g|png|bmp|webp)$/i.test(f.name)) {
      setError(new Error(`"${f.name}" is not an image. Upload a JPG, PNG, BMP or WEBP file.`))
      return
    }
    setBusy('upload')
    try {
      const m = await Api.upload(f)
      if (m.kind !== 'image') throw new Error('This file is a video. Use Video Analysis for videos.')
      setPreview(m)
      setBusy('analyse')
      // the saved camera / store area when it fits this image, otherwise the whole image - never a question to the user
      const st = await Api.settings().catch(() => null)
      const p = st?.roi_preset
      const area = p && (p.layout === m.suggested_layout || p.layout === 'custom') ? p : FULL_FRAME
      const a = await Api.analyse(m.id, area)
      invalidate('dashboard'); invalidate('overview')
      router.push(`/analysis/image?analysis=${a.id}`)
    } catch (e) {
      setError(e as Error)
    } finally {
      setBusy(null)
      setPreview(null)
    }
  }

  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col gap-3">
      <PageHeader title="Image Analysis" description="Upload a CCTV image. Every person is checked for the prescribed black-and-white vertically striped uniform."
        actions={analysisId && <Button variant="ghost" icon={RotateCcw} onClick={() => router.push('/analysis/image')}>Analyse another image</Button>} />
      <Panel>
        <div className="flex flex-col gap-3">
          <div className="max-w-xs"><DateField /></div>
          {!analysisId && (busy === 'analyse' && preview ? <Analysing media={preview} /> : (
            <DropZone accept={ACCEPT} onFile={onFile} busy={busy === 'upload'} label="DROP CCTV IMAGE"
              formats={['JPG', 'PNG', 'BMP', 'WEBP']} hint="or click to browse · the analysis starts automatically" />
          ))}
          {error && <ErrorState compact error={error} title="The image could not be analysed" onRetry={() => setError(null)} />}
        </div>
      </Panel>
      {analysisId && <ImageResult id={analysisId} />}
    </div>
  )
}

function Analysing({ media }: { media: Media }) {
  return (
    <div className="relative flex items-center justify-center overflow-hidden rounded-md border border-line bg-video" role="status" aria-live="polite">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={url(media.preview_url)} alt="Uploaded image being analysed" className="block max-h-[min(55vh,520px)] max-w-full object-contain opacity-60" />
      <span className="absolute flex items-center gap-2 rounded-md bg-black/75 px-3 py-2 text-[14px] font-semibold text-info">
        <Loader2 className="size-4 animate-spin" aria-hidden /> Analysing uniform…
      </span>
    </div>
  )
}

function ImageResult({ id }: { id: string }) {
  const q = useQuery(`analysis:${id}`, () => Api.analysis(id), { poll: 0 })
  const a = q.data?.id === id ? q.data : undefined
  if (q.error) return <Panel><ErrorState error={explainLoadError(q.error)} title="This analysis could not be loaded" /></Panel>
  if (!a) return <Panel><div className="py-10 text-center text-[13px] text-fg-3">Loading result…</div></Panel>
  if (a.state !== 'done') {
    return <Panel><ErrorState error={new Error(a.error ?? `Analysis ${a.state}`)} title="The analysis did not complete" /></Panel>
  }
  const judged = a.persons.filter((p) => p.label === 'uniform' || p.label === 'non_uniform')
  const notAssessed = a.persons.length - judged.length
  const u = judged.filter((p) => p.label === 'uniform').length
  const annotated = a.files?.annotated
  return (
    <Panel title="Result" icon={ImageIcon} subtitle={a.filename}
      actions={<Link href="/results"><Button size="sm" variant="ghost" icon={ExternalLink}>Results Dashboard</Button></Link>}>
      <div className="flex flex-col gap-3">
        <PersonStats persons={judged.length} uniform={u} nonUniform={judged.length - u} compliance={judged.length ? (100 * u) / judged.length : null} />
        {annotated && (
          <a href={url(annotated)} target="_blank" rel="noreferrer" title="Open full size">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={url(annotated)} alt="Annotated result: green boxes = uniform detected, red boxes = uniform not detected"
              className="block max-h-[70vh] w-full rounded-md border border-line bg-video object-contain" />
          </a>
        )}
        {judged.length > 0 && (
          <ul className="grid gap-1.5 sm:grid-cols-2">
            {judged.map((p) => (
              <li key={p.track_id} className="flex items-center justify-between gap-2 rounded-md border border-line bg-panel-2 px-3 py-2 text-[13px]">
                <span className="font-medium text-fg">Person {p.track_id}</span>
                <WearBadge wear={p.label as Wear} />
              </li>
            ))}
          </ul>
        )}
        {a.persons.length === 0 && <p className="text-[13px] text-fg-2">No person was detected in this image.</p>}
        {notAssessed > 0 && (
          <p className="text-[12px] text-fg-3">
            {notAssessed} more {notAssessed === 1 ? 'person was' : 'people were'} detected but not counted: the upper body is not visible
            enough to see the clothing (hidden behind someone or something, too far away, or cut off by the frame edge).
          </p>
        )}
      </div>
    </Panel>
  )
}
