import { Suspense } from 'react'
import Feature from '@/frontend/features/analysis/AnalysisWorkspace'

export const metadata = { title: 'Full-video analysis' }

/** The full-video pass (tracker on every analysed frame, annotated video). Not in the sidebar; opened from older
 *  results, the dashboard ("Open" on a full-video analysis) and the technical job page. */
export default function Page() {
  return (
    <Suspense>
      <Feature mode="video" />
    </Suspense>
  )
}
