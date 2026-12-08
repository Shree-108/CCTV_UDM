import { Suspense } from 'react'
import Feature from '@/frontend/features/simple/AnalysisPage'

export const metadata = { title: 'Analysis' }

/** Kept URL (dashboard links: ?job=<id>): the Analysis page in Video Analysis mode. */
export default function Page() {
  return (
    <Suspense>
      <Feature mode="video" />
    </Suspense>
  )
}
