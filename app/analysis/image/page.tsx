import { Suspense } from 'react'
import Feature from '@/frontend/features/simple/AnalysisPage'

export const metadata = { title: 'Analysis' }

/** Kept URL (dashboard links: ?analysis=<id>): the Analysis page in Image Analysis mode. */
export default function Page() {
  return (
    <Suspense>
      <Feature mode="image" />
    </Suspense>
  )
}
