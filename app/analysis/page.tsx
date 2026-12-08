import { Suspense } from 'react'
import Feature from '@/frontend/features/simple/AnalysisPage'

export const metadata = { title: 'Analysis' }

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
