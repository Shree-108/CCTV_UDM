import { Suspense } from 'react'
import Feature from '@/frontend/features/simple/ImageAnalysisPage'

export const metadata = { title: 'Image Analysis' }

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
