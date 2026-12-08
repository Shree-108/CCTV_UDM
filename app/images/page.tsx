import { Suspense } from 'react'
import Feature from '@/frontend/features/simple/ImagesPage'

export const metadata = { title: 'Images' }

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
