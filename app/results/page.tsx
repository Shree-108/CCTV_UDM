import { Suspense } from 'react'
import Feature from '@/frontend/features/simple/ResultDashboard'

export const metadata = { title: 'Results' }

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
