import { Suspense } from 'react'
import Feature from '@/frontend/features/results/ResultsDashboard'

export const metadata = { title: 'Technical results' }

export default function Page() {
  return (
    <Suspense>
      <Feature />
    </Suspense>
  )
}
