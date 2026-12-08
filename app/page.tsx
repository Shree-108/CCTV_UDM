import { redirect } from 'next/navigation'

/** "/" opens the Analysis page (2026-12-08): a redirect, so old links and the logo keep working. The Overview page
 *  component (frontend/features/overview/OverviewPage.tsx) is kept; its stat cards are shown on the Analysis page. */
export default function Page() {
  redirect('/analysis')
}
