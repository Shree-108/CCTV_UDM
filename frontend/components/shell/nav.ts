import {
  AlertTriangle, BarChart3, Film, HelpCircle, History, ImageIcon, LayoutGrid, ScanSearch, Settings, Table2, UploadCloud,
  type LucideIcon,
} from 'lucide-react'

export type BadgeKey = 'newAlerts' | 'running'

export interface NavItem {
  href: string; label: string; icon: LucideIcon; badge?: BadgeKey; description: string
  /** shown in the sidebar but not navigable (future feature) */
  comingSoon?: boolean
}
export interface NavGroup { label: string; items: NavItem[]; hidden?: boolean }

/** The main navigation shows exactly two sections: Analysis (the home page: "/" redirects to it) and Result. Every
 *  other page is under "More": not in the navigation nor in search, but its route still works (direct links), so no
 *  feature or record is lost - e.g. /images and the saved camera / ROI preset. */
export const NAV: NavGroup[] = [
  { label: 'Workspace', items: [
    { href: '/analysis', label: 'Analysis', icon: ScanSearch, badge: 'running', description: 'Run a job: Image Analysis or Video Analysis' },
    { href: '/results', label: 'Result', icon: Table2, description: 'Every image and video result: persons, uniform detected / not detected, compliance and evidence' },
  ] },
  { label: 'More', hidden: true, items: [
    { href: '/images', label: 'Images', icon: ImageIcon, description: 'Annotated images of every analysis' },
    { href: '/', label: 'Overview', icon: LayoutGrid, description: 'Latest uniform compliance result and recent analyses' },
    { href: '/alerts', label: 'Alerts', icon: AlertTriangle, badge: 'newAlerts', description: 'Uniform alerts raised by the analyses' },
    { href: '/results/technical', label: 'Technical results', icon: Table2, description: 'Per-screenshot / per-person diagnostics, CSV exports, monthly reports' },
    { href: '/settings', label: 'Settings', icon: Settings, description: 'Detection thresholds, video processing, model status' },
    { href: '/help', label: 'Help Center', icon: HelpCircle, description: 'How the analysis works and how to train the uniform model' },
    { href: '/extract', label: 'Frame Extraction', icon: Film, description: 'Extraction job details, fixed-interval sampling and per-job CSV manifests' },
    { href: '/analytics', label: 'Analytics', icon: BarChart3, description: 'Compliance statistics of the full-video analyses' },
    { href: '/upload', label: 'Upload Analysis', icon: UploadCloud, description: 'Upload a CCTV image or video' },
    { href: '/history', label: 'Analysis History', icon: History, description: 'Every analysed file with its result and evidence' },
  ] },
]

/** Pages offered in the sidebar and in search (Ctrl+K). */
export const VISIBLE_NAV = NAV.filter((g) => !g.hidden).flatMap((g) => g.items.filter((i) => !i.comingSoon))

export const ALL_NAV = NAV.flatMap((g) => g.items.filter((i) => !i.comingSoon).map((i) => ({ ...i, group: g.label })))

export function navFor(pathname: string) {
  return ALL_NAV.filter((i) => i.href === '/' ? pathname === '/' : pathname === i.href || pathname.startsWith(`${i.href}/`))
    .sort((a, b) => b.href.length - a.href.length)[0]
}
