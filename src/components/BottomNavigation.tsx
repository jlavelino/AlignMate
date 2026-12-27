import type { ReactNode } from 'react'
import { useLocation, useNavigate } from 'react-router'
import { useAudio } from '../contexts/AudioContext'

interface NavItem {
  path: string
  label: string
  militaryCode: string
  icon: ReactNode
}

export const BottomNavigation = () => {
  const location = useLocation()
  const navigate = useNavigate()
  const { playButtonClick } = useAudio()

  const navItems: NavItem[] = [
    {
      path: '/home',
      label: 'Command',
      militaryCode: 'CMD',
      icon: (
        <svg
          className="w-5 h-5"
          fill="none"
          stroke="currentColor"
          strokeWidth={1.8}
          viewBox="0 0 24 24"
          aria-hidden="true"
        >
          <circle cx="12" cy="12" r="9" />
          <circle cx="12" cy="12" r="5" />
          <circle cx="12" cy="12" r="1.5" fill="currentColor" />
        </svg>
      ),
    },
    {
      path: '/camera',
      label: 'Scanner',
      militaryCode: 'SCN',
      icon: (
        <svg
          className="w-5 h-5"
          fill="none"
          stroke="currentColor"
          strokeWidth={1.8}
          strokeLinecap="round"
          strokeLinejoin="round"
          viewBox="0 0 24 24"
          aria-hidden="true"
        >
          <path d="M4 8V6a2 2 0 0 1 2-2h2" />
          <path d="M16 4h2a2 2 0 0 1 2 2v2" />
          <path d="M20 16v2a2 2 0 0 1-2 2h-2" />
          <path d="M8 20H6a2 2 0 0 1-2-2v-2" />
          <circle cx="12" cy="12" r="3" />
        </svg>
      ),
    },
    {
      path: '/settings',
      label: 'Config',
      militaryCode: 'CFG',
      icon: (
        <svg
          className="w-5 h-5"
          fill="none"
          stroke="currentColor"
          strokeWidth={1.8}
          strokeLinecap="round"
          strokeLinejoin="round"
          viewBox="0 0 24 24"
          aria-hidden="true"
        >
          <circle cx="12" cy="12" r="3" />
          <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
        </svg>
      ),
    },
  ]

  return (
    <nav
      aria-label="Primary navigation"
      className="fixed bottom-0 left-0 right-0 bg-slate-950/92 border-t border-emerald-500/25 backdrop-blur-xl z-50 shadow-2xl shadow-black/40 pb-[env(safe-area-inset-bottom)]"
    >
      <div className="absolute top-0 left-0 right-0 h-px bg-gradient-to-r from-transparent via-emerald-400/45 to-transparent" />

      <div className="flex h-16 max-w-3xl mx-auto relative">
        {navItems.map((item, index) => {
          const isActive =
            location.pathname.toLowerCase() === item.path.toLowerCase()

          return (
            <button
              key={item.path}
              onClick={() => {
                playButtonClick()
                navigate(item.path)
              }}
              className={`group flex-1 flex flex-col items-center justify-center gap-0.5 px-3 transition-all duration-200 relative overflow-hidden ${
                isActive
                  ? 'text-emerald-400'
                  : 'text-slate-400 hover:text-emerald-300'
              }`}
            >
              {/* Active top indicator */}
              {isActive && (
                <div className="absolute top-0 left-1/2 -translate-x-1/2 w-12 h-0.5 bg-gradient-to-r from-emerald-400 via-emerald-300 to-emerald-400 rounded-b-full shadow-[0_0_10px_rgba(52,211,153,0.8)]" />
              )}

              {/* Subtle active/hover glow */}
              <div
                className={`absolute inset-0 bg-gradient-to-t from-emerald-500/10 via-emerald-500/5 to-transparent transition-opacity duration-200 ${
                  isActive ? 'opacity-100' : 'opacity-0 group-hover:opacity-60'
                }`}
              />

              {/* Icon & label */}
              <div className="relative z-10 flex flex-col items-center">
                <div
                  className={`transition-transform duration-200 ${
                    isActive ? 'scale-105' : 'group-hover:scale-105'
                  }`}
                >
                  {item.icon}
                </div>
                <div
                  className={`text-[11px] font-bold tracking-wider mt-1 leading-none ${
                    isActive
                      ? 'text-emerald-400'
                      : 'text-slate-400 group-hover:text-emerald-300'
                  }`}
                >
                  {item.label.toUpperCase()}
                </div>
                <div
                  className={`text-[9px] font-mono leading-none mt-0.5 ${
                    isActive
                      ? 'text-emerald-500/90'
                      : 'text-slate-600 group-hover:text-emerald-400/70'
                  }`}
                >
                  [{item.militaryCode}]
                </div>
              </div>

              {/* Subtle divider */}
              {index < navItems.length - 1 && (
                <div className="absolute right-0 top-3 bottom-3 w-px bg-gradient-to-b from-transparent via-slate-800 to-transparent" />
              )}
            </button>
          )
        })}
      </div>
    </nav>
  )
}

export default BottomNavigation
