import React, { useState, useCallback, Suspense, lazy } from 'react'
import { useNavigate } from 'react-router'
import { useUserData } from '../hooks/useUserData'
import { useAudio } from '../contexts/AudioContext'
import AvatarSelectorModal, {
  AVATAR_OPTIONS,
  AVATAR_STORAGE_KEY as STORAGE_KEY,
} from '../components/AvatarSelectorModal'

// Lazy load components for better performance
const RecentScans = lazy(() => import('../components/RecentScans'))

// Error boundary component
const ErrorFallback: React.FC<{ error: string; onRetry: () => void }> = ({ error, onRetry }) => (
  <div className="min-h-screen flex items-center justify-center bg-slate-900 p-6">
    <div className="bg-red-500/10 border border-red-500/30 rounded-xl p-8 max-w-md text-center">
      <div className="w-16 h-16 bg-red-500/20 rounded-full flex items-center justify-center mx-auto mb-4">
        <span className="text-red-400 text-2xl">⚠️</span>
      </div>
      <h2 className="text-white text-xl font-bold mb-2">Something went wrong</h2>
      <p className="text-gray-400 text-sm mb-6">{error}</p>
      <button
        onClick={onRetry}
        className="bg-emerald-500 hover:bg-emerald-600 text-white px-6 py-2 rounded-lg font-semibold transition-colors"
      >
        Try Again
      </button>
    </div>
  </div>
)

const Home: React.FC = () => {
  const navigate = useNavigate()
  const { playButtonClick } = useAudio()
  
  // Use comprehensive user data hook
  const {
    profile,
    stats,
    recentScans,
    loading,
    error,
    refreshAll
  } = useUserData()
  
  // Local state for avatar selection
  const [showAvatarSelection, setShowAvatarSelection] = useState(false)
  const [selectedAvatar, setSelectedAvatar] = useState<string>('soldier')

  // Load selected avatar from localStorage
  React.useEffect(() => {
    const savedAvatar = localStorage.getItem(STORAGE_KEY)
    if (savedAvatar && AVATAR_OPTIONS.find(avatar => avatar.id === savedAvatar)) {
      setSelectedAvatar(savedAvatar)
    }
  }, [])

  // Get current avatar data
  const currentAvatar = AVATAR_OPTIONS.find(avatar => avatar.id === selectedAvatar) || AVATAR_OPTIONS[0]

  // Avatar change handler - now uses localStorage instead of database
  const handleAvatarChange = useCallback(async (avatarId: string) => {
    try {
      setShowAvatarSelection(false)
      setSelectedAvatar(avatarId)
      localStorage.setItem(STORAGE_KEY, avatarId)
      console.log('✅ Avatar saved to localStorage:', avatarId)
    } catch (err) {
      console.error('Failed to update avatar:', err)
    }
  }, [])

  const handleRetry = useCallback(() => {
    refreshAll()
  }, [refreshAll])

  // Error state
  if (error && !profile) {
    return <ErrorFallback error={error} onRetry={handleRetry} />
  }

  // Loading skeleton state
  if (loading.profile && !profile) {
    return (
      <div className="min-h-[calc(100dvh-4rem)] bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950 px-4 py-5 sm:p-6">
        <div className="max-w-4xl mx-auto space-y-5 animate-pulse">
          <div className="bg-slate-900/80 rounded-2xl p-5 border border-white/10 flex items-center gap-4">
            <div className="w-16 h-16 rounded-2xl bg-slate-800 shrink-0" />
            <div className="flex-1 space-y-2">
              <div className="h-3 w-24 bg-slate-800 rounded" />
              <div className="h-5 w-40 bg-slate-800 rounded" />
              <div className="h-3 w-52 bg-slate-800/80 rounded" />
            </div>
          </div>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            {[0, 1, 2, 3].map((i) => (
              <div key={i} className="bg-slate-900/80 rounded-2xl p-4 border border-white/10 space-y-2">
                <div className="h-3 w-20 bg-slate-800 rounded" />
                <div className="h-7 w-14 bg-slate-800 rounded" />
              </div>
            ))}
          </div>
          <div className="bg-slate-900/80 rounded-2xl p-4 border border-white/10 space-y-3">
            <div className="h-12 w-full bg-slate-800 rounded-xl" />
            <div className="grid grid-cols-3 gap-2">
              <div className="h-9 bg-slate-800/80 rounded-xl" />
              <div className="h-9 bg-slate-800/80 rounded-xl" />
              <div className="h-9 bg-slate-800/80 rounded-xl" />
            </div>
          </div>
          <div className="bg-slate-900/80 rounded-2xl p-5 border border-white/10 space-y-3">
            <div className="h-5 w-32 bg-slate-800 rounded" />
            <div className="h-14 bg-slate-800/70 rounded-xl" />
            <div className="h-14 bg-slate-800/70 rounded-xl" />
          </div>
        </div>
      </div>
    )
  }

  const fullName = `${profile?.first_name || ''} ${profile?.last_name || ''}`.trim()
  const totalScans = stats.total_scans
  const avgScore = stats.avg_score
  const successfulScans = stats.successful_scans
  const successRate = stats.success_rate

  return (
    <div className="min-h-[calc(100dvh-4rem)] bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950 px-4 py-5 sm:p-6">
      <div className="max-w-4xl mx-auto space-y-5">
        {/* Error notification */}
        {error && (
          <div className="p-3.5 bg-red-500/10 border border-red-500/30 rounded-xl text-red-300 text-sm">
            {error}
          </div>
        )}

        {/* Header Profile Section */}
        <div className="bg-slate-900/85 backdrop-blur-xl rounded-2xl p-4 sm:p-6 border border-white/10 shadow-xl">
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={() => {
                playButtonClick()
                setShowAvatarSelection(true)
              }}
              className="relative group shrink-0 rounded-2xl focus:outline-none active:scale-95 transition-transform"
              aria-label="Change avatar"
            >
              <img
                src={currentAvatar.path}
                alt={currentAvatar.name}
                className="w-16 h-16 rounded-2xl object-cover border-2 border-emerald-500/50 group-hover:border-emerald-400 transition-colors"
                onError={(e) => {
                  const target = e.target as HTMLImageElement
                  target.src = AVATAR_OPTIONS[0].path
                }}
              />
              <span className="absolute -bottom-1 -right-1 w-6 h-6 rounded-full bg-emerald-500 text-slate-950 text-[10px] font-black flex items-center justify-center border-2 border-slate-900 shadow">
                ✎
              </span>
            </button>

            <div className="min-w-0 flex-1">
              <p className="text-[10px] font-bold tracking-[0.16em] text-emerald-400 uppercase">
                Cadet Profile
              </p>
              <h2 className="text-lg sm:text-xl font-extrabold text-white truncate">
                {fullName || 'User'}
              </h2>
              <p className="text-slate-400 text-xs sm:text-sm truncate">
                {profile?.email}
              </p>
              <div className="flex flex-wrap items-center gap-1.5 mt-2">
                <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-slate-800/90 text-slate-300 border border-white/5">
                  ID: {profile?.id_number || 'N/A'}
                </span>
                <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-slate-800/90 text-slate-300 border border-white/5">
                  Age: {profile?.age || 'N/A'}
                </span>
                <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-300 border border-emerald-500/20">
                  {currentAvatar.name}
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Stats Grid */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <div className="bg-slate-900/80 backdrop-blur-sm rounded-2xl p-4 border border-white/10">
            <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
              Total Scans
            </div>
            <div className="text-2xl font-black text-emerald-400 mt-1">
              {totalScans}
            </div>
          </div>
          <div className="bg-slate-900/80 backdrop-blur-sm rounded-2xl p-4 border border-white/10">
            <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
              Avg Score
            </div>
            <div className="text-2xl font-black text-emerald-400 mt-1">
              {avgScore}%
            </div>
          </div>
          <div className="bg-slate-900/80 backdrop-blur-sm rounded-2xl p-4 border border-white/10">
            <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
              Success Rate
            </div>
            <div className="text-2xl font-black text-emerald-400 mt-1">
              {successRate}%
            </div>
          </div>
          <div className="bg-slate-900/80 backdrop-blur-sm rounded-2xl p-4 border border-white/10">
            <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
              Passed
            </div>
            <div className="text-2xl font-black text-emerald-400 mt-1">
              {successfulScans}
            </div>
          </div>
        </div>

        {/* Primary Action + Quick Drill Shortcuts */}
        <div className="bg-slate-900/80 backdrop-blur-xl rounded-2xl p-4 border border-emerald-500/20 space-y-3">
          <button
            onClick={() => {
              playButtonClick()
              navigate('/camera')
            }}
            className="w-full bg-gradient-to-r from-emerald-500 to-emerald-600 hover:from-emerald-400 hover:to-emerald-500 active:scale-[0.99] py-4 px-5 rounded-xl text-slate-950 font-black text-base transition-all duration-200 shadow-lg shadow-emerald-500/20 flex items-center justify-center gap-2.5"
          >
            <svg
              className="w-5 h-5"
              fill="none"
              stroke="currentColor"
              strokeWidth={2.2}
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
            <span>Start Posture Scan</span>
          </button>

          <div className="grid grid-cols-3 gap-2">
            {[
              { label: 'Salutation', icon: '🫡' },
              { label: 'Marching', icon: '🚶' },
              { label: 'Attention', icon: '🧍' },
            ].map((drill) => (
              <button
                key={drill.label}
                onClick={() => {
                  playButtonClick()
                  navigate('/camera')
                }}
                className="flex items-center justify-center gap-1.5 py-2 px-2 rounded-xl bg-slate-950/70 hover:bg-slate-800 border border-white/10 text-slate-200 text-xs font-semibold transition-colors active:scale-[0.98]"
              >
                <span aria-hidden="true">{drill.icon}</span>
                <span className="truncate">{drill.label}</span>
              </button>
            ))}
          </div>
        </div>

        {/* Recent Scans */}
        <div className="bg-slate-900/80 backdrop-blur-xl rounded-2xl p-4 sm:p-6 border border-white/10">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-base sm:text-lg font-extrabold text-white">
              Recent Scans
            </h3>
            {recentScans.length > 0 && (
              <span className="text-[11px] font-semibold px-2.5 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-white/5">
                Last {recentScans.length}
              </span>
            )}
          </div>
          <Suspense fallback={<div className="text-center py-8 text-slate-400 text-sm">Loading scans...</div>}>
            <RecentScans scans={recentScans.map(scan => ({
              id: scan.id,
              postureType: scan.posture_type.charAt(0).toUpperCase() + scan.posture_type.slice(1),
              score: scan.score,
              success: scan.success,
              date: new Date(scan.scan_date).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })
            }))} />
          </Suspense>
        </div>
      </div>

      {/* Shared Mobile Bottom-Sheet Avatar Selector */}
      <AvatarSelectorModal
        isOpen={showAvatarSelection}
        selectedAvatar={selectedAvatar}
        onSelect={handleAvatarChange}
        onClose={() => setShowAvatarSelection(false)}
        onButtonClick={playButtonClick}
      />
    </div>
  )
}

export default Home