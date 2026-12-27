import React from 'react'

// eslint-disable-next-line react-refresh/only-export-components
export const AVATAR_OPTIONS = [
  { id: 'soldier', name: 'Soldier', path: '/avatars/soldier.png' },
  { id: 'cadet', name: 'Cadet', path: '/avatars/cadet.png' },
  { id: 'helmet', name: 'Helmet', path: '/avatars/helmet.png' },
  { id: 'badge', name: 'Badge', path: '/avatars/badge.png' },
  { id: 'girl', name: 'Female Officer', path: '/avatars/girl.png' },
  { id: 'gun', name: 'Weapon Specialist', path: '/avatars/gun.png' },
  { id: 'tank', name: 'Tank Commander', path: '/avatars/tank.png' },
  { id: 'parachute', name: 'Paratrooper', path: '/avatars/parachute.png' },
  { id: 'flag', name: 'Flag Bearer', path: '/avatars/flag.png' },
  { id: 'aim', name: 'Marksman', path: '/avatars/aim.png' },
] as const

export const AVATAR_STORAGE_KEY = 'alignmate_selected_avatar'

interface AvatarSelectorModalProps {
  isOpen: boolean
  selectedAvatar: string
  onSelect: (avatarId: string) => void
  onClose: () => void
  onButtonClick?: () => void
}

export const AvatarSelectorModal: React.FC<AvatarSelectorModalProps> = ({
  isOpen,
  selectedAvatar,
  onSelect,
  onClose,
  onButtonClick,
}) => {
  if (!isOpen) return null

  return (
    <div
      className="fixed inset-0 bg-black/65 backdrop-blur-sm flex items-end sm:items-center justify-center z-50 sm:p-4"
      onClick={() => {
        onButtonClick?.()
        onClose()
      }}
      role="dialog"
      aria-modal="true"
      aria-label="Choose Avatar"
    >
      <div
        className="bg-slate-900/95 backdrop-blur-xl rounded-t-3xl sm:rounded-2xl p-5 pb-[calc(1.25rem+env(safe-area-inset-bottom))] sm:p-6 max-w-xl w-full border-t sm:border border-white/15 shadow-2xl max-h-[82dvh] overflow-y-auto"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Mobile grab handle */}
        <div className="w-10 h-1 bg-slate-700 rounded-full mx-auto mb-4 sm:hidden" />

        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-lg font-extrabold text-white">Choose Avatar</h3>
            <p className="text-slate-400 text-xs mt-0.5">
              Stored locally on your device
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              onButtonClick?.()
              onClose()
            }}
            aria-label="Close avatar picker"
            className="w-9 h-9 rounded-full bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white flex items-center justify-center transition-colors"
          >
            <svg
              className="w-4 h-4"
              fill="none"
              stroke="currentColor"
              strokeWidth={2}
              strokeLinecap="round"
              strokeLinejoin="round"
              viewBox="0 0 24 24"
              aria-hidden="true"
            >
              <line x1="18" y1="6" x2="6" y2="18" />
              <line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        </div>

        <div className="grid grid-cols-3 sm:grid-cols-5 gap-2.5">
          {AVATAR_OPTIONS.map((avatar) => {
            const isSelected = selectedAvatar === avatar.id
            return (
              <button
                key={avatar.id}
                type="button"
                onClick={() => {
                  onButtonClick?.()
                  onSelect(avatar.id)
                }}
                className={`relative p-2 rounded-2xl transition-all duration-150 active:scale-95 ${
                  isSelected
                    ? 'bg-emerald-500/15 border-2 border-emerald-400 shadow-lg shadow-emerald-500/15'
                    : 'bg-slate-800/70 border border-white/10 hover:border-emerald-400/50'
                }`}
              >
                <img
                  src={avatar.path}
                  alt={avatar.name}
                  className="w-full aspect-square rounded-xl object-cover mb-1.5"
                  onError={(e) => {
                    const target = e.target as HTMLImageElement
                    target.style.display = 'none'
                  }}
                />
                <p className="text-white text-[11px] font-semibold text-center truncate">
                  {avatar.name}
                </p>
                {isSelected && (
                  <span className="absolute top-1.5 right-1.5 w-5 h-5 bg-emerald-400 text-slate-950 rounded-full flex items-center justify-center text-[10px] font-black shadow">
                    ✓
                  </span>
                )}
              </button>
            )
          })}
        </div>
      </div>
    </div>
  )
}

export default AvatarSelectorModal
