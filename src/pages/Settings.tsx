import { useNavigate } from 'react-router';
import { useUserData } from '../hooks/useUserData';
import supabase from '../supabase';
import { useState, useEffect } from 'react';
import toast from 'react-hot-toast';
import AudioControls from '../components/AudioControls';
import { useAudio } from '../contexts/AudioContext';

// Military-themed avatar options from public assets
const AVATAR_OPTIONS = [
  { id: 'soldier', name: 'Soldier', path: '/avatars/soldier.png' },
  { id: 'cadet', name: 'Cadet', path: '/avatars/cadet.png' },
  { id: 'helmet', name: 'Helmet', path: '/avatars/helmet.png' },
  { id: 'badge', name: 'Badge', path: '/avatars/badge.png' },
  { id: 'girl', name: 'Female Officer', path: '/avatars/girl.png' },
  { id: 'gun', name: 'Weapon Specialist', path: '/avatars/gun.png' },
  { id: 'tank', name: 'Tank Commander', path: '/avatars/tank.png' },
  { id: 'parachute', name: 'Paratrooper', path: '/avatars/parachute.png' },
  { id: 'flag', name: 'Flag Bearer', path: '/avatars/flag.png' },
  { id: 'aim', name: 'Marksman', path: '/avatars/aim.png' }
] as const;

const STORAGE_KEY = 'alignmate_selected_avatar';

export const Settings = () => {
  const navigate = useNavigate();
  const { playButtonClick } = useAudio();
  
  // Use comprehensive user data hook
  const {
    profile,
    stats,
    loading
  } = useUserData();

  // Avatar selection state
  const [selectedAvatar, setSelectedAvatar] = useState<string>('soldier');
  const [showAvatarSelector, setShowAvatarSelector] = useState(false);

  // Load selected avatar from localStorage on component mount
  useEffect(() => {
    const savedAvatar = localStorage.getItem(STORAGE_KEY);
    if (savedAvatar && AVATAR_OPTIONS.find(avatar => avatar.id === savedAvatar)) {
      setSelectedAvatar(savedAvatar);
    }
  }, []);

  // Save avatar selection to localStorage
  const handleAvatarSelect = (avatarId: string) => {
    setSelectedAvatar(avatarId);
    localStorage.setItem(STORAGE_KEY, avatarId);
    setShowAvatarSelector(false);
    
    const selectedAvatarName = AVATAR_OPTIONS.find(avatar => avatar.id === avatarId)?.name || 'Unknown';
    toast.success(`🎭 Avatar updated! Now serving as: ${selectedAvatarName}`);
    
    console.log('✅ Avatar saved to localStorage:', avatarId);
  };

  // Get current avatar data
  const currentAvatar = AVATAR_OPTIONS.find(avatar => avatar.id === selectedAvatar) || AVATAR_OPTIONS[0];

  const handleSignOut = async () => {
    try {
      const signOutToast = toast.loading('🛡️ Ending tactical session...');
      
      await supabase.auth.signOut();
      
      toast.success('👋 Mission complete! Signed out successfully!', { id: signOutToast });
      navigate('/');
    } catch (error) {
      console.error('Error signing out:', error);
      toast.error('❌ Failed to sign out. Please try again.');
    }
  };

  if (loading.profile) {
    return (
      <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900 flex items-center justify-center relative overflow-hidden">
        {/* Military grid background */}
        <div className="absolute inset-0">
          <div className="absolute inset-0 bg-[linear-gradient(rgba(5,150,105,0.03)_1px,transparent_1px),linear-gradient(90deg,rgba(5,150,105,0.03)_1px,transparent_1px)] bg-[size:20px_20px]"></div>
          <div className="absolute inset-0 bg-gradient-to-br from-emerald-500/5 via-transparent to-emerald-500/5"></div>
        </div>
        <div className="text-center relative">
          <div className="w-16 h-16 border-4 border-emerald-500/30 border-t-emerald-500 rounded-full animate-spin mx-auto mb-6"></div>
          <p className="text-white text-xl font-bold">LOADING CONFIG...</p>
          <div className="flex items-center justify-center space-x-2 mt-3">
            <div className="w-2 h-2 bg-emerald-500 rounded-full animate-bounce"></div>
            <div className="w-2 h-2 bg-emerald-500 rounded-full animate-bounce delay-100"></div>
            <div className="w-2 h-2 bg-emerald-500 rounded-full animate-bounce delay-200"></div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-[calc(100dvh-4rem)] bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950">
      {/* Compact Header */}
      <header className="bg-slate-950/85 backdrop-blur-xl border-b border-white/10">
        <div className="max-w-3xl mx-auto px-4 py-4 flex items-center gap-3">
          <div className="w-10 h-10 bg-emerald-500/15 border border-emerald-500/30 rounded-xl flex items-center justify-center text-emerald-400">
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
          </div>
          <div>
            <h1 className="text-white text-xl font-extrabold leading-tight">Settings</h1>
            <p className="text-slate-400 text-xs">Account &amp; System Configuration</p>
          </div>
        </div>
      </header>

      <div className="max-w-3xl mx-auto px-4 py-5 space-y-5">
        {/* Profile Section — compact native grouped list */}
        <section className="bg-slate-900/85 backdrop-blur-xl rounded-2xl border border-white/10 overflow-hidden shadow-xl">
          <div className="px-4 py-3 border-b border-white/5 flex items-center justify-between">
            <h2 className="text-[11px] font-bold tracking-[0.16em] text-emerald-400 uppercase">
              Profile Information
            </h2>
            <button
              type="button"
              onClick={() => {
                playButtonClick();
                setShowAvatarSelector(true);
              }}
              className="text-xs font-semibold text-emerald-400 hover:text-emerald-300 transition-colors"
            >
              Change Avatar
            </button>
          </div>

          {profile && (
            <div>
              {/* Avatar Row */}
              <div className="px-4 py-3.5 flex items-center gap-3.5 border-b border-white/5">
                <button
                  type="button"
                  onClick={() => {
                    playButtonClick();
                    setShowAvatarSelector(true);
                  }}
                  className="relative shrink-0 active:scale-95 transition-transform"
                  aria-label="Change avatar"
                >
                  <img
                    src={currentAvatar.path}
                    alt={currentAvatar.name}
                    className="w-14 h-14 rounded-2xl object-cover border-2 border-emerald-500/50"
                    onError={(e) => {
                      const target = e.target as HTMLImageElement;
                      target.src = AVATAR_OPTIONS[0].path;
                    }}
                  />
                  <span className="absolute -bottom-1 -right-1 w-5 h-5 bg-emerald-500 text-slate-950 rounded-full flex items-center justify-center text-[10px] font-black border-2 border-slate-900">
                    ✎
                  </span>
                </button>
                <div className="min-w-0">
                  <p className="text-white font-bold text-base truncate">
                    {`${profile.first_name || ''} ${profile.last_name || ''}`.trim() || 'Cadet'}
                  </p>
                  <p className="text-emerald-300 text-xs font-medium">
                    Avatar: {currentAvatar.name}
                  </p>
                </div>
              </div>

              {/* Native Grouped Rows */}
              <div className="divide-y divide-white/5 text-sm">
                <div className="px-4 py-3 flex items-center justify-between gap-4">
                  <span className="text-slate-400 shrink-0">Email</span>
                  <span className="text-white font-medium truncate text-right">
                    {profile.email || '—'}
                  </span>
                </div>
                <div className="px-4 py-3 flex items-center justify-between gap-4">
                  <span className="text-slate-400 shrink-0">ID Number</span>
                  <span className="text-white font-medium truncate text-right">
                    {profile.id_number || '—'}
                  </span>
                </div>
                <div className="px-4 py-3 flex items-center justify-between gap-4">
                  <span className="text-slate-400 shrink-0">Age</span>
                  <span className="text-white font-medium text-right">
                    {profile.age ?? '—'}
                  </span>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Audio Controls Section */}
        <section className="bg-slate-900/85 backdrop-blur-xl rounded-2xl border border-white/10 overflow-hidden shadow-xl">
          <div className="px-4 py-3 border-b border-white/5">
            <h2 className="text-[11px] font-bold tracking-[0.16em] text-emerald-400 uppercase">
              Audio Settings
            </h2>
          </div>
          <div className="p-4">
            <AudioControls />
          </div>
        </section>

        {/* Performance Summary */}
        <section className="bg-slate-900/85 backdrop-blur-xl rounded-2xl border border-white/10 overflow-hidden shadow-xl">
          <div className="px-4 py-3 border-b border-white/5">
            <h2 className="text-[11px] font-bold tracking-[0.16em] text-emerald-400 uppercase">
              Performance Summary
            </h2>
          </div>
          <div className="p-4 grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <div className="bg-slate-950/60 rounded-xl p-3 border border-white/5">
              <div className="text-xl font-black text-emerald-400">{stats.total_scans}</div>
              <div className="text-slate-400 text-[11px] font-semibold mt-0.5">Total Scans</div>
            </div>
            <div className="bg-slate-950/60 rounded-xl p-3 border border-white/5">
              <div className="text-xl font-black text-emerald-400">{stats.avg_score}%</div>
              <div className="text-slate-400 text-[11px] font-semibold mt-0.5">Avg Score</div>
            </div>
            <div className="bg-slate-950/60 rounded-xl p-3 border border-white/5">
              <div className="text-xl font-black text-emerald-400">{stats.best_score}%</div>
              <div className="text-slate-400 text-[11px] font-semibold mt-0.5">Best Score</div>
            </div>
            <div className="bg-slate-950/60 rounded-xl p-3 border border-white/5">
              <div className="text-xl font-black text-emerald-400">{stats.streak_days}</div>
              <div className="text-slate-400 text-[11px] font-semibold mt-0.5">Streak Days</div>
            </div>
          </div>
        </section>

        {/* Sign Out Button */}
        <button
          type="button"
          onClick={() => {
            playButtonClick();
            handleSignOut();
          }}
          className="w-full bg-red-500/15 hover:bg-red-500/25 active:scale-[0.98] text-red-300 border border-red-500/35 py-3.5 rounded-2xl font-bold text-sm transition-all duration-200 flex items-center justify-center gap-2"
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
            <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
            <polyline points="16 17 21 12 16 7" />
            <line x1="21" y1="12" x2="9" y2="12" />
          </svg>
          <span>Sign Out</span>
        </button>
      </div>

      {/* Avatar Selector Modal */}
      {showAvatarSelector && (
        <div className="fixed inset-0 bg-black/50 backdrop-blur-sm flex items-center justify-center z-50 p-4">
          <div className="bg-gradient-to-br from-slate-800/95 to-slate-900/95 backdrop-blur-xl rounded-2xl p-6 max-w-2xl w-full border border-emerald-500/30 shadow-2xl max-h-[80vh] overflow-y-auto">
            <div className="flex items-center justify-between mb-6">
              <div className="flex items-center space-x-3">
                <div className="w-8 h-8 bg-gradient-to-br from-emerald-500 to-emerald-600 rounded-lg flex items-center justify-center">
                  <span className="text-white text-sm">🎭</span>
                </div>
                <h3 className="text-xl font-black text-white">SELECT AVATAR</h3>
              </div>
              <button
                onClick={() => {
                  playButtonClick();
                  setShowAvatarSelector(false);
                }}
                className="text-gray-400 hover:text-white transition-colors p-2 hover:bg-slate-700/50 rounded-lg"
              >
                <span className="text-xl">✕</span>
              </button>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-4">
              {AVATAR_OPTIONS.map((avatar) => {
                const isSelected = selectedAvatar === avatar.id;
                return (
                  <button
                    key={avatar.id}
                    onClick={() => {
                      playButtonClick();
                      handleAvatarSelect(avatar.id);
                    }}
                    className={`relative p-3 rounded-xl transition-all duration-200 transform hover:scale-105 ${
                      isSelected
                        ? 'bg-emerald-500/20 border-2 border-emerald-500 shadow-lg shadow-emerald-500/25'
                        : 'bg-slate-700/50 border-2 border-slate-600 hover:border-emerald-400 hover:bg-slate-600/50'
                    }`}
                  >
                    <img
                      src={avatar.path}
                      alt={avatar.name}
                      className="w-full aspect-square rounded-lg object-cover mb-2"
                      onError={(e) => {
                        const target = e.target as HTMLImageElement;
                        target.style.display = 'none';
                      }}
                    />
                    <p className="text-white text-xs font-bold text-center">{avatar.name}</p>
                    {isSelected && (
                      <div className="absolute top-1 right-1 w-6 h-6 bg-emerald-500 rounded-full flex items-center justify-center shadow-lg">
                        <span className="text-white text-xs">✓</span>
                      </div>
                    )}
                  </button>
                );
              })}
            </div>

            <div className="mt-6 p-4 bg-emerald-500/10 border border-emerald-500/20 rounded-xl">
              <div className="flex items-center space-x-2 mb-2">
                <span className="text-emerald-400">🔒</span>
                <p className="text-emerald-300 text-sm font-bold">Security Note</p>
              </div>
              <p className="text-emerald-200 text-xs">
                Avatars are stored locally in your browser and use secure military-themed assets.
                No file uploads are allowed to prevent security vulnerabilities.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default Settings;