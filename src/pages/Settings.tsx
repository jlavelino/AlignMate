import { useNavigate } from 'react-router';
import { useUserData } from '../hooks/useUserData';
import supabase from '../supabase';
import { useState, useEffect } from 'react';
import toast from 'react-hot-toast';
import AudioControls from '../components/AudioControls';
import { useAudio } from '../contexts/AudioContext';
import AvatarSelectorModal, {
  AVATAR_OPTIONS,
  AVATAR_STORAGE_KEY as STORAGE_KEY,
} from '../components/AvatarSelectorModal';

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
      <div className="min-h-[calc(100dvh-4rem)] bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950">
        <div className="bg-slate-950/85 border-b border-white/10">
          <div className="max-w-3xl mx-auto px-4 py-4 flex items-center gap-3 animate-pulse">
            <div className="w-10 h-10 rounded-xl bg-slate-800" />
            <div className="space-y-1.5">
              <div className="h-5 w-24 bg-slate-800 rounded" />
              <div className="h-3 w-40 bg-slate-800/80 rounded" />
            </div>
          </div>
        </div>
        <div className="max-w-3xl mx-auto px-4 py-5 space-y-5 animate-pulse">
          <div className="bg-slate-900/80 rounded-2xl border border-white/10 p-4 space-y-4">
            <div className="flex items-center gap-3.5">
              <div className="w-14 h-14 rounded-2xl bg-slate-800" />
              <div className="space-y-2 flex-1">
                <div className="h-4 w-36 bg-slate-800 rounded" />
                <div className="h-3 w-24 bg-slate-800/80 rounded" />
              </div>
            </div>
            <div className="h-10 bg-slate-800/70 rounded-xl" />
            <div className="h-10 bg-slate-800/70 rounded-xl" />
            <div className="h-10 bg-slate-800/70 rounded-xl" />
          </div>
          <div className="bg-slate-900/80 rounded-2xl border border-white/10 p-4 space-y-3">
            <div className="h-4 w-32 bg-slate-800 rounded" />
            <div className="h-12 bg-slate-800/70 rounded-xl" />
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

      {/* Shared Mobile Bottom-Sheet Avatar Selector */}
      <AvatarSelectorModal
        isOpen={showAvatarSelector}
        selectedAvatar={selectedAvatar}
        onSelect={handleAvatarSelect}
        onClose={() => setShowAvatarSelector(false)}
        onButtonClick={playButtonClick}
      />
    </div>
  );
};

export default Settings;