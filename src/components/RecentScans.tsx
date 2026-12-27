import React from 'react'

type Scan = {
  id: string
  postureType: string
  score: number
  success: boolean
  date: string
}

type Props = { scans: Scan[] }

const getDrillIcon = (postureType: string): string => {
  const lower = postureType.toLowerCase()
  if (lower.includes('salut')) return '🫡'
  if (lower.includes('march')) return '🚶'
  return '🧍'
}

const RecentScans: React.FC<Props> = ({ scans }) => {
  if (!scans || scans.length === 0) {
    return (
      <div className="text-center py-8 px-4 rounded-xl bg-slate-950/50 border border-dashed border-white/10">
        <div className="text-2xl mb-2" aria-hidden="true">🎯</div>
        <p className="text-slate-200 text-sm font-semibold">No scans recorded yet</p>
        <p className="text-slate-400 text-xs mt-1">
          Start a posture scan above to track your drill scores here.
        </p>
      </div>
    )
  }

  return (
    <div className="space-y-2.5">
      {scans.map((s) => (
        <div
          key={s.id}
          className="bg-slate-950/65 border border-white/5 rounded-xl px-3.5 py-3 flex items-center justify-between gap-3"
        >
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-10 h-10 shrink-0 bg-slate-800/90 border border-white/10 rounded-xl flex items-center justify-center text-lg">
              <span aria-hidden="true">{getDrillIcon(s.postureType)}</span>
            </div>
            <div className="min-w-0">
              <div className="text-white text-sm font-bold truncate">
                {s.postureType}
              </div>
              <div className="text-slate-400 text-xs">{s.date}</div>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <span
              className={`text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full border ${
                s.success
                  ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                  : 'bg-red-500/15 text-red-300 border-red-500/30'
              }`}
            >
              {s.success ? 'PASS' : 'ADJUST'}
            </span>
            <div
              className={`text-lg font-black min-w-[44px] text-right ${
                s.success ? 'text-emerald-400' : 'text-red-400'
              }`}
            >
              {s.score}%
            </div>
          </div>
        </div>
      ))}
    </div>
  )
}

export default RecentScans
