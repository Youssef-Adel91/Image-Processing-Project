'use client'

import { useRef, useState } from 'react'

interface Props {
  taskId:            string
  filename:          string
  anomalyTimestamps: string[]
  apiUrl:            string
}

function tsToSeconds(ts: string): number {
  const [mm, ss] = ts.split(':').map(Number)
  return (mm || 0) * 60 + (ss || 0)
}

function formatDuration(secs: number): string {
  const m = Math.floor(secs / 60)
  const s = Math.floor(secs % 60)
  return `${m}m ${s}s`
}

export default function ResultsViewer({
  taskId,
  filename,
  anomalyTimestamps,
  apiUrl,
}: Props) {
  const videoRef              = useRef<HTMLVideoElement>(null)
  const [currentTs, setCurrentTs] = useState<string | null>(null)
  const [videoError, setVideoError] = useState(false)
  const [showAll,    setShowAll]    = useState(false)

  const videoSrc = `${apiUrl}/video/${taskId}`

  const seekTo = (ts: string) => {
    const secs = tsToSeconds(ts)
    if (videoRef.current) {
      videoRef.current.currentTime = secs
      videoRef.current.play().catch(() => {})
    }
    setCurrentTs(ts)
  }

  const displayedTs = showAll ? anomalyTimestamps : anomalyTimestamps.slice(0, 20)
  const totalAnomalySeconds = anomalyTimestamps.length  // 1 unique per second

  return (
    <div className="w-full max-w-6xl mx-auto px-2">
      {/* ── Header ──────────────────────────────────────────────── */}
      <div className="flex items-start justify-between mb-6 flex-wrap gap-3">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            <span className="text-xs font-medium text-emerald-400 uppercase tracking-widest">
              Analysis Complete
            </span>
          </div>
          <h1 className="text-2xl font-bold text-slate-100 truncate max-w-xl">{filename}</h1>
        </div>

        {/* Stats badges */}
        <div className="flex gap-3 flex-wrap">
          <div className="glass px-4 py-2 rounded-xl text-center min-w-[80px]">
            <div className="text-xl font-black text-red-400">{anomalyTimestamps.length}</div>
            <div className="text-[10px] text-slate-500 mt-0.5">Anomaly Moments</div>
          </div>
          <div className="glass px-4 py-2 rounded-xl text-center min-w-[80px]">
            <div className="text-xl font-black text-violet-400">
              {formatDuration(totalAnomalySeconds)}
            </div>
            <div className="text-[10px] text-slate-500 mt-0.5">Total Anomaly Time</div>
          </div>
          <div className="glass px-4 py-2 rounded-xl text-center min-w-[80px]">
            <div className="text-xl font-black text-cyan-400">MNAD</div>
            <div className="text-[10px] text-slate-500 mt-0.5">v3 Dual-Memory</div>
          </div>
        </div>
      </div>

      {/* ── Main content ─────────────────────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* Video Player — takes 2 columns */}
        <div className="lg:col-span-2">
          <div className="glass rounded-2xl overflow-hidden">
            {videoError ? (
              <div className="aspect-video flex flex-col items-center justify-center bg-white/3 text-slate-400">
                <div className="text-4xl mb-3">🎬</div>
                <p className="text-sm font-medium mb-1">Video unavailable</p>
                <p className="text-xs text-slate-500">
                  The annotated video could not be loaded.
                  <br />Try refreshing the page.
                </p>
              </div>
            ) : (
              <video
                ref={videoRef}
                id="anomaly-video-player"
                src={videoSrc}
                controls
                className="w-full aspect-video bg-black"
                preload="metadata"
                onError={() => setVideoError(true)}
              >
                Your browser does not support the video tag.
              </video>
            )}

            {/* Current timestamp indicator */}
            {currentTs && (
              <div className="px-4 py-2.5 border-t border-white/5 flex items-center gap-2 text-xs">
                <span className="text-slate-500">Seeking to:</span>
                <span className="font-mono font-semibold text-red-400">{currentTs}</span>
                <span className="text-slate-600">·</span>
                <span className="text-slate-400">
                  {tsToSeconds(currentTs)}s
                </span>
                <button
                  onClick={() => {
                    if (videoRef.current) videoRef.current.pause()
                    setCurrentTs(null)
                  }}
                  className="ml-auto text-slate-500 hover:text-white transition-colors"
                >
                  ✕
                </button>
              </div>
            )}
          </div>

          {/* Download link */}
          <div className="mt-3 flex items-center justify-between px-1">
            <p className="text-xs text-slate-500">
              Red circles highlight anomalous regions detected by MNAD v3
            </p>
            <a
              href={videoSrc}
              download={`anomaly_${taskId}.mp4`}
              className="text-xs text-violet-400 hover:text-violet-300 flex items-center gap-1 transition-colors"
            >
              ↓ Download
            </a>
          </div>
        </div>

        {/* Timestamps Panel */}
        <div className="lg:col-span-1">
          <div className="glass rounded-2xl h-full flex flex-col">
            {/* Header */}
            <div className="px-5 py-4 border-b border-white/5 flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-slate-200">Anomaly Timeline</h2>
                <p className="text-xs text-slate-500 mt-0.5">Click any timestamp to seek</p>
              </div>
              <div className="w-7 h-7 rounded-full bg-red-500/15 border border-red-500/25 flex items-center justify-center text-xs font-bold text-red-400">
                {anomalyTimestamps.length}
              </div>
            </div>

            {/* Timestamp list */}
            <div className="flex-1 overflow-y-auto px-3 py-3 space-y-1.5" style={{ maxHeight: '420px' }}>
              {anomalyTimestamps.length === 0 ? (
                <div className="flex flex-col items-center justify-center py-12 text-slate-500">
                  <div className="text-3xl mb-3">🎉</div>
                  <p className="text-sm font-medium">No anomalies detected!</p>
                  <p className="text-xs mt-1">The video appears normal.</p>
                </div>
              ) : (
                displayedTs.map((ts, i) => (
                  <button
                    key={`${ts}-${i}`}
                    id={`ts-${ts.replace(':', '-')}`}
                    onClick={() => seekTo(ts)}
                    className={`
                      anomaly-chip w-full flex items-center justify-between px-4 py-2.5 rounded-xl text-left transition-all duration-200
                      ${currentTs === ts ? 'ring-1 ring-red-500/50 scale-[1.02]' : ''}
                    `}
                  >
                    <div className="flex items-center gap-3">
                      {/* Index number */}
                      <span className="text-[10px] text-slate-600 w-5 text-right shrink-0">
                        {i + 1}
                      </span>
                      {/* Red dot */}
                      <span
                        className={`w-1.5 h-1.5 rounded-full bg-red-400 shrink-0 ${
                          currentTs === ts ? 'animate-pulse' : ''
                        }`}
                      />
                      {/* Timestamp */}
                      <span className="font-mono text-sm font-semibold">{ts}</span>
                    </div>

                    {/* Seek icon */}
                    <span className="text-xs text-slate-600 group-hover:text-slate-300">▶</span>
                  </button>
                ))
              )}
            </div>

            {/* Show more / less */}
            {anomalyTimestamps.length > 20 && (
              <div className="px-5 py-3 border-t border-white/5">
                <button
                  onClick={() => setShowAll(!showAll)}
                  className="w-full text-xs text-violet-400 hover:text-violet-300 transition-colors py-1"
                >
                  {showAll
                    ? '↑ Show fewer'
                    : `↓ Show all ${anomalyTimestamps.length} timestamps`}
                </button>
              </div>
            )}

            {/* Quick-jump buttons for grouped timestamps */}
            {anomalyTimestamps.length > 0 && (
              <div className="px-5 py-4 border-t border-white/5">
                <p className="text-[10px] text-slate-600 uppercase tracking-widest mb-2">
                  Quick Jump
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {['first', 'middle', 'last'].map((pos) => {
                    const idx =
                      pos === 'first'  ? 0 :
                      pos === 'middle' ? Math.floor(anomalyTimestamps.length / 2) :
                                          anomalyTimestamps.length - 1
                    const ts = anomalyTimestamps[idx]
                    if (!ts) return null
                    return (
                      <button
                        key={pos}
                        onClick={() => seekTo(ts)}
                        className="text-xs px-3 py-1 rounded-lg bg-white/5 hover:bg-violet-500/15 border border-white/8 hover:border-violet-500/30 text-slate-400 hover:text-violet-300 transition-all"
                      >
                        {pos.charAt(0).toUpperCase() + pos.slice(1)}: {ts}
                      </button>
                    )
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* ── Model info bar ──────────────────────────────────────── */}
      <div className="mt-5 glass rounded-xl px-5 py-3 flex flex-wrap gap-4 items-center text-xs text-slate-500">
        <span>🧠 MNAD v3 · Dual-Memory Autoencoder</span>
        <span>|</span>
        <span>🌊 Farneback Optical Flow</span>
        <span>|</span>
        <span>📐 128×128 · 5-frame clips</span>
        <span>|</span>
        <span>📊 AUC 81% on CUHK Avenue</span>
      </div>
    </div>
  )
}
