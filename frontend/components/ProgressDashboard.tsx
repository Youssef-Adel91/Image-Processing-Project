'use client'

import { useEffect, useState } from 'react'

interface Props {
  status:          'pending' | 'processing' | 'failed'
  filename:        string
  progressMessage: string
  error:           string | null
  onRetry:         () => void
}

// Rotating messages shown during "processing" stage
const PROCESSING_MESSAGES = [
  '🌊 Computing Farneback Optical Flow…',
  '🧠 Running MNAD v3 Inference…',
  '🔍 Analysing Memory Attention…',
  '📊 Scoring Anomaly Frames…',
  '🎨 Drawing Anomaly Circles…',
  '🎬 Encoding Output Video…',
]

const STAGE_ICONS: Record<string, string> = {
  pending:    '⏳',
  processing: '🔄',
  failed:     '❌',
}

const STAGE_COLORS: Record<string, string> = {
  pending:    'text-amber-400',
  processing: 'text-violet-400',
  failed:     'text-red-400',
}

export default function ProgressDashboard({
  status,
  filename,
  progressMessage,
  error,
  onRetry,
}: Props) {
  const [msgIdx, setMsgIdx]     = useState(0)
  const [dots,   setDots]       = useState(0)

  // Rotate processing messages every 3 seconds
  useEffect(() => {
    if (status !== 'processing') return
    const id = setInterval(() => {
      setMsgIdx((i) => (i + 1) % PROCESSING_MESSAGES.length)
    }, 3000)
    return () => clearInterval(id)
  }, [status])

  // Animated dots
  useEffect(() => {
    const id = setInterval(() => setDots((d) => (d + 1) % 4), 500)
    return () => clearInterval(id)
  }, [])

  const dotsStr = '.'.repeat(dots)

  return (
    <div className="w-full max-w-xl mx-auto">
      {/* Main card */}
      <div className="glass rounded-3xl p-8 text-center">
        {/* Icon */}
        <div className="relative inline-flex items-center justify-center mb-6">
          {status === 'processing' && (
            <>
              {/* Outer spinning ring */}
              <div className="absolute w-24 h-24 rounded-full border-2 border-violet-500/20 border-t-violet-500 animate-spin" />
              {/* Middle pulsing ring */}
              <div className="absolute w-20 h-20 rounded-full border border-cyan-500/20 animate-ping" />
            </>
          )}
          <div
            className={`
              w-16 h-16 rounded-2xl flex items-center justify-center text-3xl
              ${status === 'processing' ? 'bg-violet-500/10 border border-violet-500/20' : ''}
              ${status === 'pending'    ? 'bg-amber-500/10 border border-amber-500/20' : ''}
              ${status === 'failed'     ? 'bg-red-500/10 border border-red-500/20' : ''}
            `}
          >
            {status === 'processing'
              ? <span className="animate-spin-slow">⚙️</span>
              : STAGE_ICONS[status]}
          </div>
        </div>

        {/* Status heading */}
        <h2 className={`text-xl font-bold mb-1 ${STAGE_COLORS[status]}`}>
          {status === 'pending'    && `Queued${dotsStr}`}
          {status === 'processing' && `Analysing Video${dotsStr}`}
          {status === 'failed'     && 'Processing Failed'}
        </h2>

        {/* Filename */}
        <p className="text-sm text-slate-500 mb-6 truncate max-w-full px-4">{filename}</p>

        {status === 'failed' ? (
          /* Error state */
          <div className="space-y-4">
            <div className="bg-red-500/10 border border-red-500/20 rounded-xl p-4 text-left">
              <p className="text-xs text-red-400 font-mono leading-relaxed">
                {error || 'An unexpected error occurred.'}
              </p>
            </div>
            <button
              id="retry-button"
              onClick={onRetry}
              className="w-full py-3 bg-violet-600 hover:bg-violet-500 rounded-xl text-sm font-semibold transition-colors"
            >
              ↩ Upload Another Video
            </button>
          </div>
        ) : (
          /* Progress state */
          <div>
            {/* Rotating message from backend */}
            <div className="min-h-[44px] flex items-center justify-center">
              <p className="text-sm text-slate-300 font-medium">
                {status === 'processing'
                  ? PROCESSING_MESSAGES[msgIdx]
                  : '⏳ Waiting for processing slot…'}
              </p>
            </div>

            {/* Live backend message */}
            {progressMessage && status === 'processing' && (
              <p className="text-xs text-slate-500 mt-2 font-mono truncate">
                {progressMessage}
              </p>
            )}

            {/* Indeterminate progress bar */}
            <div className="mt-6 w-full bg-white/10 rounded-full h-1.5 overflow-hidden">
              <div
                className={`h-full rounded-full ${
                  status === 'processing' ? 'progress-shimmer w-full' : 'bg-amber-500/50 w-1/3'
                }`}
              />
            </div>

            {/* Stage pills */}
            <div className="flex justify-center gap-2 mt-5 flex-wrap">
              {['Flow', 'Inference', 'Scoring', 'Encoding'].map((stage, i) => {
                const active = status === 'processing' && i <= msgIdx % 4
                return (
                  <span
                    key={stage}
                    className={`
                      text-xs px-3 py-1 rounded-full border transition-all duration-500
                      ${active
                        ? 'bg-violet-500/15 border-violet-500/30 text-violet-300'
                        : 'bg-white/3 border-white/8 text-slate-600'
                      }
                    `}
                  >
                    {active && <span className="mr-1">✓</span>}
                    {stage}
                  </span>
                )
              })}
            </div>
          </div>
        )}
      </div>

      {/* Tip card */}
      {status !== 'failed' && (
        <div className="mt-4 glass rounded-2xl px-5 py-3 flex items-start gap-3 text-xs text-slate-400">
          <span className="shrink-0 text-violet-400">💡</span>
          <span>
            Processing uses{' '}
            <span className="text-slate-300 font-medium">MNAD v3 Dual-Memory Autoencoder</span>{' '}
            with Farneback optical flow. GPU inference with AMP for T4-class hardware.
            This page auto-refreshes every 2 seconds.
          </span>
        </div>
      )}
    </div>
  )
}
