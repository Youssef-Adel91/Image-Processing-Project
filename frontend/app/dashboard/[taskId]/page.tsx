'use client'

import { useEffect, useRef, useState } from 'react'
import { useParams, useRouter } from 'next/navigation'
import ProgressDashboard from '@/components/ProgressDashboard'
import ResultsViewer from '@/components/ResultsViewer'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'
const POLL_INTERVAL_MS = 2000

interface TaskStatus {
  task_id:            string
  filename:           string
  status:             'pending' | 'processing' | 'completed' | 'failed'
  progress_message:   string
  anomaly_timestamps: string[]
  output_video_url:   string | null
  error:              string | null
}

export default function DashboardPage() {
  const params               = useParams()
  const router               = useRouter()
  const taskId               = params.taskId as string
  const [task, setTask]      = useState<TaskStatus | null>(null)
  const [error, setError]    = useState<string | null>(null)
  const intervalRef          = useRef<ReturnType<typeof setInterval> | null>(null)

  const pollStatus = async () => {
    try {
      const res = await fetch(`${API}/status/${taskId}`)
      if (!res.ok) {
        if (res.status === 404) {
          setError('Task not found. It may have expired.')
          return
        }
        throw new Error(`HTTP ${res.status}`)
      }
      const data: TaskStatus = await res.json()
      setTask(data)

      // Stop polling when terminal state reached
      if (data.status === 'completed' || data.status === 'failed') {
        if (intervalRef.current) clearInterval(intervalRef.current)
      }
    } catch (err) {
      console.error('Poll error:', err)
      // Don't show transient network errors immediately
    }
  }

  useEffect(() => {
    if (!taskId) return
    pollStatus()
    intervalRef.current = setInterval(pollStatus, POLL_INTERVAL_MS)
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [taskId])

  return (
    <main className="relative min-h-screen overflow-hidden">
      {/* Background */}
      <div className="fixed inset-0 overflow-hidden pointer-events-none" aria-hidden>
        <div className="blob absolute -top-40 -right-40 w-[500px] h-[500px] rounded-full bg-violet-600/10 blur-3xl" />
        <div className="blob blob-delay-2 absolute bottom-0 left-0 w-[400px] h-[400px] rounded-full bg-cyan-500/8 blur-3xl" />
        <div
          className="absolute inset-0 opacity-[0.03]"
          style={{
            backgroundImage: 'linear-gradient(rgba(255,255,255,0.1) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.1) 1px, transparent 1px)',
            backgroundSize: '60px 60px',
          }}
        />
      </div>

      <div className="relative z-10 flex flex-col min-h-screen">
        {/* Navbar */}
        <nav className="flex items-center justify-between px-8 py-5 border-b border-white/5">
          <button
            onClick={() => router.push('/')}
            className="flex items-center gap-3 hover:opacity-80 transition-opacity"
          >
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-violet-500 to-cyan-500 flex items-center justify-center text-sm font-bold">
              A
            </div>
            <span className="text-lg font-semibold tracking-tight">AnomalyLens</span>
          </button>

          {task && (
            <div className="hidden md:flex items-center gap-3 text-xs text-slate-400">
              <span className="text-slate-600">Task:</span>
              <code className="glass px-2 py-1 rounded font-mono text-violet-300">
                {taskId.slice(0, 8)}…
              </code>
              <span className="text-slate-600">File:</span>
              <span className="text-slate-300 max-w-[200px] truncate">{task.filename}</span>
            </div>
          )}

          <button
            onClick={() => router.push('/')}
            className="text-xs text-slate-400 hover:text-white glass px-3 py-1.5 rounded-full transition-colors"
          >
            ← New Upload
          </button>
        </nav>

        {/* Content */}
        <div className="flex-1 flex flex-col items-center justify-center px-6 py-10">
          {error ? (
            <div className="glass rounded-2xl p-8 max-w-md text-center">
              <div className="text-4xl mb-4">⚠️</div>
              <h2 className="text-lg font-semibold text-red-400 mb-2">Error</h2>
              <p className="text-slate-400 text-sm">{error}</p>
              <button
                onClick={() => router.push('/')}
                className="mt-6 px-6 py-2.5 bg-violet-600 hover:bg-violet-500 rounded-xl text-sm font-medium transition-colors"
              >
                Upload Another Video
              </button>
            </div>
          ) : !task ? (
            // Initial loading skeleton
            <div className="flex flex-col items-center gap-4">
              <div className="w-12 h-12 border-2 border-violet-500/30 border-t-violet-500 rounded-full animate-spin" />
              <p className="text-slate-400 text-sm">Connecting to processing pipeline…</p>
            </div>
          ) : task.status === 'completed' ? (
            <ResultsViewer
              taskId={taskId}
              filename={task.filename}
              anomalyTimestamps={task.anomaly_timestamps}
              apiUrl={API}
            />
          ) : (
            <ProgressDashboard
              status={task.status}
              filename={task.filename}
              progressMessage={task.progress_message}
              error={task.error}
              onRetry={() => router.push('/')}
            />
          )}
        </div>
      </div>
    </main>
  )
}
