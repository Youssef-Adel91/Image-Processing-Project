'use client'

import { useRouter } from 'next/navigation'
import VideoUploader from '@/components/VideoUploader'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

const features = [
  {
    icon: '🧠',
    title: 'Dual-Memory MNAD v3',
    desc: 'Mid-level + bottleneck memory modules for coarse-to-fine normality modeling',
  },
  {
    icon: '🌊',
    title: 'Farneback Optical Flow',
    desc: 'Dense motion representation captures temporal anomalies invisible to static analysis',
  },
  {
    icon: '🎯',
    title: '81% AUC on CUHK Avenue',
    desc: 'Validated on the CUHK Avenue Dataset — state-of-the-art unsupervised detection',
  },
  {
    icon: '⚡',
    title: 'GPU-Accelerated',
    desc: 'AMP (autocast + GradScaler) for fast inference on CUDA — CPU fallback included',
  },
]

export default function HomePage() {
  const router = useRouter()

  const handleUploadComplete = (taskId: string) => {
    router.push(`/dashboard/${taskId}`)
  }

  return (
    <main className="relative min-h-screen overflow-hidden">
      {/* ── Animated background blobs ─────────────────────────── */}
      <div className="fixed inset-0 overflow-hidden pointer-events-none" aria-hidden>
        <div className="blob absolute -top-40 -left-40 w-[600px] h-[600px] rounded-full bg-violet-600/10 blur-3xl" />
        <div className="blob blob-delay-2 absolute top-1/2 right-0 w-[500px] h-[500px] rounded-full bg-cyan-500/8 blur-3xl" />
        <div className="blob blob-delay-4 absolute bottom-0 left-1/3 w-[400px] h-[400px] rounded-full bg-purple-500/8 blur-3xl" />
        <div className="absolute inset-0 bg-mesh-gradient" />
        {/* Subtle grid */}
        <div
          className="absolute inset-0 opacity-[0.03]"
          style={{
            backgroundImage: 'linear-gradient(rgba(255,255,255,0.1) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.1) 1px, transparent 1px)',
            backgroundSize: '60px 60px',
          }}
        />
      </div>

      <div className="relative z-10 flex flex-col min-h-screen">
        {/* ── Navbar ──────────────────────────────────────────── */}
        <nav className="flex items-center justify-between px-8 py-5 border-b border-white/5">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-violet-500 to-cyan-500 flex items-center justify-center text-sm font-bold shadow-lg shadow-violet-500/20">
              A
            </div>
            <span className="text-lg font-semibold tracking-tight">AnomalyLens</span>
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-400 glass px-3 py-1.5 rounded-full">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            MNAD v3 — 81% AUC
          </div>
        </nav>

        {/* ── Hero ─────────────────────────────────────────────── */}
        <section className="flex-1 flex flex-col items-center justify-center px-6 py-16">
          {/* Badge */}
          <div className="inline-flex items-center gap-2 text-xs font-medium text-violet-300 bg-violet-500/10 border border-violet-500/20 rounded-full px-4 py-1.5 mb-8">
            <span className="w-1.5 h-1.5 rounded-full bg-violet-400 animate-pulse" />
            Powered by Dual-Memory Autoencoder
          </div>

          {/* Headline */}
          <h1 className="text-4xl md:text-6xl lg:text-7xl font-black text-center mb-6 max-w-5xl leading-tight">
            Detect{' '}
            <span className="gradient-text">Anomalies</span>
            {' '}in Any Video
          </h1>

          <p className="text-slate-400 text-lg md:text-xl text-center max-w-2xl mb-12 leading-relaxed">
            Upload your surveillance footage and let MNAD v3 find unusual patterns in seconds.
            AI-powered, GPU-accelerated, no labeling required.
          </p>

          {/* ── Upload Component ──────────────────────────────── */}
          <div className="w-full max-w-2xl">
            <VideoUploader
              apiUrl={API}
              onUploadComplete={handleUploadComplete}
            />
          </div>

          {/* ── Feature Grid ──────────────────────────────────── */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 w-full max-w-5xl mt-16">
            {features.map((f) => (
              <div
                key={f.title}
                className="glass rounded-2xl p-5 hover:bg-white/6 transition-all duration-300 group"
              >
                <div className="text-2xl mb-3 group-hover:scale-110 transition-transform duration-300">
                  {f.icon}
                </div>
                <h3 className="text-sm font-semibold text-slate-100 mb-1.5">{f.title}</h3>
                <p className="text-xs text-slate-400 leading-relaxed">{f.desc}</p>
              </div>
            ))}
          </div>
        </section>

        {/* ── Footer ───────────────────────────────────────────── */}
        <footer className="text-center text-xs text-slate-600 py-6 border-t border-white/5">
          AnomalyLens · MNAD v3 · CUHK Avenue Dataset · ~2M Parameters
        </footer>
      </div>
    </main>
  )
}
