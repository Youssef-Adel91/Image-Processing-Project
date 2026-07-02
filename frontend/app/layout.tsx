import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: 'AnomalyLens — Video Anomaly Detection',
  description:
    'Production-grade unsupervised video anomaly detection powered by MNAD v3 Dual-Memory Autoencoder. Upload a video and get instant AI-driven anomaly analysis.',
  keywords: ['video anomaly detection', 'MNAD', 'deep learning', 'computer vision', 'AI'],
  authors: [{ name: 'AnomalyLens' }],
  openGraph: {
    title: 'AnomalyLens — Video Anomaly Detection',
    description: 'AI-powered video anomaly detection using MNAD v3',
    type: 'website',
  },
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
      </head>
      <body className="min-h-screen bg-[#05050f] text-slate-100 antialiased">
        {children}
      </body>
    </html>
  )
}
