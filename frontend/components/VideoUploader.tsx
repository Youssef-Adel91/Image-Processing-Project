'use client'

import { useCallback, useState } from 'react'
import { useDropzone } from 'react-dropzone'

interface Props {
  apiUrl:            string
  onUploadComplete:  (taskId: string) => void
}

const ACCEPTED_TYPES: Record<string, string[]> = {
  'video/mp4':       ['.mp4'],
  'video/avi':       ['.avi'],
  'video/quicktime': ['.mov'],
  'video/x-matroska': ['.mkv'],
  'video/webm':      ['.webm'],
}

function formatBytes(bytes: number): string {
  if (bytes < 1024)        return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

export default function VideoUploader({ apiUrl, onUploadComplete }: Props) {
  const [uploading, setUploading] = useState(false)
  const [progress,  setProgress]  = useState(0)
  const [error,     setError]     = useState<string | null>(null)
  const [file,      setFile]      = useState<File | null>(null)

  const onDrop = useCallback(
    async (accepted: File[]) => {
      if (accepted.length === 0) return
      const f = accepted[0]
      setFile(f)
      setError(null)
      setUploading(true)
      setProgress(0)

      const formData = new FormData()
      formData.append('file', f)

      try {
        // Use XMLHttpRequest for real upload progress
        const xhr = new XMLHttpRequest()

        const uploadPromise = new Promise<string>((resolve, reject) => {
          xhr.upload.addEventListener('progress', (e) => {
            if (e.lengthComputable) {
              setProgress(Math.round((e.loaded / e.total) * 90))
            }
          })
          xhr.addEventListener('load', () => {
            if (xhr.status >= 200 && xhr.status < 300) {
              const data = JSON.parse(xhr.responseText)
              resolve(data.task_id)
            } else {
              try {
                const err = JSON.parse(xhr.responseText)
                reject(new Error(err.detail || `HTTP ${xhr.status}`))
              } catch {
                reject(new Error(`HTTP ${xhr.status}`))
              }
            }
          })
          xhr.addEventListener('error', () => reject(new Error('Network error during upload.')))
          xhr.open('POST', `${apiUrl}/upload-video/`)
          xhr.send(formData)
        })

        const taskId = await uploadPromise
        setProgress(100)
        // Small delay so user sees 100%
        await new Promise((r) => setTimeout(r, 400))
        onUploadComplete(taskId)
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : 'Upload failed. Please try again.')
        setUploading(false)
        setProgress(0)
      }
    },
    [apiUrl, onUploadComplete],
  )

  const { getRootProps, getInputProps, isDragActive, fileRejections } = useDropzone({
    onDrop,
    accept:   ACCEPTED_TYPES,
    maxFiles: 1,
    maxSize:  500 * 1024 * 1024, // 500 MB
    disabled: uploading,
  })

  const rejectionError = fileRejections[0]?.errors[0]?.message

  return (
    <div className="w-full">
      <div
        {...getRootProps()}
        id="video-drop-zone"
        className={`
          animated-border relative rounded-2xl cursor-pointer transition-all duration-300
          ${isDragActive ? 'drag-active' : ''}
          ${uploading ? 'cursor-not-allowed opacity-70' : ''}
        `}
      >
        <input {...getInputProps()} id="video-file-input" />

        <div
          className={`
            glass rounded-2xl p-10 flex flex-col items-center justify-center text-center
            transition-all duration-300 min-h-[220px]
            ${isDragActive
              ? 'bg-violet-500/10 border-violet-500/40'
              : 'hover:bg-white/6 hover:border-white/15'
            }
          `}
        >
          {uploading ? (
            /* Upload Progress State */
            <div className="w-full max-w-sm">
              <div className="text-4xl mb-4 animate-bounce">⬆️</div>
              <p className="text-sm font-medium text-slate-200 mb-1 truncate max-w-full">
                {file?.name}
              </p>
              <p className="text-xs text-slate-400 mb-5">
                {file ? formatBytes(file.size) : ''} · Uploading…
              </p>

              {/* Progress bar */}
              <div className="w-full bg-white/10 rounded-full h-2 overflow-hidden">
                <div
                  className="progress-shimmer h-full rounded-full transition-all duration-300"
                  style={{ width: `${progress}%` }}
                />
              </div>
              <p className="text-xs text-slate-400 mt-2">{progress}%</p>
            </div>
          ) : file && !error ? (
            /* File Selected (pre-upload) */
            <div className="flex flex-col items-center">
              <div className="text-5xl mb-4">🎬</div>
              <p className="text-sm font-medium text-slate-200 truncate max-w-full">{file.name}</p>
              <p className="text-xs text-slate-400 mt-1">{formatBytes(file.size)}</p>
            </div>
          ) : (
            /* Idle / Error State */
            <>
              <div
                className={`text-5xl mb-5 transition-all duration-300 ${
                  isDragActive ? 'scale-125' : 'animate-float'
                }`}
              >
                {isDragActive ? '📂' : '🎞️'}
              </div>

              <h2 className="text-lg font-semibold text-slate-100 mb-2">
                {isDragActive ? 'Drop to analyse' : 'Upload a video'}
              </h2>

              <p className="text-sm text-slate-400 mb-4">
                Drag & drop or{' '}
                <span className="text-violet-400 font-medium hover:text-violet-300 cursor-pointer">
                  browse
                </span>
              </p>

              <div className="flex flex-wrap justify-center gap-2">
                {['.mp4', '.avi', '.mov', '.mkv', '.webm'].map((ext) => (
                  <span
                    key={ext}
                    className="text-xs px-2 py-0.5 rounded bg-white/5 text-slate-400 border border-white/8"
                  >
                    {ext}
                  </span>
                ))}
              </div>
              <p className="text-xs text-slate-500 mt-3">Max 500 MB</p>
            </>
          )}
        </div>
      </div>

      {/* Error messages */}
      {(error || rejectionError) && (
        <div
          id="upload-error"
          className="mt-3 flex items-start gap-2 text-xs text-red-400 bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-3"
        >
          <span className="shrink-0">⚠️</span>
          <span>{error || rejectionError}</span>
        </div>
      )}

      {/* Helper text */}
      {!uploading && !error && (
        <p className="text-center text-xs text-slate-600 mt-4">
          Processing time depends on video length & your GPU. Expect ~30–120 seconds.
        </p>
      )}
    </div>
  )
}
