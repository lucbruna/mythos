import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import { ExternalLink, RefreshCw, Loader2, AlertTriangle } from 'lucide-react'
import type { Toast } from '../App'

// Heavy editors are loaded only when their sub-tab is opened (keeps the unified Editor tab fast)
const PhotoEditor = lazy(() => import('./PhotoEditor').then((m) => ({ default: m.PhotoEditor })))
const TuiImageEditor = lazy(() => import('./TuiImageEditor'))
const VideoEditor = lazy(() => import('./VideoEditor').then((m) => ({ default: m.VideoEditor })))
const CanvasEditor = lazy(() => import('./CanvasEditor').then((m) => ({ default: m.CanvasEditor })))
const VideoFactory = lazy(() => import('./VideoFactory').then((m) => ({ default: m.VideoFactory })))

type Mode = 'volktra' | 'photo' | 'canva' | 'video' | 'canvas' | 'factory'

interface VolktraStatus {
  running: boolean
  installed: boolean
  node_available: boolean
  url: string
  port: number
  version: string | null
  pid: number | null
  error: string | null
}

interface MythosEditorProps {
  addToast: (type: Toast['type'], message: string) => void
}

const MODES: { id: Mode; label: string }[] = [
  { id: 'volktra', label: 'Volktra Studio' },
  { id: 'factory', label: 'Fábrica Viral' },
  { id: 'photo', label: 'Foto' },
  { id: 'canva', label: 'Canva' },
  { id: 'video', label: 'Vídeo' },
  { id: 'canvas', label: 'Canvas' },
]

export function MythosEditor({ addToast }: MythosEditorProps) {
  const [mode, setMode] = useState<Mode>('volktra')
  const [status, setStatus] = useState<VolktraStatus | null>(null)
  const [starting, setStarting] = useState(false)
  const [reloadKey, setReloadKey] = useState(0)

  const hostname = typeof window !== 'undefined' ? window.location.hostname || 'localhost' : 'localhost'
  const volktraUrl = `http://${hostname}:${status?.port ?? 4600}/`

  const refreshStatus = useCallback(async () => {
    try {
      const res = await fetch('/api/volktra/status')
      if (res.ok) setStatus(await res.json())
    } catch { /* backend unavailable */ }
  }, [])

  const startVolktra = useCallback(async () => {
    setStarting(true)
    try {
      const res = await fetch('/api/volktra/start', { method: 'POST' })
      if (res.ok) {
        const data: VolktraStatus = await res.json()
        setStatus(data)
        if (data.running) setReloadKey((k) => k + 1)
        else addToast('error', data.error || 'VolktraEditor não iniciou')
      }
    } catch {
      addToast('error', 'Não foi possível iniciar o VolktraEditor')
    } finally {
      setStarting(false)
    }
  }, [addToast])

  useEffect(() => {
    refreshStatus()
    const timer = window.setInterval(refreshStatus, 8000)
    return () => window.clearInterval(timer)
  }, [refreshStatus])

  useEffect(() => {
    if (mode !== 'volktra') return
    if (status && !status.running && !starting) startVolktra()
  }, [mode, status, starting, startVolktra])

  return (
    <div className="flex flex-col h-full min-h-0 bg-surface-900">
      <div className="flex items-center justify-between gap-3 px-4 py-2 border-b border-white/[0.06] flex-wrap">
        <div className="flex items-center gap-1 flex-wrap">
          {MODES.map((m) => (
            <button
              key={m.id}
              onClick={() => setMode(m.id)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                mode === m.id
                  ? 'bg-accent-2/20 text-accent-2'
                  : 'text-slate-400 hover:text-white hover:bg-white/[0.04]'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
        {mode === 'volktra' && (
          <div className="flex items-center gap-2 text-[11px] text-slate-400">
            <span className={`w-2 h-2 rounded-full ${status?.running ? 'bg-emerald-400' : 'bg-amber-400'}`} />
            <span>VolktraEditor {status?.version ? `v${status.version}` : ''}</span>
            <button
              onClick={() => { refreshStatus(); setReloadKey((k) => k + 1) }}
              className="p-1 rounded hover:bg-white/10 text-slate-400 hover:text-white"
              title="Recarregar editor"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
            <a
              href={volktraUrl}
              target="_blank"
              rel="noreferrer"
              className="p-1 rounded hover:bg-white/10 text-slate-400 hover:text-white"
              title="Abrir em nova aba"
            >
              <ExternalLink className="w-3.5 h-3.5" />
            </a>
          </div>
        )}
      </div>

      <div className="flex-1 min-h-0 overflow-hidden">
        {mode === 'volktra' && (
          <div className="relative w-full h-full">
            {!status?.running ? (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 text-slate-400 z-10 bg-surface-900">
                {starting ? <Loader2 className="w-7 h-7 animate-spin text-accent-2" /> : <AlertTriangle className="w-7 h-7 text-amber-400" />}
                <p className="text-sm">
                  {starting ? 'Iniciando VolktraEditor...' : status?.error || 'Aguardando o motor VolktraEditor...'}
                </p>
                {!starting && (
                  <button
                    onClick={startVolktra}
                    className="px-4 py-2 rounded-lg bg-accent-2/20 text-accent-2 text-xs font-medium hover:bg-accent-2/30"
                  >
                    Tentar iniciar novamente
                  </button>
                )}
              </div>
            ) : (
              <iframe
                key={reloadKey}
                src={volktraUrl}
                title="VolktraEditor"
                className="w-full h-full border-0"
                allow="microphone; camera; fullscreen; autoplay"
              />
            )}
          </div>
        )}
        {mode !== 'volktra' && (
          <Suspense
            fallback={
              <div className="flex items-center justify-center gap-2 h-full text-xs text-slate-400">
                <Loader2 className="w-5 h-5 animate-spin text-accent-2" />
                Carregando editor...
              </div>
            }
          >
            {mode === 'factory' && <VideoFactory addToast={addToast} />}
            {mode === 'photo' && <PhotoEditor addToast={addToast} />}
            {mode === 'canva' && <TuiImageEditor onBack={() => setMode('volktra')} />}
            {mode === 'video' && <VideoEditor onBack={() => setMode('volktra')} />}
            {mode === 'canvas' && <CanvasEditor addToast={addToast} />}
          </Suspense>
        )}
      </div>
    </div>
  )
}
