import { useState, useRef, useEffect, useCallback } from 'react'
import { cn } from '../lib/utils'

interface InputBarProps {
  onSend: (content: string, attachments?: File[]) => void
  disabled?: boolean
  streaming?: boolean
  onStop?: () => void
}

export function InputBar({ onSend, disabled, streaming, onStop }: InputBarProps) {
  const [input, setInput] = useState('')
  const [files, setFiles] = useState<File[]>([])
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const adjustHeight = useCallback(() => {
    const ta = textareaRef.current
    if (ta) {
      ta.style.height = '0'
      ta.style.height = `${Math.min(ta.scrollHeight, 160)}px`
    }
  }, [])

  useEffect(() => { adjustHeight() }, [input, adjustHeight])

  const handleSend = useCallback(() => {
    const trimmed = input.trim()
    if (!trimmed && files.length === 0) return
    onSend(trimmed, files.length > 0 ? files : undefined)
    setInput('')
    setFiles([])
  }, [input, files, onSend])

  const handleKeyDown = useCallback((e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }, [handleSend])

  const handleFileChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      setFiles(prev => [...prev, ...Array.from(e.target.files!)])
    }
  }, [])

  const removeFile = useCallback((index: number) => {
    setFiles(prev => prev.filter((_, i) => i !== index))
  }, [])

  return (
    <div className="p-4 border-t border-white/[0.06] bg-surface-900/30 backdrop-blur-xl" role="form" aria-label="Entrada de mensagem">
      {/* Attached files */}
      {files.length > 0 && (
        <div className="flex flex-wrap gap-2 mb-2 max-w-3xl mx-auto">
          {files.map((f, i) => (
            <div key={i} className="flex items-center gap-2 bg-white/[0.04] border border-white/[0.06] rounded-lg px-3 py-1.5 text-xs">
              <span className="text-slate-400 truncate max-w-[120px]">{f.name}</span>
              <button
                onClick={() => removeFile(i)}
                className="text-slate-600 hover:text-red-400 transition-colors"
                aria-label={`Remover arquivo ${f.name}`}
              >
                ✕
              </button>
            </div>
          ))}
        </div>
      )}

      <div className="flex items-end gap-2 max-w-3xl mx-auto">
        <div className="flex-1 flex items-end glass rounded-2xl border border-white/[0.06] focus-within:border-accent-2/40 focus-within:shadow-[0_0_20px_rgba(196,77,255,0.08)] transition-all duration-200">
          <button
            onClick={() => fileInputRef.current?.click()}
            className="p-3 text-slate-500 hover:text-slate-300 hover:bg-white/[0.04] rounded-l-2xl transition-colors"
            title="Anexar arquivos"
            aria-label="Anexar arquivos"
          >
            📎
          </button>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            className="hidden"
            onChange={handleFileChange}
            aria-hidden="true"
          />
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Digite sua mensagem..."
            rows={1}
            disabled={disabled}
            aria-label="Mensagem"
            className={cn(
              'flex-1 bg-transparent text-sm text-slate-100 placeholder-slate-600 outline-none py-3 resize-none max-h-40',
              'scrollbar-thin'
            )}
          />
        </div>

        {streaming && onStop ? (
          <button
            onClick={onStop}
            aria-label="Parar geração"
            title="Parar geração"
            className="w-11 h-11 rounded-xl flex items-center justify-center transition-all duration-200 flex-shrink-0 bg-red-500/90 text-white hover:bg-red-500"
          >
            <svg className="w-3.5 h-3.5" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <rect x="6" y="6" width="12" height="12" rx="2" />
            </svg>
          </button>
        ) : (
          <button
            onClick={handleSend}
            disabled={disabled || (!input.trim() && files.length === 0)}
            aria-label="Enviar mensagem"
            className={cn(
              'w-11 h-11 rounded-xl flex items-center justify-center transition-all duration-200 flex-shrink-0',
              'bg-gradient-to-br from-accent-1 via-accent-2 to-accent-3 text-white',
              'hover:shadow-lg hover:shadow-accent-2/30 hover:scale-105',
              'disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:scale-100 disabled:hover:shadow-none'
            )}
          >
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 12h14M12 5l7 7-7 7" />
            </svg>
          </button>
        )}
      </div>

      <p className="text-[10px] text-slate-700 text-center mt-2 max-w-3xl mx-auto" aria-live="polite">
        📎 Anexe arquivos • 🎤 Grave áudio • 🔊 Leitura em voz • MYTHOS AI pode cometer erros
      </p>
    </div>
  )
}
