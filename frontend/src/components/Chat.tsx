import { useState, useRef, useEffect, useCallback } from 'react'
import { cn } from '../lib/utils'
import { MessageBubble } from './MessageBubble'
import { InputBar } from './InputBar'
import type { Message, SystemInfo } from '../App'

interface ChatProps {
  messages: Message[]
  isThinking: boolean
  thinkingContent: string
  onSend: (content: string, attachments?: File[]) => void
  onStop: () => void
  connected: boolean
  systemInfo: SystemInfo | null
}

const INITIAL_WINDOW = 40
const WINDOW_STEP = 40

export function Chat({ messages, isThinking, thinkingContent, onSend, onStop, connected, systemInfo }: ChatProps) {
  const bottomRef = useRef<HTMLDivElement>(null)
  const [showScrollBtn, setShowScrollBtn] = useState(false)
  const chatRef = useRef<HTMLDivElement>(null)
  const [visibleCount, setVisibleCount] = useState(INITIAL_WINDOW)
  const hiddenCount = Math.max(0, messages.length - visibleCount)
  const visibleMessages = hiddenCount > 0 ? messages.slice(hiddenCount) : messages

  useEffect(() => {
    if (!showScrollBtn) {
      bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
    }
  }, [messages, isThinking])

  const handleScroll = useCallback(() => {
    if (!chatRef.current) return
    const { scrollTop, scrollHeight, clientHeight } = chatRef.current
    setShowScrollBtn(scrollHeight - scrollTop - clientHeight > 200)
  }, [])

  return (
    <div className="flex-1 flex flex-col min-h-0" role="main" aria-label="Chat">
      {/* Header */}
      <header className="flex items-center justify-between px-5 py-3 border-b border-white/[0.06] bg-surface-900/50 backdrop-blur-xl">
        <div className="flex items-center gap-3">
          <button
            className="lg:hidden text-slate-400 hover:text-white text-lg"
            onClick={() => document.querySelector('aside')?.classList.remove('-translate-x-full')}
            aria-label="Abrir menu"
          >
            ☰
          </button>
          <div>
            <h2 className="text-sm font-semibold text-white">MYTHOS AI</h2>
            <p className="text-[10px] text-slate-500">
              {connected ? 'Online • Respondendo em tempo real' : 'Offline • Reconectando...'}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {systemInfo && (
            <span className="text-[10px] text-slate-600 bg-white/[0.04] px-2 py-1 rounded-md">
              CPU {systemInfo.cpu_percent.toFixed(0)}%
            </span>
          )}
          <div className={cn(
            'w-2 h-2 rounded-full',
            connected ? 'bg-emerald-400' : 'bg-red-400'
          )} />
        </div>
      </header>

      {/* Messages */}
      <div
        ref={chatRef}
        onScroll={handleScroll}
        className="flex-1 overflow-y-auto px-4 py-6 space-y-1"
        role="log"
        aria-label="Mensagens"
        aria-live="polite"
      >
        {messages.length === 0 && !isThinking && (
          <WelcomeScreen onPromptClick={(p) => onSend(p)} />
        )}

        {hiddenCount > 0 && (
          <button
            onClick={() => setVisibleCount(count => count + WINDOW_STEP)}
            className="mx-auto mb-2 block text-xs text-slate-500 hover:text-slate-300 bg-white/[0.04] border border-white/[0.06] rounded-lg px-3 py-1.5 transition-colors"
          >
            Mostrar mensagens anteriores ({hiddenCount})
          </button>
        )}

        {visibleMessages.map(msg => (
          <div key={msg.id} className="msg-row">
            <MessageBubble message={msg} />
          </div>
        ))}

        {isThinking && (
          <div className="flex items-start gap-3 max-w-3xl mx-auto py-2 animate-in">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-accent-1 via-accent-2 to-accent-3 flex items-center justify-center text-xs text-white font-bold flex-shrink-0 shadow-lg shadow-accent-2/20">
              M
            </div>
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2 mb-2">
                <div className="flex gap-1">
                  <span className="thinking-dot w-1.5 h-1.5 rounded-full bg-accent-2" />
                  <span className="thinking-dot w-1.5 h-1.5 rounded-full bg-accent-2" />
                  <span className="thinking-dot w-1.5 h-1.5 rounded-full bg-accent-2" />
                </div>
                <span className="text-xs text-slate-500 font-medium">Pensando...</span>
              </div>
              {thinkingContent && (
                <div className="text-xs text-slate-500 font-mono bg-white/[0.03] border border-white/[0.06] rounded-lg p-3 max-h-32 overflow-y-auto">
                  {thinkingContent}
                </div>
              )}
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* Scroll to bottom */}
      {showScrollBtn && (
        <button
          onClick={() => bottomRef.current?.scrollIntoView({ behavior: 'smooth' })}
          className="absolute bottom-24 right-8 w-9 h-9 rounded-full glass-strong flex items-center justify-center text-slate-400 hover:text-white hover:bg-surface-700/60 transition-all shadow-lg z-10"
        >
          ↓
        </button>
      )}

      {/* Input */}
      <InputBar onSend={onSend} disabled={!connected} streaming={isThinking} onStop={onStop} />
    </div>
  )
}

function WelcomeScreen({ onPromptClick }: { onPromptClick: (prompt: string) => void }) {
  const suggestions = [
    { icon: '📸', title: 'Editar Foto', desc: 'Remover fundo, melhorar qualidade, filtros', prompt: 'Abra o editor de fotos' },
    { icon: '💻', title: 'Criar Código', desc: 'Python, JS, HTML e mais', prompt: 'Crie um código Python para análise de dados' },
    { icon: '🎨', title: 'Gerar Arte', desc: 'Figuras, animações, infográficos', prompt: 'Crie uma figura colorida animada' },
    { icon: '🔍', title: 'Pesquisar Web', desc: 'Busca em tempo real', prompt: 'Pesquise na internet sobre inteligência artificial 2026' },
    { icon: '📄', title: 'Analisar Arquivo', desc: 'PDF, Word, imagens', prompt: 'Analise os arquivos que vou enviar' },
    { icon: '🧠', title: 'Aprendizado', desc: 'Ensinar novos conceitos', prompt: 'Me ensine algo novo e interessante' },
  ]

  return (
    <div className="flex flex-col items-center justify-center min-h-[70vh] max-w-3xl mx-auto text-center px-4">
      <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-accent-1 via-accent-2 to-accent-3 flex items-center justify-center text-2xl font-bold text-white shadow-2xl shadow-accent-2/30 mb-6 animate-float">
        M
      </div>
      <h1 className="text-3xl font-bold text-gradient mb-2">MYTHOS AI v4.0</h1>
      <p className="text-sm text-slate-500 mb-8 max-w-md">
        Sistema Multi-Agente Autônomo com Evolução Contínua • 12 Agentes • 32 Ferramentas
      </p>

      <div className="grid grid-cols-2 md:grid-cols-3 gap-3 w-full">
        {suggestions.map(s => (
          <button
            key={s.title}
            onClick={() => onPromptClick(s.prompt)}
            className="glass rounded-xl p-4 text-left hover:bg-surface-700/40 hover:border-white/[0.12] transition-all duration-200 group border border-white/[0.06]"
          >
            <span className="text-xl mb-2 block">{s.icon}</span>
            <h3 className="text-sm font-semibold text-slate-200 group-hover:text-white transition-colors">{s.title}</h3>
            <p className="text-[10px] text-slate-600 mt-0.5">{s.desc}</p>
          </button>
        ))}
      </div>
    </div>
  )
}
