import { useState, useEffect, useCallback, useRef } from 'react'
import { connectSocket, disconnectSocket, getSocket } from './lib/socket'
import { Sidebar } from './components/Sidebar'
import { Chat } from './components/Chat'
import { Dashboard } from './components/Dashboard'
import { PhotoEditor } from './components/PhotoEditor'
import TuiImageEditor from './components/TuiImageEditor'
import { Toaster } from './components/Toaster'
import Login from './components/Login'
import DataSettings from './components/DataSettings'
import Analytics from './components/Analytics'
import { VideoEditor } from './components/VideoEditor'
import { CanvasEditor } from './components/CanvasEditor'
import { setLocale, SUPPORTED_LOCALES, detectLocale } from './i18n'
import type { Locale } from './i18n'

export type View = 'chat' | 'dashboard' | 'photo-editor' | 'advanced-editor' | 'analytics' | 'video-editor' | 'canvas-editor' | 'project-pipeline'

export interface Message {
  id: string
  role: 'user' | 'assistant' | 'system'
  content: string
  timestamp: number
  tool_calls?: ToolCall[]
  thinking?: string
  streaming?: boolean
}

export interface ToolCall {
  name: string
  params: string
  result?: string
}

export interface SystemInfo {
  cpu_percent: number
  ram_percent: number
  ram_used: number
  ram_total: number
  vram_percent?: number
  vram_used?: number
  vram_total?: number
  uptime: number
  platform: string
  python_version: string
  gpu_name?: string
  gpu_count?: number
  agent_count?: number
  model_count?: number
}

export interface Agent {
  name: string
  role: string
  icon: string
  status: 'idle' | 'busy' | 'error'
  tasks_completed: number
  confidence: number
}

export interface Session {
  id: string
  title: string
  message_count: number
}

export interface Toast {
  id: string
  type: 'success' | 'error' | 'info'
  message: string
}

export default function App() {
  const [view, setView] = useState<View>('chat')
  const [connected, setConnected] = useState(false)
  const [messages, setMessages] = useState<Message[]>([])
  const [sessions, setSessions] = useState<Session[]>([])
  const [currentSession, setCurrentSession] = useState<string | null>(null)
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null)
  const [agents, setAgents] = useState<Agent[]>([])
  const [isThinking, setIsThinking] = useState(false)
  const [thinkingContent, setThinkingContent] = useState('')
  const [toasts, setToasts] = useState<Toast[]>([])
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [user, setUser] = useState<{ username: string; role: string } | null>(null)
  const [showAuth, setShowAuth] = useState(false)
  const [showDataSettings, setShowDataSettings] = useState(false)
  const [locale, setLocaleState] = useState<Locale>(detectLocale())
  const abortedRef = useRef(false)

  useEffect(() => { setLocale(locale) }, [locale])

  useEffect(() => {
    const token = localStorage.getItem('auth_token')
    if (token) {
      try {
        const payload = JSON.parse(atob(token.split('.')[1]))
        setUser({ username: payload.sub, role: payload.role || 'user' })
      } catch {
        localStorage.removeItem('auth_token')
      }
    }
  }, [])

  const addToast = useCallback((type: Toast['type'], message: string) => {
    const id = Math.random().toString(36).substring(2)
    setToasts(prev => [...prev, { id, type, message }])
    setTimeout(() => setToasts(prev => prev.filter(t => t.id !== id)), 4000)
  }, [])

  useEffect(() => {
    const socket = connectSocket()

    socket.on('connect', () => {
      setConnected(true)
      addToast('success', 'Conectado ao Mythos AI')
    })

    socket.on('disconnect', () => {
      setConnected(false)
      addToast('error', 'Desconectado do servidor')
    })

    socket.on('message', (msg: Message) => {
      if (abortedRef.current) return
      setMessages(prev => {
        const existing = prev.find(m => m.id === msg.id)
        if (existing) {
          return prev.map(m => m.id === msg.id ? { ...m, ...msg, streaming: false } : m)
        }
        return [...prev, { ...msg, streaming: false }]
      })
      setIsThinking(false)
    })

    socket.on('message_chunk', (data: { message_id: string; content: string }) => {
      if (abortedRef.current) return
      setMessages(prev => {
        const existing = prev.find(m => m.id === data.message_id)
        if (existing) {
          return prev.map(m =>
            m.id === data.message_id
              ? { ...m, content: m.content + data.content, streaming: true }
              : m
          )
        }
        return [...prev, { id: data.message_id, role: 'assistant', content: data.content, timestamp: Date.now(), streaming: true }]
      })
    })

    socket.on('cancelled', () => {
      abortedRef.current = true
      setIsThinking(false)
      setThinkingContent('')
      setMessages(prev => prev.map(m => (m.streaming ? { ...m, streaming: false } : m)))
    })

    socket.on('thinking', (data: { content: string }) => {
      setIsThinking(true)
      setThinkingContent(data.content)
    })

    socket.on('thinking_end', () => {
      setIsThinking(false)
      setThinkingContent('')
    })

    socket.on('system_info', (info: SystemInfo) => {
      setSystemInfo(info)
    })

    socket.on('agents', (agentList: Agent[]) => {
      setAgents(agentList)
    })

    socket.on('sessions', (sessionList: Session[]) => {
      setSessions(sessionList)
    })

    socket.on('session_created', (session: Session) => {
      setSessions(prev => [session, ...prev])
      setCurrentSession(session.id)
      setMessages([])
    })

    socket.on('session_loaded', (data: { session_id: string; messages: Message[] }) => {
      setCurrentSession(data.session_id)
      setMessages(data.messages)
    })

    socket.on('tool_call', (data: ToolCall) => {
      setMessages(prev => {
        const last = prev[prev.length - 1]
        if (last && last.role === 'assistant') {
          return prev.map((m, i) =>
            i === prev.length - 1
              ? { ...m, tool_calls: [...(m.tool_calls || []), data] }
              : m
          )
        }
        return prev
      })
    })

    socket.on('tool_result', (data: { name: string; result: string }) => {
      setMessages(prev => {
        const last = prev[prev.length - 1]
        if (last && last.role === 'assistant' && last.tool_calls) {
          return prev.map((m, i) =>
            i === prev.length - 1
              ? {
                  ...m,
                  tool_calls: m.tool_calls?.map(tc =>
                    tc.name === data.name ? { ...tc, result: data.result } : tc
                  ),
                }
              : m
          )
        }
        return prev
      })
    })

    socket.on('error', (err: { message: string }) => {
      addToast('error', err.message)
    })

    socket.emit('get_sessions')
    socket.emit('get_system_info')
    socket.emit('get_agents')

    return () => { disconnectSocket() }
  }, [])

  const sendMessage = useCallback((content: string, attachments?: File[]) => {
    const socket = getSocket()
    abortedRef.current = false
    if (!socket.connected) {
      addToast('error', 'Servidor desconectado')
      return
    }

    const userMsg: Message = {
      id: Math.random().toString(36).substring(2),
      role: 'user',
      content,
      timestamp: Date.now(),
    }
    setMessages(prev => [...prev, userMsg])

    if (attachments && attachments.length > 0) {
      const formData = new FormData()
      attachments.forEach(f => formData.append('files', f))
      formData.append('message', content)
      formData.append('session_id', currentSession || '')
      fetch('/api/chat-with-files', { method: 'POST', body: formData })
        .catch(() => addToast('error', 'Erro ao enviar arquivos'))
    } else {
      socket.emit('message', { content, session_id: currentSession || '' })
    }
    setIsThinking(true)
  }, [currentSession, addToast])

  const stopGeneration = useCallback(() => {
    abortedRef.current = true
    getSocket().emit('cancel', { session_id: currentSession || '' })
    setIsThinking(false)
    setThinkingContent('')
    setMessages(prev => prev.map(m => (m.streaming ? { ...m, streaming: false } : m)))
    addToast('info', 'Geração interrompida')
  }, [currentSession, addToast])

  const createSession = useCallback(() => {
    getSocket().emit('create_session')
  }, [])

  const loadSession = useCallback((id: string) => {
    getSocket().emit('load_session', { session_id: id })
  }, [])

  const deleteSession = useCallback((id: string) => {
    getSocket().emit('delete_session', { session_id: id })
    setSessions(prev => prev.filter(s => s.id !== id))
    if (currentSession === id) {
      setCurrentSession(null)
      setMessages([])
    }
  }, [currentSession])

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-surface-950">
      {/* User menu no topo */}
      <div className="fixed top-2 right-4 z-50 flex items-center gap-2">
        {user ? (
          <div className="flex items-center gap-2">
            <span className="text-xs text-slate-500">{user.username}</span>
            <button
              onClick={() => setShowDataSettings(true)}
              className="text-xs text-slate-600 hover:text-slate-300 transition-colors"
            >
              ⚙️ Dados
            </button>
            <button
              onClick={() => { localStorage.removeItem('auth_token'); setUser(null); setShowAuth(false) }}
              className="text-xs text-slate-600 hover:text-slate-300 transition-colors"
            >
              Sair
            </button>
          </div>
        ) : (
          <button
            onClick={() => setShowAuth(true)}
            className="text-xs text-slate-600 hover:text-slate-300 transition-colors"
          >
            🔐 Entrar
          </button>
        )}
        <select
          value={locale}
          onChange={(e) => setLocaleState(e.target.value as Locale)}
          className="text-[10px] bg-transparent text-slate-500 border border-white/[0.06] rounded px-1 py-0.5 outline-none cursor-pointer hover:text-slate-300"
          aria-label="Idioma"
        >
          {SUPPORTED_LOCALES.map((l) => (
            <option key={l.code} value={l.code} className="bg-surface-800 text-slate-200">
              {l.native}
            </option>
          ))}
        </select>
      </div>
      <Sidebar
        open={sidebarOpen}
        onToggle={() => setSidebarOpen(!sidebarOpen)}
        sessions={sessions}
        currentSession={currentSession}
        onCreateSession={createSession}
        onLoadSession={loadSession}
        onDeleteSession={deleteSession}
        agents={agents}
        systemInfo={systemInfo}
        connected={connected}
        view={view}
        onViewChange={setView}
      />

      <main className="flex-1 flex flex-col min-w-0 relative">
        {view === 'chat' && (
          <Chat
            messages={messages}
            isThinking={isThinking}
            thinkingContent={thinkingContent}
            onSend={sendMessage}
            onStop={stopGeneration}
            connected={connected}
            systemInfo={systemInfo}
          />
        )}
        {view === 'dashboard' && <Dashboard systemInfo={systemInfo} agents={agents} />}
        {view === 'photo-editor' && <PhotoEditor addToast={addToast} />}
        {view === 'advanced-editor' && (
          <TuiImageEditor onBack={() => setView('chat')} />
        )}
        {view === 'analytics' && <Analytics />}
        {view === 'video-editor' && (
          <VideoEditor onBack={() => setView('chat')} />
        )}
        {view === 'canvas-editor' && (
          <CanvasEditor addToast={addToast} />
        )}
        {view === 'project-pipeline' && (
          <div className="flex flex-col items-center justify-center h-full text-zinc-500">
            <span className="text-4xl mb-4">🤖</span>
            <p className="text-lg font-medium mb-2">AI Project Pipeline</p>
            <p className="text-sm text-zinc-600">Use the chat to generate AI-powered layouts</p>
            <p className="text-xs text-zinc-700 mt-2">Try: "Create a social media post about AI technology"</p>
            <button
              onClick={() => setView('chat')}
              className="mt-6 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm transition-colors"
            >
              Open Chat
            </button>
          </div>
        )}
      </main>

      <Toaster toasts={toasts} />

      {showAuth && (
        <Login
          onLogin={(token: string) => {
            localStorage.setItem('auth_token', token)
            try {
              const payload = JSON.parse(atob(token.split('.')[1]))
              setUser({ username: payload.sub, role: payload.role || 'user' })
            } catch {
              setUser({ username: 'user', role: 'user' })
            }
            setShowAuth(false)
          }}
          onClose={() => setShowAuth(false)}
        />
      )}

      {showDataSettings && user && (
        <DataSettings
          onClose={() => setShowDataSettings(false)}
          onAccountDeleted={() => {
            localStorage.removeItem('auth_token')
            setUser(null)
            setShowDataSettings(false)
          }}
        />
      )}
    </div>
  )
}
