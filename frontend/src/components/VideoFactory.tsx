import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle, CheckCircle2, Clapperboard, Download, FileText, Flame,
  Loader2, RefreshCw, Scissors, Sparkles, Wand2,
} from 'lucide-react'
import type { Toast } from '../App'

interface Scene { indice: number; titulo: string; narracao: string; visual: string; keyword: string; gancho: string }
interface ScriptData { tema: string; titulo: string; gancho: string; cta: string; cenas: Scene[]; palavras_chave: string[] }
interface Postpack { plataformas: Record<string, string>; seo: { titulo: string; descricao: string; tags: string[]; capitulos: string[] }; hashtags: string[] }
interface Job { job_id: string; estado: string; etapa?: string; tema?: string; roteiro?: ScriptData; gancho_score?: number; postpack?: Postpack; opcoes?: Record<string, boolean> }
interface Status {
  ffmpeg: boolean; edge_tts: boolean; kit_mythos: boolean; formatos: string[]; proporcoes: string[]; jobs: number
  modos_visuais?: string[]
  presets_visuais?: { id: string; nome: string; prompt: string }[]
  taste?: Record<string, string>
  providers?: { comfyui?: { running: boolean; checkpoints: string[] }; wangp?: { ready: boolean; wan_models: string[] } }
}

const MODOS = [
  { id: 'auto', label: 'Auto (IA rápida)', hint: 'ComfyUI + Ken Burns quando disponível' },
  { id: 'comfyui', label: 'Imagens IA + Motion', hint: 'Cena a cena no ComfyUI' },
  { id: 'wan', label: 'Wan 2.1 Vídeo IA', hint: 'ComfyUI → Wan 2.1 img2vid (lento, alta qualidade)' },
  { id: 'slides', label: 'Slides + Motion', hint: 'Sem GPU de difusão' },
]

const FORMATS = ['9:16', '16:9', '1:1'] as const
const FACELESS = ['story', 'top-n', 'rapid-facts', 'quiz', 'would-you-rather', 'text-story', 'quote']
const PLATFORMS = [
  ['tiktok', 'TikTok'], ['reels', 'Reels'], ['youtube_shorts', 'Shorts'], ['x', 'X'], ['linkedin', 'LinkedIn'],
] as const

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...init })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error((data as { detail?: string }).detail || `HTTP ${res.status}`)
  return data as T
}

function downloadBlob(name: string, content: string, type: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([content], { type }))
  a.download = name
  a.click()
  URL.revokeObjectURL(a.href)
}

function scoreColor(score: number): string {
  if (score >= 70) return 'text-emerald-400'
  if (score >= 45) return 'text-amber-300'
  return 'text-rose-400'
}

export function VideoFactory({ addToast }: { addToast: (type: Toast['type'], message: string) => void }) {
  const [status, setStatus] = useState<Status | null>(null)
  const [tema, setTema] = useState('Como ganhar dinheiro com IA criando vídeos virais')
  const [formato, setFormato] = useState('9:16')
  const [faceless, setFaceless] = useState('')
  const [comVoz, setComVoz] = useState(true)
  const [comMusica, setComMusica] = useState(true)
  const [usarLlm, setUsarLlm] = useState(false)
  const [modoVisual, setModoVisual] = useState('auto')
  const [estiloVisual, setEstiloVisual] = useState('3d_ultra')
  const [roteiroDetalhado, setRoteiroDetalhado] = useState('')
  const [progress, setProgress] = useState('')
  const [busy, setBusy] = useState<string | null>(null)
  const [job, setJob] = useState<Job | null>(null)
  const [render, setRender] = useState<Record<string, any> | null>(null)
  const [platform, setPlatform] = useState('tiktok')
  const [jobs, setJobs] = useState<Job[]>([])
  const [analyzeText, setAnalyzeText] = useState('O erro que 90% das pessoas cometem com dinheiro? Veja o que ninguém te contou.')
  const [analysis, setAnalysis] = useState<Record<string, any> | null>(null)

  const refresh = useCallback(async () => {
    try {
      const [s, j] = await Promise.all([api<Status>('/api/video-factory/status'), api<Job[]>('/api/video-factory/jobs?limite=8')])
      setStatus(s); setJobs(j)
      if (s.taste?.modo_visual) setModoVisual(s.taste.modo_visual)
      if (s.taste?.estilo_visual) setEstiloVisual(s.taste.estilo_visual)
    } catch (e) { /* silent */ }
  }, [])
  useEffect(() => { refresh() }, [refresh])

  const cenas = job?.roteiro?.cenas || []

  const criar = async () => {
    if (!tema.trim() && !roteiroDetalhado.trim()) return
    setBusy('roteiro'); setRender(null)
    try {
      const data = await api<Job>('/api/video-factory/jobs', {
        method: 'POST', body: JSON.stringify({ tema, formato, usar_llm: usarLlm, com_voz: comVoz, com_musica: comMusica, estilo_faceless: faceless, roteiro_detalhado: roteiroDetalhado }),
      })
      setJob(data); addToast('success', `Roteiro criado (${data.job_id}) — revise antes de renderizar`)
      refresh()
    } catch (e) { addToast('error', String(e instanceof Error ? e.message : e)) }
    finally { setBusy(null) }
  }

  const renderizar = async () => {
    if (!job) return
    setBusy('render'); setProgress('Iniciando renderização...')
    try {
      await api<any>(`/api/video-factory/jobs/${job.job_id}/render-async`, {
        method: 'POST', body: JSON.stringify({
          roteiro_override: job.roteiro, com_voz: comVoz, com_musica: comMusica,
          modo_visual: modoVisual, estilo_visual: estiloVisual,
        }),
      })
      const limite = Date.now() + 90 * 60 * 1000
      let data: any = null
      while (Date.now() < limite) {
        await new Promise((r) => setTimeout(r, 4000))
        const st = await api<any>(`/api/video-factory/tasks/${job.job_id}`)
        setProgress(st.etapa || st.estado)
        if (st.estado === 'concluido') { data = st.resultado; break }
        if (st.estado === 'falhou') throw new Error(st.erro || 'Falha na renderização')
      }
      if (!data) throw new Error('Timeout aguardando renderização')
      setRender(data); setJob((j) => j ? { ...j, estado: data.estado, postpack: data.postpack } : j)
      addToast('success', `Vídeo renderizado (${data.qualidade?.duracao_s || '?'}s • ${data.render?.provider || 'local'})`)
      refresh()
    } catch (e) { addToast('error', String(e instanceof Error ? e.message : e)) }
    finally { setBusy(null); setProgress('') }
  }

  const reparar = async (indice: number, nova_narracao: string, novo_titulo: string, nova_visual: string) => {
    if (!job) return
    try {
      await api(`/api/video-factory/jobs/${job.job_id}/repair`, { method: 'POST', body: JSON.stringify({ indice, nova_narracao, novo_titulo, nova_visual }) })
      addToast('success', `Cena ${indice + 1} reparada`)
    } catch (e) { addToast('error', String(e instanceof Error ? e.message : e)) }
  }

  const variantes = async () => {
    if (!job) return
    setBusy('variantes')
    try {
      const data = await api<any>(`/api/video-factory/jobs/${job.job_id}/variants`, { method: 'POST', body: JSON.stringify({ total: 3 }) })
      setJob((j) => j ? { ...j, ...data } : j); addToast('success', `${data.variantes?.length || 0} variantes geradas`)
    } catch (e) { addToast('error', String(e instanceof Error ? e.message : e)) }
    finally { setBusy(null) }
  }

  const exportar = async () => {
    if (!job) return
    setBusy('export')
    try {
      const data = await api<any>(`/api/video-factory/jobs/${job.job_id}/export`, { method: 'POST' })
      addToast('success', `Pacote ZIP gerado (${Math.round((data.bytes || 0) / 1024)} KB) — ${data.zip}`)
    } catch (e) { addToast('error', String(e instanceof Error ? e.message : e)) }
    finally { setBusy(null) }
  }

  const analisar = async () => {
    setBusy('analise')
    try { setAnalysis(await api('/api/video-factory/analyze', { method: 'POST', body: JSON.stringify({ texto: analyzeText, energia: 0.7, pausas: 1 }) })) }
    catch (e) { addToast('error', String(e instanceof Error ? e.message : e)) }
    finally { setBusy(null) }
  }

  const setCena = (i: number, patch: Partial<Scene>) => {
    setJob((j) => {
      if (!j?.roteiro) return j
      const cenasN = j.roteiro.cenas.map((c) => c.indice === i ? { ...c, ...patch } : c)
      return { ...j, roteiro: { ...j.roteiro, cenas: cenasN } }
    })
  }

  const postpack = (render?.postpack || job?.postpack) as Postpack | undefined
  const textoPlataforma = postpack?.plataformas?.[platform] || ''

  const captionPreview = useMemo(() => {
    const txt = cenas.map((c) => c.narracao).join(' ')
    return txt.split(/\s+/).slice(0, 40)
  }, [cenas])

  const pain = new Set(['perda', 'perder', 'erro', 'risco', 'medo', 'dívida', 'falha', 'problema', 'frustrado', 'cansado', 'caro', 'prejuízo', 'armadilha', 'perigoso', 'urgente', 'custa'])
  const money = new Set(['dinheiro', 'renda', 'lucro', 'investimento', 'economizar', 'milhão', 'reais', 'grátis', 'receita', 'vendas', 'crescimento', 'valor', 'retorno', 'roi', 'ganhar'])

  return (
    <div className="h-full min-h-0 overflow-auto bg-surface-900 text-slate-200 p-4">
      <div className="flex items-center justify-between gap-3 mb-4 flex-wrap">
        <div>
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-fuchsia-500/30 to-cyan-500/20 border border-white/10 flex items-center justify-center">
              <Clapperboard className="w-4 h-4 text-fuchsia-300" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-white">Fábrica Viral MYTHOS</h2>
              <p className="text-[11px] text-slate-400">Roteiro → revisão → render local → shorts/postpack → export • 100% original</p>
            </div>
          </div>
        </div>
        <div className="flex items-center gap-2 text-[11px]">
          <span className={`px-2 py-1 rounded border ${status?.ffmpeg ? 'border-emerald-500/30 text-emerald-300 bg-emerald-500/10' : 'border-rose-500/30 text-rose-300 bg-rose-500/10'}`}>ffmpeg {status?.ffmpeg ? 'ok' : 'off'}</span>
          <span className={`px-2 py-1 rounded border ${status?.edge_tts ? 'border-emerald-500/30 text-emerald-300 bg-emerald-500/10' : 'border-amber-500/30 text-amber-300 bg-amber-500/10'}`}>Edge TTS</span>
          <span className="px-2 py-1 rounded border border-white/10 text-slate-400">Kit {status?.kit_mythos ? 'ok' : '—'}</span>
          <span className={`px-2 py-1 rounded border ${status?.providers?.comfyui?.running ? 'border-fuchsia-500/30 text-fuchsia-300 bg-fuchsia-500/10' : 'border-white/10 text-slate-500'}`}>ComfyUI {status?.providers?.comfyui?.running ? 'on' : 'off'}</span>
          <span className={`px-2 py-1 rounded border ${status?.providers?.wangp?.ready ? 'border-cyan-500/30 text-cyan-300 bg-cyan-500/10' : 'border-white/10 text-slate-500'}`}>Wan 2.1 {status?.providers?.wangp?.ready ? 'pronto' : 'off'}</span>
          <button onClick={refresh} className="p-1.5 rounded hover:bg-white/10 text-slate-400"><RefreshCw className="w-3.5 h-3.5" /></button>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-[340px_minmax(0,1fr)_360px] gap-4">
        {/* LEFT: command deck */}
        <div className="space-y-3">
          <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3 space-y-3">
            <label className="block text-[11px] text-slate-400">Tema / prompt do vídeo</label>
            <textarea value={tema} onChange={(e) => setTema(e.target.value)} rows={4}
              className="w-full bg-black/20 border border-white/10 rounded-lg px-3 py-2 text-sm text-white outline-none focus:border-accent-2/50 resize-none" />
            <div className="flex gap-2 flex-wrap">
              {FORMATS.map((f) => (
                <button key={f} onClick={() => setFormato(f)}
                  className={`px-2.5 py-1 rounded-md text-[11px] border ${formato === f ? 'bg-accent-2/20 text-accent-2 border-accent-2/30' : 'border-white/10 text-slate-400 hover:text-white'}`}>{f}</button>
              ))}
            </div>
            <div>
              <div className="text-[11px] text-slate-400 mb-2">Formato faceless (opcional)</div>
              <div className="flex flex-wrap gap-1.5">
                <button onClick={() => setFaceless('')} className={`px-2 py-1 rounded text-[10px] border ${!faceless ? 'bg-fuchsia-500/20 text-fuchsia-200 border-fuchsia-500/30' : 'border-white/10 text-slate-400'}`}>roteiro livre</button>
                {FACELESS.map((f) => (
                  <button key={f} onClick={() => setFaceless(f)} className={`px-2 py-1 rounded text-[10px] border ${faceless === f ? 'bg-fuchsia-500/20 text-fuchsia-200 border-fuchsia-500/30' : 'border-white/10 text-slate-400 hover:text-white'}`}>{f}</button>
                ))}
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2 text-[11px]">
              <label className="flex items-center gap-2 text-slate-300"><input type="checkbox" checked={comVoz} onChange={(e) => setComVoz(e.target.checked)} />Narração Edge TTS</label>
              <label className="flex items-center gap-2 text-slate-300"><input type="checkbox" checked={comMusica} onChange={(e) => setComMusica(e.target.checked)} />Trilha Kit Mythos</label>
              <label className="flex items-center gap-2 text-slate-300"><input type="checkbox" checked={usarLlm} onChange={(e) => setUsarLlm(e.target.checked)} />Roteiro por IA grátis</label>
              <div className="text-slate-500">voz: pt-BR-AntonioNeural</div>
            </div>
            <div>
              <div className="text-[11px] text-slate-400 mb-1.5">Motor de vídeo (ComfyUI + Wan 2.1)</div>
              <div className="grid grid-cols-2 gap-1.5">
                {MODOS.map((m) => (
                  <button key={m.id} title={m.hint} onClick={() => setModoVisual(m.id)}
                    className={`px-2 py-1.5 rounded-md text-[10px] text-left border ${modoVisual === m.id ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/40' : 'border-white/10 text-slate-400 hover:text-white'}`}>
                    {m.label}
                  </button>
                ))}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-400 mb-1.5">Roteiro detalhado (HOOK / ATOS, opcional)</div>
              <textarea value={roteiroDetalhado} onChange={(e) => setRoteiroDetalhado(e.target.value)} rows={3}
                placeholder={'HOOK [0-30s]\n01 Narração: "..." | Persian empire map India Egypt, whip pan zoom'}
                className="w-full bg-black/20 border border-white/10 rounded-lg px-2 py-1.5 text-[11px] text-slate-200 outline-none resize-none placeholder:text-slate-600" />
            </div>
            <div>
              <div className="text-[11px] text-slate-400 mb-1.5">Estilo visual / prompt</div>
              <select value={estiloVisual} onChange={(e) => setEstiloVisual(e.target.value)}
                className="w-full bg-black/30 border border-white/10 rounded-lg px-2 py-1.5 text-xs text-slate-200 outline-none">
                {(status?.presets_visuais || []).map((p) => (
                  <option key={p.id} value={p.id}>{p.nome}</option>
                ))}
              </select>
            </div>
            <button onClick={criar} disabled={!!busy}
              className="w-full flex items-center justify-center gap-2 px-3 py-2.5 rounded-lg bg-gradient-to-r from-fuchsia-600/80 to-cyan-600/70 text-white text-sm font-medium hover:from-fuchsia-500 hover:to-cyan-500 disabled:opacity-50">
              {busy === 'roteiro' ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />} Gerar roteiro para revisão
            </button>
          </div>

          <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3 space-y-2">
            <div className="flex items-center gap-2 text-[11px] text-slate-300"><Scissors className="w-3.5 h-3.5 text-amber-300" />Analisar momento viral</div>
            <textarea value={analyzeText} onChange={(e) => setAnalyzeText(e.target.value)} rows={3}
              className="w-full bg-black/20 border border-white/10 rounded-lg px-3 py-2 text-xs text-slate-200 outline-none resize-none" />
            <button onClick={analisar} disabled={!!busy} className="px-3 py-1.5 rounded-lg bg-white/5 border border-white/10 text-xs text-slate-200 hover:bg-white/10 disabled:opacity-50">
              {busy === 'analise' ? 'Analisando...' : 'Pontuar gancho + cortes'}
            </button>
            {analysis && (
              <div className="text-[11px] space-y-1 text-slate-300">
                <div>Score momento: <span className={scoreColor(analysis.momento?.score || 0)}>{analysis.momento?.score}</span> • padrões: {(analysis.momento?.padroes || []).join(', ') || '—'}</div>
                <div>Cortes: {analysis.cortes?.palavras_removidas || 0} palavras • {analysis.cortes?.segundos_economizados || 0}s economizados</div>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
            <div className="text-[11px] text-slate-400 mb-2">Jobs recentes</div>
            <div className="space-y-1.5 max-h-40 overflow-auto">
              {jobs.map((j) => (
                <button key={j.job_id} onClick={() => { setJob(j); setRender(null) }}
                  className={`w-full text-left px-2 py-1.5 rounded border text-[11px] ${job?.job_id === j.job_id ? 'border-accent-2/30 bg-accent-2/10 text-accent-2' : 'border-white/5 text-slate-400 hover:bg-white/[0.03]'}`}>
                  <div className="truncate">{j.tema || j.job_id}</div>
                  <div className="text-[10px] opacity-70">{j.job_id} • {j.estado}</div>
                </button>
              ))}
              {!jobs.length && <div className="text-[11px] text-slate-500">Nenhuma produção ainda.</div>}
            </div>
          </div>
        </div>

        {/* CENTER: pipeline + review */}
        <div className="space-y-3 min-w-0">
          <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
            <div className="flex items-center justify-between gap-2 mb-3 flex-wrap">
              <div className="flex items-center gap-2 text-[11px]">
                {['Roteiro', 'Revisão', 'Render', 'Postpack', 'Export'].map((step, i) => {
                  const active = (i === 0 && !!job) || (i === 1 && job?.estado === 'aguardando_revisao') || (i === 2 && !!render) || (i === 3 && !!postpack) || (i === 4 && job?.estado === 'concluido')
                  return <span key={step} className={`px-2 py-1 rounded-full border ${active ? 'border-cyan-400/30 text-cyan-200 bg-cyan-500/10' : 'border-white/10 text-slate-500'}`}>{i + 1}. {step}</span>
                })}
              </div>
              <div className="flex gap-2">
                <button onClick={variantes} disabled={!job || !!busy} className="px-3 py-1.5 rounded-lg bg-white/5 border border-white/10 text-xs hover:bg-white/10 disabled:opacity-40">Gerar 3 variantes</button>
                <button onClick={renderizar} disabled={!job || !!busy} className="px-3 py-1.5 rounded-lg bg-emerald-500/20 border border-emerald-500/30 text-emerald-200 text-xs hover:bg-emerald-500/30 disabled:opacity-40 flex items-center gap-1.5">
                  {busy === 'render' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Wand2 className="w-3.5 h-3.5" />} Aprovar & renderizar
                </button>
              </div>
            </div>

            {busy === 'render' && (
              <div className="flex items-center gap-2 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-2 text-xs text-cyan-200">
                <Loader2 className="w-4 h-4 animate-spin shrink-0" /> {progress || 'Renderizando...'}
              </div>
            )}

            {!job && <div className="py-16 text-center text-slate-500 text-sm">Crie um roteiro para abrir o portão de revisão.</div>}

            {job?.roteiro && (
              <div className="space-y-3">
                <div className="flex items-start justify-between gap-3 flex-wrap">
                  <div>
                    <div className="text-white font-medium">{job.roteiro.titulo}</div>
                    <div className="text-[11px] text-slate-400 mt-1">Gancho: <span className="text-fuchsia-200">{job.roteiro.gancho}</span></div>
                    <div className="text-[11px] text-slate-500">CTA: {job.roteiro.cta}</div>
                  </div>
                  <div className="text-right">
                    <div className={`text-2xl font-bold ${scoreColor(job.gancho_score || 0)}`}>{job.gancho_score || 0}</div>
                    <div className="text-[10px] text-slate-400">score do gancho</div>
                  </div>
                </div>

                <div className="space-y-2">
                  {cenas.map((c) => (
                    <div key={c.indice} className="rounded-lg border border-white/[0.06] bg-black/20 p-3">
                      <div className="flex items-center justify-between gap-2 mb-2">
                        <input value={c.titulo} onChange={(e) => setCena(c.indice, { titulo: e.target.value })}
                          className="bg-transparent text-xs font-semibold text-cyan-200 outline-none w-full" />
                        <span className="text-[10px] text-slate-500 shrink-0">cena {c.indice + 1}</span>
                      </div>
                      <textarea value={c.narracao} onChange={(e) => setCena(c.indice, { narracao: e.target.value })} rows={2}
                        className="w-full bg-transparent text-sm text-slate-200 outline-none resize-none" />
                      <div className="mt-2 space-y-1.5">
                        <div className="text-[10px] text-slate-400">Direção visual / câmera (prompt ComfyUI + Wan 2.1):</div>
                        <input value={c.visual || ''} onChange={(e) => setCena(c.indice, { visual: e.target.value })}
                          className="w-full bg-black/30 border border-white/10 rounded px-2 py-1 text-[11px] text-amber-200 outline-none focus:border-cyan-400/40" />
                        <div className="flex items-center justify-between gap-2">
                          <div className="text-[10px] text-slate-500">keyword: <span className="text-slate-300">{c.keyword}</span></div>
                          <button onClick={() => reparar(c.indice, c.narracao, c.titulo, c.visual || '')} className="text-[10px] px-2 py-1 rounded border border-white/10 text-slate-300 hover:bg-white/5">Salvar reparo</button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {render && (
            <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/[0.04] p-3 space-y-3">
              <div className="flex items-center gap-2 text-emerald-200 text-sm font-medium"><CheckCircle2 className="w-4 h-4" /> Render concluído</div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-[11px]">
                <div className="rounded-lg bg-black/20 p-2"><div className="text-slate-400">Duração</div><div className="text-white">{render.qualidade?.duracao_s || render.render?.duracao_s || '?'}s</div></div>
                <div className="rounded-lg bg-black/20 p-2"><div className="text-slate-400">Tamanho</div><div className="text-white">{Math.round((render.qualidade?.bytes || 0) / 1024)} KB</div></div>
                <div className="rounded-lg bg-black/20 p-2"><div className="text-slate-400">Palavras cortadas</div><div className="text-white">{render.cortes?.palavras_removidas || 0}</div></div>
                <div className="rounded-lg bg-black/20 p-2"><div className="text-slate-400">Economia</div><div className="text-white">{render.cortes?.segundos_economizados || 0}s</div></div>
              </div>
              <video controls className="w-full max-h-[420px] rounded-lg bg-black" src={`/api/video-factory/jobs/${job?.job_id}/media`} />
              <div className="text-[10px] text-slate-500 break-all">Arquivo local: {render.render?.video}</div>
              <div className="flex gap-2 flex-wrap">
                <button onClick={() => downloadBlob(`${job?.job_id}.srt`, render.legendas?.srt || '', 'text/plain')} className="px-3 py-1.5 rounded-lg border border-white/10 text-xs text-slate-200 hover:bg-white/5 flex items-center gap-1.5"><Download className="w-3.5 h-3.5" />SRT</button>
                <button onClick={() => downloadBlob(`${job?.job_id}.vtt`, render.legendas?.vtt || '', 'text/vtt')} className="px-3 py-1.5 rounded-lg border border-white/10 text-xs text-slate-200 hover:bg-white/5 flex items-center gap-1.5"><Download className="w-3.5 h-3.5" />VTT</button>
                <button onClick={() => downloadBlob(`${job?.job_id}.ass`, render.legendas?.ass || '', 'text/plain')} className="px-3 py-1.5 rounded-lg border border-white/10 text-xs text-slate-200 hover:bg-white/5 flex items-center gap-1.5"><Download className="w-3.5 h-3.5" />ASS</button>
                <button onClick={exportar} disabled={!!busy} className="px-3 py-1.5 rounded-lg bg-accent-2/20 text-accent-2 text-xs hover:bg-accent-2/30 disabled:opacity-50 flex items-center gap-1.5"><FileText className="w-3.5 h-3.5" />Exportar pacote ZIP</button>
              </div>
            </div>
          )}
        </div>

        {/* RIGHT: score / captions / postpack */}
        <div className="space-y-3">
          <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
            <div className="flex items-center gap-2 text-[11px] text-slate-300 mb-2"><Flame className="w-3.5 h-3.5 text-orange-300" />Prévia de legenda (dor/ dinheiro)</div>
            <div className="rounded-lg bg-black/30 border border-white/5 p-3 min-h-[72px] text-sm leading-7">
              {captionPreview.length ? captionPreview.map((w, i) => {
                const clean = w.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]/g, '')
                const cls = money.has(clean) ? 'text-emerald-300' : pain.has(clean) ? 'text-orange-300' : 'text-white'
                return <span key={i} className={`${cls} mr-1`}>{w}</span>
              }) : <span className="text-slate-500 text-xs">As palavras-chave de dor (laranja) e dinheiro (verde) aparecem aqui.</span>}
            </div>
          </div>

          <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
            <div className="text-[11px] text-slate-300 mb-2">Postpack por plataforma</div>
            <div className="flex gap-1 flex-wrap mb-2">
              {PLATFORMS.map(([id, label]) => (
                <button key={id} onClick={() => setPlatform(id)} className={`px-2 py-1 rounded text-[10px] border ${platform === id ? 'bg-accent-2/20 text-accent-2 border-accent-2/30' : 'border-white/10 text-slate-400'}`}>{label}</button>
              ))}
            </div>
            <textarea readOnly value={textoPlataforma} rows={8}
              className="w-full bg-black/20 border border-white/10 rounded-lg px-3 py-2 text-[11px] text-slate-300 outline-none resize-none" />
            <div className="flex justify-between items-center mt-2">
              <div className="text-[10px] text-slate-500 truncate pr-2">{postpack?.seo?.titulo || 'SEO pronto ao gerar roteiro'}</div>
              <button onClick={() => { navigator.clipboard?.writeText(textoPlataforma); addToast('success', 'Copiado') }} disabled={!textoPlataforma}
                className="px-2 py-1 rounded border border-white/10 text-[10px] text-slate-300 hover:bg-white/5 disabled:opacity-40">Copiar</button>
            </div>
          </div>

          <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
            <div className="text-[11px] text-slate-300 mb-2">Variantes word-anchored</div>
            <div className="space-y-1.5">
              {((job as any)?.variantes || []).map((v: any) => (
                <div key={v.id} className="rounded-lg border border-white/5 bg-black/20 p-2">
                  <div className="flex justify-between text-[11px]"><span className="text-slate-200">{v.id}</span><span className={scoreColor(v.score || 0)}>{v.score}</span></div>
                  <div className="text-[10px] text-slate-400 mt-1">{v.gancho}</div>
                </div>
              ))}
              {!((job as any)?.variantes?.length) && <div className="text-[11px] text-slate-500">Gere variantes para testar ganchos diferentes mantendo o mesmo corpo.</div>}
            </div>
          </div>

          <div className="rounded-xl border border-amber-500/20 bg-amber-500/[0.05] p-3 text-[11px] text-amber-100/90">
            <div className="flex items-center gap-2 font-medium mb-1"><AlertTriangle className="w-3.5 h-3.5" />Portão de qualidade</div>
            Nada é postado automaticamente. O fluxo exige revisão do roteiro, render local e exportação explícita — padrão “review before publish”.
          </div>
        </div>
      </div>
    </div>
  )
}
