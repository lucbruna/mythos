import { useEffect, useRef, useState } from 'react'
import ImageEditor from 'tui-image-editor'
import 'tui-image-editor/dist/tui-image-editor.css'

interface TuiImageEditorProps {
  image?: string
  onSave?: (dataUrl: string) => void
  onBack?: () => void
}

export default function TuiImageEditorWrapper({ image, onSave, onBack }: TuiImageEditorProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const editorRef = useRef<any>(null)
  const [loaded, setLoaded] = useState(false)
  const [statusMsg, setStatusMsg] = useState('')

  useEffect(() => {
    if (!containerRef.current || editorRef.current) return

    const editor = new ImageEditor(containerRef.current, {
      cssMaxWidth: window.innerWidth - 60,
      cssMaxHeight: window.innerHeight - 80,
      selectionStyle: {
        cornerSize: 10,
        rotatingPointOffset: 70,
      },
      usageStatistics: false,
    })
    editorRef.current = editor

    const initImage = image || 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='
    editor.loadImageFromURL(initImage, 'Image').then(() => {
      setLoaded(true)
    })

    const handleResize = () => {
      // tui-image-editor handles resize internally
    }
    window.addEventListener('resize', handleResize)
    return () => {
      window.removeEventListener('resize', handleResize)
    }
  }, [image])

  const handleSaveToMythos = async () => {
    const editor = editorRef.current
    if (!editor) return
    try {
      const dataUrl = editor.toDataURL()
      if (onSave) {
        onSave(dataUrl)
        return
      }
      const resp = await fetch(dataUrl)
      const blob = await resp.blob()
      const fd = new FormData()
      fd.append('file', blob, 'edited_image.png')
      const result = await fetch('/api/photo/upload', {
        method: 'POST',
        body: fd,
      })
      const data = await result.json()
      if (data.success) {
        setStatusMsg('✅ Salvo!')
        setTimeout(() => setStatusMsg(''), 2000)
      }
    } catch {
      setStatusMsg('❌ Erro ao salvar')
    }
  }

  const handleApplyMythosFilter = async (preset: string) => {
    const editor = editorRef.current
    if (!editor) return
    try {
      const dataUrl = editor.toDataURL()
      const resp = await fetch('/api/photo/filter', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: dataUrl, preset }),
      })
      const result = await resp.json()
      if (result.success && result.result_image) {
        await editor.loadImageFromURL(result.result_image, 'Filtered')
        setStatusMsg(`✅ ${preset}`)
        setTimeout(() => setStatusMsg(''), 2000)
      }
    } catch {
      setStatusMsg('❌ Erro')
    }
  }

  const mythosFilters = ['vintage', 'cinematic', 'bnw', 'warm', 'cool', 'dramatic', 'soft', 'vivid', 'sepia', 'fade']

  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', background: '#0f0f1a', display: 'flex', flexDirection: 'column' }}>
      <div style={{
        height: 44, background: '#16213e', display: 'flex', alignItems: 'center',
        padding: '0 16px', gap: 8, borderBottom: '1px solid #2a2a4a', flexShrink: 0,
      }}>
        <span style={{ color: '#6c63ff', fontWeight: 700, fontSize: 14 }}>MYTHOS AI</span>
        <span style={{ color: '#333' }}>|</span>
        <span style={{ color: '#888', fontSize: 13 }}>Editor Avançado (TOAST UI)</span>
        <span style={{ flex: 1 }} />
        <button onClick={handleSaveToMythos} style={{
          background: 'linear-gradient(135deg,#6c63ff,#e040fb)', border: 'none', borderRadius: 6,
          padding: '6px 14px', color: '#fff', fontSize: 12, fontWeight: 600, cursor: 'pointer',
        }}>💾 Salvar</button>
        {onBack && (
          <button onClick={onBack} style={{
            background: 'none', border: 'none', color: '#6c63ff', cursor: 'pointer', fontSize: 12, marginLeft: 4,
          }}>&larr; Voltar</button>
        )}
      </div>
      <div style={{ display: 'flex', flex: 1, minHeight: 0 }}>
        <div ref={containerRef} style={{ flex: 1 }} />
        <div style={{
          width: 120, background: '#16213e', borderLeft: '1px solid #2a2a4a',
          padding: 8, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4,
        }}>
          <div style={{ color: '#9898cc', fontSize: 9, fontWeight: 600, textTransform: 'uppercase', letterSpacing: 1, marginBottom: 4 }}>
            MYTHOS Filters
          </div>
          {mythosFilters.map(f => (
            <button key={f} onClick={() => handleApplyMythosFilter(f)} style={{
              background: '#2a2a4a', border: 'none', borderRadius: 4, padding: '6px 8px',
              color: '#ccc', fontSize: 10, cursor: 'pointer', textAlign: 'left',
              textTransform: 'capitalize',
            }}>{f}</button>
          ))}
        </div>
      </div>
      {statusMsg && (
        <div style={{
          position: 'absolute', bottom: 20, left: '50%', transform: 'translateX(-50%)',
          background: '#1a1a2e', color: '#fff', padding: '8px 16px', borderRadius: 8,
          fontSize: 13, zIndex: 1000,
        }}>{statusMsg}</div>
      )}
      {!loaded && (
        <div style={{
          position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%, -50%)',
          color: '#888', fontSize: 14,
        }}>Carregando editor...</div>
      )}
    </div>
  )
}
