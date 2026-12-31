"""Orquestrador da Fábrica Viral MYTHOS com portão de revisão e retomada."""

from __future__ import annotations

import importlib.util
import json
import logging
import shutil
import subprocess
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from core.video_factory.edicao import gerar_legendas, plano_broll, plano_cortes, timeline_palavras
from core.video_factory.lingua import (
    FORMATOS_FACELESS,
    gerar_postpack,
    gerar_roteiro,
    gerar_variantes,
    importar_roteiro_detalhado,
    pontuar_gancho,
    pontuar_momento,
)
from core.video_factory.models import JobRecord, Scene, Script, TasteProfile, VideoFactoryError, Word
from core.video_factory.render import OUTPUT_DIR, pontuar_qualidade, renderizar_storyboard, roteiro_faceless

logger = logging.getLogger(__name__)


def _agora() -> str:
    """Timestamp ISO UTC atual."""
    return datetime.now(timezone.utc).isoformat()


def _llm_gratuito() -> Callable[[str], str] | None:
    """Retorna callable de LLM gratuito (OpenCode) quando disponível."""
    try:
        from core.volktra_bridge import volktra_bridge

        def _chamar(prompt: str) -> str:
            resp = volktra_bridge.ask_editor_ai(prompt, timeout=90.0)
            return str(resp.get("resposta", "")) if isinstance(resp, dict) else str(resp)

        return _chamar
    except (ImportError, RuntimeError) as exc:
        logger.info("LLM gratuito indisponível para roteiro: %s", exc)
        return None


class VideoFactory:
    """Fábrica de vídeo original, local-first e retomável."""

    def __init__(self) -> None:
        self._taste_path = OUTPUT_DIR / "taste.json"
        self._jobs_path = OUTPUT_DIR / "jobs.json"
        self._taste = self._carregar_taste()
        self._jobs: dict[str, JobRecord] = self._carregar_jobs()
        self._tarefas: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _carregar_taste(self) -> TasteProfile:
        """Carrega perfil de edição persistido."""
        if self._taste_path.exists():
            try:
                return TasteProfile.from_dict(json.loads(self._taste_path.read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                logger.warning("Falha ao ler taste, usando padrão: %s", exc)
        return TasteProfile()

    def _carregar_jobs(self) -> dict[str, JobRecord]:
        """Carrega trabalhos anteriores para retomada."""
        if not self._jobs_path.exists():
            return {}
        try:
            dados = json.loads(self._jobs_path.read_text(encoding="utf-8"))
            return {k: JobRecord(**v) for k, v in dados.items()}
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Falha ao ler jobs: %s", exc)
            return {}

    def _persistir(self) -> None:
        """Persiste perfil e trabalhos em disco."""
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self._taste_path.write_text(
            json.dumps(self._taste.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._jobs_path.write_text(
            json.dumps({k: v.to_dict() for k, v in self._jobs.items()}, ensure_ascii=False),
            encoding="utf-8",
        )

    def _obter_job(self, job_id: str) -> JobRecord:
        """Recupera trabalho ou lança erro específico."""
        if job_id not in self._jobs:
            raise VideoFactoryError(f"Trabalho inexistente: {job_id}")
        return self._jobs[job_id]

    def status(self) -> dict[str, Any]:
        """Informa capacidades locais e catálogos disponíveis."""
        kit = OUTPUT_DIR.parent.parent / "clones" / "volktra-editor" / "premium"
        providers = {}
        presets: list[dict[str, str]] = []
        try:
            from core.video_factory.providers import detectar_providers, presets_visuais
            providers = detectar_providers()
            presets = presets_visuais()
        except (ImportError, OSError, ValueError) as exc:
            logger.warning("Providers indisponíveis: %s", exc)
        return {
            "ativo": True,
            "versao": "1.3.0",
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "edge_tts": importlib.util.find_spec("edge_tts") is not None,
            "kit_mythos": kit.exists(),
            "formatos": list(FORMATOS_FACELESS),
            "proporcoes": ["9:16", "16:9", "1:1"],
            "modos_visuais": ["auto", "comfyui", "wan", "slides"],
            "presets_visuais": presets,
            "taste": self._taste.to_dict(),
            "jobs": len(self._jobs),
            "providers": providers,
        }

    def obter_taste(self) -> dict[str, Any]:
        """Retorna o perfil de edição atual."""
        return self._taste.to_dict()

    def atualizar_taste(self, dados: dict[str, Any]) -> dict[str, Any]:
        """Atualiza e persiste o perfil de edição."""
        self._taste = TasteProfile.from_dict({**self._taste.to_dict(), **dados})
        self._persistir()
        return self._taste.to_dict()

    def criar_job(
        self,
        tema: str,
        formato: str = "9:16",
        usar_llm: bool = True,
        com_voz: bool = True,
        com_musica: bool = True,
        estilo_faceless: str = "",
        roteiro_detalhado: str = "",
    ) -> dict[str, Any]:
        """Cria roteiro para revisão antes de gastar recursos de renderização."""
        if not tema.strip() and not roteiro_detalhado.strip():
            raise VideoFactoryError("Tema obrigatório")
        job_id = f"vf-{uuid.uuid4().hex[:10]}"
        job = JobRecord(job_id=job_id, tema=tema.strip() or "Roteiro detalhado", formato=formato, estado="aguardando_revisao")
        taste = TasteProfile.from_dict({**self._taste.to_dict(), "formato": formato})
        if roteiro_detalhado.strip():
            try:
                roteiro = importar_roteiro_detalhado(roteiro_detalhado, tema)
            except ValueError as exc:
                raise VideoFactoryError(str(exc)) from exc
        elif estilo_faceless:
            gancho = pontuar_gancho(f"Ninguém te contou isso sobre {tema}")
            roteiro = roteiro_faceless(tema, estilo_faceless, gancho["texto"], "Comenta e segue o MYTHOS.")
        else:
            roteiro = gerar_roteiro(tema, taste, _llm_gratuito() if usar_llm else None)
        job.roteiro = roteiro.to_dict()
        self._jobs[job_id] = job
        self._persistir()
        return {
            "job_id": job_id,
            "estado": job.estado,
            "roteiro": job.roteiro,
            "gancho_score": pontuar_gancho(roteiro.gancho)["score"],
            "postpack": gerar_postpack(roteiro.tema, roteiro.gancho, roteiro.cta, roteiro.palavras_chave),
            "opcoes": {"com_voz": com_voz, "com_musica": com_musica},
        }

    def aprovar_e_renderizar(
        self,
        job_id: str,
        roteiro_override: dict[str, Any] | None = None,
        com_voz: bool = True,
        com_musica: bool = True,
        progresso: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Aprova roteiro (ou revisão editada) e renderiza MP4 + legendas."""
        job = self._obter_job(job_id)
        dados = roteiro_override or job.roteiro
        if not dados or not dados.get("cenas"):
            raise VideoFactoryError("Roteiro sem cenas")
        taste = TasteProfile.from_dict({**self._taste.to_dict(), "formato": job.formato})
        cenas = [Scene(**c) for c in dados["cenas"]]
        roteiro = Script(
            tema=dados.get("tema", job.tema),
            titulo=dados.get("titulo", job.tema),
            gancho=dados.get("gancho", ""),
            cta=dados.get("cta", ""),
            cenas=cenas,
            palavras_chave=dados.get("palavras_chave", []),
            origem=dados.get("origem", "revisado"),
        )
        job.estado = "renderizando"
        job.etapa = "ffmpeg"
        self._persistir()
        try:
            render = renderizar_storyboard(roteiro, taste, job_id, com_voz, com_musica, progresso)
            legendas = gerar_legendas(cenas, taste)
            palavras = timeline_palavras(cenas)
            cortes = plano_cortes(palavras, taste)
            broll = plano_broll(cenas, taste)
            qualidade = pontuar_qualidade(Path(render["video"]))
            job.roteiro = roteiro.to_dict()
            job.legendas = {k: v for k, v in legendas.items() if k != "palavras"}
            job.cortes = {"cortes": cortes, "broll": broll}
            job.arquivos = {"video": render["video"], "ass": str(OUTPUT_DIR / job_id / "legendas.ass")}
            Path(job.arquivos["ass"]).write_text(legendas["ass"], encoding="utf-8")
            (OUTPUT_DIR / job_id / "legendas.srt").write_text(legendas["srt"], encoding="utf-8")
            (OUTPUT_DIR / job_id / "legendas.vtt").write_text(legendas["vtt"], encoding="utf-8")
            job.estado = "concluido"
            job.etapa = "revisao_final"
            job.atualizado_em = _agora()
            self._persistir()
            return {
                "job_id": job_id,
                "estado": job.estado,
                "render": render,
                "qualidade": qualidade,
                "cortes": cortes,
                "broll": broll,
                "legendas": {k: v for k, v in legendas.items() if k != "palavras"},
                "postpack": gerar_postpack(roteiro.tema, roteiro.gancho, roteiro.cta, roteiro.palavras_chave),
            }
        except (VideoFactoryError, OSError, subprocess.SubprocessError) as exc:
            job.estado = "falhou"
            job.erros.append(str(exc))
            job.atualizado_em = _agora()
            self._persistir()
            raise VideoFactoryError(f"Renderização falhou: {exc}") from exc

    def renderizar_async(
        self,
        job_id: str,
        roteiro_override: dict[str, Any] | None = None,
        com_voz: bool = True,
        com_musica: bool = True,
    ) -> dict[str, Any]:
        """Inicia renderização pesada (Wan 2.1/ComfyUI) em thread com progresso consultável."""
        self._obter_job(job_id)
        with self._lock:
            atual = self._tarefas.get(job_id, {})
            if atual.get("estado") == "renderizando":
                return atual
            tarefa = {"estado": "renderizando", "etapa": "iniciando", "resultado": None, "erro": ""}
            self._tarefas[job_id] = tarefa

        def _executar() -> None:
            def _progresso(msg: str) -> None:
                with self._lock:
                    self._tarefas[job_id]["etapa"] = msg
            try:
                resultado = self.aprovar_e_renderizar(
                    job_id, roteiro_override, com_voz, com_musica, _progresso
                )
                with self._lock:
                    self._tarefas[job_id].update({
                        "estado": "concluido", "etapa": "finalizado", "resultado": resultado,
                    })
            except (VideoFactoryError, OSError, subprocess.SubprocessError, ValueError) as exc:
                with self._lock:
                    self._tarefas[job_id].update({"estado": "falhou", "erro": str(exc)})

        threading.Thread(target=_executar, name=f"vf-render-{job_id}", daemon=True).start()
        return dict(tarefa)

    def estado_tarefa(self, job_id: str) -> dict[str, Any]:
        """Retorna progresso/resultado de uma renderização assíncrona."""
        with self._lock:
            return dict(self._tarefas.get(job_id, {"estado": "inexistente", "etapa": "", "resultado": None, "erro": ""}))

    def reparar_cena(
        self, job_id: str, indice: int, nova_narracao: str, novo_titulo: str = "", nova_visual: str = ""
    ) -> dict[str, Any]:
        """Repara uma cena específica sem refazer o roteiro inteiro."""
        job = self._obter_job(job_id)
        if not job.roteiro or not (0 <= indice < len(job.roteiro["cenas"])):
            raise VideoFactoryError("Índice de cena inválido")
        cena = job.roteiro["cenas"][indice]
        cena["narracao"] = nova_narracao or cena["narracao"]
        if novo_titulo:
            cena["titulo"] = novo_titulo
        if nova_visual:
            cena["visual"] = nova_visual
        cena["reparo"] = _agora()
        job.estado = "aguardando_revisao"
        self._persistir()
        return job.to_dict()

    def analisar_momentos(self, texto: str, energia: float = 0.5, pausas: int = 0) -> dict[str, Any]:
        """Pontua texto para seleção de Shorts e gera plano de corte."""
        taste = self._taste
        palavras = [
            Word(texto=t, inicio=i * 0.35, fim=(i + 1) * 0.35, falante="narrador")
            for i, t in enumerate(texto.split())
        ]
        return {
            "momento": pontuar_momento(texto, energia, pausas),
            "gancho": pontuar_gancho(texto[:120]),
            "cortes": plano_cortes(palavras, taste),
            "taste": taste.to_dict(),
        }

    def gerar_variantes(self, job_id: str, total: int = 3) -> dict[str, Any]:
        """Cria variantes word-anchored de um trabalho existente."""
        job = self._obter_job(job_id)
        if not job.roteiro:
            raise VideoFactoryError("Trabalho sem roteiro")
        roteiro = Script(**{k: v for k, v in job.roteiro.items() if k != "cenas"},
                         cenas=[Scene(**c) for c in job.roteiro["cenas"]])
        job.variantes = gerar_variantes(roteiro, self._taste, total)
        self._persistir()
        return {"job_id": job_id, "variantes": job.variantes}

    def exportar_pacote(self, job_id: str) -> dict[str, Any]:
        """Gera ZIP de revisão com vídeo, legendas, postpack e manifesto."""
        job = self._obter_job(job_id)
        pasta = OUTPUT_DIR / job_id
        if not pasta.exists():
            raise VideoFactoryError("Pasta de artefatos ausente")
        destino = pasta / f"{job_id}-pacote.zip"
        manifesto = {
            "job_id": job_id,
            "tema": job.tema,
            "estado": job.estado,
            "arquivos": sorted(p.name for p in pasta.iterdir() if p.is_file()),
            "postpack": gerar_postpack(job.tema, (job.roteiro or {}).get("gancho", ""),
                                       (job.roteiro or {}).get("cta", ""), []),
        }
        (pasta / "manifesto.json").write_text(
            json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as zf:
            for arquivo in pasta.iterdir():
                if arquivo.is_file() and arquivo != destino:
                    zf.write(arquivo, arquivo.name)
        return {"zip": str(destino), "bytes": destino.stat().st_size, "manifesto": manifesto}

    def listar_jobs(self, limite: int = 20) -> list[dict[str, Any]]:
        """Lista trabalhos mais recentes."""
        ordenados = sorted(self._jobs.values(), key=lambda j: j.criado_em, reverse=True)
        return [j.to_dict() for j in ordenados[:limite]]


video_factory = VideoFactory()
