"""Rotas HTTP da Fábrica Viral MYTHOS."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from core.video_factory import video_factory
from core.video_factory.models import VideoFactoryError
from core.video_factory.render import OUTPUT_DIR

router = APIRouter(prefix="/api/video-factory", tags=["video-factory"])


class JobCreate(BaseModel):
    """Payload de criação de produção."""

    tema: str = Field(default="", max_length=400)
    formato: str = "9:16"
    usar_llm: bool = True
    com_voz: bool = True
    com_musica: bool = True
    estilo_faceless: str = ""
    roteiro_detalhado: str = ""


class RenderRequest(BaseModel):
    """Payload de aprovação e renderização."""

    roteiro_override: dict[str, Any] | None = None
    com_voz: bool = True
    com_musica: bool = True
    modo_visual: str = ""
    estilo_visual: str = ""


class RepairRequest(BaseModel):
    """Payload de reparo de cena."""

    indice: int = Field(ge=0)
    nova_narracao: str = Field(min_length=1, max_length=1000)
    novo_titulo: str = ""
    nova_visual: str = ""


class VariantsRequest(BaseModel):
    """Payload de geração de variantes."""

    total: int = Field(default=3, ge=1, le=8)


class AnalyzeRequest(BaseModel):
    """Payload de análise de momento viral."""

    texto: str = Field(min_length=1, max_length=10000)
    energia: float = Field(default=0.5, ge=0.0, le=1.0)
    pausas: int = Field(default=0, ge=0, le=50)


class FacelessRequest(BaseModel):
    """Payload de estúdio faceless."""

    tema: str = Field(min_length=1, max_length=400)
    formato: str = "top-n"
    renderizar: bool = False
    com_voz: bool = True
    com_musica: bool = True


def _proteger(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Converte erros de domínio em HTTP 400."""
    try:
        return fn(*args, **kwargs)
    except VideoFactoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/status")
def status() -> dict[str, Any]:
    """Capacidades locais da fábrica."""
    return video_factory.status()


@router.get("/taste")
def obter_taste() -> dict[str, Any]:
    """Perfil de edição persistido."""
    return video_factory.obter_taste()


@router.post("/taste")
def atualizar_taste(payload: dict[str, Any]) -> dict[str, Any]:
    """Atualiza perfil de edição."""
    return _proteger(video_factory.atualizar_taste, payload)


@router.post("/jobs")
def criar_job(payload: JobCreate) -> dict[str, Any]:
    """Cria roteiro e abre portão de revisão."""
    return _proteger(
        video_factory.criar_job,
        payload.tema,
        payload.formato,
        payload.usar_llm,
        payload.com_voz,
        payload.com_musica,
        payload.estilo_faceless,
        payload.roteiro_detalhado,
    )


@router.get("/jobs")
def listar_jobs(limite: int = 20) -> list[dict[str, Any]]:
    """Lista produções recentes."""
    return video_factory.listar_jobs(limite)


@router.get("/jobs/{job_id}")
def obter_job(job_id: str) -> dict[str, Any]:
    """Retorna estado completo de uma produção."""
    jobs = {j["job_id"]: j for j in video_factory.listar_jobs(500)}
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail=f"Trabalho inexistente: {job_id}")
    return jobs[job_id]


def _aplicar_opcoes_visuais(payload: RenderRequest) -> None:
    """Aplica modo/estilo visual solicitados ao perfil persistido."""
    ajuste = {}
    if payload.modo_visual:
        ajuste["modo_visual"] = payload.modo_visual
    if payload.estilo_visual:
        ajuste["estilo_visual"] = payload.estilo_visual
    if ajuste:
        video_factory.atualizar_taste(ajuste)


@router.post("/jobs/{job_id}/render")
def renderizar(job_id: str, payload: RenderRequest) -> dict[str, Any]:
    """Aprova e renderiza MP4, legendas, cortes e pacote."""
    _aplicar_opcoes_visuais(payload)
    return _proteger(
        video_factory.aprovar_e_renderizar,
        job_id,
        payload.roteiro_override,
        payload.com_voz,
        payload.com_musica,
    )


@router.post("/jobs/{job_id}/render-async")
def renderizar_async(job_id: str, payload: RenderRequest) -> dict[str, Any]:
    """Inicia renderização longa (Wan 2.1 / ComfyUI) sem bloquear o HTTP."""
    _aplicar_opcoes_visuais(payload)
    return _proteger(
        video_factory.renderizar_async,
        job_id,
        payload.roteiro_override,
        payload.com_voz,
        payload.com_musica,
    )


@router.get("/tasks/{job_id}")
def estado_tarefa(job_id: str) -> dict[str, Any]:
    """Consulta progresso e resultado de renderização assíncrona."""
    return video_factory.estado_tarefa(job_id)


@router.post("/jobs/{job_id}/repair")
def reparar(job_id: str, payload: RepairRequest) -> dict[str, Any]:
    """Repara uma cena específica."""
    return _proteger(
        video_factory.reparar_cena,
        job_id, payload.indice, payload.nova_narracao, payload.novo_titulo, payload.nova_visual,
    )


@router.post("/jobs/{job_id}/variants")
def variantes(job_id: str, payload: VariantsRequest) -> dict[str, Any]:
    """Gera variantes word-anchored."""
    return _proteger(video_factory.gerar_variantes, job_id, payload.total)


@router.post("/jobs/{job_id}/export")
def exportar(job_id: str) -> dict[str, Any]:
    """Gera ZIP de revisão."""
    return _proteger(video_factory.exportar_pacote, job_id)


@router.get("/jobs/{job_id}/media")
def obter_media(job_id: str) -> FileResponse:
    """Serve o MP4 renderizado para reprodução no painel."""
    if "/" in job_id or "\\" in job_id or ".." in job_id:
        raise HTTPException(status_code=400, detail="job_id inválido")
    pasta = OUTPUT_DIR / job_id
    candidatos = [pasta / "com-trilha.mp4", pasta / f"{job_id}.mp4", pasta / "bruto.mp4"]
    for caminho in candidatos:
        if caminho.exists():
            return FileResponse(str(caminho), media_type="video/mp4", filename=f"{job_id}.mp4")
    raise HTTPException(status_code=404, detail="Vídeo renderizado não encontrado")


@router.post("/importar-roteiro")
def importar_roteiro(payload: dict[str, Any]) -> dict[str, Any]:
    """Converte roteiro detalhado HOOK/ATO em cenas revisáveis com direção visual."""
    from core.video_factory.lingua import importar_roteiro_detalhado

    try:
        roteiro = importar_roteiro_detalhado(
            str(payload.get("texto", "")), str(payload.get("tema", ""))
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return roteiro.to_dict()


@router.post("/analyze")
def analisar(payload: AnalyzeRequest) -> dict[str, Any]:
    """Pontua momento viral e calcula cortes."""
    return video_factory.analisar_momentos(payload.texto, payload.energia, payload.pausas)


@router.post("/faceless")
def faceless(payload: FacelessRequest) -> dict[str, Any]:
    """Cria produção faceless em um dos 7 formatos."""
    criado = _proteger(
        video_factory.criar_job,
        payload.tema,
        "9:16",
        False,
        payload.com_voz,
        payload.com_musica,
        payload.formato,
    )
    if payload.renderizar:
        criado["render"] = _proteger(
            video_factory.aprovar_e_renderizar,
            criado["job_id"],
            None,
            payload.com_voz,
            payload.com_musica,
        )
    return criado
