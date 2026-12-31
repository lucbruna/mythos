"""Modelos de dados da Fábrica Viral MYTHOS."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


class VideoFactoryError(Exception):
    """Erro de domínio da Fábrica Viral."""


@dataclass
class TasteProfile:
    """Preferências de edição persistentes, no espírito de um taste.yaml."""

    idioma: str = "pt-BR"
    formato: str = "9:16"
    duracao_alvo_s: int = 30
    palavras_por_linha: int = 3
    legendas_caixa: str = "upper"
    legendas_posicao: str = "lower"
    destacar_dor_dinheiro: bool = True
    agressividade_corte: str = "medium"
    silencio_max_s: float = 1.2
    grade_cor: str = "auto"
    densidade_broll: str = "medium"
    quantidade_shorts: int = 3
    gancho_min_score: int = 55
    musica_volume: float = 0.18
    voz: str = "pt-BR-AntonioNeural"
    estilo: str = "mythos-financeiro"
    paleta: str = "mythos-neon"
    estilo_visual: str = "cinematic"
    usar_comfyui: bool = True
    modo_visual: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        """Serializa o perfil."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TasteProfile":
        """Cria perfil a partir de dicionário, ignorando chaves desconhecidas."""
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class Word:
    """Palavra ancorada a um intervalo temporal."""

    texto: str
    inicio: float
    fim: float
    falante: str = "narrador"

    def to_dict(self) -> dict[str, Any]:
        """Serializa a palavra."""
        return asdict(self)


@dataclass
class Scene:
    """Cena/beat do roteiro ancorada por palavras, não por segundos fixos."""

    indice: int
    titulo: str
    narracao: str
    visual: str
    keyword: str
    gancho: str = ""
    inicio_palavra: int = 0
    fim_palavra: int = 0
    reparo: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serializa a cena."""
        return asdict(self)


@dataclass
class Script:
    """Roteiro completo com metadados de produção."""

    tema: str
    titulo: str
    gancho: str
    cta: str
    cenas: list[Scene]
    palavras_chave: list[str]
    origem: str = "local"
    custo: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serializa o roteiro."""
        data = asdict(self)
        data["cenas"] = [c.to_dict() for c in self.cenas]
        return data


@dataclass
class JobRecord:
    """Estado retomável de uma produção."""

    job_id: str
    tema: str
    formato: str
    estado: str = "criado"
    etapa: str = "roteiro"
    criado_em: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    atualizado_em: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    roteiro: dict[str, Any] | None = None
    legendas: dict[str, Any] | None = None
    cortes: dict[str, Any] | None = None
    variantes: list[dict[str, Any]] = field(default_factory=list)
    arquivos: dict[str, str] = field(default_factory=dict)
    erros: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serializa o trabalho."""
        return asdict(self)
