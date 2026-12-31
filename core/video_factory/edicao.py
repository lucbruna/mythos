"""Corte por palavra, legendas destacadas e posicionamento de B-roll."""

from __future__ import annotations

import html
import logging
import re
from pathlib import Path
from typing import Any

from core.video_factory.lingua import PALAVRAS_DINHEIRO, PALAVRAS_DOR, normalizar
from core.video_factory.models import Scene, TasteProfile, Word

logger = logging.getLogger(__name__)

KIT_DIR = Path(__file__).resolve().parents[2] / "clones" / "volktra-editor" / "premium"

FILLERS = frozenset(
    "um uh eh ah like tipo sabe né nao não sei sei la lá enfim quer dizer ou seja "
    "basicamente literalmente honestly basically actually so yeah right".split()
)


def timeline_palavras(cenas: list[Scene], velocidade: float = 2.6) -> list[Word]:
    """Constrói timeline de palavras ancorada por cena, sem depender de API paga."""
    palavras: list[Word] = []
    cursor = 0.0
    for cena in cenas:
        tokens = cena.narracao.split()
        for token in tokens:
            duracao = max(0.18, len(token) / max(1.0, velocidade * 4.0))
            palavras.append(Word(texto=token, inicio=round(cursor, 3), fim=round(cursor + duracao, 3)))
            cursor += duracao + 0.04
        cursor += 0.18
    return palavras


def plano_cortes(
    palavras: list[Word],
    taste: TasteProfile,
    silencios: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Planeja remoção de filling e silêncios, sempre snapped a bordas de palavra."""
    removidos: list[int] = []
    for idx, palavra in enumerate(palavras):
        if normalizar(palavra.texto).strip(".,!?;:") in FILLERS:
            removidos.append(idx)
    for silencio in silencios or []:
        duracao = float(silencio.get("duracao", 0.0))
        if duracao < taste.silencio_max_s:
            continue
        inicio, fim = float(silencio.get("inicio", 0.0)), float(silencio.get("fim", 0.0))
        for idx, palavra in enumerate(palavras):
            if palavra.fim <= inicio or palavra.inicio >= fim:
                continue
            if (palavra.inicio - inicio) / max(duracao, 0.01) < 0.28:
                removidos.append(idx)
    removidos_unicos = sorted(set(removidos))
    mantidos = [p.to_dict() for i, p in enumerate(palavras) if i not in set(removidos_unicos)]
    economia = sum(p.fim - p.inicio for i, p in enumerate(palavras) if i in set(removidos_unicos))
    return {
        "removidos_indices": removidos_unicos,
        "palavras_mantidas": mantidos,
        "palavras_removidas": len(removidos_unicos),
        "segundos_economizados": round(economia, 2),
        "texto_final": " ".join(p["texto"] for p in mantidos),
        "agressividade": taste.agressividade_corte,
    }


def _cor_destaque(palavra: str, destacar: bool) -> str | None:
    """Retorna cor ASS para palavras de dor (laranja) ou dinheiro (verde)."""
    if not destacar:
        return None
    limpa = normalizar(palavra).strip(".,!?;:")
    if limpa in PALAVRAS_DOR:
        return "&H0055B4FF"   # laranja em BGR
    if limpa in PALAVRAS_DINHEIRO:
        return "&H0000D46A"   # verde em BGR
    return None


def _quebrar_linhas(texto: str, palavras_por_linha: int, caixa: str) -> list[str]:
    """Agrupa palavras em linhas curtas, sem estourar a largura vertical."""
    tokens = texto.split()
    if caixa == "upper":
        tokens = [t.upper() for t in tokens]
    return [" ".join(tokens[i:i + palavras_por_linha]) for i in range(0, len(tokens), palavras_por_linha)]


def gerar_ass(
    palavras: list[Word],
    taste: TasteProfile,
    largura: int = 1080,
    altura: int = 1920,
) -> str:
    """Gera legendas ASS com destaque de palavras de dor e dinheiro."""
    margem = int(altura * (0.72 if taste.legendas_posicao == "lower" else 0.42))
    estilo = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {largura}\nPlayResY: {altura}\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, "
        "BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV\n"
        "Style: Mythos,Impact,72,&H00FFFFFF,&H00000000,&H80000000,-1,1,4,2,2,40,40,0\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    eventos: list[str] = []
    grupos = max(1, taste.palavras_por_linha)
    for idx in range(0, len(palavras), grupos):
        bloco = palavras[idx:idx + grupos]
        ini, fim = bloco[0].inicio, bloco[-1].fim
        if fim <= ini:
            fim = ini + 0.4
        partes: list[str] = []
        for p in bloco:
            txt = p.texto.upper() if taste.legendas_caixa == "upper" else p.texto
            txt = html.escape(txt).replace("{", r"\{").replace("}", r"\}")
            cor = _cor_destaque(p.texto, taste.destacar_dor_dinheiro)
            partes.append(f"{{\\c{cor}}}{txt}" if cor else txt)
        linha = " ".join(partes).replace("\n", " ")
        eventos.append(
            f"Dialogue: 0,{_ts(ini)},{_ts(fim)},Mythos,,0,0,{margem},," + linha + "\n"
        )
    return estilo + "".join(eventos)


def _ts(segundos: float) -> str:
    """Formata timestamp ASS H:MM:SS.cc."""
    total = max(0.0, float(segundos))
    h, resto = divmod(total, 3600)
    m, s = divmod(resto, 60)
    return f"{int(h)}:{int(m):02d}:{int(s):02d}.{int((s % 1) * 100):02d}"


def gerar_srt_vtt(palavras: list[Word], taste: TasteProfile) -> tuple[str, str]:
    """Gera SRT e WebVTT a partir da timeline de palavras."""
    srt: list[str] = []
    vtt: list[str] = ["WEBVTT", ""]
    grupos = max(1, taste.palavras_por_linha)
    for n, idx in enumerate(range(0, len(palavras), grupos), start=1):
        bloco = palavras[idx:idx + grupos]
        ini, fim = bloco[0].inicio, bloco[-1].fim
        linhas = _quebrar_linhas(" ".join(p.texto for p in bloco), grupos, taste.legendas_caixa)
        texto = "\n".join(linhas)
        srt.append(f"{n}\n{_ts(ini).replace('.', ',')} --> {_ts(fim).replace('.', ',')}\n{texto}\n")
        vtt.append(f"{_ts(ini)} --> {_ts(fim)}\n{texto}\n")
    return "\n".join(srt), "\n".join(vtt)


def gerar_legendas(cenas: list[Scene], taste: TasteProfile) -> dict[str, Any]:
    """Produz ASS, SRT, VTT e plano de posicionamento das legendas."""
    palavras = timeline_palavras(cenas)
    ass = gerar_ass(palavras, taste)
    srt, vtt = gerar_srt_vtt(palavras, taste)
    return {
        "ass": ass,
        "srt": srt,
        "vtt": vtt,
        "palavras": [p.to_dict() for p in palavras],
        "posicao": taste.legendas_posicao,
        "palavras_por_linha": taste.palavras_por_linha,
        "destaque": taste.destacar_dor_dinheiro,
    }


def plano_broll(cenas: list[Scene], taste: TasteProfile) -> list[dict[str, Any]]:
    """Mapeia cada cena a um recurso visual local ancorado na palavra falada."""
    pasta = KIT_DIR / "publico"
    recursos = sorted(p.name for p in pasta.rglob("*.mp3")) if pasta.exists() else []
    palavras = timeline_palavras(cenas)
    plano: list[dict[str, Any]] = []
    for cena in cenas:
        ini = palavras[cena.inicio_palavra].inicio if cena.inicio_palavra < len(palavras) else 0.0
        fim = palavras[min(cena.fim_palavra, len(palavras) - 1)].fim if palavras else 0.0
        plano.append({
            "cena": cena.indice,
            "titulo": cena.titulo,
            "keyword": cena.keyword,
            "visual_sugerido": cena.visual,
            "ancora_palavra": cena.inicio_palavra,
            "inicio_s": round(ini, 2),
            "fim_s": round(fim, 2),
            "trilha_index": (cena.indice * 7 + len(cena.keyword)) % max(1, len(recursos)),
            "densidade": taste.densidade_broll,
        })
    return plano
