"""Geração de roteiro, pontuação de ganchos e pacotes de publicação."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from core.video_factory.models import Scene, Script, TasteProfile

logger = logging.getLogger(__name__)

KIT_DIR = Path(__file__).resolve().parents[2] / "clones" / "volktra-editor" / "premium"

PADROES_GANCHO: dict[str, tuple[float, tuple[str, ...]]] = {
    "curiosidade": (16.0, ("ninguém", "segredo", "você não sabe", "descobri", "por que", "o que acontece")),
    "erro": (18.0, ("erro", "pare de", "não faça", "errado", "evite", "armadilha")),
    "numero": (15.0, ("90%", "3 ", "5 ", "10 ", "%", "reais", "segundos", "minutos")),
    "contraste": (14.0, ("mas ", "porém", "enquanto", "ao invés", "versus", "vs ", "não é")),
    "urgencia": (14.0, ("hoje", "agora", "antes", "última chance", "em 2026", "imediato")),
    "identidade": (14.0, ("se você", "quem", "pessoas como", "empreendedores", "criadores")),
    "pergunta": (12.0, ("?", "como ", "quanto ", "qual ", "será que")),
    "promessa": (15.0, ("vai mudar", "resultado", "ganhe", "aprenda", "domine", "em 30 dias")),
}

PALAVRAS_DOR = frozenset(
    "perda perder erro risco medo dívida falha problema frustrado cansado caro "
    "prejuízo enganação armadilha perigoso urgente");
PALAVRAS_DINHEIRO = frozenset(
    "dinheiro renda lucro investimento economizar milhão reais grátis lucro "
    "receita vendas crescimento valor retorno ROI");

FORMATOS_FACELESS = (
    "story", "top-n", "rapid-facts", "quiz", "would-you-rather", "text-story", "quote"
)


def _carregar_banco() -> dict[str, Any]:
    """Lê o banco original de ganchos e chamadas do Kit Mythos."""
    caminho = KIT_DIR / "ganchos.json"
    if not caminho.exists():
        return {"ganchos": [], "chamadas": []}
    try:
        return json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Falha ao ler banco de ganchos: %s", exc)
        return {"ganchos": [], "chamadas": []}


def normalizar(texto: str) -> str:
    """Normaliza acentos e caixa para comparações léxicas."""
    import unicodedata

    sem_acento = "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )
    return re.sub(r"\s+", " ", sem_acento).strip()


def pontuar_gancho(texto: str) -> dict[str, Any]:
    """Avalia um gancho pela rúbrica de 8 padrões virais."""
    alvo = normalizar(texto)
    padroes: list[str] = []
    pontos = 0.0
    for nome, (peso, sinais) in PADROES_GANCHO.items():
        if any(sinal in alvo for sinal in sinais):
            padroes.append(nome)
            pontos += peso
    if len(padroes) >= 3:
        pontos += 12.0
    elif len(padroes) >= 2:
        pontos += 8.0
    if len(alvo.split()) <= 12:
        pontos += 6.0
    if 0 < len(alvo) <= 90:
        pontos += 4.0
    for sinal in PALAVRAS_DOR | PALAVRAS_DINHEIRO:
        if normalizar(sinal) in alvo:
            pontos += 2.0
            break
    score = min(100, round(pontos))
    return {"score": score, "padroes": padroes, "texto": texto}


def extrair_palavras_chave(texto: str, limite: int = 8) -> list[str]:
    """Extrai termos de busca de material a partir do tema e do roteiro."""
    stopwords = {
        "de", "do", "da", "dos", "das", "em", "no", "na", "com", "para", "por", "um",
        "uma", "que", "como", "mais", "seu", "sua", "this", "the", "and", "you", "why",
    }
    termos = [
        t for t in re.findall(r"[a-zA-ZÀ-ÿ0-9]{4,}", normalizar(texto))
        if t not in stopwords
    ]
    vistos: list[str] = []
    for termo in termos:
        if termo not in vistos:
            vistos.append(termo)
    return vistos[:limite]


def _escolher_gancho(tema: str, banco: dict[str, Any]) -> str:
    """Seleciona o gancho de maior pontuação entre os originais do Kit Mythos."""
    candidatos = [item["texto"] for item in banco.get("ganchos", []) if isinstance(item, dict)]
    candidatos.append(f"Ninguém te contou isso sobre {tema}")
    candidatos.append(f"O erro que 90% das pessoas cometem com {tema}")
    avaliados = [pontuar_gancho(c) for c in candidatos]
    return max(avaliados, key=lambda item: item["score"])["texto"]


def _escolher_cta(banco: dict[str, Any]) -> str:
    """Seleciona uma chamada final do Kit Mythos."""
    chamadas = [item["texto"] for item in banco.get("chamadas", []) if isinstance(item, dict)]
    return chamadas[0] if chamadas else "Comenta e segue para mais conteúdo original."


def _cenas_deterministicas(tema: str, gancho: str, cta: str, total: int = 5) -> list[Scene]:
    """Monta cenas equilibradas quando nenhum LLM está disponível."""
    titulos = ("GANCHO", "CONTEXTO", "PROVA", "REVELAÇÃO", "AÇÃO")
    narracoes = (
        gancho,
        f"Entenda o que realmente acontece quando você aplica {tema} no dia a dia.",
        f"Os dados e os detalhes de {tema} mostram um padrão que quase ninguém percebe.",
        f"A diferença prática está em três decisões simples sobre {tema}.",
        cta,
    )
    visuais = (
        f"Close impactante: {tema}",
        f"Panorama visual de {tema}",
        f"Gráfico animado sobre {tema}",
        f"Comparação lado a lado",
        "Tela final com chamada para ação",
    )
    return [
        Scene(
            indice=i,
            titulo=titulos[i % len(titulos)],
            narracao=narracoes[i % len(narracoes)],
            visual=visuais[i % len(visuais)],
            keyword=extrair_palavras_chave(tema, 2)[0] if extrair_palavras_chave(tema, 2) else tema,
            gancho=gancho if i == 0 else "",
        )
        for i in range(total)
    ]


def gerar_roteiro(
    tema: str,
    taste: TasteProfile,
    llm: Any = None,
    total_cenas: int = 5,
) -> Script:
    """Gera roteiro estruturado, usando LLM opcional ou fallback determinístico."""
    banco = _carregar_banco()
    gancho = _escolher_gancho(tema, banco)
    cta = _escolher_cta(banco)
    cenas = _cenas_deterministicas(tema, gancho, cta, total_cenas)
    origem = "local"
    custo = 0.0
    if llm is not None:
        try:
            cenas, gancho, cta = _roteiro_por_llm(tema, llm, total_cenas)
            origem = "llm"
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            logger.warning("LLM indisponível para roteiro, usando fallback local: %s", exc)
    palavras = extrair_palavras_chave(f"{tema} {gancho} {cta}")
    return Script(
        tema=tema,
        titulo=f"{tema}: o que ninguém te contou",
        gancho=gancho,
        cta=cta,
        cenas=cenas,
        palavras_chave=palavras,
        origem=origem,
        custo=custo,
    )


def _roteiro_por_llm(tema: str, llm: Any, total_cenas: int) -> tuple[list[Scene], str, str]:
    """Solicita JSON de roteiro ao callable de LLM e valida o formato."""
    prompt = (
        f"Crie um roteiro viral em pt-BR sobre '{tema}' com {total_cenas} cenas. "
        "Responda APENAS JSON valido com chaves: titulo, gancho, cta, cenas "
        "(lista de objetos com titulo, narracao, visual, keyword)."
    )
    resposta = llm(prompt)
    texto = resposta.get("resposta", resposta) if isinstance(resposta, dict) else str(resposta)
    inicio = texto.find("{")
    fim = texto.rfind("}")
    if inicio < 0 or fim <= inicio:
        raise ValueError("resposta sem JSON")
    dados = json.loads(texto[inicio:fim + 1])
    cenas_brutas = dados.get("cenas", [])
    if not isinstance(cenas_brutas, list) or not cenas_brutas:
        raise ValueError("cenas ausentes")
    cenas = [
        Scene(
            indice=i,
            titulo=str(item.get("titulo", f"Cena {i + 1}")),
            narracao=str(item.get("narracao", "")),
            visual=str(item.get("visual", "")),
            keyword=str(item.get("keyword", tema)),
            gancho=str(dados.get("gancho", "")) if i == 0 else "",
        )
        for i, item in enumerate(cenas_brutas[:total_cenas])
    ]
    return cenas, str(dados.get("gancho", "")), str(dados.get("cta", ""))


def pontuar_momento(texto: str, energia: float = 0.5, pausas: int = 0) -> dict[str, Any]:
    """Pontua um momento completo (gancho + resposta) para seleção de Shorts."""
    gancho = pontuar_gancho(texto[:120])
    palavras = len(texto.split())
    integralidade = 20.0 if ("?" in texto or "." in texto) and palavras >= 25 else 5.0
    entrega = min(20.0, energia * 15.0 + pausas * 2.5)
    score = min(100, round(gancho["score"] * 0.6 + integralidade + entrega))
    return {"score": score, "padroes": gancho["padroes"], "palavras": palavras}


def gerar_postpack(tema: str, gancho: str, cta: str, palavras_chave: list[str]) -> dict[str, Any]:
    """Monta legendas, ganchos, hashtags e metadados SEO por plataforma."""
    tags = ["#" + re.sub(r"[^a-zA-Z0-9]", "", p).title() for p in palavras_chave[:5]]
    hashtags = " ".join(tags) if tags else "#MythosAI #Viral"
    base = f"{gancho}\n\n{cta}\n\n{hashtags}"
    plataformas = {
        "tiktok": base,
        "reels": base,
        "youtube_shorts": f"{gancho}\n\n{cta}\n\n{hashtags}\n\n#Shorts",
        "x": f"{gancho} {cta} {hashtags}",
        "linkedin": f"{tema}\n\n{gancho}\n\n{cta}\n\n{hashtags}",
    }
    titulo = f"{tema} | {gancho[:60]}"
    descricao = f"{gancho}\n\n{cta}\n\n{hashtags}"
    capitulos = ["00:00 Gancho", "00:04 Contexto", "00:12 Prova", "00:20 Revelação", "00:26 Ação"]
    return {
        "plataformas": plataformas,
        "seo": {
            "titulo": titulo[:100],
            "descricao": descricao,
            "tags": palavras_chave[:10],
            "capitulos": capitulos,
        },
        "hashtags": tags,
    }


def gerar_variantes(roteiro: Script, taste: TasteProfile, total: int = 3) -> list[dict[str, Any]]:
    """Cria variantes word-anchored trocando gancho, CTA e estilo visual."""
    banco = _carregar_banco()
    ganchos = [item["texto"] for item in banco.get("ganchos", []) if isinstance(item, dict)]
    ganchos = sorted(ganchos, key=lambda g: pontuar_gancho(g)["score"], reverse=True)
    variantes: list[dict[str, Any]] = []
    for idx in range(max(1, min(total, 8))):
        gancho = ganchos[idx] if idx < len(ganchos) else f"O que ninguém te contou sobre {roteiro.tema}"
        copia = roteiro.to_dict()
        copia["gancho"] = gancho
        if copia["cenas"]:
            copia["cenas"][0]["narracao"] = gancho
            copia["cenas"][0]["gancho"] = gancho
        variantes.append({
            "id": f"var-{idx + 1:02d}",
            "gancho": gancho,
            "score": pontuar_gancho(gancho)["score"],
            "estilo": taste.estilo,
            "roteiro": copia,
        })
    return variantes


_SECAO_RE = re.compile(
    r"^\s*(HOOK|ATO\s*\d+|CAP[ÍI]TULO\s*\d*|INTRO|OUTRO|CONCLUS[ÃA]O|EP[ÍI]LOGO)\b(.*)$",
    re.IGNORECASE,
)
_CENA_RE = re.compile(
    r'^\s*(\d{1,3})\s*[\.\)]?\s*Narra[çc][ãa]o\s*:\s*(?:"(.+?)"|(.+?))\s*(?:\|\s*(.+))?\s*$',
    re.IGNORECASE,
)


def importar_roteiro_detalhado(texto: str, tema: str = "") -> Script:
    """Importa roteiro detalhado no formato HOOK/ATO com Narração + direção visual.

    Exemplo de linha aceita:
        01 Narração: "Os persas criaram o maior império..." | Persian empire map India Egypt, whip pan zoom

    A direção após `|` vira `Scene.visual` e alimenta diretamente os prompts do
    ComfyUI e do Wan 2.1 (câmera, enquadramento, sujeito e movimento).
    """
    if not texto.strip():
        raise ValueError("Roteiro vazio")
    secao = ""
    secao_titulo = ""
    cenas: list[Scene] = []
    for linha in texto.splitlines():
        sec = _SECAO_RE.match(linha)
        if sec:
            secao = re.sub(r"\s+", " ", sec.group(0)).strip()
            secao_titulo = sec.group(2).strip(" []-–")
            continue
        m = _CENA_RE.match(linha)
        if not m:
            continue
        numero = int(m.group(1))
        fala = (m.group(2) or m.group(3) or "").strip()
        direcao = (m.group(4) or "").strip()
        if not fala:
            continue
        titulo = secao if secao else f"CENA {numero:02d}"
        cenas.append(Scene(
            indice=len(cenas),
            titulo=titulo[:80],
            narracao=fala,
            visual=direcao or f"cinematic depiction of {fala[:90]}",
            keyword=extrair_palavras_chave(fala, 2)[0] if extrair_palavras_chave(fala, 2) else tema or "cena",
            gancho=fala if not cenas else "",
            inicio_palavra=0,
            fim_palavra=len(fala.split()),
        ))
    if not cenas:
        raise ValueError(
            "Nenhuma cena encontrada. Use linhas no formato: "
            '01 Narração: "texto" | direção visual e câmera'
        )
    titulo_geral = secao_titulo or tema or cenas[0].narracao[:70]
    return Script(
        tema=tema.strip() or titulo_geral,
        titulo=titulo_geral,
        gancho=cenas[0].narracao,
        cta=cenas[-1].narracao,
        cenas=cenas,
        palavras_chave=extrair_palavras_chave(" ".join(c.narracao for c in cenas), 8),
        origem="roteiro_detalhado",
        custo=0.0,
    )
