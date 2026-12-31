"""Renderização local de storyboard e vídeos faceless com PIL, Edge TTS e ffmpeg."""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont

from core.video_factory.lingua import FORMATOS_FACELESS, extrair_palavras_chave, pontuar_gancho
from core.video_factory.models import Scene, Script, TasteProfile, VideoFactoryError
from core.video_factory.providers import (
    detectar_providers,
    gerar_clipe_wangp,
    gerar_imagem_comfyui,
    prompt_animacao_cena,
    prompt_cinematografico,
)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
KIT_DIR = ROOT / "clones" / "volktra-editor" / "premium"
OUTPUT_DIR = ROOT / "data" / "video_factory"

RESOLUCOES: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}

PALETAS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    "mythos-neon": ((10, 12, 30), (55, 18, 92), (0, 232, 198)),
    "mythos-financeiro": ((7, 22, 34), (12, 74, 92), (34, 211, 153)),
    "mythos-fogo": ((34, 9, 14), (112, 28, 24), (255, 138, 61)),
    "mythos-oceano": ((6, 20, 42), (16, 68, 128), (86, 200, 255)),
    "mythos-ouro": ((24, 18, 6), (92, 62, 12), (245, 197, 66)),
}


def caminho_saida(job_id: str) -> Path:
    """Cria e retorna a pasta de artefatos do trabalho."""
    pasta = OUTPUT_DIR / job_id
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def _fonte(nome: str, tamanho: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Carrega fonte original do Kit Mythos com fallback do sistema."""
    candidatos = [
        KIT_DIR / "fontes" / f"{nome}.ttf",
        KIT_DIR / "fontes" / "anton-regular.ttf",
        Path("C:/Windows/Fonts/arialbd.ttf"),
    ]
    for caminho in candidatos:
        if caminho.exists():
            try:
                return ImageFont.truetype(str(caminho), tamanho)
            except OSError:
                logger.warning("Fonte inválida, usando fallback: %s", caminho)
    return ImageFont.load_default()


def _gradiente(tamanho: tuple[int, int], c1: tuple[int, int, int], c2: tuple[int, int, int]) -> Image.Image:
    """Desenha gradiente vertical suave."""
    w, h = tamanho
    imagem = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(imagem)
    for y in range(h):
        fator = y / max(1, h - 1)
        cor = tuple(int(c1[i] + (c2[i] - c1[i]) * fator) for i in range(3))
        draw.line([(0, y), (w, y)], fill=cor)
    return imagem


def _quebrar_texto(draw: ImageDraw.ImageDraw, texto: str, fonte: Any, largura: int) -> list[str]:
    """Quebra texto em linhas que caibam na largura."""
    linhas: list[str] = []
    atual = ""
    for palavra in texto.split():
        tentativa = f"{atual} {palavra}".strip()
        if draw.textbbox((0, 0), tentativa, font=fonte)[2] <= largura:
            atual = tentativa
        else:
            if atual:
                linhas.append(atual)
            atual = palavra
    if atual:
        linhas.append(atual)
    return linhas


def renderizar_slide(
    cena: Scene,
    indice: int,
    total: int,
    taste: TasteProfile,
    caminho: Path,
) -> Path:
    """Renderiza um slide vertical/horizontal com tipografia do Kit Mythos."""
    w, h = RESOLUCOES.get(taste.formato, (1080, 1920))
    c1, c2, acento = PALETAS.get(taste.paleta, PALETAS["mythos-neon"])
    imagem = _gradiente((w, h), c1, c2)
    draw = ImageDraw.Draw(imagem)
    escala = min(w, h)
    fonte_titulo = _fonte("anton-regular.ttf", int(escala * 0.072))
    fonte_corpo = _fonte("montserrat-900.ttf", int(escala * 0.042))
    fonte_badge = _fonte("bebas-neue-regular.ttf", int(escala * 0.034))
    margem = int(w * 0.08)

    draw.rectangle([(0, 0), (w, int(h * 0.012))], fill=acento)
    draw.rounded_rectangle(
        [(margem, int(h * 0.09)), (margem + int(w * 0.34), int(h * 0.135))],
        radius=18, fill=acento,
    )
    draw.text(
        (margem + 22, int(h * 0.096)),
        f"CENA {indice + 1:02d}/{total:02d}",
        font=fonte_badge, fill=(8, 10, 22),
    )
    y = int(h * 0.19)
    for linha in _quebrar_texto(draw, cena.titulo.upper(), fonte_titulo, w - 2 * margem)[:3]:
        draw.text((margem, y), linha, font=fonte_titulo, fill=(255, 255, 255))
        y += int(escala * 0.082)
    y += int(escala * 0.04)
    for linha in _quebrar_texto(draw, cena.narracao, fonte_corpo, w - 2 * margem)[:7]:
        draw.text((margem, y), linha, font=fonte_corpo, fill=(228, 234, 245))
        y += int(escala * 0.056)
    draw.text(
        (margem, int(h * 0.88)),
        "MYTHOS AI  •  KIT MYTHOS",
        font=fonte_badge, fill=acento,
    )
    progresso = (indice + 1) / max(1, total)
    draw.rectangle([(0, h - 12), (int(w * progresso), h)], fill=acento)
    imagem.save(caminho, "PNG")
    return caminho


async def _edge_tts(texto: str, voz: str, caminho: Path) -> bool:
    """Sintetiza narração gratuita via Edge TTS."""
    import edge_tts
    from edge_tts.exceptions import EdgeTTSException

    try:
        communicate = edge_tts.Communicate(texto, voz)
        await communicate.save(str(caminho))
    except (OSError, RuntimeError, ValueError, EdgeTTSException) as exc:
        logger.warning("Edge TTS falhou: %s", exc)
        return False
    return caminho.exists() and caminho.stat().st_size > 0


def sintetizar_voz(texto: str, voz: str, caminho: Path) -> bool:
    """Wrapper síncrono do Edge TTS com fallback silencioso."""
    if not texto.strip():
        return False
    try:
        return asyncio.run(_edge_tts(texto, voz, caminho))
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("Edge TTS indisponível: %s", exc)
        return False


def _duracao_estimada(texto: str) -> float:
    """Estima duração da fala em segundos quando não há áudio sintetizado."""
    return max(2.5, round(len(texto.split()) / 2.5, 2))


def _duracao_arquivo(caminho: Path) -> float:
    """Obtém duração de um áudio via ffprobe."""
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(caminho)],
            capture_output=True, text=True, timeout=20, check=True,
        )
        return max(0.5, float(proc.stdout.strip()))
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        logger.warning("ffprobe falhou para %s: %s", caminho.name, exc)
        return 0.0


def _ffmpeg_clipe(
    slide: Path,
    audio: Path | None,
    duracao: float,
    destino: Path,
    formato: str = "9:16",
    cena_indice: int = 0,
    legenda_ass: Path | None = None,
) -> None:
    """Codifica um clipe de vídeo com motion (Ken Burns), áudio e legenda opcional."""
    w, h = RESOLUCOES.get(formato, (1080, 1920))
    fps = 24
    frames = max(24, int(duracao * fps))
    # Alterna movimentos para cada cena: zoom-in, zoom-out, pan suave.
    movimentos = [
        f"z='min(zoom+0.0010,1.10)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",
        f"z='if(eq(on,1),1.10,max(1.0,zoom-0.0010))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",
        f"z='1.06':x='(iw-iw/zoom)*on/{frames}':y='ih/2-(ih/zoom/2)'",
        f"z='1.06':x='(iw-iw/zoom)*(1-on/{frames})':y='ih/2-(ih/zoom/2)'",
    ]
    zp = movimentos[cena_indice % len(movimentos)]
    filtros = [
        f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
        f"zoompan={zp}:d={frames}:s={w}x{h}:fps={fps}",
        "format=yuv420p",
    ]
    vf = ",".join(filtros)
    if legenda_ass and legenda_ass.exists():
        ass_path = str(legenda_ass).replace("\\", "/").replace(":", "\\:")
        vf = vf + f",ass='{ass_path}'"

    comando = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-loop", "1", "-framerate", str(fps), "-i", str(slide),
    ]
    if audio is not None:
        comando += ["-i", str(audio)]
    comando += [
        "-vf", vf,
        "-t", f"{duracao:.2f}",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-r", str(fps),
    ]
    if audio is not None:
        comando += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
    else:
        comando += ["-an"]
    comando.append(str(destino))
    subprocess.run(comando, check=True, capture_output=True, timeout=300)


def _ffmpeg_video_clipe(
    video_entrada: Path,
    audio: Path | None,
    duracao: float,
    destino: Path,
    formato: str = "9:16",
    legenda_ass: Path | None = None,
) -> None:
    """Adapta um clipe gerado por Wan 2.1 ao formato final com áudio e legenda."""
    w, h = RESOLUCOES.get(formato, (1080, 1920))
    filtros = [
        f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}",
        "fps=24",
        "eq=contrast=1.04:saturation=1.08",
        "format=yuv420p",
    ]
    vf = ",".join(filtros)
    if legenda_ass and legenda_ass.exists():
        ass_path = str(legenda_ass).replace("\\", "/").replace(":", "\\:")
        vf = vf + f",ass='{ass_path}'"
    comando = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-stream_loop", "-1", "-i", str(video_entrada),
    ]
    if audio is not None:
        comando += ["-i", str(audio)]
    comando += [
        "-vf", vf, "-t", f"{duracao:.2f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-r", "24",
    ]
    if audio is not None:
        comando += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
    else:
        comando += ["-an"]
    comando.append(str(destino))
    subprocess.run(comando, check=True, capture_output=True, timeout=300)


def _concatenar(clipes: list[Path], destino: Path) -> None:
    """Concatena clipes com o demuxer concat do ffmpeg."""
    lista = destino.parent / "concat.txt"
    lista.write_text(
        "".join(f"file '{p.as_posix()}'\n" for p in clipes),
        encoding="utf-8",
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", str(lista), "-c", "copy", str(destino)],
        check=True, capture_output=True, timeout=240,
    )


def _trilha_aleatoria(taste: TasteProfile, seed: int) -> Path | None:
    """Seleciona uma prévia original de música do Kit Mythos."""
    pasta = KIT_DIR / "publico" / "musicas"
    if not pasta.exists():
        return None
    musicas = sorted(pasta.glob("*.mp3"))
    return musicas[seed % len(musicas)] if musicas else None


def _mixar_musica(video: Path, trilha: Path, volume: float, destino: Path) -> bool:
    """Mistura trilha original sob a narração."""
    comando = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(trilha),
        "-filter_complex", f"[1:a]volume={max(0.0, min(1.0, volume))}[bg];"
                           "[0:a][bg]amix=inputs=2:duration=first:dropout_transition=2[a]",
        "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-shortest", str(destino),
    ]
    try:
        subprocess.run(comando, check=True, capture_output=True, timeout=180)
        return True
    except (subprocess.SubprocessError, OSError) as exc:
        logger.warning("Falha ao misturar trilha: %s", exc)
        return False


def renderizar_storyboard(
    roteiro: Script,
    taste: TasteProfile,
    job_id: str,
    com_voz: bool = True,
    com_musica: bool = True,
    progresso: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Renderiza MP4 local completo integrando ComfyUI → Wan 2.1 → ffmpeg."""
    if not shutil.which("ffmpeg"):
        raise VideoFactoryError("ffmpeg não encontrado no PATH")
    pasta = caminho_saida(job_id)
    clipes: list[Path] = []
    slides: list[str] = []
    imagens_ia: list[dict[str, Any]] = []
    clipes_wan: list[dict[str, Any]] = []
    prov = detectar_providers()
    modo = getattr(taste, "modo_visual", "auto")
    estilo = getattr(taste, "estilo_visual", "3d_ultra")
    usar_comfy = (
        modo in ("auto", "comfyui", "wan")
        and taste.usar_comfyui
        and prov["comfyui"]["running"]
        and bool(prov["comfyui"]["checkpoints"])
    )
    usar_wan = modo == "wan" and prov["wangp"]["ready"]
    total = len(roteiro.cenas)
    for idx, cena in enumerate(roteiro.cenas):
        etapa = f"Cena {idx + 1}/{total}: preparando visual"
        if progresso:
            progresso(etapa)
        slide = renderizar_slide(cena, idx, total, taste, pasta / f"slide-{idx + 1:02d}.png")
        slides.append(str(slide))
        visual = slide
        if usar_comfy:
            destino_img = pasta / f"ia-{idx + 1:02d}.png"
            prompt = prompt_cinematografico(cena.narracao or cena.visual, roteiro.tema, estilo, cena.visual)
            largura, altura = (512, 896) if taste.formato == "9:16" else (896, 512)
            res = gerar_imagem_comfyui(
                prompt, destino_img, width=largura, height=altura, steps=18, timeout_s=240.0,
            )
            if not res.get("ok"):
                logger.warning("ComfyUI falhou cena %d, tentando resolução reduzida: %s", idx + 1, res.get("erro"))
                res = gerar_imagem_comfyui(
                    prompt, destino_img, width=384, height=672, steps=14, timeout_s=180.0,
                )
            imagens_ia.append(res)
            if res.get("ok") and destino_img.exists():
                visual = destino_img
            elif modo in ("wan", "comfyui"):
                raise VideoFactoryError(
                    f"ComfyUI não gerou a imagem da cena {idx + 1}: {res.get('erro', 'erro desconhecido')}. "
                    "Inicie o ComfyUI em http://127.0.0.1:8188 e tente novamente (sem fallback para slides)."
                )
            else:
                logger.warning("Cena %d usando slide local (ComfyUI indisponível)", idx + 1)
        audio: Path | None = None
        duracao = _duracao_estimada(cena.narracao)
        if com_voz:
            candidato = pasta / f"voz-{idx + 1:02d}.mp3"
            if sintetizar_voz(cena.narracao, taste.voz, candidato):
                audio = candidato
                duracao = _duracao_arquivo(candidato) or duracao
        clipe = pasta / f"clipe-{idx + 1:02d}.mp4"
        video_wan: Path | None = None
        if usar_wan:
            if progresso:
                progresso(f"Cena {idx + 1}/{total}: Wan 2.1 animando (pode levar minutos)")
            destino_wan = pasta / f"wan-{idx + 1:02d}.mp4"
            motion_prompt = prompt_animacao_cena(cena.narracao or cena.visual, roteiro.tema, estilo, cena.visual)
            res_wan = gerar_clipe_wangp(motion_prompt, visual, destino_wan)
            clipes_wan.append(res_wan)
            if res_wan.get("ok") and destino_wan.exists():
                video_wan = destino_wan
            elif modo == "wan":
                raise VideoFactoryError(
                    f"Wan 2.1 não animou a cena {idx + 1}: {res_wan.get('erro', 'erro desconhecido')}. "
                    "Verifique E:\\WanGP-main e tente novamente (sem fallback para slides)."
                )
            else:
                logger.warning("Cena %d usando Ken Burns local (Wan 2.1 indisponível)", idx + 1)
        if video_wan is not None:
            _ffmpeg_video_clipe(video_wan, audio, duracao, clipe, formato=taste.formato)
        else:
            _ffmpeg_clipe(visual, audio, duracao, clipe, formato=taste.formato, cena_indice=idx)
        clipes.append(clipe)
    bruto = pasta / "bruto.mp4"
    _concatenar(clipes, bruto)
    final = pasta / f"{job_id}.mp4"
    shutil.copyfile(bruto, final)
    trilha_usada = ""
    if com_musica and clipes:
        trilha = _trilha_aleatoria(taste, len(roteiro.tema))
        if trilha is not None:
            mixado = pasta / "com-trilha.mp4"
            if _mixar_musica(final, trilha, taste.musica_volume, mixado):
                final = mixado
                trilha_usada = trilha.name
    provider = "slides-locais"
    if usar_wan and any(c.get("ok") for c in clipes_wan):
        provider = "comfyui+wan2.1" if usar_comfy else "wan2.1"
    elif usar_comfy and any(c.get("ok") for c in imagens_ia):
        provider = "comfyui+kenburns"
    return {
        "video": str(final),
        "slides": slides,
        "trilha": trilha_usada,
        "voz": taste.voz if com_voz else "",
        "formato": taste.formato,
        "cenas": total,
        "motion": "wan2.1-img2vid" if provider.endswith("wan2.1") else "kenburns-zoompan",
        "imagens_ia": imagens_ia,
        "clipes_wan": clipes_wan,
        "provider": provider,
        "estilo_visual": estilo,
        "modo_visual": modo,
    }


def roteiro_faceless(tema: str, formato: str, gancho: str, cta: str) -> Script:
    """Gera roteiro para um dos 7 formatos faceless do estúdio."""
    if formato not in FORMATOS_FACELESS:
        raise VideoFactoryError(f"Formato faceless inválido: {formato}")
    chaves = extrair_palavras_chave(tema, 4) or [tema]
    molduras: dict[str, list[str]] = {
        "story": [gancho, f"Tudo começou com {chaves[0]}.", f"O ponto de virada mudou tudo sobre {tema}.", cta],
        "top-n": [gancho, f"3º: {chaves[0]}", f"2º: {chaves[-1]}", f"1º: o que quase ninguém usa", cta],
        "rapid-facts": [gancho, f"Fato 1: {chaves[0]}", f"Fato 2: {chaves[-1]}", "Fato 3: a consequência surpreende", cta],
        "quiz": [gancho, "Adivinhe antes de revelar", f"A resposta envolve {chaves[0]}", "A maioria erra essa", cta],
        "would-you-rather": [gancho, "Opção A: o caminho seguro", "Opção B: o caminho que ninguém testa", "Qual você escolhe?", cta],
        "text-story": [gancho, f"Uma frase sobre {tema} muda a perspectiva.", "Leia com calma o próximo passo.", cta],
        "quote": [gancho, f"“{tema} não é o que parece.”", f"O peso real está em {chaves[0]}.", cta],
    }
    falas = molduras[formato]
    cenas = [
        Scene(
            indice=i,
            titulo=formato.replace("-", " ").upper() if i == 0 else f"PASSO {i}",
            narracao=fala,
            visual=f"Motion design {formato} — {chaves[i % len(chaves)]}",
            keyword=chaves[i % len(chaves)],
            gancho=gancho if i == 0 else "",
            inicio_palavra=0,
            fim_palavra=len(fala.split()),
            reparo="",
        )
        for i, fala in enumerate(falas)
    ]
    return Script(
        tema=tema, titulo=f"{formato}: {tema}", gancho=gancho, cta=cta,
        cenas=cenas, palavras_chave=chaves, origem="faceless", custo=0.0,
    )


def pontuar_qualidade(video: Path) -> dict[str, Any]:
    """Verifica artefato renderizado: tamanho e duração via ffprobe."""
    if not video.exists():
        return {"ok": False, "erro": "arquivo ausente"}
    duracao = _duracao_arquivo(video)
    return {
        "ok": video.stat().st_size > 1024 and duracao > 0,
        "bytes": video.stat().st_size,
        "duracao_s": round(duracao, 2),
        "caminho": str(video),
    }
