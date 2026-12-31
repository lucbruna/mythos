"""Testes da Fábrica Viral MYTHOS (pipeline original de vídeo)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from core.video_factory.edicao import gerar_ass, gerar_legendas, gerar_srt_vtt, plano_broll, plano_cortes, timeline_palavras
from core.video_factory.lingua import (
    FORMATOS_FACELESS,
    extrair_palavras_chave,
    gerar_postpack,
    gerar_roteiro,
    gerar_variantes,
    pontuar_gancho,
    pontuar_momento,
)
from core.video_factory.models import Scene, Script, TasteProfile, VideoFactoryError
from core.video_factory.render import roteiro_faceless, renderizar_slide


def _roteiro_exemplo() -> Script:
    return Script(
        tema="Finanças com IA",
        titulo="Finanças com IA",
        gancho="O erro que 90% das pessoas cometem com dinheiro",
        cta="Comenta e segue",
        cenas=[
            Scene(indice=0, titulo="GANCHO", narracao="O erro com dinheiro custa caro.",
                  visual="Close", keyword="dinheiro"),
            Scene(indice=1, titulo="PROVA", narracao="Um , uh, dado muda tudo.",
                  visual="Gráfico", keyword="dado"),
        ],
        palavras_chave=["dinheiro", "dado"],
    )


def test_taste_profile_roundtrip():
    taste = TasteProfile(palavras_por_linha=2, formato="16:9")
    assert TasteProfile.from_dict(taste.to_dict()).palavras_por_linha == 2
    assert TasteProfile.from_dict({"formato": "1:1", "desconhecida": 1}).formato == "1:1"


def test_pontuar_gancho_padroes_e_score():
    resultado = pontuar_gancho("O erro que 90% das pessoas cometem com dinheiro?")
    assert resultado["score"] > 55
    assert "erro" in resultado["padroes"]
    assert "numero" in resultado["padroes"]


def test_extrair_palavras_chave():
    chaves = extrair_palavras_chave(" Como usar IA para ganhar dinheiro com vídeos ")
    assert "dinheiro" in chaves
    assert len(chaves) <= 8


def test_gerar_roteiro_deterministico():
    roteiro = gerar_roteiro("Automação de vídeos", TasteProfile(), llm=None, total_cenas=4)
    assert len(roteiro.cenas) == 4
    assert roteiro.gancho
    assert roteiro.cta
    assert roteiro.origem == "local"


def test_gerar_roteiro_com_llm_valido():
    resposta = json.dumps({
        "titulo": "Teste", "gancho": "Ninguém te contou isso", "cta": "Segue",
        "cenas": [{"titulo": "A", "narracao": "Texto A", "visual": "V", "keyword": "ia"}],
    })
    roteiro = gerar_roteiro("IA", TasteProfile(), llm=lambda _p: resposta, total_cenas=3)
    assert roteiro.origem == "llm"
    assert roteiro.cenas[0].narracao == "Texto A"


def test_gerar_roteiro_llm_invalido_faz_fallback():
    roteiro = gerar_roteiro("IA", TasteProfile(), llm=lambda _p: "sem json", total_cenas=2)
    assert roteiro.origem == "local"
    assert len(roteiro.cenas) == 2


def test_timeline_e_cortes_snap_palavra():
    roteiro = _roteiro_exemplo()
    palavras = timeline_palavras(roteiro.cenas)
    assert len(palavras) >= 8
    plano = plano_cortes(palavras, TasteProfile(), [{"inicio": 0.0, "fim": 5.0, "duracao": 5.0}])
    assert 1 in plano["removidos_indices"]  # "um" é filling
    texto_final = plano["texto_final"].lower().split()
    assert "um" not in texto_final
    assert "uh," not in texto_final and "uh" not in texto_final


def test_legendas_ass_srt_vtt_com_destaque():
    roteiro = _roteiro_exemplo()
    taste = TasteProfile(destacar_dor_dinheiro=True)
    legendas = gerar_legendas(roteiro.cenas, taste)
    assert "[Events]" in legendas["ass"]
    assert "&H0055B4FF" in legendas["ass"] or "&H0000D46A" in legendas["ass"]
    srt, vtt = gerar_srt_vtt(timeline_palavras(roteiro.cenas), taste)
    assert "1\n" in srt
    assert vtt.startswith("WEBVTT")


def test_broll_ancorado_por_palavra():
    plano = plano_broll(_roteiro_exemplo().cenas, TasteProfile())
    assert len(plano) == 2
    assert plano[1]["ancora_palavra"] == 0
    assert plano[0]["inicio_s"] == 0.0


def test_postpack_plataformas_e_seo():
    pack = gerar_postpack("IA", "Gancho", "CTA", ["dinheiro", "ia"])
    assert set(pack["plataformas"]) == {"tiktok", "reels", "youtube_shorts", "x", "linkedin"}
    assert pack["seo"]["titulo"]
    assert "#Shorts" in pack["plataformas"]["youtube_shorts"]


def test_variantes_e_momento():
    roteiro = _roteiro_exemplo()
    variantes = gerar_variantes(roteiro, TasteProfile(), total=3)
    assert len(variantes) == 3
    assert all(v["score"] >= 0 for v in variantes)
    momento = pontuar_momento("Por que o dinheiro some? A resposta está em três erros evitáveis.", 0.8, 2)
    assert momento["score"] > 40


@pytest.mark.parametrize("formato", FORMATOS_FACELESS)
def test_roteiro_faceless_todos_formatos(formato):
    roteiro = roteiro_faceless("Investir", formato, "Gancho", "CTA")
    assert roteiro.origem == "faceless"
    assert len(roteiro.cenas) >= 4


def test_roteiro_faceless_invalido():
    with pytest.raises(VideoFactoryError):
        roteiro_faceless("Tema", "invalido", "Gancho", "CTA")


def test_renderizar_slide_png(tmp_path: Path):
    cena = Scene(indice=0, titulo="Título", narracao="Narração de teste", visual="V", keyword="k")
    destino = renderizar_slide(cena, 0, 1, TasteProfile(formato="1:1"), tmp_path / "slide.png")
    assert destino.exists()
    assert destino.stat().st_size > 5000


def test_api_video_factory_endpoints(tmp_path: Path):
    from fastapi.testclient import TestClient

    from core.video_factory import video_factory
    from web.app import app

    with patch("core.video_factory.engine.OUTPUT_DIR", tmp_path), \
         patch("web.video_factory_api.OUTPUT_DIR", tmp_path):
        client = TestClient(app)
        assert client.get("/api/video-factory/status").status_code == 200
        assert client.get("/api/video-factory/taste").status_code == 200
        updated = client.post("/api/video-factory/taste", json={"palavras_por_linha": 2})
        assert updated.status_code == 200 and updated.json()["palavras_por_linha"] == 2

        criado = client.post("/api/video-factory/jobs", json={
            "tema": "IA para criadores", "formato": "9:16", "usar_llm": False,
        })
        assert criado.status_code == 200
        job_id = criado.json()["job_id"]
        assert client.get(f"/api/video-factory/jobs/{job_id}").status_code == 200
        assert client.post(f"/api/video-factory/jobs/{job_id}/variants", json={"total": 2}).status_code == 200
        assert client.post(f"/api/video-factory/jobs/{job_id}/repair", json={
            "indice": 0, "nova_narracao": "Narração reparada",
        }).status_code == 200

        fake_video = tmp_path / job_id / f"{job_id}.mp4"
        fake_video.parent.mkdir(parents=True, exist_ok=True)
        fake_video.write_bytes(b"fake-mp4")
        with patch("core.video_factory.engine.renderizar_storyboard", return_value={
            "video": str(fake_video), "slides": [], "trilha": "", "voz": "", "formato": "9:16", "cenas": 1,
        }), patch("core.video_factory.engine.pontuar_qualidade", return_value={"ok": True, "bytes": 9}):
            render = client.post(f"/api/video-factory/jobs/{job_id}/render", json={"com_voz": False})
            assert render.status_code == 200
            assert render.json()["estado"] == "concluido"

        assert client.get(f"/api/video-factory/jobs/{job_id}/media").status_code == 200
        exported = client.post(f"/api/video-factory/jobs/{job_id}/export")
        assert exported.status_code == 200
        assert Path(exported.json()["zip"]).exists()

        analyzed = client.post("/api/video-factory/analyze", json={"texto": "Gancho com dinheiro e erro?"})
        assert analyzed.status_code == 200
        assert analyzed.json()["gancho"]["score"] >= 0
        faceless = client.post("/api/video-factory/faceless", json={"tema": "História", "formato": "story"})
        assert faceless.status_code == 200
        assert len(faceless.json()["roteiro"]["cenas"]) >= 4


def test_presets_visuais_e_prompt_animacao():
    from core.video_factory.providers import ESTILOS_MOTION, presets_visuais, prompt_animacao_cena

    presets = {p["id"] for p in presets_visuais()}
    assert {"cinematic", "historia_antiga", "animacao", "biblico"} <= presets
    prompt = prompt_animacao_cena("Um escriba abre um pergaminho", "história antiga", "historia_antiga")
    assert "escriba" in prompt.lower()
    assert ESTILOS_MOTION["historia_antiga"].split(",")[0] in prompt


def test_status_expõe_providers_e_modos():
    from fastapi.testclient import TestClient
    from web.app import app

    with TestClient(app) as client:
        data = client.get("/api/video-factory/status").json()
        assert "wan" in data["modos_visuais"]
        assert data["presets_visuais"]
        assert "comfyui" in data["providers"] and "wangp" in data["providers"]


def test_render_async_e_consulta_tarefa(tmp_path: Path):
    from unittest.mock import patch

    from fastapi.testclient import TestClient
    from web.app import app

    with patch("core.video_factory.engine.OUTPUT_DIR", tmp_path), \
         patch("web.video_factory_api.OUTPUT_DIR", tmp_path):
        client = TestClient(app)
        criado = client.post("/api/video-factory/jobs", json={
            "tema": "A queda de uma civilização antiga", "formato": "9:16", "usar_llm": False,
        })
        job_id = criado.json()["job_id"]
        fake_video = tmp_path / job_id / f"{job_id}.mp4"
        fake_video.parent.mkdir(parents=True, exist_ok=True)
        fake_video.write_bytes(b"fake-mp4")

        with patch("core.video_factory.engine.renderizar_storyboard", return_value={
            "video": str(fake_video), "slides": [], "trilha": "", "voz": "",
            "formato": "9:16", "cenas": 1, "provider": "comfyui+wan2.1",
        }) as mock_render, patch("core.video_factory.engine.pontuar_qualidade", return_value={"ok": True, "bytes": 9}):
            started = client.post(f"/api/video-factory/jobs/{job_id}/render-async", json={
                "com_voz": False, "modo_visual": "wan", "estilo_visual": "historia_antiga",
            })
            assert started.status_code == 200
            assert started.json()["estado"] == "renderizando"
            resultado = None
            for _ in range(50):
                st = client.get(f"/api/video-factory/tasks/{job_id}").json()
                if st["estado"] in ("concluido", "falhou"):
                    resultado = st
                    break
                time.sleep(0.1)
            assert resultado is not None and resultado["estado"] == "concluido", resultado
            assert resultado["resultado"]["render"]["provider"] == "comfyui+wan2.1"
            assert mock_render.call_args.args[1].modo_visual == "wan"
            assert mock_render.call_args.args[1].estilo_visual == "historia_antiga"


ROTEIRO_PERSAS = '''HOOK [0-30s]

01 Narração: "Os persas criaram o maior império que o mundo já tinha visto, governando milhões de pessoas da Índia ao Egito com estradas, correios e tolerância religiosa." | Persian empire map India Egypt, whip pan zoom

02 Narração: "Seu rei era chamado Rei dos Reis, sentava em trono de ouro e comandava exércitos tão grandes que gregos diziam que suas flechas cobriam o sol." | King of Kings golden throne arrows sun, extreme close-up

ATO 1 - CIRO [30s-2:30]

03 Narração: "Depois marchou contra Babilônia, maior cidade do mundo, e entrou quase sem batalha após desviar rio Eufrates." | Cyrus diverting Euphrates Babylon entry, drone FPV dive
'''


def test_importar_roteiro_detalhado_hook_ato():
    from core.video_factory.lingua import importar_roteiro_detalhado

    roteiro = importar_roteiro_detalhado(ROTEIRO_PERSAS, "Império Persa")
    assert len(roteiro.cenas) == 3
    assert roteiro.cenas[0].visual == "Persian empire map India Egypt, whip pan zoom"
    assert "Rei dos Reis" in roteiro.cenas[1].narracao
    assert "drone FPV dive" in roteiro.cenas[2].visual
    assert "HOOK" in roteiro.cenas[0].titulo
    assert "ATO 1" in roteiro.cenas[2].titulo
    assert roteiro.origem == "roteiro_detalhado"
    try:
        importar_roteiro_detalhado("texto sem formato de cena", "tema")
    except ValueError:
        pass
    else:
        raise AssertionError("Deveria rejeitar roteiro sem cenas")


def test_prompt_3d_ultra_com_direcao_e_camera():
    from core.video_factory.providers import (
        ESTILOS_VISUAIS, NOME_PRESETS, prompt_animacao_cena, prompt_cinematografico,
    )

    assert "Unreal Engine 5" in ESTILOS_VISUAIS["3d_ultra"]
    assert "volumetric fog" in ESTILOS_VISUAIS["3d_ultra"]
    assert {"3d_ultra", "quadrinho", "animacao_3d", "historia_antiga"} <= set(NOME_PRESETS)
    prompt = prompt_cinematografico(
        "Ciro desvia o Eufrates", "Império Persa", "3d_ultra",
        "Cyrus diverting Euphrates Babylon entry, drone FPV dive",
    )
    assert "Cyrus diverting Euphrates Babylon entry" in prompt
    assert "Unreal Engine 5" in prompt
    assert "drone FPV dive shot" in prompt
    assert "no text" in prompt
    motion = prompt_animacao_cena(
        "Ciro desvia o Eufrates", "Império Persa", "3d_ultra",
        "Cyrus diverting Euphrates Babylon entry, drone FPV dive",
    )
    assert "volumetric fog drifting" in motion
    assert "consistent subject" in motion


def test_api_importar_roteiro_e_reparar_visual(tmp_path: Path):
    from fastapi.testclient import TestClient
    from web.app import app

    with patch("core.video_factory.engine.OUTPUT_DIR", tmp_path), \
         patch("web.video_factory_api.OUTPUT_DIR", tmp_path):
        client = TestClient(app)
        imported = client.post("/api/video-factory/importar-roteiro", json={
            "texto": ROTEIRO_PERSAS, "tema": "Império Persa",
        })
        assert imported.status_code == 200
        assert len(imported.json()["cenas"]) == 3
        criado = client.post("/api/video-factory/jobs", json={
            "tema": "", "formato": "9:16", "usar_llm": False,
            "roteiro_detalhado": ROTEIRO_PERSAS,
        })
        assert criado.status_code == 200
        job_id = criado.json()["job_id"]
        reparo = client.post(f"/api/video-factory/jobs/{job_id}/repair", json={
            "indice": 0, "nova_narracao": "Narração revisada",
            "nova_visual": "Persian empire map, whip pan zoom, golden hour",
        })
        assert reparo.status_code == 200
        assert reparo.json()["roteiro"]["cenas"][0]["visual"].endswith("golden hour")


def test_modo_wan_sem_fallback_para_slides(tmp_path: Path):
    from unittest.mock import patch

    import pytest

    from core.video_factory.models import Script, Scene, TasteProfile, VideoFactoryError
    from core.video_factory.render import renderizar_storyboard

    roteiro = Script(
        tema="Império Persa", titulo="Ciro", gancho="Ciro", cta="Fim",
        cenas=[Scene(indice=0, titulo="Cena 1", narracao="Ciro entra em Babilônia",
                     visual="Cyrus diverting Euphrates, drone FPV dive", keyword="Ciro",
                     gancho="", inicio_palavra=0, fim_palavra=4)],
        palavras_chave=["Ciro", "Babilônia"], custo=0.0,
    )
    taste = TasteProfile.from_dict({
        "estilo_visual": "3d_ultra", "modo_visual": "wan", "usar_comfyui": True, "formato": "9:16",
    })
    with patch("core.video_factory.render.detectar_providers", return_value={
        "comfyui": {"running": True, "checkpoints": ["sd15.safetensors"]},
        "wangp": {"ready": True},
    }), patch("core.video_factory.render.caminho_saida", return_value=tmp_path), \
         patch("core.video_factory.render.gerar_imagem_comfyui", return_value={
        "ok": False, "erro": "ComfyUI offline",
    }), patch("core.video_factory.render.sintetizar_voz", return_value=False):
        with pytest.raises(VideoFactoryError, match="sem fallback para slides"):
            renderizar_storyboard(roteiro, taste, "vf-teste", com_voz=False, com_musica=False)
