"""Fábrica Viral MYTHOS: pipeline original de criação e edição de vídeo.

Combina padrões de mercado (roteiro por tópico, ancoragem por palavra,
pontuação de ganchos virais, corte de filling, legendas destacadas,
storyboard local e variantes em lote) sobre os recursos próprios do MYTHOS:
Kit Mythos, OpenCode gratuito, LLM local e ffmpeg.
"""

from core.video_factory.engine import VideoFactory, video_factory

__all__ = ["VideoFactory", "video_factory"]
