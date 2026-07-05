"""
Video Editor Module - Create video shorts, slideshows, montages from photos.
Uses moviepy + FFmpeg for server-side video processing.
"""

import os
import json
import logging
import tempfile
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field, asdict
from pathlib import Path

_logger = logging.getLogger(__name__)


@dataclass
class VideoEditResult:
    success: bool = False
    message: str = ""
    output_path: str = ""
    duration: float = 0.0
    width: int = 0
    height: int = 0
    file_size: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class VideoEditor:
    """
    Server-side video editor for creating shorts, slideshows, and montages.
    Requires FFmpeg + moviepy.
    """

    def __init__(self):
        self._output_dir = None
        self._ffmpeg_available = False
        self._check_ffmpeg()

    @property
    def output_dir(self) -> str:
        if self._output_dir is None:
            from core import config
            self._output_dir = os.path.join(config.DATA_DIR, "videos", "output")
            os.makedirs(self._output_dir, exist_ok=True)
        return self._output_dir

    def _check_ffmpeg(self):
        try:
            import subprocess
            result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
            self._ffmpeg_available = result.returncode == 0
            if self._ffmpeg_available:
                _logger.info("FFmpeg disponivel: %s", result.stdout.split("\n")[0])
        except Exception:
            self._ffmpeg_available = False
            _logger.warning("FFmpeg nao encontrado. Instale ffmpeg para edicao de video.")

    def is_available(self) -> bool:
        return self._ffmpeg_available

    def create_slideshow(
        self,
        image_paths: List[str],
        output_name: str = "slideshow.mp4",
        transition: str = "fade",
        transition_duration: float = 0.5,
        slide_duration: float = 3.0,
        resolution: tuple = (1920, 1080),
        fps: int = 24,
        music_path: Optional[str] = None,
    ) -> VideoEditResult:
        """
        Create a video slideshow from images.
        """
        result = VideoEditResult()

        if not self._ffmpeg_available:
            result.message = "FFmpeg nao disponivel"
            return result

        if not image_paths:
            result.message = "Nenhuma imagem fornecida"
            return result

        try:
            from moviepy import ImageClip, concatenate_videoclips, CompositeVideoClip, AudioFileClip, vfx

            clips = []
            for img_path in image_paths:
                if not os.path.exists(img_path):
                    _logger.warning("Imagem nao encontrada: %s", img_path)
                    continue
                clip = ImageClip(img_path, duration=slide_duration)
                clip = clip.resized(resolution)
                clips.append(clip)

            if not clips:
                result.message = "Nenhuma imagem valida"
                return result

            if len(clips) > 1 and transition == "fade":
                final_clips = []
                for i, clip in enumerate(clips):
                    if i > 0:
                        clip = clip.with_effects([vfx.FadeIn(transition_duration)])
                    if i < len(clips) - 1:
                        clip = clip.with_effects([vfx.FadeOut(transition_duration)])
                    final_clips.append(clip)
                video = concatenate_videoclips(final_clips, method="compose")
            else:
                video = concatenate_videoclips(clips, method="compose")

            if music_path and os.path.exists(music_path):
                try:
                    audio = AudioFileClip(music_path)
                    if audio.duration > video.duration:
                        audio = audio.subclipped(0, video.duration)
                    video = video.with_audio(audio)
                except Exception as e:
                    _logger.warning("Erro ao adicionar musica: %s", e)

            output_path = os.path.join(self.output_dir, output_name)
            video.write_videofile(
                output_path,
                fps=fps,
                codec="libx264",
                audio_codec="aac",
                temp_audiofile=os.path.join(tempfile.gettempdir(), "temp_audio.m4a"),
                remove_temp=True,
                logger=None,
            )
            video.close()

            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                result.success = True
                result.message = f"Slideshow criado: {output_name}"
                result.output_path = output_path
                result.duration = len(clips) * slide_duration
                result.width, result.height = resolution
                result.file_size = file_size
            else:
                result.message = "Falha ao criar slideshow"

        except ImportError:
            result.message = "moviepy nao instalado (pip install moviepy)"
        except Exception as e:
            _logger.error("Erro ao criar slideshow: %s", e)
            result.message = f"Erro: {e}"

        return result

    def create_montage(
        self,
        image_paths: List[str],
        layout: str = "grid_2x2",
        output_name: str = "montage.mp4",
    ) -> VideoEditResult:
        """
        Create a video montage with multiple images in a grid layout.
        """
        result = VideoEditResult()

        if not self._ffmpeg_available:
            result.message = "FFmpeg nao disponivel"
            return result

        if not image_paths:
            result.message = "Nenhuma imagem fornecida"
            return result

        try:
            from moviepy import ImageClip, CompositeVideoClip

            n = len(image_paths)
            if layout == "grid_2x2":
                cols, rows = 2, 2
            elif layout == "grid_3x3":
                cols, rows = 3, 3
            elif layout == "grid_4x4":
                cols, rows = 4, 4
            else:
                cols, rows = 2, 2

            cell_w, cell_h = 960, 540
            total_w = cell_w * cols
            total_h = cell_h * rows

            clips = []
            for i, img_path in enumerate(image_paths[:cols * rows]):
                if not os.path.exists(img_path):
                    continue
                col = i % cols
                row = i // cols
                clip = ImageClip(img_path, duration=5.0).resized((cell_w, cell_h))
                clip = clip.with_position((col * cell_w, row * cell_h))
                clips.append(clip)

            if not clips:
                result.message = "Nenhuma imagem valida"
                return result

            video = CompositeVideoClip(clips, size=(total_w, total_h))

            output_path = os.path.join(self.output_dir, output_name)
            video.write_videofile(output_path, fps=24, codec="libx264", audio_codec="aac", logger=None)
            video.close()

            if os.path.exists(output_path):
                result.success = True
                result.message = f"Montagem criada: {output_name}"
                result.output_path = output_path
                result.width, result.height = total_w, total_h

        except ImportError:
            result.message = "moviepy nao instalado"
        except Exception as e:
            _logger.error("Erro ao criar montagem: %s", e)
            result.message = f"Erro: {e}"

        return result

    def create_short(
        self,
        image_path: str,
        text_overlay: Optional[str] = None,
        output_name: str = "short.mp4",
        duration: float = 5.0,
        resolution: tuple = (1080, 1920),
        zoom_in: bool = True,
    ) -> VideoEditResult:
        """
        Create a vertical video short (TikTok/Reels style) from a single image.
        """
        result = VideoEditResult()

        if not self._ffmpeg_available:
            result.message = "FFmpeg nao disponivel"
            return result

        if not os.path.exists(image_path):
            result.message = "Imagem nao encontrada"
            return result

        try:
            from moviepy import ImageClip, TextClip, CompositeVideoClip

            w, h = resolution
            clip = ImageClip(image_path, duration=duration).resized((w, h))

            if zoom_in:
                from moviepy import vfx
                clip = clip.with_effects([vfx.Resize(lambda t: 1 + 0.1 * t / duration)])

            if text_overlay:
                txt = TextClip(
                    text=text_overlay,
                    font_size=48,
                    color="white",
                    stroke_color="black",
                    stroke_width=2,
                    font="Arial",
                    duration=duration,
                )
                txt = txt.with_position(("center", h - 200))
                video = CompositeVideoClip([clip, txt], size=(w, h))
            else:
                video = clip

            output_path = os.path.join(self.output_dir, output_name)
            video.write_videofile(output_path, fps=24, codec="libx264", audio_codec="aac", logger=None)
            video.close()

            if os.path.exists(output_path):
                result.success = True
                result.message = f"Short criado: {output_name}"
                result.output_path = output_path
                result.width, result.height = resolution
                result.duration = duration

        except ImportError:
            result.message = "moviepy nao instalado"
        except Exception as e:
            _logger.error("Erro ao criar short: %s", e)
            result.message = f"Erro: {e}"

        return result

    def get_status(self) -> dict:
        return {
            "available": self._ffmpeg_available,
            "output_dir": self.output_dir,
            "output_dir_exists": os.path.isdir(self.output_dir),
        }


video_editor = VideoEditor()
