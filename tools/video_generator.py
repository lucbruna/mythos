import os
import logging
import tempfile
import subprocess
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

_logger = logging.getLogger(__name__)

class TransitionType(Enum):
    FADE = "fade"
    DISSOLVE = "dissolve"
    WIPE_LEFT = "wipe_left"
    WIPE_RIGHT = "wipe_right"
    WIPE_UP = "wipe_up"
    WIPE_DOWN = "wipe_down"
    SLIDE_LEFT = "slide_left"
    SLIDE_RIGHT = "slide_right"
    ZOOM_IN = "zoom_in"
    ZOOM_OUT = "zoom_out"
    PUSH_LEFT = "push_left"
    PUSH_RIGHT = "push_right"
    BLUR = "blur"

class AspectRatio(Enum):
    SQUARE_1_1 = "1:1"
    PORTRAIT_4_5 = "4:5"
    PORTRAIT_9_16 = "9:16"
    LANDSCAPE_16_9 = "16:9"
    LANDSCAPE_4_3 = "4:3"
    CINEMA_21_9 = "21:9"

@dataclass
class Scene:
    image_path: str
    duration: float = 3.0
    transition: TransitionType = TransitionType.DISSOLVE
    transition_duration: float = 0.8
    ken_burns: bool = True
    ken_burns_direction: str = "zoom_in"
    text_overlay: str = ""
    text_position: str = "bottom"
    text_style: Dict = field(default_factory=dict)
    filters: Dict = field(default_factory=dict)

@dataclass
class VideoProject:
    name: str
    scenes: List[Scene] = field(default_factory=list)
    aspect_ratio: AspectRatio = AspectRatio.LANDSCAPE_16_9
    fps: int = 30
    width: int = 1920
    height: int = 1080
    bg_music_path: Optional[str] = None
    bg_music_volume: float = 0.3
    output_path: Optional[str] = None

class VideoGenerator:
    def __init__(self):
        self.ffmpeg_path = self._find_ffmpeg()
        self.output_dir = Path("uploads/videos")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        _logger.info("VideoGenerator initialized, ffmpeg: %s", self.ffmpeg_path)

    def _find_ffmpeg(self) -> str:
        for name in ["ffmpeg", "ffmpeg.exe"]:
            try:
                result = subprocess.run(
                    [name, "-version"],
                    capture_output=True, text=True, timeout=5
                )
                if result.returncode == 0:
                    return name
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
        return "ffmpeg"

    def _get_resolution(self, aspect: AspectRatio) -> Tuple[int, int]:
        res_map = {
            AspectRatio.SQUARE_1_1: (1080, 1080),
            AspectRatio.PORTRAIT_4_5: (1080, 1350),
            AspectRatio.PORTRAIT_9_16: (1080, 1920),
            AspectRatio.LANDSCAPE_16_9: (1920, 1080),
            AspectRatio.LANDSCAPE_4_3: (1440, 1080),
            AspectRatio.CINEMA_21_9: (2520, 1080),
        }
        return res_map.get(aspect, (1920, 1080))

    def _get_ken_burns_filter(self, direction: str, duration: float, w: int, h: int) -> str:
        zoom_speed = 1.002
        if direction == "zoom_in":
            return (
                f"scale=8000:-1,"
                f"zoompan=z='min(zoom+{zoom_speed},1.5)':"
                f"d={int(duration*30)}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"s={w}x{h}:fps=30"
            )
        elif direction == "zoom_out":
            return (
                f"scale=8000:-1,"
                f"zoompan=z='if(eq(on,1),1.5,max(zoom-{zoom_speed},1.0))':"
                f"d={int(duration*30)}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"s={w}x{h}:fps=30"
            )
        elif direction == "pan_left":
            return (
                f"scale=8000:-1,"
                f"zoompan=z='1.2':d={int(duration*30)}:"
                f"x='iw/2-(iw/zoom/2)+on*5':y='ih/2-(ih/zoom/2)':"
                f"s={w}x{h}:fps=30"
            )
        elif direction == "pan_right":
            return (
                f"scale=8000:-1,"
                f"zoompan=z='1.2':d={int(duration*30)}:"
                f"x='iw/2-(iw/zoom/2)-on*5':y='ih/2-(ih/zoom/2)':"
                f"s={w}x{h}:fps=30"
            )
        return (
            f"scale=8000:-1,"
            f"zoompan=z='min(zoom+{zoom_speed},1.3)':"
            f"d={int(duration*30)}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"s={w}x{h}:fps=30"
        )

    def _get_transition_filter(self, trans: TransitionType, dur: float) -> str:
        d = int(dur * 30)
        transitions = {
            TransitionType.FADE: f"fade=t=in:st=0:d={dur},fade=t=out:st=0:d={dur}",
            TransitionType.DISSOLVE: f"xfade=transition=dissolve:duration={dur}:offset=0",
            TransitionType.WIPE_LEFT: f"xfade=transition=wipeleft:duration={dur}:offset=0",
            TransitionType.WIPE_RIGHT: f"xfade=transition=wiperight:duration={dur}:offset=0",
            TransitionType.WIPE_UP: f"xfade=transition=wipeup:duration={dur}:offset=0",
            TransitionType.WIPE_DOWN: f"xfade=transition=wipedown:duration={dur}:offset=0",
            TransitionType.SLIDE_LEFT: f"xfade=transition=slideleft:duration={dur}:offset=0",
            TransitionType.SLIDE_RIGHT: f"xfade=transition=slideright:duration={dur}:offset=0",
            TransitionType.ZOOM_IN: f"xfade=transition=circlecrop:duration={dur}:offset=0",
            TransitionType.ZOOM_OUT: f"xfade=transition=circleopen:duration={dur}:offset=0",
            TransitionType.PUSH_LEFT: f"xfade=transition=pushleft:duration={dur}:offset=0",
            TransitionType.PUSH_RIGHT: f"xfade=transition=pushright:duration={dur}:offset=0",
            TransitionType.BLUR: f"xfade=transition=fadeblack:duration={dur}:offset=0",
        }
        return transitions.get(trans, transitions[TransitionType.DISSOLVE])

    def create_slideshow(self, project: VideoProject) -> Optional[str]:
        if not project.scenes:
            _logger.error("No scenes provided")
            return None

        w, h = self._get_resolution(project.aspect_ratio)
        project.width = w
        project.height = h

        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = os.path.join(tmpdir, "input.txt")
            with open(input_file, "w") as f:
                for scene in project.scenes:
                    f.write(f"file '{os.path.abspath(scene.image_path)}'\n")
                    f.write(f"duration {scene.duration}\n")
                if project.scenes:
                    f.write(f"file '{os.path.abspath(project.scenes[-1].image_path)}'\n")

            output_file = str(self.output_dir / f"{project.name}.mp4")

            if project.scenes and project.scenes[0].ken_burns:
                kb_filter = self._get_ken_burns_filter(
                    project.scenes[0].ken_burns_direction,
                    project.scenes[0].duration, w, h
                )
                cmd = [
                    self.ffmpeg_path, "-y",
                    "-f", "concat", "-safe", "0", "-i", input_file,
                    "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,{kb_filter}",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                    "-pix_fmt", "yuv420p",
                    "-r", str(project.fps),
                    output_file
                ]
            else:
                cmd = [
                    self.ffmpeg_path, "-y",
                    "-f", "concat", "-safe", "0", "-i", input_file,
                    "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                    "-pix_fmt", "yuv420p",
                    "-r", str(project.fps),
                    output_file
                ]

            if project.bg_music_path and os.path.exists(project.bg_music_path):
                cmd.extend([
                    "-i", project.bg_music_path,
                    "-filter_complex",
                    f"[1:a]volume={project.bg_music_volume},aloop=loop=-1:size=2e+09[bg];[bg]atrim=duration={sum(s.duration for s in project.scenes)}[a]",
                    "-map", "0:v", "-map", "[a]",
                    "-shortest"
                ])

            _logger.info("Running ffmpeg: %s", " ".join(cmd[:10]))
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

            if result.returncode != 0:
                _logger.error("ffmpeg error: %s", result.stderr[:500])
                return None

            _logger.info("Video created: %s", output_file)
            return output_file

    def create_video_from_photos(
        self,
        image_paths: List[str],
        output_name: str = "slideshow",
        duration_per_photo: float = 3.0,
        transition: TransitionType = TransitionType.DISSOLVE,
        transition_duration: float = 0.8,
        aspect_ratio: AspectRatio = AspectRatio.LANDSCAPE_16_9,
        ken_burns: bool = True,
        bg_music_path: Optional[str] = None,
        bg_music_volume: float = 0.3,
        fps: int = 30,
    ) -> Optional[str]:
        scenes = []
        directions = ["zoom_in", "zoom_out", "pan_left", "pan_right"]
        for i, path in enumerate(image_paths):
            scene = Scene(
                image_path=path,
                duration=duration_per_photo,
                transition=transition,
                transition_duration=transition_duration,
                ken_burns=ken_burns,
                ken_burns_direction=directions[i % len(directions)],
            )
            scenes.append(scene)

        project = VideoProject(
            name=output_name,
            scenes=scenes,
            aspect_ratio=aspect_ratio,
            fps=fps,
            bg_music_path=bg_music_path,
            bg_music_volume=bg_music_volume,
        )

        return self.create_slideshow(project)

    def create_reel(
        self,
        image_paths: List[str],
        output_name: str = "reel",
        duration_per_photo: float = 2.0,
        bg_music_path: Optional[str] = None,
    ) -> Optional[str]:
        return self.create_video_from_photos(
            image_paths=image_paths,
            output_name=output_name,
            duration_per_photo=duration_per_photo,
            transition=TransitionType.ZOOM_IN,
            transition_duration=0.5,
            aspect_ratio= AspectRatio.PORTRAIT_9_16,
            ken_burns=True,
            bg_music_path=bg_music_path,
            fps=30,
        )

    def create_from_single_photo(
        self,
        image_path: str,
        output_name: str = "photo_video",
        duration: float = 5.0,
        effect: str = "ken_burns",
        aspect_ratio: AspectRatio = AspectRatio.LANDSCAPE_16_9,
    ) -> Optional[str]:
        w, h = self._get_resolution(aspect_ratio)
        output_file = str(self.output_dir / f"{output_name}.mp4")

        if effect == "ken_burns":
            kb_filter = self._get_ken_burns_filter("zoom_in", duration, w, h)
            cmd = [
                self.ffmpeg_path, "-y",
                "-loop", "1", "-i", os.path.abspath(image_path),
                "-vf", f"scale=8000:-1,{kb_filter}",
                "-t", str(duration),
                "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-r", "30",
                output_file
            ]
        elif effect == "pulse":
            cmd = [
                self.ffmpeg_path, "-y",
                "-loop", "1", "-i", os.path.abspath(image_path),
                "-vf",
                f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
                f"zoompan=z='1+0.001*on':d={int(duration*30)}:s={w}x{h}:fps=30",
                "-t", str(duration),
                "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                "-pix_fmt", "yuv420p",
                output_file
            ]
        else:
            cmd = [
                self.ffmpeg_path, "-y",
                "-loop", "1", "-i", os.path.abspath(image_path),
                "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
                "-t", str(duration),
                "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-r", "30",
                output_file
            ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            _logger.error("ffmpeg error: %s", result.stderr[:500])
            return None

        return output_file

    def get_available_transitions(self) -> List[Dict]:
        return [
            {"id": t.name, "name": t.value.replace("_", " ").title()}
            for t in TransitionType
        ]

    def get_available_aspect_ratios(self) -> List[Dict]:
        return [
            {"id": a.name, "name": a.value, "label": a.name.replace("_", " ").title()}
            for a in AspectRatio
        ]

video_generator = VideoGenerator()
