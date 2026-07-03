"""
╔══════════════════════════════════════════════════════════════╗
║    MYTHOS AI v4.0 - Voice Streaming & Real-Time Audio       ║
║    Inspired by ChatGPT Voice Mode + Whisper Integration      ║
╚══════════════════════════════════════════════════════════════╝

Real-time microphone capture, streaming STT/TTS, VAD,
audio file management, and Socket.IO integration for web UI.
"""

import os
import io
import json
import time
import wave
import asyncio
import base64
import logging
import tempfile
import threading
import numpy as np
from pathlib import Path
from typing import Optional, Callable, List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum

from core import config
from core.voice_io import voice as voice_io

logger = logging.getLogger(__name__)

# ─── Audio Constants ──────────────────────────────────────────
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2
CHUNK_DURATION_MS = 30
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)
SILENCE_TIMEOUT_MS = 1200
MAX_RECORD_SECONDS = 60

AUDIO_DIR = os.path.join(config.DATA_DIR, "audio")
RECORDINGS_DIR = os.path.join(AUDIO_DIR, "recordings")
TTS_DIR = os.path.join(AUDIO_DIR, "tts")

os.makedirs(RECORDINGS_DIR, exist_ok=True)
os.makedirs(TTS_DIR, exist_ok=True)


class VoiceGender(Enum):
    MALE = "male"
    FEMALE = "female"
    NEUTRAL = "neutral"


@dataclass
class VoiceProfile:
    name: str
    lang: str
    gender: VoiceGender
    edge_voice: str = ""
    description: str = ""


@dataclass
class AudioChunk:
    data: bytes
    timestamp: float = 0.0
    is_speech: bool = False
    is_final: bool = False


# ─── VAD Detector ─────────────────────────────────────────────
class VADDetector:
    """Voice Activity Detection using webrtcvad with fallback."""
    def __init__(self, aggressiveness: int = 2):
        self._aggressiveness = aggressiveness
        self._vad = None
        self._mode = "none"
        self._init_vad()

    def _init_vad(self):
        try:
            import webrtcvad
            self._vad = webrtcvad.Vad(self._aggressiveness)
            self._mode = "webrtc"
            logger.info("[VAD] webrtcvad ativo (agressividade=%d)", self._aggressiveness)
        except ImportError:
            logger.info("[VAD] webrtcvad nao instalado, usando fallback energetico")
            self._mode = "energy"

    def is_speech(self, audio_frame: bytes) -> bool:
        if self._mode == "webrtc" and self._vad:
            try:
                return self._vad.is_speech(audio_frame, SAMPLE_RATE)
            except Exception:
                return False
        return self._energy_detection(audio_frame)

    def _energy_detection(self, audio_frame: bytes) -> bool:
        try:
            samples = np.frombuffer(audio_frame, dtype=np.int16)
            energy = np.sqrt(np.mean(samples.astype(np.float32) ** 2))
            threshold = 500
            return energy > threshold
        except Exception:
            return False


# ─── Audio Recorder ───────────────────────────────────────────
class AudioRecorder:
    """Background audio capture from microphone with VAD."""
    def __init__(self, vad: VADDetector):
        self._vad = vad
        self._stream = None
        self._pyaudio = None
        self._recording = False
        self._thread: Optional[threading.Thread] = None
        self._frames: List[bytes] = []
        self._on_chunk: Optional[Callable] = None
        self._on_stop: Optional[Callable] = None
        self._silence_start: Optional[float] = None
        self._had_speech = False
        self._lock = threading.Lock()

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start(self, on_chunk: Optional[Callable] = None, on_stop: Optional[Callable] = None) -> bool:
        if self._recording:
            logger.warning("[AudioRecorder] Ja esta gravando")
            return False
        try:
            import pyaudio
            self._pyaudio = pyaudio.PyAudio()
            self._stream = self._pyaudio.open(
                format=pyaudio.paInt16,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE,
            )
        except ImportError:
            logger.error("[AudioRecorder] pyaudio nao instalado")
            return False
        except Exception as e:
            logger.error("[AudioRecorder] Erro ao abrir microfone: %s", e)
            return False

        self._recording = True
        self._frames = []
        self._had_speech = False
        self._silence_start = None
        self._on_chunk = on_chunk
        self._on_stop = on_stop
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info("[AudioRecorder] Gravacao iniciada")
        return True

    def stop(self) -> Optional[bytes]:
        if not self._recording:
            return None
        self._recording = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        audio_data = self._finalize()
        logger.info("[AudioRecorder] Gravacao finalizada (%d frames)", len(self._frames))
        return audio_data

    def _capture_loop(self):
        try:
            while self._recording and self._stream:
                try:
                    frame = self._stream.read(CHUNK_SIZE, exception_on_overflow=False)
                except Exception:
                    break
                is_speech = self._vad.is_speech(frame)
                now = time.time()

                with self._lock:
                    if is_speech:
                        self._had_speech = True
                        self._silence_start = None
                    elif self._had_speech:
                        if self._silence_start is None:
                            self._silence_start = now
                        elif (now - self._silence_start) * 1000 >= SILENCE_TIMEOUT_MS:
                            logger.info("[VAD] Silencio detectado, parando gravacao")
                            break

                    self._frames.append(frame)
                    chunk = AudioChunk(data=frame, timestamp=now, is_speech=is_speech)

                if self._on_chunk:
                    try:
                        self._on_chunk(chunk)
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)

                elapsed = (now - time.time() + CHUNK_DURATION_MS / 1000)
                if elapsed >= MAX_RECORD_SECONDS:
                    logger.info("[AudioRecorder] Tempo maximo atingido")
                    break
        finally:
            self._recording = False
            if self._on_stop:
                try:
                    self._on_stop()
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

    def _finalize(self) -> Optional[bytes]:
        if self._stream:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
            self._stream = None
        if self._pyaudio:
            try:
                self._pyaudio.terminate()
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)
            self._pyaudio = None
        with self._lock:
            if not self._frames:
                return None
            return b"".join(self._frames)

    def cleanup(self):
        self.stop()


# ─── Audio File Manager ──────────────────────────────────────
class AudioFileManager:
    """Manage recorded and generated audio files."""
    def __init__(self):
        self._active_files: Dict[str, str] = {}

    def save_recording(self, audio_bytes: bytes, name: Optional[str] = None) -> str:
        if name is None:
            name = f"rec_{int(time.time() * 1000)}"
        path = os.path.join(RECORDINGS_DIR, f"{name}.wav")
        self._write_wav(path, audio_bytes)
        self._active_files[name] = path
        return path

    def save_tts(self, audio_bytes: bytes, name: Optional[str] = None) -> str:
        if name is None:
            name = f"tts_{int(time.time() * 1000)}"
        path = os.path.join(TTS_DIR, f"{name}.mp3")
        with open(path, "wb") as f:
            f.write(audio_bytes)
        self._active_files[name] = path
        return path

    def get_path(self, name: str) -> Optional[str]:
        return self._active_files.get(name)

    def list_recordings(self) -> List[Dict[str, Any]]:
        items = []
        for f in sorted(os.listdir(RECORDINGS_DIR), reverse=True):
            fp = os.path.join(RECORDINGS_DIR, f)
            if os.path.isfile(fp):
                items.append({
                    "name": f,
                    "path": fp,
                    "size": os.path.getsize(fp),
                    "created": os.path.getctime(fp),
                })
        return items

    def list_tts(self) -> List[Dict[str, Any]]:
        items = []
        for f in sorted(os.listdir(TTS_DIR), reverse=True):
            fp = os.path.join(TTS_DIR, f)
            if os.path.isfile(fp):
                items.append({
                    "name": f,
                    "path": fp,
                    "size": os.path.getsize(fp),
                    "created": os.path.getctime(fp),
                })
        return items

    def delete(self, name: str) -> bool:
        path = self._active_files.pop(name, None)
        if path and os.path.exists(path):
            os.remove(path)
            return True
        return False

    def cleanup_old(self, max_age_hours: int = 24):
        now = time.time()
        for d in (RECORDINGS_DIR, TTS_DIR):
            for f in os.listdir(d):
                fp = os.path.join(d, f)
                if os.path.isfile(fp) and (now - os.path.getmtime(fp)) > max_age_hours * 3600:
                    try:
                        os.remove(fp)
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)

    def cleanup_all(self):
        for d in (RECORDINGS_DIR, TTS_DIR):
            for f in os.listdir(d):
                try:
                    os.remove(os.path.join(d, f))
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
        self._active_files.clear()

    @staticmethod
    def _write_wav(path: str, audio_bytes: bytes):
        with wave.open(path, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_bytes)

    @staticmethod
    def read_wav(path: str) -> Optional[bytes]:
        try:
            with wave.open(path, "rb") as wf:
                return wf.readframes(wf.getnframes())
        except Exception:
            return None


# ─── Transcriber ──────────────────────────────────────────────
class Transcriber:
    """Streaming Speech-to-Text using Whisper."""
    def __init__(self):
        self._model = None
        self._model_name = "tiny"
        self._mode = "none"
        self._lock = threading.Lock()
        self._init_model()

    def _init_model(self):
        try:
            import whisper
            logger.info("[STT] Carregando whisper model=%s ...", self._model_name)
            self._model = whisper.load_model(self._model_name)
            self._mode = "local"
            logger.info("[STT] Whisper local carregado: %s", self._model_name)
        except ImportError:
            try:
                import speech_recognition as sr
                self._recognizer = sr.Recognizer()
                self._mode = "google"
                logger.info("[STT] Usando Google STT (speech_recognition)")
            except ImportError:
                logger.warning("[STT] Nenhum STT disponivel")
                self._mode = "none"

    def transcribe(self, audio_bytes: bytes, language: Optional[str] = None) -> str:
        if not audio_bytes or len(audio_bytes) < 256:
            return ""
        lang = language or self._detect_language_context()
        with self._lock:
            if self._mode == "local" and self._model:
                return self._transcribe_local(audio_bytes, lang)
            elif self._mode == "google":
                return self._transcribe_google(audio_bytes, lang)
            return "[STT indisponivel]"

    def _transcribe_local(self, audio_bytes: bytes, language: str) -> str:
        try:
            import whisper
            audio_np = self._bytes_to_np(audio_bytes)
            result = self._model.transcribe(
                audio_np,
                language=language,
                temperature=0.0,
                no_speech_threshold=0.6,
                condition_on_previous_text=False,
            )
            return result.get("text", "").strip()
        except Exception as e:
            logger.error("[STT] Erro na transcricao local: %s", e)
            return f"[Erro STT: {e}]"

    def _transcribe_google(self, audio_bytes: bytes, language: str) -> str:
        try:
            import speech_recognition as sr
            wav_io = io.BytesIO()
            with wave.open(wav_io, "wb") as wf:
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(SAMPLE_WIDTH)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(audio_bytes)
            wav_io.seek(0)
            with sr.AudioFile(wav_io) as source:
                audio = self._recognizer.record(source)
            return self._recognizer.recognize_google(audio, language=language)
        except sr.UnknownValueError:
            return "[Nao entendi o audio]"
        except Exception as e:
            logger.error("[STT] Erro Google STT: %s", e)
            return f"[Erro STT: {e}]"

    def transcribe_stream(self, audio_chunks: List[bytes], language: Optional[str] = None) -> str:
        if not audio_chunks:
            return ""
        combined = b"".join(audio_chunks)
        return self.transcribe(combined, language)

    def _detect_language_context(self) -> str:
        return "pt"

    @staticmethod
    def _bytes_to_np(audio_bytes: bytes) -> np.ndarray:
        raw = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return raw


# ─── Speaker (TTS Engine) ─────────────────────────────────────
class Speaker:
    """Text-to-Speech engine with multiple backends."""
    def __init__(self):
        self._mode = "none"
        self._default_voice = "pt-BR-AntonioNeural"
        self._init_engine()

    def _init_engine(self):
        try:
            import edge_tts
            self._mode = "edge"
            logger.info("[TTS] edge-tts ativo")
        except ImportError:
            try:
                import pyttsx3
                self._engine = pyttsx3.init()
                self._mode = "pyttsx3"
                logger.info("[TTS] pyttsx3 ativo (offline)")
            except ImportError:
                try:
                    import openai
                    self._mode = "openai"
                    logger.info("[TTS] OpenAI TTS ativo")
                except ImportError:
                    logger.warning("[TTS] Nenhum TTS disponivel")
                    self._mode = "none"

    async def speak(self, text: str, voice: Optional[str] = None, sid: Optional[str] = None,
                    sio: Optional[Any] = None, on_chunk: Optional[Callable] = None) -> Optional[bytes]:
        voice = voice or self._default_voice
        if self._mode == "edge":
            return await self._speak_edge(text, voice, sid, sio, on_chunk)
        elif self._mode == "pyttsx3":
            return self._speak_pyttsx3(text, sid, sio)
        elif self._mode == "openai":
            return await self._speak_openai(text, voice, sid, sio)
        return None

    async def _speak_edge(self, text: str, voice: str, sid: Optional[str],
                          sio: Optional[Any], on_chunk: Optional[Callable]) -> bytes:
        try:
            import edge_tts
            communicate = edge_tts.Communicate(text, voice)
            chunks = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    chunks.append(chunk["data"])
                    if on_chunk:
                        try:
                            on_chunk(chunk["data"])
                        except Exception:
                            logger.warning("except Exception suppressed", exc_info=True)
                    if sio and sid:
                        try:
                            b64 = base64.b64encode(chunk["data"]).decode()
                            await sio.emit("voice_chunk", {
                                "audio": b64,
                                "is_final": False,
                            }, room=sid)
                        except Exception:
                            logger.warning("except Exception suppressed", exc_info=True)
            if sio and sid:
                try:
                    await sio.emit("voice_chunk", {
                        "audio": "",
                        "is_final": True,
                    }, room=sid)
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)
            return b"".join(chunks)
        except Exception as e:
            logger.error("[TTS edge] Erro: %s", e)
            return b""

    def _speak_pyttsx3(self, text: str, sid: Optional[str], sio: Optional[Any]) -> Optional[bytes]:
        try:
            import pyttsx3
            wav_path = os.path.join(tempfile.gettempdir(), f"tts_{int(time.time() * 1000)}.wav")
            self._engine.save_to_file(text, wav_path)
            self._engine.runAndWait()
            if os.path.exists(wav_path):
                with open(wav_path, "rb") as f:
                    data = f.read()
                if sio and sid:
                    loop = asyncio.new_event_loop()
                    try:
                        b64 = base64.b64encode(data).decode()
                        loop.run_until_complete(
                            sio.emit("voice_chunk", {"audio": b64, "is_final": True}, room=sid)
                        )
                    finally:
                        loop.close()
                os.remove(wav_path)
                return data
        except Exception as e:
            logger.error("[TTS pyttsx3] Erro: %s", e)
        return None

    async def _speak_openai(self, text: str, voice: str, sid: Optional[str],
                            sio: Optional[Any]) -> Optional[bytes]:
        try:
            import openai
            client = openai.OpenAI()
            voice_name = self._map_openai_voice(voice)
            with client.audio.speech.with_streaming_response.create(
                model="tts-1",
                voice=voice_name,
                input=text,
                response_format="mp3",
            ) as response:
                chunks = []
                for chunk in response.iter_bytes(chunk_size=4096):
                    chunks.append(chunk)
                    if sio and sid:
                        b64 = base64.b64encode(chunk).decode()
                        loop = asyncio.new_event_loop()
                        try:
                            loop.run_until_complete(
                                sio.emit("voice_chunk", {"audio": b64, "is_final": False}, room=sid)
                            )
                        finally:
                            loop.close()
                if sio and sid:
                    loop = asyncio.new_event_loop()
                    try:
                        loop.run_until_complete(
                            sio.emit("voice_chunk", {"audio": "", "is_final": True}, room=sid)
                        )
                    finally:
                        loop.close()
                return b"".join(chunks)
        except Exception as e:
            logger.error("[TTS openai] Erro: %s", e)
            return None

    @staticmethod
    def _map_openai_voice(voice: str) -> str:
        mapping = {
            "pt-BR-AntonioNeural": "onyx",
            "pt-BR-FranciscaNeural": "nova",
            "en-US-GuyNeural": "echo",
            "en-US-JennyNeural": "shimmer",
            "en-US-AriaNeural": "alloy",
        }
        return mapping.get(voice, "alloy")

    def get_available_voices(self) -> List[Dict[str, Any]]:
        if self._mode == "edge":
            return self._get_edge_voices()
        elif self._mode == "openai":
            return [
                {"name": "alloy", "lang": "en", "gender": "neutral", "description": "Alloy - neutro"},
                {"name": "echo", "lang": "en", "gender": "male", "description": "Echo - masculino"},
                {"name": "fable", "lang": "en", "gender": "neutral", "description": "Fable - neutro"},
                {"name": "onyx", "lang": "en", "gender": "male", "description": "Onyx - masculino"},
                {"name": "nova", "lang": "en", "gender": "female", "description": "Nova - feminino"},
                {"name": "shimmer", "lang": "en", "gender": "female", "description": "Shimmer - feminino"},
            ]
        else:
            try:
                import pyttsx3
                engine = pyttsx3.init()
                voices = []
                for v in engine.getProperty("voices"):
                    voices.append({
                        "name": v.name,
                        "lang": v.languages[0] if v.languages else "pt-BR",
                        "gender": "male" if "male" in v.name.lower() else "female",
                        "description": v.name,
                    })
                return voices
            except Exception:
                return []

    def _get_edge_voices(self) -> List[Dict[str, Any]]:
        try:
            import edge_tts
            loop = asyncio.new_event_loop()
            try:
                voices_coro = edge_tts.list_voices()
                raw = loop.run_until_complete(voices_coro)
            finally:
                loop.close()
            voices = []
            for v in raw:
                name = v.get("ShortName", "")
                locale = v.get("Locale", "")
                gender = v.get("Gender", "Neutral").lower()
                friendly = v.get("FriendlyName", name)
                voices.append({
                    "name": name,
                    "lang": locale,
                    "gender": gender,
                    "description": friendly,
                })
            voices.sort(key=lambda x: x["lang"])
            return voices
        except Exception:
            return [
                {"name": "pt-BR-AntonioNeural", "lang": "pt-BR", "gender": "male", "description": "Antonio (masculino, pt-BR)"},
                {"name": "pt-BR-FranciscaNeural", "lang": "pt-BR", "gender": "female", "description": "Francisca (feminino, pt-BR)"},
                {"name": "en-US-GuyNeural", "lang": "en-US", "gender": "male", "description": "Guy (masculino, en-US)"},
                {"name": "en-US-JennyNeural", "lang": "en-US", "gender": "female", "description": "Jenny (feminino, en-US)"},
            ]


# ─── VoiceStreamManager (Singleton) ──────────────────────────
class VoiceStreamManager:
    """Real-time voice streaming manager with STT/TTS/VAD.

    Singleton that orchestrates microphone capture, speech
    recognition, voice synthesis, and Socket.IO streaming.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._initialized = True

        self._vad = VADDetector(aggressiveness=2)
        self._recorder = AudioRecorder(self._vad)
        self._transcriber = Transcriber()
        self._speaker = Speaker()
        self._file_manager = AudioFileManager()

        self._sio: Optional[Any] = None
        self._active_sid: Optional[str] = None
        self._recording_sid: Optional[str] = None
        self._chunks_for_transcription: List[bytes] = []
        self._is_speaking = threading.Event()
        self._recording_lock = threading.Lock()
        self._on_transcription: Optional[Callable] = None

        self._cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._cleanup_thread.start()

    # ─── Recording ──────────────────────────────────────────

    def start_recording(self, socket_sid: Optional[str] = None,
                        on_transcription: Optional[Callable] = None) -> bool:
        """Start microphone capture with VAD-based auto-stop."""
        with self._recording_lock:
            if self._recorder.is_recording:
                logger.warning("[Voice] Ja esta gravando")
                return False

            self._active_sid = socket_sid
            self._on_transcription = on_transcription
            self._chunks_for_transcription = []

        def on_chunk(chunk: AudioChunk):
            with self._recording_lock:
                self._chunks_for_transcription.append(chunk.data)
            if self._sio and socket_sid:
                try:
                    b64 = base64.b64encode(chunk.data).decode()
                    asyncio.run_coroutine_threadsafe(
                        self._sio.emit("voice_audio_chunk", {
                            "audio": b64,
                            "is_speech": chunk.is_speech,
                            "timestamp": chunk.timestamp,
                        }, room=socket_sid),
                        self._get_event_loop(),
                    )
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

        def on_stop():
            logger.info("[Voice] Captura parou por VAD")
            self._finalize_recording()

        return self._recorder.start(on_chunk=on_chunk, on_stop=on_stop)

    def stop_recording(self) -> Optional[str]:
        """Stop recording and transcribe the audio."""
        audio_bytes = self._recorder.stop()
        if not audio_bytes:
            return None
        return self._transcribe_and_respond(audio_bytes)

    def _finalize_recording(self):
        audio_bytes = self._recorder.stop()
        if audio_bytes:
            self._transcribe_and_respond(audio_bytes)

    def _transcribe_and_respond(self, audio_bytes: bytes) -> Optional[str]:
        path = self._file_manager.save_recording(audio_bytes)
        logger.info("[Voice] Audio salvo: %s (%d bytes)", path, len(audio_bytes))

        text = self._transcriber.transcribe(audio_bytes)
        if not text:
            logger.info("[Voice] Silencio detectado, sem transcricao")
            return None

        logger.info("[Voice] Transcricao: %s", text)

        if self._on_transcription:
            try:
                self._on_transcription(text)
            except Exception as e:
                logger.error("[Voice] Erro no callback: %s", e)

        if self._sio and self._active_sid:
            try:
                asyncio.run_coroutine_threadsafe(
                    self._sio.emit("voice_transcription", {
                        "text": text,
                        "audio_path": path,
                    }, room=self._active_sid),
                    self._get_event_loop(),
                )
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

        return text

    # ─── TTS ───────────────────────────────────────────────

    async def speak(self, text: str, voice: Optional[str] = None,
                    socket_sid: Optional[str] = None) -> Optional[bytes]:
        """Synthesize speech and stream to socket client."""
        if self._is_speaking.is_set():
            logger.warning("[Voice] Ja esta falando")
            return None

        self._is_speaking.set()
        try:
            audio_data = await self._speaker.speak(
                text, voice=voice, sid=socket_sid or self._active_sid, sio=self._sio
            )
            if audio_data:
                self._file_manager.save_tts(audio_data)
            return audio_data
        finally:
            self._is_speaking.clear()

    # ─── Transcription ─────────────────────────────────────

    def transcribe(self, audio_bytes: bytes, language: Optional[str] = None) -> str:
        """Transcribe audio bytes to text using Whisper/Google."""
        return self._transcriber.transcribe(audio_bytes, language)

    def transcribe_file(self, path: str, language: Optional[str] = None) -> Optional[str]:
        """Transcribe an audio file."""
        audio_bytes = AudioFileManager.read_wav(path)
        if audio_bytes:
            return self.transcribe(audio_bytes, language)
        return None

    # ─── Voice Management ──────────────────────────────────

    def get_available_voices(self) -> List[Dict[str, Any]]:
        return self._speaker.get_available_voices()

    def get_voices_by_lang(self, lang: str = "pt") -> List[Dict[str, Any]]:
        all_voices = self.get_available_voices()
        return [v for v in all_voices if v.get("lang", "").startswith(lang)]

    # ─── Socket.IO Integration ─────────────────────────────

    def attach_socketio(self, sio: Any):
        """Attach Socket.IO server for real-time streaming."""
        self._sio = sio
        self._register_handlers()
        logger.info("[Voice] Socket.IO handlers registrados")

    def _register_handlers(self):
        sio = self._sio
        if not sio:
            return

        @sio.on("voice_start_recording")
        async def handle_start_recording(sid, data=None):
            logger.info("[Voice Socket] start_recording sid=%s", sid)
            success = self.start_recording(socket_sid=sid)
            await sio.emit("voice_recording_status", {
                "recording": success,
                "sid": sid,
            }, room=sid)

        @sio.on("voice_stop_recording")
        async def handle_stop_recording(sid, data=None):
            logger.info("[Voice Socket] stop_recording sid=%s", sid)
            text = self.stop_recording()
            await sio.emit("voice_recording_status", {
                "recording": False,
                "transcription": text or "",
            }, room=sid)

        @sio.on("voice_speak")
        async def handle_speak(sid, data):
            text = (data or {}).get("text", "")
            voice = (data or {}).get("voice")
            if not text:
                return
            logger.info("[Voice Socket] speak sid=%s len=%d", sid, len(text))
            await self.speak(text, voice=voice, socket_sid=sid)

        @sio.on("voice_get_voices")
        async def handle_get_voices(sid, data=None):
            voices = self.get_available_voices()
            await sio.emit("voice_voices_list", {"voices": voices}, room=sid)

        @sio.on("voice_transcribe_file")
        async def handle_transcribe_file(sid, data):
            path = (data or {}).get("path", "")
            lang = (data or {}).get("language")
            if not path or not os.path.exists(path):
                await sio.emit("voice_transcription", {
                    "error": "Arquivo nao encontrado",
                }, room=sid)
                return
            text = self.transcribe_file(path, lang)
            await sio.emit("voice_transcription", {
                "text": text or "",
                "path": path,
            }, room=sid)

        @sio.on("voice_list_recordings")
        async def handle_list_recordings(sid, data=None):
            recordings = self._file_manager.list_recordings()
            await sio.emit("voice_recordings_list", {"recordings": recordings}, room=sid)

        @sio.on("voice_delete_recording")
        async def handle_delete_recording(sid, data):
            name = (data or {}).get("name", "")
            deleted = self._file_manager.delete(name)
            await sio.emit("voice_delete_status", {"deleted": deleted, "name": name}, room=sid)

        @sio.on("voice_cleanup")
        async def handle_cleanup(sid, data=None):
            max_age = (data or {}).get("max_age_hours", 24)
            self._file_manager.cleanup_old(max_age_hours=max_age)
            await sio.emit("voice_cleanup_status", {"cleaned": True}, room=sid)

    # ─── Audio Files ───────────────────────────────────────

    def list_recordings(self) -> List[Dict[str, Any]]:
        return self._file_manager.list_recordings()

    def list_tts_files(self) -> List[Dict[str, Any]]:
        return self._file_manager.list_tts()

    def delete_audio(self, name: str) -> bool:
        return self._file_manager.delete(name)

    def cleanup_old(self, max_age_hours: int = 24):
        self._file_manager.cleanup_old(max_age_hours)

    def get_recording_path(self, name: str) -> Optional[str]:
        return self._file_manager.get_path(name)

    # ─── Status ────────────────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        return {
            "recording": self._recorder.is_recording,
            "speaking": self._is_speaking.is_set(),
            "stt_mode": self._transcriber._mode,
            "tts_mode": self._speaker._mode,
            "vad_mode": self._vad._mode,
            "recordings_count": len(self._file_manager.list_recordings()),
            "tts_count": len(self._file_manager.list_tts()),
        }

    # ─── Internal ──────────────────────────────────────────

    def _get_event_loop(self):
        try:
            return asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            return loop

    def _cleanup_loop(self):
        while True:
            time.sleep(3600)
            try:
                self._file_manager.cleanup_old(max_age_hours=24)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)


# ─── Singleton Instance ───────────────────────────────────────
voice_stream = VoiceStreamManager()