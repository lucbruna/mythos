"""
Voice I/O - Speech-to-Text and Text-to-Speech.
"""
import os, io, tempfile, threading, time
import logging
logger = logging.getLogger(__name__)
from core import config

class VoiceIO:
    def __init__(self) -> None:
        self._stt_engine = None
        self._tts_engine = None
        self._lock = threading.Lock()

    def stt(self, audio_path: str) -> str:
        """Speech-to-Text: transcribe audio file to text."""
        try:
            import speech_recognition as sr
            r = sr.Recognizer()
            with sr.AudioFile(audio_path) as source:
                audio = r.record(source)
            try:
                return r.recognize_google(audio, language='pt-BR')
            except sr.UnknownValueError:
                return "[Não entendi o áudio]"
            except sr.RequestError:
                return "[Erro no serviço de STT]"
        except ImportError:
            try:
                import whisper
                model = whisper.load_model("tiny")
                result = model.transcribe(audio_path, language='pt')
                return result["text"].strip()
            except ImportError:
                return "[STT indisponível: instale speech_recognition ou openai-whisper]"
        except Exception as e:
            return f"[Erro STT: {e}]"

    def tts(self, text: str, output_path: str = None) -> str:
        """Text-to-Speech: generate audio file from text."""
        if output_path is None:
            output_path = os.path.join(tempfile.gettempdir(), f"tts_{int(time.time())}.mp3")

        try:
            import edge_tts
            import asyncio
            async def _run():
                communicate = edge_tts.Communicate(text, "pt-BR-AntonioNeural")
                await communicate.save(output_path)
            asyncio.run(_run())
            return output_path
        except ImportError:
            logger.debug("except ImportError (optional dep missing)")

        try:
            import pyttsx3
            engine = pyttsx3.init()
            wav_path = output_path.replace('.mp3', '.wav')
            engine.save_to_file(text, wav_path)
            engine.runAndWait()
            return wav_path
        except ImportError:
            return ""

    def is_stt_available(self) -> bool:
        try:
            import speech_recognition
            return True
        except ImportError:
            try:
                import whisper
                return True
            except ImportError:
                return False

    def is_tts_available(self) -> bool:
        try:
            import edge_tts
            return True
        except ImportError:
            try:
                import pyttsx3
                return True
            except ImportError:
                return False

voice = VoiceIO()