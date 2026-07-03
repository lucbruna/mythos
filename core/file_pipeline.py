"""
File Pipeline - Auto-process uploaded files through agents.
"""
import os, json, time, logging, threading
from core import config

_logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    '.py': 'code', '.js': 'code', '.ts': 'code', '.html': 'code', '.css': 'code',
    '.md': 'text', '.txt': 'text', '.json': 'data', '.yaml': 'data', '.yml': 'data',
    '.csv': 'data', '.xml': 'data', '.sql': 'code',
    '.pdf': 'document', '.docx': 'document',
    '.png': 'image', '.jpg': 'image', '.jpeg': 'image', '.webp': 'image', '.gif': 'image',
    '.mp3': 'audio', '.wav': 'audio',
    '.zip': 'archive', '.tar': 'archive', '.gz': 'archive',
}

class FilePipeline:
    def __init__(self) -> None:
        self._history = []
        self._lock = threading.Lock()
        self._upload_dir = os.path.join(config.DATA_DIR, "uploads")
        os.makedirs(self._upload_dir, exist_ok=True)

    def process(self, filepath: str, agent=None) -> dict:
        """Process an uploaded file and return analysis."""
        ext = os.path.splitext(filepath)[1].lower()
        category = SUPPORTED_EXTENSIONS.get(ext, 'unknown')
        filename = os.path.basename(filepath)
        size_kb = round(os.path.getsize(filepath) / 1024, 1)

        result = {
            "filename": filename, "category": category, "size_kb": size_kb,
            "summary": "", "content_preview": "", "suggested_agent": "",
        }

        if category == 'code':
            with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read(50000)
            result["content_preview"] = content[:1000]
            result["suggested_agent"] = "Codificador"
            lines = content.count('\n')
            result["summary"] = f"Arquivo de código ({ext}) com {lines} linhas, {size_kb}KB"

        elif category == 'text':
            with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read(50000)
            result["content_preview"] = content[:1000]
            result["suggested_agent"] = "Analisador"
            words = len(content.split())
            result["summary"] = f"Documento texto com ~{words} palavras, {size_kb}KB"

        elif category == 'document':
            result["suggested_agent"] = "WebScraper"
            result["summary"] = f"Documento ({ext}) com {size_kb}KB. Use OCR/extração de texto."
            try:
                if ext == '.pdf':
                    import subprocess
                    result["summary"] += " PDF detectado."
            except Exception as e: __logger.error("PDF processing error: %s", e)

        elif category == 'image':
            result["suggested_agent"] = "Criador"
            result["summary"] = f"Imagem ({ext}) com {size_kb}KB"
            try:
                from PIL import Image
                img = Image.open(filepath)
                result["summary"] = f"Imagem {img.size[0]}x{img.size[1]}px, {img.mode}, {size_kb}KB"
            except Exception as e: __logger.error("Image processing error: %s", e)

        elif category == 'archive':
            result["suggested_agent"] = "Clonador"
            import zipfile
            try:
                with zipfile.ZipFile(filepath) as z:
                    result["summary"] = f"Arquivo ZIP com {len(z.namelist())} arquivos"
            except Exception as e: __logger.error("Archive processing error: %s", e)

        else:
            result["suggested_agent"] = "Analisador"
            result["summary"] = f"Arquivo {ext} com {size_kb}KB"

        with self._lock:
            self._history.append({
                "filename": filename, "category": category,
                "size_kb": size_kb, "timestamp": time.time(),
                "summary": result["summary"]
            })

        return result

    def get_history(self, limit=20) -> list:
        with self._lock:
            return list(self._history)[-limit:]

file_pipeline = FilePipeline()