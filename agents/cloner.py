import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import urllib.request
import urllib.parse
import shutil
import re
from pathlib import Path

from core import config
from agents.base_agent import BaseAgent
from tools.tools import call_tool


class ClonerAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="Clonador",
            role="Mestre de Clonagem",
            description="Clona arquivos, imagens, vídeos, sites inteiros, extrai mídia de qualquer fonte"
        )
        self.capabilities = [
            "clone_file", "clone_image", "clone_video", "clone_site",
            "extract_media", "download_url", "copy_directory",
            "backup", "mirror", "capture_screen"
        ]
        self.clones_dir = os.path.join(config.WORKSPACE_DIR, "clones")
        os.makedirs(self.clones_dir, exist_ok=True)

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "cloning")
        description = task.get("description", "")
        params = task.get("params", {})

        handlers = {
            "cloning": self._clone_generic,
            "clone_file": self._clone_file,
            "clone_image": self._clone_image,
            "clone_video": self._clone_video,
            "clone_site": self._clone_site,
            "extraction": self._extract_media,
            "download_url": self._download_url,
            "backup": self._backup,
            "mirror": self._mirror,
        }

        handler = handlers.get(task_type, self._clone_generic)
        return handler(description, params)

    def _clone_generic(self, description: str, params: dict) -> dict:
        source = params.get("source", "")
        dest = params.get("dest", "")

        # STEP 1: Try to find source from params or description
        if not source:
            words = description.split()
            for word in words:
                w = word.strip(".,\"'()[]:")
                if w.startswith(("http://", "https://", "www.", "git@", "gh:")):
                    source = w
                    break
                if "/" in w and "." in w and not w.startswith(("http://", "https://")):
                    # Could be user/repo format
                    if w.count("/") == 1 and not w.startswith(("c:", "C:", "d:", "D:")):
                        source = "https://github.com/" + w
                        break
                if w.endswith((".git")):
                    source = w if w.startswith("http") else "https://github.com/" + w
                    break

        if not source:
            gh_match = re.search(r'github\.com[/:][\w.-]+/[\w.-]+', description)
            if gh_match:
                source = "https://" + gh_match.group(0)
                if not source.endswith('.git'):
                    source += '.git'

        # STEP 2: If "github" is mentioned but no URL found, SEARCH github first
        if not source and ('github' in description.lower() or 'git' in description.lower()):
            search_results = self._search_github_repos(description)
            if search_results.get("success") and search_results.get("results"):
                best = search_results["results"][0]
                source = best.get("clone_url", "")
                if not source:
                    source = f"https://github.com/{best['name']}.git"

        if not source:
            return {"success": False, "error": "Nenhuma fonte especificada para clonagem"}

        # STEP 3: Block invalid local paths that look like drive letters
        if os.path.exists(source):
            abs_path = os.path.abspath(source)
            # Only clone project-adjacent paths, not random system paths
            project_dir = os.path.abspath(config.BASE_DIR)
            if abs_path.startswith(project_dir) or 'workspace' in abs_path or 'clones' in abs_path:
                return self._clone_file(description, {"source": source, "dest": dest})
            else:
                return {"success": False, "error": f"Caminho '{source}' nao e um repositorio valido. Procure no GitHub primeiro."}

        # STEP 4: Git clone
        git_patterns = ["github.com", "gitlab.com", "bitbucket.org", ".git", "git@"]
        if any(p in source for p in git_patterns):
            import subprocess
            try:
                if not dest:
                    repo_name = source.rstrip('/').split('/')[-1]
                    if repo_name.endswith('.git'):
                        repo_name = repo_name[:-4]
                    dest = os.path.join(config.CLONES_DIR, repo_name)
                os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
                timeout = getattr(config, 'GIT_CLONE_TIMEOUT', 300)
                proc = subprocess.run(['git', 'clone', '--depth', '1', source, dest],
                                     capture_output=True, text=True, timeout=timeout)
                if proc.returncode == 0 or "already exists" in proc.stderr:
                    return {"success": True, "message": f"Repositorio clonado: {source} -> {dest}", "source": source, "dest": dest, "is_dir": True}
                return {"success": False, "error": f"Falha ao clonar git: {proc.stderr[:300]}"}
            except FileNotFoundError:
                return {"success": False, "error": "Git nao instalado."}
            except Exception as e:
                return {"success": False, "error": f"Erro git clone: {str(e)}"}

        if source.startswith("http://") or source.startswith("https://"):
            if any(ext in source.lower() for ext in [".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"]):
                return self._clone_image(description, {"url": source, "dest": dest})
            elif any(ext in source.lower() for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]):
                return self._clone_video(description, {"url": source, "dest": dest})
            return self._clone_site(description, {"url": source, "dest": dest})

        return {"success": False, "error": f"Nao foi possivel determinar como clonar: {source}"}

    def _search_github_repos(self, query: str) -> dict:
        """Search GitHub for repositories matching the query."""
        # Extract meaningful search terms from the description
        clean = re.sub(r'(clone|clonar|baixar|download|github|git|repositorio|melhor|para|pasta|c:[\w]*)', '', query, flags=re.IGNORECASE)
        clean = clean.replace(':', ' ').replace('  ', ' ').strip()
        if not clean or len(clean) < 3:
            clean = query[:50]
        try:
            from tools.tools import call_tool
            return call_tool("github_search", query=clean)
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _clone_file(self, description: str, params: dict) -> dict:
        source = params.get("source", "")
        dest = params.get("dest", "")

        if not source or not os.path.exists(source):
            return {"success": False, "error": f"Fonte não encontrada: {source}"}

        if not dest:
            base_name = os.path.basename(source)
            name, ext = os.path.splitext(base_name)
            dest = os.path.join(self.clones_dir, f"{name}_clone_{int(time.time())}{ext}")

        os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)

        try:
            if os.path.isdir(source):
                shutil.copytree(source, dest, dirs_exist_ok=True)
                return {
                    "success": True,
                    "message": f"Diretório clonado: {source} -> {dest}",
                    "source": source,
                    "dest": dest,
                    "is_dir": True,
                    "size": self._get_dir_size(dest)
                }
            else:
                shutil.copy2(source, dest)
                file_size = os.path.getsize(dest)
                return {
                    "success": True,
                    "message": f"Arquivo clonado: {source} -> {dest}",
                    "source": source,
                    "dest": dest,
                    "is_dir": False,
                    "size_bytes": file_size,
                    "size_display": self._format_size(file_size)
                }
        except Exception as e:
            return {"success": False, "error": f"Erro ao clonar: {str(e)}"}

    def _clone_image(self, description: str, params: dict) -> dict:
        url = params.get("url", "")
        source = params.get("source", "")
        dest = params.get("dest", "")

        target_url = url or source
        if not target_url:
            return {"success": False, "error": "URL da imagem não fornecida"}

        if not dest:
            parsed = urllib.parse.urlparse(target_url)
            path = parsed.path
            filename = os.path.basename(path) or f"image_{int(time.time())}.jpg"
            dest = os.path.join(self.clones_dir, filename)

        try:
            os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
            urllib.request.urlretrieve(target_url, dest)
            file_size = os.path.getsize(dest)
            return {
                "success": True,
                "message": f"Imagem clonada: {target_url} -> {dest}",
                "url": target_url,
                "dest": dest,
                "size_bytes": file_size,
                "size_display": self._format_size(file_size),
                "filepath": dest
            }
        except Exception as e:
            return {"success": False, "error": f"Erro ao clonar imagem: {str(e)}"}

    def _clone_video(self, description: str, params: dict) -> dict:
        url = params.get("url", "")
        source = params.get("source", "")
        dest = params.get("dest", "")

        target_url = url or source
        if not target_url:
            return {"success": False, "error": "URL do vídeo não fornecida"}

        if not dest:
            parsed = urllib.parse.urlparse(target_url)
            path = parsed.path
            filename = os.path.basename(path) or f"video_{int(time.time())}.mp4"
            dest = os.path.join(self.clones_dir, filename)

        try:
            os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)

            if shutil.which("ffmpeg"):
                import subprocess
                cmd = ["ffmpeg", "-i", target_url, "-c", "copy", dest, "-y"]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if proc.returncode == 0:
                    file_size = os.path.getsize(dest)
                    return {
                        "success": True,
                        "message": f"Vídeo clonado via ffmpeg: {target_url}",
                        "url": target_url,
                        "dest": dest,
                        "size_bytes": file_size,
                        "size_display": self._format_size(file_size),
                        "method": "ffmpeg"
                    }

            urllib.request.urlretrieve(target_url, dest)
            file_size = os.path.getsize(dest)
            return {
                "success": True,
                "message": f"Vídeo clonado: {target_url}",
                "url": target_url,
                "dest": dest,
                "size_bytes": file_size,
                "size_display": self._format_size(file_size),
                "method": "direct"
            }
        except Exception as e:
            return {"success": False, "error": f"Erro ao clonar vídeo: {str(e)}"}

    def _clone_site(self, description: str, params: dict) -> dict:
        url = params.get("url", "")
        dest = params.get("dest", "")

        if not url:
            return {"success": False, "error": "URL do site não fornecida"}

        parsed = urllib.parse.urlparse(url)
        domain = parsed.netloc or "site"
        site_dir = dest or os.path.join(self.clones_dir, f"site_{domain}_{int(time.time())}")
        os.makedirs(site_dir, exist_ok=True)

        results = []
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                html = response.read().decode("utf-8", errors="replace")

            index_path = os.path.join(site_dir, "index.html")
            with open(index_path, "w", encoding="utf-8") as f:
                f.write(html)

            results.append(f"index.html ({len(html)} chars)")

            url_pattern = re.compile(r'(src|href)=["\'](.*?)["\']')
            asset_urls = []
            for match in url_pattern.finditer(html):
                asset_url = match.group(2)
                if asset_url.startswith("http://") or asset_url.startswith("https://"):
                    asset_urls.append(asset_url)
                elif asset_url.startswith("//"):
                    asset_urls.append("https:" + asset_url)

            assets_dir = os.path.join(site_dir, "assets")
            os.makedirs(assets_dir, exist_ok=True)

            for asset_url in asset_urls[:20]:
                try:
                    req2 = urllib.request.Request(
                        asset_url,
                        headers={"User-Agent": "Mozilla/5.0"}
                    )
                    with urllib.request.urlopen(req2, timeout=10) as resp:
                        data = resp.read()

                    parsed_asset = urllib.parse.urlparse(asset_url)
                    asset_name = os.path.basename(parsed_asset.path) or f"asset_{len(results)}"
                    asset_path = os.path.join(assets_dir, asset_name)

                    with open(asset_path, "wb") as f:
                        f.write(data)

                    results.append(f"assets/{asset_name} ({self._format_size(len(data))})")
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

            return {
                "success": True,
                "message": f"Site clonado: {url} -> {site_dir}",
                "url": url,
                "dest": site_dir,
                "files_count": len(results),
                "files": results,
                "html_size": len(html)
            }
        except Exception as e:
            return {"success": False, "error": f"Erro ao clonar site: {str(e)}"}

    def _extract_media(self, description: str, params: dict) -> dict:
        source = params.get("source", "")
        dest = params.get("dest", "")

        if not source:
            return {"success": False, "error": "Nenhuma fonte para extrair mídia"}

        if not dest:
            base = os.path.basename(source)
            name = os.path.splitext(base)[0]
            dest = os.path.join(self.clones_dir, f"extracted_{name}_{int(time.time())}")
            os.makedirs(dest, exist_ok=True)

        if os.path.isfile(source):
            dest_path = os.path.join(dest, os.path.basename(source))
            shutil.copy2(source, dest_path)
            return {
                "success": True,
                "message": f"Mídia extraída: {source} -> {dest_path}",
                "source": source,
                "dest": dest_path
            }
        elif os.path.isdir(source):
            total = 0
            for root, dirs, files in os.walk(source):
                for fname in files:
                    src_file = os.path.join(root, fname)
                    rel_path = os.path.relpath(src_file, source)
                    dst_file = os.path.join(dest, rel_path)
                    os.makedirs(os.path.dirname(dst_file), exist_ok=True)
                    shutil.copy2(src_file, dst_file)
                    total += 1
            return {
                "success": True,
                "message": f"Diretório extraído: {source} -> {dest}",
                "files_count": total
            }

        return {"success": False, "error": f"Fonte inválida: {source}"}

    def _download_url(self, description: str, params: dict) -> dict:
        url = params.get("url", "")
        dest = params.get("dest", "")

        if not url:
            return {"success": False, "error": "URL não fornecida"}

        if not dest:
            parsed = urllib.parse.urlparse(url)
            filename = os.path.basename(parsed.path) or f"download_{int(time.time())}"
            dest = os.path.join(self.clones_dir, filename)

        try:
            os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
            urllib.request.urlretrieve(url, dest)
            file_size = os.path.getsize(dest)
            return {
                "success": True,
                "message": f"Download concluído: {url} -> {dest}",
                "url": url,
                "dest": dest,
                "size_bytes": file_size,
                "size_display": self._format_size(file_size)
            }
        except Exception as e:
            return {"success": False, "error": f"Erro no download: {str(e)}"}

    def _backup(self, description: str, params: dict) -> dict:
        source = params.get("source", config.WORKSPACE_DIR)
        dest = params.get("dest", "")

        if not dest:
            backup_name = f"backup_{int(time.time())}"
            dest = os.path.join(self.clones_dir, backup_name)

        try:
            if os.path.isdir(source):
                shutil.copytree(source, dest, dirs_exist_ok=True)
                size = self._get_dir_size(dest)
                return {
                    "success": True,
                    "message": f"Backup criado: {source} -> {dest}",
                    "source": source,
                    "dest": dest,
                    "size_display": self._format_size(size)
                }
            else:
                shutil.copy2(source, dest)
                return {
                    "success": True,
                    "message": f"Backup criado: {source} -> {dest}",
                    "source": source,
                    "dest": dest
                }
        except Exception as e:
            return {"success": False, "error": f"Erro no backup: {str(e)}"}

    def _mirror(self, description: str, params: dict) -> dict:
        return self._clone_site(description, params)

    def _get_dir_size(self, path: str) -> int:
        total = 0
        for entry in os.scandir(path):
            if entry.is_file():
                total += entry.stat().st_size
            elif entry.is_dir():
                total += self._get_dir_size(entry.path)
        return total

    def _format_size(self, bytes_val: int) -> str:
        for unit in ["B", "KB", "MB", "GB"]:
            if bytes_val < 1024:
                return f"{bytes_val:.1f} {unit}"
            bytes_val /= 1024
        return f"{bytes_val:.1f} TB"