"""
╔══════════════════════════════════════════════════════════════╗
║          CODER AGENT - LLM-Powered Software Engineer         ║
╚══════════════════════════════════════════════════════════════╝

Gera código real usando LLM, depura automaticamente com análise
de erros, e refatora código com inteligência.
"""

import os
import json
import time
import logging
from typing import Optional, Dict, Any, List

from core import config
from agents.base_agent import BaseAgent
from tools.tools import call_tool

logger = logging.getLogger(__name__)


class CoderAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="Codificador",
            role="Engenheiro de Software",
            description="Gera código profissional com IA, depura automaticamente erros, refatora e otimiza"
        )
        self.capabilities = [
            "coding", "debug", "refactor", "web_dev", "api",
            "script", "automation", "database", "algorithm",
            "testing", "optimization"
        ]
        self.supported_languages = [
            "python", "javascript", "typescript", "html", "css",
            "bash", "powershell", "sql", "json", "yaml", "markdown"
        ]
        self.max_debug_rounds = 3  # Multi-round debugging

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "coding")
        description = task.get("description", "")
        params = task.get("params", {})

        # Real LLM analysis of the task
        plan = self.think_json(
            f"Analise esta tarefa de código e produza um plano JSON com: "
            f"language, approach, file, code_preview (primeiras 3 linhas).\n"
            f"Tarefa: {description}\nTipo: {task_type}",
            context=f"Linguagens suportadas: {', '.join(self.supported_languages)}"
        )

        if plan and isinstance(plan, dict):
            params.setdefault("language", plan.get("language", params.get("language", "python")))
            params.setdefault("filename", plan.get("file", params.get("filename", f"script_{int(time.time())}.py")))

        # Route to specialized handler
        if task_type in ("coding", "general"):
            return self._handle_coding(description, params)
        elif task_type == "debug":
            return self._handle_debug_real(description, params)
        elif task_type == "web_dev":
            return self._handle_web_dev(description, params)
        elif task_type == "refactor":
            return self._handle_refactor_real(description, params)
        elif task_type == "website":
            return self._handle_website(description, params)
        else:
            return self._handle_coding(description, params)

    # ═══════════════════════════════════════════════════════════
    #  LLM-POWERED CODE GENERATION
    # ═══════════════════════════════════════════════════════════

    def _handle_coding(self, description: str, params: dict) -> dict:
        """
        Gera código real usando LLM.
        Se code não for fornecido, usa LLM para gerar baseado na descrição.
        """
        code = params.get("code", "")
        language = params.get("language", "python")
        filename = params.get("filename", f"script_{int(time.time())}.py")
        input_data = params.get("input_data", "")

        # LLM-powered code generation when no code provided
        if not code or code.strip() == "":
            if self.on_status:
                self.on_status("🧠 Gerando código com IA...")

            system_prompt = (
                f"Você é um engenheiro de software sênior. Gere código {language} "
                f"profissional, moderno e bem documentado. "
                f"Inclua type hints, docstrings, e tratamento de erros adequado. "
                f"Responda APENAS com o código, sem explicações."
            )
            if input_data:
                system_prompt += f"\n\nDados de entrada disponíveis:\n{input_data[:2000]}"

            code = self.think(
                prompt=f"Gere código {language} para: {description}\n\n"
                       f"Regras:\n"
                       f"- Código completo e funcional\n"
                       f"- Type hints e docstrings\n"
                       f"- Tratamento de erros (try/except)\n"
                       f"- Moderno {language} (3.10+ para Python)\n"
                       f"- SAIA APENAS o código, sem markdown ou explicações",
                context=system_prompt,
                task_type="coding",
                max_tokens=4096,
                temperature=0.3,
            )

            if not code or len(code.strip()) < 10:
                code = f"# Código para: {description}\n# Linguagem: {language}\n# Falha na geração via LLM\npass\n"

            # Clean markdown code blocks from LLM output
            code = self._clean_code_output(code, language)

        # Save to file
        filepath = os.path.join(config.WORKSPACE_DIR, filename)
        result = call_tool("write_file", path=filepath, content=code)

        if result.get("success") and language == "python":
            if self.on_status:
                self.on_status("⚡ Executando código gerado...")

            exec_result = call_tool("execute_python", code=code)
            result["execution"] = exec_result
            result["filepath"] = filepath
            result["code_length"] = len(code)

            # Self-healing: if execution failed, try to auto-fix
            if exec_result.get("error") and self.max_debug_rounds > 0:
                if self.on_status:
                    self.on_status("🔧 Erro na execução. Tentando corrigir automaticamente...")
                fixed = self._auto_fix_code(description, code, exec_result["error"], language)
                if fixed.get("success") and fixed.get("fixed_code"):
                    fixed_code = fixed["fixed_code"]
                    result["auto_fixed"] = True
                    result["fixed_code"] = fixed_code
                    result["diff"] = self._compute_diff(code, fixed_code)
                    # Verify fixed code executes
                    fixed_exec = call_tool("execute_python", code=fixed_code)
                    result["fixed_execution"] = fixed_exec
                    # Save fixed version
                    call_tool("write_file", path=filepath, content=fixed_code)

        elif result.get("success") and language == "javascript":
            exec_result = call_tool("execute_javascript", code=code)
            result["execution"] = exec_result

        return result

    # ═══════════════════════════════════════════════════════════
    #  REAL DEBUG WITH LLM ERROR ANALYSIS
    # ═══════════════════════════════════════════════════════════

    def _handle_debug_real(self, description: str, params: dict) -> dict:
        """
        Debug automático real:
        1. Executa o código
        2. Se erro, usa LLM para analisar o erro
        3. LLM gera correção
        4. Executa código corrigido
        5. Repete até N tentativas ou sucesso
        """
        code = params.get("code", "")
        error = params.get("error", "")
        language = params.get("language", "python")

        if not code:
            return {"success": False, "error": "Nenhum código fornecido para debug"}

        # Step 1: Execute original code
        if not error:
            exec_fn = call_tool("execute_python", code=code) if language == "python" else call_tool("execute_javascript", code=code)
            error = exec_fn.get("error", "")
            first_output = exec_fn.get("output", "")
        else:
            exec_fn = {"error": error, "output": ""}
            first_output = ""

        if not error:
            return {
                "success": True,
                "message": "✅ Código executou sem erros!",
                "output": first_output or exec_fn.get("output", ""),
                "execution": exec_fn,
                "rounds": 0,
            }

        # Step 2: Multi-round LLM-powered debugging
        debug_history = [{
            "round": 0,
            "error": error,
            "action": "original_execution",
        }]

        fixed_code = code
        last_error = error
        all_errors = [error]

        for round_num in range(1, self.max_debug_rounds + 1):
            if self.on_status:
                self.on_status(f"🔧 Debug round {round_num}/{self.max_debug_rounds}...")

            # Use LLM to analyze error and generate fix
            fix_result = self._llm_debug(fixed_code, last_error, language, description, debug_history)

            if not fix_result.get("fixed_code"):
                debug_history.append({
                    "round": round_num,
                    "error": last_error,
                    "action": "llm_failed",
                })
                break

            fixed_code = fix_result["fixed_code"]

            # Execute fixed code
            exec_result = call_tool("execute_python", code=fixed_code)

            debug_history.append({
                "round": round_num,
                "error_analyzed": fix_result.get("analysis", ""),
                "fix_applied": fix_result.get("fix_description", ""),
                "execution_result": {
                    "output": exec_result.get("output", ""),
                    "error": exec_result.get("error", ""),
                }
            })

            if not exec_result.get("error"):
                # SUCCESS! Code fixed.
                if self.on_status:
                    self.on_status(f"✅ Código corrigido em {round_num} tentativa(s)!")

                filepath = os.path.join(config.WORKSPACE_DIR, f"fixed_script_{int(time.time())}.py")
                call_tool("write_file", path=filepath, content=fixed_code)

                # Store the successful fix in learning system
                self._store_debug_success(description, code, fixed_code, debug_history)

                return {
                    "success": True,
                    "message": f"✅ Código corrigido em {round_num} rodada(s)!",
                    "original_code": code,
                    "fixed_code": fixed_code,
                    "filepath": filepath,
                    "execution": exec_result,
                    "debug_history": debug_history,
                    "total_rounds": round_num,
                    "diff": self._compute_diff(code, fixed_code),
                }

            last_error = exec_result["error"]
            all_errors.append(last_error)

        # Failed all rounds
        return {
            "success": False,
            "message": f"❌ Não foi possível corrigir após {self.max_debug_rounds} tentativas.",
            "original_code": code,
            "last_attempt": fixed_code,
            "all_errors": all_errors,
            "debug_history": debug_history,
            "total_rounds": self.max_debug_rounds,
        }

    def _llm_debug(self, code: str, error: str, language: str,
                    description: str, history: List[Dict]) -> Dict:
        """
        Usa LLM para analisar um erro e gerar código corrigido.
        """
        history_text = ""
        if len(history) > 1:
            history_text = "\n## Histórico de tentativas anteriores:\n"
            for h in history[1:]:  # Skip round 0 (original)
                history_text += f"- Round {h['round']}: {h.get('fix_applied', 'Tentativa')}\n"
                if h.get('execution_result', {}).get('error'):
                    history_text += f"  → Novo erro: {h['execution_result']['error'][:200]}\n"

        prompt = (
            f"Analise o erro abaixo e corrija o código.\n\n"
            f"## Descrição:\n{description}\n\n"
            f"## Código com erro ({language}):\n```{language}\n{code}\n```\n\n"
            f"## Erro:\n{error}\n\n"
            f"{history_text}"
            f"## Instruções:\n"
            f"1. Identifique a CAUSA RAÍZ do erro\n"
            f"2. Corrija o código\n"
            f"3. Mantenha a mesma funcionalidade\n"
            f"4. SAIA APENAS o código corrigido, sem markdown, sem explicações\n"
            f"5. NÃO use placeholders ou 'TODO' - gere código completo"
        )

        fixed_code = self.think(
            prompt=prompt,
            context=f"Linguagem: {language}\nSeu papel: Engenheiro de Software Sênior",
            task_type="coding",
            max_tokens=4096,
            temperature=0.3,
        )

        if not fixed_code or len(fixed_code.strip()) < 10:
            return {"fixed_code": None, "analysis": "LLM não gerou código válido"}

        fixed_code = self._clean_code_output(fixed_code, language)

        # Extract the LLM's analysis from the raw response before cleanup
        analysis = self.think(
            prompt=f"Explique em 1 frase curta qual era o erro no código {language} abaixo:\n```\n{code}\n```\nErro: {error}",
            context="Seja conciso, máximo 100 caracteres",
            max_tokens=100,
            temperature=0.2,
        )
        fix_desc = analysis[:200] if analysis else "Correção automática"

        return {
            "fixed_code": fixed_code,
            "analysis": analysis[:500] if analysis else "",
            "fix_description": fix_desc,
        }

    def _store_debug_success(self, description: str, original: str,
                              fixed: str, history: List):
        """Store successful debug in learning system."""
        try:
            from core.learning import learning
            error_type = ""
            for h in history:
                if h.get("round") == 0 and "error" in h:
                    error_text = h["error"]
                    if "SyntaxError" in error_text:
                        error_type = "SyntaxError"
                    elif "NameError" in error_text:
                        error_type = "NameError"
                    elif "TypeError" in error_text:
                        error_type = "TypeError"
                    elif "IndexError" in error_text:
                        error_type = "IndexError"
                    elif "KeyError" in error_text:
                        error_type = "KeyError"
                    elif "ValueError" in error_text:
                        error_type = "ValueError"
                    elif "AttributeError" in error_text:
                        error_type = "AttributeError"
                    elif "ImportError" in error_text:
                        error_type = "ImportError"
                    elif "ZeroDivisionError" in error_text:
                        error_type = "ZeroDivisionError"
                    break

            learning.learn_from_interaction(
                user_message=f"[Debug] {error_type}: {description[:100]}",
                assistant_response=f"Erro corrigido: {history[-1].get('fix_applied', 'Auto-fix')}",
                tool_calls=[{"tool": "execute_python", "params": {"code": fixed[:200]}}],
                tool_results=[json.dumps({"success": True, "error": None})],
            )
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    # ═══════════════════════════════════════════════════════════
    #  REAL LLM-POWERED REFACTORING
    # ═══════════════════════════════════════════════════════════

    def _handle_refactor_real(self, description: str, params: dict) -> dict:
        """Refatora código usando LLM para melhorar qualidade."""
        code = params.get("code", "")
        target = params.get("target", "")
        language = params.get("language", "python")

        if not code:
            return {"success": False, "error": "Nenhum código para refatorar"}

        if self.on_status:
            self.on_status("🔄 Refatorando código com IA...")

        prompt = (
            f"Refatore o código {language} abaixo:\n\n"
            f"```{language}\n{code}\n```\n\n"
        )
        if target:
            prompt += f"Foco: {target}\n\n"

        prompt += (
            f"## Regras de refatoração:\n"
            f"1. Mantenha a MESMA funcionalidade\n"
            f"2. Melhore legibilidade (nomes, estrutura)\n"
            f"3. Adicione type hints e docstrings\n"
            f"4. Extraia funções repetitivas\n"
            f"5. Tratamento de erros adequado\n"
            f"6. SAIA APENAS o código refatorado, sem markdown"
        )

        refactored = self.think(
            prompt=prompt,
            context=f"Linguagem: {language}\nSeu papel: Arquiteto de Software Sênior",
            task_type="coding",
            max_tokens=8192,
            temperature=0.3,
        )

        if not refactored or len(refactored.strip()) < 10:
            # Fallback: simple line-by-line refactor
            return self._handle_refactor_fallback(code, target, language)

        refactored = self._clean_code_output(refactored, language)

        filename = f"refactored_{int(time.time())}.{self._extension(language)}"
        filepath = os.path.join(config.WORKSPACE_DIR, filename)
        result = call_tool("write_file", path=filepath, content=refactored)

        if result.get("success"):
            diff = self._compute_diff(code, refactored)
            result["original_size"] = len(code)
            result["new_size"] = len(refactored)
            result["diff"] = diff

            # Execute to verify it still works
            if language == "python":
                exec_result = call_tool("execute_python", code=refactored)
                result["execution"] = exec_result
                result["execution_passed"] = not bool(exec_result.get("error"))

            result["filepath"] = filepath
            result["message"] = f"✅ Código refatorado: {len(code)} → {len(refactored)} chars"

        return result

    def _handle_refactor_fallback(self, code: str, target: str, language: str) -> dict:
        """Fallback when LLM refactoring fails."""
        lines = code.split("\n")
        refactored = []
        for line in lines:
            stripped = line.strip()
            if target and target in stripped:
                refactored.append(f"# Refatorado: {stripped}")
            elif stripped.startswith("#"):
                refactored.append(line)
            elif stripped == "":
                refactored.append(line)
            else:
                refactored.append(line)

        refactored_code = "\n".join(refactored)
        filename = f"refactored_{int(time.time())}.py"
        filepath = os.path.join(config.WORKSPACE_DIR, filename)
        result = call_tool("write_file", path=filepath, content=refactored_code)
        result["original_size"] = len(code)
        result["new_size"] = len(refactored_code)
        result["fallback"] = True
        return result

    # ═══════════════════════════════════════════════════════════
    #  AUTO-FIX (for coding tasks that fail execution)
    # ═══════════════════════════════════════════════════════════

    def _auto_fix_code(self, description: str, code: str, error: str,
                        language: str) -> Dict:
        """Auto-fix code that failed execution."""
        result = self._llm_debug(code, error, language, description, [{
            "round": 0, "error": error, "action": "original",
        }])
        result["success"] = bool(result.get("fixed_code"))
        return result

    # ═══════════════════════════════════════════════════════════
    #  HELPERS
    # ═══════════════════════════════════════════════════════════

    def _clean_code_output(self, text: str, language: str) -> str:
        """Remove markdown code blocks from LLM output."""
        text = text.strip()

        # Remove ```python, ```javascript, etc.
        markers = [f"```{language}", "```python", "```javascript", "```typescript",
                   "```html", "```css", "```bash", "```sql", "```json", "```"]
        for m in markers:
            if m in text:
                parts = text.split(m)
                if len(parts) >= 2:
                    text = parts[1]
                    if "```" in text:
                        text = text.split("```")[0]
                    break

        # Remove leading/trailing whitespace per line
        lines = text.split("\n")
        # Remove leading empty lines
        while lines and lines[0].strip() == "":
            lines.pop(0)
        # Remove trailing empty lines
        while lines and lines[-1].strip() == "":
            lines.pop()

        return "\n".join(lines)

    def _compute_diff(self, old: str, new: str) -> str:
        """Compute a simple diff between old and new code."""
        old_lines = old.split("\n")
        new_lines = new.split("\n")

        added = len(new_lines) - len(old_lines)
        changed = sum(1 for i in range(min(len(old_lines), len(new_lines)))
                      if old_lines[i] != new_lines[i])

        parts = []
        if changed > 0:
            parts.append(f"{changed} linhas modificadas")
        if added > 0:
            parts.append(f"+{added} linhas adicionadas")
        elif added < 0:
            parts.append(f"{added} linhas removidas")

        return ", ".join(parts) if parts else "sem alterações"

    def _extension(self, language: str) -> str:
        ext_map = {
            "python": "py", "javascript": "js", "typescript": "ts",
            "html": "html", "css": "css", "bash": "sh",
            "powershell": "ps1", "sql": "sql", "json": "json",
            "yaml": "yaml", "markdown": "md",
        }
        return ext_map.get(language, "txt")

    # ─── Existing handlers (web_dev, website) kept intact ─────

    def _handle_web_dev(self, description: str, params: dict) -> dict:
        html = params.get("html", "")
        css = params.get("css", "")
        js = params.get("js", "")
        project_name = params.get("project_name", f"site_{int(time.time())}")

        project_dir = os.path.join(config.WORKSPACE_DIR, "output", "sites", project_name)
        os.makedirs(project_dir, exist_ok=True)

        results = []
        if html:
            r = call_tool("write_file",
                path=os.path.join(project_dir, "index.html"),
                content=html)
            results.append(r)
        if css:
            r = call_tool("write_file",
                path=os.path.join(project_dir, "style.css"),
                content=css)
            results.append(r)
        if js:
            r = call_tool("write_file",
                path=os.path.join(project_dir, "script.js"),
                content=js)
            results.append(r)

        return {
            "success": all(r.get("success") for r in results),
            "project_path": project_dir,
            "files": results
        }

    def _handle_website(self, description: str, params: dict) -> dict:
        site_name = params.get("name", f"site_{int(time.time())}")
        pages = params.get("pages", ["index"])
        style = params.get("style", "modern")

        site_dir = os.path.join(config.WORKSPACE_DIR, "output", "sites", site_name)
        os.makedirs(site_dir, exist_ok=True)

        results = []

        css_content = f"""/* {site_name} - Estilo: {style} */
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: 'Segoe UI', Tahoma, sans-serif;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        min-height: 100vh; color: #333; }}
.container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
header {{ background: rgba(255,255,255,0.95); padding: 20px 0;
          box-shadow: 0 2px 20px rgba(0,0,0,0.1); }}
nav ul {{ list-style: none; display: flex; gap: 30px;
          justify-content: center; }}
nav a {{ text-decoration: none; color: #764ba2; font-weight: 600;
         transition: color 0.3s; }}
nav a:hover {{ color: #667eea; }}
.hero {{ text-align: center; padding: 100px 20px;
         color: white; }}
.hero h1 {{ font-size: 3.5em; margin-bottom: 20px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3); }}
.hero p {{ font-size: 1.3em; opacity: 0.95;
           max-width: 600px; margin: 0 auto 30px; }}
.btn {{ display: inline-block; padding: 15px 40px;
        background: white; color: #764ba2;
        border-radius: 50px; text-decoration: none;
        font-weight: 700; font-size: 1.1em;
        transition: transform 0.3s, box-shadow 0.3s; }}
.btn:hover {{ transform: translateY(-3px);
              box-shadow: 0 10px 30px rgba(0,0,0,0.2); }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
         gap: 30px; padding: 50px 0; }}
.card {{ background: white; border-radius: 20px; padding: 30px;
         box-shadow: 0 10px 40px rgba(0,0,0,0.1);
         transition: transform 0.3s; }}
.card:hover {{ transform: translateY(-10px); }}
.card h3 {{ color: #764ba2; margin-bottom: 15px; }}
footer {{ background: rgba(0,0,0,0.8); color: white;
          text-align: center; padding: 30px; margin-top: 50px; }}
"""
        results.append(call_tool("write_file",
            path=os.path.join(site_dir, "style.css"),
            content=css_content))

        for page in pages:
            html_content = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{page.title()} - {site_name}</title>
    <link rel="stylesheet" href="style.css">
</head>
<body>
    <header>
        <nav>
            <ul>
                <li><a href="index.html">Início</a></li>
                <li><a href="sobre.html">Sobre</a></li>
                <li><a href="contato.html">Contato</a></li>
            </ul>
        </nav>
    </header>
    <main>
        <section class="hero">
            <h1>{site_name}</h1>
            <p>Projeto criado pelo agente Codificador - {description[:100]}</p>
            <a href="#" class="btn">Começar</a>
        </section>
        <div class="container">
            <div class="grid">
                <div class="card">
                    <h3>Inteligente</h3>
                    <p>Automação inteligente com agentes de IA</p>
                </div>
                <div class="card">
                    <h3>Rápido</h3>
                    <p>Processamento otimizado e eficiente</p>
                </div>
                <div class="card">
                    <h3>Evolutivo</h3>
                    <p>Aprendizado contínuo e adaptação</p>
                </div>
            </div>
        </div>
    </main>
    <footer>
        <p> 2026 {site_name} - Criado por IA</p>
    </footer>
</body>
</html>"""
            results.append(call_tool("write_file",
                path=os.path.join(site_dir, f"{page}.html"),
                content=html_content))

        return {
            "success": True,
            "project_path": site_dir,
            "pages_created": pages,
            "style": style,
            "files_count": len(results)
        }