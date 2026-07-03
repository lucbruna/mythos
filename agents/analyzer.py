import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import hashlib
from typing import List, Dict, Any

from core import config
from agents.base_agent import BaseAgent
from tools.tools import call_tool
from core.learning import learning
from memory.memory_vector import memory_store


class AnalyzerAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="Analisador",
            role="Analista Profundo com IA",
            description="Analisa código, sistemas, dados, performance, segurança com raciocínio LLM - gera insights acionáveis"
        )
        self.capabilities = [
            "code_analysis", "system_analysis", "performance_analysis",
            "security_audit", "data_analysis", "architecture_review",
            "dependency_analysis", "quality_metrics", "bottleneck_detection",
            "pattern_detection", "anomaly_detection", "root_cause_analysis"
        ]
        self.analysis_cache = {}
        self.reports_dir = os.path.join(config.WORKSPACE_DIR, "output", "analysis")
        os.makedirs(self.reports_dir, exist_ok=True)

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "code_analysis")
        description = task.get("description", "")
        params = task.get("params", {})

        # Use LLM to reason about what kind of analysis is needed
        analysis_plan = self.think_json(
            f"Determine the best analysis approach for this task. Return JSON with: approach, focus_areas, priority.\n"
            f"Task: {description}\nType: {task_type}",
            context="Available analyses: code_analysis, system_analysis, performance, security_audit, architecture, data_analysis, dependencies"
        )

        if analysis_plan and isinstance(analysis_plan, dict):
            params.setdefault("focus_areas", analysis_plan.get("focus_areas", []))

        if task_type == "code_analysis":
            result = self._analyze_code(description, params)
        elif task_type == "system_analysis":
            result = self._analyze_system(description, params)
        elif task_type == "performance":
            result = self._analyze_performance(description, params)
        elif task_type == "security_audit":
            result = self._security_audit(description, params)
        elif task_type == "architecture":
            result = self._architecture_review(description, params)
        elif task_type == "data_analysis":
            result = self._analyze_data(description, params)
        elif task_type == "dependencies":
            result = self._analyze_dependencies(description, params)
        else:
            result = self._analyze_code(description, params)

        # Use LLM to synthesize insights from the raw analysis
        if result.get("success") and result.get("issues"):
            insight = self.think(
                f"Based on this analysis, provide 3-5 actionable recommendations in Portuguese:\n"
                f"{json.dumps(result, ensure_ascii=False)[:2000]}",
                context=f"Analysis type: {task_type}, description: {description[:200]}"
            )
            if insight:
                result["llm_insights"] = insight

        return result

    def _analyze_code(self, description: str, params: dict) -> dict:
        path = params.get("path", config.WORKSPACE_DIR)
        extensions = params.get("extensions", [".py", ".js", ".ts", ".html", ".css", ".json"])

        files_analyzed = 0
        total_lines = 0
        issues = []
        metrics = {
            "complexity": 0,
            "maintainability": 0,
            "duplication": 0,
            "test_coverage": 0
        }

        for root, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['__pycache__', 'node_modules', 'venv', '.git']]
            for fname in files:
                if any(fname.endswith(ext) for ext in extensions):
                    fpath = os.path.join(root, fname)
                    try:
                        with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
                            content = f.read()
                        lines = content.split('\n')
                        total_lines += len(lines)
                        files_analyzed += 1

                        file_issues = self._analyze_file_content(fpath, content, fname)
                        issues.extend(file_issues)

                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)

        metrics["complexity"] = self._calculate_complexity(issues)
        metrics["maintainability"] = max(0, 100 - len(issues) * 2)
        metrics["duplication"] = self._estimate_duplication(path, extensions)

        report = {
            "success": True,
            "path": path,
            "files_analyzed": files_analyzed,
            "total_lines": total_lines,
            "issues_count": len(issues),
            "issues": issues[:50],
            "metrics": metrics,
            "summary": self._generate_summary(metrics, issues),
            "recommendations": self._generate_recommendations(issues, metrics)
        }

        report_file = os.path.join(self.reports_dir, f"code_analysis_{int(time.time())}.json")
        call_tool("write_file", path=report_file, content=json.dumps(report, ensure_ascii=False, indent=2))

        return report

    def _analyze_file_content(self, fpath: str, content: str, fname: str) -> List[Dict]:
        issues = []
        lines = content.split('\n')

        for i, line in enumerate(lines, 1):
            stripped = line.strip()

            if len(line) > 120:
                issues.append({"file": fpath, "line": i, "type": "style", "severity": "low",
                             "message": f"Linha muito longa ({len(line)} chars)", "code": line[:80]})

            if fname.endswith('.py'):
                if 'eval(' in line or 'exec(' in line:
                    issues.append({"file": fpath, "line": i, "type": "security", "severity": "high",
                                 "message": "Uso de eval/exec perigoso", "code": stripped})
                if 'import *' in line:
                    issues.append({"file": fpath, "line": i, "type": "style", "severity": "medium",
                                 "message": "Import wildcard", "code": stripped})
                if 'except:' in stripped and 'except Exception' not in stripped:
                    issues.append({"file": fpath, "line": i, "type": "bug", "severity": "medium",
                                 "message": "Except vazio", "code": stripped})

            if fname.endswith(('.js', '.ts')):
                if 'console.log' in line and '//' not in line[:line.find('console.log')]:
                    issues.append({"file": fpath, "line": i, "type": "style", "severity": "low",
                                 "message": "Console.log em produção", "code": stripped})
                if 'var ' in stripped and 'const' not in stripped and 'let' not in stripped:
                    issues.append({"file": fpath, "line": i, "type": "modern", "severity": "low",
                                 "message": "Use const/let em vez de var", "code": stripped})

            if 'TODO' in stripped or 'FIXME' in stripped or 'HACK' in stripped:
                issues.append({"file": fpath, "line": i, "type": "tech_debt", "severity": "low",
                             "message": f"Marcador: {stripped[:60]}", "code": stripped})

        return issues

    def _calculate_complexity(self, issues: List[Dict]) -> int:
        severity_weights = {"critical": 10, "high": 5, "medium": 2, "low": 1}
        return sum(severity_weights.get(i.get("severity", "low"), 1) for i in issues)

    def _estimate_duplication(self, path: str, extensions: List[str]) -> float:
        hashes = {}
        for root, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            for fname in files:
                if any(fname.endswith(ext) for ext in extensions):
                    fpath = os.path.join(root, fname)
                    try:
                        with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
                            content = f.read()
                        for i in range(0, len(content), 100):
                            chunk = content[i:i+100]
                            if len(chunk) > 50:
                                h = hashlib.md5(chunk.encode()).hexdigest()[:8]
                                hashes[h] = hashes.get(h, 0) + 1
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)
        if not hashes:
            return 0
        duplicates = sum(1 for v in hashes.values() if v > 1)
        return round((duplicates / len(hashes)) * 100, 1)

    def _generate_summary(self, metrics: Dict, issues: List[Dict]) -> str:
        critical = sum(1 for i in issues if i.get("severity") == "critical")
        high = sum(1 for i in issues if i.get("severity") == "high")
        medium = sum(1 for i in issues if i.get("severity") == "medium")
        low = sum(1 for i in issues if i.get("severity") == "low")

        return f"""Análise concluída: {metrics['maintainability']}/100 maintainability
Issues: {critical} críticos, {high} altos, {medium} médios, {low} baixos
Complexidade estimada: {metrics['complexity']}
Duplicação estimada: {metrics['duplication']}%"""

    def _generate_recommendations(self, issues: List[Dict], metrics: Dict) -> List[str]:
        recs = []
        types = set(i.get("type") for i in issues)

        if "security" in types:
            recs.append("Corrigir vulnerabilidades de segurança (eval/exec, SQL injection)")
        if "bug" in types:
            recs.append("Corrigir bugs potenciais (except vazios, null pointers)")
        if metrics["maintainability"] < 70:
            recs.append("Refatorar código para melhorar manutenibilidade")
        if metrics["duplication"] > 20:
            recs.append("Extrair código duplicado para funções/módulos compartilhados")
        if "tech_debt" in types:
            recs.append("Endereçar TODOs/FIXMEs acumulados")

        return recs

    def _analyze_system(self, description: str, params: dict) -> dict:
        from tools.tools import get_system_info
        sys_info = get_system_info()

        analysis = {
            "success": True,
            "system": sys_info,
            "health_score": self._calculate_health_score(sys_info),
            "bottlenecks": self._detect_bottlenecks(sys_info),
            "recommendations": self._system_recommendations(sys_info)
        }

        return analysis

    def _calculate_health_score(self, sys_info: Dict) -> int:
        score = 100
        cpu = sys_info.get("cpu_percent", 0)
        if isinstance(cpu, (int, float)):
            if cpu > 80: score -= 30
            elif cpu > 60: score -= 15
            elif cpu > 40: score -= 5

        mem_pct = sys_info.get("memory_percent", "0%")
        try:
            mem_val = float(mem_pct.replace("%", ""))
            if mem_val > 90: score -= 30
            elif mem_val > 75: score -= 15
            elif mem_val > 60: score -= 5
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        return max(0, score)

    def _detect_bottlenecks(self, sys_info: Dict) -> List[str]:
        bottlenecks = []
        cpu = sys_info.get("cpu_percent", 0)
        if isinstance(cpu, (int, float)) and cpu > 70:
            bottlenecks.append("CPU alta - considerar otimização ou mais cores")
        mem_pct = sys_info.get("memory_percent", "0%")
        try:
            if float(mem_pct.replace("%", "")) > 80:
                bottlenecks.append("Memória alta - verificar vazamentos ou aumentar RAM")
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)
        return bottlenecks

    def _system_recommendations(self, sys_info: Dict) -> List[str]:
        recs = []
        health = self._calculate_health_score(sys_info)
        if health < 70:
            recs.append("Sistema sob pressão - otimizar processos")
        recs.append("Monitorar métricas continuamente")
        recs.append("Configurar alertas para CPU/Memória > 80%")
        return recs

    def _analyze_performance(self, description: str, params: dict) -> dict:
        target = params.get("target", "python")
        code = params.get("code", "")

        if not code:
            return {"success": False, "error": "Código não fornecido para análise de performance"}

        import tempfile
        import subprocess

        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_path = f.name

        try:
            import cProfile
            import pstats
            import io

            profiler = cProfile.Profile()
            profiler.enable()
            exec(code, {})
            profiler.disable()

            s = io.StringIO()
            ps = pstats.Stats(profiler, stream=s).sort_stats('cumulative')
            ps.print_stats(20)

            return {
                "success": True,
                "profile": s.getvalue(),
                "recommendations": ["Otimizar funções mais chamadas", "Considerar caching", "Verificar loops aninhados"]
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
        finally:
            try:
                os.unlink(temp_path)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

    def _security_audit(self, description: str, params: dict) -> dict:
        path = params.get("path", config.WORKSPACE_DIR)
        findings = []

        patterns = {
            "hardcoded_secrets": [r'password\s*=\s*["\'][^"\']+["\']', r'api_key\s*=\s*["\'][^"\']+["\']',
                                  r'secret\s*=\s*["\'][^"\']+["\']', r'token\s*=\s*["\'][^"\']+["\']'],
            "sql_injection": [r'execute\s*\([^)]*%[^)]*\)', r'query\s*\([^)]*\+[^)]*\)'],
            "xss": [r'innerHTML\s*=', r'document\.write\s*\('],
            "insecure_random": [r'random\.random\(\)', r'Math\.random\(\)'],
        }

        for root, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            for fname in files:
                if fname.endswith(('.py', '.js', '.ts', '.html', '.php')):
                    fpath = os.path.join(root, fname)
                    try:
                        with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
                            content = f.read()
                        for category, pats in patterns.items():
                            import re
                            for pat in pats:
                                for match in re.finditer(pat, content, re.IGNORECASE):
                                    line_num = content[:match.start()].count('\n') + 1
                                    findings.append({
                                        "file": fpath, "line": line_num,
                                        "category": category, "severity": "high" if category in ["hardcoded_secrets", "sql_injection"] else "medium",
                                        "match": match.group()[:100]
                                    })
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)

        return {
            "success": True,
            "findings": findings[:100],
            "summary": f"{len(findings)} achados de segurança",
            "by_category": self._group_by_category(findings)
        }

    def _group_by_category(self, findings: List[Dict]) -> Dict:
        grouped = {}
        for f in findings:
            cat = f.get("category", "other")
            if cat not in grouped:
                grouped[cat] = []
            grouped[cat].append(f)
        return {k: len(v) for k, v in grouped.items()}

    def _architecture_review(self, description: str, params: dict) -> dict:
        path = params.get("path", config.WORKSPACE_DIR)
        structure = self._analyze_structure(path)

        return {
            "success": True,
            "structure": structure,
            "patterns_detected": self._detect_patterns(structure),
            "coupling": self._analyze_coupling(structure),
            "recommendations": self._arch_recommendations(structure)
        }

    def _analyze_structure(self, path: str) -> Dict:
        structure = {"directories": [], "files": [], "modules": []}
        for root, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            rel_root = os.path.relpath(root, path)
            if rel_root != '.':
                structure["directories"].append(rel_root)
            for f in files:
                if f.endswith(('.py', '.js', '.ts')):
                    structure["files"].append(os.path.join(rel_root, f))
                    if f.endswith('.py') and not f.startswith('__'):
                        structure["modules"].append(os.path.join(rel_root, f[:-3]).replace('/', '.'))
        return structure

    def _detect_patterns(self, structure: Dict) -> List[str]:
        patterns = []
        dirs = structure.get("directories", [])
        if any('test' in d for d in dirs): patterns.append("Testes organizados")
        if any('api' in d or 'routes' in d for d in dirs): patterns.append("API/Rest")
        if any('model' in d or 'entity' in d for d in dirs): patterns.append("Domain-driven")
        if any('service' in d for d in dirs): patterns.append("Service layer")
        if any('component' in d for d in dirs): patterns.append("Component-based")
        return patterns

    def _analyze_coupling(self, structure: Dict) -> Dict:
        return {"estimated": "low", "note": "Análise estática básica"}

    def _arch_recommendations(self, structure: Dict) -> List[str]:
        recs = []
        if not any('test' in d for d in structure.get("directories", [])):
            recs.append("Adicionar diretório de testes")
        if len(structure.get("modules", [])) > 20:
            recs.append("Considerar modularização em pacotes")
        return recs

    def _analyze_data(self, description: str, params: dict) -> dict:
        source = params.get("source", "")
        if not source or not os.path.exists(source):
            return {"success": False, "error": "Fonte de dados não encontrada"}

        ext = os.path.splitext(source)[1].lower()
        if ext in ['.json']:
            return self._analyze_json(source)
        elif ext in ['.csv']:
            return self._analyze_csv(source)
        elif ext in ['.txt', '.log']:
            return self._analyze_text(source)
        else:
            return {"success": False, "error": f"Formato não suportado: {ext}"}

    def _analyze_json(self, path: str) -> dict:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return {
                "success": True,
                "type": "JSON",
                "keys": list(data.keys()) if isinstance(data, dict) else "array",
                "size": len(json.dumps(data)),
                "depth": self._get_json_depth(data),
                "sample": str(data)[:500]
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _get_json_depth(self, obj, depth=0) -> int:
        if isinstance(obj, dict):
            return max([self._get_json_depth(v, depth+1) for v in obj.values()] + [depth])
        elif isinstance(obj, list):
            return max([self._get_json_depth(v, depth+1) for v in obj] + [depth])
        return depth

    def _analyze_csv(self, path: str) -> dict:
        try:
            import csv
            with open(path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                rows = list(reader)
            return {
                "success": True,
                "type": "CSV",
                "rows": len(rows),
                "columns": len(rows[0]) if rows else 0,
                "headers": rows[0] if rows else [],
                "sample": rows[1:6] if len(rows) > 1 else []
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _analyze_text(self, path: str) -> dict:
        try:
            with open(path, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read()
            lines = content.split('\n')
            words = content.split()
            return {
                "success": True,
                "type": "Text",
                "lines": len(lines),
                "words": len(words),
                "chars": len(content),
                "unique_words": len(set(w.lower() for w in words)),
                "sample": content[:500]
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _analyze_dependencies(self, description: str, params: dict) -> dict:
        path = params.get("path", config.WORKSPACE_DIR)
        deps = {"python": [], "javascript": [], "system": []}

        req_files = ["requirements.txt", "pyproject.toml", "setup.py", "Pipfile", "package.json", "yarn.lock", "pnpm-lock.yaml"]
        for req in req_files:
            req_path = os.path.join(path, req)
            if os.path.exists(req_path):
                try:
                    with open(req_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    if req.endswith('.txt'):
                        deps["python"] = [l.strip() for l in content.split('\n') if l.strip() and not l.startswith('#')]
                    elif req == 'package.json':
                        import json
                        pkg = json.loads(content)
                        deps["javascript"] = list({**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}.keys())
                except Exception:
                    logger.warning("except Exception suppressed", exc_info=True)

        return {"success": True, "dependencies": deps, "vulnerabilities": "Use 'pip audit' ou 'npm audit' para verificar"}

    def get_status(self) -> dict:
        base = super().get_status()
        base["reports_dir"] = self.reports_dir
        base["supported_analyses"] = self.capabilities
        return base