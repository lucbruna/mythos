"""
╔══════════════════════════════════════════════════════════════╗
║     CODEX SKILLS - Reusable Skill Bundles (Clone)           ║
╚══════════════════════════════════════════════════════════════╝

Clone do sistema de Skills do OpenAI Codex:
- Skills sao bundles reutilizaveis de prompt + instrucoes + assets
- Formato TOML-style (dicts Python)
- Plug-and-play: instalar uma skill ativa instrucoes automaticamente
- Skills podem ser compostas (uma skill usar outra)
"""

import os
import json
import logging
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field

logger = logging.getLogger("codex_skills")


@dataclass
class Skill:
    name: str
    description: str
    version: str = "1.0.0"
    instructions: List[str] = field(default_factory=list)
    tools: List[str] = field(default_factory=list)
    system_prompt_additions: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)
    enabled: bool = True


DEFAULT_SKILLS_DIR = os.path.join(os.path.dirname(__file__), "skills")


class SkillsRegistry:
    """
    Registry de skills reutilizaveis (clone do sistema de Skills do Codex).
    Skills sao como plugins de prompt que podem ser ativados por projeto.
    """

    def __init__(self) -> None:
        self._skills: Dict[str, Skill] = {}
        self._active: List[str] = []

    def register(self, skill: Skill):
        self._skills[skill.name] = skill

    def unregister(self, name: str):
        self._skills.pop(name, None)
        if name in self._active:
            self._active.remove(name)

    def activate(self, name: str) -> bool:
        if name not in self._skills:
            return False
        skill = self._skills[name]
        # Ativa dependencias primeiro
        for dep in skill.dependencies:
            if dep not in self._active:
                self.activate(dep)
        if name not in self._active:
            self._active.append(name)
        return True

    def deactivate(self, name: str):
        if name in self._active:
            self._active.remove(name)

    def get_active(self) -> List[Skill]:
        return [self._skills[n] for n in self._active if n in self._skills]

    def get_active_instructions(self) -> List[str]:
        instructions = []
        for skill in self.get_active():
            instructions.extend(skill.instructions)
        return instructions

    def get_active_system_prompt_additions(self) -> List[str]:
        additions = []
        for skill in self.get_active():
            additions.extend(skill.system_prompt_additions)
        return additions

    def get_active_tools(self) -> List[str]:
        tools = set()
        for skill in self.get_active():
            tools.update(skill.tools)
        return list(tools)

    def list_all(self) -> List[Dict]:
        return [
            {
                "name": s.name,
                "description": s.description,
                "version": s.version,
                "active": s.name in self._active,
                "dependencies": s.dependencies,
            }
            for s in self._skills.values()
        ]

    def load_from_dir(self, skills_dir: str = None):
        """Carrega skills de arquivos JSON no diretorio de skills."""
        if skills_dir is None:
            skills_dir = DEFAULT_SKILLS_DIR
        if not os.path.isdir(skills_dir):
            os.makedirs(skills_dir, exist_ok=True)
            self._create_default_skills(skills_dir)
            return
        for fname in os.listdir(skills_dir):
            if fname.endswith(".json"):
                try:
                    with open(os.path.join(skills_dir, fname), encoding="utf-8") as f:
                        data = json.load(f)
                    skill = Skill(**data)
                    self.register(skill)
                except Exception as e:
                    logger.error(f"Erro ao carregar skill {fname}: {e}")

    def _create_default_skills(self, skills_dir: str):
        """Cria skills padrao se o diretorio estiver vazio."""
        defaults = [
            Skill(
                name="code-review",
                description="Revisao de codigo seguindo boas praticas",
                instructions=[
                    "Revise o codigo procurando bugs, problemas de seguranca e boas praticas.",
                    "Sugira melhorias especificas com exemplos de codigo.",
                    "Verifique se ha vazamento de recursos, tratamento de erros adequado, e tipos corretos.",
                ],
                system_prompt_additions=[
                    "Voce e um revisor de codigo experiente. Seja critico mas construtivo.",
                ],
            ),
            Skill(
                name="debug",
                description="Debug assistido por IA",
                instructions=[
                    "Analise o erro e o contexto antes de sugerir correcoes.",
                    "Proponha hipoteses para a causa raiz antes de implementar fixes.",
                    "Adicione logging estrategico para confirmar a causa.",
                ],
                system_prompt_additions=[
                    "Ao debuggar, sempre comece entendendo o fluxo antes de mudar codigo.",
                ],
            ),
            Skill(
                name="documentation",
                description="Geracao de documentacao de codigo",
                instructions=[
                    "Documente APIs pubicas com descricao, parametros, retorno e exemplos.",
                    "Mantenha a documentacao concisa e em portugues.",
                    "Inclua exemplos de uso para funcoes complexas.",
                ],
            ),
            Skill(
                name="security",
                description="Auditoria de seguranca de codigo",
                instructions=[
                    "Verifique injecao de SQL, XSS, command injection e path traversal.",
                    "Nao confie em input do usuario - sempre sanitize.",
                    "Verifique autenticacao e autorizacao em endpoints.",
                    "Procure por secrets e credenciais hardcoded.",
                ],
                system_prompt_additions=[
                    "Priorize seguranca sobre conveniencia. Quando em duvida, seja restritivo.",
                ],
            ),
            Skill(
                name="tests",
                description="Geracao de testes unitarios e de integracao",
                instructions=[
                    "Gere testes que cubram casos normais, borda e erro.",
                    "Use o mesmo framework de teste do projeto.",
                    "Testes devem ser deterministicos e independentes.",
                    "Mock dependencias externas.",
                ],
            ),
        ]
        for skill in defaults:
            path = os.path.join(skills_dir, f"{skill.name}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({
                    "name": skill.name,
                    "description": skill.description,
                    "version": skill.version,
                    "instructions": skill.instructions,
                    "tools": skill.tools,
                    "system_prompt_additions": skill.system_prompt_additions,
                    "dependencies": skill.dependencies,
                }, f, indent=2, ensure_ascii=False)
            self.register(skill)


skills_registry = SkillsRegistry()
skills_registry.load_from_dir()