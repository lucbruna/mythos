"""
Skill Distillation System
Extrai, destila e refina skills de interações bem-sucedidas dos agentes.
Baseado em técnicas de distilação de conhecimento e aprendizado por demonstração.
"""
import json
import hashlib
import time
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import uuid

logger = logging.getLogger(__name__)


class SkillType(Enum):
    """Tipos de skills que podem ser destiladas."""
    CODE_GENERATION = "code_generation"
    CODE_REVIEW = "code_review"
    DEBUGGING = "debugging"
    ARCHITECTURE = "architecture"
    TESTING = "testing"
    DOCUMENTATION = "documentation"
    RESEARCH = "research"
    ANALYSIS = "analysis"
    PLANNING = "planning"
    OPTIMIZATION = "optimization"
    CUSTOM = "custom"


class SkillDifficulty(Enum):
    """Nível de dificuldade de uma skill."""
    BEGINNER = 1
    INTERMEDIATE = 2
    ADVANCED = 3
    EXPERT = 4


@dataclass
class Skill:
    """Representa uma skill destilada."""
    id: str
    name: str
    description: str
    skill_type: SkillType
    difficulty: SkillDifficulty
    patterns: List[Dict[str, Any]] = field(default_factory=list)
    examples: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    version: int = 1
    success_count: int = 0
    failure_count: int = 0
    average_quality: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DistillationRequest:
    """Requisição de destilação de uma interação."""
    agent_role: str
    task_type: str
    input_context: Dict[str, Any]
    output_result: Dict[str, Any]
    success: bool
    quality_score: float = 0.0
    execution_time: float = 0.0
    tokens_used: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class SkillDistiller:
    """Sistema principal de destilação de skills."""
    
    def __init__(self, data_dir: str = "core/skills"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.skills: Dict[str, Skill] = {}
        self.patterns: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.distillation_history: List[DistillationRequest] = []
        self._lock = threading.RLock()
        
        self._load_skills()
        
        logger.info("Skill Distiller inicializado com %d skills", len(self.skills))
    
    def _load_skills(self):
        """Carrega skills salvas do disco."""
        try:
            skills_file = self.data_dir / "distilled_skills.json"
            if skills_file.exists():
                with open(skills_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                for skill_data in data.get("skills", []):
                    skill = Skill(
                        id=skill_data["id"],
                        name=skill_data["name"],
                        description=skill_data["description"],
                        skill_type=SkillType(skill_data["skill_type"]),
                        difficulty=SkillDifficulty(skill_data["difficulty"]),
                        patterns=skill_data.get("patterns", []),
                        examples=skill_data.get("examples", []),
                        metrics=skill_data.get("metrics", {}),
                        tags=skill_data.get("tags", []),
                        created_at=skill_data.get("created_at", time.time()),
                        updated_at=skill_data.get("updated_at", time.time()),
                        version=skill_data.get("version", 1),
                        success_count=skill_data.get("success_count", 0),
                        failure_count=skill_data.get("failure_count", 0),
                        average_quality=skill_data.get("average_quality", 0.0),
                        metadata=skill_data.get("metadata", {}),
                    )
                    self.skills[skill.id] = skill
                    
                logger.info("Carregadas %d skills do disco", len(self.skills))
        except Exception as e:
            logger.warning("Erro ao carregar skills: %s", str(e))
    
    def _save_skills(self):
        """Salva skills no disco."""
        try:
            skills_file = self.data_dir / "distilled_skills.json"
            data = {
                "skills": [
                    {
                        "id": skill.id,
                        "name": skill.name,
                        "description": skill.description,
                        "skill_type": skill.skill_type.value,
                        "difficulty": skill.difficulty.value,
                        "patterns": skill.patterns,
                        "examples": skill.examples,
                        "metrics": skill.metrics,
                        "tags": skill.tags,
                        "created_at": skill.created_at,
                        "updated_at": skill.updated_at,
                        "version": skill.version,
                        "success_count": skill.success_count,
                        "failure_count": skill.failure_count,
                        "average_quality": skill.average_quality,
                        "metadata": skill.metadata,
                    }
                    for skill in self.skills.values()
                ],
                "last_updated": time.time()
            }
            
            with open(skills_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
            logger.debug("Skills salvas no disco")
        except Exception as e:
            logger.error("Erro ao salvar skills: %s", str(e))
    
    def distill_skill(self, request: DistillationRequest) -> Optional[Skill]:
        """Destila uma skill a partir de uma interação bem-sucedida."""
        if not request.success:
            logger.debug("Interação não foi bem-sucedida, ignorando destilação")
            return None
        
        with self._lock:
            skill_key = self._generate_skill_key(request)
            
            existing_skill = self._find_similar_skill(skill_key, request)
            
            if existing_skill:
                existing_skill = self._update_skill(existing_skill, request)
                return existing_skill
            else:
                new_skill = self._create_new_skill(request, skill_key)
                self.skills[new_skill.id] = new_skill
                self._save_skills()
                
                logger.info(
                    "Nova skill destilada: %s (tipo: %s, dificuldade: %s)",
                    new_skill.name,
                    new_skill.skill_type.value,
                    new_skill.difficulty.value
                )
                
                return new_skill
    
    def _generate_skill_key(self, request: DistillationRequest) -> str:
        """Gera uma chave única para a skill baseada no contexto."""
        key_data = f"{request.agent_role}:{request.task_type}:{json.dumps(sorted(request.input_context.items()))}"
        return hashlib.md5(key_data.encode()).hexdigest()[:12]
    
    def _find_similar_skill(self, skill_key: str, request: DistillationRequest) -> Optional[Skill]:
        """Encontra uma skill similar existente."""
        for skill in self.skills.values():
            if skill.metadata.get("skill_key") == skill_key:
                return skill
            
            if (skill.skill_type.value == request.task_type and 
                skill.metadata.get("agent_role") == request.agent_role):
                
                similarity = self._calculate_similarity(skill, request)
                if similarity > 0.7:
                    return skill
        
        return None
    
    def _calculate_similarity(self, skill: Skill, request: DistillationRequest) -> float:
        """Calcula similaridade entre uma skill existente e uma nova requisição."""
        similarity = 0.0
        
        if skill.skill_type.value == request.task_type:
            similarity += 0.3
        
        if skill.metadata.get("agent_role") == request.agent_role:
            similarity += 0.2
        
        if skill.patterns:
            pattern_match = sum(1 for pattern in skill.patterns 
                              if pattern.get("type") in str(request.input_context))
            similarity += min(0.3, pattern_match * 0.1)
        
        if skill.tags:
            tag_match = sum(1 for tag in skill.tags 
                          if tag in str(request.output_result))
            similarity += min(0.2, tag_match * 0.05)
        
        return similarity
    
    def _create_new_skill(self, request: DistillationRequest, skill_key: str) -> Skill:
        """Cria uma nova skill a partir da requisição."""
        skill_id = str(uuid.uuid4())[:8]
        
        skill_type = self._determine_skill_type(request)
        difficulty = self._determine_difficulty(request)
        name = self._generate_skill_name(request, skill_type)
        description = self._generate_skill_description(request)
        patterns = self._extract_patterns(request)
        examples = self._extract_examples(request)
        tags = self._extract_tags(request)
        
        skill = Skill(
            id=skill_id,
            name=name,
            description=description,
            skill_type=skill_type,
            difficulty=difficulty,
            patterns=patterns,
            examples=examples,
            metrics={
                "quality_score": request.quality_score,
                "execution_time": request.execution_time,
                "tokens_used": request.tokens_used,
            },
            tags=tags,
            metadata={
                "skill_key": skill_key,
                "agent_role": request.agent_role,
                "task_type": request.task_type,
                "original_context": request.input_context,
                "original_result": request.output_result,
            }
        )
        
        return skill
    
    def _update_skill(self, skill: Skill, request: DistillationRequest) -> Skill:
        """Atualiza uma skill existente com nova informação."""
        skill.updated_at = time.time()
        skill.version += 1
        
        skill.success_count += 1
        
        total_quality = skill.average_quality * (skill.success_count - 1) + request.quality_score
        skill.average_quality = total_quality / skill.success_count
        
        new_patterns = self._extract_patterns(request)
        for pattern in new_patterns:
            if not any(p.get("type") == pattern.get("type") for p in skill.patterns):
                skill.patterns.append(pattern)
        
        new_examples = self._extract_examples(request)
        skill.examples.extend(new_examples)
        if len(skill.examples) > 10:
            skill.examples = skill.examples[-10:]
        
        new_tags = self._extract_tags(request)
        for tag in new_tags:
            if tag not in skill.tags:
                skill.tags.append(tag)
        
        skill.metrics.update({
            "quality_score": request.quality_score,
            "execution_time": request.execution_time,
            "tokens_used": request.tokens_used,
            "last_updated": time.time(),
        })
        
        self._save_skills()
        
        logger.info(
            "Skill atualizada: %s (v%d, qualidade média: %.2f)",
            skill.name,
            skill.version,
            skill.average_quality
        )
        
        return skill
    
    def _determine_skill_type(self, request: DistillationRequest) -> SkillType:
        """Determina o tipo da skill baseado na requisição."""
        task_type_map = {
            "code": SkillType.CODE_GENERATION,
            "debug": SkillType.DEBUGGING,
            "review": SkillType.CODE_REVIEW,
            "architecture": SkillType.ARCHITECTURE,
            "test": SkillType.TESTING,
            "document": SkillType.DOCUMENTATION,
            "research": SkillType.RESEARCH,
            "analyze": SkillType.ANALYSIS,
            "plan": SkillType.PLANNING,
            "optimize": SkillType.OPTIMIZATION,
        }
        
        for key, skill_type in task_type_map.items():
            if key in request.task_type.lower():
                return skill_type
        
        return SkillType.CUSTOM
    
    def _determine_difficulty(self, request: DistillationRequest) -> SkillDifficulty:
        """Determina a dificuldade da skill."""
        score = request.quality_score
        
        if score >= 0.9:
            return SkillDifficulty.EXPERT
        elif score >= 0.7:
            return SkillDifficulty.ADVANCED
        elif score >= 0.5:
            return SkillDifficulty.INTERMEDIATE
        else:
            return SkillDifficulty.BEGINNER
    
    def _generate_skill_name(self, request: DistillationRequest, skill_type: SkillType) -> str:
        """Gera um nome para a skill."""
        role = request.agent_role.lower().replace("agent", "").strip()
        task = request.task_type.lower().replace("_", " ").strip()
        
        return f"{role}_{task}_{skill_type.value}"
    
    def _generate_skill_description(self, request: DistillationRequest) -> str:
        """Gera uma descrição para a skill."""
        context_str = json.dumps(request.input_context, ensure_ascii=False)[:200]
        result_str = json.dumps(request.output_result, ensure_ascii=False)[:200]
        
        return (
            f"Skill destilada da interação do agente '{request.agent_role}' "
            f"na tarefa '{request.task_type}'. "
            f"Contexto: {context_str}... "
            f"Resultado: {result_str}..."
        )
    
    def _extract_patterns(self, request: DistillationRequest) -> List[Dict[str, Any]]:
        """Extrai padrões da interação."""
        patterns = []
        
        if "code" in request.task_type.lower():
            patterns.append({
                "type": "code_pattern",
                "description": "Padrão de geração de código",
                "complexity": len(str(request.output_result)) / 1000,
            })
        
        if "debug" in request.task_type.lower():
            patterns.append({
                "type": "debug_pattern",
                "description": "Padrão de depuração",
                "steps": len(request.output_result.get("steps", [])),
            })
        
        if "plan" in request.task_type.lower():
            patterns.append({
                "type": "planning_pattern",
                "description": "Padrão de planejamento",
                "phases": len(request.output_result.get("phases", [])),
            })
        
        return patterns
    
    def _extract_examples(self, request: DistillationRequest) -> List[Dict[str, Any]]:
        """Extrai exemplos da interação."""
        return [{
            "input": request.input_context,
            "output": request.output_result,
            "quality": request.quality_score,
            "timestamp": time.time(),
        }]
    
    def _extract_tags(self, request: DistillationRequest) -> List[str]:
        """Extrai tags relevantes da interação."""
        tags = set()
        
        tags.add(request.agent_role.lower())
        tags.add(request.task_type.lower())
        
        context_str = json.dumps(request.input_context, ensure_ascii=False).lower()
        result_str = json.dumps(request.output_result, ensure_ascii=False).lower()
        
        common_tags = [
            "python", "javascript", "html", "css", "sql", "api", "database",
            "frontend", "backend", "fullstack", "mobile", "desktop", "web",
            "machine learning", "ai", "data", "security", "performance",
            "testing", "deployment", "devops", "cloud", "microservices",
        ]
        
        for tag in common_tags:
            if tag in context_str or tag in result_str:
                tags.add(tag)
        
        return list(tags)[:10]
    
    def get_skills_by_type(self, skill_type: SkillType) -> List[Skill]:
        """Retorna skills filtradas por tipo."""
        with self._lock:
            return [skill for skill in self.skills.values() 
                    if skill.skill_type == skill_type]
    
    def get_skills_by_difficulty(self, difficulty: SkillDifficulty) -> List[Skill]:
        """Retorna skills filtradas por dificuldade."""
        with self._lock:
            return [skill for skill in self.skills.values() 
                    if skill.difficulty == difficulty]
    
    def get_top_skills(self, limit: int = 10) -> List[Skill]:
        """Retorna as melhores skills por qualidade."""
        with self._lock:
            sorted_skills = sorted(
                self.skills.values(),
                key=lambda s: s.average_quality,
                reverse=True
            )
            return sorted_skills[:limit]
    
    def search_skills(self, query: str) -> List[Skill]:
        """Busca skills por query."""
        query_lower = query.lower()
        
        with self._lock:
            results = []
            for skill in self.skills.values():
                score = 0
                
                if query_lower in skill.name.lower():
                    score += 3
                
                if query_lower in skill.description.lower():
                    score += 2
                
                if any(query_lower in tag.lower() for tag in skill.tags):
                    score += 1
                
                if score > 0:
                    results.append((score, skill))
            
            results.sort(key=lambda x: x[0], reverse=True)
            return [skill for _, skill in results[:10]]
    
    def get_recommendations(self, context: Dict[str, Any]) -> List[Skill]:
        """Recomenda skills baseadas no contexto."""
        recommendations = []
        
        task_type = context.get("task_type", "")
        agent_role = context.get("agent_role", "")
        
        with self._lock:
            for skill in self.skills.values():
                relevance = 0
                
                if task_type and task_type in skill.tags:
                    relevance += 2
                
                if agent_role and agent_role.lower() in skill.name.lower():
                    relevance += 1
                
                if skill.average_quality > 0.7:
                    relevance += 1
                
                if relevance > 0:
                    recommendations.append((relevance, skill))
            
            recommendations.sort(key=lambda x: x[0], reverse=True)
            return [skill for _, skill in recommendations[:5]]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas do sistema de destilação."""
        with self._lock:
            total_skills = len(self.skills)
            total_patterns = sum(len(s.patterns) for s in self.skills.values())
            total_examples = sum(len(s.examples) for s in self.skills.values())
            
            type_counts = defaultdict(int)
            difficulty_counts = defaultdict(int)
            
            for skill in self.skills.values():
                type_counts[skill.skill_type.value] += 1
                difficulty_counts[skill.difficulty.value] += 1
            
            avg_quality = 0.0
            if total_skills > 0:
                avg_quality = sum(s.average_quality for s in self.skills.values()) / total_skills
            
            return {
                "total_skills": total_skills,
                "total_patterns": total_patterns,
                "total_examples": total_examples,
                "average_quality": avg_quality,
                "skills_by_type": dict(type_counts),
                "skills_by_difficulty": dict(difficulty_counts),
                "last_updated": time.time(),
            }
    
    def export_skill(self, skill_id: str) -> Optional[Dict[str, Any]]:
        """Exporta uma skill para uso externo."""
        skill = self.skills.get(skill_id)
        if not skill:
            return None
        
        return {
            "id": skill.id,
            "name": skill.name,
            "description": skill.description,
            "type": skill.skill_type.value,
            "difficulty": skill.difficulty.value,
            "patterns": skill.patterns,
            "examples": skill.examples,
            "tags": skill.tags,
            "metrics": skill.metrics,
            "version": skill.version,
        }
    
    def import_skill(self, skill_data: Dict[str, Any]) -> Optional[Skill]:
        """Importa uma skill de fonte externa."""
        try:
            skill = Skill(
                id=skill_data.get("id", str(uuid.uuid4())[:8]),
                name=skill_data["name"],
                description=skill_data["description"],
                skill_type=SkillType(skill_data.get("type", "custom")),
                difficulty=SkillDifficulty(skill_data.get("difficulty", 2)),
                patterns=skill_data.get("patterns", []),
                examples=skill_data.get("examples", []),
                tags=skill_data.get("tags", []),
                metadata=skill_data.get("metadata", {}),
            )
            
            with self._lock:
                self.skills[skill.id] = skill
                self._save_skills()
            
            logger.info("Skill importada: %s", skill.name)
            return skill
            
        except Exception as e:
            logger.error("Erro ao importar skill: %s", str(e))
            return None


class SkillManager:
    """Gerenciador de alto nível para o sistema de skills."""
    
    def __init__(self, distiller: SkillDistiller) -> None:
        self.distiller = distiller
        self.active_skills: Dict[str, Skill] = {}
    
    def learn_from_interaction(self, agent_role: str, task_type: str,
                              input_context: Dict[str, Any], output_result: Dict[str, Any],
                              success: bool, quality_score: float = 0.8) -> Optional[Skill]:
        """Aprende com uma interação de agente."""
        request = DistillationRequest(
            agent_role=agent_role,
            task_type=task_type,
            input_context=input_context,
            output_result=output_result,
            success=success,
            quality_score=quality_score,
            timestamp=time.time(),
        )
        
        return self.distiller.distill_skill(request)
    
    def get_best_skill_for_task(self, task_type: str, context: Dict[str, Any] = None) -> Optional[Skill]:
        """Retorna a melhor skill para uma tarefa específica."""
        skills = self.distiller.get_skills_by_type(SkillType(task_type))
        
        if not skills:
            skills = self.distiller.search_skills(task_type)
        
        if not skills and context:
            skills = self.distiller.get_recommendations(context)
        
        if skills:
            return max(skills, key=lambda s: s.average_quality)
        
        return None
    
    def get_learning_progress(self) -> Dict[str, Any]:
        """Retorna o progresso de aprendizado do sistema."""
        stats = self.distiller.get_statistics()
        
        improvement_trend = self._calculate_improvement_trend()
        
        return {
            **stats,
            "improvement_trend": improvement_trend,
            "learning_rate": self._calculate_learning_rate(),
            "expertise_level": self._determine_expertise_level(),
        }
    
    def _calculate_improvement_trend(self) -> str:
        """Calcula a tendência de melhoria."""
        skills = list(self.distiller.skills.values())
        if len(skills) < 2:
            return "insufficient_data"
        
        recent_skills = sorted(skills, key=lambda s: s.updated_at, reverse=True)[:5]
        older_skills = sorted(skills, key=lambda s: s.updated_at)[:5]
        
        recent_avg = sum(s.average_quality for s in recent_skills) / len(recent_skills)
        older_avg = sum(s.average_quality for s in older_skills) / len(older_skills)
        
        if recent_avg > older_avg * 1.1:
            return "improving"
        elif recent_avg < older_avg * 0.9:
            return "declining"
        else:
            return "stable"
    
    def _calculate_learning_rate(self) -> float:
        """Calcula a taxa de aprendizado."""
        stats = self.distiller.get_statistics()
        
        if stats["total_skills"] == 0:
            return 0.0
        
        return min(1.0, stats["average_quality"] * (stats["total_skills"] / 100))
    
    def _determine_expertise_level(self) -> str:
        """Determina o nível de expertise do sistema."""
        stats = self.distiller.get_statistics()
        
        if stats["total_skills"] < 10:
            return "novice"
        elif stats["total_skills"] < 50:
            return "intermediate"
        elif stats["total_skills"] < 100:
            return "advanced"
        else:
            return "expert"


skill_distiller = SkillDistiller()
skill_manager = SkillManager(skill_distiller)