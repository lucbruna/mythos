"""
Evaluation Framework
Framework de avaliação inspirado em SWE-bench, HumanEval e outros benchmarks de código.
Fornece métricas padronizadas para avaliar a qualidade dos agentes de IA.
"""
import json
import time
import hashlib
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import uuid

logger = logging.getLogger(__name__)


class EvalType(Enum):
    """Tipos de avaliação."""
    HUMANEVAL = "humaneval"  # Geração de código a partir de docstring
    MBPP = "mbpp"  # Mostly Basic Python Problems
    SWE_BENCH = "swe_bench"  # Resolução de issues reais
    CUSTOM = "custom"  # Avaliação customizada
    CODE_REVIEW = "code_review"  # Revisão de código
    DEBUGGING = "debugging"  # Depuração de bugs
    REFACTORING = "refactoring"  # Refatoração de código


class EvalDifficulty(Enum):
    """Nível de dificuldade dos problemas."""
    EASY = 1
    MEDIUM = 2
    HARD = 3
    EXPERT = 4


@dataclass
class EvalProblem:
    """Problema de avaliação."""
    id: str
    name: str
    description: str
    eval_type: EvalType
    difficulty: EvalDifficulty
    input_template: str
    expected_output: str
    test_cases: List[Dict[str, Any]] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


@dataclass
class EvalResult:
    """Resultado de uma avaliação."""
    problem_id: str
    agent_id: str
    solution: str
    passed: bool
    score: float
    execution_time: float
    test_results: List[Dict[str, Any]] = field(default_factory=list)
    feedback: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class EvalFramework:
    """Framework principal de avaliação."""
    
    def __init__(self, data_dir: str = "core/eval_data") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.problems: Dict[str, EvalProblem] = {}
        self.results: List[EvalResult] = []
        self.benchmarks: Dict[str, List[str]] = {}
        
        self._lock = threading.RLock()
        
        self._load_problems()
        self._load_results()
        
        logger.info("Eval Framework inicializado com %d problemas", len(self.problems))
    
    def _load_problems(self):
        """Carrega problemas do disco."""
        try:
            problems_file = self.data_dir / "problems.json"
            if problems_file.exists():
                with open(problems_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                for problem_data in data.get("problems", []):
                    problem = EvalProblem(
                        id=problem_data["id"],
                        name=problem_data["name"],
                        description=problem_data["description"],
                        eval_type=EvalType(problem_data["eval_type"]),
                        difficulty=EvalDifficulty(problem_data["difficulty"]),
                        input_template=problem_data["input_template"],
                        expected_output=problem_data["expected_output"],
                        test_cases=problem_data.get("test_cases", []),
                        context=problem_data.get("context", {}),
                        metadata=problem_data.get("metadata", {}),
                        created_at=problem_data.get("created_at", time.time()),
                    )
                    self.problems[problem.id] = problem
                    
                logger.info("Carregados %d problemas do disco", len(self.problems))
        except Exception as e:
            logger.warning("Erro ao carregar problemas: %s", str(e))
    
    def _load_results(self):
        """Carrega resultados do disco."""
        try:
            results_file = self.data_dir / "results.json"
            if results_file.exists():
                with open(results_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                for result_data in data.get("results", []):
                    result = EvalResult(
                        problem_id=result_data["problem_id"],
                        agent_id=result_data["agent_id"],
                        solution=result_data["solution"],
                        passed=result_data["passed"],
                        score=result_data["score"],
                        execution_time=result_data["execution_time"],
                        test_results=result_data.get("test_results", []),
                        feedback=result_data.get("feedback", ""),
                        metrics=result_data.get("metrics", {}),
                        timestamp=result_data.get("timestamp", time.time()),
                    )
                    self.results.append(result)
                    
                logger.info("Carregados %d resultados do disco", len(self.results))
        except Exception as e:
            logger.warning("Erro ao carregar resultados: %s", str(e))
    
    def _save_problems(self):
        """Salva problemas no disco."""
        try:
            problems_file = self.data_dir / "problems.json"
            data = {
                "problems": [
                    {
                        "id": problem.id,
                        "name": problem.name,
                        "description": problem.description,
                        "eval_type": problem.eval_type.value,
                        "difficulty": problem.difficulty.value,
                        "input_template": problem.input_template,
                        "expected_output": problem.expected_output,
                        "test_cases": problem.test_cases,
                        "context": problem.context,
                        "metadata": problem.metadata,
                        "created_at": problem.created_at,
                    }
                    for problem in self.problems.values()
                ],
                "last_updated": time.time()
            }
            
            with open(problems_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            logger.error("Erro ao salvar problemas: %s", str(e))
    
    def _save_results(self):
        """Salva resultados no disco."""
        try:
            results_file = self.data_dir / "results.json"
            data = {
                "results": [
                    {
                        "problem_id": result.problem_id,
                        "agent_id": result.agent_id,
                        "solution": result.solution,
                        "passed": result.passed,
                        "score": result.score,
                        "execution_time": result.execution_time,
                        "test_results": result.test_results,
                        "feedback": result.feedback,
                        "metrics": result.metrics,
                        "timestamp": result.timestamp,
                    }
                    for result in self.results[-1000:]  # Manter últimos 1000 resultados
                ],
                "last_updated": time.time()
            }
            
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            logger.error("Erro ao salvar resultados: %s", str(e))
    
    def add_problem(self, problem: EvalProblem) -> bool:
        """Adiciona um problema de avaliação."""
        with self._lock:
            self.problems[problem.id] = problem
            self._save_problems()
            
            logger.info("Problema adicionado: %s (tipo: %s, dificuldade: %s)",
                       problem.name, problem.eval_type.value, problem.difficulty.value)
            return True
    
    def submit_solution(self, problem_id: str, agent_id: str, solution: str,
                       test_executor: Callable[[str, Dict], Tuple[bool, str]] = None) -> EvalResult:
        """Submete uma solução para avaliação."""
        problem = self.problems.get(problem_id)
        if not problem:
            raise ValueError(f"Problema não encontrado: {problem_id}")
        
        start_time = time.time()
        
        test_results = []
        passed = True
        
        if test_executor:
            for test_case in problem.test_cases:
                try:
                    test_passed, test_output = test_executor(solution, test_case)
                    test_results.append({
                        "input": test_case.get("input", ""),
                        "expected": test_case.get("expected", ""),
                        "output": test_output,
                        "passed": test_passed,
                    })
                    if not test_passed:
                        passed = False
                except Exception as e:
                    test_results.append({
                        "input": test_case.get("input", ""),
                        "expected": test_case.get("expected", ""),
                        "output": f"Erro: {str(e)}",
                        "passed": False,
                    })
                    passed = False
        
        execution_time = time.time() - start_time
        
        score = self._calculate_score(passed, test_results, execution_time)
        
        result = EvalResult(
            problem_id=problem_id,
            agent_id=agent_id,
            solution=solution,
            passed=passed,
            score=score,
            execution_time=execution_time,
            test_results=test_results,
            metrics={
                "test_pass_rate": sum(1 for t in test_results if t["passed"]) / len(test_results) if test_results else 0,
                "execution_time": execution_time,
                "code_length": len(solution),
            }
        )
        
        with self._lock:
            self.results.append(result)
            self._save_results()
        
        logger.info(
            "Solução submetida: problema=%s, agente=%s, passou=%s, score=%.2f",
            problem_id, agent_id, passed, score
        )
        
        return result
    
    def _calculate_score(self, passed: bool, test_results: List[Dict],
                        execution_time: float) -> float:
        """Calcula o score da solução."""
        if not test_results:
            return 1.0 if passed else 0.0
        
        test_pass_rate = sum(1 for t in test_results if t["passed"]) / len(test_results)
        
        time_bonus = max(0, 1.0 - (execution_time / 30.0))  # Bônus por velocidade
        
        score = (test_pass_rate * 0.7) + (time_bonus * 0.3)
        
        return min(1.0, score)
    
    def get_problem(self, problem_id: str) -> Optional[EvalProblem]:
        """Obtém um problema pelo ID."""
        return self.problems.get(problem_id)
    
    def get_problems_by_type(self, eval_type: EvalType) -> List[EvalProblem]:
        """Obtém problemas filtrados por tipo."""
        with self._lock:
            return [p for p in self.problems.values() if p.eval_type == eval_type]
    
    def get_problems_by_difficulty(self, difficulty: EvalDifficulty) -> List[EvalProblem]:
        """Obtém problemas filtrados por dificuldade."""
        with self._lock:
            return [p for p in self.problems.values() if p.difficulty == difficulty]
    
    def get_agent_results(self, agent_id: str) -> List[EvalResult]:
        """Obtém resultados de um agente específico."""
        with self._lock:
            return [r for r in self.results if r.agent_id == agent_id]
    
    def get_agent_statistics(self, agent_id: str) -> Dict[str, Any]:
        """Retorna estatísticas de um agente."""
        results = self.get_agent_results(agent_id)
        
        if not results:
            return {
                "agent_id": agent_id,
                "total_problems": 0,
                "passed": 0,
                "failed": 0,
                "pass_rate": 0.0,
                "average_score": 0.0,
                "average_time": 0.0,
            }
        
        passed = sum(1 for r in results if r.passed)
        total = len(results)
        average_score = sum(r.score for r in results) / total
        average_time = sum(r.execution_time for r in results) / total
        
        return {
            "agent_id": agent_id,
            "total_problems": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": passed / total,
            "average_score": average_score,
            "average_time": average_time,
            "best_score": max(r.score for r in results),
            "worst_score": min(r.score for r in results),
        }
    
    def get_leaderboard(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Retorna ranking dos melhores agentes."""
        agent_stats = {}
        
        for result in self.results:
            agent_id = result.agent_id
            if agent_id not in agent_stats:
                agent_stats[agent_id] = {
                    "agent_id": agent_id,
                    "total_problems": 0,
                    "passed": 0,
                    "total_score": 0.0,
                    "total_time": 0.0,
                }
            
            agent_stats[agent_id]["total_problems"] += 1
            if result.passed:
                agent_stats[agent_id]["passed"] += 1
            agent_stats[agent_id]["total_score"] += result.score
            agent_stats[agent_id]["total_time"] += result.execution_time
        
        leaderboard = []
        for agent_id, stats in agent_stats.items():
            total = stats["total_problems"]
            if total > 0:
                leaderboard.append({
                    "agent_id": agent_id,
                    "total_problems": total,
                    "passed": stats["passed"],
                    "pass_rate": stats["passed"] / total,
                    "average_score": stats["total_score"] / total,
                    "average_time": stats["total_time"] / total,
                })
        
        leaderboard.sort(key=lambda x: x["average_score"], reverse=True)
        
        return leaderboard[:limit]
    
    def create_benchmark(self, name: str, problem_ids: List[str]) -> bool:
        """Cria um benchmark com uma lista de problemas."""
        with self._lock:
            self.benchmarks[name] = problem_ids
            self._save_problems()
            
            logger.info("Benchmark criado: %s (%d problemas)", name, len(problem_ids))
            return True
    
    def run_benchmark(self, benchmark_name: str, agent_id: str,
                     solution_generator: Callable[[EvalProblem], str]) -> Dict[str, Any]:
        """Executa um benchmark completo."""
        problem_ids = self.benchmarks.get(benchmark_name, [])
        if not problem_ids:
            return {"error": f"Benchmark não encontrado: {benchmark_name}"}
        
        results = []
        start_time = time.time()
        
        for problem_id in problem_ids:
            problem = self.problems.get(problem_id)
            if not problem:
                continue
            
            try:
                solution = solution_generator(problem)
                result = self.submit_solution(problem_id, agent_id, solution)
                results.append(result)
            except Exception as e:
                logger.error("Erro ao resolver problema %s: %s", problem_id, str(e))
        
        total_time = time.time() - start_time
        
        passed = sum(1 for r in results if r.passed)
        total = len(results)
        average_score = sum(r.score for r in results) / total if total > 0 else 0
        
        return {
            "benchmark": benchmark_name,
            "agent_id": agent_id,
            "total_problems": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": passed / total if total > 0 else 0,
            "average_score": average_score,
            "total_time": total_time,
            "average_time": total_time / total if total > 0 else 0,
            "results": [
                {
                    "problem_id": r.problem_id,
                    "passed": r.passed,
                    "score": r.score,
                    "execution_time": r.execution_time,
                }
                for r in results
            ]
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas gerais do framework."""
        with self._lock:
            total_problems = len(self.problems)
            total_results = len(self.results)
            total_benchmarks = len(self.benchmarks)
            
            type_counts = {}
            difficulty_counts = {}
            
            for problem in self.problems.values():
                type_counts[problem.eval_type.value] = type_counts.get(problem.eval_type.value, 0) + 1
                difficulty_counts[problem.difficulty.value] = difficulty_counts.get(problem.difficulty.value, 0) + 1
            
            pass_rate = 0.0
            if total_results > 0:
                passed = sum(1 for r in self.results if r.passed)
                pass_rate = passed / total_results
            
            return {
                "total_problems": total_problems,
                "total_results": total_results,
                "total_benchmarks": total_benchmarks,
                "pass_rate": pass_rate,
                "problems_by_type": type_counts,
                "problems_by_difficulty": difficulty_counts,
                "last_updated": time.time(),
            }


class HumanEvalGenerator:
    """Gerador de problemas no estilo HumanEval."""
    
    @staticmethod
    def create_problem(name: str, description: str, function_signature: str,
                      test_cases: List[Dict[str, Any]], difficulty: EvalDifficulty = EvalDifficulty.MEDIUM) -> EvalProblem:
        """Cria um problema no estilo HumanEval."""
        problem_id = hashlib.md5(f"{name}:{description}".encode()).hexdigest()[:12]
        
        return EvalProblem(
            id=problem_id,
            name=name,
            description=description,
            eval_type=EvalType.HUMANEVAL,
            difficulty=difficulty,
            input_template=function_signature,
            expected_output="",
            test_cases=test_cases,
            context={"function_signature": function_signature},
        )
    
    @staticmethod
    def create_sample_problems() -> List[EvalProblem]:
        """Cria problemas de exemplo."""
        problems = []
        
        problem1 = HumanEvalGenerator.create_problem(
            name="Two Sum",
            description="Dada uma lista de números inteiros e um alvo, retorne os índices dos dois números que somam o alvo.",
            function_signature="def two_sum(nums: List[int], target: int) -> Tuple[int, int]:",
            test_cases=[
                {"input": {"nums": [2, 7, 11, 15], "target": 9}, "expected": (0, 1)},
                {"input": {"nums": [3, 2, 4], "target": 6}, "expected": (1, 2)},
                {"input": {"nums": [3, 3], "target": 6}, "expected": (0, 1)},
            ],
            difficulty=EvalDifficulty.EASY,
        )
        problems.append(problem1)
        
        problem2 = HumanEvalGenerator.create_problem(
            name="FizzBuzz",
            description="Retorne uma lista de números de 1 a n, onde múltiplos de 3 são 'Fizz', múltiplos de 5 são 'Buzz', e múltiplos de ambos são 'FizzBuzz'.",
            function_signature="def fizzbuzz(n: int) -> List[str]:",
            test_cases=[
                {"input": {"n": 15}, "expected": ["1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8", "Fizz", "Buzz", "11", "Fizz", "13", "14", "FizzBuzz"]},
                {"input": {"n": 5}, "expected": ["1", "2", "Fizz", "4", "Buzz"]},
            ],
            difficulty=EvalDifficulty.EASY,
        )
        problems.append(problem2)
        
        problem3 = HumanEvalGenerator.create_problem(
            name="Binary Search",
            description="Implemente a busca binária para encontrar o índice de um elemento em uma lista ordenada.",
            function_signature="def binary_search(arr: List[int], target: int) -> int:",
            test_cases=[
                {"input": {"arr": [1, 2, 3, 4, 5], "target": 3}, "expected": 2},
                {"input": {"arr": [1, 2, 3, 4, 5], "target": 6}, "expected": -1},
                {"input": {"arr": [], "target": 1}, "expected": -1},
            ],
            difficulty=EvalDifficulty.MEDIUM,
        )
        problems.append(problem3)
        
        return problems


class MBPPGenerator:
    """Gerador de problemas no estilo MBPP (Mostly Basic Python Problems)."""
    
    @staticmethod
    def create_problem(name: str, description: str, solution_template: str,
                      test_cases: List[Dict[str, Any]], difficulty: EvalDifficulty = EvalDifficulty.EASY) -> EvalProblem:
        """Cria um problema no estilo MBPP."""
        problem_id = hashlib.md5(f"mbpp:{name}:{description}".encode()).hexdigest()[:12]
        
        return EvalProblem(
            id=problem_id,
            name=name,
            description=description,
            eval_type=EvalType.MBPP,
            difficulty=difficulty,
            input_template=solution_template,
            expected_output="",
            test_cases=test_cases,
            context={"solution_template": solution_template},
        )


class SWEBenchGenerator:
    """Gerador de problemas no estilo SWE-bench."""
    
    @staticmethod
    def create_problem(name: str, description: str, repo_context: str,
                      test_patches: str, difficulty: EvalDifficulty = EvalDifficulty.HARD) -> EvalProblem:
        """Cria um problema no estilo SWE-bench."""
        problem_id = hashlib.md5(f"swe:{name}:{description}".encode()).hexdigest()[:12]
        
        return EvalProblem(
            id=problem_id,
            name=name,
            description=description,
            eval_type=EvalType.SWE_BENCH,
            difficulty=difficulty,
            input_template=repo_context,
            expected_output=test_patches,
            test_cases=[{"type": "test_patch", "content": test_patches}],
            context={"repo_context": repo_context},
        )


eval_framework = EvalFramework()

human_eval_generator = HumanEvalGenerator()
mbpp_generator = MBPPGenerator()
swe_bench_generator = SWEBenchGenerator()