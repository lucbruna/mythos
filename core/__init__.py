"""
MYTHOS AI v4.0 - Core Intelligence Modules

Módulos principais do sistema de inteligência Mythos AI.
Integra o que há de mais avançado em agentes AI em 2026.
"""

from core.dspy_integration import (
    dspy_engine, DSPyEngine, SignatureCompiler, PromptOptimizer,
    Signature, SignatureField, FieldType,
)

from core.mem0_integration import (
    memory_orchestrator, get_memory, AgentMemory, MemoryStore,
    MemoryOrchestrator, MemoryItem, MemoryConfig,
)

from core.goal_oriented_agent import (
    goal_agent, GoalOrientedAgent, Goal, GoalResult, SubTask,
    GoalStatus, GoalDecomposer,
)

from core.process_reward_model import (
    prm_orchestrator, ProcessRewardModel, PRMConfig, PRMOrchestrator,
    ReasoningStep, VerificationResult,
)

from core.a2a_protocol import (
    a2a_protocol_v2, a2a_protocol, A2AProtocolV2,
    AgentCard, AgentCapability, AgentStatus, AgentRegistry,
    A2ATask, A2AResponse, TaskStatus, SSEStream,
)

__all__ = [
    "dspy_engine", "DSPyEngine", "SignatureCompiler", "PromptOptimizer",
    "memory_orchestrator", "get_memory", "AgentMemory", "MemoryStore",
    "goal_agent", "GoalOrientedAgent", "Goal", "GoalResult",
    "prm_orchestrator", "ProcessRewardModel", "PRMConfig",
    "a2a_protocol_v2", "a2a_protocol", "A2AProtocolV2",
    "AgentCard", "AgentCapability", "AgentRegistry",
]
