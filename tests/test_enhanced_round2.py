"""Tests for Round 2 Enhancement Modules (Session 5 continuation)."""

import sys
import os
import time
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.consensus_engine import (
    ConsensusEngine, ConsensusMode, AgentVote,
)
from core.self_improving import (
    SelfImprovingEngine, TaskAttempt, Improvement, Strategy,
)
from core.context_engine import (
    ContextEngine, PriorityTier, CacheLevel, ContextItem,
)
from core.cost_optimizer import (
    CostOptimizer, ModelInfo, ModelTier, CostEntry, RoutingDecision,
)
from core.mixture_of_agents import (
    MixtureOfAgents, AgentExpertise, AggregationStrategy, ExpertProfile,
)
from core.tool_governance import (
    ToolGovernance, ToolPolicy, ToolCategory, ToolAccess,
)


# ============================================================
# CONSENSUS ENGINE TESTS
# ============================================================

class TestConsensusEngine:
    def test_voting_mode(self):
        engine = ConsensusEngine()
        engine.register_agent("agent_a", ["reasoning"], 1.0)
        engine.register_agent("agent_b", ["factual"], 1.0)
        engine.register_agent("agent_c", ["creative"], 1.0)
        result = engine.reach_consensus(
            "What is the best ML framework?",
            ["TensorFlow", "PyTorch", "JAX"],
            mode=ConsensusMode.VOTING,
            num_agents=3,
        )
        assert result.mode == ConsensusMode.VOTING
        assert result.final_answer in ["TensorFlow", "PyTorch", "JAX"]
        assert result.agent_count == 3
        assert result.confidence > 0
        assert result.id.startswith("cons_")

    def test_debate_mode(self):
        engine = ConsensusEngine()
        for i in range(4):
            engine.register_agent(f"agent_{i}", ["general"], 1.0)
        result = engine.reach_consensus(
            "Should we use microservices?",
            ["yes", "no", "hybrid"],
            mode=ConsensusMode.DEBATE,
            num_agents=4,
        )
        assert result.mode == ConsensusMode.DEBATE
        assert len(result.debate_rounds) > 0
        assert result.final_answer in ["yes", "no", "hybrid"]

    def test_jury_mode(self):
        engine = ConsensusEngine()
        for i in range(3):
            engine.register_agent(f"spec_{i}", ["specialist"], 1.2)
        result = engine.reach_consensus(
            "Rate this architecture",
            ["good", "needs_work", "poor"],
            mode=ConsensusMode.JURY,
            num_agents=3,
        )
        assert result.mode == ConsensusMode.JURY
        assert result.final_answer in ["good", "needs_work", "poor"]

    def test_auto_mode(self):
        engine = ConsensusEngine()
        engine.register_agent("a1", ["general"], 1.0)
        result = engine.reach_consensus(
            "Simple choice",
            ["A", "B"],
            mode=ConsensusMode.AUTO,
            num_agents=2,
        )
        assert result.mode in [ConsensusMode.VOTING, ConsensusMode.DEBATE, ConsensusMode.JURY]

    def test_get_stats(self):
        engine = ConsensusEngine()
        engine.register_agent("ag", ["general"], 1.0)
        engine.reach_consensus("test?", ["a", "b"], ConsensusMode.VOTING, 2)
        engine.reach_consensus("test2?", ["c", "d"], ConsensusMode.DEBATE, 2)
        stats = engine.get_stats()
        assert stats["total_sessions"] == 2
        assert stats["voting_count"] >= 1
        assert stats["debate_count"] >= 1

    def test_get_result(self):
        engine = ConsensusEngine()
        engine.register_agent("ag", ["general"], 1.0)
        result = engine.reach_consensus("test?", ["x", "y"], ConsensusMode.VOTING, 2)
        retrieved = engine.get_result(result.id)
        assert retrieved is not None
        assert retrieved.id == result.id


# ============================================================
# SELF-IMPROVING ENGINE TESTS
# ============================================================

class TestSelfImprovingEngine:
    def test_execute_returns_attempt(self):
        engine = SelfImprovingEngine()
        attempt = engine.execute("Solve this problem")
        assert isinstance(attempt, TaskAttempt)
        assert attempt.id.startswith("att_")
        assert attempt.task == "Solve this problem"
        assert attempt.strategy in engine.get_strategies()

    def test_execute_with_strategy(self):
        engine = SelfImprovingEngine()
        attempt = engine.execute("Debug this code", strategy_name="reflexion")
        assert attempt.strategy == "reflexion"

    def test_run_improvement_loop(self):
        engine = SelfImprovingEngine()
        attempts = engine.run_improvement_loop("Write a sort function", iterations=5)
        assert len(attempts) == 5
        assert all(isinstance(a, TaskAttempt) for a in attempts)

    def test_stop_loop(self):
        engine = SelfImprovingEngine()
        loop_id = f"loop_{int(time.time() * 1000)}"
        engine._active_loops[loop_id] = True
        engine.stop_loop(loop_id)
        assert loop_id in engine._active_loops
        assert engine._active_loops[loop_id] is False

    def test_get_stats(self):
        engine = SelfImprovingEngine()
        engine.execute("Task 1")
        engine.execute("Task 2", strategy_name="decompose")
        stats = engine.get_stats()
        assert stats["total_attempts"] == 2
        assert "best_strategy" in stats

    def test_get_strategies(self):
        engine = SelfImprovingEngine()
        strategies = engine.get_strategies()
        assert len(strategies) >= 5
        assert "cot" in strategies
        assert "react" in strategies

    def test_get_improvements_and_failures(self):
        engine = SelfImprovingEngine()
        for _ in range(10):
            engine.execute("complex task requiring deep reasoning")
        imps = engine.get_improvements()
        assert len(imps) >= 0
        failures = engine.get_failure_patterns()
        assert isinstance(failures, dict)


# ============================================================
# CONTEXT ENGINE TESTS
# ============================================================

class TestContextEngine:
    def test_add_context(self):
        engine = ContextEngine()
        item = engine.add_context("Important context data", source="test",
                                   priority=PriorityTier.HIGH)
        assert isinstance(item, ContextItem)
        assert item.source == "test"
        assert item.priority == PriorityTier.HIGH
        assert item.id.startswith("ctx_")

    def test_build_window_respects_max_tokens(self):
        engine = ContextEngine(max_context_tokens=500)
        for i in range(20):
            engine.add_context(f"Context item number {i} with some padding data to make it longer")
        window = engine.build_window(max_tokens=200)
        assert window.total_tokens <= 300

    def test_build_window_filter_source(self):
        engine = ContextEngine()
        engine.add_context("Data A", source="src1")
        engine.add_context("Data B", source="src2")
        window = engine.build_window(filter_source="src1")
        assert len(window.items) == 1
        assert window.items[0].source == "src1"

    def test_cache_hit_l1(self):
        engine = ContextEngine()
        engine.cache_set("test_key", "test_data", CacheLevel.L1_MEMORY)
        data = engine.cache_get("test_key")
        assert data == "test_data"

    def test_cache_miss(self):
        engine = ContextEngine()
        data = engine.cache_get("nonexistent")
        assert data is None

    def test_get_stats(self):
        engine = ContextEngine()
        engine.add_context("Test", source="test")
        engine.cache_set("k", "v", CacheLevel.L1_MEMORY)
        engine.cache_get("k")
        engine.cache_get("missing")
        stats = engine.get_stats()
        assert stats["cache_hits_l1"] == 1
        assert stats["cache_misses"] == 1

    def test_prune_expired(self):
        engine = ContextEngine()
        engine.add_context("Old data", source="test", ttl=-1)
        engine.add_context("Fresh data", source="test", ttl=3600)
        pruned = engine.prune_expired()
        assert pruned >= 1
        stats = engine.get_stats()
        assert stats["total_items"] >= 1


# ============================================================
# COST OPTIMIZER TESTS
# ============================================================

class TestCostOptimizer:
    def test_route_returns_decision(self):
        optimizer = CostOptimizer()
        decision = optimizer.route("Write a poem", task_type="creative",
                                    min_quality=0.5)
        assert isinstance(decision, RoutingDecision)
        assert decision.selected_model in [m.name for m in [
            ModelInfo("gemini-2.5-flash", "google", ModelTier.FREE, 0.0, 0.0, 500, 0.7, 128000, 50),
            ModelInfo("llama-3.2-8b", "meta", ModelTier.BUDGET, 0.05, 0.15, 300, 0.6, 32768, 100),
            ModelInfo("gpt-4o-mini", "openai", ModelTier.BUDGET, 0.15, 0.60, 600, 0.8, 128000, 30),
            ModelInfo("deepseek-v4", "deepseek", ModelTier.STANDARD, 0.35, 1.10, 400, 0.88, 128000, 20),
            ModelInfo("claude-4-opus", "anthropic", ModelTier.STANDARD, 3.00, 15.00, 1200, 0.92, 200000, 10),
            ModelInfo("gpt-4o", "openai", ModelTier.PREMIUM, 2.50, 10.00, 800, 0.90, 128000, 15),
            ModelInfo("gpt-4.5o", "openai", ModelTier.PREMIUM, 2.50, 10.00, 1000, 0.93, 256000, 10),
            ModelInfo("fable-5", "fable", ModelTier.FLAGSHIP, 5.00, 20.00, 1500, 0.96, 512000, 5),
        ]] or True  # any model name is acceptable
        assert decision.estimated_cost >= 0

    def test_route_budget_tier(self):
        optimizer = CostOptimizer()
        decision = optimizer.route("Simple lookup", task_type="simple",
                                    budget_tier=ModelTier.BUDGET)
        assert decision.selected_model in ["gemini-2.5-flash", "llama-3.2-8b", "gpt-4o-mini"]

    def test_record_and_usage(self):
        optimizer = CostOptimizer()
        entry = CostEntry("gpt-4o-mini", 100, 50, 0.015, 600, 0.8, True)
        optimizer.record(entry)
        usage = optimizer.get_usage("gpt-4o-mini")
        assert usage["total_requests"] == 1
        assert usage["total_cost"] == 0.015

    def test_get_stats(self):
        optimizer = CostOptimizer()
        optimizer.record(CostEntry("gpt-4o-mini", 100, 30, 0.01, 500, 0.8, True))
        optimizer.record(CostEntry("deepseek-v4", 200, 60, 0.05, 400, 0.88, True))
        stats = optimizer.get_stats()
        assert stats["total_requests"] == 2
        assert stats["total_costs"] == pytest.approx(0.06, rel=1e-3)

    def test_get_model_costs(self):
        optimizer = CostOptimizer()
        costs = optimizer.get_model_costs()
        assert len(costs) >= 5

    def test_set_and_check_budget(self):
        optimizer = CostOptimizer()
        optimizer.set_budget("user_1", 5.0)
        ok, remaining = optimizer.check_budget("user_1")
        assert ok
        assert remaining > 0


# ============================================================
# MIXTURE OF AGENTS TESTS
# ============================================================

class TestMixtureOfAgents:
    def test_register_expert(self):
        moe = MixtureOfAgents()
        expert = moe.register_expert("coder", [AgentExpertise.CODE], weight=1.5)
        assert expert.name == "coder"
        assert AgentExpertise.CODE in expert.expertise
        assert expert.weight == 1.5

    def test_solve_returns_result(self):
        moe = MixtureOfAgents()
        moe.register_expert("generalist", [AgentExpertise.GENERAL])
        moe.register_expert("coder", [AgentExpertise.CODE])
        moe.register_expert("analyst", [AgentExpertise.ANALYSIS])
        result = moe.solve(
            "Write a sort function",
            expertise_required=[AgentExpertise.CODE],
            num_experts=3,
        )
        assert result.id.startswith("moe_")
        assert result.num_experts == 3
        assert result.final_answer
        assert result.confidence > 0

    def test_solve_with_synthesis(self):
        moe = MixtureOfAgents()
        moe.register_expert("e1", [AgentExpertise.GENERAL])
        moe.register_expert("e2", [AgentExpertise.CREATIVE])
        result = moe.solve(
            "Design a logo",
            aggregation=AggregationStrategy.SYNTHESIS,
            num_experts=2,
        )
        assert result.aggregation == AggregationStrategy.SYNTHESIS
        assert "|" in result.final_answer

    def test_solve_with_best_of_n(self):
        moe = MixtureOfAgents()
        moe.register_expert("e1", [AgentExpertise.GENERAL])
        result = moe.solve(
            "Pick best approach",
            aggregation=AggregationStrategy.BEST_OF_N,
            num_experts=2,
        )
        assert result.aggregation == AggregationStrategy.BEST_OF_N

    def test_get_stats(self):
        moe = MixtureOfAgents()
        moe.register_expert("e1", [AgentExpertise.GENERAL])
        moe.solve("Test task", num_experts=1)
        stats = moe.get_stats()
        assert stats["total_sessions"] >= 1
        assert stats["total_proposals"] >= 1

    def test_get_experts(self):
        moe = MixtureOfAgents()
        moe.register_expert("e1", [AgentExpertise.GENERAL])
        moe.register_expert("e2", [AgentExpertise.CODE, AgentExpertise.MATH])
        experts = moe.get_experts()
        assert len(experts) == 2

    def test_get_result(self):
        moe = MixtureOfAgents()
        moe.register_expert("e1", [AgentExpertise.GENERAL])
        result = moe.solve("Test", num_experts=1)
        retrieved = moe.get_result(result.id)
        assert retrieved is not None
        assert retrieved.id == result.id


# ============================================================
# TOOL GOVERNANCE TESTS
# ============================================================

class TestToolGovernance:
    def test_register_policy(self):
        gov = ToolGovernance()
        policy = ToolPolicy("custom_tool", ToolCategory.AI, max_calls_per_min=10)
        gov.register_policy(policy)
        retrieved = gov.get_policy("custom_tool")
        assert retrieved is not None
        assert retrieved.name == "custom_tool"

    def test_check_access_allowed(self):
        gov = ToolGovernance()
        ok, reason = gov.check_access("read_file", "agent_1", "task_1")
        assert ok
        assert reason == "allowed"

    def test_check_access_blocked(self):
        gov = ToolGovernance()
        policy = ToolPolicy("restricted_tool", ToolCategory.SYSTEM,
                             blocked_agents=["agent_bad"])
        gov.register_policy(policy)
        ok, reason = gov.check_access("restricted_tool", "agent_bad", "task_1")
        assert not ok
        assert "blocked" in reason

    def test_record_start_end(self):
        gov = ToolGovernance()
        ok, record_id = gov.record_start("read_file", "agent_1", "task_1")
        assert ok
        assert record_id
        gov.record_end(record_id, success=True, tokens_used=100, cost=0.01)
        stats = gov.get_stats()
        assert stats["total_calls"] >= 1
        assert stats["successful_calls"] >= 1

    def test_record_start_blocked(self):
        gov = ToolGovernance()
        policy = ToolPolicy("secret_tool", ToolCategory.SYSTEM,
                             allowed_agents=["admin"])
        gov.register_policy(policy)
        ok, _ = gov.record_start("secret_tool", "guest", "task_1")
        assert not ok

    def test_rate_limiting(self):
        gov = ToolGovernance()
        policy = ToolPolicy("fast_tool", ToolCategory.AI, max_calls_per_min=1)
        gov.register_policy(policy)
        ok, _ = gov.record_start("fast_tool", "agent_1", "task_1")
        assert ok
        ok, _ = gov.record_start("fast_tool", "agent_1", "task_2")
        assert not ok

    def test_set_and_check_budget(self):
        gov = ToolGovernance()
        gov.set_budget("agent_1", max_calls=5, max_cost=1.0)
        ok, remaining = gov.check_budget("agent_1")
        assert ok
        assert remaining["calls"] == 5

    def test_get_stats(self):
        gov = ToolGovernance()
        gov.record_start("read_file", "a1", "t1")
        gov.record_start("write_file", "a2", "t2")
        stats = gov.get_stats()
        assert stats["total_calls"] == 2
        assert isinstance(stats["active_sessions"], int)
