"""
╔══════════════════════════════════════════════════════════════╗
║     CODEX CLI - End-to-End Coding Agent Command             ║
║                                                              ║
║ CLI command that runs coding tasks with:                     ║
║ - Plan-Act-Observe loop (codex_agent)                        ║
║ - Git integration (branch, commit, diff)                     ║
║ - AGENTS.md project rules                                    ║
║ - Test-debug loop with automatic retry                       ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import sys
import time
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def run_codex_task(
    description: str,
    test_command: str = "pytest",
    auto_commit: bool = False,
    create_branch: bool = False,
    max_corrections: int = 5,
    files_to_read: list = None,
    on_progress: callable = None,
) -> dict:
    """
    Run a coding task end-to-end with git integration.
    
    Args:
        description: What to implement/fix
        test_command: Command to run tests (default: pytest)
        auto_commit: Auto-commit changes on success
        create_branch: Create a new branch for this task
        max_corrections: Max correction attempts
        files_to_read: Files to read for context
        on_progress: Progress callback
        
    Returns:
        Dict with success, results, git info, etc.
    """
    from core.codex_agent import codex_agent
    from core.git_integration import git_integration
    from core.project_rules import project_rules

    if on_progress:
        on_progress(f"🚀 Iniciando tarefa codex: {description[:80]}")

    # Load project rules
    try:
        ruleset = project_rules.load_rules()
        if ruleset.rules:
            if on_progress:
                on_progress(f"📋 {len(ruleset.rules)} regras de projeto carregadas")
    except Exception:
        logger.warning("except Exception suppressed", exc_info=True)

    # Git: get status before starting
    git_status = git_integration.get_status()
    if not git_status.is_git_repo:
        if on_progress:
            on_progress("⚠️ Não é um repositório Git. Pulando integração Git.")
        # Run without git
        result = codex_agent.execute_task(
            description=description,
            test_command=test_command,
            max_corrections=max_corrections,
            files_to_read=files_to_read,
            on_progress=on_progress,
        )
        return result

    # Git: create branch if requested
    branch_name = ""
    if create_branch:
        branch_name = f"codex/{description[:30].replace(' ', '-').lower()}"
        if on_progress:
            on_progress(f"🌿 Criando branch: {branch_name}")
        git_integration.create_branch(branch_name)

    # Git: stash if dirty
    was_dirty = not git_status.is_clean
    if was_dirty and not create_branch:
        if on_progress:
            on_progress("📦 Salvando alterações pendentes (stash)...")
        git_integration.stash(message="codex-task-pre")

    # Run the coding task
    result = codex_agent.execute_task(
        description=description,
        test_command=test_command,
        max_corrections=max_corrections,
        files_to_read=files_to_read,
        on_progress=on_progress,
    )

    # Git: commit on success
    if result.get("success") and auto_commit:
        commit_msg = f"codex: {description[:72]}"
        if on_progress:
            on_progress(f"💾 Commitando: {commit_msg}")
        ok, commit_hash = git_integration.commit(commit_msg, add_all=True)
        if ok:
            result["git_commit"] = commit_hash
            if on_progress:
                on_progress(f"✅ Commit: {commit_hash}")
        else:
            if on_progress:
                on_progress(f"⚠️ Falha ao commitar: {commit_hash}")

    # Git: stash pop if we stashed
    if was_dirty and not create_branch:
        if on_progress:
            on_progress("📦 Restaurando alterações pendentes...")
        git_integration.stash_pop()

    # Add git info to result
    result["git"] = {
        "branch": branch_name or git_status.branch,
        "commit": result.get("git_commit", ""),
        "status": "clean" if git_status.is_clean else "dirty",
    }

    # Show summary
    if on_progress:
        elapsed = result.get("elapsed_seconds", 0)
        edits = result.get("edits_applied", 0)
        corrections = result.get("corrections_made", 0)
        status = "✅" if result.get("success") else "❌"
        on_progress(
            f"{status} Concluído em {elapsed:.1f}s | "
            f"{edits} edições | {corrections} correções"
        )

    return result


def codex_command(args: list = None):
    """
    CLI entry point for the codex command.
    
    Usage:
        python -m core.codex_cli "fix the login bug"
        python -m core.codex_cli --test "npm test" --commit "add user validation"
        python -m core.codex_cli --branch --auto-commit "refactor database layer"
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="🤖 Codex CLI - Coding agent with git integration"
    )
    parser.add_argument(
        "description",
        nargs="?",
        help="Task description (what to implement/fix)"
    )
    parser.add_argument(
        "--test", "-t",
        default="pytest",
        help="Test command (default: pytest)"
    )
    parser.add_argument(
        "--commit", "-c",
        action="store_true",
        help="Auto-commit changes on success"
    )
    parser.add_argument(
        "--branch", "-b",
        action="store_true",
        help="Create a new branch for this task"
    )
    parser.add_argument(
        "--max-corrections", "-m",
        type=int,
        default=5,
        help="Max correction attempts (default: 5)"
    )
    parser.add_argument(
        "--files", "-f",
        nargs="*",
        help="Files to read for context"
    )

    args = parser.parse_args(args)

    if not args.description:
        parser.print_help()
        return

    def _on_progress(msg):
        print(f"  {msg}")

    print(f"\n🤖 Codex CLI - Tarefa de Código\n")
    print(f"  📝 Tarefa: {args.description}")
    print(f"  🧪 Testes: {args.test}")
    print(f"  💾 Commit: {'Sim' if args.commit else 'Não'}")
    print(f"  🌿 Branch: {'Sim' if args.branch else 'Não'}")
    print(f"  🔄 Max correções: {args.max_corrections}")
    print()

    result = run_codex_task(
        description=args.description,
        test_command=args.test,
        auto_commit=args.commit,
        create_branch=args.branch,
        max_corrections=args.max_corrections,
        files_to_read=args.files,
        on_progress=_on_progress,
    )

    # Print result summary
    print()
    if result.get("success"):
        print("✅ Tarefa concluída com sucesso!")
    else:
        print("❌ Tarefa falhou")

    print(f"  ⏱️  Tempo: {result.get('elapsed_seconds', 0):.1f}s")
    print(f"  📝 Edições: {result.get('edits_applied', 0)}")
    print(f"  🔄 Correções: {result.get('corrections_made', 0)}")
    print(f"  🧪 Testes: {result.get('test_runs', 0)} rodadas")

    git_info = result.get("git", {})
    if git_info.get("commit"):
        print(f"  💾 Commit: {git_info['commit']}")

    if result.get("errors"):
        print(f"\n  ⚠️ Erro: {result['errors'][:200]}")

    print()
    return result


if __name__ == "__main__":
    codex_command()
