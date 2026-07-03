"""
Comprehensive integration check for MYTHOS AI modules.
Verifies all Western AI, Asian AI, and Global AI modules are properly integrated.
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def check_module_imports():
    """Check if all critical modules can be imported."""
    modules = [
        "western_ai.western_ai_integration",
        "asian_ai.asian_ai_integration",
        "core.global_ai_integration",
        "agents.western_ai_agent",
        "agents.asian_ai_agent",
        "agents.global_ai_agent",
        "tools.tools",
    ]
    
    results = {}
    for module in modules:
        try:
            __import__(module)
            results[module] = "OK"
        except Exception as e:
            results[module] = f"ERROR: {e}"
    
    return results


def check_tools_registration():
    """Check if all tools are properly registered."""
    try:
        from tools.tools import TOOLS
        
        required_tools = ["asian_ai", "western_ai", "global_ai"]
        missing = [t for t in required_tools if t not in TOOLS]
        
        return {
            "total_tools": len(TOOLS),
            "required_tools": required_tools,
            "missing_tools": missing,
            "status": "OK" if not missing else f"MISSING: {missing}"
        }
    except Exception as e:
        return {"status": f"ERROR: {e}"}


def check_agents_registration():
    """Check if all agents are properly registered."""
    try:
        from agents import (
            AsianAIAgent, asian_ai_agent,
            WesternAIAgent, western_ai_agent,
            GlobalAIAgent, global_ai_agent,
        )
        
        return {
            "asian_ai_agent": "OK" if asian_ai_agent else "MISSING",
            "western_ai_agent": "OK" if western_ai_agent else "MISSING",
            "global_ai_agent": "OK" if global_ai_agent else "MISSING",
            "status": "OK"
        }
    except Exception as e:
        return {"status": f"ERROR: {e}"}


def check_western_ai_repos():
    """Check Western AI repos are accessible."""
    try:
        from western_ai.western_ai_integration import get_western_ai_hub
        
        hub = get_western_ai_hub()
        summary = hub.get_summary()
        
        return {
            "total_repos": summary["total_repos"],
            "total_stars": summary["total_stars"],
            "countries": list(summary["by_country"].keys()),
            "status": "OK" if summary["total_repos"] > 0 else "NO REPOS"
        }
    except Exception as e:
        return {"status": f"ERROR: {e}"}


def check_global_ai_repos():
    """Check Global AI repos are accessible."""
    try:
        from core.global_ai_integration import global_ai
        
        summary = global_ai.get_summary()
        
        return {
            "total_repos": summary["total_repos"],
            "total_stars": summary["total_stars"],
            "regions": list(summary["by_region"].keys()),
            "status": "OK" if summary["total_repos"] > 0 else "NO REPOS"
        }
    except Exception as e:
        return {"status": f"ERROR: {e}"}


def check_pip_packages():
    """Check if critical pip packages are installed."""
    packages = {
        "langchain": "langchain",
        "diffusers": "diffusers",
        "spacy": "spacy",
        "cohere": "cohere",
        "torch": "pytorch",
        "tensorflow": "tensorflow",
    }
    
    results = {}
    for pkg, name in packages.items():
        try:
            __import__(pkg)
            results[name] = "INSTALLED"
        except ImportError:
            results[name] = "NOT INSTALLED"
    
    return results


def main():
    """Run all integration checks."""
    print("=" * 70)
    print("  MYTHOS AI - Integration Check")
    print("=" * 70)
    
    # 1. Module imports
    print("\n1. Module Imports:")
    imports = check_module_imports()
    for module, status in imports.items():
        print(f"  [{status}] {module}")
    
    # 2. Tools registration
    print("\n2. Tools Registration:")
    tools = check_tools_registration()
    print(f"  Total tools: {tools.get('total_tools', 'N/A')}")
    print(f"  Status: {tools.get('status', 'UNKNOWN')}")
    if tools.get('missing_tools'):
        print(f"  Missing: {tools['missing_tools']}")
    
    # 3. Agents registration
    print("\n3. Agents Registration:")
    agents = check_agents_registration()
    for agent, status in agents.items():
        if agent != "status":
            print(f"  [{status}] {agent}")
    print(f"  Overall: {agents.get('status', 'UNKNOWN')}")
    
    # 4. Western AI repos
    print("\n4. Western AI Repos:")
    western = check_western_ai_repos()
    print(f"  Total repos: {western.get('total_repos', 'N/A')}")
    print(f"  Total stars: {western.get('total_stars', 'N/A')}")
    print(f"  Countries: {western.get('countries', [])}")
    print(f"  Status: {western.get('status', 'UNKNOWN')}")
    
    # 5. Global AI repos
    print("\n5. Global AI Repos:")
    global_ai = check_global_ai_repos()
    print(f"  Total repos: {global_ai.get('total_repos', 'N/A')}")
    print(f"  Total stars: {global_ai.get('total_stars', 'N/A')}")
    print(f"  Regions: {global_ai.get('regions', [])}")
    print(f"  Status: {global_ai.get('status', 'UNKNOWN')}")
    
    # 6. Pip packages
    print("\n6. Pip Packages:")
    packages = check_pip_packages()
    for pkg, status in packages.items():
        print(f"  [{status}] {pkg}")
    
    # Summary
    print("\n" + "=" * 70)
    all_ok = (
        all(v == "OK" for v in imports.values()) and
        tools.get("status") == "OK" and
        agents.get("status") == "OK" and
        western.get("status") == "OK" and
        global_ai.get("status") == "OK"
    )
    
    if all_ok:
        print("  ALL INTEGRATIONS OK!")
    else:
        print("  SOME INTEGRATIONS HAVE ISSUES")
    print("=" * 70)


if __name__ == "__main__":
    main()
