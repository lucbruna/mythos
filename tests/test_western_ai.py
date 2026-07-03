"""
Tests for Western AI Integration and Global AI Hub modules.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from western_ai.western_ai_integration import get_western_ai_hub, WesternAIHub
from core.global_ai_integration import get_global_ai_hub, GlobalAIHub


def test_western_ai_hub_singleton():
    """Test that WesternAIHub is a singleton."""
    hub1 = get_western_ai_hub()
    hub2 = get_western_ai_hub()
    assert hub1 is hub2, "WesternAIHub should be a singleton"


def test_western_ai_hub_repos():
    """Test that WesternAIHub has repos."""
    hub = get_western_ai_hub()
    assert len(hub.repos) > 0, "WesternAIHub should have repos"
    assert "langchain" in hub.repos, "LangChain should be in repos"
    assert "ollama" in hub.repos, "Ollama should be in repos"


def test_western_ai_hub_summary():
    """Test WesternAIHub summary."""
    hub = get_western_ai_hub()
    summary = hub.get_summary()
    assert "total_repos" in summary, "Summary should have total_repos"
    assert "total_stars" in summary, "Summary should have total_stars"
    assert summary["total_repos"] > 0, "Should have repos"


def test_global_ai_hub_singleton():
    """Test that GlobalAIHub is a singleton."""
    hub1 = get_global_ai_hub()
    hub2 = get_global_ai_hub()
    assert hub1 is hub2, "GlobalAIHub should be a singleton"


def test_global_ai_hub_repos():
    """Test that GlobalAIHub has repos from both regions."""
    hub = get_global_ai_hub()
    assert len(hub.repos) > 0, "GlobalAIHub should have repos"
    
    asia_repos = hub.get_by_region("asia")
    west_repos = hub.get_by_region("west")
    
    assert len(asia_repos) > 0, "Should have Asian repos"
    assert len(west_repos) > 0, "Should have Western repos"


def test_global_ai_hub_search():
    """Test GlobalAIHub search functionality."""
    hub = get_global_ai_hub()
    
    # Search by query
    results = hub.search_repos("langchain")
    assert len(results) > 0, "Search for langchain should return results"
    
    # Search by region
    asia_results = hub.get_by_region("asia")
    assert len(asia_results) > 0, "Should have Asian repos"
    
    # Search by country
    usa_results = hub.get_by_country("usa")
    assert len(usa_results) > 0, "Should have USA repos"


def test_global_ai_hub_summary():
    """Test GlobalAIHub summary."""
    hub = get_global_ai_hub()
    summary = hub.get_summary()
    assert "total_repos" in summary, "Summary should have total_repos"
    assert "total_stars" in summary, "Summary should have total_stars"
    assert "by_region" in summary, "Summary should have by_region"
    assert summary["total_repos"] > 0, "Should have repos"


if __name__ == "__main__":
    print("Running Western AI Integration tests...")
    
    test_western_ai_hub_singleton()
    print("[OK] WesternAIHub singleton test passed")
    
    test_western_ai_hub_repos()
    print("[OK] WesternAIHub repos test passed")
    
    test_western_ai_hub_summary()
    print("[OK] WesternAIHub summary test passed")
    
    test_global_ai_hub_singleton()
    print("[OK] GlobalAIHub singleton test passed")
    
    test_global_ai_hub_repos()
    print("[OK] GlobalAIHub repos test passed")
    
    test_global_ai_hub_search()
    print("[OK] GlobalAIHub search test passed")
    
    test_global_ai_hub_summary()
    print("[OK] GlobalAIHub summary test passed")
    
    print("\nAll tests passed!")
