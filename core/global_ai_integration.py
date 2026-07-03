"""
MYTHOS AI - Global AI Integration Hub
======================================
Unifies Asian and Western AI repositories into a single hub.
Provides comprehensive access to all 43+ cloned AI repos from around the world.
"""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from western_ai.western_ai_integration import get_western_ai_hub, WesternAIHub, RepoInfo as WesternRepoInfo

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent


@dataclass
class GlobalRepoInfo:
    name: str
    path: Path
    region: str  # "asia" or "west"
    country: str
    category: str
    stars: int = 0
    license: str = ""
    description: str = ""
    installed: bool = False
    pip_installed: bool = False


class GlobalAIHub:
    """Unified hub for all AI repos from Asia and the West."""

    def __init__(self):
        self.western_hub = get_western_ai_hub()
        self.asian_hub = None
        self.repos: Dict[str, GlobalRepoInfo] = {}
        self._load_asian_hub()
        self._merge_repos()

    def _load_asian_hub(self):
        """Load Asian AI hub if available."""
        try:
            from asian_ai.asian_ai_integration import get_asian_ai_hub
            self.asian_hub = get_asian_ai_hub()
            logger.info("Asian AI Hub loaded successfully")
        except ImportError as e:
            logger.warning(f"Could not load Asian AI Hub: {e}")

    def _merge_repos(self):
        """Merge repos from both hubs into unified registry."""
        # Add Western repos
        for name, repo in self.western_hub.repos.items():
            self.repos[name] = GlobalRepoInfo(
                name=repo.name,
                path=repo.path,
                region="west",
                country=repo.country,
                category=repo.category,
                stars=repo.stars,
                license=repo.license,
                description=repo.description,
                installed=repo.installed,
                pip_installed=repo.pip_installed,
            )

        # Add Asian repos if available
        if self.asian_hub:
            for name, repo in self.asian_hub.repos.items():
                self.repos[name] = GlobalRepoInfo(
                    name=repo.name,
                    path=repo.path,
                    region="asia",
                    country=repo.country,
                    category=repo.category,
                    stars=repo.stars,
                    license=repo.license,
                    description=repo.description,
                    installed=repo.installed,
                    pip_installed=repo.pip_installed,
                )

    def get_summary(self) -> Dict[str, Any]:
        """Get comprehensive summary of all repos."""
        by_region = {"asia": [], "west": []}
        by_country = {}
        by_category = {}

        for repo in self.repos.values():
            by_region[repo.region].append(repo)
            by_country.setdefault(repo.country, []).append(repo)
            by_category.setdefault(repo.category, []).append(repo)

        return {
            "total_repos": len(self.repos),
            "total_stars": sum(r.stars for r in self.repos.values()),
            "by_region": {k: len(v) for k, v in by_region.items()},
            "by_country": {k: len(v) for k, v in by_country.items()},
            "by_category": {k: len(v) for k, v in by_category.items()},
            "pip_installed": sum(1 for r in self.repos.values() if r.pip_installed),
        }

    def search_repos(self, query: str, region: str = None, country: str = None, category: str = None) -> List[GlobalRepoInfo]:
        """Search repos with filters."""
        results = []
        for repo in self.repos.values():
            if region and repo.region != region:
                continue
            if country and repo.country.lower() != country.lower():
                continue
            if category and repo.category.lower() != category.lower():
                continue
            if query and query.lower() not in repo.name.lower() and query.lower() not in repo.description.lower():
                continue
            results.append(repo)
        return results

    def get_by_category(self, category: str) -> List[GlobalRepoInfo]:
        """Get all repos in a category."""
        return [r for r in self.repos.values() if r.category.lower() == category.lower()]

    def get_by_country(self, country: str) -> List[GlobalRepoInfo]:
        """Get all repos from a country."""
        return [r for r in self.repos.values() if r.country.lower() == country.lower()]

    def get_by_region(self, region: str) -> List[GlobalRepoInfo]:
        """Get all repos from a region (asia or west)."""
        return [r for r in self.repos.values() if r.region == region]

    def print_status(self):
        """Print formatted status."""
        summary = self.get_summary()
        print(f"\n{'='*70}")
        print(f"  MYTHOS AI - Global AI Hub")
        print(f"  {summary['total_repos']} repos | {summary['total_stars']:,} stars total")
        print(f"  Asia: {summary['by_region'].get('asia', 0)} repos | West: {summary['by_region'].get('west', 0)} repos")
        print(f"{'='*70}")

        # Print by region
        for region, flag in [("asia", "ASIA"), ("west", "WEST")]:
            repos = [r for r in self.repos.values() if r.region == region]
            if repos:
                print(f"\n  [{flag}] ({len(repos)} repos)")
                for r in sorted(repos, key=lambda x: x.stars, reverse=True)[:10]:
                    status = "[pip]" if r.pip_installed else "[clone]"
                    print(f"    {status} {r.name:25s} | {r.country:10s} | {r.category:15s} | {r.stars:>6,} stars")

        print(f"\n{'='*70}\n")


def get_global_ai_hub() -> GlobalAIHub:
    """Singleton for Global AI Hub."""
    if not hasattr(get_global_ai_hub, "_instance"):
        get_global_ai_hub._instance = GlobalAIHub()
    return get_global_ai_hub._instance


global_ai = get_global_ai_hub()


if __name__ == "__main__":
    hub = get_global_ai_hub()
    hub.print_status()
