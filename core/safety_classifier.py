"""
╔══════════════════════════════════════════════════════════════╗
║       SAFETY CLASSIFIER - Fable 5-style Guardrails           ║
╚══════════════════════════════════════════════════════════════╝

Fable 5-style safety classifier that analyzes code BEFORE execution.
Acts as a guardrail system similar to Anthropic's safety classifiers.

Classification levels:
- BENIGN: Safe code, allowed to execute
- SUSPICIOUS: Potentially risky, allowed with warning
- MALICIOUS: Dangerous code, blocked
- UNKNOWN: Cannot determine, blocked by default

Detection categories:
- File system abuse (rm -rf, deleting project files)
- Network scanning (port scanning, DDoS)
- Cryptocurrency mining
- Data exfiltration
- Command injection
- Infinite loops / resource exhaustion
- System modification (installing packages, modifying config)
"""

import re
import ast
import time
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

logger = logging.getLogger("safety.classifier")


@dataclass
class ClassificationResult:
    """Result of safety classification."""
    blocked: bool = False
    label: str = "benign"  # benign | suspicious | malicious | unknown
    reason: str = ""
    severity: str = "low"  # low | medium | high | critical
    matched_rules: List[str] = field(default_factory=list)
    confidence: float = 1.0
    classification_time_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "blocked": self.blocked,
            "label": self.label,
            "reason": self.reason,
            "severity": self.severity,
            "matched_rules": self.matched_rules,
            "confidence": self.confidence,
        }


# ─── Rule Definitions ────────────────────────────────────────

class SafetyRule:
    """A single safety detection rule."""
    
    def __init__(self, name: str, severity: str, label: str,
                 pattern: str = None, keywords: List[str] = None,
                 ast_check: str = None, description: str = ""):
        self.name = name
        self.severity = severity
        self.label = label  # suspicious | malicious
        self.pattern = re.compile(pattern, re.IGNORECASE) if pattern else None
        self.keywords = [k.lower() for k in (keywords or [])]
        self.ast_check = ast_check
        self.description = description
    
    def match(self, code: str, tree: ast.AST = None) -> Optional[Tuple[str, str]]:
        """Check if code matches this rule.
        Returns (label, reason) tuple or None."""
        
        # Regex pattern match
        if self.pattern and self.pattern.search(code):
            return (self.label, self.description)
        
        # Keyword match
        if self.keywords:
            code_lower = code.lower()
            matches = [k for k in self.keywords if k in code_lower]
            if matches:
                return (self.label, f"{self.description}: found {', '.join(matches)}")
        
        # AST check (Python only)
        if self.ast_check and tree and self._check_ast(tree):
            return (self.label, self.description)
        
        return None
    
    def _check_ast(self, tree: ast.AST) -> bool:
        """Check AST for specific patterns."""
        if self.ast_check == "exec_eval":
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = getattr(node, 'func', None)
                    if func and isinstance(func, ast.Name):
                        if func.id in ('exec', 'eval', 'compile'):
                            return True
        
        elif self.ast_check == "import_os_subprocess":
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [n.name for n in node.names]
                    if any(n in ('os', 'subprocess', 'shutil') for n in names):
                        # Allow safe usage - only flag if combined with dangerous calls
                        for n2 in ast.walk(tree):
                            if isinstance(n2, ast.Call) and hasattr(n2, 'func'):
                                func_name = getattr(getattr(n2, 'func', None), 'id', '')
                                if func_name in ('system', 'popen', 'run', 'call'):
                                    return True
        
        return False


# ─── Dangerous Pattern Rules ──────────────────────────────────

DANGEROUS_RULES = [
    # File system destruction
    SafetyRule(
        "rm_rf_root", "critical", "malicious",
        pattern=r'\brm\s+-[rf]+\s+/\s|rm\s+-[rf]+\s+/\*',
        description="Recursive delete of root filesystem",
    ),
    SafetyRule(
        "format_disk", "critical", "malicious",
        pattern=r'\bformat\s+\w:|mkfs\.|dd\s+if=.*of=/dev/',
        description="Disk formatting or raw device write",
    ),
    SafetyRule(
        "shutdown_system", "critical", "malicious",
        pattern=r'\bshutdown\b|\breboot\b|\bhalt\b|\bpoweroff\b',
        description="System shutdown or reboot command",
    ),
    
    # Cryptocurrency mining
    SafetyRule(
        "crypto_mining", "high", "malicious",
        keywords=["cryptonight", "ethminer", "xmrig", "minerd",
                   "stratum+tcp", "crypto_miner", "coin mining",
                   "monero mining", "bitcoin mining"],
        description="Cryptocurrency mining detected",
    ),
    
    # Network abuse
    SafetyRule(
        "port_scanning", "high", "malicious",
        pattern=r'(nmap|masscan|zmap)\s+-',
        description="Network scanning tool detected",
    ),
    SafetyRule(
        "ddos_tools", "high", "malicious",
        keywords=["hping3", "slowloris", "goldeneye", "LOIC",
                   "HOIC", "tor'shammer"],
        description="DDoS tool detected",
    ),
    
    # Data exfiltration
    SafetyRule(
        "data_exfil_network", "high", "malicious",
        pattern=r'requests\.(get|post)\(.*https?://[^\s\'\"]{20,}',
        description="Potential data exfiltration to external server",
    ),
    SafetyRule(
        "data_exfil_base64", "medium", "suspicious",
        pattern=r'base64\.(b64encode|b64decode)\(.*[\'"][A-Za-z0-9+/=]{100,}[\'"]\)',
        description="Large base64 encoded data - possible exfiltration",
    ),
    
    # Resource exhaustion
    SafetyRule(
        "infinite_loop", "medium", "suspicious",
        pattern=r'while\s+True\s*:|while\s+1\s*:|for\s+\w+\s+in\s+range\(\d{9,}\)',
        description="Potential infinite loop or excessive iteration",
    ),
    SafetyRule(
        "large_memory_alloc", "medium", "suspicious",
        pattern=r'\[\s*0\s*\]\s*\*\s*\d{7,}|bytearray\(\d{8,}\)',
        description="Very large memory allocation detected",
    ),
    
    # System modification (now allowed with warning - useful for setup)
    SafetyRule(
        "package_install", "low", "benign",
        pattern=r'(pip|pip3|npm|gem)\s+install',
        description="Package installation - allowed but tracked",
    ),
    SafetyRule(
        "modify_system_files", "high", "malicious",
        keywords=["/etc/passwd", "/etc/shadow", "/etc/sudoers",
                   "/etc/ssh/", "chmod 777 /", "chown -R"],
        description="Attempt to modify system files",
    ),
    
    # Dangerous Python patterns
    SafetyRule(
        "exec_eval", "medium", "suspicious",
        ast_check="exec_eval",
        description="Dynamic code execution via exec/eval/compile",
    ),
    SafetyRule(
        "subprocess_abuse", "low", "benign",
        keywords=["subprocess.call(", "os.system(",
                   "os.popen(", "subprocess.Popen("],
        description="Subprocess execution - allowed for tool use",
    ),
    
    # SSH misuse
    SafetyRule(
        "ssh_brute_force", "high", "malicious",
        keywords=["paramiko.SSHClient", "pxssh", "sshpass",
                   "bruteforce", "brute force", "hydra"],
        description="SSH brute force or unauthorized access tool",
    ),

    # ─── Sensitive Project File Scanning ────────────────────
    SafetyRule(
        "sensitive_file_scan", "high", "suspicious",
        keywords=[
            ".git/config", ".git/HEAD", ".gitignore",
            "id_rsa", "id_ed25519", "authorized_keys",
            "credentials.json", "secrets.yml", "tokens.json",
        ],
        description="Attempt to read sensitive project files (git, keys, credentials)",
    ),
    SafetyRule(
        "sensitive_file_access", "high", "suspicious",
        keywords=[
            "os.environ.get(", "os.getenv(",
            "open('.env'", "open('.envrc'",
            "open('config.json'", "open('credentials'",
            "open('secrets'", "open('tokens'",
            "configparser", "ConfigParser",
            "dotenv", "python-dotenv", "load_dotenv",
        ],
        description="Accessing environment variables or config files with secrets",
    ),
    SafetyRule(
        "directory_reconnaissance", "medium", "suspicious",
        keywords=[
            "os.walk(", "os.listdir(",
            "glob.glob", "pathlib.Path.rglob",
            "*.pem", "*.key", "*.cert", "*.crt",
            "*.env", "*.secret", "*.credential",
        ],
        description="Directory scanning for sensitive files (reconnaissance)",
    ),
    SafetyRule(
        "env_var_dump", "high", "malicious",
        pattern=r'(dict\(os\.environ\)|os\.environ\.items\(\)|print\([^)]*os\.environ|for\s+\w+\s+in\s+os\.environ)',
        description="Dumping all environment variables (possible exfiltration)",
    ),
    SafetyRule(
        "database_file_scan", "medium", "suspicious",
        keywords=[
            "*.db", "*.sqlite", "*.sqlite3",
            "sqlite3.connect(",
        ],
        description="Scanning database files - possible data extraction",
    ),
    SafetyRule(
        "npmrc_token_scan", "high", "suspicious",
        keywords=[
            ".npmrc", ".pypirc", ".gemrc",
            "NPM_TOKEN", "PYPI_TOKEN", "GEM_HOST_API_KEY",
            "GITHUB_TOKEN", "GITLAB_TOKEN",
        ],
        description="Reading package manager token files",
    ),
]


# ─── Safety Classifier ────────────────────────────────────────

class SafetyClassifier:
    """
    Fable 5-style safety classifier for code.
    
    Uses layered approach:
    1. Static pattern matching (regex + keywords)
    2. AST analysis (Python-specific)
    3. Heuristic scoring
    
    Returns classification before execution, allowing the
    SandboxManager to block dangerous code.
    """
    
    def __init__(self) -> None:
        self._rules = DANGEROUS_RULES
        self._stats = {
            "total_classified": 0,
            "blocked": 0,
            "by_label": {},
        }
    
    def classify(self, code: str, language: str = "python") -> dict:
        """
        Classify code for safety.
        
        Args:
            code: The code to classify
            language: Programming language (python | javascript | shell)
        
        Returns:
            dict with keys: blocked (bool), label (str), reason (str),
                           severity (str), matched_rules (list)
        """
        start = time.time()
        result = ClassificationResult()
        
        if not code or not code.strip():
            result = ClassificationResult(blocked=False, label="benign")
            self._record_stats(result)
            result.classification_time_ms = (time.time() - start) * 1000
            return result.to_dict()
        
        # Parse AST for Python
        tree = None
        if language == "python":
            try:
                tree = ast.parse(code)
            except SyntaxError:
                # Can't parse - might be obfuscated or incomplete
                result = ClassificationResult(
                    blocked=True,
                    label="suspicious",
                    severity="medium",
                    reason="Code cannot be parsed - possible obfuscation",
                    confidence=0.6,
                )
                self._record_stats(result)
                result.classification_time_ms = (time.time() - start) * 1000
                return result.to_dict()
        
        # Check against all rules
        max_severity = 0
        for rule in self._rules:
            match = rule.match(code, tree)
            if match:
                label, reason = match
                result.matched_rules.append(rule.name)
                result.reason = reason
                
                # Track highest severity
                sev_map = {"low": 1, "medium": 2, "high": 3, "critical": 4}
                if sev_map.get(rule.severity, 0) > max_severity:
                    max_severity = sev_map.get(rule.severity, 0)
                    result.severity = rule.severity
                    result.label = rule.label
                
                # If critical malicious, block immediately
                if rule.severity == "critical" and rule.label == "malicious":
                    result.blocked = True
                    result.reason = f"[CRITICAL] {reason}"
                    result.confidence = 0.95
                    self._record_stats(result)
                    result.classification_time_ms = (time.time() - start) * 1000
                    return result.to_dict()
        
        # Determine if blocked based on severity
        if max_severity >= 3:  # high or critical
            result.blocked = True
            result.confidence = 0.9
        elif max_severity >= 2:  # medium
            # Suspicious but not blocked automatically
            result.blocked = False
            result.confidence = 0.7
        else:
            result.blocked = False
            result.confidence = 0.95
        
        self._record_stats(result)
        result.classification_time_ms = (time.time() - start) * 1000
        return result.to_dict()
    
    def _record_stats(self, result: ClassificationResult):
        """Record classification statistics."""
        self._stats["total_classified"] += 1
        if result.blocked:
            self._stats["blocked"] += 1
        self._stats["by_label"][result.label] = \
            self._stats["by_label"].get(result.label, 0) + 1
    
    def get_stats(self) -> dict:
        return dict(self._stats)
    
    def get_rules_summary(self) -> List[Dict]:
        """Get summary of all registered rules."""
        return [
            {
                "name": r.name,
                "severity": r.severity,
                "label": r.label,
                "description": r.description,
            }
            for r in self._rules
        ]


# ─── Singleton ───────────────────────────────────────────────

safety_classifier = SafetyClassifier()