"""Hand-checked vulture whitelist. See CLAUDE.md -> Guardrails.

Vulture scans ``src`` and ``app`` only, and cannot see names that frameworks read
rather than our own code. Referencing such a name here tells vulture it is kept on
purpose. ruff ignores B018/F821 for this file (see pyproject.toml), because these
bare references are the whitelist format. Everything listed here is reviewed by hand.
"""

from src.config import Settings

Settings.model_config  # pydantic reads this class attribute; our own code never does
