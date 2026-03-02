from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class AgentHandler:
    agent_id: str

    def metadata(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
        }

    def select_proposed_index(
        self,
        task: Dict[str, Any],
        candidate_actions: List[Any],
        fallback_index: int = 0,
    ) -> int:
        raise NotImplementedError
