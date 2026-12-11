"""Installed task capabilities. Routing configuration never imports caller-supplied code."""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TaskRegistration:
    task: str
    version: str
    adapter: Any
    evaluations: tuple[dict, ...]
    tools: tuple[dict, ...] = ()

    def describe(self):
        return {"task": self.task, "version": self.version, "evaluations": list(self.evaluations), "tools": list(self.tools),
                "providers": sorted(self.adapter.PROVIDERS)}


def installed_tasks():
    # Explicit installation boundary. Future tasks add a registration here, not in session requests.
    from tasks.minibinder.hub_adapter import registration
    return {"minibinder": registration()}
