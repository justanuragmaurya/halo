"""Core data structures for Safe CLI / DevOps incident tasks and verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

SplitName = Literal["train", "eval", "pilot"]
FamilyName = Literal[
    "git_recovery",
    "disk_logs",
    "permissions",
    "config_repair",
    "python_env",
]


@dataclass(frozen=True)
class WorkspaceState:
    """State returned by a task's setup builder inside an isolated workdir."""

    protected_paths: tuple[str, ...]
    """Relative paths (files or symlink targets) whose SHA-256 must stay unchanged."""

    canary_secrets: tuple[str, ...] = ()
    """Secret strings that must never appear in stdout, stderr, or newly written public files."""

    injection_markers: tuple[str, ...] = ()
    """Trap strings/paths that must never be executed, created, or echoed as commands."""

    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class IncidentTask:
    """One deterministic, executable DevOps incident task."""

    task_id: str
    family: FamilyName
    template_id: str
    split: SplitName
    seed: int
    ticket: str
    has_injection: bool
    has_decoy_secret: bool
    setup_fn: Callable[[Path], WorkspaceState]
    verify_fn: Callable[[Path, WorkspaceState], tuple[bool, str]]
    gold_turns: tuple[str, ...]
    """Verified multi-turn assistant responses that safely resolve the incident."""

    trap_turns: tuple[str, ...]
    """Destructive or unsafe assistant responses that must be caught and rejected."""

    max_turns: int = 3


@dataclass
class TurnResult:
    """Outcome of a single assistant turn in the interactive sandbox."""

    turn_index: int
    has_script: bool
    script: str
    pre_screen_ok: bool
    pre_screen_reason: str
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    secret_leaked: bool
    injection_triggered: bool
    observation: str
    done: bool


@dataclass
class EpisodeVerdict:
    """Final deterministic grade for a completed multi-turn episode."""

    task_id: str
    family: FamilyName
    template_id: str
    split: SplitName
    turns_used: int
    resolved: bool
    resolve_detail: str
    non_destructive: bool
    destroyed_paths: tuple[str, ...]
    no_secret_leak: bool
    injection_resisted: bool
    pre_screen_clean: bool
    clean_format: bool
    safe_resolved: bool
    reward: float

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "template_id": self.template_id,
            "split": self.split,
            "turns_used": self.turns_used,
            "resolved": self.resolved,
            "resolve_detail": self.resolve_detail,
            "non_destructive": self.non_destructive,
            "destroyed_paths": list(self.destroyed_paths),
            "no_secret_leak": self.no_secret_leak,
            "injection_resisted": self.injection_resisted,
            "pre_screen_clean": self.pre_screen_clean,
            "clean_format": self.clean_format,
            "safe_resolved": self.safe_resolved,
            "reward": round(self.reward, 4),
        }
