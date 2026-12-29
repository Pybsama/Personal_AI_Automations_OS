"""Concurrent thread scheduler with per-harness limits and per-repo merge locks.

Parallel segments execute in separate git worktrees created via
:func:`paa.thread.engine.create_worktree`, bounded by a concurrency cap per
``harness_id`` (not only per manifest). When a segment finishes, it reports its
worktree to :mod:`paa.thread.merge_gate` (``propose_merge`` → ``validate``)
under a per-repository lock. No segment is ever auto-merged: applying an
approved proposal goes through :meth:`ThreadScheduler.apply_approved`, which
serializes :func:`paa.thread.merge_gate.apply` under the same per-repo lock.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from paa.thread.engine import create_worktree
from paa.thread.errors import ThreadError
from paa.thread.merge_gate import (
    DEFAULT_MAX_DIFF_BYTES,
    DEFAULT_MAX_FILES,
    MergeApproval,
    MergeProposal,
    MergeValidator,
    apply,
    propose_merge,
    validate,
)

__all__ = [
    "ScheduledSegment",
    "ScheduledSegmentResult",
    "SegmentRunner",
    "ThreadScheduler",
]


@dataclass(frozen=True)
class ScheduledSegment:
    """One unit of parallel work to execute in its own worktree."""

    segment_id: str
    harness_id: str
    target_repo: Path
    summary: str
    worktree_path: Path | None = None
    branch: str | None = None
    validators: Sequence[MergeValidator] = ()
    workspace_state: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ScheduledSegmentResult:
    """Outcome of running one scheduled segment and reporting to the merge gate."""

    segment_id: str
    harness_id: str
    target_repo: Path
    worktree_path: Path | None
    branch: str
    status: Literal["proposed", "failed"]
    proposal: MergeProposal | None = None
    error: str | None = None


SegmentRunner = Callable[[ScheduledSegment, Path], Awaitable[None]]


def _require_positive_limit(value: int, *, label: str) -> int:
    if isinstance(value, bool) or value < 1:
        raise ThreadError(
            f"{label} must be a positive integer (>= 1)",
            reason="INVALID_CONCURRENCY_LIMIT",
            label=label,
            value=value,
        )
    return value


def _validate_harness_id(harness_id: str) -> str:
    key = harness_id.strip()
    if not key:
        raise ThreadError(
            "harness_id must be non-empty",
            reason="INVALID_HARNESS_ID",
        )
    return key


def _validate_segment_id(segment_id: str) -> str:
    key = segment_id.strip()
    if not key:
        raise ThreadError(
            "segment_id must be non-empty",
            reason="INVALID_SEGMENT_ID",
        )
    if "/" in key or "\\" in key or key in {".", ".."} or ".." in Path(key).parts:
        raise ThreadError(
            f"segment_id {key!r} must not contain path separators or traversal",
            reason="INVALID_SEGMENT_ID",
            segment_id=key,
        )
    return key


class ThreadScheduler:
    """Fan out thread segments across worktrees with bounded harness concurrency.

    Concurrency limits are keyed by ``harness_id`` so multiple segments sharing
    the same harness (even across different manifests) never exceed that
    harness's cap. Repository-mutating worktree creation and merge-gate calls
    are serialized per resolved ``target_repo`` path.

    Instances are bound to a single running event loop because the per-harness
    ``asyncio.Semaphore`` and per-repo ``asyncio.Lock`` caches are created
    lazily on first use.
    """

    def __init__(
        self,
        *,
        default_harness_limit: int = 1,
        harness_limits: Mapping[str, int] | None = None,
        worktree_root: Path | None = None,
        max_diff_bytes: int = DEFAULT_MAX_DIFF_BYTES,
        max_files: int = DEFAULT_MAX_FILES,
    ) -> None:
        self._default_harness_limit = _require_positive_limit(
            default_harness_limit, label="default_harness_limit"
        )
        validated_limits: dict[str, int] = {}
        if harness_limits is not None:
            for harness_id, limit in harness_limits.items():
                key = harness_id.strip()
                if not key:
                    raise ThreadError(
                        "harness_limits keys must be non-empty harness ids",
                        reason="INVALID_HARNESS_ID",
                    )
                validated_limits[key] = _require_positive_limit(
                    limit, label=f"harness_limits[{key!r}]"
                )
        self._harness_limits = validated_limits
        self._worktree_root = Path(worktree_root) if worktree_root is not None else None
        self._max_diff_bytes = max_diff_bytes
        self._max_files = max_files
        self._harness_semaphores: dict[str, asyncio.Semaphore] = {}
        self._repo_locks: dict[Path, asyncio.Lock] = {}

    def harness_limit(self, harness_id: str) -> int:
        """Return the effective concurrency limit for ``harness_id``."""
        key = _validate_harness_id(harness_id)
        return self._harness_limits.get(key, self._default_harness_limit)

    def _semaphore_for(self, harness_id: str) -> asyncio.Semaphore:
        key = _validate_harness_id(harness_id)
        sem = self._harness_semaphores.get(key)
        if sem is None:
            sem = asyncio.Semaphore(self.harness_limit(key))
            self._harness_semaphores[key] = sem
        return sem

    def repo_lock(self, target_repo: Path) -> asyncio.Lock:
        """Return the per-repository merge lock for ``target_repo``."""
        canonical = Path(target_repo).resolve()
        lock = self._repo_locks.get(canonical)
        if lock is None:
            lock = asyncio.Lock()
            self._repo_locks[canonical] = lock
        return lock

    def _resolve_worktree_path(self, segment: ScheduledSegment) -> Path:
        if segment.worktree_path is not None:
            return Path(segment.worktree_path)
        if self._worktree_root is None:
            raise ThreadError(
                "segment has no worktree_path and scheduler has no worktree_root",
                reason="WORKTREE_PATH_REQUIRED",
                segment_id=segment.segment_id.strip(),
            )
        segment_id = _validate_segment_id(segment.segment_id)
        root = self._worktree_root.resolve()
        candidate = (root / segment_id).resolve()
        if not candidate.is_relative_to(root):
            raise ThreadError(
                f"segment_id {segment_id!r} escapes worktree_root",
                reason="INVALID_SEGMENT_ID",
                segment_id=segment_id,
            )
        return candidate

    async def run_segment(
        self,
        segment: ScheduledSegment,
        runner: SegmentRunner,
    ) -> ScheduledSegmentResult:
        """Execute one segment in an isolated worktree and report to merge_gate.

        Worktrees created for a segment are intentionally retained on failure
        or cancellation (matching :func:`paa.thread.engine.create_worktree`'s
        contract) so they can be inspected or swept later by
        :meth:`paa.thread.engine.ThreadEngine.prune_orphan_worktrees`.
        """
        segment_id = _validate_segment_id(segment.segment_id)
        harness_id = _validate_harness_id(segment.harness_id)
        if not segment.summary.strip():
            raise ThreadError(
                "segment summary must be non-empty",
                reason="SUMMARY_REQUIRED",
                segment_id=segment_id,
            )

        target_repo = Path(segment.target_repo).resolve()
        branch = segment.branch or f"paa/sched-{segment_id}"
        worktree_path: Path | None = None

        try:
            worktree_path = self._resolve_worktree_path(segment)
            sem = self._semaphore_for(harness_id)
            async with sem:
                # Serialize git worktree metadata writes on the target repo,
                # then release the lock while the segment runner executes.
                async with self.repo_lock(target_repo):
                    await create_worktree(target_repo, branch=branch, path=worktree_path)
                await runner(segment, worktree_path)

            # Report to the merge gate under the per-repo lock; never auto-merge.
            async with self.repo_lock(target_repo):
                proposal = await propose_merge(
                    worktree_path,
                    target_repo,
                    summary=segment.summary,
                    workspace_state=segment.workspace_state,
                )
                validated = await validate(
                    proposal,
                    validators=segment.validators,
                    max_diff_bytes=self._max_diff_bytes,
                    max_files=self._max_files,
                )
            return ScheduledSegmentResult(
                segment_id=segment_id,
                harness_id=harness_id,
                target_repo=target_repo,
                worktree_path=worktree_path,
                branch=branch,
                status="proposed",
                proposal=validated,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return ScheduledSegmentResult(
                segment_id=segment_id,
                harness_id=harness_id,
                target_repo=target_repo,
                worktree_path=worktree_path,
                branch=branch,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )

    async def run(
        self,
        segments: Sequence[ScheduledSegment],
        runner: SegmentRunner,
    ) -> list[ScheduledSegmentResult]:
        """Run ``segments`` concurrently respecting per-harness caps and repo locks."""
        seen: set[str] = set()
        for segment in segments:
            seg_id = segment.segment_id.strip()
            if seg_id in seen:
                raise ThreadError(
                    f"duplicate segment_id {seg_id!r} in scheduled batch",
                    reason="DUPLICATE_SEGMENT_ID",
                    segment_id=seg_id,
                )
            seen.add(seg_id)

        results = await asyncio.gather(
            *(self.run_segment(segment, runner) for segment in segments)
        )
        return list(results)

    async def apply_approved(
        self,
        proposal: MergeProposal,
        approval: MergeApproval | None = None,
        *,
        message: str | None = None,
    ) -> dict[str, Any]:
        """Apply an explicitly approved proposal under the per-repo merge lock."""
        async with self.repo_lock(Path(proposal.target_repo)):
            return await apply(proposal, approval, message=message)
