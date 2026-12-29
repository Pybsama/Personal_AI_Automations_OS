"""Tests for :mod:`paa.thread.scheduler` — per-harness limits and per-repo merge locks."""

from __future__ import annotations

import asyncio
import contextlib
import subprocess
from pathlib import Path

import pytest

from paa.thread import (
    MergeProposal,
    ScheduledSegment,
    ThreadError,
    ThreadScheduler,
    ValidatorOutcome,
    approve,
)
from tests.thread.conftest import git


def _init_repo(path: Path) -> Path:
    """Create a tiny real git repository with one initial commit."""
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "user.email", "test@example.com")
    git(path, "config", "user.name", "Test User")
    (path / "README.md").write_text("base\n", encoding="utf-8")
    git(path, "add", "-A")
    git(path, "commit", "-qm", "initial")
    return path


def _commit_file(repo: Path, filename: str, content: str, message: str) -> None:
    (repo / filename).write_text(content, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", message)


def _rev_parse_head(repo: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


class TestSchedulerValidation:
    """Input validation fails closed with clear ThreadError reasons."""

    def test_invalid_default_limit(self) -> None:
        with pytest.raises(ThreadError) as exc:
            ThreadScheduler(default_harness_limit=0)
        assert exc.value.details["reason"] == "INVALID_CONCURRENCY_LIMIT"

    def test_bool_limit_rejected(self) -> None:
        with pytest.raises(ThreadError) as exc:
            ThreadScheduler(default_harness_limit=True)
        assert exc.value.details["reason"] == "INVALID_CONCURRENCY_LIMIT"

    def test_empty_harness_key_rejected(self) -> None:
        with pytest.raises(ThreadError) as exc:
            ThreadScheduler(harness_limits={"   ": 2})
        assert exc.value.details["reason"] == "INVALID_HARNESS_ID"

    def test_invalid_harness_limit_value_rejected(self) -> None:
        with pytest.raises(ThreadError) as exc:
            ThreadScheduler(harness_limits={"codex": 0})
        assert exc.value.details["reason"] == "INVALID_CONCURRENCY_LIMIT"

    def test_harness_limit_fallback_and_strip(self) -> None:
        scheduler = ThreadScheduler(default_harness_limit=2, harness_limits={"codex": 3})
        assert scheduler.harness_limit("codex") == 3
        assert scheduler.harness_limit(" codex ") == 3
        assert scheduler.harness_limit("claude") == 2
        with pytest.raises(ThreadError) as exc:
            scheduler.harness_limit("   ")
        assert exc.value.details["reason"] == "INVALID_HARNESS_ID"

    def test_duplicate_segment_id_rejected(self, tmp_path: Path) -> None:
        repo = _init_repo(tmp_path / "repo")
        scheduler = ThreadScheduler(worktree_root=tmp_path / "wt")

        async def noop(seg: ScheduledSegment, wt: Path) -> None:
            return None

        segments = [
            ScheduledSegment("dup", "codex", repo, "first"),
            ScheduledSegment("dup", "claude", repo, "second"),
        ]
        with pytest.raises(ThreadError) as exc:
            asyncio.run(scheduler.run(segments, noop))
        assert exc.value.details["reason"] == "DUPLICATE_SEGMENT_ID"

    def test_empty_segment_fields_rejected(self, tmp_path: Path) -> None:
        repo = _init_repo(tmp_path / "repo")
        scheduler = ThreadScheduler(worktree_root=tmp_path / "wt")

        async def noop(seg: ScheduledSegment, wt: Path) -> None:
            return None

        with pytest.raises(ThreadError) as exc:
            asyncio.run(scheduler.run_segment(ScheduledSegment("", "codex", repo, "s"), noop))
        assert exc.value.details["reason"] == "INVALID_SEGMENT_ID"

        with pytest.raises(ThreadError) as exc:
            asyncio.run(scheduler.run_segment(ScheduledSegment("a", " ", repo, "s"), noop))
        assert exc.value.details["reason"] == "INVALID_HARNESS_ID"

        with pytest.raises(ThreadError) as exc:
            asyncio.run(scheduler.run_segment(ScheduledSegment("a", "codex", repo, " "), noop))
        assert exc.value.details["reason"] == "SUMMARY_REQUIRED"

    @pytest.mark.parametrize("bad_id", ["../escape", "..", ".", "a/b", "a\\b"])
    def test_segment_id_traversal_and_separators_rejected(
        self, tmp_path: Path, bad_id: str
    ) -> None:
        repo = _init_repo(tmp_path / "repo")
        scheduler = ThreadScheduler(worktree_root=tmp_path / "wt")

        async def noop(seg: ScheduledSegment, wt: Path) -> None:
            return None

        with pytest.raises(ThreadError) as exc:
            asyncio.run(scheduler.run_segment(ScheduledSegment(bad_id, "codex", repo, "s"), noop))
        assert exc.value.details["reason"] == "INVALID_SEGMENT_ID"

    def test_whitespace_padded_segment_id_uses_stripped_path(self, tmp_path: Path) -> None:
        repo = _init_repo(tmp_path / "repo")
        wt_root = tmp_path / "wt"
        scheduler = ThreadScheduler(worktree_root=wt_root)

        async def runner(seg: ScheduledSegment, wt: Path) -> None:
            _commit_file(wt, "ok.txt", "ok\n", seg.summary)

        result = asyncio.run(
            scheduler.run_segment(ScheduledSegment("  seg-ok  ", "codex", repo, "padded"), runner)
        )
        assert result.status == "proposed"
        assert result.segment_id == "seg-ok"
        assert result.worktree_path == (wt_root / "seg-ok").resolve()

    def test_missing_worktree_path_and_root_fails_segment(self, tmp_path: Path) -> None:
        repo = _init_repo(tmp_path / "repo")
        scheduler = ThreadScheduler()

        async def noop(seg: ScheduledSegment, wt: Path) -> None:
            return None

        result = asyncio.run(
            scheduler.run_segment(ScheduledSegment("s1", "codex", repo, "missing wt"), noop)
        )
        assert result.status == "failed"
        assert result.error is not None
        assert "worktree_root" in result.error


class TestSchedulerConcurrencyAndMergeGate:
    """Real git worktrees, per-harness concurrency caps, and per-repo merge locks."""

    def test_per_harness_limit_enforced_and_no_auto_merge(self, tmp_path: Path) -> None:
        repo = _init_repo(tmp_path / "repo")
        head_before = _rev_parse_head(repo)
        scheduler = ThreadScheduler(
            default_harness_limit=1,
            harness_limits={"codex": 2},
            worktree_root=tmp_path / "worktrees",
        )

        active = 0
        peak = 0
        seen_worktrees: list[Path] = []
        two_running = asyncio.Event()

        async def runner(seg: ScheduledSegment, wt: Path) -> None:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            seen_worktrees.append(wt)
            try:
                if active == 2:
                    two_running.set()
                # Deterministic overlap: a lone runner waits (bounded) for a second
                # one to start, which only the per-harness limit of two allows. A
                # sleep here made the assertion depend on how long git takes to add
                # the next worktree under the per-repo lock.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(two_running.wait(), timeout=10)
                _commit_file(wt, f"{seg.segment_id}.txt", f"from {seg.segment_id}\n", seg.summary)
            finally:
                active -= 1

        segments = [
            ScheduledSegment(f"seg-{i}", "codex", repo, f"add seg-{i}") for i in range(4)
        ]
        results = asyncio.run(scheduler.run(segments, runner))

        assert peak == 2
        assert len({wt.resolve() for wt in seen_worktrees}) == 4
        assert [r.status for r in results] == ["proposed"] * 4
        for result in results:
            assert result.proposal is not None
            assert all(v["passed"] for v in result.proposal.validations)
        # Scheduler never auto-merges into the target repo.
        assert _rev_parse_head(repo) == head_before

    def test_distinct_harnesses_run_concurrently(self, tmp_path: Path) -> None:
        repo = _init_repo(tmp_path / "repo")
        scheduler = ThreadScheduler(
            default_harness_limit=1,
            worktree_root=tmp_path / "worktrees",
        )

        per_harness_active: dict[str, int] = {}
        per_harness_peak: dict[str, int] = {}
        total_active = 0
        total_peak = 0
        both_started = asyncio.Event()

        async def runner(seg: ScheduledSegment, wt: Path) -> None:
            nonlocal total_active, total_peak
            h = seg.harness_id
            per_harness_active[h] = per_harness_active.get(h, 0) + 1
            per_harness_peak[h] = max(per_harness_peak.get(h, 0), per_harness_active[h])
            total_active += 1
            total_peak = max(total_peak, total_active)
            if total_active == 2:
                both_started.set()
            try:
                await asyncio.wait_for(both_started.wait(), timeout=2.0)
                _commit_file(wt, f"{seg.segment_id}.txt", "ok\n", seg.summary)
            finally:
                per_harness_active[h] -= 1
                total_active -= 1

        segments = [
            ScheduledSegment("a", "codex", repo, "codex work"),
            ScheduledSegment("b", "claude", repo, "claude work"),
        ]
        results = asyncio.run(scheduler.run(segments, runner))

        assert total_peak == 2
        assert per_harness_peak == {"codex": 1, "claude": 1}
        assert [r.status for r in results] == ["proposed", "proposed"]

    def test_per_repo_lock_serializes_same_repo_and_allows_different_repos(
        self, tmp_path: Path
    ) -> None:
        repo_a = _init_repo(tmp_path / "repo_a")
        repo_b = _init_repo(tmp_path / "repo_b")
        symlink_a = tmp_path / "repo_a_link"
        symlink_a.symlink_to(repo_a)

        scheduler = ThreadScheduler(
            default_harness_limit=4,
            worktree_root=tmp_path / "worktrees",
        )
        assert scheduler.repo_lock(repo_a) is scheduler.repo_lock(symlink_a)
        assert scheduler.repo_lock(repo_a) is not scheduler.repo_lock(repo_b)

        in_validator_a = 0
        peak_validator_a = 0
        a_entered = asyncio.Event()
        b_entered = asyncio.Event()
        cross_repo_overlap = False

        async def validator_a(proposal: MergeProposal) -> ValidatorOutcome:
            nonlocal in_validator_a, peak_validator_a, cross_repo_overlap
            in_validator_a += 1
            peak_validator_a = max(peak_validator_a, in_validator_a)
            a_entered.set()
            try:
                await asyncio.wait_for(b_entered.wait(), timeout=2.0)
                cross_repo_overlap = True
                await asyncio.sleep(0.05)
                return ValidatorOutcome("check-a", True, "ok")
            finally:
                in_validator_a -= 1

        async def validator_b(proposal: MergeProposal) -> ValidatorOutcome:
            nonlocal cross_repo_overlap
            b_entered.set()
            await asyncio.wait_for(a_entered.wait(), timeout=2.0)
            cross_repo_overlap = True
            return ValidatorOutcome("check-b", True, "ok")

        async def runner(seg: ScheduledSegment, wt: Path) -> None:
            _commit_file(wt, f"{seg.segment_id}.txt", "data\n", seg.summary)

        segments = [
            ScheduledSegment("a1", "codex", repo_a, "a1", validators=(validator_a,)),
            ScheduledSegment("a2", "codex", symlink_a, "a2", validators=(validator_a,)),
            ScheduledSegment("b1", "codex", repo_b, "b1", validators=(validator_b,)),
        ]
        results = asyncio.run(scheduler.run(segments, runner))

        assert peak_validator_a == 1
        assert cross_repo_overlap is True
        assert [r.status for r in results] == ["proposed", "proposed", "proposed"]

    def test_apply_approved_requires_approval_and_merges_under_lock(
        self, tmp_path: Path
    ) -> None:
        repo = _init_repo(tmp_path / "repo")
        scheduler = ThreadScheduler(worktree_root=tmp_path / "worktrees")

        async def runner(seg: ScheduledSegment, wt: Path) -> None:
            _commit_file(wt, "feature.txt", "hello\n", seg.summary)

        result = asyncio.run(
            scheduler.run_segment(ScheduledSegment("feat", "codex", repo, "add feature"), runner)
        )
        assert result.status == "proposed"
        assert result.proposal is not None

        with pytest.raises(ThreadError) as exc:
            asyncio.run(scheduler.apply_approved(result.proposal))
        assert exc.value.details["reason"] == "APPROVAL_MISSING"

        approval = approve(
            result.proposal,
            approver_id="operator",
            digest=result.proposal.sha256(),
        )
        applied = asyncio.run(scheduler.apply_approved(result.proposal, approval))
        assert applied["status"] == "applied"
        assert (repo / "feature.txt").read_text(encoding="utf-8") == "hello\n"

    def test_failure_isolated_across_sibling_segments(self, tmp_path: Path) -> None:
        repo = _init_repo(tmp_path / "repo")
        scheduler = ThreadScheduler(
            default_harness_limit=2,
            worktree_root=tmp_path / "worktrees",
        )

        async def runner(seg: ScheduledSegment, wt: Path) -> None:
            if seg.segment_id == "bad":
                raise RuntimeError("boom")
            _commit_file(wt, "good.txt", "ok\n", seg.summary)

        results = asyncio.run(
            scheduler.run(
                [
                    ScheduledSegment("bad", "codex", repo, "fail me"),
                    ScheduledSegment("good", "codex", repo, "succeed"),
                ],
                runner,
            )
        )
        assert results[0].status == "failed"
        assert results[0].error == "RuntimeError: boom"
        assert results[1].status == "proposed"
        assert results[1].proposal is not None

    def test_cancellation_propagates(self, tmp_path: Path) -> None:
        repo = _init_repo(tmp_path / "repo")
        scheduler = ThreadScheduler(worktree_root=tmp_path / "worktrees")

        async def runner(seg: ScheduledSegment, wt: Path) -> None:
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(
                scheduler.run_segment(
                    ScheduledSegment("cancel", "codex", repo, "cancelled"), runner
                )
            )
