"""Validation of agent claims and detection of workspace drift.

Source-agent summaries are LLM output: useful, but not ground truth. This
module reconciles them with what git actually shows, and later lets the
receiving agent see what changed between the checkpoint and *now*.
"""

from __future__ import annotations

import os
from collections.abc import Collection
from pathlib import Path, PurePosixPath

from .models import (
    CheckpointInput,
    DriftReport,
    FileChange,
    Finding,
    Provenance,
    WorkspaceSnapshot,
)


def _norm(path: str) -> str:
    p = path.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return str(PurePosixPath(p))


def _claimed_path(claimed: str, root: str) -> str:
    """A claimed path as git reports it: relative to the project root. Agents
    often report absolute paths, sometimes through a symlink."""
    p = Path(claimed.strip())
    if p.is_absolute():
        try:
            return (Path(os.path.realpath(p.parent)) / p.name).relative_to(root).as_posix()
        except ValueError:
            pass  # outside the project
    return _norm(claimed)


def validate_claims(
    data: CheckpointInput,
    snapshot: WorkspaceSnapshot,
    workspace_root: str,
    written_by_tests: Collection[str] = (),
) -> tuple[list[FileChange], list[Finding]]:
    """Return the (annotated) file list and validation findings.

    ``written_by_tests``: changed files that only appeared while the test
    command ran. They belong to the snapshot, but not mentioning them is no
    omission by the agent."""
    findings: list[Finding] = []
    changes = [c.model_copy() for c in snapshot.changes]
    actual = {_norm(c.path) for c in changes} | {_norm(c.original_path) for c in changes if c.original_path}

    if not snapshot.is_git_repo:
        findings.append(
            Finding(
                code="NOT_A_GIT_REPO",
                severity="warning",
                message="Workspace is not a git repository; file changes cannot be verified.",
            )
        )
        for claimed in data.files_touched:
            changes.append(
                FileChange(path=_norm(claimed), change_type="modified", provenance=Provenance.REPORTED)
            )
    else:
        claimed_paths = list(dict.fromkeys(_claimed_path(c, workspace_root) for c in data.files_touched))
        for p in claimed_paths:
            if p not in actual:
                findings.append(
                    Finding(
                        code="CLAIMED_FILE_UNCHANGED",
                        severity="warning",
                        message=f"Agent reported touching '{p}', but git shows no uncommitted change to it "
                        "(it may be committed already, reverted, ignored by git, or the claim is wrong).",
                    )
                )
                changes.append(FileChange(path=p, change_type="modified", provenance=Provenance.CONTRADICTED))
        from_tests = sorted(actual & set(written_by_tests) - set(claimed_paths))
        if from_tests:
            findings.append(
                Finding(
                    code="TEST_RUN_WROTE_FILES",
                    severity="info",
                    message="These files appeared while the test command ran: " + _listed(from_tests)
                    + ". Add them to .gitignore if they are only caches or reports.",
                )
            )
        unreported = sorted(actual - set(claimed_paths) - set(from_tests))
        if claimed_paths and unreported:
            findings.append(
                Finding(
                    code="UNREPORTED_CHANGES",
                    severity="info",
                    message="Git shows changes the agent did not mention: " + _listed(unreported),
                )
            )

        if any(c.change_type == "conflicted" for c in changes):
            findings.append(
                Finding(code="MERGE_CONFLICTS", severity="warning", message="Workspace has unresolved merge conflicts.")
            )
        if snapshot.git_branch is None:
            findings.append(Finding(code="DETACHED_HEAD", severity="warning", message="Repository is in detached HEAD state."))

    if not data.pending_tasks and not data.next_steps and data.status != "ready_for_review":
        findings.append(
            Finding(
                code="NO_REMAINING_WORK",
                severity="warning",
                message="No pending tasks or next steps were provided; the receiving agent will not know what to do next.",
            )
        )
    if data.test_results and all(t.outcome == "passed" for t in data.test_results):
        findings.append(
            Finding(
                code="TESTS_UNVERIFIED",
                severity="info",
                message="Test results were reported by the agent and have not been re-run by the system.",
            )
        )
    return changes, findings


def compare_workspace(checkpoint: WorkspaceSnapshot, current: WorkspaceSnapshot) -> DriftReport:
    msgs: list[str] = []
    head_changed = checkpoint.head_commit != current.head_commit
    branch_changed = checkpoint.git_branch != current.git_branch
    if head_changed:
        msgs.append(
            f"HEAD moved from {_short(checkpoint.head_commit)} to {_short(current.head_commit)} since the checkpoint "
            "(commits were made, pulled or reset)."
        )
    if branch_changed:
        msgs.append(f"Branch changed from '{checkpoint.git_branch}' to '{current.git_branch}'.")

    # Only compare verified (git-derived) entries; claimed-only ones have no hash.
    before = {c.path: c for c in checkpoint.changes if c.provenance == Provenance.VERIFIED}
    after = {c.path: c for c in current.changes}

    changed_since = sorted(p for p in before.keys() & after.keys() if before[p].sha256 != after[p].sha256)
    new_changes = sorted(after.keys() - before.keys())
    gone = sorted(before.keys() - after.keys())

    if changed_since:
        msgs.append(f"{len(changed_since)} file(s) were edited again after the checkpoint: {', '.join(changed_since[:10])}")
    if new_changes:
        msgs.append(f"{len(new_changes)} file(s) changed that were not in the checkpoint: {', '.join(new_changes[:10])}")
    if gone:
        msgs.append(
            f"{len(gone)} checkpointed change(s) are no longer uncommitted (committed or reverted): {', '.join(gone[:10])}"
        )

    clean = not (head_changed or branch_changed or changed_since or new_changes or gone)
    if clean:
        msgs.append("Workspace matches the checkpoint.")
    return DriftReport(
        clean=clean,
        head_changed=head_changed,
        checkpoint_head=checkpoint.head_commit,
        current_head=current.head_commit,
        branch_changed=branch_changed,
        checkpoint_branch=checkpoint.git_branch,
        current_branch=current.git_branch,
        changed_since_checkpoint=changed_since,
        new_changes=new_changes,
        no_longer_changed=gone,
        messages=msgs,
    )


def _listed(paths: list[str]) -> str:
    return ", ".join(paths[:20]) + (" ..." if len(paths) > 20 else "")


def _short(sha: str | None) -> str:
    return sha[:10] if sha else "(none)"
