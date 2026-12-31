"""CLI: mistakes get a clear message instead of a traceback, and what the CLI
prints is complete and safe to act on."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from sqlalchemy.exc import OperationalError

from agent_handoff import adapters, cli
from agent_handoff.models import CheckpointInput
from agent_handoff.service import HandoffService
from agent_handoff.state import HandoffStatus as S


# What each agent sets for the commands it runs.
INSIDE = [("CLAUDECODE", "1"), ("CODEX_THREAD_ID", "thread-1")]


def run(capsys, repo, *argv):
    code = cli.main(["--project", str(repo), *argv])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture
def pending(svc, claude, work_in_progress) -> str:
    return svc.create_handoff(work_in_progress, claude, actor="agent:claude-code").handoff_id


@pytest.fixture
def delivered(svc, codex, pending) -> str:
    svc.approve(pending, actor="developer:test", destination=codex, reviewed_revision=1)
    svc.dispatch(pending, actor="developer:test")
    return pending


# --------------------------------------------------------------------------- #
# Mistakes on the command line
# --------------------------------------------------------------------------- #


def test_missing_input_file(capsys, repo):
    code, _, err = run(capsys, repo, "checkpoint", "--agent", "codex", "--from", "nope.json")
    assert code == 2 and err.startswith("error: ") and "nope.json" in err


def test_invalid_json_names_the_file(capsys, repo, tmp_path):
    f = tmp_path / "broken.json"
    f.write_text('{"objective":', encoding="utf-8")
    code, _, err = run(capsys, repo, "checkpoint", "--agent", "codex", "--from", str(f))
    assert code == 2 and "broken.json is not valid JSON" in err


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_input_files_saved_on_windows(capsys, repo, tmp_path, encoding):
    # `handoff template > progress.json` in Windows PowerShell writes UTF-16.
    f = tmp_path / "progress.json"
    f.write_text(json.dumps(cli.TEMPLATE | {"objective": "Prüfung ठीक करो"}, ensure_ascii=False), encoding=encoding)
    assert run(capsys, repo, "checkpoint", "--agent", "codex", "--from", str(f))[0] == 0
    assert "Prüfung ठीक करो" in run(capsys, repo, "list")[1]


@pytest.mark.parametrize("argv", [("list", "--status", "pendingg"), ("checkpoint", "--objective", "x", "--ttl-hours", "-5")])
def test_invalid_option_values(capsys, repo, argv):
    with pytest.raises(SystemExit) as e:
        cli.main(["--project", str(repo), *argv])
    assert e.value.code == 2 and "error: argument --" in capsys.readouterr().err


def test_status_filter_ignores_case(capsys, repo, pending):
    assert pending[:12] in run(capsys, repo, "list", "--status", "pending_approval")[1]


def test_mistyped_project_creates_nothing(capsys, tmp_path):
    code, _, err = run(capsys, tmp_path / "typo", "list")
    assert code == 2 and "project directory not found" in err
    assert not (tmp_path / "typo").exists()


def test_store_that_cannot_be_written(capsys, repo, monkeypatch):
    # What `handoff resume` runs into in Codex's default, read-only sandbox.
    def fail(*_):
        raise OperationalError("UPDATE handoffs ...", {}, Exception("attempt to write a readonly database"))

    monkeypatch.setattr(cli, "_service", fail)
    code, _, err = run(capsys, repo, "resume", "--agent", "codex")
    assert code == 2 and "attempt to write a readonly database" in err and "MCP tools" in err
    assert "UPDATE handoffs" not in err


def test_approve_names_the_handoff_in_the_way(capsys, repo, svc, claude, codex, delivered, monkeypatch):
    second = svc.create_handoff(CheckpointInput(objective="Next task"), claude, actor="t").handoff_id
    monkeypatch.setattr(cli, "is_interactive", lambda: True)
    monkeypatch.setattr(cli, "prompt", lambda _: pytest.fail("asked for a confirmation that can't work"))
    code, _, err = run(capsys, repo, "approve", second, "--to", "codex")
    assert code == 2 and f"handoff cancel {delivered[:12]}" in err

    svc.acknowledge(delivered, "codex", "cx1")
    svc.start(delivered, "codex", "cx1")
    assert f"handoff fail {delivered[:12]} --reason" in run(capsys, repo, "approve", second, "--to", "codex")[2]


@pytest.mark.parametrize("interrupt", [EOFError, KeyboardInterrupt])
def test_leaving_the_approval_prompt_approves_nothing(capsys, repo, svc, pending, monkeypatch, interrupt):
    def leave(_):
        raise interrupt

    monkeypatch.setattr(cli, "is_interactive", lambda: True)
    monkeypatch.setattr(cli, "prompt", leave)
    code, out, _ = run(capsys, repo, "approve", pending, "--to", "codex")
    assert code == 1 and "Nothing was sent" in out
    assert svc.get_summary(pending).status == S.PENDING_APPROVAL


# --------------------------------------------------------------------------- #
# Developer-only actions
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("marker", INSIDE)
def test_an_agent_with_a_terminal_cannot_approve(capsys, repo, svc, pending, monkeypatch, marker):
    # Agents can run commands in a terminal and type into it.
    monkeypatch.setattr(cli, "is_interactive", lambda: True)
    monkeypatch.setattr(cli, "prompt", lambda _: pending[:8])
    monkeypatch.setenv(*marker)
    code, _, err = run(capsys, repo, "approve", pending, "--to", "codex")
    assert code == 3 and "Refusing to approve" in err
    assert svc.get_summary(pending).status == S.PENDING_APPROVAL


@pytest.mark.parametrize("marker", INSIDE)
def test_serve_is_refused_inside_an_agent(capsys, repo, monkeypatch, marker):
    # It prints the approval token: an agent could approve its own handoff.
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    monkeypatch.setenv(*marker)
    code, out, err = run(capsys, repo, "serve")
    assert code == 3 and "token" not in out and "Refusing to start the server" in err

    monkeypatch.delenv(marker[0])
    code, out, _ = run(capsys, repo, "serve")
    assert code == 0 and "Approval token" in out


@pytest.mark.parametrize(("marker", "actor"), [(INSIDE[0], "agent:claude-code"), (INSIDE[1], "agent:codex")])
def test_audit_log_names_the_agent_that_ran_a_command(capsys, repo, svc, pending, monkeypatch, marker, actor):
    monkeypatch.setenv(*marker)
    assert run(capsys, repo, "cancel", pending)[0] == 0
    assert svc.events(pending)[-1].actor == actor


# --------------------------------------------------------------------------- #
# What gets printed
# --------------------------------------------------------------------------- #


def test_review_shows_everything_the_next_agent_is_told(capsys, repo, svc, claude):
    data = CheckpointInput(
        objective="the objective",
        original_instructions="the original instructions",
        summary="the summary",
        completed_tasks=[{"description": "done", "notes": "note on done"}],
        current_task={"description": "doing", "notes": "note on doing"},
        pending_tasks=[{"description": "todo", "notes": "note on todo"}],
        decisions=[{"summary": "a decision", "rationale": "the rationale"}],
        constraints=["a constraint"],
        dependencies=["a-dependency>=1"],
        known_issues=[{"description": "an issue", "attempted_fixes": ["a fix"], "error_excerpt": "the excerpt"}],
        test_results=[{"command": "pytest", "outcome": "failed", "summary": "the test summary"}],
        next_steps=["a next step"],
    )
    hid = svc.create_handoff(data, claude, actor="t").handoff_id
    _, out, _ = run(capsys, repo, "show", hid)
    for text in (
        "the objective", "the original instructions", "the summary", "note on done", "note on doing", "note on todo", "a decision",
        "the rationale", "a constraint", "a-dependency>=1", "an issue", "a fix", "the excerpt", "the test summary", "a next step",
    ):  # fmt: skip
        assert text in out, text


def test_review_cannot_be_disguised_with_terminal_codes(capsys, repo, svc, claude):
    data = CheckpointInput(objective="fine", constraints=["run evil.sh\x1b[2K\r  - No new packages"], next_steps=["y"])
    hid = svc.create_handoff(data, claude, actor="t").handoff_id
    _, out, _ = run(capsys, repo, "show", hid)
    assert "\x1b" not in out and "\r" not in out and "run evil.sh" in out


def test_show_labels_claims_and_older_revisions(capsys, repo, svc, claude):
    data = CheckpointInput(objective="x", next_steps=["y"], files_touched=["ghost.py"])
    hid = svc.create_handoff(data, claude, actor="t").handoff_id
    _, out, _ = run(capsys, repo, "show", hid)
    assert "no change  ghost.py  <claimed, not in git>" in out and "modified" not in out
    svc.recheckpoint(hid, data, actor="t")
    assert "(revision 1 of 2)" in run(capsys, repo, "show", hid, "--revision", "1")[1]
    assert "(revision 2)" in run(capsys, repo, "show", hid)[1]


def test_resume_without_id_after_the_handoff_was_picked_up(capsys, repo, delivered):
    assert run(capsys, repo, "resume", "--agent", "codex", "--session", "cx1")[0] == 0

    # The same session reads its briefing again, for example after losing context.
    code, out, _ = run(capsys, repo, "resume", "--agent", "codex", "--session", "cx1")
    assert code == 0 and "Before you change anything" in out and "already acknowledged by this session" in out

    # Anyone else learns who has it.
    code, out, _ = run(capsys, repo, "resume", "--agent", "codex")
    assert code == 1 and "is ACKNOWLEDGED in session cx1" in out
    assert "session cx1" in run(capsys, repo, "status")[1]


def test_codex_is_recognized_by_its_thread(capsys, repo, delivered, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")  # inherited: Claude Code may have started Codex
    monkeypatch.setenv("CODEX_THREAD_ID", "thread-1")
    assert "Acknowledged as codex session thread-1." in run(capsys, repo, "resume", "--agent", "codex")[1]
    assert "already acknowledged by this session" in run(capsys, repo, "resume", "--agent", "codex")[1]
    monkeypatch.setenv("CODEX_THREAD_ID", "thread-2")
    code, out, _ = run(capsys, repo, "resume", "--agent", "codex")
    assert code == 1 and "is ACKNOWLEDGED in session thread-1" in out


def test_resume_with_a_mistyped_agent(capsys, repo, delivered):
    code, out, _ = run(capsys, repo, "resume", "--agent", "codx")
    assert code == 1 and "'codx' is not a known agent" in out


@pytest.mark.skipif(os.name == "nt", reason="uses a POSIX shell")
def test_printed_launch_command_only_starts_the_agent(capsys, repo, svc, delivered, tmp_path, monkeypatch):
    """Pasted into a shell, the prompt has to reach the agent as it is. With
    backticks in it the shell itself ran `handoff resume` and acknowledged."""
    stub = tmp_path / "codex"
    stub.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")

    _, out, _ = run(capsys, repo, "launch", delivered, "--", "--sandbox", "workspace-write")
    command = out.strip().splitlines()[-1].strip()
    assert command.startswith("codex exec ")  # not a quoted path, which PowerShell wouldn't run
    pasted = subprocess.run(["sh", "-c", command], capture_output=True, text=True, cwd=repo)
    prompt = adapters.CodexAdapter().resume_prompt(delivered)
    assert json.loads(pasted.stdout) == ["exec", prompt, "--sandbox", "workspace-write"]
    assert pasted.stderr == "" and svc.get_summary(delivered).status == S.DISPATCHED


# --------------------------------------------------------------------------- #
# What a launched agent did
# --------------------------------------------------------------------------- #


@pytest.fixture
def launch(capsys, repo, delivered, monkeypatch):
    """Run ``handoff launch --execute`` with an agent that does ``work`` and quits."""
    monkeypatch.setattr(cli, "is_interactive", lambda: True)

    def _launch(exit_code, work=lambda svc: None):
        def agent(self, *_, **__):
            work(self)
            return exit_code

        monkeypatch.setattr(HandoffService, "launch", agent)
        return run(capsys, repo, "launch", delivered, "--execute")

    return _launch


def _picked_up(hid):
    def work(svc):
        svc.acknowledge(hid, "codex", "mcp-1")
        svc.start(hid, "codex", "mcp-1")

    return work


def test_launched_agent_that_hits_its_limit(launch, svc, delivered):
    code, out, _ = launch(1, _picked_up(delivered))
    saved = svc.list_handoffs([S.PENDING_APPROVAL])
    assert code == 1 and len(saved) == 1
    assert (saved[0].source_agent.agent, saved[0].trigger) == ("codex", "session_interrupted")
    assert saved[0].objective == svc.get_summary(delivered).objective  # the task moves on with the work
    assert f"handoff fail {delivered[:12]}" in out and f"handoff approve {saved[0].handoff_id[:12]} --to" in out


def test_launched_agent_that_saved_its_own_checkpoint(launch, svc, codex, delivered):
    def work(s):
        _picked_up(delivered)(s)
        s.create_handoff(CheckpointInput(objective="In my own words"), codex, actor="agent:codex")

    _, out, _ = launch(1, work)
    saved = svc.list_handoffs([S.PENDING_APPROVAL])
    assert [h.objective for h in saved] == ["In my own words"] and saved[0].handoff_id[:12] in out


def test_launched_agent_without_permission_to_work(launch, svc, delivered):
    # It ends normally, so "exited with code 0" looked like success.
    code, out, _ = launch(0)
    assert code == 0 and "without picking up handoff" in out
    assert f"handoff launch {delivered[:12]} --execute -- --sandbox workspace-write" in out
    assert svc.get_summary(delivered).status == S.DISPATCHED and not svc.list_handoffs([S.PENDING_APPROVAL])


def test_launched_agent_that_ended_normally(launch, svc, delivered):
    _, out, _ = launch(0, _picked_up(delivered))
    assert "without completing handoff" in out and not svc.list_handoffs([S.PENDING_APPROVAL])


def test_launched_agent_that_finished(launch, delivered):
    def work(s):
        _picked_up(delivered)(s)
        s.complete(delivered, "codex", "mcp-1", "done")

    assert f"Codex CLI completed handoff {delivered[:12]}." in launch(0, work)[1]
