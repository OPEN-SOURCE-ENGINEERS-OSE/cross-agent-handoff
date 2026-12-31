"""``handoff`` command-line interface.

Source agents call ``checkpoint``; the developer calls ``show``/``approve``/
``reject``; destination agents call ``inbox``/``resume``/``start``/``complete``.

``approve`` refuses to run non-interactively or from inside an agent session.
Agents execute commands without a terminal, so they cannot approve their own
handoffs.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from pydantic import ValidationError
from sqlalchemy.exc import DBAPIError

from .adapters import all_adapters, default_server_argv, get_adapter, shell_join
from .agents import UnknownAgent, detect_current_agent, known_agents, resolve_agent, running_inside_agent
from .models import CheckpointInput, HandoffPackage, HandoffSummary, HandoffTrigger, Provenance
from .security import SecretLeakError
from .service import GitError, HandoffConfig, HandoffError, HandoffService, load_checkpoint_input
from .state import HandoffStatus, InvalidTransition
from .storage import ConcurrentModification, NotFound, ProjectBusy, sha256_text

# Indirection points so tests can simulate a terminal.
is_interactive: Callable[[], bool] = lambda: sys.stdin.isatty() and sys.stdout.isatty()  # noqa: E731
prompt: Callable[[str], str] = input

# Agents write most of what a review shows. Escape sequences and carriage
# returns in it could hide or overwrite lines on the developer's terminal.
_TERMINAL_CODES = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|[\x00-\x08\x0b-\x1f\x7f-\x9f]")

TEMPLATE = {
    "objective": "Add rate limiting to the public API",
    "original_instructions": "Use a token bucket per API key; 100 req/min default.",
    "summary": "Middleware written and wired in; tests for burst behaviour still failing.",
    "status": "interrupted",
    "completed_tasks": ["Implemented TokenBucket class in app/ratelimit.py"],
    "current_task": "Fix burst test in tests/test_ratelimit.py",
    "pending_tasks": ["Add per-key overrides", "Document configuration"],
    "decisions": [{"summary": "In-memory buckets for now", "rationale": "Single instance deployment"}],
    "constraints": ["Do not add Redis yet"],
    "known_issues": [
        {
            "description": "test_burst fails: refill happens before first request",
            "attempted_fixes": ["Moved refill after consume"],
        }
    ],
    "test_results": [{"command": "pytest tests/test_ratelimit.py", "outcome": "failed", "summary": "1 failed, 6 passed"}],
    "dependencies": [],
    "next_steps": ["Fix refill ordering", "Run full test suite"],
    "files_touched": ["app/ratelimit.py", "app/main.py", "tests/test_ratelimit.py"],
}


def _actor() -> str:
    """Who runs this command, for the audit log."""
    agent = detect_current_agent()
    if agent:
        return f"agent:{agent.agent}"
    try:
        return f"developer:{getpass.getuser()}"
    except Exception:
        return "developer"


def _service(args: argparse.Namespace) -> HandoffService:
    return HandoffService(HandoffConfig.for_project(args.project))


def _id(svc: HandoffService, ref: str) -> str:
    return svc.resolve_id(ref)


def _with_note(text: str, note: str | None) -> str:
    return f"{text} ({note})" if note else text


def _fmt_summary(s: HandoffSummary) -> str:
    dest = s.destination_agent.agent if s.destination_agent else "-"
    return (
        f"{s.handoff_id[:12]}  {s.status.value:<16} {s.source_agent.agent:>12} -> {dest:<12} "
        f"{s.created_at:%Y-%m-%d %H:%M}  {s.objective[:60]}"
    )


def _format_relative_expiry(expires_at: datetime, now: datetime) -> str:
    seconds = (expires_at - now).total_seconds()
    minutes = int(abs(seconds) // 60)
    days, remainder = divmod(minutes, 24 * 60)
    hours, minutes = divmod(remainder, 60)
    if days:
        duration = f"{days}d {hours}h"
    elif hours:
        duration = f"{hours}h" + (f" {minutes}m" if minutes else "")
    elif minutes:
        duration = f"{minutes}m"
    else:
        return "in less than a minute" if seconds > 0 else "expired less than a minute ago"
    return f"in {duration}" if seconds > 0 else f"expired {duration} ago"


def _print_review(pkg: HandoffPackage, s: HandoffSummary) -> None:
    """Everything the next agent will be told: this is what gets approved."""

    def p(text: str) -> None:
        print(_TERMINAL_CODES.sub("", text))

    p(f"Handoff     {s.handoff_id}")
    latest = "" if pkg.checkpoint_revision == s.checkpoint_revision else f" of {s.checkpoint_revision}"
    p(f"Status      {s.status.value}   (revision {pkg.checkpoint_revision}{latest})")
    p(f"Trigger     {pkg.trigger.value}")
    p(f"Source      {pkg.source_agent.agent} ({pkg.source_agent.provider})")
    if pkg.destination_agent:
        p(f"Destination {pkg.destination_agent.agent}")
    if s.expires_at:
        expiry = s.expires_at.astimezone(timezone.utc)
        relative = _format_relative_expiry(expiry, datetime.now(timezone.utc))
        p(f"Expires     {expiry:%Y-%m-%d %H:%M} UTC ({relative})")
    p("")
    p(f"Objective:  {pkg.task.objective}")
    if pkg.task.summary:
        p(f"Summary:    {pkg.task.summary}")
    if pkg.task.original_instructions:
        p("Original instructions:")
        p(textwrap.indent(pkg.task.original_instructions, "  "))
    p("")
    p("Completed:")
    for t in pkg.progress.completed_tasks or []:
        p(f"  [x] {_with_note(t.description, t.notes)}")
    if pkg.progress.current_task:
        t = pkg.progress.current_task
        p(f"  [~] {_with_note(t.description, t.notes)}  (in progress)")
    p("Pending:")
    for t in pkg.progress.pending_tasks:
        p(f"  [ ] {_with_note(t.description, t.notes)}")
    p("")
    ws = pkg.workspace
    p(f"Workspace:  {ws.working_directory}  branch={ws.git_branch}  head={(ws.head_commit or '-')[:10]}")
    for c in ws.changes:
        flag = "" if c.provenance == Provenance.VERIFIED else f"  <{c.provenance_label}>"
        sens = "  <sensitive: content withheld>" if c.sensitive else ""
        p(f"  {c.change_label:<10} {c.path}{flag}{sens}")
    if ws.git_diff_reference:
        p(f"  To read the changes: handoff diff {s.handoff_id[:12]}" + (f" --revision {pkg.checkpoint_revision}" if latest else ""))
    if pkg.decisions:
        p("Decisions:")
        for d in pkg.decisions:
            p(f"  - {_with_note(d.summary, d.rationale)}")
    if pkg.constraints:
        p("Constraints:")
        for c in pkg.constraints:
            p(f"  - {c}")
    if pkg.dependencies:
        p("Dependencies:")
        for d in pkg.dependencies:
            p(f"  - {d}")
    if pkg.known_issues:
        p("Known issues:")
        for i in pkg.known_issues:
            tried = f"tried: {'; '.join(i.attempted_fixes)}" if i.attempted_fixes else None
            p(f"  - {'[resolved] ' if i.resolved else ''}{_with_note(i.description, tried)}")
            if i.error_excerpt:
                p(textwrap.indent(i.error_excerpt, "      "))
    if pkg.test_results:
        p("Tests:")
        for t in pkg.test_results:
            p(f"  - {t.command}: {t.outcome} ({t.source})" + (f": {t.summary}" if t.summary else ""))
    p("Next steps:")
    for n in pkg.next_steps:
        p(f"  - {n}")
    if pkg.continuation_instructions:
        p(f"Developer instructions: {pkg.continuation_instructions}")
    if pkg.validation:
        p("Validation:")
        for f in pkg.validation:
            p(f"  [{f.severity}] {f.code}: {f.message}")
    p(f"Agents available: {', '.join(sorted(known_agents()))}")


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def cmd_init(args: argparse.Namespace) -> int:
    svc = _service(args)
    print(f"Handoff store ready at {svc.config.home}")
    return 0


def cmd_template(args: argparse.Namespace) -> int:
    print(json.dumps(TEMPLATE, indent=2))
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    model = HandoffPackage if args.which == "package" else CheckpointInput
    print(json.dumps(model.model_json_schema(), indent=2))
    return 0


def _read_input(args: argparse.Namespace) -> CheckpointInput:
    if args.from_file:
        # Bytes, not text: `handoff template > progress.json` in Windows
        # PowerShell writes UTF-16, and some editors add a UTF-8 BOM. The JSON
        # parser recognizes all of these.
        if args.from_file == "-":
            raw = getattr(sys.stdin, "buffer", sys.stdin).read()
        else:
            raw = Path(args.from_file).read_bytes()
        try:
            return load_checkpoint_input(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise HandoffError(f"{'stdin' if args.from_file == '-' else args.from_file} is not valid JSON: {e}") from e
    if not args.objective:
        raise HandoffError("provide --from FILE (see `handoff template`) or at least --objective")
    return CheckpointInput(
        objective=args.objective,
        summary=args.summary or "",
        pending_tasks=args.pending or [],
        next_steps=args.next or [],
    )


def _source_agent(args: argparse.Namespace):
    if args.agent:
        return resolve_agent(args.agent, args.session)
    detected = detect_current_agent()
    if detected:
        return detected
    raise HandoffError("could not detect the source agent; pass --agent")


def cmd_checkpoint(args: argparse.Namespace) -> int:
    svc = _service(args)
    data = _read_input(args)
    s = svc.create_handoff(
        data,
        _source_agent(args),
        HandoffTrigger(args.trigger),
        actor=f"agent:{args.agent}" if args.agent else _actor(),
        idempotency_key=args.idempotency_key,
        test_command=args.test_command,
        ttl=timedelta(hours=args.ttl_hours) if args.ttl_hours else None,
    )
    pkg = svc.get_package(s.handoff_id)
    print(f"Checkpoint saved. Handoff {s.handoff_id} is {s.status.value}.")
    for f in pkg.validation:
        print(f"  [{f.severity}] {f.code}: {f.message}")
    print("")
    print("Nothing has been sent to another agent. The developer must review and approve:")
    print(f"  handoff show {s.handoff_id[:12]}")
    print(f"  handoff approve {s.handoff_id[:12]} --to <agent>")
    return 0


def cmd_recheckpoint(args: argparse.Namespace) -> int:
    svc = _service(args)
    s = svc.recheckpoint(_id(svc, args.id), _read_input(args), actor=_actor(), test_command=args.test_command)
    print(f"Handoff {s.handoff_id[:12]} now at revision {s.checkpoint_revision}; status {s.status.value}.")
    return 0


def _print_summaries(rows: list[HandoffSummary], as_json: bool, empty_message: str) -> None:
    if as_json:
        print(json.dumps([s.model_dump(mode="json") for s in rows], indent=2))
        return
    if not rows:
        print(empty_message)
    for s in rows:
        print(_fmt_summary(s))


def cmd_list(args: argparse.Namespace) -> int:
    svc = _service(args)
    statuses = [HandoffStatus(x.upper()) for x in args.status] if args.status else None
    rows = svc.list_handoffs(statuses, all_projects=args.all)
    _print_summaries(rows, args.json, "No handoffs.")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    svc = _service(args)
    hid = _id(svc, args.id)
    pkg = svc.get_package(hid, args.revision)
    if args.json:
        print(pkg.model_dump_json(indent=2))
        return 0
    _print_review(pkg, svc.get_summary(hid))
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    svc = _service(args)
    pkg = svc.get_package(_id(svc, args.id), args.revision)
    ref = pkg.workspace.git_diff_reference
    if ref is None:
        print("No stored diff for this handoff.")
        return 0
    try:
        home = svc.config.home.resolve()
        path = (home / ref.path).resolve()
        if not path.is_relative_to(home):
            raise HandoffError("stored diff path is outside the handoff store")
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeError, RuntimeError) as exc:
        raise HandoffError("could not read stored diff") from exc
    if sha256_text(text) != ref.sha256:
        raise HandoffError("stored diff does not match the checkpoint hash")
    svc.redactor.assert_no_secrets(text)
    if sys.stdout.isatty():
        text = _TERMINAL_CODES.sub("", text)
    else:
        sys.stdout.reconfigure(newline="")  # type: ignore[union-attr]  # Windows would change the line ends of a patch
    print(text, end="")
    return 0


def _refuse_unless_developer(action: str) -> bool:
    if running_inside_agent() or not is_interactive():
        print(
            f"Refusing to {action}: this must be done by the developer in an interactive terminal,\n"
            "not by an agent or a script. Run this command yourself.",
            file=sys.stderr,
        )
        return True
    return False


def _print_next_steps(svc: HandoffService, hid: str, agent: str) -> None:
    adapter = get_adapter(agent)
    print("")
    print(f"Next, start {adapter.display_name if adapter else agent} in this project and tell it:")
    print(f"  {adapter.resume_prompt(hid) if adapter else f'Run: handoff resume {hid[:12]} --agent {agent}'}")
    if adapter and adapter.find_executable() and adapter.headless_command(hid):
        print("")
        print(f"Or launch it headless now (you watch the output):  handoff launch {hid[:12]} --execute")


def cmd_approve(args: argparse.Namespace) -> int:
    if _refuse_unless_developer("approve"):
        return 3
    svc = _service(args)
    hid = _id(svc, args.id)
    summary = svc.get_summary(hid)
    if summary.status != HandoffStatus.PENDING_APPROVAL:
        raise HandoffError(f"handoff is {summary.status.value}, not PENDING_APPROVAL")
    owner = svc.project_status()
    if owner["locked"] and owner["status"] in _CLOSE_WITH:  # say so before the developer reads and confirms
        raise ProjectBusy(svc.project_id, owner["handoff_id"], owner["agent"], owner["status"])
    dest = resolve_agent(args.to)
    instructions = args.instructions
    if args.instructions_file:
        instructions = Path(args.instructions_file).read_text(encoding="utf-8")
    _print_review(svc.get_package(hid), summary)
    print("")
    print(f"Destination: {dest.agent} ({dest.provider})")
    if instructions:
        print(f"Your instructions: {instructions}")
    try:
        answer = prompt(f"Type '{hid[:8]}' to approve this handoff (anything else aborts): ").strip()
    except (EOFError, KeyboardInterrupt):  # Ctrl-D, Ctrl-C
        print("")
        answer = ""
    if answer != hid[:8]:
        print("Not approved. Nothing was sent.")
        return 1
    svc.approve(
        hid,
        actor=_actor(),
        destination=dest,
        continuation_instructions=instructions,
        reviewed_revision=summary.checkpoint_revision,
    )
    print("Approved.")
    if args.no_dispatch:
        print(f"Deliver later with: handoff dispatch {hid[:12]}")
        return 0
    path = svc.dispatch(hid, actor=_actor())
    print(f"Delivered to {dest.agent}'s mailbox: {path}")
    _print_next_steps(svc, hid, dest.agent)
    return 0


# How the developer ends a handoff that still owns the project.
_CLOSE_WITH = {
    HandoffStatus.APPROVED: "handoff cancel {id}",
    HandoffStatus.DISPATCHED: "handoff cancel {id}",
    HandoffStatus.ACKNOWLEDGED: 'handoff fail {id} --reason "..."',
    HandoffStatus.IN_PROGRESS: 'handoff fail {id} --reason "..."',
}


def cmd_dispatch(args: argparse.Namespace) -> int:
    svc = _service(args)
    hid = _id(svc, args.id)
    path = svc.dispatch(hid, actor=_actor())
    print(f"Delivered: {path}")
    return 0


def cmd_reject(args: argparse.Namespace) -> int:
    svc = _service(args)
    s = svc.reject(_id(svc, args.id), actor=_actor(), reason=args.reason)
    print(f"Handoff {s.handoff_id[:12]} rejected.")
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    svc = _service(args)
    s = svc.cancel(_id(svc, args.id), actor=_actor(), reason=args.reason)
    print(f"Handoff {s.handoff_id[:12]} cancelled.")
    return 0


def cmd_inbox(args: argparse.Namespace) -> int:
    svc = _service(args)
    rows = svc.inbox(args.agent)
    _print_summaries(rows, args.json, f"No handoffs waiting for {args.agent}.")
    return 0


def _known_session(args: argparse.Namespace) -> str | None:
    # Ask the named agent's adapter: one agent may have started the other.
    adapter = get_adapter(args.agent)
    detected = adapter.current_session(os.environ) if adapter else None
    return args.session or detected or os.environ.get("AGENT_HANDOFF_SESSION") or None


def _session(args: argparse.Namespace) -> str:
    return _known_session(args) or uuid.uuid4().hex[:12]


def _print_nothing_to_resume(svc: HandoffService, agent: str) -> None:
    print(f"No dispatched handoffs waiting for {agent}.")
    if agent not in known_agents():
        print(f"'{agent}' is not a known agent. Known agents: {', '.join(sorted(known_agents()))}")
    for s in svc.inbox(agent):  # already picked up
        owner = (s.acknowledged_by or {}).get("session_id")
        print(
            f"Handoff {s.handoff_id[:12]} is {s.status.value} in session {owner}. If that is your session, "
            f"continue with --session {owner}. If not, leave it to that session and tell the developer."
        )


def cmd_resume(args: argparse.Namespace) -> int:
    svc = _service(args)
    if args.id:
        hid = _id(svc, args.id)
    else:
        waiting = svc.resumable(args.agent, _known_session(args))
        if not waiting:
            _print_nothing_to_resume(svc, args.agent)
            return 1
        if len(waiting) > 1:
            print("Several handoffs are waiting; pass one id:")
            for s in waiting:
                print(_fmt_summary(s))
            return 1
        hid = waiting[0].handoff_id
    received = svc.receive(hid, args.agent)
    session = _session(args)
    print(received.briefing)
    print("")
    print(f"Package files: {received.mailbox_path}")
    if args.no_ack:
        print("(not acknowledged; run `handoff ack` when ready)")
        return 0
    ack = svc.acknowledge(hid, args.agent, session)
    note = " (already acknowledged by this session)" if ack.already_acknowledged else ""
    print(f"Acknowledged as {args.agent} session {session}{note}.")
    print(f"Use --session {session} with `handoff start` and `handoff complete`.")
    return 0


def cmd_ack(args: argparse.Namespace) -> int:
    svc = _service(args)
    session = _session(args)
    ack = svc.acknowledge(_id(svc, args.id), args.agent, session)
    print(f"{ack.status.value}; session {session}{' (repeat)' if ack.already_acknowledged else ''}")
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    svc = _service(args)
    s = svc.start(_id(svc, args.id), args.agent, args.session)
    print(f"Handoff {s.handoff_id[:12]} is {s.status.value}.")
    return 0


def cmd_complete(args: argparse.Namespace) -> int:
    svc = _service(args)
    s = svc.complete(_id(svc, args.id), args.agent, args.session, args.summary)
    print(f"Handoff {s.handoff_id[:12]} is {s.status.value}.")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    svc = _service(args)
    report = svc.verify(_id(svc, args.id))
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        for m in report.messages:
            print(m)
    return 0 if report.clean else 2


def cmd_events(args: argparse.Namespace) -> int:
    svc = _service(args)
    for e in svc.events(_id(svc, args.id)):
        trans = f"{e.from_status or ''}->{e.to_status}" if e.to_status else ""
        print(f"{e.at:%Y-%m-%d %H:%M:%S}  {e.kind:<22} {trans:<34} {e.actor}  {json.dumps(e.detail) if e.detail else ''}")
    return 0


def cmd_agents(args: argparse.Namespace) -> int:
    statuses = [a.detect() for a in all_adapters()]
    if args.json:
        print(json.dumps([s.to_dict() for s in statuses], indent=2))
        return 0
    for st in statuses:
        state = f"installed ({st.version})" if st.installed else "not installed"
        print(f"{st.agent:<12} {st.display_name:<14} {state}")
        print(f"{'':<12} capabilities: {', '.join(st.capabilities)}")
        for n in st.notes:
            print(f"{'':<12} note: {n}")
    return 0


def cmd_connect(args: argparse.Namespace) -> int:
    adapter = get_adapter(args.agent)
    if adapter is None:
        raise UnknownAgent(f"unknown agent '{args.agent}'")
    root = str(HandoffConfig.for_project(args.project).project_root)
    setup = adapter.setup(default_server_argv(root, adapter.agent))
    print(f"Connecting {adapter.display_name} to this project. Nothing is changed for you; run or paste these yourself.\n")
    if setup.mcp_command:
        print("1. Register the handoff MCP server:")
        print("   " + shell_join(setup.mcp_command))
        print("")
    if setup.mcp_config_snippet:
        print("   ...or add it to the config file directly:")
        print(setup.mcp_config_snippet)
        print("")
    if setup.guard_snippet:
        print("2. Optional: block edits while another agent owns this project:")
        print(setup.guard_snippet)
        print("")
    if setup.monitor_snippet:
        print("3. Optional: usage monitoring (merge into the same file if it exists):")
        print(setup.monitor_snippet)
        print("")
    for n in setup.notes:
        print(f"Note: {n}")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import run_stdio

    run_stdio(HandoffConfig.for_project(args.project), args.agent)
    return 0


def cmd_guard(args: argparse.Namespace) -> int:
    """PreToolUse-style hook: exit 2 (block) if another agent owns the
    project. Fails open on internal errors so a bug here never locks the
    developer out of their own agent."""
    try:
        if not sys.stdin.isatty():
            sys.stdin.read()  # hook payload; not needed beyond draining
        svc = _service(args)
        try:
            allowed, why = svc.edit_allowed(args.agent)
        finally:
            svc.close()
    except Exception as e:  # noqa: BLE001
        print(f"handoff guard: check skipped ({e})", file=sys.stderr)
        return 0
    if allowed:
        return 0
    print(why, file=sys.stderr)
    return 2


def _read_hook_payload() -> dict:
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _hook_project(args: argparse.Namespace, payload: dict) -> str:
    # An explicit --project wins; otherwise the agent's working directory.
    if args.project != ".":
        return args.project
    return str(payload.get("cwd") or ".")


def cmd_hook(args: argparse.Namespace) -> int:
    """Usage-monitoring hook for Claude Code and Codex.

    Always exits 0: a monitoring problem must never block or break the
    developer's agent session. Errors go to stderr (and nowhere else)."""
    from .monitoring import (
        normalize_claude_stop_failure,
        normalize_codex_interrupt,
        normalize_codex_post_model_request,
    )
    from .usage import UsageMonitor

    try:
        payload = _read_hook_payload()
        svc = HandoffService(HandoffConfig.for_project(_hook_project(args, payload)))
    except Exception as e:  # noqa: BLE001
        print(f"handoff hook: skipped ({e})", file=sys.stderr)
        return 0
    out: str | None = None
    try:
        mon = UsageMonitor(svc)
        agent, event = args.agent, args.event
        session = str(payload.get("session_id") or "") or None
        if event == "UserPromptSubmit":
            if session:
                mon.record_prompt(agent, session, str(payload.get("prompt") or ""))
            reminder = mon.reminder_for(agent)
            if reminder:
                out = json.dumps(
                    {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": reminder}}
                )
        elif event == "Stop":
            if session:
                mon.record_agent_message(agent, session, str(payload.get("last_assistant_message") or ""))
        elif agent == "claude-code" and event == "StopFailure":
            # Here last_assistant_message is the API error text, not Claude's
            # work; keep the message recorded by the last Stop hook instead.
            mon.handle(normalize_claude_stop_failure(payload))
        elif agent == "codex" and event == "PostModelRequest":
            ev = normalize_codex_post_model_request(payload)
            if ev:
                mon.handle(ev)
        elif agent == "codex" and event == "Interrupt":
            mon.handle(normalize_codex_interrupt(payload))
        else:
            print(f"handoff hook: nothing to do for {agent} {event}", file=sys.stderr)
    except Exception as e:  # noqa: BLE001
        print(f"handoff hook: skipped ({e})", file=sys.stderr)
    finally:
        svc.close()
    if out:
        print(out)
    elif args.agent == "codex" and args.event == "Stop":
        print("{}")  # Codex expects JSON on stdout from Stop hooks
    return 0


def cmd_statusline(args: argparse.Namespace) -> int:
    """Claude Code status line: records documented usage levels and prints
    a short summary. Optionally wraps the developer's existing command."""
    from .monitoring import parse_claude_rate_limits
    from .usage import UsageMonitor

    raw = ""
    try:
        raw = sys.stdin.read() if sys.stdin is not None and not sys.stdin.isatty() else ""
    except Exception:  # noqa: BLE001
        pass
    wrapped = ""
    if args.wrap:
        try:
            r = subprocess.run(
                args.wrap, shell=True, input=raw, capture_output=True, encoding="utf-8", errors="replace", timeout=10
            )
            wrapped = r.stdout.rstrip("\n")
        except Exception:  # noqa: BLE001
            wrapped = ""
    ours = ""
    try:
        payload = json.loads(raw) if raw.strip() else {}
        svc = HandoffService(HandoffConfig.for_project(_hook_project(args, payload)))
        try:
            mon = UsageMonitor(svc)
            levels = parse_claude_rate_limits(payload, args.agent)
            mon.record_levels(levels)
            ours = mon.status_line(args.agent, levels)
        finally:
            svc.close()
    except Exception as e:  # noqa: BLE001
        print(f"handoff statusline: {e}", file=sys.stderr)
    print(" | ".join(x for x in (wrapped, ours) if x))
    return 0


def cmd_usage(args: argparse.Namespace) -> int:
    from .usage import UsageMonitor

    svc = _service(args)
    try:
        data = UsageMonitor(svc).summary(args.limit)
    finally:
        svc.close()
    if args.json:
        print(json.dumps(data, indent=2, default=str))
        return 0
    print("Usage levels (as last reported by the agent):")
    if not data["levels"]:
        print("  none reported. Claude Code reports them through the status line; see `handoff connect claude-code`.")
    for lv in data["levels"]:
        resets = f", resets {lv['resets_at']:%Y-%m-%d %H:%M} UTC" if lv["resets_at"] else ""
        print(f"  {lv['agent']:<12} {lv['window']:<12} {lv['used_percentage']:5.1f}%{resets}")
    print("\nRecent usage events:")
    if not data["events"]:
        print("  none")
    for e in data["events"]:
        hid = f" -> handoff {e['handoff_id'][:8]}" if e["handoff_id"] else ""
        print(f"  {e['at']:%Y-%m-%d %H:%M} {e['agent']:<12} {e['signal']:<20} [{e['reliability']}] {e['action']}{hid}")
        print(f"      {e['summary']}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    svc = _service(args)
    st = svc.project_status()
    if not st["locked"]:
        print("No agent currently owns this project.")
    else:
        session = f", session {st['session_id']}" if st["session_id"] else ""
        print(f"Owned by {st['agent']} via handoff {st['handoff_id'][:12]} ({st['status']}{session}), since {st['acquired_at']}")
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    svc = _service(args)
    hid = _id(svc, args.id)
    extra = args.extra
    cmd = svc.launch_command(hid, extra)
    if not args.execute:
        # The short name, because PowerShell doesn't run a line that starts
        # with a quoted path. `launch_command` found it on PATH.
        name = Path(cmd[0]).stem
        print("Headless command (not run; add --execute to run it here):")
        print("  " + shell_join([name if shutil.which(name) else cmd[0], *cmd[1:]]))
        if not extra:
            _print_permissions_hint(svc, hid)
        return 0
    if _refuse_unless_developer("launch an agent"):
        return 3
    launched_at = svc.now()
    code = svc.launch(hid, actor=_actor(), extra_args=extra)
    _print_launch_result(svc, hid, code, launched_at)
    return code


def _print_permissions_hint(svc: HandoffService, hid: str) -> None:
    adapter = get_adapter(svc.get_summary(hid).destination_agent.agent)  # type: ignore[union-attr]
    if adapter and adapter.headless_permissions:
        print(f"\n{adapter.display_name} can't ask you for permission when it runs like this. To let it work on the files:")
        print(f"  handoff launch {hid[:12]} --execute -- {adapter.headless_permissions}")


def _print_launch_result(svc: HandoffService, hid: str, code: int, launched_at: datetime) -> None:
    """An exit code alone doesn't say whether the agent took the handoff."""
    s = svc.get_summary(hid)
    adapter = get_adapter(s.destination_agent.agent)  # type: ignore[union-attr]
    name, short = adapter.display_name if adapter else "The agent", hid[:12]
    print("")
    if s.status == HandoffStatus.COMPLETED:
        print(f"{name} completed handoff {short}.")
    elif s.status == HandoffStatus.DISPATCHED:
        print(f"{name} ended (exit code {code}) without picking up handoff {short}. It is still waiting for it.")
        _print_permissions_hint(svc, hid)
    elif s.status not in (HandoffStatus.ACKNOWLEDGED, HandoffStatus.IN_PROGRESS):
        print(f"{name} ended (exit code {code}). Handoff {short} is {s.status.value}.")
    elif code == 0:
        print(f"{name} ended without completing handoff {short}, which is still {s.status.value}.")
        print(f"If the work is not finished, continue in {name}, or close it: {_CLOSE_WITH[s.status].format(id=short)}")
    else:
        from .usage import UsageMonitor

        print(f"{name} quit (exit code {code}) before completing handoff {short}, for example at a usage limit.")
        saved = UsageMonitor(svc).launched_agent_quit(s, code, launched_at)
        if saved:
            print(f"Its work so far is saved as handoff {saved[:12]}. To pass it on, close the old one and approve it:")
            print(f"  {_CLOSE_WITH[s.status].format(id=short)}")
            print(f"  handoff approve {saved[:12]} --to <agent>")
        else:
            print("Its work so far could not be saved (see `handoff usage`). The files are still in the project.")


def cmd_reopen(args: argparse.Namespace) -> int:
    svc = _service(args)
    s = svc.reopen(_id(svc, args.id), actor=_actor())
    print(f"Handoff {s.handoff_id[:12]} is back in {s.status.value}. Approve it again, to the same or another agent:")
    print(f"  handoff approve {s.handoff_id[:12]} --to <agent>")
    return 0


def cmd_fail(args: argparse.Namespace) -> int:
    svc = _service(args)
    s = svc.fail(_id(svc, args.id), actor=_actor(), reason=args.reason)
    print(f"Handoff {s.handoff_id[:12]} marked FAILED; the project lock is released. Use `handoff reopen` to retry.")
    return 0


def _print_recovery(rep, verbose: bool = True) -> None:
    def short(items):
        return ", ".join(x[:12] if "/" not in x else x.split("/")[0] + "/" + x.split("/")[1][:12] for x in items)

    lines = [
        (rep.expired, "expired (deadline passed)"),
        (rep.interrupted_checkpoints, "interrupted checkpoints marked failed"),
        (rep.finished_deliveries, "interrupted deliveries completed"),
        (rep.removed_mailbox_entries, "stale mailbox entries removed"),
        (rep.removed_temp_dirs, "half-written mailbox temp dirs removed"),
    ]
    for items, label in lines:
        if items:
            print(f"repaired: {len(items)} {label}: {short(items)}")
    for hid in rep.needs_dispatch:
        print(f"action needed: {hid[:12]} is approved but not delivered. Run `handoff dispatch {hid[:12]}`.")
    for hid in rep.possibly_abandoned:
        print(
            f"check: {hid[:12]} has been IN_PROGRESS with no activity for a long time. If the agent session died, "
            f"run `handoff fail {hid[:12]} --reason ...` and then `handoff reopen {hid[:12]}`."
        )
    for e in rep.errors:
        print(f"error: {e}")
    if verbose and not (rep.repaired or rep.needs_dispatch or rep.possibly_abandoned or rep.errors):
        print("All good: nothing to repair.")


def cmd_doctor(args: argparse.Namespace) -> int:
    """Repair what interrupted processes left behind; report what needs you."""
    svc = _service(args)
    try:
        rep = svc.recover()
    finally:
        svc.close()
    _print_recovery(rep)
    return 1 if rep.errors else 0


def cmd_serve(args: argparse.Namespace) -> int:
    if running_inside_agent():
        print(
            "Refusing to start the server from inside an agent: it prints the approval token, and with that an agent\n"
            "could approve its own handoff. Run `handoff serve` yourself, in your own terminal.",
            file=sys.stderr,
        )
        return 3
    import secrets

    import uvicorn

    from .api import create_app

    token = secrets.token_urlsafe(24)
    hosts = None if args.host in ("127.0.0.1", "localhost", "::1") else ["127.0.0.1", "localhost", "::1", args.host]
    config = HandoffConfig.for_project(args.project)
    svc = HandoffService(config)
    try:
        _print_recovery(svc.recover(), verbose=False)  # repair leftovers of a previous crash
    finally:
        svc.close()
    app = create_app(config, approval_token=token, allowed_hosts=hosts)
    print(f"Open http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}/")
    print(f"Approval token (enter it in the UI to approve handoffs; never stored on disk): {token}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


# --------------------------------------------------------------------------- #


def _positive_hours(text: str) -> float:
    try:
        hours = float(text)
    except ValueError:
        hours = 0
    if not hours > 0:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number of hours greater than 0")
    return hours


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="handoff", description="Developer-approved handoffs between AI coding agents.")
    ap.add_argument("--project", default=".", help="project directory (default: current)")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create the .agent-handoff store").set_defaults(fn=cmd_init)
    sub.add_parser("template", help="print an example checkpoint input").set_defaults(fn=cmd_template)
    sp = sub.add_parser("schema", help="print JSON schema")
    sp.add_argument("which", choices=["package", "input"], nargs="?", default="package")
    sp.set_defaults(fn=cmd_schema)

    def add_input(p: argparse.ArgumentParser) -> None:
        p.add_argument("--from", dest="from_file", help="checkpoint input JSON file, or '-' for stdin")
        p.add_argument("--objective")
        p.add_argument("--summary")
        p.add_argument("--pending", action="append", help="pending task (repeatable)")
        p.add_argument("--next", action="append", help="next step (repeatable)")
        p.add_argument("--test-command", help="run this test command and record the real result")

    cp = sub.add_parser("checkpoint", help="save progress and queue a handoff for approval")
    cp.add_argument("--agent", help=f"source agent ({', '.join(known_agents())}); auto-detected if possible")
    cp.add_argument("--session", help="source agent session id")
    cp.add_argument("--trigger", default="manual", choices=[t.value for t in HandoffTrigger])
    cp.add_argument("--idempotency-key")
    cp.add_argument("--ttl-hours", type=_positive_hours, help="expire if nobody picks it up within this time (default 72)")
    add_input(cp)
    cp.set_defaults(fn=cmd_checkpoint)

    rp = sub.add_parser("recheckpoint", help="capture a new revision of a pending handoff")
    rp.add_argument("id")
    add_input(rp)
    rp.set_defaults(fn=cmd_recheckpoint)

    lp = sub.add_parser("list", help="list handoffs")
    lp.add_argument("--status", action="append", type=str.upper, choices=[str(s) for s in HandoffStatus], metavar="STATUS")
    lp.add_argument("--all", action="store_true", help="all projects in this store")
    lp.add_argument("--json", action="store_true", help="print summaries as a JSON array")
    lp.set_defaults(fn=cmd_list)

    sp = sub.add_parser("show", help="review a handoff")
    sp.add_argument("id")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--revision", type=int)
    sp.set_defaults(fn=cmd_show)

    diffp = sub.add_parser("diff", help="print the stored redacted diff")
    diffp.add_argument("id")
    diffp.add_argument("--revision", type=int)
    diffp.set_defaults(fn=cmd_diff)

    ap_ = sub.add_parser("approve", help="(developer) approve and deliver a handoff")
    ap_.add_argument("id")
    ap_.add_argument("--to", required=True, help="destination agent")
    ap_.add_argument("--instructions", help="continuation instructions for the destination agent")
    ap_.add_argument("--instructions-file")
    ap_.add_argument("--no-dispatch", action="store_true")
    ap_.set_defaults(fn=cmd_approve)

    for name, fn, h in [("reject", cmd_reject, "reject a handoff"), ("cancel", cmd_cancel, "cancel a handoff")]:
        p = sub.add_parser(name, help=h)
        p.add_argument("id")
        p.add_argument("--reason")
        p.set_defaults(fn=fn)

    dp = sub.add_parser("dispatch", help="(re)deliver an approved handoff")
    dp.add_argument("id")
    dp.set_defaults(fn=cmd_dispatch)

    ip = sub.add_parser("inbox", help="handoffs delivered to an agent")
    ip.add_argument("--agent", required=True)
    ip.add_argument("--json", action="store_true", help="print summaries as a JSON array")
    ip.set_defaults(fn=cmd_inbox)

    rs = sub.add_parser("resume", help="(destination agent) load, verify and acknowledge a handoff")
    rs.add_argument("id", nargs="?")
    rs.add_argument("--agent", required=True)
    rs.add_argument("--session")
    rs.add_argument("--no-ack", action="store_true")
    rs.set_defaults(fn=cmd_resume)

    ak = sub.add_parser("ack", help="acknowledge receipt")
    ak.add_argument("id")
    ak.add_argument("--agent", required=True)
    ak.add_argument("--session")
    ak.set_defaults(fn=cmd_ack)

    for name, fn in [("start", cmd_start), ("complete", cmd_complete)]:
        p = sub.add_parser(name)
        p.add_argument("id")
        p.add_argument("--agent", required=True)
        p.add_argument("--session", required=True)
        if name == "complete":
            p.add_argument("--summary")
        p.set_defaults(fn=fn)

    vp = sub.add_parser("verify", help="compare checkpoint with the live workspace")
    vp.add_argument("id")
    vp.add_argument("--json", action="store_true")
    vp.set_defaults(fn=cmd_verify)

    ep = sub.add_parser("events", help="audit log for a handoff")
    ep.add_argument("id")
    ep.set_defaults(fn=cmd_events)

    ag = sub.add_parser("agents", help="detect installed agents and their capabilities")
    ag.add_argument("--json", action="store_true")
    ag.set_defaults(fn=cmd_agents)

    cn = sub.add_parser("connect", help="show how to connect an agent (MCP server, edit guard)")
    cn.add_argument("agent")
    cn.set_defaults(fn=cmd_connect)

    mp = sub.add_parser("mcp", help="run the MCP server over stdio (started by the agent)")
    mp.add_argument("--agent", required=True)
    mp.set_defaults(fn=cmd_mcp)

    gd = sub.add_parser("guard", help="edit-guard hook: exits 2 if another agent owns the project")
    gd.add_argument("--agent", required=True)
    gd.set_defaults(fn=cmd_guard)

    hk = sub.add_parser("hook", help="usage-monitoring hook (run by Claude Code / Codex; always exits 0)")
    hk.add_argument("agent", choices=["claude-code", "codex"])
    hk.add_argument("event", help="hook event name, e.g. StopFailure, UserPromptSubmit, Stop")
    hk.set_defaults(fn=cmd_hook)

    sl = sub.add_parser("statusline", help="Claude Code status line: records usage levels, prints a summary")
    sl.add_argument("--agent", default="claude-code")
    sl.add_argument("--wrap", help="your existing status line command; its output is shown first")
    sl.set_defaults(fn=cmd_statusline)

    us = sub.add_parser("usage", help="usage levels and usage-limit events for this project")
    us.add_argument("--limit", type=int, default=20)
    us.add_argument("--json", action="store_true")
    us.set_defaults(fn=cmd_usage)

    dr = sub.add_parser("doctor", help="repair leftovers of interrupted processes; report what needs you")
    dr.set_defaults(fn=cmd_doctor)

    st = sub.add_parser("status", help="which agent currently owns this project")
    st.set_defaults(fn=cmd_status)

    ln = sub.add_parser(
        "launch",
        help="(developer) start the destination agent headless on a dispatched handoff",
        epilog="Extra arguments for the agent CLI go after --, e.g. `handoff launch <id> --execute -- --sandbox workspace-write`",
    )
    ln.add_argument("id")
    ln.add_argument("--execute", action="store_true", help="actually run it (otherwise just print the command)")
    ln.set_defaults(fn=cmd_launch)

    ro = sub.add_parser("reopen", help="send a FAILED handoff back for approval (retry or another agent)")
    ro.add_argument("id")
    ro.set_defaults(fn=cmd_reopen)

    fl = sub.add_parser("fail", help="mark a handoff failed (e.g. the agent session died)")
    fl.add_argument("id")
    fl.add_argument("--reason", required=True)
    fl.set_defaults(fn=cmd_fail)

    sv = sub.add_parser("serve", help="run the local HTTP API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8765)
    sv.set_defaults(fn=cmd_serve)
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):  # agents send hook payloads as UTF-8, also on Windows
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:  # everything after `--` is passed through to the agent CLI (launch only)
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1 :]
    parser = build_parser()
    args = parser.parse_args(argv)
    if extra and args.command != "launch":
        parser.error("arguments after -- are only accepted by `launch`")
    args.extra = extra
    try:
        return args.fn(args)
    except ProjectBusy as e:
        print(f"error: {e}", file=sys.stderr)
        if e.owner_status in _CLOSE_WITH:
            print(f"  {_CLOSE_WITH[HandoffStatus(e.owner_status)].format(id=e.owner_handoff[:12])}", file=sys.stderr)
        return 2
    except DBAPIError as e:  # e.g. read-only in an agent's sandbox, or PostgreSQL doesn't answer
        reason = (str(e.orig).splitlines() or ["unknown error"])[0]
        print(f"error: the handoff store can't be used: {reason}", file=sys.stderr)
        if "readonly" in reason:
            print("In a read-only sandbox, use the handoff MCP tools instead, or allow writing to the project.", file=sys.stderr)
        return 2
    except (
        HandoffError,
        NotFound,
        UnknownAgent,
        InvalidTransition,
        ConcurrentModification,
        SecretLeakError,
        ValidationError,
        json.JSONDecodeError,
        GitError,
    ) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except OSError as e:  # e.g. a file named on the command line doesn't exist
        print(f"error: {e.strerror or e}{f': {e.filename}' if e.filename else ''}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
