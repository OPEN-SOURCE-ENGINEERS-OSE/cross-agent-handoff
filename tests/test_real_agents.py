"""Handoffs between the real Claude Code and Codex programs.

The other tests call our code the way these programs are documented to do.
Here the programs themselves run, so a change in one of them shows up. No
account is needed or used: a small local server answers in place of the
models, and the home folder is a temporary one.

Off by default. Install `claude` and `codex`, then:

    AGENT_HANDOFF_REAL_AGENTS=1 python -m pytest tests/test_real_agents.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent_handoff import cli
from agent_handoff.adapters import default_server_argv, get_adapter
from agent_handoff.agents import resolve_agent
from agent_handoff.models import CheckpointInput
from agent_handoff.service import HandoffConfig, HandoffService
from agent_handoff.state import HandoffStatus as S

pytestmark = pytest.mark.skipif(
    os.environ.get("AGENT_HANDOFF_REAL_AGENTS") != "1" or os.name == "nt",
    reason="starts the real programs; set AGENT_HANDOFF_REAL_AGENTS=1",
)

OTHER = {"claude-code": "codex", "codex": "claude-code"}
LIMIT = "limit"  # a step: the provider answers that the usage limit is reached


# --------------------------------------------------------------------------- #
# The stand-in for both model providers
# --------------------------------------------------------------------------- #


class _Model(BaseHTTPRequestHandler):
    """Answers each request that offers tools with the next step of the test:
    a text, a (tool, input) call, or LIMIT."""

    def log_message(self, *_):
        pass

    def do_HEAD(self):
        self._send(200, b"", "text/plain")

    def do_GET(self):
        self._send(200, b'{"data": [], "models": []}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append(body)
        step = "ok"
        if body.get("tools"):
            step = self.server.steps.pop(0) if self.server.steps else "Done."
        if step == LIMIT:
            error = {"type": "rate_limit_error", "message": "You have hit your usage limit."}
            return self._send(429, json.dumps({"type": "error", "error": error}).encode())
        events = self._claude(step) if "/messages" in self.path else self._codex(step)
        self._send(200, "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode(), "text/event-stream")

    def _claude(self, step):
        """Anthropic Messages API"""
        if isinstance(step, str):
            block, delta, stop = {"type": "text", "text": ""}, {"type": "text_delta", "text": step}, "end_turn"
        else:
            block = {"type": "tool_use", "id": f"toolu_{len(self.server.requests)}", "name": step[0], "input": {}}
            delta, stop = {"type": "input_json_delta", "partial_json": json.dumps(step[1])}, "tool_use"
        message = {"id": "msg_1", "type": "message", "role": "assistant", "model": "stand-in", "content": [],
                   "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}  # fmt: skip
        return [
            {"type": "message_start", "message": message},
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "content_block_delta", "index": 0, "delta": delta},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ]

    def _codex(self, step):
        """OpenAI Responses API"""
        if isinstance(step, str):
            item = {"type": "message", "id": "m", "role": "assistant", "content": [{"type": "output_text", "text": step}]}
        else:
            namespace, _, name = step[0].rpartition(".")
            item = {"type": "function_call", "call_id": f"call_{len(self.server.requests)}", "name": name, "arguments": json.dumps(step[1])}
            if namespace:
                item["namespace"] = namespace
        usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
        return [
            {"type": "response.created", "response": {"id": "r"}},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": {"id": "r", "status": "completed", "output": [item], "usage": usage}},
        ]

    def _send(self, code, data, ctype="application/json"):
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(data)))
        self.send_header("x-should-retry", "false")
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def model():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    server.steps, server.requests = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


# --------------------------------------------------------------------------- #
# Both programs, connected as `handoff connect` says
# --------------------------------------------------------------------------- #


def _paste(snippet: str) -> dict:
    return json.loads(snippet[snippet.index("{"):])


@pytest.fixture
def project(repo, model, tmp_path, monkeypatch):
    for exe in ("claude", "codex"):
        if not shutil.which(exe):
            pytest.fail(f"`{exe}` is not installed")
    home, url = tmp_path / "home", f"http://127.0.0.1:{model.server_port}"
    (home / ".codex").mkdir(parents=True)
    for name in list(os.environ):  # nothing of the developer's own account or setup
        if name.upper().startswith(("ANTHROPIC", "CLAUDE", "OPENAI", "CODEX", "AGENT_HANDOFF_DATABASE")) or "PROXY" in name.upper():
            monkeypatch.delenv(name)
    for name, value in {
        "HOME": str(home), "ANTHROPIC_BASE_URL": url, "ANTHROPIC_API_KEY": "none", "CLAUDE_CODE_MAX_RETRIES": "0",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "ENABLE_TOOL_SEARCH": "false",
    }.items():  # fmt: skip
        monkeypatch.setenv(name, value)

    claude = get_adapter("claude-code").setup(default_server_argv(str(repo), "claude-code"))
    (repo / ".mcp.json").write_text(json.dumps(_paste(claude.mcp_config_snippet)), encoding="utf-8")
    (repo / ".claude").mkdir()
    settings = _paste(claude.guard_snippet) | {"enabledMcpjsonServers": ["agent-handoff"]}  # what "yes" to its question saves
    (repo / ".claude" / "settings.json").write_text(json.dumps(settings), encoding="utf-8")

    codex = get_adapter("codex").setup(default_server_argv(str(repo), "codex"))
    (repo / ".codex").mkdir()
    (repo / ".codex" / "hooks.json").write_text(json.dumps(_paste(codex.guard_snippet)), encoding="utf-8")
    (home / ".codex" / "config.toml").write_text(
        f'model = "stand-in"\nmodel_provider = "local"\n\n{codex.mcp_config_snippet}\n\n'
        f'[model_providers.local]\nname = "local"\nbase_url = "{url}/v1"\nwire_api = "responses"\n'
        "request_max_retries = 0\nstream_max_retries = 0\nsupports_websockets = false\n\n"
        f'[projects."{repo}"]\ntrust_level = "trusted"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "is_interactive", lambda: True)
    svc = HandoffService(HandoffConfig.for_project(repo))
    yield svc
    svc.close()


def _handoff_to(svc, agent) -> str:
    task = CheckpointInput(objective="Update the README", next_steps=["Say what the project does"])
    hid = svc.create_handoff(task, resolve_agent(OTHER[agent]), actor="t").handoff_id
    svc.approve(hid, actor="developer:t", destination=resolve_agent(agent), reviewed_revision=1)
    svc.dispatch(hid, actor="developer:t")
    return hid


def _tool(agent, name):
    return f"mcp__agent-handoff__{name}" if agent == "claude-code" else f"mcp__agent_handoff.{name}"


def _edit(agent, repo):
    """The agent's own way to change a file."""
    if agent == "claude-code":
        return ("Edit", {"file_path": str(repo / "README.md"), "old_string": "# demo", "new_string": "# changed"})
    patch = "*** Begin Patch\n*** Update File: README.md\n@@\n-# demo\n+# changed\n*** End Patch"
    return ("exec_command", {"cmd": f"apply_patch <<'EOF'\n{patch}\nEOF"})


def _launch(svc, hid, agent) -> int:
    flags = get_adapter(agent).headless_permissions.split()  # the ones that `handoff launch` suggests
    return cli.main(["--project", str(svc.config.project_root), "launch", hid, "--execute", "--", *flags])


@pytest.mark.parametrize("agent", OTHER)
def test_launched_agent_takes_over_and_finishes(project, model, repo, agent):
    hid = _handoff_to(project, agent)
    read_first = [("Read", {"file_path": str(repo / "README.md")})] if agent == "claude-code" else []
    model.steps = [
        (_tool(agent, "handoff_resume"), {"handoff_id": hid}),
        (_tool(agent, "handoff_start"), {"handoff_id": hid}),
        *read_first,
        _edit(agent, repo),
        (_tool(agent, "handoff_complete"), {"handoff_id": hid, "summary": "README updated"}),
        "Done.",
    ]
    assert _launch(project, hid, agent) == 0
    assert project.get_summary(hid).status == S.COMPLETED
    assert (repo / "README.md").read_text(encoding="utf-8") == "# changed\n"
    assert "Say what the project does" in json.dumps(model.requests[-1])  # the briefing reached the model


@pytest.mark.parametrize("agent", OTHER)
def test_work_is_saved_when_a_launched_agent_hits_its_limit(project, model, agent):
    hid = _handoff_to(project, agent)
    model.steps = [(_tool(agent, n), {"handoff_id": hid}) for n in ("handoff_resume", "handoff_start")] + [LIMIT]
    assert _launch(project, hid, agent) != 0
    (saved,) = project.list_handoffs([S.PENDING_APPROVAL])
    assert saved.source_agent.agent == agent and saved.objective == "Update the README"


@pytest.mark.parametrize("agent", OTHER)
def test_edit_guard_stops_the_agent_that_does_not_own_the_project(project, model, repo, agent):
    _handoff_to(project, OTHER[agent])
    model.steps = [("Read", {"file_path": str(repo / "README.md")})] if agent == "claude-code" else []
    model.steps += [_edit(agent, repo), "Done."]
    argv = {
        "claude-code": ["claude", "-p", "Change the README", "--permission-mode", "acceptEdits"],
        # Codex runs new hooks only after the developer has reviewed them.
        "codex": ["codex", "exec", "Change the README", "--sandbox", "workspace-write", "--dangerously-bypass-hook-trust"],
    }[agent]
    subprocess.run(argv, cwd=repo, stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=True)
    assert (repo / "README.md").read_text(encoding="utf-8") == "# demo\n"
    assert "has been handed off to" in json.dumps(model.requests[-1])
