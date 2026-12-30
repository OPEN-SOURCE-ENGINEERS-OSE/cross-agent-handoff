import json
import time

import pytest

from agent_handoff.security import SecretLeakError, SecretRedactor, is_sensitive_path

R = SecretRedactor(environ={})


@pytest.mark.parametrize(
    "secret,kind",
    [
        ("hf_" + "a" * 34, "huggingface_token"),
        ("SG." + "b" * 22 + "." + "c" * 43, "sendgrid_api_key"),
        ("SK" + "a" * 32, "twilio_api_key"),
        ("sk-ant-api03-" + "a" * 40, "anthropic_api_key"),
        ("sk-proj-" + "B" * 40, "openai_api_key"),
        ("ghp_" + "c" * 36, "github_token"),
        ("AKIA" + "ABCDEFGHIJKLMNOP", "aws_access_key_id"),
        ("xoxb-1234567890-abcdefghij", "slack_token"),
        ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U", "jwt"),
    ],
)
def test_known_formats_redacted(secret, kind):
    r = R.redact(f"config uses {secret} here")
    assert secret not in r.text
    assert r.counts[kind] == 1


def test_private_key_block():
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\nabc\n-----END RSA PRIVATE KEY-----"
    r = R.redact("key:\n" + pem)
    assert "MIIEow" not in r.text
    assert r.counts["private_key"] == 1


def test_assignment_values_redacted_but_code_references_kept():
    text = 'DB_PASSWORD="hunter2hunter2"\napi_key = os.environ["API_KEY"]\ntoken: ${GITHUB_TOKEN}\n'
    r = R.redact(text)
    assert "hunter2hunter2" not in r.text
    assert 'os.environ["API_KEY"]' in r.text
    assert "${GITHUB_TOKEN}" in r.text


def test_placeholders_not_redacted():
    r = R.redact("API_KEY=your_api_key_here\nPASSWORD=changeme")
    assert r.total == 0


def test_url_credentials():
    r = R.redact("postgres://admin:s3cretPass@db.internal:5432/app")
    assert "s3cretPass" not in r.text
    assert "admin" in r.text


def test_environment_values_redacted():
    red = SecretRedactor(environ={"MY_SERVICE_TOKEN": "zq81-very-private-value", "HOME_DIR": "/home/x", "GIT_AUTHOR_NAME": "Some Developer"})
    r = red.redact("the token is zq81-very-private-value; author Some Developer")
    assert "zq81-very-private-value" not in r.text
    assert "Some Developer" in r.text  # not a secret-named variable
    assert r.counts["environment_variable"] == 1


def test_redact_obj_recurses():
    obj = {"a": ["ghp_" + "x" * 36, {"b": "fine"}], "n": 3}
    out, counts = R.redact_obj(obj)
    assert "ghp_" not in str(out)
    assert out["n"] == 3 and out["a"][1]["b"] == "fine"
    assert counts["github_token"] == 1


def test_assert_no_secrets():
    R.assert_no_secrets("nothing to see")
    with pytest.raises(SecretLeakError):
        R.assert_no_secrets("sk-ant-" + "z" * 30)


def test_redaction_is_idempotent():
    once = R.redact('SECRET_KEY="abcdefgh123"').text
    assert R.redact(once).total == 0


@pytest.mark.parametrize(
    "path,expected",
    [
        (".env", True),
        ("config/.env.production", True),
        (".env.example", False),
        ("keys/server.pem", True),
        ("home/.ssh/id_ed25519", True),
        ("app/main.py", False),
        ("secrets.yaml", True),
        ("infra/prod.tfvars", True),
    ],
)
def test_sensitive_paths(path, expected):
    assert is_sensitive_path(path) is expected


@pytest.mark.parametrize(
    "text",
    [
        'curl "https://x.example/login?token=${TOKEN}&password=hunter2hunter2"',  # after a value that is no secret
        "https://x.example/cb?access_token=$T&client_secret=hunter2hunter2",
        'token = password = "hunter2hunter2"',  # a value that is also the next name
        "my_db://admin:hunter2hunter2@db.internal/app",
        "使用token:hunter2hunter2 登录",  # no space before the name
        "Test login: a@b.example (password: hunter2hunter2).",
    ],
)
def test_secrets_next_to_other_text_are_found(text):
    assert "hunter2hunter2" not in R.redact(text).text
    assert R.redact(R.redact(text).text).total == 0


def test_type_hints_in_brackets_are_not_secrets():
    code = "def refresh(self, token: AuthToken) -> None:\n    login(password=user_password)"
    assert R.redact(code).text == code


def test_long_unbroken_lines_are_scanned_quickly():
    # Minified files and SVG paths. This took minutes when the time grew with
    # the square of the line length.
    line = "-1.5.25-3.75" * 20_000  # 240 KB
    started = time.perf_counter()
    assert R.redact(line).text == line
    assert time.perf_counter() - started < 10


def test_json_gate_reads_strings_not_escapes():
    # In JSON the line breaks are "\\n\\n", which is not the value of "token".
    harmless = json.dumps({"summary": "Remaining work on the auth token:\n\nNext, add the route."})
    R.assert_no_secrets_json(harmless)
    with pytest.raises(SecretLeakError):
        R.assert_no_secrets_json(json.dumps({"a": [{"b": "token:\nhunter2hunter2"}]}))


def test_new_credential_patterns_leave_short_identifiers_intact():
    text = "hf_model_name SG.example.value SK1234"
    assert R.redact(text).text == text
    assert R.redact(text).total == 0
