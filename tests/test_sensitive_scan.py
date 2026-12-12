# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the sensitive-information scanner's public interfaces."""

import io
import sys
from pathlib import Path

import pytest

from tests.ci_test_utils import load_module


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / ".github"
    / "scripts"
    / "sensitive_scan.py"
)
sensitive_scan = load_module("sensitive_scan", MODULE_PATH)


def _email() -> str:
    return "reviewer" + "@" + "baidu" + ".com"


def _dev_node() -> str:
    return "example" + "_pro" + "1234"


def test_ci_summary_omits_locations_and_snippets(capsys):
    findings = [
        sensitive_scan.Finding(
            rule="corp-email",
            severity="error",
            title="Corporate email address",
            location="private/path.txt",
            line=7,
            snippet=_email(),
            hint="remove",
        ),
        sensitive_scan.Finding(
            rule="internal-cluster-path",
            severity="warn",
            title="Internal path",
            location="runner/config.env",
            line=11,
            snippet="/private/runner/path",
            hint="replace",
        ),
    ]

    sensitive_scan.report_ci_summary(findings, strict=True)
    output = capsys.readouterr().out

    assert "corp-email (1)" in output
    assert "internal-cluster-path (1)" in output
    assert "private/path.txt" not in output
    assert "runner/config.env" not in output
    assert _email() not in output
    assert "/private/runner/path" not in output
    assert "FAIL (2 blocking finding(s))" in output


def test_ci_summary_clean_result(capsys):
    sensitive_scan.report_ci_summary([], strict=True)
    assert capsys.readouterr().out == (
        "sensitive-scan: 0 error(s), 0 warning(s), 0 total\n"
        "sensitive-scan: PASS\n"
    )


def test_history_fixture_is_scanned_without_printing_private_values(monkeypatch, capsys):
    history_email = _email()
    deleted_name = "deleted-history-fixture.txt"

    def fake_git(*args: str, check: bool = True) -> str:
        if args[:2] == ("log", "--all") and "<%ae>" in args[-1]:
            return f"Reviewer {history_email}\n"
        if args[:2] == ("log", "--all"):
            return "release notes\n"
        if args[0] == "tag":
            return ""
        if args[0] == "branch":
            return "main\n"
        if args[:2] == ("ls-tree", "-r"):
            return f"{deleted_name}\n"
        if args[:2] == ("show", f"HEAD:{deleted_name}"):
            return f"owner = '{history_email}'\n"
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(sensitive_scan, "git", fake_git)
    monkeypatch.setattr(sensitive_scan, "candidate_files", lambda _: [])
    rules = sensitive_scan.compile_rules(["corp-email"])
    findings = sensitive_scan.scan_history(rules, sensitive_scan.compile_allowlist())

    assert len(findings) == 2
    assert {finding.location for finding in findings} == {
        "git:authors",
        f"git:HEAD:{deleted_name}",
    }
    sensitive_scan.report_ci_summary(findings, strict=True)
    output = capsys.readouterr().out
    assert history_email not in output
    assert deleted_name not in output
    assert "corp-email (2)" in output


def test_absolute_path_filter_is_normalized(monkeypatch, tmp_path):
    root = str(tmp_path)
    absolute = str(Path(root) / "tests")
    assert sensitive_scan.normalize_path_filters([absolute], root) == ["tests"]


def test_path_filter_outside_repository_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as exc:
        sensitive_scan.normalize_path_filters([str(tmp_path.parent)], str(tmp_path))
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "text",
    [
        "B" + "ZZ",
        "B" + "ZZ" + "2",
        "H" + "zz" + "2",
        "N" + "zz" + "10",
        "P" + "6" + "K",
    ],
)
def test_internal_codename_shapes_are_detected(text):
    findings = sensitive_scan.scan_text(
        sensitive_scan.compile_rules(["internal-codename"]),
        sensitive_scan.compile_allowlist(),
        "fixture.txt",
        [text],
        "fixture.txt",
    )
    assert [finding.rule for finding in findings] == ["internal-codename"]


@pytest.mark.parametrize(
    "text",
    ["BUZZ", "JAZZ", "blackwell", "sm100", "COMPILE_ENV=blackwell"],
)
def test_public_architecture_names_are_not_codenames(text):
    findings = sensitive_scan.scan_text(
        sensitive_scan.compile_rules(["internal-codename"]),
        sensitive_scan.compile_allowlist(),
        "fixture.txt",
        [text],
        "fixture.txt",
    )
    assert findings == []


@pytest.mark.parametrize(
    "text",
    ["p2p", "P2P", "--cp-comm-type p2p", "--cp-comm-type P2P"],
)
def test_p2p_is_not_a_codename(text):
    findings = sensitive_scan.scan_text(
        sensitive_scan.compile_rules(["internal-codename"]),
        sensitive_scan.compile_allowlist(),
        "fixture.txt",
        [text],
        "fixture.txt",
    )
    assert findings == []


def test_internal_dev_node_is_detected():
    findings = sensitive_scan.scan_text(
        sensitive_scan.compile_rules(["internal-dev-node"]),
        sensitive_scan.compile_allowlist(),
        "arch_renaming_summary.md:141",
        [f"在 `{_dev_node()}` 中重新运行完整 arch 单元测试"],
        "arch_renaming_summary.md",
    )
    assert [finding.rule for finding in findings] == ["internal-dev-node"]


def test_stdin_scan_uses_aggregate_output(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sensitive_scan.py",
            "--stdin",
            "--ci-summary",
            "--path-label",
            "github:pr",
        ],
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(_dev_node() + "\n"))

    assert sensitive_scan.main() == 1
    output = capsys.readouterr().out
    assert "internal-dev-node (1)" in output
    assert _dev_node() not in output


def test_stdin_clean_scan(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sensitive_scan.py",
            "--stdin",
            "--ci-summary",
            "--path-label",
            "github:pr",
        ],
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("blackwell\nSM100\n"))

    assert sensitive_scan.main() == 0
    assert "sensitive-scan: PASS" in capsys.readouterr().out


def _runner_proxy_line(endpoint: str, protocol: str = "HTTP") -> str:
    return (
        f"Runner is running behind proxy server '{endpoint}' "
        f"for all {protocol} requests."
    )


@pytest.mark.parametrize("protocol", ["HTTP", "HTTPS"])
@pytest.mark.parametrize(
    "endpoint",
    [
        "http://proxy.example.invalid:8080",
        "https://proxy.example.invalid:8443",
        "http://operator:example-password@proxy.example.invalid:8080",
        "http://operator:example%40password@proxy.example.invalid:8080",
        "http://operator:example%3Apassword@proxy.example.invalid:8080",
    ],
)
def test_runner_startup_proxy_is_detected_without_reprinting_endpoint(
    endpoint, protocol, capsys
):
    rules = sensitive_scan.compile_rules(None)
    findings = sensitive_scan.scan_text(
        rules,
        sensitive_scan.compile_allowlist(),
        "job.log",
        ["2026-01-01T00:00:00Z " + _runner_proxy_line(endpoint, protocol)],
        "job.log",
    )

    assert len(findings) == 1
    assert findings[0].rule == "runner-proxy-disclosure"
    assert findings[0].severity == "error"
    assert endpoint not in findings[0].snippet
    assert "proxy.example.invalid" not in findings[0].snippet
    assert "example-password" not in findings[0].snippet
    sensitive_scan.report_ci_summary(findings, strict=True)
    output = capsys.readouterr().out
    assert "runner-proxy-disclosure (1)" in output
    assert endpoint not in output


@pytest.mark.parametrize(
    "endpoint",
    [
        "***",
        "http://***:8080",
        "http://127.0.0.1:8080",
        "http://localhost:8080",
        "http://[::1]:8080",
        "http://operator:example%40password@127.0.0.1:8080",
        "http://operator:example%40password@localhost:8080",
        "http://operator:example%40password@[::1]:8080",
    ],
)
def test_masked_and_loopback_runner_proxies_are_allowed(endpoint):
    findings = sensitive_scan.scan_text(
        sensitive_scan.compile_rules(None),
        sensitive_scan.compile_allowlist(),
        "job.log",
        [_runner_proxy_line(endpoint)],
        "job.log",
    )
    assert findings == []
