"""The shared change planner must skip heavy jobs only for proven safe metadata/config scopes."""

from pathlib import Path

import pytest

from codecheck import plan, scope


@pytest.mark.parametrize(
    "paths",
    [
        {"docs/decisions/hardware.toml"},
        {"hardware/facility.toml"},
        {
            "hardware/payload.toml",
            "hardware/carrier.toml",
            "hardware/facility.toml",
            "docs/decisions/safety.toml",
        },
        {"docs/vocabulary.toml", "docs/spelling.txt"},
        {"docs/design.md", "docs/tracking/design.md", "README.md", "LICENSE"},
    ],
)
def test_metadata_only_changes_skip_heavy_jobs(paths: set[str]) -> None:
    chosen = plan.choose(paths)
    assert chosen.mode == "metadata"
    assert not any(
        (
            chosen.tests,
            chosen.tool_tests,
            chosen.arm,
            chosen.proof,
            chosen.strength,
            chosen.package,
            chosen.audit,
            chosen.deep,
        )
    )


def test_config_only_changes_run_live_tests_only() -> None:
    for paths in (
        {"config/books/flight_settings.json", "hardware/payload.toml"},
        {"config/books/flight_settings.json", "hardware/facility.toml"},
    ):
        chosen = plan.choose(paths)
        assert chosen.mode == "config"
        assert chosen.tests is True
        assert not any(
            (
                chosen.tool_tests,
                chosen.arm,
                chosen.proof,
                chosen.strength,
                chosen.package,
                chosen.audit,
            )
        )


def test_package_code_changes_run_all_shipped_checks_and_skip_isolated_tool_tests() -> None:
    chosen = plan.choose({"packages/flight/src/pact/flight/motion/limits.py", "docs/design.md"})
    assert chosen.mode == "code"
    assert all(
        (chosen.tests, chosen.arm, chosen.proof, chosen.strength, chosen.package, chosen.audit)
    )
    assert chosen.tool_tests is False
    assert chosen.deep is False


@pytest.mark.parametrize(
    "paths",
    [
        None,
        set(),
        {"AGENTS.md"},
        {"CLAUDE.md"},
        {"docs/checks/design.md"},
        {"CODEOWNERS"},
        {"pyproject.toml"},
        {"uv.lock"},
        {"packages/flight/pyproject.toml"},
        {"tools/codecheck/guard.py"},
        {".github/workflows/ci.yml"},
        {"config/cards/flight-00000000.json"},
        {"unexpected/file.txt"},
    ],
)
def test_shared_tooling_or_unknown_changes_run_full_suite(paths: set[str] | None) -> None:
    chosen = plan.choose(paths)
    assert chosen.mode == "full"
    assert all(
        (
            chosen.tests,
            chosen.tool_tests,
            chosen.arm,
            chosen.proof,
            chosen.strength,
            chosen.package,
            chosen.audit,
        )
    )


def test_release_branches_and_non_pr_events_always_run_conservatively() -> None:
    release = plan.choose({"hardware/facility.toml"}, target="release/0.0")
    assert release.mode == "full"
    assert all((release.tests, release.proof, release.arm))

    pushed = plan.choose({"hardware/payload.toml"}, event="push")
    assert pushed.mode == "full"
    assert all((pushed.tests, pushed.arm, pushed.proof))
    assert not pushed.strength
    assert not pushed.deep

    scheduled = plan.choose(None, event="schedule")
    assert scheduled.mode == "full"
    assert scheduled.strength
    assert scheduled.deep


def test_cli_prints_github_output_and_reads_git_diff(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    identity = ("-c", "user.name=x", "-c", "user.email=x@example.org")
    scope.git(tmp_path, "init", "--quiet", "--initial-branch", "main")
    (tmp_path / "hardware").mkdir()
    (tmp_path / "hardware/payload.toml").write_text("[a]\n", encoding="utf-8")
    scope.git(tmp_path, "add", "-A")
    scope.git(tmp_path, *identity, "commit", "--quiet", "--message", "base")
    scope.git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    (tmp_path / "hardware/payload.toml").write_text("[a]\n[b]\n", encoding="utf-8")

    assert plan.main([str(tmp_path), "--github-output"]) == 0
    lines = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert lines["mode"] == "metadata"
    assert lines["tests"] == "false"
    assert lines["proof"] == "false"

    assert plan.main([str(tmp_path), "--event", "schedule"]) == 0
    assert "plan=full:" in capsys.readouterr().out
