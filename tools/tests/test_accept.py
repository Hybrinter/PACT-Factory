"""An acceptance must cover exactly what the owner saw, and nothing that an agent can fake."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from codecheck import accept
from codecheck.guard import DECISION, GUARDS

OWNER, AGENT = "Hybrinter", "Quoraxial"
CHECK = "tools/check.py"
PLAN = "docs/decisions/safety.toml"
FILES = {
    "pyproject.toml": f'[tool.codecheck]\napprovers = ["{OWNER}"]\nforbid_added = ["#.*noqa"]\n',
    CHECK: "LIMIT = 1\n",
    PLAN: "[SAF-001]\na = 1\n",
    "docs/other.md": "text\n",
}


class PullRequest:
    """A pull request in a real git repository, with a stand-in for GitHub."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.labels: set[str] = set()
        self.statuses: dict[str, list[dict[str, Any]]] = {}
        self.comments: list[dict[str, Any]] = []
        self.fail_on = ""
        self.number, self.target = 7, "main"
        self.git("init", "--quiet", "--initial-branch", "main")
        for name, text in FILES.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        self.head = self.commit()
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("switch", "--quiet", "--create", "work")

    def git(self, *arguments: str) -> str:
        identity = ("-c", "user.name=x", "-c", "user.email=x@example.org")
        command = ["git", *identity, *arguments]
        return subprocess.check_output(command, cwd=self.root, text=True).strip()

    def commit(self) -> str:
        self.git("add", "-A")
        self.git("commit", "--quiet", "--allow-empty", "--message", "x")
        return self.git("rev-parse", "HEAD")

    def api(self, path: str, method: str = "GET", **fields: str) -> str:
        """Answer like GitHub does."""
        if self.fail_on and self.fail_on in f"{method} {path}":
            raise subprocess.CalledProcessError(1, "gh", stderr="no")
        route, _, query = path.partition("?")
        parts = route.split("/")
        params = dict(part.split("=", 1) for part in query.split("&") if "=" in part)
        page = int(params.get("page", "1"))
        size = int(params.get("per_page", str(accept.PAGE_SIZE)))
        start, end = (page - 1) * size, page * size
        if method == "POST" and parts[0] == "statuses":
            self.write(parts[1], accept.AUTHOR, **fields)
        elif method == "POST" and parts[-1] == "comments":
            comment = {
                "id": len(self.comments) + 1,
                "user": {"login": accept.AUTHOR},
                "body": fields["body"],
            }
            self.comments.append(comment)
            return json.dumps(comment)
        elif method == "PATCH" and parts[:2] == ["issues", "comments"]:
            comment_id = int(parts[2])
            for comment in self.comments:
                if comment["id"] == comment_id:
                    comment["body"] = fields["body"]
                    return json.dumps(comment)
            raise AssertionError(f"missing comment {comment_id}")
        elif method == "DELETE":
            self.labels.remove(parts[-1])
        elif parts[0] == "commits":
            return json.dumps(self.statuses.get(parts[1], [])[start:end])
        elif parts[-1] == "comments":
            return json.dumps(self.comments[start:end])
        ordered = [{"name": label} for label in sorted(self.labels)]
        return json.dumps(ordered[start:end])

    def write(self, commit: str, author: str, **fields: str) -> None:
        assert len(fields["description"]) <= accept.LONGEST
        status = {**fields, "creator": {"login": author}}
        self.statuses.setdefault(commit, []).insert(0, status)

    def happen(self, action: str, sender: str = AGENT, attempt: str = "1", **more: object) -> int:
        """Run the workflow for an event."""
        about = {"head": {"sha": self.head}, "base": {"ref": self.target}}
        event = {"action": action, "number": self.number, "pull_request": about, **more}
        path = self.root / ".git/event.json"
        path.write_text(json.dumps({**event, "sender": {"login": sender}}), encoding="utf-8")
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("GITHUB_EVENT_PATH", str(path))
            patch.setenv("GITHUB_RUN_ATTEMPT", attempt)
            return accept.main()

    def push(self, **texts: str | None) -> None:
        """Write files, named by the constants above, and push them."""
        for name, text in texts.items():
            path = self.root / {"check": CHECK, "plan": PLAN, "other": "docs/other.md"}[name]
            path.write_text(text or "", encoding="utf-8")
        before, self.head = self.head, self.commit()
        self.happen("synchronize", before=before)

    def label(self, name: str, sender: str = OWNER, attempt: str = "1") -> None:
        self.labels.add(name)
        self.happen("labeled", sender, attempt, label={"name": name})

    def unlabel(self, name: str, sender: str = OWNER) -> None:
        self.labels.discard(name)
        self.happen("unlabeled", sender, label={"name": name})

    def says(self) -> dict[str, str]:
        """Read the newest status of each name, as GitHub shows them."""
        newest = reversed(self.statuses.get(self.head, []))
        return {
            status["context"]: f"{status['state']}: {status['description']}" for status in newest
        }


@pytest.fixture
def pull(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PullRequest:
    made = PullRequest(tmp_path)
    monkeypatch.chdir(tmp_path)
    for name in ("GITHUB_REPOSITORY", "GITHUB_SERVER_URL", "GITHUB_RUN_ID"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setattr(accept, "api", made.api)
    return made


NEW_PLAN = "[SAF-001]\na = 2\n"


@pytest.fixture
def accepted(pull: PullRequest) -> PullRequest:
    """Change a decision and a check, of which the owner accepts the decision."""
    pull.push(check="LIMIT = 2\n", plan=NEW_PLAN)
    pull.label(DECISION.label)
    return pull


def test_the_owner_accepts_a_decision_and_sends_back_a_check(pull: PullRequest) -> None:
    pull.push(check="LIMIT = 2\n", plan=NEW_PLAN)
    assert pull.says() == {
        "checker-guard": "pending: Checks changed: check.py. "
        "Undo, or the owner adds checker-change",
        "decision-guard": "pending: Decisions changed: SAF-001. "
        "Undo, or the owner adds decision-change",
        "guard": "pending: Waiting for: checker-change, decision-change",
    }
    pull.label(DECISION.label)
    assert pull.says()["decision-guard"] == "success: Accepted: SAF-001"
    assert pull.says()["guard"] == "pending: Waiting for: checker-change"
    pull.push(check=FILES[CHECK])
    assert pull.says() == {
        "decision-guard": "success: Accepted: SAF-001",
        "guard": "success: Accepted: decision-guard",
    }
    assert pull.labels == {DECISION.label}


def test_ordinary_work_shows_only_the_sum(pull: PullRequest) -> None:
    pull.push(other="new\n")
    assert pull.says() == {"guard": "success: Nothing protected changed"}


def test_a_change_after_the_acceptance_needs_a_new_one(accepted: PullRequest) -> None:
    accepted.push(plan="[SAF-001]\na = 3\n")
    said = "pending: Changed since it was accepted: SAF-001. The owner adds decision-change again"
    assert accepted.says()["decision-guard"] == said
    assert accepted.labels == set()
    accepted.push(plan=NEW_PLAN)
    assert accepted.says()["decision-guard"].startswith("pending")
    accepted.label(DECISION.label)
    assert accepted.says()["decision-guard"].startswith("success")


def test_undoing_an_accepted_change_takes_its_label_off(accepted: PullRequest) -> None:
    accepted.push(check=FILES[CHECK], plan=FILES[PLAN])
    assert accepted.says()["guard"] == "success: Nothing protected changed"
    assert accepted.labels == set()


def test_an_acceptance_survives_a_rebase_unless_main_changed_the_same_file(
    accepted: PullRequest,
) -> None:
    for path, text, state in (("docs/new.md", "x\n", "success"), (PLAN, "# x\n", "pending")):
        before = accepted.head
        accepted.git("switch", "--quiet", "--detach", "origin/main")
        kept = (accepted.root / path).read_text("utf-8") if (accepted.root / path).exists() else ""
        (accepted.root / path).write_text(text + kept, encoding="utf-8")
        accepted.git("update-ref", "refs/remotes/origin/main", accepted.commit())
        (accepted.root / CHECK).write_text("LIMIT = 2\n", encoding="utf-8")
        (accepted.root / PLAN).write_text(NEW_PLAN, encoding="utf-8")
        accepted.head = accepted.commit()
        accepted.happen("synchronize", before=before)
        assert accepted.says()["decision-guard"].startswith(state)


def test_removing_the_label_withdraws_the_acceptance(accepted: PullRequest) -> None:
    accepted.unlabel(DECISION.label, AGENT)
    assert accepted.says()["decision-guard"].startswith("pending")
    accepted.label(DECISION.label, AGENT)
    assert accepted.says()["decision-guard"].startswith("pending")
    assert accepted.labels == set()


@pytest.mark.parametrize(("sender", "state"), [(OWNER, "success"), (AGENT, "pending")])
def test_a_label_that_is_put_back_at_once_is_judged_by_who_did_it(
    accepted: PullRequest, sender: str, state: str
) -> None:
    accepted.happen("unlabeled", OWNER, label={"name": DECISION.label})
    assert accepted.says()["decision-guard"].startswith("pending")
    assert accepted.labels == {DECISION.label}
    accepted.label(DECISION.label, sender)
    assert accepted.says()["decision-guard"].startswith(state)
    assert accepted.labels == ({DECISION.label} if sender == OWNER else set())


def test_a_removal_whose_run_was_lost_counts_at_the_next_push(accepted: PullRequest) -> None:
    accepted.labels.clear()
    accepted.push(other="new\n")
    assert accepted.says()["decision-guard"].startswith("pending")


@pytest.mark.parametrize(
    ("label", "sender", "attempt"),
    [
        (DECISION.label, AGENT, "1"),
        (DECISION.label, OWNER, "2"),
        ("checker-change", OWNER, "1"),
        ("bug", OWNER, "1"),
    ],
)
def test_nothing_else_counts_as_an_acceptance(
    pull: PullRequest, label: str, sender: str, attempt: str
) -> None:
    pull.push(plan=NEW_PLAN)
    pull.label(label, sender, attempt)
    assert pull.says()["decision-guard"].startswith("pending")
    assert pull.says()["guard"] == "pending: Waiting for: decision-change"


def test_a_status_by_an_agent_is_ignored(accepted: PullRequest) -> None:
    real = next(s for s in accepted.statuses[accepted.head] if s["context"] == DECISION.name)
    accepted.unlabel(DECISION.label)
    fields = {key: real[key] for key in ("context", "state", "description", "target_url")}
    accepted.write(accepted.head, AGENT, **fields)
    accepted.labels.add(DECISION.label)
    accepted.push(other="new\n")
    assert accepted.says()["decision-guard"].startswith("pending")


def test_an_agent_cannot_make_itself_an_approver(pull: PullRequest) -> None:
    settings = pull.root / "pyproject.toml"
    settings.write_text(
        f'[tool.codecheck]\napprovers = ["{OWNER}", "{AGENT}"]\nforbid_added = ["#.*noqa"]\n',
        encoding="utf-8",
    )
    pull.push()
    pull.label("checker-change", AGENT)
    assert pull.says()["guard"] == "pending: Waiting for: checker-change"


def test_a_label_in_advance_accepts_nothing(pull: PullRequest) -> None:
    pull.push(other="new\n")
    pull.label(DECISION.label)
    assert pull.labels == set()
    pull.push(plan=NEW_PLAN)
    assert pull.says()["decision-guard"].startswith("pending")


def test_a_label_whose_run_was_lost_has_to_be_added_again(pull: PullRequest) -> None:
    pull.push(plan=NEW_PLAN)
    pull.labels.add(DECISION.label)
    pull.push(other="new\n")
    assert "The owner removes decision-change and adds it again" in pull.says()["decision-guard"]
    assert pull.labels == {DECISION.label}


def test_other_events_change_nothing(accepted: PullRequest) -> None:
    before = accepted.says()
    accepted.happen("reopened")
    accepted.label("bug")
    accepted.label(DECISION.label, OWNER, attempt="2")
    assert accepted.says() == before


def test_a_failed_comparison_blocks(accepted: PullRequest) -> None:
    accepted.fail_on = "GET commits"
    assert accepted.happen("reopened") == 2
    assert accepted.says()["guard"].startswith("error")


def test_a_label_that_cannot_be_removed_still_counts_for_nothing(accepted: PullRequest) -> None:
    accepted.fail_on = "DELETE"
    accepted.push(plan="[SAF-001]\na = 3\n")
    accepted.push(other="new\n")
    assert accepted.labels == {DECISION.label}
    assert accepted.says()["decision-guard"].startswith("pending")


def test_an_acceptance_counts_only_for_its_own_pull_request(accepted: PullRequest) -> None:
    accepted.number = 8
    accepted.label(DECISION.label, AGENT)
    assert accepted.says()["decision-guard"].startswith("pending")


def test_a_release_branch_has_statuses_of_its_own(accepted: PullRequest) -> None:
    accepted.git("update-ref", "refs/remotes/origin/release/1.0", accepted.head)
    before = accepted.says()
    accepted.target = "release/1.0"
    accepted.happen("opened")
    own = "guard (release/1.0)"
    assert accepted.says() == before | {own: "success: Nothing protected changed"}
    accepted.push(plan="[SAF-001]\na = 3\n")
    accepted.label(DECISION.label)
    assert accepted.says() == {
        "decision-guard (release/1.0)": "success: Accepted: SAF-001",
        own: "success: Accepted: decision-guard",
    }
    accepted.fail_on = "GET commits"
    assert accepted.happen("reopened") == 2
    assert accepted.says()[own].startswith("error")
    assert "guard" not in accepted.says()


def test_no_label_helps_a_card_that_is_not_ready(
    accepted: PullRequest, capsys: pytest.CaptureFixture[str]
) -> None:
    (accepted.root / "config/cards").mkdir(parents=True)
    (accepted.root / "config/cards/flight-00000000.json").write_text("{}", encoding="utf-8")
    accepted.push(check=FILES[CHECK])
    accepted.label("flight-card-change")
    says = accepted.says()
    assert says["flight-card-guard"] == "success: Accepted: flight-00000000.json"
    assert says["guard"].startswith("failure: No label accepts this: config/cards/ exists only")
    assert "## No label accepts this\n```\nconfig/cards/ exists only" in capsys.readouterr().out


def test_a_long_list_is_cut_to_what_fits() -> None:
    names = [f"SAF-{number:03}" for number in range(40)]
    text = accept.fit("Changed: ", names, ". Undo")
    assert text.startswith("Changed: SAF-000, SAF-001")
    assert text.endswith(" more. Undo")
    assert accept.LONGEST - 10 < len(text) <= accept.LONGEST
    assert accept.fit("x" * 200, names, "") == "x" * accept.LONGEST


def test_statuses_and_labels_are_read_across_pages(
    accepted: PullRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    for index in range(110):
        accepted.write(
            accepted.head, AGENT, context=f"other-{index}", state="success", description="ok"
        )
        accepted.labels.add(f"tag-{index:03}")
    accepted.push(other="after-many-pages\n")
    assert accepted.says()["decision-guard"] == "success: Accepted: SAF-001"
    monkeypatch.setattr(accept, "MAX_PAGES", 1)
    assert accepted.happen("reopened") == 2
    assert accepted.says()["guard"].startswith("error")


def test_missing_approvers_in_pyproject_fails_closed(pull: PullRequest) -> None:
    pull.git("switch", "--quiet", "--detach", "origin/main")
    (pull.root / "pyproject.toml").write_text(
        '[tool.codecheck]\nforbid_added = ["#.*noqa"]\n', encoding="utf-8"
    )
    pull.git("update-ref", "refs/remotes/origin/main", pull.commit())
    pull.git("switch", "--quiet", "work")
    assert pull.happen("reopened") == 2
    assert pull.says()["guard"].startswith("error")


def test_every_guard_has_a_name_and_label_of_its_own() -> None:
    assert len({guard.name for guard in GUARDS}) == len({guard.label for guard in GUARDS}) == 10


def test_decision_acceptance_survives_unrelated_decision_merged_from_main(
    pull: PullRequest,
) -> None:
    base_plan = (
        "# Header\n\n"
        '[SAF-001]\ntitle = "First"\ndate = 2026-12-26\n'
        '[SAF-002]\ntitle = "Second"\ndate = 2026-12-27\n'
    )
    pull.git("switch", "--quiet", "main")
    (pull.root / PLAN).write_text(base_plan, encoding="utf-8")
    pull.git("update-ref", "refs/remotes/origin/main", pull.commit())
    pull.git("switch", "--quiet", "work")
    pull.git("merge", "--quiet", "origin/main")
    pr_plan = base_plan.replace('title = "First"', 'title = "First edited"')
    pull.push(plan=pr_plan)
    pull.label(DECISION.label)
    assert pull.says()["decision-guard"] == "success: Accepted: SAF-001"

    # main adds an unrelated decision SAF-003 and edits SAF-002; merging keeps SAF-001 accepted.
    before = pull.head
    pull.git("switch", "--quiet", "--detach", "origin/main")
    main_plan = (
        base_plan.replace('title = "Second"', 'title = "Second on main"')
        + '\n[SAF-003]\ntitle = "Third"\ndate = 2026-12-28\n'
    )
    (pull.root / PLAN).write_text(main_plan, encoding="utf-8")
    pull.git("update-ref", "refs/remotes/origin/main", pull.commit())
    pull.git("switch", "--quiet", "work")
    pull.git("merge", "--quiet", "--no-commit", "--no-ff", "-s", "ours", "origin/main")
    merged_plan = main_plan.replace('title = "First"', 'title = "First edited"')
    (pull.root / PLAN).write_text(merged_plan, encoding="utf-8")
    pull.head = pull.commit()
    pull.happen("synchronize", before=before)
    assert pull.says()["decision-guard"] == "success: Accepted: SAF-001"
    assert pull.labels == {DECISION.label}

    # Changing SAF-001 itself on main and merging re-asks the owner (and updates card status).
    before = pull.head
    pull.git("switch", "--quiet", "--detach", "origin/main")
    (pull.root / PLAN).write_text(
        main_plan.replace('title = "First"', 'title = "First on main"'), encoding="utf-8"
    )
    pull.git("update-ref", "refs/remotes/origin/main", pull.commit())
    pull.git("switch", "--quiet", "work")
    pull.git("merge", "--quiet", "--no-commit", "--no-ff", "-s", "ours", "origin/main")
    (pull.root / PLAN).write_text(merged_plan, encoding="utf-8")
    pull.head = pull.commit()
    pull.happen("synchronize", before=before)
    assert pull.says()["decision-guard"].startswith("pending: Changed since it was accepted:")
    assert pull.labels == set()
    assert "| `decision-guard` | Re-label needed | `decision-change` |" in pull.comments[0]["body"]


def test_decision_entry_fingerprint_falls_back_on_comment_multiline_and_mode_changes(
    pull: PullRequest,
) -> None:
    multiline = '[SAF-001]\ntext = """\n[FAKE]\nx = 1\n"""\n'
    assert accept.toml_sections(multiline) is None
    assert accept.toml_sections("[SAF-001]\na = 1\n[SAF-001]\na = 2\n") is None
    assert accept.toml_sections("top = 1\n[SAF-001]\na = 1\n") is None
    assert accept.toml_sections("[SAF-001") is None

    # Adding a comment inside a decision after acceptance invalidates the entry fingerprint.
    pull.push(plan=NEW_PLAN)
    pull.label(DECISION.label)
    assert pull.says()["decision-guard"].startswith("success")
    pull.push(plan=NEW_PLAN + "# sneaky comment\n")
    assert pull.says()["decision-guard"].startswith("pending: Changed since it was accepted:")

    # Re-accept, then change file mode to executable (100755) -> must invalidate.
    pull.label(DECISION.label)
    assert pull.says()["decision-guard"].startswith("success")
    before = pull.head
    (pull.root / PLAN).chmod(0o755)
    pull.head = pull.commit()
    pull.happen("synchronize", before=before)
    assert pull.says()["decision-guard"].startswith("pending: Changed since it was accepted:")


def test_sticky_card_updates_in_place_and_stays_quiet_on_clean_prs(pull: PullRequest) -> None:
    pull.push(other="clean edit\n")
    assert pull.comments == []

    # Guarded edit creates one sticky card.
    pull.push(check="LIMIT = 2\n", plan=NEW_PLAN)
    assert len(pull.comments) == 1
    body = pull.comments[0]["body"]
    assert accept.CARD_MARKER in body
    assert "| `checker-guard` | Waiting | `checker-change` |" in body
    assert "| `decision-guard` | Waiting | `decision-change` |" in body
    assert "Display only -- commit statuses are authoritative." in body

    # Labeling updates the SAME comment in place (still 1 comment).
    pull.label(DECISION.label)
    assert len(pull.comments) == 1
    assert "| `decision-guard` | Accepted | `decision-change` |" in pull.comments[0]["body"]

    # Reverting all guarded changes updates the existing card to clean.
    pull.push(check=FILES[CHECK], plan=FILES[PLAN])
    assert len(pull.comments) == 1
    assert "Nothing protected changed" in pull.comments[0]["body"]


def test_sticky_card_ignores_agent_spoofed_comment_escapes_and_truncates(
    pull: PullRequest,
) -> None:
    pull.comments.append(
        {
            "id": 99,
            "user": {"login": AGENT},
            "body": f"{accept.CARD_MARKER}\nfake accepted card",
        }
    )
    pull.push(plan=NEW_PLAN)
    assert len(pull.comments) == 2
    assert pull.comments[0]["body"].endswith("fake accepted card")
    assert pull.comments[1]["user"]["login"] == accept.AUTHOR

    # Escaping neutralizes @mentions, table pipes, HTML tags, and 4+ tilde fence breakouts.
    event = accept.Event("opened", 7, "main", "a" * 40, "a" * 40, "", AGENT, first_run=True)
    hostile_detail = "line with @Hybrinter\n~~~~\n~~~~~~~~\n</details>\n" + ("x" * 25_000)
    verdict = accept.Verdict(
        DECISION,
        passed=False,
        text="Decisions changed: @everyone | <b>bad</b>",
        names=("@everyone | <b>bad</b>",),
        detail=hostile_detail,
    )
    rendered = accept.render_card(event, [verdict], ["bad @team | <script>"], "https://example/run")
    assert len(rendered) <= accept.MAX_CARD
    assert "@Hybrinter" not in rendered
    assert "@everyone" not in rendered
    assert "@team" not in rendered
    assert "<b>bad</b>" not in rendered
    assert "<script>" not in rendered
    assert rendered.count("~~~~") == 2
    assert rendered.endswith("Display only -- commit statuses are authoritative.\n")
    assert "... (truncated; see the workflow run for the full output)" in rendered
    many = tuple(f"SAF-{index:03}" for index in range(12))
    assert "(+4 more)" in accept.format_items(many)
    huge_refusal = accept.render_card(event, [], ["r" * 25_000], "https://example/run")
    assert len(huge_refusal) <= accept.MAX_CARD


def test_sticky_card_api_failure_never_blocks_statuses(pull: PullRequest) -> None:
    pull.fail_on = "POST issues"
    pull.push(plan=NEW_PLAN)
    assert pull.says()["decision-guard"].startswith("pending")
    assert pull.says()["guard"] == "pending: Waiting for: decision-change"
    assert pull.comments == []
