from pathlib import Path

ROOT = Path(__file__).parents[2]
CMDS = ROOT / "supermodel" / "template" / ".claude" / "commands"


def test_docs_mention_kinds():
    init = (ROOT / "supermodel" / "user_commands" / "init-project.md").read_text()
    setup = (CMDS / "setup.md").read_text()
    assert "supermodel init" in init and "Intake interview" not in init
    assert "supermodel configure --kind" in setup and "one question at a time" not in setup.lower()
    assert "custom" in (ROOT / "SKILL.md").read_text().split("---")[1]
    assert "## Project kinds" in (ROOT / "docs" / "spec.md").read_text()


def test_no_interview_left():
    for p in [ROOT / "supermodel" / "user_commands" / "init-project.md", CMDS / "brief.md",
              ROOT / "supermodel" / "template" / "CLAUDE.md",
              ROOT / "supermodel" / "kinds" / "supervised" / "template" / "CLAUDE.md",
              ROOT / "supermodel" / "kinds" / "custom" / "template" / "CLAUDE.md"]:
        t = p.read_text().lower()
        assert "interview" not in t and "one question at a time" not in t, p
    spec = (ROOT / "docs" / "spec.md").read_text()
    assert "## First run: setup from context" in spec and "First run: project intake" not in spec


def test_setup_documents_custom_rules():
    setup = (CMDS / "setup.md").read_text()
    for s in ["SUPERMODEL_TODO", "# suggested:", "--brief", "--answers", "eval/cases/holdout", "detail", "supermodel profile"]:
        assert s in setup, s
