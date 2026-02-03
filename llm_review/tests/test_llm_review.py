"""Tests for llm_review — unit tests only, no actual LLM calls."""

from pathlib import Path
from unittest.mock import patch

import pytest

from llm_review.llm_review import (
    RUNNERS,
    ClaudeRunner,
    CodexRunner,
    CopilotRunner,
    LLMRunner,
    ReviewOrchestrator,
    _parse_convergence,
    load_config,
    make_runner,
)


# All runner construction needs CLI availability patched out
@pytest.fixture(autouse=True)
def _skip_cli_check():
    with patch.object(LLMRunner, "_check_available", return_value=True):
        yield


# ---------------------------------------------------------------------------
# Runner registry
# ---------------------------------------------------------------------------

def test_runners_registry():
    assert RUNNERS["claude"] is ClaudeRunner
    assert RUNNERS["codex"] is CodexRunner
    assert RUNNERS["copilot"] is CopilotRunner


def test_make_runner_defaults():
    runner = make_runner("claude", {})
    assert isinstance(runner, ClaudeRunner)
    assert runner.model is None
    assert runner.extra_args == []


def test_make_runner_with_config():
    config = {
        "runners": {
            "claude": {"model": "claude-opus-4-5-20251101", "extra_args": ["--verbose"]},
        }
    }
    runner = make_runner("claude", config)
    assert runner.model == "claude-opus-4-5-20251101"
    assert runner.extra_args == ["--verbose"]


def test_make_runner_unknown():
    with pytest.raises(KeyError):
        make_runner("unknown_llm", {})


# ---------------------------------------------------------------------------
# CLI availability check at init
# ---------------------------------------------------------------------------

def test_runner_init_raises_if_cli_missing():
    with patch.object(LLMRunner, "_check_available", return_value=False):
        with pytest.raises(RuntimeError, match="claude CLI not found"):
            ClaudeRunner()


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def test_load_config_none_no_default():
    with patch("llm_review.llm_review.Path.exists", return_value=False):
        assert load_config(None) == {}


def test_load_config_valid_toml(tmp_path):
    config_file = tmp_path / "test.toml"
    config_file.write_text(
        '[runners.claude]\nmodel = "test-model"\nextra_args = []\n'
    )
    result = load_config(config_file)
    assert result["runners"]["claude"]["model"] == "test-model"


def test_load_config_missing_file(tmp_path, capsys):
    missing = tmp_path / "nope.toml"
    result = load_config(missing)
    assert result == {}
    assert "not found" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Convergence parsing
# ---------------------------------------------------------------------------

def test_parse_convergence_yes():
    converged, text = _parse_convergence("Revised doc\nCONVERGED=yes")
    assert converged is True
    assert text == "Revised doc"


def test_parse_convergence_no():
    converged, text = _parse_convergence("Revised doc\nCONVERGED=no\n- issue 1")
    assert converged is False
    assert text == "Revised doc"


def test_parse_convergence_no_signal():
    converged, text = _parse_convergence("Just some text")
    assert converged is False
    assert text == "Just some text"


def test_parse_convergence_ignores_quoted_signal():
    """CONVERGED=yes in document body (not last 5 lines) should be ignored."""
    body = "The synthesizer said CONVERGED=yes in its output.\n" + "\n".join(
        f"Line {i}" for i in range(10)
    )
    converged, text = _parse_convergence(body)
    assert converged is False


def test_parse_convergence_finds_signal_in_last_5_lines():
    body = "Doc content\n\n\nCONVERGED=yes\n"
    converged, text = _parse_convergence(body)
    assert converged is True
    assert text == "Doc content"


# ---------------------------------------------------------------------------
# Deduplicate reviewer names
# ---------------------------------------------------------------------------

def test_deduplicate_names_no_dupes():
    reviewers = [ClaudeRunner(), CodexRunner()]
    labels = ReviewOrchestrator._deduplicate_names(reviewers)
    assert labels == ["claude", "codex"]


def test_deduplicate_names_with_dupes():
    reviewers = [ClaudeRunner(), ClaudeRunner(), CodexRunner()]
    labels = ReviewOrchestrator._deduplicate_names(reviewers)
    assert labels == ["claude_1", "claude_2", "codex"]


# ---------------------------------------------------------------------------
# ReviewOrchestrator init
# ---------------------------------------------------------------------------

def test_orchestrator_creates_output_dirs(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("hello world")
    output_dir = tmp_path / "output"

    orch = ReviewOrchestrator(
        file_path=doc,
        prompt_template="Review {file_path}: {file_content}{context_files}",
        synthesizer=ClaudeRunner(),
        reviewers=[ClaudeRunner(), CodexRunner()],
        output_dir=output_dir,
    )
    assert output_dir.exists()
    assert (output_dir / "reviews").exists()
    assert orch.original_content == "hello world"
    assert orch.current_content == "hello world"


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

def test_build_review_prompt(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("content here")

    orch = ReviewOrchestrator(
        file_path=doc,
        prompt_template="File: {file_path}\nContent: {file_content}\nContext: {context_files}",
        synthesizer=ClaudeRunner(),
        reviewers=[ClaudeRunner()],
        output_dir=tmp_path / "out",
    )
    prompt = orch._build_review_prompt()
    assert "content here" in prompt
    assert str(doc.resolve()) in prompt


def test_build_synthesis_prompt(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("original")

    orch = ReviewOrchestrator(
        file_path=doc,
        prompt_template="{file_path}{file_content}{context_files}",
        synthesizer=ClaudeRunner(),
        reviewers=[ClaudeRunner()],
        output_dir=tmp_path / "out",
    )
    prompt = orch._build_synthesis_prompt({"claude": "looks good", "codex": "needs work"})
    assert "looks good" in prompt
    assert "needs work" in prompt
    assert "CONVERGED=yes" in prompt


# ---------------------------------------------------------------------------
# Synthesize (integration with convergence parsing)
# ---------------------------------------------------------------------------

def test_synthesize_converged(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("original")

    orch = ReviewOrchestrator(
        file_path=doc,
        prompt_template="{file_path}{file_content}{context_files}",
        synthesizer=ClaudeRunner(),
        reviewers=[ClaudeRunner()],
        output_dir=tmp_path / "out",
    )

    fake_output = "Revised document text\nCONVERGED=yes"
    with patch.object(ClaudeRunner, "run", return_value=fake_output):
        converged = orch._synthesize({"claude": "feedback"}, round_num=1)
    assert converged is True
    assert orch.current_content == "Revised document text"


def test_synthesize_not_converged(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("original")

    orch = ReviewOrchestrator(
        file_path=doc,
        prompt_template="{file_path}{file_content}{context_files}",
        synthesizer=ClaudeRunner(),
        reviewers=[ClaudeRunner()],
        output_dir=tmp_path / "out",
    )

    fake_output = "Revised doc\nCONVERGED=no\n- issue 1\n- issue 2"
    with patch.object(ClaudeRunner, "run", return_value=fake_output):
        converged = orch._synthesize({"claude": "feedback"}, round_num=1)
    assert converged is False
    assert orch.current_content == "Revised doc"


# ---------------------------------------------------------------------------
# Orchestrator.run() exit codes
# ---------------------------------------------------------------------------

def test_run_returns_0_on_convergence(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("original")

    orch = ReviewOrchestrator(
        file_path=doc,
        prompt_template="{file_path}{file_content}{context_files}",
        synthesizer=ClaudeRunner(),
        reviewers=[ClaudeRunner()],
        output_dir=tmp_path / "out",
    )

    with patch.object(ClaudeRunner, "run", return_value="revised\nCONVERGED=yes"):
        code = orch.run()
    assert code == 0


def test_run_returns_2_on_max_rounds(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("original")

    orch = ReviewOrchestrator(
        file_path=doc,
        prompt_template="{file_path}{file_content}{context_files}",
        synthesizer=ClaudeRunner(),
        reviewers=[ClaudeRunner()],
        output_dir=tmp_path / "out",
        max_rounds=1,
    )

    with patch.object(ClaudeRunner, "run", return_value="revised\nCONVERGED=no"):
        code = orch.run()
    assert code == 2


# ---------------------------------------------------------------------------
# Retry logic
# ---------------------------------------------------------------------------

def test_fan_out_retries_on_failure(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("original")

    orch = ReviewOrchestrator(
        file_path=doc,
        prompt_template="{file_path}{file_content}{context_files}",
        synthesizer=ClaudeRunner(),
        reviewers=[ClaudeRunner()],
        output_dir=tmp_path / "out",
    )

    call_count = 0

    def flaky_run(prompt, output_path, timeout=1200):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("transient failure")
        output_path.write_text("review output")
        return "review output"

    with patch.object(ClaudeRunner, "run", side_effect=flaky_run), \
         patch("llm_review.llm_review.time.sleep"):  # don't actually wait
        reviews = orch._fan_out_reviews(1)

    assert call_count == 2
    assert "claude" in reviews
