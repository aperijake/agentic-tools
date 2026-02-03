"""Tests for llm_review — unit tests only, no actual LLM calls."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from llm_review.llm_review import (
    RUNNERS,
    ClaudeRunner,
    CodexRunner,
    CopilotRunner,
    ReviewOrchestrator,
    load_config,
    make_runner,
)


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
# Config loading
# ---------------------------------------------------------------------------

def test_load_config_none_no_default():
    """When no config path given and no default file exists, returns empty dict."""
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
# Convergence parsing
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


def test_synthesize_no_signal(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("original")

    orch = ReviewOrchestrator(
        file_path=doc,
        prompt_template="{file_path}{file_content}{context_files}",
        synthesizer=ClaudeRunner(),
        reviewers=[ClaudeRunner()],
        output_dir=tmp_path / "out",
    )

    fake_output = "Just some text with no convergence signal"
    with patch.object(ClaudeRunner, "run", return_value=fake_output):
        converged = orch._synthesize({"claude": "feedback"}, round_num=1)
    assert converged is False
