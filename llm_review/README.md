# llm-review

Multi-LLM review convergence tool. Fans out a document review to multiple LLM CLIs in parallel, synthesizes feedback, and iterates until the reviewers converge.

## How it works

1. A prompt template is sent to multiple LLM reviewers (Claude, Codex, Copilot) in parallel
2. A synthesizer LLM merges the feedback into a revised document
3. Steps 1-2 repeat until convergence or the max round limit is reached
4. Outputs: revised document, diff, per-round review artifacts

## Installation

```bash
cd llm_review
pip install -e .
```

## Usage

```bash
llm-review \
  --file docs/architecture.md \
  --prompt-template review_prompt.md \
  --reviewers claude codex copilot \
  --synthesizer claude \
  --max-rounds 3
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--file` | (required) | Document to review |
| `--prompt-template` | (required) | Prompt template with `{file_path}`, `{file_content}`, `{context_files}` placeholders |
| `--synthesizer` | `claude` | LLM for synthesis |
| `--reviewers` | `claude codex copilot` | LLMs for reviewing |
| `--max-rounds` | `3` | Max review iterations |
| `--output-dir` | `./llm_reviews/<timestamp>/` | Output directory |
| `--context-files` | | Additional context files |
| `--timeout` | `1200` | Per-LLM timeout in seconds |
| `--config` | `llm_review.toml` | TOML config for models/args |

## Configuration

Create a `llm_review.toml` file:

```toml
[runners.claude]
model = "claude-opus-4-5-20251101"
extra_args = []

[runners.codex]
model = "gpt-5.2-codex"
extra_args = ["-c", 'model_reasoning_effort="xhigh"']

[runners.copilot]
model = "gemini-3-pro-preview"
extra_args = []
```

## Prerequisites

Requires the following CLI tools installed and authenticated via subscription:
- [Claude Code](https://github.com/anthropics/claude-code)
- [Codex](https://github.com/openai/codex)
- [GitHub Copilot CLI](https://github.com/github/copilot-cli)
