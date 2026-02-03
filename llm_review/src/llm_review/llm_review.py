#!/usr/bin/env python3
"""Multi-LLM review convergence tool.

Fans out a review prompt to multiple LLM CLIs in parallel, synthesizes
feedback into a revised document, and repeats until convergence.

Uses existing CLI subscriptions (Claude Code, Codex, Copilot) — no API tokens.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Verbosity
# ---------------------------------------------------------------------------

_VERBOSITY = 0  # -1 = quiet, 0 = normal, 1 = verbose


def _log(msg: str, level: int = 0) -> None:
    """Print msg if current verbosity >= level. level: -1=always, 0=normal, 1=verbose."""
    if _VERBOSITY >= level:
        print(msg)


def _log_err(msg: str) -> None:
    print(msg, file=sys.stderr)


# ---------------------------------------------------------------------------
# LLM CLI runners
# ---------------------------------------------------------------------------

class LLMRunner:
    """Base class for shelling out to an LLM CLI."""

    name: str = "base"
    cli_cmd: str = ""

    def __init__(self, model: str | None = None, extra_args: list[str] | None = None):
        self.model = model
        self.extra_args = extra_args or []
        if self.cli_cmd and not self._check_available(self.cli_cmd):
            raise RuntimeError(f"{self.cli_cmd} CLI not found on PATH")

    def run(self, prompt: str, output_path: Path, timeout: int = 1200) -> str:
        raise NotImplementedError

    @staticmethod
    def _check_available(cmd: str) -> bool:
        return shutil.which(cmd) is not None


class ClaudeRunner(LLMRunner):
    name = "claude"
    cli_cmd = "claude"

    def run(self, prompt: str, output_path: Path, timeout: int = 1200) -> str:
        cmd = [
            "claude", "-p", "--output-format", "text",
            "--allowedTools", "Read", "Glob", "Grep",
        ]
        if self.model:
            cmd += ["--model", self.model]
        cmd += self.extra_args
        # Strip ANTHROPIC_API_KEY so claude -p uses Max subscription auth
        # instead of falling back to API billing. See:
        # https://github.com/anthropics/claude-code/issues/3040
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        result = subprocess.run(
            cmd, input=prompt, capture_output=True, text=True, timeout=timeout,
            env=env,
        )
        if result.returncode != 0:
            raise RuntimeError(f"claude failed: {result.stderr[:500]}")
        output_path.write_text(result.stdout)
        return result.stdout


class CodexRunner(LLMRunner):
    name = "codex"
    cli_cmd = "codex"

    def run(self, prompt: str, output_path: Path, timeout: int = 1200) -> str:
        cmd = [
            "codex", "exec", "-", "-o", str(output_path),
            "--sandbox", "read-only",
        ]
        if self.model:
            cmd += ["-m", self.model]
        cmd += self.extra_args
        result = subprocess.run(
            cmd, input=prompt, capture_output=True, text=True, timeout=timeout,
        )
        if result.returncode != 0:
            raise RuntimeError(f"codex failed: {result.stderr[:500]}")
        if output_path.exists():
            return output_path.read_text()
        return result.stdout


class CopilotRunner(LLMRunner):
    name = "copilot"
    cli_cmd = "copilot"

    def run(self, prompt: str, output_path: Path, timeout: int = 1200) -> str:
        # Copilot's -p takes the prompt as a string argument (no stdin support).
        # For long prompts, write to a temp file and tell copilot to read it.
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, prefix="copilot_prompt_",
        ) as tmp:
            tmp.write(prompt)
            prompt_file = tmp.name
        try:
            short_prompt = (
                f"Read the file at {prompt_file} and follow the instructions inside it exactly. "
                f"Output your entire response as text. Do NOT create or write any files."
            )
            cmd = [
                "copilot", "-p", short_prompt,
                "--allow-all-tools",
            ]
            if self.model:
                cmd += ["--model", self.model]
            cmd += self.extra_args
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout,
            )
        finally:
            Path(prompt_file).unlink(missing_ok=True)
        if result.returncode != 0:
            raise RuntimeError(f"copilot failed: {result.stderr[:500]}")
        output_path.write_text(result.stdout)
        return result.stdout


RUNNERS: dict[str, type[LLMRunner]] = {
    "claude": ClaudeRunner,
    "codex": CodexRunner,
    "copilot": CopilotRunner,
}


def load_config(config_path: Path | None) -> dict:
    """Load TOML config file. Returns empty dict if no config."""
    if config_path is None:
        default = Path("llm_review.toml")
        if default.exists():
            config_path = default
        else:
            return {}
    if not config_path.exists():
        _log_err(f"Warning: config file {config_path} not found, using defaults")
        return {}
    if tomllib is None:
        _log_err("Warning: tomllib/tomli not available, cannot parse config (Python 3.11+ or `pip install tomli`)")
        return {}
    with open(config_path, "rb") as f:
        return tomllib.load(f)


def make_runner(name: str, config: dict) -> LLMRunner:
    """Create an LLMRunner from config, falling back to defaults."""
    runner_cls = RUNNERS[name]
    runner_config = config.get("runners", {}).get(name, {})
    model = runner_config.get("model")
    extra_args = runner_config.get("extra_args", [])
    return runner_cls(model=model, extra_args=extra_args)


_CONVERGENCE_RE = re.compile(r'^CONVERGED=(yes|no)\s*$', re.MULTILINE)


def _parse_convergence(output: str) -> tuple[bool, str]:
    """Parse convergence signal from synthesizer output.

    Looks for CONVERGED=yes/no in the last 5 lines only, to avoid
    false positives from quoted text in the document body.

    Returns (converged: bool, document_text: str).
    """
    lines = output.rstrip().split('\n')
    tail = '\n'.join(lines[-5:])
    match = _CONVERGENCE_RE.search(tail)
    if match:
        converged = match.group(1) == "yes"
        signal = f"CONVERGED={match.group(1)}"
        doc_text = output.split(signal)[0].rstrip()
        return converged, doc_text
    return False, output.rstrip()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class ReviewOrchestrator:
    def __init__(
        self,
        file_path: Path,
        prompt_template: str,
        synthesizer: LLMRunner,
        reviewers: list[LLMRunner],
        output_dir: Path,
        max_rounds: int = 3,
        context_files: list[Path] | None = None,
        timeout: int = 1200,
    ):
        self.file_path = file_path
        self.prompt_template = prompt_template
        self.synthesizer = synthesizer
        self.reviewers = reviewers
        self.output_dir = output_dir
        self.max_rounds = max_rounds
        self.context_files = context_files or []
        self.timeout = timeout

        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "reviews").mkdir(exist_ok=True)

        # Keep original for diffing
        self.original_content = file_path.read_text()
        self.current_content = self.original_content

    @staticmethod
    def _deduplicate_names(reviewers: list[LLMRunner]) -> list[str]:
        """Assign unique labels to reviewers, suffixing duplicates."""
        counts: dict[str, int] = {}
        labels: list[str] = []
        for r in reviewers:
            counts[r.name] = counts.get(r.name, 0) + 1
        seen: dict[str, int] = {}
        for r in reviewers:
            if counts[r.name] > 1:
                seen[r.name] = seen.get(r.name, 0) + 1
                labels.append(f"{r.name}_{seen[r.name]}")
            else:
                labels.append(r.name)
        return labels

    def _build_review_prompt(self) -> str:
        context_block = "\n\nYou have access to read files in the repository. Explore as needed."
        if self.context_files:
            paths = [str(cf.resolve()) for cf in self.context_files]
            context_block += (
                " Relevant paths to start with:\n"
                + "\n".join(f"- {p}" for p in paths)
            )

        return self.prompt_template.format(
            file_path=str(self.file_path.resolve()),
            file_content=self.current_content,
            context_files=context_block,
        )

    def _build_synthesis_prompt(self, reviews: dict[str, str]) -> str:
        review_block = ""
        for name, content in reviews.items():
            review_block += f"\n\n--- Review from {name} ---\n{content}\n"

        return (
            f"You are synthesizing reviewer feedback on a document.\n\n"
            f"## Current document ({self.file_path})\n\n"
            f"{self.current_content}\n\n"
            f"## Reviewer feedback\n{review_block}\n\n"
            f"## Instructions\n"
            f"1. Incorporate all valid feedback into a revised version of the document.\n"
            f"2. Output the COMPLETE revised document text. You MUST include the entire document, "
            f"not a summary of changes. Do not ask for permission. Do not add commentary before "
            f"or after the document. Do not wrap in markdown fences.\n"
            f"3. After the complete document, on a new line, write exactly one of:\n"
            f"   CONVERGED=yes\n"
            f"   CONVERGED=no\n"
            f"4. If CONVERGED=no, list the remaining open issues on subsequent lines.\n"
        )

    def _fan_out_reviews(self, round_num: int) -> dict[str, str]:
        prompt = self._build_review_prompt()
        _log(f"  Review prompt length: {len(prompt)} chars", level=1)
        _log(f"  --- Review prompt ---\n{prompt}\n  --- End prompt ---", level=1)
        reviews: dict[str, str] = {}
        labels = self._deduplicate_names(self.reviewers)

        def run_one(reviewer: LLMRunner, label: str) -> tuple[str, str]:
            out_path = self.output_dir / "reviews" / f"round{round_num}_{label}.md"
            _log(f"  [{label}] reviewing...")
            last_err: Exception | None = None
            for attempt in range(2):
                try:
                    output = reviewer.run(prompt, out_path, timeout=self.timeout)
                    _log(f"  [{label}] done ({len(output)} chars)")
                    return label, output
                except Exception as e:
                    last_err = e
                    if attempt == 0:
                        _log_err(f"  [{label}] failed ({e}), retrying in 5s...")
                        time.sleep(5)
            raise last_err  # type: ignore[misc]

        with ThreadPoolExecutor(max_workers=len(self.reviewers)) as pool:
            futures = {pool.submit(run_one, r, l): l for r, l in zip(self.reviewers, labels)}
            for future in as_completed(futures):
                try:
                    name, output = future.result()
                    reviews[name] = output
                except Exception as e:
                    label = futures[future]
                    _log_err(f"  [{label}] FAILED after retry: {e}")

        return reviews

    def _synthesize(self, reviews: dict[str, str], round_num: int) -> bool:
        prompt = self._build_synthesis_prompt(reviews)
        _log(f"  Synthesis prompt length: {len(prompt)} chars", level=1)
        _log(f"  --- Synthesis prompt ---\n{prompt}\n  --- End prompt ---", level=1)
        out_path = self.output_dir / "reviews" / f"round{round_num}_synthesis.md"

        _log(f"  [synthesizer:{self.synthesizer.name}] synthesizing...")
        output = self.synthesizer.run(prompt, out_path, timeout=self.timeout)

        converged, doc_text = _parse_convergence(output)
        self.current_content = doc_text

        # Save current revision
        revision_path = self.output_dir / f"revision_round{round_num}.md"
        revision_path.write_text(doc_text)

        return converged

    def run(self) -> int:
        """Run the review loop. Returns exit code: 0=converged, 1=error, 2=not converged."""
        _log(f"Starting multi-LLM review of {self.file_path}")
        _log(f"Synthesizer: {self.synthesizer.name}")
        _log(f"Reviewers: {', '.join(r.name for r in self.reviewers)}")
        _log(f"Max rounds: {self.max_rounds}")
        _log("")

        for round_num in range(1, self.max_rounds + 1):
            _log(f"=== Round {round_num}/{self.max_rounds} ===")

            reviews = self._fan_out_reviews(round_num)
            if not reviews:
                _log_err("No reviews collected — aborting.")
                return 1

            converged = self._synthesize(reviews, round_num)

            if converged:
                _log(f"\nConverged after {round_num} round(s).")
                self._write_outputs(round_num)
                return 0
            elif round_num == self.max_rounds:
                _log(f"\nMax rounds reached without full convergence.")
            else:
                _log(f"  Not yet converged — continuing to round {round_num + 1}.\n")

        self._write_outputs(self.max_rounds)
        return 2

    def _write_outputs(self, final_round: int) -> None:
        # Write final document
        final_path = self.output_dir / "final.md"
        final_path.write_text(self.current_content)

        # Write diff
        diff_path = self.output_dir / "changes.diff"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as tmp:
            tmp.write(self.original_content)
            tmp_name = tmp.name
        try:
            diff_result = subprocess.run(
                ["diff", "-u", tmp_name, str(final_path)],
                capture_output=True, text=True,
            )
            diff_path.write_text(diff_result.stdout or "(no differences)\n")
        finally:
            Path(tmp_name).unlink(missing_ok=True)

        # Summary
        summary_path = self.output_dir / "convergence_summary.md"
        summary_path.write_text(
            f"# Convergence Summary\n\n"
            f"- **File**: {self.file_path}\n"
            f"- **Rounds**: {final_round}\n"
            f"- **Reviewers**: {', '.join(r.name for r in self.reviewers)}\n"
            f"- **Synthesizer**: {self.synthesizer.name}\n"
            f"- **Final output**: {final_path}\n"
            f"- **Diff**: {diff_path}\n"
        )

        _log(f"\nOutputs written to {self.output_dir}/")
        _log(f"  final.md            — revised document")
        _log(f"  changes.diff        — diff from original")
        _log(f"  convergence_summary.md")
        _log(f"  reviews/            — per-round reviewer outputs")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    global _VERBOSITY

    parser = argparse.ArgumentParser(
        description="Multi-LLM review convergence tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exit codes:\n"
            "  0  Converged successfully\n"
            "  1  Error (all reviewers failed, bad config, etc.)\n"
            "  2  Max rounds reached without convergence\n"
            "\n"
            "Example:\n"
            "  llm-review \\\n"
            "    --file docs/architecture.qmd \\\n"
            "    --prompt-template review_prompt.md \\\n"
            "    --reviewers claude codex copilot \\\n"
            "    --synthesizer claude \\\n"
            "    --max-rounds 3\n"
        ),
    )
    parser.add_argument("--file", type=Path, required=True,
                        help="Document to review and revise")
    parser.add_argument("--prompt-template", type=Path, required=True,
                        help="Prompt template file (uses {file_path}, {file_content}, {context_files} placeholders)")
    parser.add_argument("--synthesizer", default="claude", choices=RUNNERS.keys(),
                        help="LLM to synthesize reviews and produce revisions (default: claude)")
    parser.add_argument("--reviewers", nargs="+", default=["claude", "codex", "copilot"],
                        choices=list(RUNNERS.keys()),
                        help="LLMs to use as reviewers (default: claude codex copilot)")
    parser.add_argument("--max-rounds", type=int, default=3,
                        help="Maximum review rounds (default: 3)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory (default: ./llm_reviews/<timestamp>/)")
    parser.add_argument("--context-files", nargs="*", type=Path, default=[],
                        help="Additional files to include as context")
    parser.add_argument("--timeout", type=int, default=1200,
                        help="Timeout per LLM call in seconds (default: 1200)")
    parser.add_argument("--config", type=Path, default=None,
                        help="TOML config file for model/args per runner (default: llm_review.toml if it exists)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print config and prompt, then exit without making LLM calls")
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("--verbose", action="store_true",
                           help="Print full prompts sent to LLMs")
    verbosity.add_argument("--quiet", action="store_true",
                           help="Suppress progress output; only print final output path")

    args = parser.parse_args()

    if args.verbose:
        _VERBOSITY = 1
    elif args.quiet:
        _VERBOSITY = -1

    if not args.file.exists():
        parser.error(f"File not found: {args.file}")
    if not args.prompt_template.exists():
        parser.error(f"Prompt template not found: {args.prompt_template}")
    for cf in args.context_files:
        if not cf.exists():
            parser.error(f"Context file not found: {cf}")

    config = load_config(args.config)
    template = args.prompt_template.read_text()

    try:
        synthesizer = make_runner(args.synthesizer, config)
        reviewers = [make_runner(name, config) for name in args.reviewers]
    except RuntimeError as e:
        _log_err(f"Error: {e}")
        sys.exit(1)

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = Path("llm_reviews") / timestamp

    if args.dry_run:
        print(f"File:           {args.file.resolve()}")
        print(f"Prompt template:{args.prompt_template.resolve()}")
        print(f"Synthesizer:    {synthesizer.name} (model={synthesizer.model})")
        print(f"Reviewers:      {', '.join(r.name for r in reviewers)}")
        print(f"Max rounds:     {args.max_rounds}")
        print(f"Output dir:     {args.output_dir}")
        print(f"Timeout:        {args.timeout}s")
        print(f"Context files:  {args.context_files or '(none)'}")
        print()
        # Show the prompt that would be sent
        content = args.file.read_text()
        prompt = template.format(
            file_path=str(args.file.resolve()),
            file_content=content,
            context_files="\n\nYou have access to read files in the repository. Explore as needed.",
        )
        print("--- Review prompt ---")
        print(prompt)
        print("--- End prompt ---")
        sys.exit(0)

    orchestrator = ReviewOrchestrator(
        file_path=args.file,
        prompt_template=template,
        synthesizer=synthesizer,
        reviewers=reviewers,
        output_dir=args.output_dir,
        max_rounds=args.max_rounds,
        context_files=args.context_files,
        timeout=args.timeout,
    )

    try:
        exit_code = orchestrator.run()
    except Exception as e:
        _log_err(f"Fatal error: {e}")
        sys.exit(1)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
