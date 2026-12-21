"""
Build ARENA-style Colab notebooks from the `*_solution.py` source files.

For every `X.Y-section/<stem>_solution.py` this writes two notebooks next to it:

- `<stem>_exercises.ipynb`: what participants work in. Prose becomes Markdown
  cells, code becomes code cells (split at the `# %%` markers), solution code is
  replaced by the scaffold, and each exercise cell is followed by a collapsed
  "Solution" dropdown with the reference code.
- `<stem>_solutions.ipynb`: the same notebook with the reference code filled in.
  Running it top to bottom is how we verify that a section works.

Both notebooks start with a setup cell. On Colab it clones the section from
GitHub, installs the section's dependencies and loads API keys from Colab
secrets; run locally (from the section folder in a clone of the repo) it only
sets up paths. Per-section requirements live in `colab_config.py`.

The solution file stays the single source of truth: never edit the notebooks
by hand, rebuild them instead.

Usage:
    python aisb_utils/build_notebooks.py                 # every section
    python aisb_utils/build_notebooks.py 1.2-logprobs/section2_solution.py
    python aisb_utils/build_notebooks.py --repo you/aisb --branch main
"""

from __future__ import annotations

import argparse
import glob
import json
import posixpath
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import libcst as cst

AISB_UTILS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AISB_UTILS_DIR.parent
if str(AISB_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(AISB_UTILS_DIR))

from colab_config import BASE_PIP, SECTIONS, TESTED, TESTED_ON, ColabSection  # noqa: E402
from solution_parsing import (  # noqa: E402
    TOC_MARKER,
    InstructionMaker,
    StripSolutions,
    StripTestFunctions,
    is_toplevel_string_constant,
    preprocess_markdown,
)

DEFAULT_REPO = "ThaddeusOwl/aisb"
DEFAULT_BRANCH = "main"

CELL_MARKER_RE = re.compile(r"^\s*# %%.*$")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp")

# Sentences in the solution files that only make sense for the VS Code workflow
# (pasting snippets into a `dayN_answers.py` file). The notebook replaces that
# workflow, so these lines are dropped from the Markdown cells.
ANSWER_FILE_LINE_RES = [
    re.compile(r"^.*copy-paste it into your\s*$", re.IGNORECASE),
    re.compile(r"^.*copy-paste it into your answer file.*$", re.IGNORECASE),
    re.compile(r"^\s*answer file\. Keep the `# %%` line to make it a Python code cell\.\s*$"),
    re.compile(r"^.*Keep the `# %%` line.*$"),
    re.compile(r"^\s*\*\*(Start by pasting|Paste) .*answers\.py.*\*\*\s*$", re.IGNORECASE),
    re.compile(r"^\s*\*\*Paste the boilerplate below.*\*\*\s*$", re.IGNORECASE),
    re.compile(r"^\s*Paste the setup code below into your answer file\.\s*$"),
]
# Whole paragraphs that only tell participants to create their answers file.
ANSWER_FILE_PARAGRAPH_RE = re.compile(
    r"^\s*(If you have not already, c|C)reate (a file named )?`[^`]*answers\.py`", re.IGNORECASE
)


# ─────────────────────────────────────────────────────────────────────────────
# Turning solution code into exercise / reference code
# ─────────────────────────────────────────────────────────────────────────────


class KeepSolutions(cst.CSTTransformer):
    """Keep the reference code: the inverse of `StripSolutions`.

    `if "SOLUTION":` blocks are unwrapped, `if "SKIP":` blocks removed. When
    `for_participants` is True (the Solution dropdowns in the exercises
    notebook), `if "REFERENCE_ONLY":` blocks are removed and `if "TEST_FIXTURE":`
    blocks show what participants see; otherwise (the solutions notebook) they
    match the reference build used to verify the section.
    """

    def __init__(self, for_participants: bool):
        super().__init__()
        self.for_participants = for_participants

    def leave_If(self, original_node: cst.If, updated_node: cst.If):
        if not isinstance(updated_node.test, cst.SimpleString):
            return updated_node
        marker = updated_node.test.value.strip("'\"")
        if marker == "SOLUTION":
            return cst.FlattenSentinel(updated_node.body.body)
        if marker == "SKIP":
            return cst.RemovalSentinel.REMOVE
        if marker == "REFERENCE_ONLY":
            if self.for_participants:
                return cst.RemovalSentinel.REMOVE
            return cst.FlattenSentinel(updated_node.body.body)
        if marker == "TEST_FIXTURE":
            orelse = updated_node.orelse
            if self.for_participants and isinstance(orelse, cst.Else) and orelse.body.body:
                return cst.FlattenSentinel(orelse.body.body)
            return cst.FlattenSentinel(updated_node.body.body)
        return updated_node


def is_test_function(stmt: cst.CSTNode) -> bool:
    return isinstance(stmt, cst.FunctionDef) and stmt.name.value.startswith("test_")


def statement_code(stmt: cst.BaseStatement, transforms: list[cst.CSTTransformer]) -> str:
    """Apply transforms to one top-level statement and return its source."""
    module = cst.Module(body=[stmt])
    for transform in transforms:
        module = module.visit(transform)
    return module.code


# ─────────────────────────────────────────────────────────────────────────────
# Markdown clean-up for notebooks
# ─────────────────────────────────────────────────────────────────────────────


def drop_answer_file_lines(text: str) -> str:
    paragraphs = re.split(r"\n[ \t]*\n", text)
    paragraphs = [p for p in paragraphs if not ANSWER_FILE_PARAGRAPH_RE.match(p)]
    lines = "\n\n".join(paragraphs).splitlines()
    lines = [line for line in lines if not any(r.match(line) for r in ANSWER_FILE_LINE_RES)]
    return "\n".join(lines) + "\n"


def rewrite_relative_links(text: str, section: str, repo: str, branch: str) -> str:
    """Point relative links and images at GitHub, since Colab only has the notebook.

    Images go to raw.githubusercontent.com so they render; other files go to the
    GitHub file view.
    """

    def to_url(target: str) -> str:
        if re.match(r"^(?:[a-z][a-z0-9+.-]*:|#|/)", target, re.IGNORECASE):
            return target  # absolute URL, mailto:, in-page anchor or site-absolute path
        path, _, anchor = target.partition("#")
        repo_path = posixpath.normpath(posixpath.join(section, path))
        if repo_path.startswith(".."):
            return target
        if repo_path.lower().endswith(IMAGE_EXTENSIONS):
            url = f"https://raw.githubusercontent.com/{repo}/{branch}/{repo_path}"
        else:
            url = f"https://github.com/{repo}/blob/{branch}/{repo_path}"
        return url + (f"#{anchor}" if anchor else "")

    # Markdown links and images: [text](target) / ![alt](target "title")
    text = re.sub(
        r"(\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))",
        lambda m: m.group(1) + to_url(m.group(2)) + m.group(3),
        text,
    )
    # HTML attributes: <img src="..."> / <a href="...">
    text = re.sub(
        r"((?:src|href)=\")([^\"]+)(\")",
        lambda m: m.group(1) + to_url(m.group(2)) + m.group(3),
        text,
    )
    return text


# ─────────────────────────────────────────────────────────────────────────────
# Notebook cells
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Cell:
    kind: str  # "markdown" or "code"
    text: str
    metadata: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        lines = self.text.strip("\n").splitlines(keepends=True)
        cell = {"cell_type": self.kind, "metadata": self.metadata, "source": lines}
        if self.kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        return cell


@dataclass
class CodeChunk:
    """One notebook code cell: its statements as participants see them and as the reference has them."""

    exercise: list[str] = field(default_factory=list)
    reference: list[str] = field(default_factory=list)
    dropdown: list[str] = field(default_factory=list)

    def add(self, exercise: str, reference: str, dropdown: str) -> None:
        self.exercise.append(exercise)
        self.reference.append(reference)
        self.dropdown.append(dropdown)

    def is_empty(self) -> bool:
        return not any(code.strip() for code in self.exercise + self.reference)

    def solution_code(self) -> str:
        """The reference version of only the statements participants have to complete."""
        changed = [d for e, d in zip(self.exercise, self.dropdown) if e != d]
        return "".join(changed)


def strip_cell_markers(code: str) -> str:
    lines = [line for line in code.splitlines() if not CELL_MARKER_RE.match(line)]
    return "\n".join(lines).strip("\n")


def starts_new_cell(code: str) -> bool:
    """True if a `# %%` marker sits in the statement's leading comment lines."""
    for line in code.splitlines():
        if CELL_MARKER_RE.match(line):
            return True
        if line.strip() and not line.lstrip().startswith("#"):
            return False
    return False


@dataclass
class Section:
    solution: Path  # e.g. <root>/1.2-logprobs/section2_solution.py

    @property
    def folder(self) -> str:
        return self.solution.parent.name

    @property
    def stem(self) -> str:
        return self.solution.name[: -len("_solution.py")]

    @property
    def config(self) -> ColabSection:
        return SECTIONS.get(self.folder, ColabSection())

    @property
    def inline_tests(self) -> bool:
        # Day 4 tests compare the identity of a shared, already-loaded model, so
        # they must be defined in the notebook rather than imported from the
        # *_test.py module (which would load a second copy). This mirrors
        # aisb_utils/test_solutions.py.
        return self.folder.startswith("4.")

    def notebook_path(self, kind: str) -> Path:
        return self.solution.with_name(f"{self.stem}_{kind}.ipynb")

    def colab_url(self, kind: str, repo: str, branch: str) -> str:
        rel_path = f"{self.folder}/{self.notebook_path(kind).name}"
        return f"https://colab.research.google.com/github/{repo}/blob/{branch}/{rel_path}"


def build_cells(section: Section, kind: str, repo: str, branch: str) -> list[Cell]:
    """Turn a solution file into notebook cells ("exercises" or "solutions")."""
    module = cst.parse_module(section.solution.read_text())
    test_module = f"{section.stem}_test.py"

    exercise_transforms = [StripSolutions()]
    reference_transforms = [KeepSolutions(for_participants=False)]
    dropdown_transforms = [KeepSolutions(for_participants=True)]

    toc = InstructionMaker()  # reused for its table-of-contents logic
    cells: list[Cell] = []
    chunk = CodeChunk()

    def flush() -> None:
        nonlocal chunk
        if chunk.is_empty():
            chunk = CodeChunk()
            return
        exercise = strip_cell_markers("".join(chunk.exercise))
        reference = strip_cell_markers("".join(chunk.reference))
        solution = strip_cell_markers(chunk.solution_code())
        if kind == "solutions":
            if reference:
                cells.append(Cell("code", reference))
        else:
            if exercise:
                cells.append(Cell("code", exercise))
            if solution:
                cells.append(Cell("markdown", solution_dropdown(solution)))
        chunk = CodeChunk()

    for stmt in module.body:
        if is_toplevel_string_constant(stmt):
            flush()
            text = stmt.body[0].value.raw_value  # type: ignore[attr-defined]
            text = preprocess_markdown(text)
            text = toc._maybe_add_toc(text)
            text = drop_answer_file_lines(text)
            text = rewrite_relative_links(text, section.folder, repo, branch)
            cells.append(Cell("markdown", text))
            continue

        if is_test_function(stmt) and section.inline_tests:
            # Keep the test definition, in its own collapsed cell (Colab's
            # "@title" form view hides the code until it is expanded).
            flush()
            code = strip_cell_markers(module.code_for_node(stmt))
            name = stmt.name.value  # type: ignore[attr-defined]
            title = f"# @title Test code for `{name}` (run this cell)\n"
            cells.append(Cell("code", title + code, metadata={"cellView": "form"}))
            continue

        exercise = statement_code(stmt, exercise_transforms + [StripTestFunctions(test_module)])
        reference = statement_code(stmt, reference_transforms + [StripTestFunctions(test_module)])
        dropdown = statement_code(stmt, dropdown_transforms + [StripTestFunctions(test_module)])
        if starts_new_cell(module.code_for_node(stmt)):
            flush()
        chunk.add(exercise, reference, dropdown)
    flush()

    # Fill in the table of contents now that every header has been seen.
    toc_text = toc._dump_toc()
    for cell in cells:
        if cell.kind == "markdown" and TOC_MARKER in cell.text:
            cell.text = cell.text.replace(TOC_MARKER, toc_text)

    # The banner and setup cell go right after the title cell.
    head = cells[:1] if cells and cells[0].kind == "markdown" else []
    rest = cells[len(head) :]
    setup = [Cell("markdown", banner(section, kind, repo, branch)), Cell("code", setup_code(section, repo, branch))]
    return head + setup + rest


def solution_dropdown(code: str) -> str:
    return f"<details>\n<summary>Solution</summary>\n\n```python\n{code}\n```\n\n</details>"


# ─────────────────────────────────────────────────────────────────────────────
# Banner and setup cell
# ─────────────────────────────────────────────────────────────────────────────

RUNTIME_TEXT = {
    "cpu": "a standard **CPU** runtime (no GPU needed)",
    "T4": "a **GPU** runtime: *Runtime → Change runtime type → T4 GPU* (free tier)",
    "L4": "a **GPU** runtime with 24 GB: *Runtime → Change runtime type → L4 GPU* (Colab Pro)",
    "A100": "a large **GPU** runtime: *Runtime → Change runtime type → A100 GPU* (Colab Pro)",
}


def banner(section: Section, kind: str, repo: str, branch: str) -> str:
    cfg = section.config
    other = "solutions" if kind == "exercises" else "exercises"
    badge = (
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
        f"({section.colab_url(kind, repo, branch)})"
    )
    lines = [f"> {badge}", ">"]
    if not cfg.colab:
        lines += [f"> **This section does not run on Colab.** {cfg.note}", ">"]
    else:
        lines += [f"> **Runtime:** use {RUNTIME_TEXT[cfg.runtime]}.", ">"]
        if cfg.secrets:
            names = ", ".join(f"`{s}`" for s in cfg.secrets)
            lines += [
                f"> **API keys:** add {names} as a Colab secret (key icon in the left sidebar) and "
                "enable notebook access. Get an OpenRouter key at "
                "[openrouter.ai](https://openrouter.ai/docs/quickstart).",
                ">",
            ]
        if cfg.note:
            lines += [f"> **Note:** {cfg.note}", ">"]
    if kind == "exercises":
        lines += [
            "> **How to use this notebook:** run the setup cell below first, then work through the "
            "cells in order. Fill in the `TODO`s in each exercise and run its cell: the tests print "
            "whether your answer passes. Each exercise is followed by a collapsed **Solution**; try "
            f"it yourself first. A [completed version]({section.colab_url(other, repo, branch)}) "
            "is also available.",
        ]
    else:
        lines += [
            "> **This is the solutions notebook**: all exercises are filled in. Work through the "
            f"[exercises notebook]({section.colab_url(other, repo, branch)}) instead.",
        ]
    lines += [
        ">",
        f"> Generated from [`{section.folder}/{section.solution.name}`]"
        f"(https://github.com/{repo}/blob/{branch}/{section.folder}/{section.solution.name}); "
        "references below to an answers file or VS Code cells apply to the bootcamp's local setup.",
    ]
    return "\n".join(lines)


SETUP_TEMPLATE = '''\
# Setup: run this cell first.
# On Colab it downloads this section from GitHub, installs its dependencies and
# loads API keys from Colab secrets. Run locally (from this folder in a clone of
# the repo, with the requirements installed), it only sets up paths.
import os
import subprocess
import sys
from pathlib import Path

REPO = "{repo}"
BRANCH = "{branch}"
SECTION = "{section}"
PIP_PACKAGES = {packages}
SECRETS = {secrets}
IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    repo_root = Path("/content/aisb")
    if not (repo_root / SECTION).exists():
        if not repo_root.exists():
            # A sparse clone: fetch only the shared utilities and this section.
            subprocess.run(
                ["git", "clone", "--quiet", "--depth=1", f"--branch={{BRANCH}}", "--filter=blob:none",
                 "--sparse", f"https://github.com/{{REPO}}.git", str(repo_root)],
                check=True,
            )
            subprocess.run(["git", "-C", str(repo_root), "sparse-checkout", "set", "aisb_utils"], check=True)
        subprocess.run(["git", "-C", str(repo_root), "sparse-checkout", "add", SECTION], check=True)
    if PIP_PACKAGES:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *PIP_PACKAGES], check=True)

    # Write API keys from Colab secrets to the repo's .env file, where the exercises read them.
    from google.colab import userdata

    env_file = repo_root / ".env"
    env = dict(line.split("=", 1) for line in env_file.read_text().splitlines() if "=" in line) if env_file.exists() else {{}}
    for name in SECRETS:
        try:
            env[name] = userdata.get(name)
        except Exception as e:
            print(f"WARNING: could not read the Colab secret {{name}} ({{type(e).__name__}}). Add it (key icon in "
                  "the left sidebar), click 'Grant access' when asked, then re-run this cell.")
    env_file.write_text("".join(f"{{k}}={{v}}\\n" for k, v in env.items()))
    os.environ.update({{k: v for k, v in env.items() if v}})

    os.chdir(repo_root / SECTION)

# Make this section's folder importable (for its *_test.py module and helpers).
if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))
# The exercise code finds files relative to __file__, as if it ran from a file in this folder.
# Point it at an empty placeholder, not the solution file: a subprocess started with
# multiprocessing's "spawn" method (vLLM does this) re-runs whatever __file__ names.
placeholder = Path.cwd() / "colab_notebook.py"
if not placeholder.exists():
    placeholder.write_text("# Stands in for __file__ in the Colab notebooks. Intentionally empty.\\n")
__file__ = str(placeholder)
print(f"Ready: working in {{Path.cwd()}}")
'''


def setup_code(section: Section, repo: str, branch: str) -> str:
    cfg = section.config
    packages = BASE_PIP + cfg.pip if cfg.colab else []
    return SETUP_TEMPLATE.format(
        repo=repo,
        branch=branch,
        section=section.folder,
        packages=json.dumps(packages),
        secrets=json.dumps(cfg.secrets),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Writing notebooks and the index
# ─────────────────────────────────────────────────────────────────────────────


def notebook_json(section: Section, cells: list[Cell]) -> dict:
    cfg = section.config
    colab_meta: dict = {"provenance": [], "toc_visible": True}
    metadata: dict = {
        "colab": colab_meta,
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if cfg.colab and cfg.runtime != "cpu":
        metadata["accelerator"] = "GPU"
        colab_meta["gpuType"] = cfg.runtime
        if cfg.runtime == "A100":
            colab_meta["machine_shape"] = "hm"
    return {"cells": [c.to_json() for c in cells], "metadata": metadata, "nbformat": 4, "nbformat_minor": 0}


def build_section(section: Section, repo: str, branch: str) -> None:
    for kind in ("exercises", "solutions"):
        cells = build_cells(section, kind, repo, branch)
        path = section.notebook_path(kind)
        path.write_text(json.dumps(notebook_json(section, cells), indent=1, ensure_ascii=False) + "\n")
        print(f"Built {path.relative_to(PROJECT_ROOT)} ({len(cells)} cells)")


def section_title(section: Section) -> str:
    for line in section.solution.read_text().splitlines():
        if line.startswith("# ") and not line.startswith("# %%"):
            return line[2:].strip()
    return section.folder


RUNTIME_LABEL = {"cpu": "CPU", "T4": "T4 GPU (free)", "L4": "L4 GPU (Pro)", "A100": "A100 GPU (Pro)"}


def write_index(sections: list[Section], repo: str, branch: str) -> None:
    """Write COLAB.md: one row per notebook with its Colab links and requirements."""
    lines = [
        "# AISB on Google Colab",
        "",
        "Every section of the bootcamp is available as a pair of Colab notebooks, in the style of",
        "[ARENA](https://www.arena.education/): an **exercises** notebook to work through (each exercise",
        "has a collapsed reference solution under it) and a filled-in **solutions** notebook.",
        "",
        "1. Open a section's exercises notebook below.",
        "2. Pick the runtime listed for the section (*Runtime → Change runtime type*).",
        "3. For sections that call model APIs, add your [OpenRouter key](https://openrouter.ai/docs/quickstart) "
        "as a Colab secret named `OPENROUTER_API_KEY` (key icon in Colab's left sidebar, then *Add new secret*). "
        "When the setup cell asks, click **Grant access**; if you miss the prompt, re-run the setup cell.",
        "4. Run the setup cell at the top, then work through the notebook in order.",
        "",
        "Read each section's README (linked) first: it lists the prerequisites and required background.",
        "",
        f"The *Tested* column says where each solutions notebook was last run end to end ({TESTED_ON}).",
        "",
        "| Section | Notebooks | Colab runtime | Tested | Notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for section in sections:
        cfg = section.config
        readme = f"https://github.com/{repo}/blob/{branch}/{section.folder}/README.md"
        name = f"[{section.folder}]({readme})"
        if section.stem not in ("section1", "section2", "section3", "section4", "section5"):
            name += f" ({section.stem})"
        ex = f"[exercises]({section.colab_url('exercises', repo, branch)})"
        sol = f"[solutions]({section.colab_url('solutions', repo, branch)})"
        runtime = RUNTIME_LABEL[cfg.runtime] if cfg.colab else "Not supported"
        notes = []
        if cfg.secrets:
            notes.append("Secrets: " + ", ".join(f"`{s}`" for s in cfg.secrets))
        if cfg.note:
            notes.append(cfg.note)
        tested = TESTED.get(section.folder, "Not run")
        lines.append(f"| {name} | {ex} · {sol} | {runtime} | {tested} | {' '.join(notes) or '-'} |")
    lines += [
        "",
        "## Rebuilding the notebooks",
        "",
        "The notebooks are generated from each section's `*_solution.py`, so edit those and rebuild:",
        "",
        "```bash",
        "python aisb_utils/build_notebooks.py            # all sections",
        "python aisb_utils/build_notebooks.py 1.2-logprobs/section2_solution.py",
        "```",
        "",
        "Per-section Colab settings (runtime, packages, secrets) live in `aisb_utils/colab_config.py`.",
        "`aisb_utils/test_notebooks.py` executes the solutions notebooks to check they run.",
        "",
    ]
    (PROJECT_ROOT / "COLAB.md").write_text("\n".join(lines))
    print("Built COLAB.md")


def find_sections(files: list[str] | None) -> list[Section]:
    if files:
        paths = [Path(f).resolve() for f in files]
    else:
        paths = [Path(p).resolve() for p in glob.glob(str(PROJECT_ROOT / "*" / "*_solution.py"))]
    sections = [Section(p) for p in paths if p.parent.name != "day0-setup"]
    return sorted(sections, key=lambda s: (s.folder, s.stem))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="Solution files to build (default: all sections)")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repo the notebooks clone from")
    parser.add_argument("--branch", default=DEFAULT_BRANCH, help="Branch the notebooks clone from")
    args = parser.parse_args()

    sections = find_sections(args.files or None)
    for section in sections:
        build_section(section, args.repo, args.branch)
    if not args.files:
        write_index(sections, args.repo, args.branch)


if __name__ == "__main__":
    main()
