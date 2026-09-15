from pathlib import Path

_PROMPTS_ROOT = Path(__file__).resolve().parent


def load_prompt(relative_path: str) -> str:
    """Reads the content of one .md file under src/prompts/ (e.g.
    "generation/system.md"). Only called at module level during import —
    the result is assigned straight to a constant, so it naturally only
    reads the file once for the process's whole lifetime, no separate
    cache needed.
    """
    return (_PROMPTS_ROOT / relative_path).read_text(encoding="utf-8").strip()


def load_prompt_dir(relative_dir: str) -> dict[str, str]:
    """Reads every .md file in a subdirectory into a dict {file_name:
    content} — used for sets of static translations keyed by language code
    (e.g. messages/security_answer_translations/vi.md -> key "vi").
    """
    directory = _PROMPTS_ROOT / relative_dir
    return {
        path.stem: path.read_text(encoding="utf-8").strip()
        for path in sorted(directory.glob("*.md"))
    }
