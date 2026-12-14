# Fills a prompt template from a manifest row. Prompts use the fixed function.

from __future__ import annotations


from pathlib import Path

from strip_comments import strip_fix_added_comments

PLACEHOLDER_PREFIX = "{{"


def dedent_function(src: str) -> str:
    """Dedent by the first line's indent. textwrap.dedent fails when a docstring
    line starts at column 0."""
    src = src.strip("\n")
    lines = src.split("\n")
    indent = len(lines[0]) - len(lines[0].lstrip())
    if indent == 0:
        return src.rstrip()
    prefix = lines[0][:indent]
    return "\n".join(l[indent:] if l.startswith(prefix) else l for l in lines).rstrip()


def load_template(path: Path) -> tuple[str, str]:
    """Split a template file into (system, user) on its [SYSTEM]/[USER] markers."""
    text = path.read_text(encoding="utf-8")
    system = text.split("[USER]")[0].replace("[SYSTEM]", "", 1).strip()
    user = text.split("[USER]", 1)[1].strip()
    return system, user


def render(system: str, user: str, row: dict, version: str = "fixed",
           strip_leaks: bool = True) -> tuple[list[dict], list[str]]:
    """Returns (messages, comments removed from the focal function)."""
    meta = row["context_metadata"][version]
    focal = dedent_function(row[f"{version}_function"])
    removed: list[str] = []
    if strip_leaks and version == "fixed":
        focal, removed = strip_fix_added_comments(dedent_function(row["buggy_function"]), focal)

    subs = {
        "{{FUNCTION_OR_METHOD}}": "method" if meta["is_method"] else "function",
        "{{FOCAL_NAME}}": row["function"],
        "{{MODULE_PATH}}": row.get("module_import_path") or "",
        "{{PROJECT_NAME}}": row["project"],
        "{{MINIMAL_CONTEXT}}": row[f"{version}_minimal_context"].strip(),
        "{{FOCAL_IMPLEMENTATION}}": focal,
    }
    for key, value in subs.items():
        user = user.replace(key, value)
    if PLACEHOLDER_PREFIX in user:
        raise ValueError(f"unfilled placeholder in rendered prompt: {row['project']} {row['bug_id']}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], removed


def make_renderer(template_paths: dict[str, Path], version: str = "fixed",
                  strip_leaks: bool = True, removed_log: dict | None = None):
    """Callback for grid.expand_grid."""
    loaded = {slug: load_template(p) for slug, p in template_paths.items()}

    def render_messages(leaf, template, row):
        system, user = loaded[template.slug]
        messages, removed = render(system, user, row, version=version, strip_leaks=strip_leaks)
        if removed_log is not None and removed:
            removed_log[(row["project"], str(row["bug_id"]))] = removed
        return messages

    return render_messages
