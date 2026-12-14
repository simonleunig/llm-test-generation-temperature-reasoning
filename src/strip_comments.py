# Removes comments that the fix added (present in the fixed function but not in
# the buggy one), since they can describe the bug. Other comments and docstrings
# are kept.

from __future__ import annotations

import ast
import io
import re
import tokenize


def _normalize(comment: str) -> str:
    return re.sub(r"\s+", " ", comment.strip().lower())


def comment_texts(code: str) -> set[str]:
    try:
        return {_normalize(t.string) for t in tokenize.generate_tokens(io.StringIO(code).readline)
                if t.type == tokenize.COMMENT}
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return set()


def strip_fix_added_comments(buggy_code: str, fixed_code: str) -> tuple[str, list[str]]:
    """Returns (stripped fixed code, removed comments)."""
    pre_existing = comment_texts(buggy_code)
    lines = fixed_code.split("\n")
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(fixed_code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return fixed_code, []

    drop_lines, removed = set(), []
    for tok in toks:
        if tok.type != tokenize.COMMENT or _normalize(tok.string) in pre_existing:
            continue
        row, col = tok.start
        removed.append(tok.string.strip())
        if lines[row - 1][:col].strip() == "":
            drop_lines.add(row)
        else:
            lines[row - 1] = lines[row - 1][:col].rstrip()
    if not removed:
        return fixed_code, []

    stripped = "\n".join(l for i, l in enumerate(lines, 1) if i not in drop_lines)
    # a block that held only comments would no longer parse
    try:
        ast.parse(stripped)
    except SyntaxError:
        return fixed_code, []
    return stripped, removed


def verify_ast_unchanged(original: str, stripped: str) -> bool:
    """True if only comments changed."""
    return ast.dump(ast.parse(original)) == ast.dump(ast.parse(stripped))
