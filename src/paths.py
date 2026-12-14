# Directory layout for results and fixtures:
#   results/llm=<slug>/template=<slug>/<project>/<bug_id>/t<temp>/gen<n>/
#   fixtures/<project>/<bug_id>/{buggy,fixed}

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def slugify(value: str) -> str:
    """'Llama 3.3 70B' -> 'llama-3.3-70b'."""
    slug = value.strip().lower()
    slug = re.sub(r"[\s_]+", "-", slug)
    slug = re.sub(r"[^a-z0-9.-]", "", slug)
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    if not _SLUG_RE.match(slug):
        raise ValueError(f"{value!r} slugifies to {slug!r}, which is not a valid path slug")
    return slug


def format_temperature(temp: float) -> str:
    """0.1 -> '0.1'"""
    return f"{temp:.1f}"


@dataclass(frozen=True)
class LeafKey:
    llm: str
    template: str
    project: str
    bug_id: str
    temperature: str  # e.g. "0.1"
    generation: int

    def __post_init__(self) -> None:
        for field in ("llm", "template", "project"):
            value = getattr(self, field)
            if not _SLUG_RE.match(value):
                raise ValueError(f"{field}={value!r} is not a valid path segment (expected a slug)")
        if not re.match(r"^[0-9]+$", str(self.bug_id)):
            raise ValueError(f"bug_id={self.bug_id!r} must be a non-negative integer")
        if not re.match(r"^[0-9]+\.[0-9]+$", self.temperature):
            raise ValueError(f"temperature={self.temperature!r} must be a decimal label like '0.1'")
        if self.generation < 1:
            raise ValueError(f"generation={self.generation!r} must be >= 1")


def leaf_dir(results_root: Path, key: LeafKey) -> Path:
    return (
        results_root
        / f"llm={key.llm}"
        / f"template={key.template}"
        / key.project
        / str(key.bug_id)
        / f"t{key.temperature}"
        / f"gen{key.generation}"
    )


def parse_leaf_dir(results_root: Path, leaf: Path) -> LeafKey:
    """Inverse of leaf_dir()."""
    rel = leaf.resolve().relative_to(results_root.resolve())
    parts = rel.parts
    if len(parts) < 6:
        raise ValueError(f"{leaf} is not a leaf path under {results_root} (need 6 segments, got {len(parts)})")
    llm_seg, template_seg, project, bug_id, temp_seg, gen_seg = parts[:6]

    for seg, prefix in ((llm_seg, "llm="), (template_seg, "template="), (temp_seg, "t"), (gen_seg, "gen")):
        if not seg.startswith(prefix):
            raise ValueError(f"segment {seg!r} does not start with expected prefix {prefix!r}")

    return LeafKey(
        llm=llm_seg[len("llm=") :],
        template=template_seg[len("template=") :],
        project=project,
        bug_id=bug_id,
        temperature=temp_seg[len("t") :],
        generation=int(gen_seg[len("gen") :]),
    )


def fixture_dir(fixtures_root: Path, project: str, bug_id: str) -> Path:
    return fixtures_root / project / str(bug_id)
