# The request grid: model x template x bug x temperature x generation.

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from paths import LeafKey, format_temperature

TEMPERATURES = [format_temperature(i / 10) for i in range(11)]  # "0.0" .. "1.0"
GENERATIONS = [1, 2, 3, 4, 5]  # also used as the seed

# Defaults; a model's extra_params can override them (e.g. max_tokens).
FIXED_SAMPLING = {
    "top_p": 1.0,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "max_tokens": 16384,
}


@dataclass(frozen=True)
class ModelSpec:
    slug: str       # results folder name
    model_id: str   # sent as `model`
    display: str
    rpm: Optional[int] = None  # quota, only used for the dry-run estimate
    tpm: Optional[int] = None
    extra_params: Optional[dict] = None  # merged into the request body
    # Send only seed + extra_params, no sampling fields (reasoning arms that
    # do not accept them). The leaf keeps its t<temp> label.
    bare_params: bool = False


@dataclass(frozen=True)
class TemplateSpec:
    slug: str
    name: str


@dataclass(frozen=True)
class GridRecord:
    custom_id: str
    leaf: LeafKey
    model: ModelSpec
    template: TemplateSpec
    params: dict
    messages: list


# (leaf, template, manifest_row) -> chat messages
RenderMessages = Callable[[LeafKey, TemplateSpec, dict], list]


def request_params(temperature_label: str, generation: int) -> dict:
    return {**FIXED_SAMPLING, "temperature": float(temperature_label), "seed": generation}


def expand_grid(
    models: list[ModelSpec],
    templates: list[TemplateSpec],
    manifest_rows: list[dict],
    render_messages: RenderMessages,
    temperatures: list[str] = TEMPERATURES,
    generations: list[int] = GENERATIONS,
) -> list[GridRecord]:
    records = []
    for model in models:
        for template in templates:
            for row in manifest_rows:
                for temp in temperatures:
                    for gen in generations:
                        key = LeafKey(model.slug, template.slug, row["project"], str(row["bug_id"]), temp, gen)
                        records.append(GridRecord(
                            custom_id=str(len(records)),
                            leaf=key,
                            model=model,
                            template=template,
                            params=({"seed": gen, **(model.extra_params or {})} if model.bare_params
                                    else {**request_params(temp, gen), **(model.extra_params or {})}),
                            messages=render_messages(key, template, row),
                        ))
    return records
