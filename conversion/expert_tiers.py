"""
Tier-plan ingestion for per-expert MoE quantization.

The tier plan is produced outside this repository (see
``docs/moe-expert-tiers.md``).  This module is the only consumer contract:
it parses, validates and normalizes a plan, and exposes the per-projection
``order``/``cuts``/``palette`` plus the derived router-id permutation and the
masked-mode tables.  It deliberately depends on nothing but the standard
library and gguf-py, so it can be imported and tested without torch or a
checkpoint.

Schema ``beellama.expert-tiers.v3`` (Appendix C of
``plans/per-expert-moe-tiered-quantization.md``)::

    {
      "format": "beellama.expert-tiers.v3",
      "n_expert": 28,
      "layers": {
        "0": {
          "gate": {"order": [...28 ids...], "cuts": [0, 12, 20, 28]},
          "up":   {"order": [...28 ids...], "cuts": [0, 10, 20, 28]},
          "down": {"order": [...28 ids...], "cuts": [0, 14, 20, 28]}
        }
      },
      "palette": {
        "gate": ["q4_K", "iq3_xxs", "iq2_s"],
        "up":   ["q4_K", "iq3_xxs", "iq2_s"],
        "down": ["q4_K", "iq3_xxs", "iq2_s"]
      }
    }

``order`` is slot -> original expert.  The converter writes
``perm = inverse(order)`` (router id -> slot).  Gate, up and down are
independent: each has its own order, cuts and palette.

A v2 plan uses ``tiers`` in place of ``order``/``cuts``.  Each tier is the
list of original expert ids stored in that tier, so the concatenation is the
order and the cumulative lengths are the cuts::

    "gate": {"tiers": [[3, 0], [5, 2], [4, 1]]}

v1 had a single shared ``tiers`` shorthand and cannot express independent
per-projection orders, so it is rejected.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'gguf-py'))
import gguf


FORMAT_V1 = "beellama.expert-tiers.v1"
FORMAT_V2 = "beellama.expert-tiers.v2"
FORMAT_V3 = "beellama.expert-tiers.v3"
FORMAT_V4 = "beellama.expert-tiers.v4"

#: The normalized format a v2 plan is lifted to.
NORMALIZED_FORMAT = FORMAT_V3

PROJECTIONS: tuple[str, ...] = ("gate", "up", "down")

#: One unsuffixed tier plus ``_t1`` … ``_t7``.
MAX_TIERS = 8

#: File-global provenance key written by the converter.
TIER_RECIPE_KEY = "moe.tier_recipe"

#: Sidecars emitted next to the output GGUF.
TENSOR_TYPES_FILENAME = "model.tensor-types.txt"
TIER_REPORT_FILENAME = "model.tier-report.json"

_TOP_LEVEL_KEYS = frozenset({"format", "n_expert", "layers", "palette", "budget", "metrics", "source"})
_PROJECTION_V3_KEYS = frozenset({"order", "cuts"})
_PROJECTION_V2_KEYS = frozenset({"tiers"})
_PROJECTION_V4_KEYS = frozenset({"types", "order"})


# name (lower case, as used in a recipe) -> (block size, type size)
_QUANT_TRAITS: dict[str, tuple[int, int]] = {
    quant.name.lower(): gguf.GGML_QUANT_SIZES[quant]
    for quant in gguf.GGMLQuantizationType
    if quant in gguf.GGML_QUANT_SIZES
}


class TierPlanError(ValueError):
    """A tier plan is malformed or cannot describe this model."""


def known_quant_types() -> tuple[str, ...]:
    """Every palette type name accepted in a plan."""
    return tuple(sorted(_QUANT_TRAITS))


def normalize_quant_type(name: str, context: str | None = None) -> str:
    """Validate a palette type name and return its canonical lower-case form."""
    prefix = f"{context}: " if context else ""
    if not isinstance(name, str):
        raise TierPlanError(f"{prefix}palette entry {name!r} is not a string")
    key = name.strip().lower()
    if key not in _QUANT_TRAITS:
        raise TierPlanError(
            f"{prefix}unknown quantization type {name!r} in palette; known types: "
            + ", ".join(known_quant_types())
        )
    return key


def _is_int(value: Any) -> bool:
    # JSON booleans are ints in Python; they are not valid indices.
    return isinstance(value, int) and not isinstance(value, bool)


def _warn(warnings: list[str], message: str) -> None:
    warnings.append(message)


def inverse_permutation(order: Iterable[int]) -> tuple[int, ...]:
    """Return ``perm`` such that ``perm[order[slot]] = slot``."""
    order = tuple(order)
    perm = [0] * len(order)
    for slot, expert in enumerate(order):
        perm[expert] = slot
    return tuple(perm)


def _parse_order(raw: Any, il: int, proj: str, n_expert: int) -> tuple[int, ...]:
    if not isinstance(raw, list):
        raise TierPlanError(f"layer {il} {proj}: 'order' must be a list of {n_expert} expert ids")
    if len(raw) != n_expert:
        raise TierPlanError(
            f"layer {il} {proj}: 'order' has {len(raw)} entries, expected {n_expert}"
        )
    if any(not _is_int(value) for value in raw):
        raise TierPlanError(f"layer {il} {proj}: 'order' contains a non-integer entry")
    order = tuple(raw)
    if sorted(order) != list(range(n_expert)):
        raise TierPlanError(
            f"layer {il} {proj}: 'order' is not a bijection over [0, {n_expert}); "
            "every expert must appear exactly once"
        )
    return order


def _parse_cuts(raw: Any, il: int, proj: str, n_expert: int) -> tuple[int, ...]:
    if not isinstance(raw, list):
        raise TierPlanError(f"layer {il} {proj}: 'cuts' must be a list of slot offsets")
    if len(raw) < 2:
        raise TierPlanError(
            f"layer {il} {proj}: 'cuts' must have at least two entries (one non-empty segment)"
        )
    if any(not _is_int(value) for value in raw):
        raise TierPlanError(f"layer {il} {proj}: 'cuts' contains a non-integer entry")
    cuts = tuple(raw)
    if cuts[0] != 0:
        raise TierPlanError(f"layer {il} {proj}: 'cuts' must start at 0, got {cuts[0]}")
    if cuts[-1] != n_expert:
        raise TierPlanError(
            f"layer {il} {proj}: 'cuts' must end at n_expert ({n_expert}), got {cuts[-1]}"
        )
    if any(cuts[index] >= cuts[index + 1] for index in range(len(cuts) - 1)):
        raise TierPlanError(
            f"layer {il} {proj}: 'cuts' must be strictly increasing with no empty segment, got {list(cuts)}"
        )
    n_tiers = len(cuts) - 1
    if n_tiers > MAX_TIERS:
        raise TierPlanError(
            f"layer {il} {proj}: {n_tiers} tiers exceed the maximum of {MAX_TIERS} "
            "(tier names are _t1 … _t7)"
        )
    return cuts


def _normalize_v2_tiers(raw: Any, il: int, proj: str, n_expert: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not isinstance(raw, list):
        raise TierPlanError(f"layer {il} {proj}: 'tiers' must be an array of expert-id arrays")
    if len(raw) == 0:
        raise TierPlanError(f"layer {il} {proj}: 'tiers' must contain at least one tier")
    if len(raw) > MAX_TIERS:
        raise TierPlanError(
            f"layer {il} {proj}: {len(raw)} tiers exceed the maximum of {MAX_TIERS} "
            "(tier names are _t1 … _t7)"
        )
    order: list[int] = []
    cuts: list[int] = [0]
    for tier_index, tier in enumerate(raw):
        if not isinstance(tier, list) or len(tier) == 0:
            raise TierPlanError(
                f"layer {il} {proj}: tier {tier_index} must be a non-empty array of expert ids"
            )
        if any(not _is_int(value) for value in tier):
            raise TierPlanError(
                f"layer {il} {proj}: tier {tier_index} contains a non-integer expert id"
            )
        order.extend(tier)
        cuts.append(len(order))
    if len(order) != n_expert or sorted(order) != list(range(n_expert)):
        raise TierPlanError(
            f"layer {il} {proj}: 'tiers' concatenation is not a bijection over [0, {n_expert}); "
            "every expert must appear exactly once"
        )
    return tuple(order), tuple(cuts)


def _normalize_v4_types(
    raw_types: Any,
    raw_order: Any,
    il: int,
    proj: str,
    n_expert: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[str, ...]]:
    """Normalize per-router-expert types into banks grouped by type.

    The first occurrence of a type in router-id order determines bank order; experts
    within a bank follow the optional ``order`` permutation when present, otherwise
    ascending router id. The physical file is identical to an equivalent v3 tier plan.
    """
    if not isinstance(raw_types, list):
        raise TierPlanError(f"layer {il} {proj}: 'types' must be a list of {n_expert} type names")
    if len(raw_types) != n_expert:
        raise TierPlanError(
            f"layer {il} {proj}: 'types' has {len(raw_types)} entries, expected {n_expert}"
        )
    types = tuple(
        normalize_quant_type(entry, f"layer {il} {proj}: 'types'[{idx}]")
        for idx, entry in enumerate(raw_types)
    )
    order_hint = (
        _parse_order(raw_order, il, proj, n_expert) if raw_order is not None else tuple(range(n_expert))
    )
    rank = {expert: index for index, expert in enumerate(order_hint)}
    palette = tuple(dict.fromkeys(types))
    if len(palette) > MAX_TIERS:
        raise TierPlanError(
            f"layer {il} {proj}: {len(palette)} distinct types exceed the maximum of {MAX_TIERS} "
            "(bank names are _t1 … _t7)"
        )
    order: list[int] = []
    cuts: list[int] = [0]
    for quant in palette:
        members = sorted((expert for expert in range(n_expert) if types[expert] == quant),
                         key=lambda expert: rank[expert])
        order.extend(members)
        cuts.append(len(order))
    return tuple(order), tuple(cuts), palette


def _parse_palette(
    palette_raw: Mapping[str, Any],
    il: int,
    proj: str,
    n_tiers: int,
    warnings: list[str],
) -> tuple[str, ...]:
    if proj not in palette_raw:
        raise TierPlanError(f"palette is missing projection {proj!r} (required for layer {il})")
    raw = palette_raw[proj]
    if not isinstance(raw, list):
        raise TierPlanError(f"palette[{proj!r}] must be an array of quantization types")
    if len(raw) != n_tiers:
        raise TierPlanError(
            f"palette[{proj!r}] has {len(raw)} entries, expected {n_tiers} "
            f"(one per tier of every layer's {proj} projection)"
        )
    return tuple(
        normalize_quant_type(entry, f"layer {il} palette[{proj!r}][{idx}]")
        for idx, entry in enumerate(raw)
    )


def _check_bank_dims(
    plan_layers: Mapping[int, Mapping[str, "TierProjection"]],
    bank_dims: Mapping[str, tuple[int, int]],
) -> None:
    for projection in PROJECTIONS:
        if projection not in bank_dims:
            raise TierPlanError(f"bank_dims is missing the {projection!r} projection")
        dims = bank_dims[projection]
        if len(dims) != 2 or any(not _is_int(int(value)) for value in dims) or min(dims) <= 0:
            raise TierPlanError(
                f"bank_dims[{projection!r}] must be (ne[0], ne[1]) with positive integers, got {dims!r}"
            )
    for il in sorted(plan_layers):
        for proj in PROJECTIONS:
            tier_plan = plan_layers[il][proj]
            ne0 = int(bank_dims[proj][0])
            for tier_index, quant in enumerate(tier_plan.palette):
                block_size, _ = _QUANT_TRAITS[quant]
                if ne0 % block_size != 0:
                    raise TierPlanError(
                        f"layer {il} {proj} tier {tier_index}: type {quant!r} has block size "
                        f"{block_size}, which does not divide the bank ne[0]={ne0}"
                    )


def _check_unknown_fields(
    raw: Mapping[str, Any],
    allowed: frozenset[str],
    where: str,
    warnings: list[str],
) -> None:
    for key in sorted(set(raw) - allowed):
        _warn(warnings, f"{where}: unknown optional field {key!r} ignored")


@dataclass(frozen=True)
class TierProjection:
    """One projection's independent slot order, tier cuts and palette."""

    name: str
    order: tuple[int, ...]
    cuts: tuple[int, ...]
    palette: tuple[str, ...]

    @property
    def n_tiers(self) -> int:
        return len(self.cuts) - 1

    @property
    def counts(self) -> tuple[int, ...]:
        return tuple(self.cuts[index + 1] - self.cuts[index] for index in range(self.n_tiers))

    @property
    def perm(self) -> tuple[int, ...]:
        """Router id -> bank slot (the inverse of ``order``)."""
        return inverse_permutation(self.order)

    def tier_range(self, tier: int) -> tuple[int, int]:
        if not 0 <= tier < self.n_tiers:
            raise IndexError(f"tier {tier} out of range for {self.n_tiers} tiers")
        return self.cuts[tier], self.cuts[tier + 1]

    def tier_experts(self, tier: int) -> tuple[int, ...]:
        lo, hi = self.tier_range(tier)
        return self.order[lo:hi]

    def masked_tables(self, tier: int) -> tuple[list[int], list[float]]:
        """
        Masked-mode lookup tables indexed by router id.

        ``map[r]`` is the bank-local slot for router id ``r`` in this tier, or
        0 when another tier owns it.  ``mask[r]`` is 1.0 in this tier and 0.0
        outside it.  The tables are built from router-order ids, not from the
        bank's own slot order.
        """
        lo, hi = self.tier_range(tier)
        perm = self.perm
        maps: list[int] = []
        masks: list[float] = []
        for router_id in range(len(self.order)):
            slot = perm[router_id]
            inside = lo <= slot < hi
            maps.append(slot - lo if inside else 0)
            masks.append(1.0 if inside else 0.0)
        return maps, masks

    def type_of_router(self, router_id: int) -> str:
        """Quantization type assigned to a router-order expert."""
        slot = self.perm[router_id]
        for tier in range(self.n_tiers):
            lo, hi = self.tier_range(tier)
            if lo <= slot < hi:
                return self.palette[tier]
        raise IndexError(router_id)

    def types_by_router(self) -> tuple[str, ...]:
        return tuple(self.type_of_router(r) for r in range(len(self.order)))

    def tier_bytes(self, bank_dims: tuple[int, int], tier: int) -> int:
        ne0, ne1 = bank_dims
        count = self.counts[tier]
        block_size, type_size = _QUANT_TRAITS[self.palette[tier]]
        elements = ne0 * ne1 * count
        if elements % block_size != 0:
            raise TierPlanError(
                f"{self.name} tier {tier}: {elements} weights are not a multiple of "
                f"{self.palette[tier]!r} block size {block_size}"
            )
        return elements // block_size * type_size

    def total_bytes(self, bank_dims: tuple[int, int]) -> int:
        return sum(self.tier_bytes(bank_dims, tier) for tier in range(self.n_tiers))


@dataclass(frozen=True)
class TierPlan:
    """A validated plan, normalized to independent per-projection order/cuts."""

    source_format: str
    n_expert: int
    layers: Mapping[int, Mapping[str, TierProjection]]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    digest: str = ""

    @property
    def normalized_format(self) -> str:
        return NORMALIZED_FORMAT

    @property
    def major(self) -> int:
        return 4 if self.source_format == FORMAT_V4 else 3

    @property
    def recipe(self) -> str:
        return f"v{self.major}:{self.digest}"

    def projection(self, il: int, proj: str) -> TierProjection:
        try:
            return self.layers[il][proj]
        except KeyError:
            raise TierPlanError(f"layer {il} has no {proj!r} projection") from None

    def iter_projections(self) -> Iterable[tuple[int, str, TierProjection]]:
        for il in sorted(self.layers):
            for proj in PROJECTIONS:
                yield il, proj, self.layers[il][proj]

    def to_report(
        self,
        *,
        bank_dims: Mapping[str, tuple[int, int]] | None = None,
        tensor_name: Callable[[int, str, int], str] | None = None,
    ) -> dict[str, Any]:
        """Report consumed by ``model.tier-report.json`` and the dry run."""
        layers_report: dict[str, Any] = {}
        for il in sorted(self.layers):
            layer_report: dict[str, Any] = {}
            for proj in PROJECTIONS:
                tier_plan = self.layers[il][proj]
                project_report: dict[str, Any] = {
                    "order": list(tier_plan.order),
                    "perm": list(tier_plan.perm),
                    "cuts": list(tier_plan.cuts),
                    "counts": list(tier_plan.counts),
                    "palette": list(tier_plan.palette),
                    "tiers": [],
                }
                if self.source_format == FORMAT_V4:
                    project_report["types"] = list(tier_plan.types_by_router())
                if bank_dims is not None:
                    project_report["bytes"] = tier_plan.total_bytes(bank_dims[proj])
                for tier in range(tier_plan.n_tiers):
                    tier_report: dict[str, Any] = {
                        "tier": tier,
                        "count": tier_plan.counts[tier],
                        "type": tier_plan.palette[tier],
                    }
                    if bank_dims is not None:
                        ne0, ne1 = bank_dims[proj]
                        tier_report["ne"] = [ne0, ne1, tier_plan.counts[tier]]
                        tier_report["bytes"] = tier_plan.tier_bytes(bank_dims[proj], tier)
                    if tensor_name is not None:
                        tier_report["tensor"] = tensor_name(il, proj, tier)
                    project_report["tiers"].append(tier_report)
                layer_report[proj] = project_report
            layers_report[str(il)] = layer_report

        report: dict[str, Any] = {
            "format": self.source_format,
            "normalized_format": self.normalized_format,
            "recipe": self.recipe,
            "n_expert": self.n_expert,
            "layers": layers_report,
        }
        if self.warnings:
            report["warnings"] = list(self.warnings)
        return report


def _canonical_digest(
    n_expert: int,
    layers: Mapping[int, Mapping[str, TierProjection]],
    digest_format: str = FORMAT_V3,
) -> str:
    payload = {
        "format": digest_format,
        "n_expert": n_expert,
        "layers": {
            str(il): {
                proj: {
                    "order": list(layers[il][proj].order),
                    "cuts": list(layers[il][proj].cuts),
                    "palette": list(layers[il][proj].palette),
                }
                for proj in PROJECTIONS
            }
            for il in sorted(layers)
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def parse_tier_plan(
    data: Any,
    *,
    expected_n_expert: int | None = None,
    expected_layer_count: int | None = None,
    bank_dims: Mapping[str, tuple[int, int]] | None = None,
    source: str = "<memory>",
) -> TierPlan:
    """Validate an already-decoded plan and return its normalized form."""
    if not isinstance(data, dict):
        raise TierPlanError(f"{source}: tier plan must be a JSON object")

    warnings: list[str] = []
    _check_unknown_fields(data, _TOP_LEVEL_KEYS, "plan", warnings)

    fmt = data.get("format")
    if not isinstance(fmt, str):
        raise TierPlanError(f"{source}: missing string field 'format'")
    if fmt == FORMAT_V1:
        raise TierPlanError(
            "beellama.expert-tiers.v1 is not accepted: its single 'tiers' shorthand "
            "cannot express independent per-projection sensitivity; use v3 "
            "(or a per-projection v2 plan)"
        )
    if fmt == FORMAT_V2:
        major = 2
        projection_keys = _PROJECTION_V2_KEYS
    elif fmt == FORMAT_V3:
        major = 3
        projection_keys = _PROJECTION_V3_KEYS
    elif fmt == FORMAT_V4:
        major = 4
        projection_keys = _PROJECTION_V4_KEYS
    else:
        raise TierPlanError(
            f"{source}: unsupported tier-plan format {fmt!r}; "
            f"expected {FORMAT_V4!r}, {FORMAT_V3!r} or {FORMAT_V2!r}"
        )

    n_expert = data.get("n_expert")
    if not _is_int(n_expert) or n_expert <= 0:
        raise TierPlanError(f"{source}: 'n_expert' must be a positive integer, got {n_expert!r}")
    if expected_n_expert is not None and n_expert != expected_n_expert:
        raise TierPlanError(
            f"{source}: plan declares n_expert={n_expert}, but the model has {expected_n_expert}"
        )

    raw_layers = data.get("layers")
    if not isinstance(raw_layers, dict) or len(raw_layers) == 0:
        raise TierPlanError(f"{source}: 'layers' must be a non-empty object")

    layers_by_id: dict[int, Mapping[str, Any]] = {}
    for raw_key, raw_layer in raw_layers.items():
        try:
            il = int(raw_key)
        except (TypeError, ValueError):
            raise TierPlanError(f"{source}: layer key {raw_key!r} is not an integer") from None
        if il < 0:
            raise TierPlanError(f"{source}: layer key {raw_key!r} is negative")
        if il in layers_by_id:
            raise TierPlanError(f"{source}: duplicate layer key {raw_key!r}")
        if not isinstance(raw_layer, dict):
            raise TierPlanError(f"layer {il}: value must be an object with gate/up/down projections")
        layers_by_id[il] = raw_layer

    if expected_layer_count is not None:
        expected_layers = set(range(expected_layer_count))
        present = set(layers_by_id)
        missing = sorted(expected_layers - present)
        extra = sorted(present - expected_layers)
        if missing:
            raise TierPlanError(f"{source}: plan is missing layer(s) {missing}")
        if extra:
            raise TierPlanError(f"{source}: plan has unexpected layer(s) {extra}")
    else:
        # Without a model we can still require that layers start at 0 and are
        # contiguous, so a hole in the middle is not silently accepted.
        expected_layers = set(range(max(layers_by_id) + 1))
        missing = sorted(expected_layers - set(layers_by_id))
        if missing:
            raise TierPlanError(f"{source}: plan is missing layer(s) {missing}")

    for il in sorted(layers_by_id):
        _check_unknown_fields(
            layers_by_id[il], frozenset(PROJECTIONS), f"layer {il}", warnings
        )

    palette_raw = data.get("palette")
    if major != 4:
        if palette_raw is None:
            raise TierPlanError(
                f"{source}: missing required 'palette'; v3/v2 plans need one type per projection per tier"
            )
        if not isinstance(palette_raw, dict):
            raise TierPlanError(f"{source}: 'palette' must be an object keyed by projection")
        _check_unknown_fields(
            palette_raw, frozenset(PROJECTIONS), "palette", warnings
        )
    elif palette_raw is not None:
        # v4 carries per-expert types directly; an optional legacy palette is ignored.
        if not isinstance(palette_raw, dict):
            raise TierPlanError(f"{source}: 'palette' must be an object keyed by projection")
        _warn(warnings, f"{source}: v4 plan's top-level 'palette' is ignored; types are per-router")
        _check_unknown_fields(palette_raw, frozenset(PROJECTIONS), "palette (ignored in v4)", warnings)

    layers: dict[int, dict[str, TierProjection]] = {}
    for il in sorted(layers_by_id):
        raw_layer = layers_by_id[il]
        layer: dict[str, TierProjection] = {}
        for proj in PROJECTIONS:
            if proj not in raw_layer:
                raise TierPlanError(f"layer {il}: missing required projection {proj!r}")
            raw_projection = raw_layer[proj]
            if not isinstance(raw_projection, dict):
                raise TierPlanError(f"layer {il} {proj}: value must be an object")
            _check_unknown_fields(
                raw_projection, projection_keys, f"layer {il} {proj}", warnings
            )
            if major == 3:
                if "order" not in raw_projection:
                    raise TierPlanError(f"layer {il} {proj}: missing required field 'order'")
                if "cuts" not in raw_projection:
                    raise TierPlanError(f"layer {il} {proj}: missing required field 'cuts'")
                order = _parse_order(raw_projection["order"], il, proj, n_expert)
                cuts = _parse_cuts(raw_projection["cuts"], il, proj, n_expert)
                palette = _parse_palette(palette_raw, il, proj, len(cuts) - 1, warnings)
            elif major == 4:
                if "types" not in raw_projection:
                    raise TierPlanError(f"layer {il} {proj}: missing required v4 field 'types'")
                order, cuts, palette = _normalize_v4_types(
                    raw_projection["types"], raw_projection.get("order"), il, proj, n_expert
                )
            else:
                if "tiers" not in raw_projection:
                    raise TierPlanError(f"layer {il} {proj}: missing required v2 field 'tiers'")
                order, cuts = _normalize_v2_tiers(raw_projection["tiers"], il, proj, n_expert)
                palette = _parse_palette(palette_raw, il, proj, len(cuts) - 1, warnings)
            layer[proj] = TierProjection(name=proj, order=order, cuts=cuts, palette=palette)
        layers[il] = layer

    if bank_dims is not None:
        _check_bank_dims(layers, bank_dims)

    digest = _canonical_digest(n_expert, layers, FORMAT_V4 if fmt == FORMAT_V4 else FORMAT_V3)
    return TierPlan(
        source_format=fmt,
        n_expert=n_expert,
        layers=layers,
        warnings=tuple(warnings),
        digest=digest,
    )


def load_tier_plan(
    path: Path | str,
    *,
    expected_n_expert: int | None = None,
    expected_layer_count: int | None = None,
    bank_dims: Mapping[str, tuple[int, int]] | None = None,
) -> TierPlan:
    """Read, validate and normalize a tier-plan JSON file."""
    path = Path(path)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise TierPlanError(f"cannot read tier plan {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise TierPlanError(f"tier plan {path} is not valid JSON: {exc}") from exc
    return parse_tier_plan(
        data,
        expected_n_expert=expected_n_expert,
        expected_layer_count=expected_layer_count,
        bank_dims=bank_dims,
        source=str(path),
    )


def format_validation_report(
    plan: TierPlan,
    *,
    path: Path | str | None = None,
    bank_dims: Mapping[str, tuple[int, int]] | None = None,
) -> str:
    """Human-readable dry-run output; this function writes no files."""
    lines: list[str] = []
    if path is not None:
        lines.append(f"tier plan: {path}")
    if plan.source_format == plan.normalized_format:
        lines.append(f"format: {plan.source_format} (major {plan.major})")
    else:
        lines.append(
            f"format: {plan.source_format} -> {plan.normalized_format} "
            f"(major {plan.major}, normalized)"
        )
    lines.append(f"n_expert: {plan.n_expert}")
    lines.append(f"layers: {len(plan.layers)}")
    lines.append(f"recipe: {plan.recipe}")
    for warning in plan.warnings:
        lines.append(f"warning: {warning}")

    for il, proj, tier_plan in plan.iter_projections():
        line = (
            f"layer {il} {proj}: K={tier_plan.n_tiers} "
            f"cuts={list(tier_plan.cuts)} counts={list(tier_plan.counts)} "
            f"palette={list(tier_plan.palette)}"
        )
        if bank_dims is not None:
            line += f" bytes={tier_plan.total_bytes(bank_dims[proj])}"
        perm = tier_plan.perm
        perm_ok = sorted(perm) == list(range(plan.n_expert))
        line += f" perm={'ok' if perm_ok else 'BAD'}"
        lines.append(line)
        if bank_dims is not None:
            for tier in range(tier_plan.n_tiers):
                ne0, ne1 = bank_dims[proj]
                lines.append(
                    f"  tier {tier}: count={tier_plan.counts[tier]} "
                    f"type={tier_plan.palette[tier]} "
                    f"ne=[{ne0}, {ne1}, {tier_plan.counts[tier]}] "
                    f"bytes={tier_plan.tier_bytes(bank_dims[proj], tier)}"
                )
    lines.append("validation: ok")
    return "\n".join(lines)
