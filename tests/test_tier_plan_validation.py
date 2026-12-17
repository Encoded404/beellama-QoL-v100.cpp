#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for the external expert tier-plan contract (beellama.expert-tiers.v3).

The validator lives in ``conversion/expert_tiers.py`` and deliberately needs
neither torch nor a checkpoint, so this test only needs Python + gguf-py.  The
fixtures are static JSON under ``tests/tier-plan/``; malformed sub-cases that
differ by one field are mutated in memory to keep the fixture set small.

Nothing here plans or assigns experts, and nothing measures quality: the plan
is produced by the external model-build pipeline, this repo validates it.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "tier-plan"

sys.path.insert(0, str(ROOT / "gguf-py"))

# Import the module by path: conversion/__init__.py imports every model and
# therefore torch/transformers, which this validation test must not require.
_SPEC = importlib.util.spec_from_file_location(
    "beellama_expert_tiers", ROOT / "conversion" / "expert_tiers.py")
tiers = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = tiers
_SPEC.loader.exec_module(tiers)

N_EXPERT = 6
N_LAYERS = 2
BANK_DIMS = {
    "gate": (512, 256),
    "up":   (512, 256),
    "down": (256, 512),
}


def read_fixture(name: str) -> dict:
    with open(FIXTURES / name, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_fixture(
    name: str,
    *,
    expected_n_expert: int | None = N_EXPERT,
    expected_layer_count: int | None = N_LAYERS,
    bank_dims: dict[str, tuple[int, int]] | None = BANK_DIMS,
) -> tiers.TierPlan:
    return tiers.load_tier_plan(
        FIXTURES / name,
        expected_n_expert=expected_n_expert,
        expected_layer_count=expected_layer_count,
        bank_dims=bank_dims,
    )


class ValidPlanTests(unittest.TestCase):
    def test_v3_normalizes_independent_projections(self) -> None:
        plan = load_fixture("valid-v3.json")

        self.assertEqual(plan.source_format, tiers.FORMAT_V3)
        self.assertEqual(plan.n_expert, N_EXPERT)
        self.assertEqual(sorted(plan.layers), [0, 1])
        self.assertTrue(plan.recipe.startswith("v3:"))
        self.assertEqual(len(plan.recipe), len("v3:") + 64)
        self.assertEqual(plan.warnings, ())

        expected = {
            (0, "gate"): ([3, 0, 5, 2, 4, 1], [0, 2, 4, 6], [2, 2, 2],
                          ["q4_k", "iq3_xxs", "iq2_s"]),
            (0, "up"):   ([1, 4, 0, 3, 5, 2], [0, 3, 6], [3, 3],
                          ["q4_k", "iq3_xxs"]),
            (0, "down"): ([5, 2, 4, 0, 3, 1], [0, 2, 5, 6], [2, 3, 1],
                          ["q4_k", "iq3_xxs", "iq2_s"]),
            (1, "gate"): ([0, 4, 2, 5, 1, 3], [0, 1, 4, 6], [1, 3, 2],
                          ["q4_k", "iq3_xxs", "iq2_s"]),
            (1, "up"):   ([2, 5, 3, 0, 4, 1], [0, 2, 6], [2, 4],
                          ["q4_k", "iq3_xxs"]),
            (1, "down"): ([1, 3, 0, 5, 2, 4], [0, 2, 4, 6], [2, 2, 2],
                          ["q4_k", "iq3_xxs", "iq2_s"]),
        }
        for (il, proj), (order, cuts, counts, palette) in expected.items():
            with self.subTest(layer=il, projection=proj):
                projection = plan.projection(il, proj)
                self.assertEqual(list(projection.order), order)
                self.assertEqual(list(projection.cuts), cuts)
                self.assertEqual(list(projection.counts), counts)
                self.assertEqual(list(projection.palette), palette)
                self.assertEqual(projection.n_tiers, len(counts))
                # every projection has its own inverse, and it is a bijection
                perm = projection.perm
                self.assertEqual(sorted(perm), list(range(N_EXPERT)))
                for slot, expert in enumerate(order):
                    self.assertEqual(perm[expert], slot)

        # 3 + 2 + 3 + 3 + 2 + 3 = 16 experts over the two layers, each once
        for il in range(N_LAYERS):
            for proj in tiers.PROJECTIONS:
                projection = plan.projection(il, proj)
                self.assertEqual(sum(projection.counts), N_EXPERT)

    def test_v4_per_expert_types_group_into_banks(self) -> None:
        types = ["q4_K", "iq2_s", "q4_K", "iq3_xxs", "q4_K", "iq2_s"]
        layers = {}
        for il in range(N_LAYERS):
            layers[str(il)] = {
                proj: {"types": list(types)} for proj in tiers.PROJECTIONS
            }
        data = {"format": tiers.FORMAT_V4, "n_expert": N_EXPERT, "layers": layers}
        plan = tiers.parse_tier_plan(
            data, expected_n_expert=N_EXPERT, expected_layer_count=N_LAYERS, bank_dims=BANK_DIMS)
        self.assertEqual(plan.source_format, tiers.FORMAT_V4)
        self.assertEqual(plan.major, 4)
        self.assertTrue(plan.recipe.startswith("v4:"))
        gate = plan.projection(0, "gate")
        # banks are first-occurrence type order: q4_k, iq2_s, iq3_xxs
        self.assertEqual(list(gate.palette), ["q4_k", "iq2_s", "iq3_xxs"])
        self.assertEqual(list(gate.cuts), [0, 3, 5, 6])
        self.assertEqual(list(gate.counts), [3, 2, 1])
        self.assertEqual(list(gate.order), [0, 2, 4, 1, 5, 3])
        self.assertEqual(list(gate.types_by_router()), [t.lower() for t in types])
        report = plan.to_report()
        self.assertEqual(report["layers"]["0"]["gate"]["types"], [t.lower() for t in types])

    def test_v4_order_controls_order_within_each_bank(self) -> None:
        types = ["q4_K", "iq2_s", "q4_K", "iq3_xxs", "q4_K", "iq2_s"]
        order = [4, 0, 2, 5, 1, 3]
        layers = {
            "0": {proj: {"types": list(types), "order": order} for proj in tiers.PROJECTIONS},
        }
        data = {"format": tiers.FORMAT_V4, "n_expert": N_EXPERT, "layers": layers}
        plan = tiers.parse_tier_plan(data, expected_n_expert=N_EXPERT, expected_layer_count=1)
        gate = plan.projection(0, "gate")
        self.assertEqual(list(gate.order), [4, 0, 2, 5, 1, 3])
        self.assertEqual(list(gate.palette), ["q4_k", "iq2_s", "iq3_xxs"])

    def test_v4_requires_types(self) -> None:
        data = {
            "format": tiers.FORMAT_V4,
            "n_expert": N_EXPERT,
            "layers": {"0": {proj: {} for proj in tiers.PROJECTIONS}},
        }
        with self.assertRaises(tiers.TierPlanError) as raised:
            tiers.parse_tier_plan(data, expected_n_expert=N_EXPERT, expected_layer_count=1)
        self.assertIn("missing required v4 field 'types'", str(raised.exception))

    def test_v4_error_paths_and_palette_warning(self) -> None:
        base_layers = lambda types, **extra: {
            "0": {proj: {"types": list(types), **extra} for proj in tiers.PROJECTIONS},
        }
        good = ["q4_K"] * N_EXPERT

        bad_len = base_layers(good[: N_EXPERT - 1])
        with self.assertRaises(tiers.TierPlanError) as raised:
            tiers.parse_tier_plan({"format": tiers.FORMAT_V4, "n_expert": N_EXPERT, "layers": bad_len},
                                  expected_n_expert=N_EXPERT, expected_layer_count=1)
        self.assertIn("expected 6", str(raised.exception))

        bad_type = base_layers(good)
        bad_type["0"]["gate"]["types"][2] = "bogus"
        with self.assertRaises(tiers.TierPlanError) as raised:
            tiers.parse_tier_plan({"format": tiers.FORMAT_V4, "n_expert": N_EXPERT, "layers": bad_type},
                                  expected_n_expert=N_EXPERT, expected_layer_count=1)
        self.assertIn("layer 0 gate", str(raised.exception))
        self.assertIn("unknown quantization type", str(raised.exception))

        bad_order = base_layers(good, order=[0, 1, 2, 3, 4, 4])
        with self.assertRaises(tiers.TierPlanError) as raised:
            tiers.parse_tier_plan({"format": tiers.FORMAT_V4, "n_expert": N_EXPERT, "layers": bad_order},
                                  expected_n_expert=N_EXPERT, expected_layer_count=1)
        self.assertIn("bijection", str(raised.exception))

        many = ["q4_K", "q4_0", "q4_1", "q5_0", "q5_1", "q6_K", "q8_0", "iq2_s", "iq3_xxs"]
        data = {"format": tiers.FORMAT_V4, "n_expert": len(many),
                "layers": {"0": {proj: {"types": list(many)} for proj in tiers.PROJECTIONS}}}
        with self.assertRaises(tiers.TierPlanError) as raised:
            tiers.parse_tier_plan(data, expected_n_expert=len(many), expected_layer_count=1)
        self.assertIn("maximum of 8", str(raised.exception))

        data = {"format": tiers.FORMAT_V4, "n_expert": N_EXPERT,
                "layers": base_layers(good), "palette": {"gate": ["bogus"], "extra": 1}}
        plan = tiers.parse_tier_plan(data, expected_n_expert=N_EXPERT, expected_layer_count=1)
        self.assertTrue(any("palette" in w and "ignored" in w for w in plan.warnings))

    def test_v4_normalized_layout_matches_equivalent_v3(self) -> None:
        types = ["q4_K", "iq2_s", "q4_K", "iq3_xxs", "q4_K", "iq2_s"]
        order = [1, 5, 3, 0, 4, 2]  # interleaved: bank order must stay first-occurrence
        v4 = {
            "format": tiers.FORMAT_V4,
            "n_expert": N_EXPERT,
            "layers": {"0": {proj: {"types": list(types), "order": order} for proj in tiers.PROJECTIONS}},
        }
        p4 = tiers.parse_tier_plan(v4, expected_n_expert=N_EXPERT, expected_layer_count=1)
        v3 = {"format": tiers.FORMAT_V3, "n_expert": N_EXPERT, "layers": {"0": {}}}
        for proj in tiers.PROJECTIONS:
            tp = p4.projection(0, proj)
            v3["layers"]["0"][proj] = {"order": list(tp.order), "cuts": list(tp.cuts)}
        v3["palette"] = {proj: list(p4.projection(0, proj).palette) for proj in tiers.PROJECTIONS}
        p3 = tiers.parse_tier_plan(v3, expected_n_expert=N_EXPERT, expected_layer_count=1)
        for proj in tiers.PROJECTIONS:
            a, b = p4.projection(0, proj), p3.projection(0, proj)
            self.assertEqual(list(a.order), list(b.order))
            self.assertEqual(list(a.cuts), list(b.cuts))
            self.assertEqual(list(a.palette), list(b.palette))
        self.assertNotEqual(p4.recipe, p3.recipe)
        self.assertTrue(p4.recipe.startswith("v4:"))
        self.assertTrue(p3.recipe.startswith("v3:"))

    def test_banks_are_independently_ordered(self) -> None:
        plan = load_fixture("valid-v3.json")
        gate = plan.projection(0, "gate").perm
        up = plan.projection(0, "up").perm
        down = plan.projection(0, "down").perm
        self.assertEqual(list(gate), [1, 5, 3, 0, 4, 2])
        self.assertNotEqual(gate, up)
        self.assertNotEqual(up, down)
        self.assertNotEqual(gate, down)

    def test_masked_tables_are_router_order_indexed(self) -> None:
        gate = load_fixture("valid-v3.json").projection(0, "gate")

        maps, masks = gate.masked_tables(0)
        # order [3,0,5,2,4,1], cuts [0,2,4,6]; slots 0..1 hold experts 3,0
        self.assertEqual(maps, [1, 0, 0, 0, 0, 0])
        self.assertEqual(masks, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0])

        maps, masks = gate.masked_tables(1)
        # slots 2..3 hold experts 5,2
        self.assertEqual(maps, [0, 0, 1, 0, 0, 0])
        self.assertEqual(masks, [0.0, 0.0, 1.0, 0.0, 0.0, 1.0])

        maps, masks = gate.masked_tables(2)
        # slots 4..5 hold experts 4,1
        self.assertEqual(maps, [0, 1, 0, 0, 0, 0])
        self.assertEqual(masks, [0.0, 1.0, 0.0, 0.0, 1.0, 0.0])

        for tier in range(gate.n_tiers):
            maps, masks = gate.masked_tables(tier)
            self.assertEqual(len(maps), N_EXPERT)
            self.assertEqual(len(masks), N_EXPERT)
            self.assertTrue(all(isinstance(value, int) for value in maps))
            self.assertEqual(sum(masks), float(gate.counts[tier]))
            self.assertTrue(all(value in (0.0, 1.0) for value in masks))

    def test_v2_tiers_normalize_to_the_same_plan(self) -> None:
        v3 = load_fixture("valid-v3.json")
        v2 = load_fixture("valid-v2.json")

        self.assertEqual(v2.source_format, tiers.FORMAT_V2)
        self.assertEqual(v2.normalized_format, tiers.FORMAT_V3)
        self.assertEqual(v2.n_expert, v3.n_expert)
        self.assertEqual(v2.recipe, v3.recipe)
        self.assertEqual(sorted(v2.layers), sorted(v3.layers))
        for il, proj, projection in v3.iter_projections():
            normalized = v2.projection(il, proj)
            self.assertEqual(normalized.order, projection.order)
            self.assertEqual(normalized.cuts, projection.cuts)
            self.assertEqual(normalized.palette, projection.palette)
            self.assertEqual(normalized.perm, projection.perm)

    def test_recipe_hash_is_stable_and_plan_sensitive(self) -> None:
        plan = load_fixture("valid-v3.json")
        self.assertEqual(plan.recipe, load_fixture("valid-v3.json").recipe)

        data = read_fixture("valid-v3.json")
        data["layers"]["0"]["gate"]["order"] = [3, 0, 5, 2, 1, 4]
        changed = tiers.parse_tier_plan(
            data,
            expected_n_expert=N_EXPERT,
            expected_layer_count=N_LAYERS,
            bank_dims=BANK_DIMS,
        )
        self.assertNotEqual(changed.recipe, plan.recipe)

    def test_k_family_types_are_known(self) -> None:
        known = set(tiers.known_quant_types())
        for name in ("q4_k", "iq2_s", "iq3_xxs"):
            self.assertIn(name, known)
        self.assertEqual(tiers.normalize_quant_type("Q4_K"), "q4_k")
        self.assertEqual(tiers.normalize_quant_type(" IQ3_XXS "), "iq3_xxs")

    def test_block_size_divides_the_bank_ne0(self) -> None:
        # 512 and 256 are both multiples of the 256-element K-family block
        plan = load_fixture("valid-v3.json")
        for _il, proj, projection in plan.iter_projections():
            block = tiers._QUANT_TRAITS[projection.palette[0]][0]
            self.assertEqual(BANK_DIMS[proj][0] % block, 0)

    def test_bytes_report_uses_the_quant_type_traits(self) -> None:
        plan = load_fixture("valid-v3.json")
        gate = plan.projection(0, "gate")
        # ne0 * ne1 * count / block * type_size, q4_K has a 256-element block
        block, type_size = tiers._QUANT_TRAITS["q4_k"]
        expected_first = 512 * 256 * 2 // block * type_size
        self.assertEqual(gate.tier_bytes(BANK_DIMS["gate"], 0), expected_first)
        self.assertEqual(
            gate.total_bytes(BANK_DIMS["gate"]),
            sum(gate.tier_bytes(BANK_DIMS["gate"], tier) for tier in range(gate.n_tiers)),
        )


class DryRunReportTests(unittest.TestCase):
    def test_report_has_k_cuts_counts_bytes_and_perm_check(self) -> None:
        plan = load_fixture("valid-v3.json")
        report = tiers.format_validation_report(
            plan, path=FIXTURES / "valid-v3.json", bank_dims=BANK_DIMS)

        self.assertIn("layer 0 gate: K=3", report)
        self.assertIn("cuts=[0, 2, 4, 6]", report)
        self.assertIn("counts=[2, 2, 2]", report)
        self.assertIn("palette=['q4_k', 'iq3_xxs', 'iq2_s']", report)
        self.assertIn("bytes=", report)
        self.assertIn("perm=ok", report)
        self.assertIn("tier 0: count=2 type=q4_k", report)
        self.assertIn("validation: ok", report)
        self.assertNotIn("perm=BAD", report)

    def test_dry_run_writes_nothing(self) -> None:
        plan = load_fixture("valid-v3.json")
        with tempfile.TemporaryDirectory() as tmp:
            previous = os.getcwd()
            os.chdir(tmp)
            try:
                report = tiers.format_validation_report(
                    plan, path=FIXTURES / "valid-v3.json", bank_dims=BANK_DIMS)
                self.assertIn("validation: ok", report)
                self.assertEqual(list(Path(tmp).iterdir()), [])
            finally:
                os.chdir(previous)


class InvalidPlanTests(unittest.TestCase):
    def assert_invalid(
        self,
        name: str,
        needle: str,
        *,
        expected_n_expert: int | None = N_EXPERT,
        expected_layer_count: int | None = N_LAYERS,
        bank_dims: dict[str, tuple[int, int]] | None = BANK_DIMS,
    ) -> None:
        with self.assertRaises(tiers.TierPlanError) as raised:
            load_fixture(
                name,
                expected_n_expert=expected_n_expert,
                expected_layer_count=expected_layer_count,
                bank_dims=bank_dims,
            )
        self.assertIn(needle, str(raised.exception))

    def test_missing_palette(self) -> None:
        self.assert_invalid("missing-palette.json", "palette")

    def test_non_bijection_order(self) -> None:
        self.assert_invalid("non-bijection.json", "bijection")

    def test_bad_cuts(self) -> None:
        self.assert_invalid("bad-cuts.json", "strictly increasing")

    def test_too_many_tiers(self) -> None:
        self.assert_invalid("k-too-large.json", "maximum of 8",
                            expected_n_expert=9, expected_layer_count=1)

    def test_unknown_palette_type(self) -> None:
        self.assert_invalid("unknown-type.json", "unknown quantization type")

    def test_wrong_major(self) -> None:
        self.assert_invalid("wrong-major.json", "unsupported tier-plan format",
                            expected_layer_count=1)

    def test_v1_is_rejected(self) -> None:
        self.assert_invalid("v1.json", "v1")
        self.assert_invalid("v1.json", "not accepted")

    def test_palette_length_mismatch(self) -> None:
        self.assert_invalid("palette-length.json", "expected 3")

    def test_missing_projection(self) -> None:
        self.assert_invalid("missing-projection.json", "missing required projection")

    def test_missing_layer(self) -> None:
        self.assert_invalid("missing-layer.json", "missing layer")

    def test_n_expert_mismatch(self) -> None:
        self.assert_invalid("n-expert-mismatch.json", "plan declares n_expert=7")

    def test_block_size_must_divide_bank_ne0(self) -> None:
        self.assert_invalid(
            "block-mismatch.json", "does not divide the bank ne[0]",
            bank_dims={"gate": (512, 256), "up": (512, 256), "down": (250, 512)},
        )

    def test_unexpected_layer(self) -> None:
        self.assert_invalid("valid-v3.json", "unexpected layer",
                            expected_layer_count=1)


class MalformedFieldTests(unittest.TestCase):
    def parse(self, data: dict) -> tiers.TierPlan:
        return tiers.parse_tier_plan(
            data,
            expected_n_expert=N_EXPERT,
            expected_layer_count=N_LAYERS,
            bank_dims=BANK_DIMS,
        )

    def test_cut_boundaries(self) -> None:
        cases = {
            "start": ([1, 2, 4, 6], "start at 0"),
            "end": ([0, 2, 4, 5], "end at n_expert"),
            "empty-segment": ([0, 2, 2, 6], "strictly increasing"),
            "one-cut": ([0], "at least two"),
            "boolean": ([0, True, 4, 6], "non-integer"),
        }
        for label, (cuts, needle) in cases.items():
            with self.subTest(case=label):
                data = read_fixture("valid-v3.json")
                data["layers"]["0"]["gate"]["cuts"] = cuts
                with self.assertRaises(tiers.TierPlanError) as raised:
                    self.parse(data)
                self.assertIn(needle, str(raised.exception))

    def test_order_out_of_range(self) -> None:
        data = read_fixture("valid-v3.json")
        data["layers"]["0"]["gate"]["order"] = [3, 0, 5, 2, 4, 6]
        with self.assertRaises(tiers.TierPlanError) as raised:
            self.parse(data)
        self.assertIn("bijection", str(raised.exception))

    def test_missing_palette_projection(self) -> None:
        data = read_fixture("valid-v3.json")
        del data["palette"]["up"]
        with self.assertRaises(tiers.TierPlanError) as raised:
            self.parse(data)
        self.assertIn("missing projection 'up'", str(raised.exception))

    def test_missing_projection_field(self) -> None:
        data = read_fixture("valid-v3.json")
        del data["layers"]["0"]["gate"]["cuts"]
        with self.assertRaises(tiers.TierPlanError) as raised:
            self.parse(data)
        self.assertIn("missing required field 'cuts'", str(raised.exception))

    def test_malformed_v2_tiers(self) -> None:
        cases = {
            "empty": ([], "at least one tier"),
            "duplicate": ([[3, 0], [5, 2], [4, 1, 1]], "bijection"),
            "not-a-list": ("3,0,5,2,4,1", "array of expert-id arrays"),
            "empty-tier": ([[3, 0], [], [5, 2, 4, 1]], "non-empty"),
        }
        for label, (raw_tiers, needle) in cases.items():
            with self.subTest(case=label):
                data = read_fixture("valid-v2.json")
                data["layers"]["0"]["gate"]["tiers"] = raw_tiers
                with self.assertRaises(tiers.TierPlanError) as raised:
                    self.parse(data)
                self.assertIn(needle, str(raised.exception))

    def test_v2_too_many_tiers(self) -> None:
        n_expert = 9
        identity = list(range(n_expert))
        tiers_per_projection = [[expert] for expert in identity]
        data = {
            "format": tiers.FORMAT_V2,
            "n_expert": n_expert,
            "layers": {
                "0": {
                    "gate": {"tiers": tiers_per_projection},
                    "up": {"tiers": [identity]},
                    "down": {"tiers": [identity]},
                }
            },
            "palette": {
                "gate": ["q4_k"] * n_expert,
                "up": ["q4_k"],
                "down": ["q4_k"],
            },
        }
        with self.assertRaises(tiers.TierPlanError) as raised:
            tiers.parse_tier_plan(
                data, expected_n_expert=n_expert, expected_layer_count=1)
        self.assertIn("maximum of 8", str(raised.exception))


class UnknownOptionalFieldTests(unittest.TestCase):
    def test_unknown_optional_fields_warn_but_do_not_fail(self) -> None:
        plan = load_fixture(
            "unknown-optional.json",
            expected_n_expert=2,
            expected_layer_count=1,
            bank_dims={"gate": (512, 256), "up": (512, 256), "down": (256, 512)},
        )
        self.assertGreaterEqual(len(plan.warnings), 4)
        warnings = "\n".join(plan.warnings)
        for field in ("notes", "author", "note", "comment"):
            self.assertIn(field, warnings)
        # warnings do not change the normalized plan or its provenance
        self.assertTrue(plan.recipe.startswith("v3:"))

        report = tiers.format_validation_report(plan)
        self.assertIn("warning:", report)

    def test_optional_budget_metrics_source_are_accepted_silently(self) -> None:
        data = read_fixture("valid-v3.json")
        data["metrics"] = {"usage": "counts[e] / sum(counts)"}
        plan = tiers.parse_tier_plan(
            data,
            expected_n_expert=N_EXPERT,
            expected_layer_count=N_LAYERS,
            bank_dims=BANK_DIMS,
        )
        self.assertEqual(plan.warnings, ())


class SchemaSurfaceTests(unittest.TestCase):
    def test_missing_palette_is_required(self) -> None:
        data = read_fixture("valid-v3.json")
        del data["palette"]
        with self.assertRaises(tiers.TierPlanError) as raised:
            tiers.parse_tier_plan(
                data, expected_n_expert=N_EXPERT, expected_layer_count=N_LAYERS)
        self.assertIn("missing required 'palette'", str(raised.exception))

    def test_format_must_be_a_string(self) -> None:
        data = read_fixture("valid-v3.json")
        data["format"] = 3
        with self.assertRaises(tiers.TierPlanError) as raised:
            tiers.parse_tier_plan(data)
        self.assertIn("missing string field 'format'", str(raised.exception))

    def test_layers_must_be_contiguous(self) -> None:
        data = read_fixture("valid-v3.json")
        del data["layers"]["1"]
        data["layers"]["2"] = copy.deepcopy(data["layers"]["0"])
        with self.assertRaises(tiers.TierPlanError) as raised:
            tiers.parse_tier_plan(data, expected_n_expert=N_EXPERT)
        self.assertIn("missing layer", str(raised.exception))

    def test_report_uses_tensor_names_when_provided(self) -> None:
        plan = load_fixture("valid-v3.json")
        report = plan.to_report(
            bank_dims=BANK_DIMS,
            tensor_name=lambda il, proj, tier: (
                f"blk.{il}.ffn_{proj}_exps" + ("" if tier == 0 else f"_t{tier}") + ".weight"
            ),
        )
        gate = report["layers"]["0"]["gate"]
        self.assertEqual(gate["cuts"], [0, 2, 4, 6])
        self.assertEqual(gate["counts"], [2, 2, 2])
        self.assertEqual(gate["palette"], ["q4_k", "iq3_xxs", "iq2_s"])
        self.assertEqual(gate["tiers"][0]["tensor"], "blk.0.ffn_gate_exps.weight")
        self.assertEqual(gate["tiers"][1]["tensor"], "blk.0.ffn_gate_exps_t1.weight")
        self.assertIn("bytes", gate)
        self.assertEqual(report["recipe"], plan.recipe)


if __name__ == "__main__":
    unittest.main(verbosity=2)
