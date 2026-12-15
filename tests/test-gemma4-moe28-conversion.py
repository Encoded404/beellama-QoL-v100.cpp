import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gguf-py"))

import gguf
from conversion import get_model_class
from conversion.gemma import Gemma4Moe28Model, Gemma4Model

N_EMBD = 8
N_FF = 6
N_EXPERT = 2
EXP_WIDTH = 3


def make_model(*, top_k=[1, 2], weight_scale=2.0, n_expert=N_EXPERT,
               gating="softmax") -> Gemma4Moe28Model:
    model = Gemma4Moe28Model.__new__(Gemma4Moe28Model)
    model.gguf_writer = gguf.GGUFWriter(
        path=None, arch=gguf.MODEL_ARCH_NAMES[model.model_arch]
    )
    model.hparams = {
        "num_hidden_layers": 2,
        "hidden_size": N_EMBD,
        "intermediate_size": N_FF,
        "num_experts": n_expert,
        "num_experts_per_tok": top_k,
        "expert_intermediate_size": EXP_WIDTH,
        "head_dim": 4,
    }
    if weight_scale is not None:
        model.hparams["weight_scale"] = weight_scale
    if gating is not None:
        model.hparams["expert_gating"] = gating
    model.block_count = 2
    model.tensor_map = gguf.get_tensor_name_map(model.model_arch, model.block_count)
    model._bank_parts = {}
    # scaffolding ModelBase.__init__ normally provides; these tests build the object
    # directly so they do not need a checkpoint on disk
    model.fuse_gate_up_exps = False
    model.fuse_qkv = False
    model._gate_exp_buffer = {}
    model._up_exp_buffer = {}
    model._q_buffer = {}
    model._k_buffer = {}
    model._v_buffer = {}
    model._q_bias_buffer = {}
    model._k_bias_buffer = {}
    model._v_bias_buffer = {}
    model._fusable_qkv_weight_layers = set()
    model._fusable_qkv_bias_layers = set()
    return model


def metadata(model: Gemma4Moe28Model) -> dict:
    """Scalar values of the writer's metadata, keyed by GGUF name."""
    return {k: v.value for k, v in model.gguf_writer.kv_data[0].items()}


def expert_tensor(model: Gemma4Moe28Model, il: int, e: int, proj: str, shape) -> torch.Tensor:
    """One expert's projection, in the checkpoint's [out, in] order."""
    g = torch.Generator().manual_seed(1000 * il + 10 * e + len(proj))
    return torch.rand(shape, generator=g, dtype=torch.float32)


def feed_every_expert(model: Gemma4Moe28Model, il: int, proj: str, out_dim: int):
    """Feed all experts of one projection and return what modify_tensors yielded."""
    shape = (EXP_WIDTH, N_EMBD) if proj != "down_proj" else (N_EMBD, EXP_WIDTH)
    yields = []
    for e in range(N_EXPERT):
        name = f"model.layers.{il}.mlp.experts.{e}.{proj}.weight"
        yields.extend(model.modify_tensors(expert_tensor(model, il, e, proj, shape), name, il))
    return yields


def test_metadata_uses_per_layer_k_and_weight_scale() -> None:
    model = make_model(top_k=[1, 2], weight_scale=2.0)

    # the gemma4 parameters themselves are exercised elsewhere; only the routing
    # metadata is under test here
    with patch.object(Gemma4Model, "set_gguf_parameters", lambda self: None):
        model.set_gguf_parameters()

    md = metadata(model)
    arch = gguf.MODEL_ARCH_NAMES[model.model_arch]
    assert md[f"{arch}.expert_count"] == N_EXPERT
    assert list(md[f"{arch}.expert_used_count"]) == [1, 2]
    assert md[f"{arch}.expert_feed_forward_length"] == EXP_WIDTH
    assert md[f"{arch}.expert_weights_scale"] == 2.0
    assert md[f"{arch}.expert_gating_func"] == gguf.ExpertGatingFuncType.SOFTMAX


def test_weight_scale_falls_back_to_expert_count() -> None:
    model = make_model(weight_scale=None)

    with patch.object(Gemma4Model, "set_gguf_parameters", lambda self: None):
        model.set_gguf_parameters()

    arch = gguf.MODEL_ARCH_NAMES[model.model_arch]
    assert metadata(model)[f"{arch}.expert_weights_scale"] == float(N_EXPERT)


def test_sum_gating_writes_no_mixture_scale() -> None:
    model = make_model(top_k=[1, 2], weight_scale=None, gating="sum")

    with patch.object(Gemma4Model, "set_gguf_parameters", lambda self: None):
        model.set_gguf_parameters()

    md = metadata(model)
    arch = gguf.MODEL_ARCH_NAMES[model.model_arch]
    assert md[f"{arch}.expert_gating_func"] == gguf.ExpertGatingFuncType.SUM
    # the unit-weight sum has nothing to scale, so the key must not be written at all
    assert f"{arch}.expert_weights_scale" not in md
    assert list(md[f"{arch}.expert_used_count"]) == [1, 2]


def test_sum_gating_rejects_a_mixture_scale() -> None:
    # C = 28 with a unit-weight sum is self-contradictory; the loader rejects it, so the
    # converter must refuse to write it
    model = make_model(weight_scale=float(N_EXPERT), gating="sum")
    with patch.object(Gemma4Model, "set_gguf_parameters", lambda self: None):
        try:
            model.set_gguf_parameters()
        except ValueError as exc:
            assert "takes no mixture scale" in str(exc)
        else:
            raise AssertionError("sum gating accepted a mixture scale")


def test_missing_gating_is_an_error() -> None:
    # the two gating functions are different models and the weights do not reveal which
    # one a checkpoint was trained for
    model = make_model(gating=None)
    with patch.object(Gemma4Model, "set_gguf_parameters", lambda self: None):
        try:
            model.set_gguf_parameters()
        except ValueError as exc:
            assert "expert_gating" in str(exc)
        else:
            raise AssertionError("conversion accepted a checkpoint with no gating mode")


def test_unknown_gating_is_an_error() -> None:
    model = make_model(gating="softmax2")
    with patch.object(Gemma4Model, "set_gguf_parameters", lambda self: None):
        try:
            model.set_gguf_parameters()
        except ValueError as exc:
            assert "expert_gating" in str(exc)
        else:
            raise AssertionError("conversion accepted an unknown gating mode")


def test_hf_architecture_resolves_through_the_converter_entry_point() -> None:
    # @ModelBase.register alone is not enough: get_model_class dispatches through
    # TEXT_MODEL_MAP first and raises NotImplementedError without ever consulting the
    # registry, so a mapping gap makes the class unreachable for every conversion
    assert get_model_class("Gemma4Moe28ForCausalLM") is Gemma4Moe28Model


def test_experts_are_stacked_in_order_and_only_on_the_last_one() -> None:
    model = make_model()
    shape = (EXP_WIDTH, N_EMBD)

    for e in range(N_EXPERT - 1):
        name = f"model.layers.1.mlp.experts.{e}.gate_proj.weight"
        assert list(model.modify_tensors(expert_tensor(model, 1, e, "gate_proj", shape), name, 1)) == []

    last = expert_tensor(model, 1, N_EXPERT - 1, "gate_proj", shape)
    out = list(model.modify_tensors(last, f"model.layers.1.mlp.experts.{N_EXPERT - 1}.gate_proj.weight", 1))
    assert len(out) == 1
    name, bank = out[0]
    assert name == "blk.1.ffn_gate_exps.weight"
    # [n_expert, out, in]; gguf-py reverses this to {in, out, n_expert}
    assert tuple(bank.shape) == (N_EXPERT, EXP_WIDTH, N_EMBD)
    assert torch.equal(bank[N_EXPERT - 1], last)
    assert (1, "gate_proj") not in model._bank_parts


def test_all_three_projections_are_emitted() -> None:
    model = make_model()
    expected = {
        "gate_proj": "blk.0.ffn_gate_exps.weight",
        "up_proj":   "blk.0.ffn_up_exps.weight",
        "down_proj": "blk.0.ffn_down_exps.weight",
    }
    for proj, want in expected.items():
        out = feed_every_expert(model, 0, proj, EXP_WIDTH)
        assert [n for n, _ in out] == [want]
        assert tuple(out[0][1].shape) == (
            N_EXPERT,
            N_EMBD if proj == "down_proj" else EXP_WIDTH,
            EXP_WIDTH if proj == "down_proj" else N_EMBD,
        )


def test_norms_map_to_the_gemma4_names() -> None:
    # the arch tensor list must claim pre_feedforward_layernorm (FFN_PRE_NORM) without
    # stealing post_attention_layernorm from ATTN_POST_NORM
    model = make_model()
    expected = {
        "model.layers.0.input_layernorm.weight":            "blk.0.attn_norm.weight",
        "model.layers.0.post_attention_layernorm.weight":   "blk.0.post_attention_norm.weight",
        "model.layers.0.pre_feedforward_layernorm.weight":  "blk.0.ffn_norm.weight",
        "model.layers.0.post_feedforward_layernorm.weight": "blk.0.post_ffw_norm.weight",
    }
    for hf_name, want in expected.items():
        out = list(model.modify_tensors(torch.ones(N_EMBD), hf_name, 0))
        assert [n for n, _ in out] == [want], (hf_name, out)


def test_router_bias_becomes_the_gate_bias() -> None:
    model = make_model()
    bias = torch.zeros(N_EXPERT)
    out = list(model.modify_tensors(bias, "model.layers.0.mlp.router.router_bias", 0))
    assert [(n, tuple(t.shape)) for n, t in out] == [("blk.0.ffn_gate_inp.bias", (N_EXPERT,))]


def test_router_weight_maps_to_the_gate() -> None:
    model = make_model()
    w = torch.zeros(N_EXPERT, N_EMBD)
    out = list(model.modify_tensors(w, "model.layers.0.mlp.router.gate.weight", 0))
    assert [n for n, _ in out] == ["blk.0.ffn_gate_inp.weight"]


def test_dense_ffn_is_rejected_instead_of_silently_exported() -> None:
    model = make_model()
    w = torch.zeros(N_FF, N_EMBD)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        try:
            list(model.modify_tensors(w, f"model.layers.0.mlp.{proj}.weight", 0))
        except ValueError:
            continue
        raise AssertionError(f"dense {proj} was accepted; it must not reach the file")


def test_router_and_per_expert_scales_are_rejected() -> None:
    model = make_model()
    for name in ("model.layers.0.mlp.router.scale", "model.layers.0.mlp.router.per_expert_scale"):
        try:
            list(model.modify_tensors(torch.zeros(N_EMBD), name, 0))
        except ValueError:
            continue
        raise AssertionError(f"{name} was accepted; gemma4-moe28 has no such tensor")


def test_missing_k_is_an_error() -> None:
    model = make_model()
    del model.hparams["num_experts_per_tok"]
    try:
        model._top_k()
    except ValueError:
        return
    raise AssertionError("a config without k must not fall back to a guess")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
