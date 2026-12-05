"""qwen4exp GGUF tensor names: the converter's separate leaves, and the later layout that stores some pairs as one tensor."""

from freetoken.models.qwen4_exp.gguf import to_gguf

L = "model.language_model.layers.7."
SEPARATE = {f"blk.7.{n}.weight": 8 for n in ("attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "hc_attn_down", "hc_attn_inject", "hc_ffn_down", "hc_ffn_inject")}
PAIRED = {f"blk.7.{n}.weight": 8 for n in ("attn_qkv_gate", "ssm_beta_alpha", "hc_attn_down_inject", "hc_ffn_down_inject")}


def test_separate_leaves():
    assert to_gguf(L + "linear_attn.in_proj_qkv", SEPARATE) == ("blk.7.attn_qkv",)
    assert to_gguf(L + "linear_attn.in_proj_z", SEPARATE) == ("blk.7.attn_gate",)
    assert to_gguf(L + "linear_attn.in_proj_a", SEPARATE) == ("blk.7.ssm_alpha",)
    assert to_gguf(L + "mlp_hyper_connection.block_inject_weight", SEPARATE) == ("blk.7.hc_ffn_inject",)


def test_paired_leaves_name_the_shared_tensor():
    for leaf, tensor in (
        ("linear_attn.in_proj_qkv", "attn_qkv_gate"),
        ("linear_attn.in_proj_z", "attn_qkv_gate"),
        ("linear_attn.in_proj_b", "ssm_beta_alpha"),
        ("linear_attn.in_proj_a", "ssm_beta_alpha"),
        ("attn_hyper_connection.input_mix_weight_down", "hc_attn_down_inject"),
        ("attn_hyper_connection.block_inject_weight", "hc_attn_down_inject"),
        ("mlp_hyper_connection.input_mix_weight_down", "hc_ffn_down_inject"),
        ("mlp_hyper_connection.block_inject_weight", "hc_ffn_down_inject"),
    ):
        assert to_gguf(L + leaf, PAIRED) == (f"blk.7.{tensor}",)


def test_mtp_layer_is_the_nextn_block():
    tensors = {**PAIRED, "blk.40.nextn.eh_proj.weight": 8, "blk.40.ffn_gate_exps.weight": 8}
    assert to_gguf("mtp.layers.0.mlp.experts.0.gate_proj", tensors) == ("blk.40.ffn_gate_exps",)
    assert to_gguf("mtp.layers.0.self_attn.q_proj", tensors) == ("blk.40.attn_q",)
    assert to_gguf("mtp.layers.0.mlp.experts.0.gate_proj", PAIRED) == ()


def test_unpaired_leaves_unchanged():
    assert to_gguf(L + "linear_attn.out_proj", PAIRED) == ("blk.7.ssm_out",)
    assert to_gguf(L + "mlp.experts.0.down_proj", PAIRED) == ("blk.7.ffn_down_exps",)
    assert to_gguf("lm_head", PAIRED) == ("output",)
