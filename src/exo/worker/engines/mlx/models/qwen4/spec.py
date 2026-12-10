from exo.worker.engines.mlx.models.spec import EosRule, FamilySpec

SPEC = FamilySpec(
    name="qwen4",
    model_types=frozenset({"qwen4_moe"}),
    tensor_parallel_architectures=frozenset({"Qwen4MoeForConditionalGeneration"}),
    # Qwen4 MoE's vision tower (vision config model_type qwen4_moe_vision) is Qwen3.5's,
    # which mlx-vlm has; it has no qwen4_moe module.
    mlx_vlm_model_type_aliases=(("qwen4_moe", "qwen3_5"),),
    eos_rules=(
        # 248046 (<|im_end|>), 248044 (<|endoftext|>), as Qwen3.5's
        EosRule(("qwen4-", "qwen-4-"), (248046, 248044)),
    ),
)
