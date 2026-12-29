# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Standalone unit tests for jax.executor / MXFP8-NVFP4 Shardy / Green Context TE support."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AbstractMesh, AxisType, Mesh, PartitionSpec as P
from jax.experimental.custom_partitioning import SdyShardingRule

from transformer_engine.jax import sharding as te_sharding
from transformer_engine.jax.cpp_extensions import ep_overlap as te_ep_overlap
from transformer_engine.jax.cpp_extensions.gemm import CollectiveOp, GemmPrimitive
from transformer_engine.jax.cpp_extensions.quantization import BaseDBiasQuantizePrimitive
from transformer_engine.jax.moe import (
    RouterComputationInfo,
    ScoreFunction,
    _manual_route,
    moe as te_moe,
)
from transformer_engine.jax.quantize import (
    QuantizeLayout,
    ScaledTensor1x,
    ScalingMode,
)
from transformer_engine.jax.sharding import (
    MeshResource,
    global_mesh_resource,
    global_shard_guard,
)


def _assert_ascending_factors(mappings, need_rep):
    """Verify need_replication_factors appear in strictly ascending SdyShardingRule factor order."""
    order = {}
    for mp in mappings:
        for entry in mp:
            facs = entry if isinstance(entry, tuple) else (entry,)
            for fac in facs:
                if fac not in order:
                    order[fac] = len(order)
    idxs = [order[f] for f in need_rep]
    assert idxs == sorted(idxs) and len(idxs) == len(set(idxs)), (
        f"need_replication_factors {need_rep} not in strictly ascending order: {idxs}"
    )


@pytest.mark.parametrize(
    "mesh_shape",
    [
        {"fsdp": 16, "expert": 8},
        {"expert": 8, "fsdp": 16},
        {"dp": 2, "fsdp": 16, "expert": 8},
    ],
)
@pytest.mark.parametrize("mode", [ScalingMode.MXFP8_1D_SCALING, ScalingMode.NVFP4_1D_SCALING])
def test_scaling_mode_shardy_subaxis_order_independent(mesh_shape, mode):
    """Sub-axis decoupling in get_shardy_sharding_rules is order-independent and ascending."""
    mesh = SimpleNamespace(shape=mesh_shape, empty=False)
    block = 32 if mode == ScalingMode.MXFP8_1D_SCALING else 16
    # 224 scaling blocks: divisible by 16 and 8 individually, partial GCD under (16, 8)
    shape = (224 * block, 48 * block)
    rules = mode.get_shardy_sharding_rules(
        shape,
        unique_var="q",
        flatten_axis=-1,
        q_layout=QuantizeLayout.ROWWISE_COLWISE,
        mesh=mesh,
    )
    assert "q_x_1_rs_tail" in rules.need_replication_factors
    assert "q_x_0_cs_tail" in rules.need_replication_factors
    _assert_ascending_factors(
        (
            rules.input_spec,
            rules.rowwise_out_spec,
            rules.colwise_out_spec,
            rules.rowwise_scale_spec,
            rules.colwise_scale_spec,
        ),
        rules.need_replication_factors,
    )


@pytest.mark.parametrize(
    "mode,block",
    [(ScalingMode.MXFP8_1D_SCALING, 32), (ScalingMode.NVFP4_1D_SCALING, 16)],
)
def test_scaling_mode_shardy_2x_factor_order_and_single_block(mode, block):
    """2X non-decoupled quantization emits ascending (blocksize_y, blocksize_x) and guards ss==1."""
    mesh = SimpleNamespace(shape={"fsdp": 16, "expert": 8}, empty=False)
    # 128 blocks = 16 * 8 -> non-decoupled on both dims
    big = 128 * block
    rules = mode.get_shardy_sharding_rules(
        (big, big, big),
        unique_var="q",
        flatten_axis=-1,
        q_layout=QuantizeLayout.ROWWISE_COLWISE,
        mesh=mesh,
    )
    assert rules.need_replication_factors == ("blocksize_y", "blocksize_x")
    _assert_ascending_factors(
        (
            rules.input_spec,
            rules.rowwise_out_spec,
            rules.colwise_out_spec,
            rules.rowwise_scale_spec,
            rules.colwise_scale_spec,
        ),
        rules.need_replication_factors,
    )

    # Single scaling block on both dims -> both factors marked for replication
    rules_1 = mode.get_shardy_sharding_rules(
        (block, block),
        unique_var="q",
        flatten_axis=-1,
        q_layout=QuantizeLayout.ROWWISE_COLWISE,
        mesh=mesh,
    )
    assert rules_1.need_replication_factors == ("q_x_0", "q_x_1")
    _assert_ascending_factors(
        (
            rules_1.input_spec,
            rules_1.rowwise_out_spec,
            rules_1.colwise_out_spec,
            rules_1.rowwise_scale_spec,
            rules_1.colwise_scale_spec,
        ),
        rules_1.need_replication_factors,
    )


def test_gemm_shardy_rule_single_block_and_rank_mismatch():
    """GemmPrimitive.shardy_sharding_rule replicates single-block dims and guards rank mismatch."""
    mesh = SimpleNamespace(shape={"fsdp": 16, "expert": 8}, empty=False)
    # Single-block contracting dim (32 -> scale 1) + sub-axis risk dim (7168 -> scale 224)
    lhs = SimpleNamespace(shape=(64, 32))
    lhs_scale = SimpleNamespace(shape=(64, 1))
    rhs = SimpleNamespace(shape=(32, 7168))
    rhs_scale = SimpleNamespace(shape=(1, 224))
    bias = SimpleNamespace(shape=(0,))
    alpha = SimpleNamespace(shape=(1,))
    beta = SimpleNamespace(shape=(1,))
    out = SimpleNamespace(shape=(64, 7168))

    rule = GemmPrimitive.shardy_sharding_rule(
        out_dtype=jnp.bfloat16,
        contracting_dims=((1,), (0,)),
        scaling_mode=ScalingMode.MXFP8_1D_SCALING,
        transpose_batch_sequence=False,
        sequence_dim=1,
        is_outer=True,
        collective_op=CollectiveOp.NONE,
        mesh_resource=None,
        mesh=mesh,
        operand_types=(lhs, lhs_scale, rhs, rhs_scale, bias, alpha, beta),
        result_types=(out,),
    )
    assert isinstance(rule, SdyShardingRule)
    assert "Gemm_k0" in rule.need_replication_factors
    assert "Gemm_rhs_l0_s" in rule.need_replication_factors

    # Defensive scale rank mismatch must preserve batching fallback ("…1",), ("…2",)
    rule_mm = GemmPrimitive.shardy_sharding_rule(
        out_dtype=jnp.bfloat16,
        contracting_dims=((1,), (0,)),
        scaling_mode=ScalingMode.MXFP8_1D_SCALING,
        transpose_batch_sequence=False,
        sequence_dim=1,
        is_outer=True,
        collective_op=CollectiveOp.NONE,
        mesh_resource=None,
        mesh=mesh,
        operand_types=(
            SimpleNamespace(shape=(64, 128)),
            SimpleNamespace(shape=(1,)),
            SimpleNamespace(shape=(128, 64)),
            SimpleNamespace(shape=(1,)),
            bias,
            alpha,
            beta,
        ),
        result_types=(SimpleNamespace(shape=(64, 64)),),
    )
    assert rule_mm.operand_mappings[1] == ("…1",)
    assert rule_mm.operand_mappings[3] == ("…2",)


def test_gemm_parse_specs_filters_before_reduce_and_out_with_explicit_mesh():
    """Filtering indivisible block-scale axes updates reduce_spec/out_specs/bias_specs consistently."""
    mesh = SimpleNamespace(
        shape={"fsdp": 16, "expert": 8, "tp": 4},
        axis_names=("fsdp", "expert", "tp"),
        empty=False,
    )

    def info(shape, spec):
        return SimpleNamespace(
            shape=shape,
            ndim=len(shape),
            size=int(np.prod(shape)) if shape else 0,
            sharding=SimpleNamespace(spec=P(*spec)),
        )

    # Contracting dim K=7168 (scale=224) sharded by ("fsdp", "expert")=(16,8): "expert" cannot
    # divide 224//16=14 and must be dropped BEFORE reduce_spec is computed so psum only reduces fsdp.
    args = [
        info((64, 7168), (None, ("fsdp", "expert"))),
        info((64, 224), (None, ("fsdp", "expert"))),
        info((7168, 1536), (("fsdp", "expert"), "tp")),
        info((224, 1536), (("fsdp", "expert"), "tp")),
        info((1536,), ("tp",)),
    ]
    with global_shard_guard(MeshResource(fsdp_resource="fsdp", ep_resource="expert", tp_resource="tp")):
        # No `with mesh:` entered — explicit mesh= must work without AssertionError!
        (lhs_sp, lhs_sc, rhs_sp, rhs_sc, bias_sp), out_sp, reduce_sp, _ = (
            GemmPrimitive._parse_operand_output_specs(
                args,
                ((1,), (0,)),
                False,
                CollectiveOp.NONE,
                ScalingMode.MXFP8_1D_SCALING,
                mesh_resource=None,
                mesh=mesh,
            )
        )
    assert lhs_sp == (None, "fsdp")
    assert lhs_sc == (None, "fsdp")
    assert rhs_sp == ("fsdp", "tp")
    assert rhs_sc == ("fsdp", "tp")
    assert reduce_sp == "fsdp"
    assert out_sp == (None, "tp")
    assert bias_sp == ("tp",)

    # Scale rank mismatch must preserve operand rank while returning (None,) for scale spec
    args_mm = [
        info((64, 128), ("fsdp", None)),
        info((1,), (None,)),
        info((128, 64), (None, "tp")),
        info((1,), (None,)),
        info((0,), (None,)),
    ]
    with global_shard_guard(MeshResource(fsdp_resource="fsdp", tp_resource="tp")):
        (lhs_sp2, lhs_sc2, rhs_sp2, rhs_sc2, _), out_sp2, _, _ = (
            GemmPrimitive._parse_operand_output_specs(
                args_mm,
                ((1,), (0,)),
                False,
                CollectiveOp.NONE,
                ScalingMode.MXFP8_1D_SCALING,
                mesh_resource=None,
                mesh=mesh,
            )
        )
    assert len(lhs_sp2) == 2 and lhs_sc2 == (None,)
    assert len(rhs_sp2) == 2 and rhs_sc2 == (None,)
    assert out_sp2 == ("fsdp", "tp")


@pytest.mark.parametrize(
    "mode",
    [
        ScalingMode.MXFP8_1D_SCALING,
        ScalingMode.NVFP4_1D_SCALING,
        ScalingMode.NVFP4_2D_SCALING,
    ],
)
@pytest.mark.parametrize(
    "q_layout",
    [QuantizeLayout.ROWWISE, QuantizeLayout.COLWISE, QuantizeLayout.ROWWISE_COLWISE],
)
def test_align_block_scale_spec_mxfp8_and_nvfp4_nt(mode, q_layout):
    """_align_block_scale_spec works for MXFP8 (NN) and NVFP4 1D/2D (NT) without AssertionError."""
    mesh = SimpleNamespace(shape={"fsdp": 16, "expert": 8}, empty=False)
    block = 32 if mode == ScalingMode.MXFP8_1D_SCALING else 16
    x_shape = (224 * block, 48 * block)
    spec = (("fsdp", "expert"), ("fsdp", "expert"))
    aligned = BaseDBiasQuantizePrimitive._align_block_scale_spec(
        x_shape, spec, mode.value, q_layout, -1, mesh
    )
    # Leading dim must be aligned for colwise layouts AND 2D block scaling (NVFP4_2D_SCALING)
    if q_layout.has_colwise or mode == ScalingMode.NVFP4_2D_SCALING:
        assert aligned[0] == "fsdp"
    else:
        assert aligned[0] == ("fsdp", "expert")
    # Last dim is always aligned (rowwise_scale_inv is unconditionally sharded with x_spec)
    assert aligned[1] == "fsdp"


def test_dbias_partition_reduces_only_remaining_leading_axes(monkeypatch):
    """dbias reduction in BaseDBiasQuantizePrimitive.partition skips axes stripped from x_spec."""
    mesh = SimpleNamespace(
        shape={"dp": 2, "fsdp": 16, "expert": 8},
        axis_names=("dp", "fsdp", "expert"),
        empty=False,
    )
    # 224*32 = 7168 -> scale dim 224 is divisible by fsdp=16 (224/16=14), NOT by expert=8.
    # Put ("fsdp", "dp") on dim 0 with 16*32=512 -> scale dim 16 keeps fsdp=16, drops dp=2!
    arg_infos = [
        SimpleNamespace(
            shape=(512, 128),
            sharding=SimpleNamespace(spec=P(("fsdp", "dp"), None)),
        ),
        SimpleNamespace(shape=(1,), sharding=SimpleNamespace(spec=P(None))),
        SimpleNamespace(shape=(1,), sharding=SimpleNamespace(spec=P(None))),
        SimpleNamespace(shape=(4,), sharding=SimpleNamespace(spec=P(None))),
        SimpleNamespace(shape=(1,), sharding=SimpleNamespace(spec=P(None))),
        SimpleNamespace(shape=(1,), sharding=SimpleNamespace(spec=P(None))),
    ]
    res = MeshResource(dp_resource="dp", fsdp_resource="fsdp")
    # Patch NamedSharding so we can test partition() without physical multi-device mesh
    monkeypatch.setattr(
        "transformer_engine.jax.cpp_extensions.quantization.NamedSharding",
        lambda m, p, **kw: SimpleNamespace(mesh=m, spec=p),
    )
    _, sharded_impl, _, arg_shardings = BaseDBiasQuantizePrimitive.partition(
        out_dtype=jnp.float8_e4m3fn,
        scaling_mode=ScalingMode.MXFP8_1D_SCALING.value,
        q_layout=QuantizeLayout.COLWISE,
        flatten_axis=-1,
        scale_dtype=jnp.uint8,
        is_dbias=True,
        is_outer=True,
        stochastic_rounding=False,
        use_rht=False,
        mesh_resource=res,
        mesh=mesh,
        arg_infos=arg_infos,
        result_infos=(),
    )
    assert arg_shardings[0].spec == P("fsdp", None)

    reduced_axes = []
    monkeypatch.setattr(
        BaseDBiasQuantizePrimitive,
        "impl",
        staticmethod(lambda *a, **kw: (None, None, None, None, jnp.zeros((1,)), jnp.ones((128,)))),
    )
    monkeypatch.setattr(
        "transformer_engine.jax.cpp_extensions.quantization.lax_paral_op",
        lambda x, op, axis, m: (reduced_axes.append(axis), x)[1],
    )
    sharded_impl(
        jnp.zeros((32, 128)),
        jnp.ones((1,)),
        jnp.zeros((1,)),
        jnp.zeros((4,), dtype=jnp.uint32),
        jnp.zeros((1,)),
        jnp.zeros((1,)),
    )
    assert reduced_axes == ["fsdp"], f"Expected only ['fsdp'] reduced, got {reduced_axes}"


def test_scaled_tensor_1x_excludes_manual_axes_in_partial_shard_map(monkeypatch):
    """ScaledTensor1x excludes manual_axes from scale divisibility check without NameError."""
    am = AbstractMesh((16, 4), ("fsdp", "tp"), axis_types=(AxisType.Manual, AxisType.Auto))
    captured = []
    monkeypatch.setattr("transformer_engine.jax.quantize.tensor.get_abstract_mesh", lambda: am)
    monkeypatch.setattr(te_sharding, "is_mesh_available", lambda: True)
    monkeypatch.setattr(
        te_sharding,
        "get_mesh_axis_size",
        lambda ax, mesh=None: {"fsdp": 16, "tp": 4}[ax],
    )
    monkeypatch.setattr(te_sharding, "_generate_pspec", lambda names: P(("fsdp", "tp"), None))
    monkeypatch.setattr(
        te_sharding,
        "with_sharding_constraint",
        lambda arr, pspec: (captured.append(pspec), arr)[1],
    )

    st = ScaledTensor1x(
        data=jnp.zeros((512, 64), dtype=jnp.float8_e4m3fn),
        amax=jnp.zeros((1,), dtype=jnp.float32),
        scale_inv=jnp.zeros((16, 64), dtype=jnp.uint8),
        scaling_mode=ScalingMode.MXFP8_1D_SCALING,
        dq_dtype=jnp.bfloat16,
        _dq_func=lambda x: x,
        is_colwise=True,
        data_layout="N",
        flatten_axis=-1,
        has_rht_applied=False,
    )
    st.apply_sharding_constraint_by_logical_axes(("batch", "hidden"))
    # Local scale_inv dim 16 is divisible by auto axis tp=4; manual fsdp=16 must NOT be divided out
    assert captured == [P("tp", None), P("tp", None)]


def test_global_mesh_resource_empty_vs_with_mesh_vs_all_manual(monkeypatch):
    """global_mesh_resource preserves global outside Mesh, validates under with-mesh, empties in all-manual."""
    res = MeshResource(dp_resource="dp", fsdp_resource="fsdp", ep_resource="ep")

    # 1. No mesh active: returns _GLOBAL_MESH_RESOURCE intact
    with global_shard_guard(res):
        assert global_mesh_resource() is res

    # 2. All-manual abstract mesh: returns empty MeshResource()
    am_manual = AbstractMesh((2, 2), ("fsdp", "ep"), axis_types=(AxisType.Manual, AxisType.Manual))
    monkeypatch.setattr(te_sharding, "get_abstract_mesh", lambda: am_manual)
    with global_shard_guard(res):
        assert global_mesh_resource() == MeshResource()

    # 3. Physical mesh active via `with mesh:` (empty abstract mesh): still validates conflict!
    monkeypatch.setattr(te_sharding, "get_abstract_mesh", lambda: AbstractMesh((), ()))
    fake_mesh = SimpleNamespace(shape={"tp": 2}, axis_names=("tp",), empty=False)
    monkeypatch.setattr(te_sharding, "_get_mesh", lambda: fake_mesh)
    conflict = MeshResource(tp_resource="tp", tpsp_resource="tp")
    with global_shard_guard(conflict):
        with pytest.raises(AssertionError, match="cannot be enabled at the same time"):
            global_mesh_resource()


@pytest.mark.parametrize(
    "sf,pre_sm,K,ng,gk,use_bias",
    [
        (ScoreFunction.SOFTMAX, False, 1, None, None, False),
        (ScoreFunction.SOFTMAX, False, 4, None, None, False),
        (ScoreFunction.SOFTMAX, True, 4, 4, 2, False),
        (ScoreFunction.SIGMOID, False, 1, None, None, False),
        (ScoreFunction.SIGMOID, False, 4, 4, 2, True),
        (ScoreFunction.SQRTSOFTPLUS, False, 1, None, None, False),
        (ScoreFunction.SQRTSOFTPLUS, False, 4, 4, 2, False),
    ],
)
def test_manual_route_semantics_and_dtype(sf, pre_sm, K, ng, gk, use_bias):
    """_manual_route handles ScoreFunction IntEnum, grouped top-k, K==1, and float32 aux_loss."""
    B, S, H, E = 2, 4, 8, 16
    x = jax.random.normal(jax.random.PRNGKey(0), (B, S, H), dtype=jnp.bfloat16)
    w = jax.random.normal(jax.random.PRNGKey(1), (H, E), dtype=jnp.bfloat16)
    bias = jax.random.normal(jax.random.PRNGKey(2), (E,), dtype=jnp.float32) * 0.2 if use_bias else None
    rinfo = RouterComputationInfo(
        gate_kernel=w,
        num_experts_per_tok=K,
        score_function=sf,
        use_pre_softmax=pre_sm,
        num_groups=ng,
        group_topk=gk,
        scaling_factor=1.5,
        expert_bias=bias,
        aux_loss_coeff=0.01,
    )
    idx, tw, aux = _manual_route(x, rinfo, E, dtype=jnp.float32)
    assert idx.shape == (B * S, K) and idx.dtype == jnp.int32
    assert tw.shape == (B * S, K) and tw.dtype == jnp.float32
    assert aux is not None and aux.dtype == jnp.float32
    if sf in (ScoreFunction.SIGMOID, ScoreFunction.SQRTSOFTPLUS) and K > 1:
        np.testing.assert_allclose(np.asarray(jnp.sum(tw, axis=-1)), 1.5, atol=1e-4)
    if sf in (ScoreFunction.SIGMOID, ScoreFunction.SQRTSOFTPLUS) and K == 1:
        # K == 1 must NOT normalize weight to 1.0 * scaling_factor!
        assert not np.allclose(np.asarray(tw), 1.5, atol=1e-3)


def test_manual_route_sqrtsoftplus_strongly_negative_logits_no_nan():
    """SQRTSOFTPLUS VJP stays NaN-free even when softplus underflows to 0 on logits < -88.7."""
    x = jnp.ones((1, 4, 8), dtype=jnp.float32)
    gate_w = jnp.full((8, 16), -25.0, dtype=jnp.float32).at[:, :4].set(1.0)

    def loss_fn(gw):
        rinfo = RouterComputationInfo(
            gate_kernel=gw,
            num_experts_per_tok=4,
            score_function=ScoreFunction.SQRTSOFTPLUS,
            aux_loss_coeff=0.01,
        )
        _, tw, aux = _manual_route(x, rinfo, 16, dtype=jnp.float32)
        return jnp.sum(tw) + aux

    g = jax.grad(loss_fn)(gate_w)
    assert not bool(jnp.any(jnp.isnan(g)))
    assert not bool(jnp.any(jnp.isinf(g)))


def test_manual_route_validation_errors():
    """_manual_route rejects expert_bias with SOFTMAX and invalid grouped top-k divisibility."""
    x = jnp.ones((1, 2, 8), dtype=jnp.bfloat16)
    w = jnp.ones((8, 16), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="expert_bias is only supported"):
        _manual_route(
            x,
            RouterComputationInfo(
                gate_kernel=w,
                num_experts_per_tok=4,
                score_function=ScoreFunction.SOFTMAX,
                expert_bias=jnp.zeros((16,)),
            ),
            16,
        )
    for ng, gk, K in [(5, 2, 4), (4, 5, 4), (4, 3, 4), (4, 2, 10)]:
        with pytest.raises(ValueError):
            _manual_route(
                x,
                RouterComputationInfo(
                    gate_kernel=w,
                    num_experts_per_tok=K,
                    score_function=ScoreFunction.SIGMOID,
                    num_groups=ng,
                    group_topk=gk,
                ),
                16,
            )


def test_moe_manual_mode_dispatch_and_validation(monkeypatch):
    """moe() validates manual-mode args, rejects prequantized_weights outside manual, and respects with-mesh."""
    x = jnp.zeros((1, 4, 256), dtype=jnp.bfloat16)
    wi = jnp.zeros((4, 256, 512), dtype=jnp.bfloat16)
    wo = jnp.zeros((4, 256, 256), dtype=jnp.bfloat16)
    rinfo = RouterComputationInfo(
        gate_kernel=jnp.zeros((256, 4), dtype=jnp.bfloat16),
        num_experts_per_tok=2,
        score_function="sigmoid",
    )

    # 1. Empty mesh + manual mode with mesh_resource=None reaches manual validation (not EP axis error)
    with pytest.raises(ValueError, match="Manual-mode TE EP-overlap moe\\(\\) unsupported"):
        te_moe(
            x,
            rinfo,
            wi,
            wo,
            wi_0_bias=jnp.zeros((4, 256), dtype=jnp.bfloat16),
            num_experts=4,
            enable_ep_overlap=True,
            recv_capacity_per_rank=256,
            mesh_resource=None,
        )

    # 2. Unsupported activation in manual mode raises ValueError
    with pytest.raises(ValueError, match="activation_type='silu'"):
        te_moe(
            x,
            rinfo,
            wi,
            wo,
            num_experts=4,
            activation_type="gelu",
            enable_ep_overlap=True,
            recv_capacity_per_rank=256,
        )

    # 3. prequantized_weights rejected when enable_ep_overlap=False
    with pytest.raises(ValueError, match="prequantized_weights is only supported"):
        te_moe(
            x,
            rinfo,
            wi,
            wo,
            num_experts=4,
            enable_ep_overlap=False,
            prequantized_weights=(jnp.zeros((1,)),) * 8,
        )

    # 4. Physical mesh via `with mesh:` must NOT be hijacked into _ep_overlap_moe_manual!
    called_manual = []
    monkeypatch.setattr(
        "transformer_engine.jax.moe._ep_overlap_moe_manual",
        lambda *a, **kw: called_manual.append(True),
    )
    devs = np.array(jax.devices()[:1]).reshape(1)
    with Mesh(devs, ("ep",)):
        with global_shard_guard(MeshResource()):
            # Should fall through to standard sharded path and fail on missing ep_resource, NOT call manual!
            with pytest.raises(ValueError, match="MeshResource.ep_resource"):
                te_moe(
                    x,
                    rinfo,
                    wi,
                    wo,
                    num_experts=4,
                    enable_ep_overlap=True,
                    recv_capacity_per_rank=256,
                )
    assert not called_manual


def test_ep_overlap_prepare_forwards_sm_count_cap(monkeypatch):
    """ep_overlap_prepare omits sm_count_cap when 0 and forwards it when > 0."""
    calls = []
    fake_ext = SimpleNamespace(
        ep_overlap_compile=lambda **kw: calls.append(("compile", kw)),
        ep_overlap_prepare=lambda **kw: (calls.append(("prepare", kw)), 4096)[1],
    )
    monkeypatch.setattr(te_ep_overlap, "transformer_engine_jax", fake_ext)

    ws0 = te_ep_overlap.ep_overlap_prepare(512, 256, 4, 256, 2, 256, mxfp8=True)
    assert ws0 == 4096
    assert "sm_count_cap" not in calls[0][1]
    assert "sm_count_cap" not in calls[1][1]

    calls.clear()
    ws1 = te_ep_overlap.ep_overlap_prepare(512, 256, 4, 256, 2, 256, mxfp8=True, sm_count_cap=120)
    assert ws1 == 4096
    assert calls[0][1]["sm_count_cap"] == 120
    assert calls[1][1]["sm_count_cap"] == 120
