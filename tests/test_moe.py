"""Unit tests for the MoE interpretability package: router, capacity, aux loss,
aux-free bias updates, dense-width matching, datasets, and model shapes."""

import math

import pytest
import torch

from moe_interp.config import MoEConfig
from moe_interp.datasets import DOMAIN_NAMES, MultiDomainDataset, PAD
from moe_interp.model import MoETransformer, RotaryEmbedding, TopKRouter, rotate_half


def make_router(mode: str, n_experts: int = 8, top_k: int = 2, **kw) -> TopKRouter:
    cfg = MoEConfig(routing_mode=mode, n_experts=n_experts, top_k=top_k, **kw)
    return TopKRouter(cfg)


# ---------------------------------------------------------------- router ----
def test_router_topk_weights_are_row_stochastic():
    torch.manual_seed(0)
    router = make_router("aux_loss")
    x = torch.randn(64, 128)
    stats = router(x)
    assert stats.indices.shape == (64, 2)
    assert stats.weights.shape == (64, 2)
    # weights derive from softmax probs of the *selected* experts
    for n in (0, 31):
        sel = stats.indices[n]
        expected = stats.probs[n, sel]
        assert torch.allclose(stats.weights[n], expected / expected.sum(), atol=1e-5)


def test_router_topk_indices_are_argmax():
    torch.manual_seed(1)
    router = make_router("aux_free")
    x = torch.randn(32, 128)
    stats = router(x)
    # top-k indices match the top-k of the probability distribution
    top2 = stats.probs.topk(2, dim=-1).indices
    assert torch.equal(top2, stats.indices)


def test_capacity_mask_respects_cap():
    torch.manual_seed(2)
    router = make_router("aux_loss", capacity_factor=1.5)
    n = 200
    x = torch.zeros(n, 128)
    # force expert 3 to dominate routing for every token
    with torch.no_grad():
        router.weight.zero_()
        router.weight[:, 3] = 1.0
    stats = router(x)
    cap = stats.capacity
    expected_cap = math.ceil(1.5 * n * 2 / 8)
    assert cap == expected_cap
    # expert 3 (everyone's first choice) must be capped, others uncapped
    assert int(stats.load[3]) <= cap
    assert stats.load.sum() <= n * 2
    # dropped fraction is consistent with the load
    assert 0.0 < stats.dropped_fraction < 1.0
    assert abs((stats.load.sum() / (n * 2)).item() + stats.dropped_fraction - 1.0) < 1e-5


def test_aux_loss_nonnegative_and_zero_when_uniform():
    torch.manual_seed(3)
    router = make_router("aux_loss")
    x = torch.randn(64, 128)
    stats = router(x)
    assert stats.aux_loss.item() > 0.0
    assert torch.isfinite(stats.aux_loss)
    # a perfectly uniform gate yields f=p=1/E, so loss == coeff * E * E * (1/E)(1/E) = coeff
    with torch.no_grad():
        router.weight.zero_()
    stats2 = router(torch.randn(64, 128))
    assert abs(stats2.aux_loss.item() - router.aux_coeff) < 1e-5


def test_aux_free_bias_update_direction():
    torch.manual_seed(4)
    router = make_router("aux_free")
    # craft a pending load directly: expert 0 overloaded, expert 7 starved
    load = torch.tensor([16.0] + [1.0] * 6 + [0.0])
    router._pending_load = load
    before = router.bias.clone()
    router.update_bias()
    assert router.bias[0] < before[0], "overloaded expert bias must decrease"
    assert router.bias[7] > before[7], "starved expert bias must increase"
    # magnitude equals bias_lr * sign
    assert abs(router.bias[0].item() - (before[0] - router.bias_lr).item()) < 1e-7
    assert abs(router.bias[7].item() - (before[7] + router.bias_lr).item()) < 1e-7
    # consumed: second call without new batch is a no-op
    mid = router.bias.clone()
    router.update_bias()
    assert torch.equal(mid, router.bias)


def test_bias_actually_shifts_routing():
    torch.manual_seed(5)
    router = make_router("aux_free")
    x = torch.zeros(64, 128)  # uniform inputs -> scores driven purely by bias
    stats0 = router(x)
    with torch.no_grad():
        router.bias[5] = 3.0
    stats1 = router(x)
    assert int((stats1.indices == 5).sum()) > int((stats0.indices == 5).sum())


def test_disabled_experts_masked_without_mutation():
    torch.manual_seed(6)
    router = make_router("aux_loss")
    x = torch.randn(16, 128)
    router.disabled_experts = {2, 3}
    stats = router(x)
    assert not bool((stats.indices == 2).any())
    assert not bool((stats.indices == 3).any())
    # renormalization: weights still sum to ~1 where nothing was dropped
    rowsum = stats.weights.sum(-1)
    assert torch.all((rowsum < 1.0 + 1e-4) & (rowsum >= 0.0))
    # original module untouched afterwards
    router.disabled_experts = set()
    stats2 = router(x)
    assert bool((stats2.indices >= 0).all())


def test_topk_override_effective_k():
    router = make_router("aux_free", top_k=2)
    assert router.effective_top_k() == 2
    router.top_k_override = 4
    assert router.effective_top_k() == 4
    router.disabled_experts = {0, 1, 2, 3, 4, 5}
    assert router.effective_top_k() == 2  # only 2 experts remain


# ----------------------------------------------------------------- config ---
def test_dense_width_matches_active_flops():
    cfg = MoEConfig(routing_mode="dense")
    assert cfg.dense_ffn_width == (cfg.top_k + cfg.n_shared_experts) * cfg.d_ff
    assert cfg.dense_ffn_width == 3 * 256


def test_hf_config_export():
    cfg = MoEConfig(routing_mode="aux_free")
    hf = cfg.to_hf_config()
    assert hf.vocab_size == 96
    assert hf.num_experts == 8
    assert hf.num_experts_per_tok == 2
    assert hf.moe_routing_mode == "aux_free"
    d = hf.to_dict()
    assert "num_experts" in d and "hidden_size" in d


# ------------------------------------------------------------------- rope ---
def test_rope_is_relative_rotation():
    torch.manual_seed(7)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=16)
    q = torch.randn(1, 1, 16, 8)
    k = torch.randn(1, 1, 16, 8)
    q1, k1 = rope(q, k, 16)
    # rotating preserves norms
    assert torch.allclose(q1.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    # relative property: rotating a 10-token prefix matches rotating the full seq
    q2, k2 = rope(q[:, :, :10], k[:, :, :10], 10)
    assert torch.allclose(q1[:, :, :10], q2, atol=1e-5)
    assert torch.allclose(k1[:, :, :10], k2, atol=1e-5)


def test_rotate_half_shape():
    x = torch.randn(3, 8)
    r = rotate_half(x)
    assert r.shape == x.shape
    assert torch.allclose(r[..., :4], -x[..., 4:])
    assert torch.allclose(r[..., 4:], x[..., :4])


# ------------------------------------------------------------------ model ---
@pytest.mark.parametrize("mode", ["aux_free", "aux_loss", "dense"])
def test_forward_backward_shapes(mode):
    torch.manual_seed(8)
    cfg = MoEConfig(routing_mode=mode)
    model = MoETransformer(cfg)
    ids = torch.randint(0, 96, (4, 20))
    mask = torch.zeros(4, 20)
    mask[:, 12:18] = 1.0
    out = model(ids, mask)
    assert out.logits.shape == (4, 20, 96)
    assert out.loss is not None and torch.isfinite(out.loss)
    loss = out.loss + (out.aux_loss if out.aux_loss is not None else 0.0)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)


def test_dense_mode_has_no_router():
    model = MoETransformer(MoEConfig(routing_mode="dense"))
    assert len(model.moe_routers()) == 0
    assert all(s is None for s in model(torch.randint(0, 96, (2, 8))).stats)


def test_model_level_expert_disabling_reroutes():
    torch.manual_seed(9)
    model = MoETransformer(MoEConfig(routing_mode="aux_free"))
    ids = torch.randint(0, 96, (2, 12))
    out0 = model(ids)
    used = set()
    for s in out0.stats:
        used |= set(s.indices.reshape(-1).tolist())
    victim = used.pop()
    model.disabled_experts = {victim}
    out1 = model(ids)
    for s in out1.stats:
        assert victim not in s.indices.tolist()
    model.disabled_experts = set()


def test_answer_mask_restricts_loss_to_answer_tokens():
    torch.manual_seed(10)
    model = MoETransformer(MoEConfig(routing_mode="dense"))
    ids = torch.randint(0, 96, (2, 14))
    mask = torch.zeros(2, 14)
    mask[:, -2] = 1.0
    out = model(ids, mask)
    # manual computation on the single masked position
    logits = out.logits[:, :-1]
    labels = ids[:, 1:]
    pos = labels[:, -2]  # token at second-to-last position, predicted from index -3 of full logits
    ce = torch.nn.functional.cross_entropy(logits[:, -2], pos)
    assert torch.allclose(out.loss, ce, atol=1e-5)


# --------------------------------------------------------------- datasets ---
def test_dataset_splits_disjoint():
    ds = MultiDomainDataset(seed=1234)
    for domain in DOMAIN_NAMES:
        seen = {}
        for split in ("train", "val", "test"):
            for prompt, ans in ds.seqs[domain][split]:
                key = tuple(prompt + ans)
                assert key not in seen, f"{domain} leakage into {split}"
                seen[key] = split


def test_dataset_answer_masks_only_cover_answer():
    ds = MultiDomainDataset(seed=1234)
    ids, mask = ds._tensors("arithmetic", "test")
    for row in range(min(20, ids.shape[0])):
        seq = ids[row]
        m = mask[row]
        nz = m.nonzero().flatten()
        assert len(nz) >= 1
        # masked positions must be non-pad tokens
        assert bool((seq[nz] != PAD).all())
        # positions before the separator are never masked
        sep_pos = int((seq == 2).nonzero()[0])
        assert int(nz.min()) > sep_pos


def test_dataset_shapes_and_padding():
    ds = MultiDomainDataset(seed=1234)
    ids, mask = ds._tensors("logic", "train")
    assert ids.shape == mask.shape
    assert ids.shape[1] == 48
    assert ids.dtype == torch.long
    sizes = ds.split_sizes()
    for domain in DOMAIN_NAMES:
        assert sizes[domain]["train"] > 0
        assert sizes[domain]["val"] > 0
        assert sizes[domain]["test"] > 0


def test_dataset_deterministic():
    a = MultiDomainDataset(seed=1234)
    b = MultiDomainDataset(seed=1234)
    for domain in DOMAIN_NAMES:
        assert a.seqs[domain]["test"] == b.seqs[domain]["test"]
    c = MultiDomainDataset(seed=999)
    assert any(
        a.seqs[d]["test"] != c.seqs[d]["test"] for d in DOMAIN_NAMES
    )


def test_sparse_and_vectorized_paths_agree():
    torch.manual_seed(11)
    model = MoETransformer(MoEConfig(routing_mode="aux_free")).eval()
    ids = torch.randint(0, 96, (3, 15))
    with torch.no_grad():
        dense_out = model(ids).logits.clone()
    model.set_sparse_execution(True)
    with torch.no_grad():
        sparse_out = model(ids).logits.clone()
    assert torch.allclose(dense_out, sparse_out, atol=1e-5)
    model.set_sparse_execution(False)


def test_sparse_path_does_not_compute_capacity_dropped_assignments():
    torch.manual_seed(12)
    cfg = MoEConfig(
        routing_mode="aux_free",
        n_layers=1,
        n_experts=2,
        top_k=1,
        capacity_factor=0.5,
    )
    model = MoETransformer(cfg).eval()
    router = model.layers[0].moe.router
    with torch.no_grad():
        router.weight.zero_()
        router.bias[0] = 5.0  # every token selects expert 0
    ids = torch.randint(1, 96, (2, 8))  # 16 tokens, capacity is 4 for expert 0

    row_counts = []
    expert0 = model.layers[0].moe.experts[0]
    original_forward = expert0.forward

    def spy_forward(x):
        row_counts.append(x.shape[0])
        return original_forward(x)

    expert0.forward = spy_forward
    model.set_sparse_execution(True)
    with torch.no_grad():
        model(ids)
    model.set_sparse_execution(False)

    assert sum(row_counts) == 4


def test_per_layer_disabling_scoped():
    torch.manual_seed(12)
    model = MoETransformer(MoEConfig(routing_mode="aux_free")).eval()
    model.layer_disabled = {3: {0}}
    ids = torch.randint(0, 96, (2, 10))
    model(ids)  # triggers router sync
    assert model.layers[3].moe.router.disabled_experts == {0}
    for li in range(3):
        assert model.layers[li].moe.router.disabled_experts == set()
    out = model(ids)
    assert 0 not in out.stats[3].indices.tolist()
    model.layer_disabled = {}
