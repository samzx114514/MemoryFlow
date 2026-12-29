"""Exact memory-efficient block-Fisher Model Shapley accumulator for Qwen2.5-7B o_proj Query Head blocks.
Zero parameter updates (strictly no optimizer.step()); verifies o_proj SHA256 before and after probing.
"""
from __future__ import annotations

import hashlib
import numpy as np
import torch


def prepare_model_for_oproj_probing(model):
    """Freeze all parameters except layers[l].self_attn.o_proj.weight; enable gradient checkpointing safely."""
    for p in model.parameters():
        p.requires_grad_(False)
    o_projs = []
    for layer in model.model.layers:
        w = layer.self_attn.o_proj.weight
        w.requires_grad_(True)
        o_projs.append(w)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.attention_dropout = 0.0
    for m in model.modules():
        if hasattr(m, "attention_dropout"):
            m.attention_dropout = 0.0
    model.train(True)  # REQUIRED for HF GradientCheckpointingLayer to activate checkpointing!
    return o_projs


def compute_oproj_sha256(o_projs) -> str:
    h = hashlib.sha256()
    for w in o_projs:
        arr = w.detach().cpu().contiguous().view(torch.uint8).numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


class OProjShapleyAccumulator:
    """Accumulates exact block-Fisher Model Shapley and first-order Gradient Trace per (layer, query_head).
    Formula per head block W = W_O^{(l, h)} in R^{d_model x d_h}:
        s^{(n)}_{l,h} = <g^{(n)}, W>
        phi_elem(l,h) = -(1/N sum_n g^{(n)}) * W - 0.5 * W * (1/N sum_n s^{(n)}_{l,h} * g^{(n)})
    All accumulations are done in float64 on GPU/CPU with O(P) memory (no P_b x P_b matrix).
    """

    def __init__(self, o_projs, num_heads: int = 28):
        self.num_layers = len(o_projs)
        self.num_heads = num_heads
        self.d_model = o_projs[0].shape[0]
        self.d_head = o_projs[0].shape[1] // num_heads
        assert o_projs[0].shape[1] == num_heads * self.d_head

        # Keep float64 copies of W on CPU for exact final calculation
        self.W_cpu = [
            w.detach().to(device="cpu", dtype=torch.float64).view(self.d_model, num_heads, self.d_head).clone()
            for w in o_projs
        ]
        # Accumulators on CPU in float64 (~2.8 GB per tensor, well within host RAM, zero GPU bloat)
        self.sum_g = [torch.zeros((self.d_model, num_heads, self.d_head), dtype=torch.float64) for _ in range(self.num_layers)]
        self.sum_sg = [torch.zeros((self.d_model, num_heads, self.d_head), dtype=torch.float64) for _ in range(self.num_layers)]
        self.sum_abs_gw = [torch.zeros((num_heads,), dtype=torch.float64) for _ in range(self.num_layers)]
        self.sum_s2 = np.zeros((self.num_layers, num_heads), dtype=np.float64)
        self.count = 0

    def update(self, o_projs, check_nonzero: bool = False):
        self.count += 1
        for l, w in enumerate(o_projs):
            g = w.grad
            if check_nonzero:
                assert g is not None, f"Layer {l} o_proj grad is None!"
                assert float(g.abs().sum().item()) > 0.0, f"Layer {l} o_proj grad is identically zero!"
            if g is None:
                continue
            g64 = g.detach().to(device="cpu", dtype=torch.float64).view(self.d_model, self.num_heads, self.d_head)
            w64 = self.W_cpu[l]
            # s: [num_heads]
            s = (g64 * w64).sum(dim=(0, 2))
            self.sum_g[l].add_(g64)
            self.sum_sg[l].add_(g64 * s.view(1, self.num_heads, 1))
            self.sum_abs_gw[l].add_((g64 * w64).abs().mean(dim=(0, 2)))
            self.sum_s2[l] += (s * s).numpy()
            w.grad = None

    def finalize_elem(self):
        """Return per-layer phi_elem [d_model, H, d_h], first_order_elem [d_model, H, d_h], mean_abs_gw [L, H]."""
        assert self.count > 0
        inv_n = 1.0 / self.count
        phi_elems = []
        fo_elems = []
        so_elems = []
        mean_abs_gw = np.zeros((self.num_layers, self.num_heads), dtype=np.float64)
        for l in range(self.num_layers):
            w64 = self.W_cpu[l]
            mean_g = self.sum_g[l] * inv_n
            mean_sg = self.sum_sg[l] * inv_n
            fo = -mean_g * w64
            so = -0.5 * w64 * mean_sg
            phi = fo + so
            phi_elems.append(phi)
            fo_elems.append(fo)
            so_elems.append(so)
            mean_abs_gw[l] = (self.sum_abs_gw[l] * inv_n).numpy()
        return phi_elems, fo_elems, so_elems, mean_abs_gw

    @staticmethod
    def aggregate_heads(phi_elems, fo_elems, so_elems, mean_abs_gw):
        L = len(phi_elems)
        H = phi_elems[0].shape[1]
        sum_phi = np.zeros((L, H), dtype=np.float64)
        mean_abs_phi = np.zeros((L, H), dtype=np.float64)
        sum_fo = np.zeros((L, H), dtype=np.float64)
        mean_abs_fo = np.zeros((L, H), dtype=np.float64)
        sum_so = np.zeros((L, H), dtype=np.float64)
        for l in range(L):
            sum_phi[l] = phi_elems[l].sum(dim=(0, 2)).numpy()
            mean_abs_phi[l] = phi_elems[l].abs().mean(dim=(0, 2)).numpy()
            sum_fo[l] = fo_elems[l].sum(dim=(0, 2)).numpy()
            mean_abs_fo[l] = fo_elems[l].abs().mean(dim=(0, 2)).numpy()
            sum_so[l] = so_elems[l].sum(dim=(0, 2)).numpy()
        return {
            "sum_phi": sum_phi,
            "mean_abs_phi": mean_abs_phi,
            "sum_first_order": sum_fo,
            "mean_abs_first_order": mean_abs_fo,
            "sum_second_order": sum_so,
            "grad_trace_abs_gw": mean_abs_gw,
        }


def topk_heads(matrix_2d: np.ndarray, k: int = 16, descending: bool = True):
    flat = []
    L, H = matrix_2d.shape
    for l in range(L):
        for h in range(H):
            flat.append((float(matrix_2d[l, h]), l, h))
    flat.sort(key=lambda x: (-x[0] if descending else x[0], x[1], x[2]))
    return [{"layer": l, "head": h, "score": s} for s, l, h in flat[:k]]
