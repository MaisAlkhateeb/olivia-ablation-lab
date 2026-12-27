"""Single-intervention downstream experiments for the pinned Olivia model.

Load the tuned weights first. Configure a fresh model per arm on its final device.
All arms implement the same initial forecast. Torch is imported only for execution.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MethodType


@dataclass(frozen=True)
class Variant:
    parent: str | None
    description: str
    reconstruction: float = 1.0
    conflict: str = ""
    scope: str = "both"
    shared_lr: float = 1.0
    anchor: str = ""
    scales: tuple[int, ...] = ()
    queries: str = ""


VARIANTS = {
    "baseline": Variant(None, "Joint forecast and reconstruction loss"),
    "lambda_050": Variant("baseline", "Reconstruction weight 0.50", reconstruction=0.50),
    "lambda_010": Variant("baseline", "Reconstruction weight 0.10", reconstruction=0.10),
    "lambda_001": Variant("baseline", "Reconstruction weight 0.01", reconstruction=0.01),
    "forecast_only": Variant("baseline", "No reconstruction gradient", reconstruction=0.0),
    "adaptive": Variant("baseline", "Retain half of the forecast slope", conflict="clip"),
    "project": Variant("baseline", "Project conflicting auxiliary gradients", conflict="project"),
    "output_only": Variant("baseline", "Freeze shared parameters", scope="output"),
    "shared_only": Variant("baseline", "Freeze horizon output blocks", scope="shared"),
    "shared_lr": Variant("baseline", "Shared learning rate at 10%", shared_lr=0.1),
    "anchor_q": Variant("baseline", "Penalize input transform drift", anchor="all"),
    "protect_low": Variant("anchor_q", "Anchor only low-frequency rows", anchor="low"),
    "pool_64": Variant("baseline", "Residual history adapter at 64 samples", scales=(64,)),
    "pool_multiscale": Variant("pool_64", "Same adapter at 32, 64, 128 samples",
                               scales=(32, 64, 128)),
    "query_shared": Variant("baseline", "Learn one offset per layer", queries="shared"),
    "query_distinct": Variant("query_shared", "Sign-coded offsets at equal capacity",
                              queries="coded"),
    "query_free": Variant("query_distinct", "Add independent query residuals", queries="free"),
}
SHARED = ("revin_layer_x.", "ortho_trans.", "projection_x.")


def _pool_hook(layer, inputs, x):
    """Act on normalized histories only. Preserve RevIN's denormalization path."""
    if inputs[1] != "norm":
        return x
    n, t, c = x.shape
    a, b = layer.pool_gain.unbind()
    correction = 0
    for scale in layer.pool_scales:
        means = x.reshape(n, t // scale, scale, c).mean(dim=2)
        strength = (means.square().mean(dim=1, keepdim=True) + 1e-8).sqrt()
        gain = (a + b * strength).tanh()
        correction = correction + gain * means.repeat_interleave(scale, dim=1)
    return x + correction / len(layer.pool_scales)


def _attention(self, Q, K=None, V=None, prev=None, key_padding_mask=None, attn_mask=None):
    """Modified TSTS13/Olivia layers/Attention.py (Apache-2.0, see upstream/LICENSE).

    Only the initial queries change. Preserve the unscaled logits, transposed
    resonator interaction convention and original return signatures.
    """
    import torch
    queries = Q.mean(dim=1, keepdim=True) + self.query_code * self.query_delta
    if hasattr(self, "query_residual"):
        queries = queries + self.query_residual
    z = torch.einsum("hdp,bld->bhpl", self.U, Q)
    q = torch.einsum("hdp,bmd->bhpm", self.U, queries)
    logits = torch.einsum("bhpl,bhpm->bhlm", z, q)
    if key_padding_mask is not None:
        logits = logits.masked_fill(key_padding_mask[:, None, :, None], float("-inf"))
    A = self.attn_dropout(logits.softmax(dim=2))
    reps = torch.einsum("bhpl,bhlm->bhpm", z, A)
    scores = torch.einsum("bhpm,bhpn->bhmn", reps, reps)
    interaction = self.attn_dropout(scores.softmax(dim=-1))
    refined = torch.einsum("bhpm,bhmn->bhpn", reps, interaction)
    heads = torch.einsum("bhpm,bhml->bhpl", refined, A.transpose(-2, -1))
    full = torch.einsum("hdp,bhpl->bhdl", self.U, heads).sum(dim=1)
    output = self.to_out(Q + self.gamma * full.transpose(1, 2).contiguous())
    weights = A @ A.transpose(-2, -1)
    return (output, weights, scores) if self.res_attention else (output, weights)


def _install_queries(model, mode, seed):
    import torch
    from layers.Attention import HarmonicAttention

    generator = torch.Generator(device="cpu").manual_seed(seed)
    layers = [layer for layer in model.modules() if isinstance(layer, HarmonicAttention)]
    if not layers:
        raise ValueError("Expected upstream HarmonicAttention layers")
    for layer in layers:
        m, d = layer.num_reps, layer.d_model
        code = torch.ones(m, d)
        if mode in ("coded", "free"):
            if not 3 <= m <= d:
                raise ValueError("Coded offsets require 3 <= num_reps <= d_model")
            # Exactly one negative sign per coordinate. The column sums are M-2,
            # so the shared vector can move even when all queries start equal.
            order = torch.randperm(d, generator=generator)
            code[torch.arange(d) % m, order] = -1
        layer.register_buffer("query_code", code.to(layer.U))
        layer.query_delta = torch.nn.Parameter(layer.U.new_zeros(1, d))
        if mode == "free":
            layer.query_residual = torch.nn.Parameter(layer.U.new_zeros(m, d))
        layer.forward = MethodType(_attention, layer)


def _gradient_rule(power, dot, mode):
    """Return auxiliary multiplier and additive forecast multiplier on shared weights."""
    if mode not in {"clip", "project"} or not all(map(math.isfinite, (power, dot))):
        raise ValueError("Invalid gradient rule or inner products")
    if dot >= 0 or power <= 0:
        return 1.0, 0.0
    if mode == "clip":
        return min(1.0, 0.5 * power / -dot), 0.0
    return 1.0, -dot / power


def _conflict_gradients(forecast, reconstruction, shared, output, mode):
    import torch
    # Two reverse passes from one forward pass, sharing the same dropout masks.
    gradients = torch.autograd.grad(forecast, shared + output, retain_graph=True)
    gf = gradients[:len(shared)]
    gr = torch.autograd.grad(reconstruction, shared)
    power = sum(a.square().sum() for a in gf).item()
    rec_power = sum(a.square().sum() for a in gr).item()
    dot = sum((a * b).sum() for a, b in zip(gf, gr)).item()
    weight, extra = _gradient_rule(power, dot, mode)
    for p, a, b in zip(shared, gf, gr):
        p.grad = (1.0 + extra) * a + weight * b
    for p, g in zip(output, gradients[len(shared):]):
        p.grad = g
    return dict(weight=weight, dot=dot, conflict=float(dot < 0),
                forecast_norm=math.sqrt(power), reconstruction_norm=math.sqrt(rec_power),
                cosine=dot / max(math.sqrt(power * rec_power), 1e-30),
                projection=extra, slope=power * (1 + extra) + weight * dot)


class Control:
    def __init__(self, model, spec, outputs):
        import torch
        self.model, self.spec = model, spec
        self.output, self.shared = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (self.output if name.startswith(outputs) else self.shared).append(p)
        if spec.anchor:
            with torch.no_grad():
                self.q0 = model.ortho_trans._build_Q().detach().clone()

    def optimizer(self, lr=8e-4, weight_decay=0.1):
        """Same decay exclusions and AdamW hyperparameters as the source run."""
        import torch
        no_decay = {id(p) for module in self.model.modules()
                    if isinstance(module, torch.nn.LayerNorm) for p in module.parameters()}
        shared = {id(p) for p in self.shared}
        groups = {}
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            rate = lr * (self.spec.shared_lr if id(p) in shared else 1.0)
            decay = 0.0 if "bias" in name or id(p) in no_decay else weight_decay
            groups.setdefault((rate, decay), []).append(p)
        params = [dict(params=ps, lr=rate, weight_decay=decay)
                  for (rate, decay), ps in groups.items()]
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), eps=1e-8)

    def penalty(self):
        """Drift of the realized history transform, normalized per protected direction."""
        import torch
        delta = self.model.ortho_trans._build_Q() - self.q0
        t = delta.size(0)
        if self.spec.anchor == "low":
            if t < 18:
                raise ValueError("Low-frequency penalty needs at least 18 samples")
            # Eight positive frequencies, paired with their negative conjugates.
            modes = torch.fft.rfft(delta, dim=0, norm="ortho")[1:9]
            return modes.abs().square().sum() / 8
        return delta.square().sum() / t

    def backward(self, forecast_loss, reconstruction_loss):
        """Compute one update's gradients. Caller zeroes gradients and steps AdamW."""
        if forecast_loss.ndim or reconstruction_loss.ndim:
            raise ValueError("Expected scalar mean losses")
        info = dict(forecast=forecast_loss.detach().item(),
                    reconstruction=reconstruction_loss.detach().item(),
                    weight=self.spec.reconstruction)
        if self.spec.conflict:
            info.update(_conflict_gradients(forecast_loss, reconstruction_loss,
                                            self.shared, self.output, self.spec.conflict))
            # For projection this logs the unprojected loss, gradients are corrected.
            info["loss"] = info["forecast"] + info["weight"] * info["reconstruction"]
        else:
            loss = forecast_loss
            if info["weight"]:
                loss = loss + info["weight"] * reconstruction_loss
            if self.spec.anchor:
                raw_penalty = self.penalty()
                info["drift"] = raw_penalty.detach().item()
                loss = loss + 0.1 * raw_penalty
            loss.backward()
            info["loss"] = loss.detach().item()
        if not all(map(math.isfinite, info.values())):
            raise FloatingPointError("Non-finite objective or gradient diagnostic")
        return info


def configure(model, horizon, name, seed=2021):
    """Install one arm on a fresh tuned CI model, before any variant state restore."""
    import torch
    if getattr(model, "_olivia_configured", False):
        raise ValueError("Use a fresh tuned model for each variant")
    spec = VARIANTS[name]
    if horizon not in model.horizon_lengths[1:]:
        raise ValueError(f"No dedicated Olivia output head for {horizon}")
    j = model.horizon_lengths.index(horizon)
    outputs = (f"pretrain_heads.{j}.", f"inverse_ortho_trans.{j-1}.")
    for key, p in model.named_parameters():
        train = ((key.startswith(SHARED) and spec.scope != "output")
                 or (key.startswith(outputs) and spec.scope != "shared"))
        p.requires_grad_(train)
    if spec.scales:
        if any(model.seq_len % scale for scale in spec.scales):
            raise ValueError("All pooling scales must divide the input history")
        layer = model.revin_layer_x
        layer.pool_scales = spec.scales
        layer.pool_gain = torch.nn.Parameter(model.projection_x.weight.new_zeros(2))
        layer.register_forward_hook(_pool_hook)
    if spec.queries:
        _install_queries(model, spec.queries, seed)
    model._olivia_configured = True
    return Control(model, spec, outputs)
