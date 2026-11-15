#!/usr/bin/env python3
"""Half-split RoPE check on real FLUX.2 Klein weights (one double + one single block).

The stock layout interleaves (real, imag) pairs along the head dim, which costs a rank-5
reshape/unbind/stack on the ANE. Permuting the head dims of q and k to [all real | all imag]
(folded into the projection / RMSNorm weights and the cos/sin tables) leaves q.k unchanged
and turns the rotation into split + concat.

Usage: check_rope_half.py --model checkpoints/flux2-klein-4b --res 1024 -o OUT [--convert]
"""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import convert_flux2_klein_split as C  # noqa: E402
from flux2_probe import chunked_attention  # noqa: E402


ATTN = None   # (mode, n_txt, grid) -> approximate attention from attn_probe.approx_attention; None = exact


def _attend(q, k, v, n):
    if ATTN is None:
        return chunked_attention(q, k, v, n)
    from attn_probe import approx_attention
    return approx_attention(ATTN[0], q, k, v, ATTN[1], ATTN[2], n)


def perm_for(heads, hd):
    p = torch.cat([torch.arange(0, hd, 2), torch.arange(1, hd, 2)])
    return p, torch.cat([h * hd + p for h in range(heads)])


def rot_half(x, cos, sin):
    hd = x.shape[-1] // 2
    return x * cos[None, :, None, :] + torch.cat([-x[..., hd:], x[..., :hd]], dim=-1) * sin[None, :, None, :]


class DoubleHalf:
    def __init__(self, n):
        self.n = n

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        u = lambda t: t.unflatten(-1, (attn.heads, -1))  # noqa: E731
        q, k, v = attn.norm_q(u(attn.to_q(hidden_states))), attn.norm_k(u(attn.to_k(hidden_states))), u(attn.to_v(hidden_states))
        eq = attn.norm_added_q(u(attn.add_q_proj(encoder_hidden_states)))
        ek = attn.norm_added_k(u(attn.add_k_proj(encoder_hidden_states)))
        ev = u(attn.add_v_proj(encoder_hidden_states))
        q, k, v = torch.cat([eq, q], 1), torch.cat([ek, k], 1), torch.cat([ev, v], 1)
        o = _attend(rot_half(q, *image_rotary_emb), rot_half(k, *image_rotary_emb), v, self.n)
        t = encoder_hidden_states.shape[1]
        return attn.to_out[0](o[:, t:]), attn.to_add_out(o[:, :t])


class SingleHalf:
    def __init__(self, n):
        self.n = n

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        h = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp = torch.split(h, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1)
        q, k, v = (t.unflatten(-1, (attn.heads, -1)) for t in qkv.chunk(3, dim=-1))
        q, k = attn.norm_q(q), attn.norm_k(k)
        o = _attend(rot_half(q, *image_rotary_emb), rot_half(k, *image_rotary_emb), v, self.n)
        return attn.to_out(torch.cat([o, attn.mlp_act_fn(mlp)], dim=-1))


@torch.no_grad()
def to_half(block, n):
    """Permute q/k head dims in place and install the half-split processor."""
    attn = block.attn
    p, full = perm_for(attn.heads, attn.inner_dim // attn.heads)

    def rows(lin, idx, off=0):
        lin.weight[off:off + len(idx)] = lin.weight[off:off + len(idx)][idx].clone()
        if lin.bias is not None:
            lin.bias[off:off + len(idx)] = lin.bias[off:off + len(idx)][idx].clone()

    def norm(m):
        for name, w in m.named_parameters():
            assert w.shape == p.shape, (name, w.shape)
            w.copy_(w[p].clone())

    if hasattr(attn, "to_qkv_mlp_proj"):
        rows(attn.to_qkv_mlp_proj, full, 0)
        rows(attn.to_qkv_mlp_proj, full, attn.inner_dim)
        norm(attn.norm_q), norm(attn.norm_k)
        attn.set_processor(SingleHalf(n))
    else:
        for lin in (attn.to_q, attn.to_k, attn.add_q_proj, attn.add_k_proj):
            rows(lin, full)
        for m in (attn.norm_q, attn.norm_k, attn.norm_added_q, attn.norm_added_k):
            norm(m)
        attn.set_processor(DoubleHalf(n))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--txt", type=int, default=256)
    ap.add_argument("--q-chunks", type=int, default=16)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--convert", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((a.model / "transformer" / "config.json").read_text())
    st = a.model / "transformer" / "diffusion_pytorch_model.safetensors"
    cos, sin = C.rope(cfg, a.res, a.txt)
    args = SimpleNamespace(res=a.res, txt=a.txt, q_chunks=a.q_chunks)
    a.out.mkdir(parents=True, exist_ok=True)
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    import subprocess
    for name in ("Double2", "Single7"):
        ref, ex, ins, outs = C.build(name, cfg, args, st, cos, sin)
        new, _, _, _ = C.build(name, cfg, args, st, cos, sin)
        ref.eval(), new.eval()
        p = to_half(new.block, a.q_chunks)
        ex2 = ex[:-2] + (cos[:, p].contiguous(), sin[:, p].contiguous())
        with torch.no_grad():
            r, n = ref(*ex), new(*ex2)
        r, n = (r if isinstance(r, tuple) else (r,)), (n if isinstance(n, tuple) else (n,))
        print(f"[half] {name} torch fp32 rel = " + ", ".join(f"{((x - y).norm() / y.norm()).item():.2e}" for x, y in zip(n, r)), flush=True)
        if not a.convert:
            continue
        for tag, m, e in (("stock", ref, ex), ("half", new, ex2)):
            with torch.no_grad():
                tr = torch.jit.trace(m, e, strict=False)
            ml = ct.convert(tr, inputs=[ct.TensorType(name=i, shape=t.shape) for i, t in zip(ins, e)],
                            outputs=[ct.TensorType(name=o) for o in outs], minimum_deployment_target=ct.target.iOS18,
                            compute_precision=ct.precision.FLOAT16, convert_to="mlprogram", skip_model_load=True)
            ml = cto.linear_quantize_weights(ml, config=cto.OptimizationConfig(
                global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")))
            pkg = a.out / f"{name}_{tag}.mlpackage"
            ml.save(str(pkg))
            subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(a.out)], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["rm", "-rf", str(pkg)])
            cm = ct.models.CompiledMLModel(str(a.out / f"{name}_{tag}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE)
            o = cm.predict({i: t.numpy().astype(np.float32) for i, t in zip(ins, e)})
            for on, y in zip(outs, r):
                x = torch.from_numpy(np.asarray(o[on], dtype=np.float32))
                print(f"[half] {name} {tag} ANE int8 vs torch fp32 {on}: rel = {((x - y).norm() / y.norm()).item():.3e}", flush=True)
            del cm


if __name__ == "__main__":
    main()
