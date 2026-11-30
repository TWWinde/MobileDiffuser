#!/usr/bin/env python3
"""umT5-XXL text embeddings for FastWan2.2 TI2V-5B, streamed layer by layer from the remote
text_encoder shards (HTTP Range; nothing large stored). fp32 torch on CPU, one layer in memory at a time.

Follows FastVideo's TextEncodingStage + t5_postprocess_text (T5Config tokenizer_kwargs: truncation, max_length
512, add_special_tokens, return_attention_mask, NO padding): the encoder runs on the real tokens only, the
last hidden state is then zero-padded to 512. The diffusers WanPipeline._get_t5_prompt_embeds variant
(prompt_clean, padding="max_length" 512 + attention mask, trim to seq_len, zero-pad) is computed alongside
in the same pass as a cross-check (it must match on the real tokens).

Usage (python = sd35m-env/bin/python, run under the watchdog):
  encode_wan_prompts.py selftest           streaming implementation vs transformers UMT5EncoderModel on a tiny
                                           random config (no download)
  encode_wan_prompts.py run [--layers K]   both prompts -> results/wan22_mac/embeds/{p0,p1}.npy ([512,4096] fp32)
                                           + tokens.json + encode_report.json; --layers K stops after K layers
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STAGE = HERE.parent.parent.parent / "coreml_wan22_5b_480x832_81f"
OUT = HERE.parent / "results" / "wan22_mac" / "embeds"
PROMPTS = {
    "p0": "A golden retriever runs through a field of sunflowers at sunset, cinematic lighting, slow motion, "
          "shallow depth of field.",
    "p1": "A cup of hot coffee on a wooden table by a window, steam rising in the morning light, a gentle camera "
          "push-in.",
}
MAXLEN = 512


def prompt_clean(text):
    """diffusers pipeline_wan.prompt_clean without ftfy (not installed): ftfy.fix_text is the identity on plain
    ASCII text such as the two prompts here (asserted)."""
    import html, re
    assert text.isascii(), "non-ASCII prompt: ftfy.fix_text would be needed"
    text = html.unescape(html.unescape(text)).strip()
    return re.sub(r"\s+", " ", text).strip()


def ext_mask(mask):
    """UMT5Stack.get_extended_attention_mask for an encoder: [B,1,1,S], 0 or finfo.min."""
    return (1.0 - mask[:, None, None, :].float()) * torch.finfo(torch.float32).min


def run_layer(cfg, sd, xs):
    """xs: list of (hidden [1,S,d], ext mask) -> list of new hidden (layer i of the encoder)."""
    from transformers.models.umt5.modeling_umt5 import UMT5Block
    blk = UMT5Block(cfg).eval()
    blk.load_state_dict(sd, strict=True)
    with torch.no_grad():
        out = [blk(h, attention_mask=m)[0] for h, m in xs]
    del blk
    return out


def final_norm(w, h, eps):
    var = h.float().pow(2).mean(-1, keepdim=True)
    return w * (h * torch.rsqrt(var + eps))


def cmd_selftest(a):
    from transformers import UMT5Config, UMT5EncoderModel
    torch.manual_seed(0)
    cfg = UMT5Config(vocab_size=100, d_model=64, d_kv=16, d_ff=96, num_layers=3, num_heads=4, feed_forward_proj="gated-gelu",
                     dense_act_fn="gelu_new", is_gated_act=True, relative_attention_num_buckets=32,
                     relative_attention_max_distance=128, dropout_rate=0.0)
    m = UMT5EncoderModel(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.3)
    L, S = 11, 40
    ids = torch.randint(2, 100, (1, L))
    ids_pad = torch.cat([ids, torch.zeros(1, S - L, dtype=torch.long)], 1)
    mask_pad = torch.cat([torch.ones(1, L), torch.zeros(1, S - L)], 1).long()
    with torch.no_grad():
        ref_pad = m(ids_pad, attention_mask=mask_pad).last_hidden_state
        ref = m(ids, attention_mask=torch.ones(1, L, dtype=torch.long)).last_hidden_state
    sd = m.state_dict()
    emb = sd["shared.weight"]
    xs = [(emb[ids_pad], ext_mask(mask_pad)), (emb[ids], ext_mask(torch.ones(1, L)))]
    for i in range(cfg.num_layers):
        p = f"encoder.block.{i}."
        out = run_layer(cfg, {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}, xs)
        xs = [(o, x[1]) for o, x in zip(out, xs)]
    w = sd["encoder.final_layer_norm.weight"]
    y_pad, y = final_norm(w, xs[0][0], cfg.layer_norm_epsilon), final_norm(w, xs[1][0], cfg.layer_norm_epsilon)
    r = dict(stream_vs_hf_padded=float((y_pad - ref_pad).abs().max()), stream_vs_hf_real=float((y - ref).abs().max()),
             padded_vs_real_on_real_tokens=float((y_pad[:, :L] - y).abs().max()), ref_scale=float(ref.abs().max()))
    print("[selftest]", json.dumps(r))
    assert r["stream_vs_hf_padded"] < 1e-4 * r["ref_scale"] and r["stream_vs_hf_real"] < 1e-4 * r["ref_scale"]


def cmd_run(a):
    import wan22_http as H
    from transformers import T5TokenizerFast, UMT5Config
    OUT.mkdir(parents=True, exist_ok=True)
    tok = T5TokenizerFast.from_pretrained(str(STAGE / "tokenizer"))
    cfg = UMT5Config.from_json_file(str(STAGE / "text_encoder" / "config.json"))
    cfg.dropout_rate = 0.0
    idx = json.loads((STAGE / "text_encoder" / "model.safetensors.index.json").read_text())["weight_map"]
    rep = dict(prompts=PROMPTS, layers=[])
    xs, meta = [], {}
    for name, p in PROMPTS.items():
        fv = tok([p], truncation=True, max_length=MAXLEN, add_special_tokens=True, return_attention_mask=True,
                 return_tensors="pt")                                   # FastVideo (no padding)
        dp = tok([prompt_clean(p)], padding="max_length", max_length=MAXLEN, truncation=True, add_special_tokens=True,
                 return_attention_mask=True, return_tensors="pt")       # diffusers
        L = int(fv.attention_mask.sum())
        Ld = int(dp.attention_mask.sum())
        same_ids = bool(torch.equal(fv.input_ids[0], dp.input_ids[0, :Ld])) and L == Ld
        meta[name] = dict(tokens=L, tokens_diffusers=Ld, ids_identical=same_ids, prompt_clean_changes=prompt_clean(p) != p,
                          ids=fv.input_ids[0].tolist(), pieces=tok.convert_ids_to_tokens(fv.input_ids[0]))
        print(f"{name}: {L} tokens (diffusers {Ld}), ids identical {same_ids}", flush=True)
        xs.append([name, "fastvideo", fv.input_ids, fv.attention_mask])
        xs.append([name, "diffusers", dp.input_ids, dp.attention_mask])
    (OUT / "tokens.json").write_text(json.dumps(meta, indent=1))
    rows = sorted({int(i) for x in xs for i in x[2][0].tolist()})
    t0 = time.time()
    emb = H.fetch_rows("text_encoder/" + idx["shared.weight"], "shared.weight", rows)
    rep["embedding_rows"] = dict(n=len(rows), s=round(time.time() - t0, 1), bytes=len(rows) * 4096 * 2)
    hs = [(torch.stack([emb[int(i)] for i in x[2][0]]).float()[None], ext_mask(x[3])) for x in xs]
    nl = cfg.num_layers if a.layers is None else a.layers
    for i in range(nl):
        p = f"encoder.block.{i}."
        names = [k for k in idx if k.startswith(p)]
        sd, nb, dt = {}, 0, 0.0
        for shard in sorted({idx[k] for k in names}):
            t, b, d = H.fetch_tensors("text_encoder/" + shard, [k for k in names if idx[k] == shard], verbose=False)
            sd.update(t)
            nb, dt = nb + b, dt + d
        sd = {k[len(p):]: v.float() for k, v in sd.items()}
        wmax = max(float(v.abs().max()) for v in sd.values())
        tc = time.time()
        new = run_layer(cfg, sd, hs)
        del sd
        hs = [(o, h[1]) for o, h in zip(new, hs)]
        st = dict(layer=i, fetch_bytes=nb, fetch_s=round(dt, 1), compute_s=round(time.time() - tc, 1), max_abs_weight=wmax)
        for k, x in enumerate(xs):
            L = int(x[3].sum())
            h = hs[k][0][0, :L]
            st[f"{x[0]}_{x[1]}_maxabs"] = float(h.abs().max())
            st[f"{x[0]}_{x[1]}_finite"] = bool(torch.isfinite(hs[k][0]).all())
        for k in range(0, len(xs), 2):   # fastvideo (real tokens) vs diffusers (padded + mask) on the real tokens
            L = int(xs[k][3].sum())
            a_, b_ = hs[k][0][0, :L].double(), hs[k + 1][0][0, :L].double()
            st[f"{xs[k][0]}_rel_fv_vs_diffusers"] = float((a_ - b_).norm() / b_.norm())
        rep["layers"].append(st)
        print(json.dumps(st), flush=True)
        ok = all(v for kk, v in st.items() if kk.endswith("finite"))
        if not ok or any(v > 1e-3 for kk, v in st.items() if kk.endswith("rel_fv_vs_diffusers")):
            rep["abort"] = f"layer {i}: non-finite or fastvideo/diffusers mismatch"
            (OUT / "encode_report.json").write_text(json.dumps(rep, indent=1))
            sys.exit(f"ABORT {rep['abort']}")
    if nl == cfg.num_layers:
        fw, _, _ = H.fetch_tensors("text_encoder/" + idx["encoder.final_layer_norm.weight"],
                                   ["encoder.final_layer_norm.weight"], verbose=False)
        w = fw["encoder.final_layer_norm.weight"].float()
        res = {}
        for k, x in enumerate(xs):
            L = int(x[3].sum())
            y = final_norm(w, hs[k][0], cfg.layer_norm_epsilon)[0]
            e = torch.zeros(MAXLEN, 4096)
            e[:L] = y[:L]                      # beyond the real length: zero (both pipelines)
            res[(x[0], x[1])] = e
        fin = {}
        for name in PROMPTS:
            e, d = res[(name, "fastvideo")], res[(name, "diffusers")]
            np.save(OUT / f"{name}.npy", e.numpy().astype(np.float32))
            np.save(OUT / f"{name}_diffusers_padded.npy", d.numpy().astype(np.float32))
            L = meta[name]["tokens"]
            fin[name] = dict(tokens=L, finite=bool(torch.isfinite(e).all()), rel_fv_vs_diffusers=float((e - d).double().norm() / d.double().norm()),
                             maxabs_fv_vs_diffusers=float((e - d).abs().max()), token_norm_mean=float(e[:L].norm(dim=-1).mean()),
                             token_norm_min=float(e[:L].norm(dim=-1).min()), token_norm_max=float(e[:L].norm(dim=-1).max()),
                             maxabs=float(e.abs().max()), pad_zero=bool((e[L:] == 0).all()))
        a0, a1 = res[("p0", "fastvideo")], res[("p1", "fastvideo")]
        L0, L1 = meta["p0"]["tokens"], meta["p1"]["tokens"]
        m0, m1 = a0[:L0].mean(0), a1[:L1].mean(0)
        fin["p0_vs_p1_mean_token_cosine"] = float(torch.nn.functional.cosine_similarity(m0, m1, dim=0))
        rep["final"] = fin
        print(json.dumps(fin, indent=1))
    rep["total_s"] = round(time.time() - t0, 1)
    (OUT / "encode_report.json").write_text(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    c = sp.add_parser("run")
    c.add_argument("--layers", type=int)
    a = ap.parse_args()
    {"selftest": cmd_selftest, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
