# Phase 4 / B2: equalisation search for one layer, exec'd inside the t5_layers.py control loop (raw weights in RAM).
# Scope: G (raw bf16 weights, cfg, P, L, h_in, h_out, spec, sims), np, C, T, L0, M (= t5_layers), json.
# SmoothQuant/AWQ-style per-input-channel c (c_j = xmax_j^a / wmax_j^(1-a), geometric mean 1), folded for free:
# c_att -> norm gain 1 / columns of q,k,v; c_o -> rows of v / columns of o; c_ff -> gain 2 / columns of wi0,wi1;
# c_wo -> rows of wi1 / columns of wo. Searched per group on the calibration prompts (coordinate-wise, alpha in
# {0.25, 0.5, 0.75}; kept only if >= 3 % better than none), then evaluated on all prompts. If it helps: the q8 file is
# replaced by the equalised one (the unequalised version is kept as layerNN_noeq_replaced.npz only until the layer
# passes), statistics, knobs, G1 and the int8 simulation are recomputed, and sims.json gets an "equalisation" entry.
import time, shutil
import torch

torch.set_grad_enabled(False)
raw, cfg, P, L, h_in, h_out = G["raw"], G["cfg"], G["P"], G["L"], G["h_in"], G["h_out"]
t_start = time.time()
cal = [i for i, p in enumerate(P) if p["group"] == "cal"]
SUB = T.SUBS
LIN = T.LIN


def f32(k):
    return torch.from_numpy((raw[k].astype(np.uint32) << 16).view(np.float32).copy())


def folded_tensor(k, c):
    """raw tensor k with the equalisation c folded in (float32)."""
    w = f32(k)
    ca, co, cf, cw = (c.get(x) for x in ("c_att", "c_o", "c_ff", "c_wo"))
    if k in (LIN["q"], LIN["k"]) and ca is not None:
        w = w / ca
    if k == LIN["v"]:
        if ca is not None:
            w = w / ca
        if co is not None:
            w = w / co[:, None]
    if k == LIN["o"] and co is not None:
        w = w * co
    if k == LIN["wi0"] and cf is not None:
        w = w / cf
    if k == LIN["wi1"]:
        if cf is not None:
            w = w / cf
        if cw is not None:
            w = w / cw[:, None]
    if k == LIN["wo"] and cw is not None:
        w = w * cw
    if k == SUB[5] and ca is not None:
        w = w * ca
    if k == SUB[9] and cf is not None:
        w = w * cf
    return w


def sd_folded(c, quant):
    """state dict with c folded, linears fake-quantised (int8 per row) if quant; built tensor by tensor."""
    sd = {}
    for k in SUB:
        w = folded_tensor(k, c)
        if quant and k in LIN.values():
            q, s = L0.quantise_rows(w.numpy())
            w = torch.from_numpy(q.astype(np.float32) * s[:, None])
        sd[k] = w
    return sd


def sim(c, idx, quant=True, spec=None):
    sd = sd_folded(c, quant)
    sp = dict(spec or G["spec"], prefolded=True)
    st = T.build_stage(cfg, sd, sp)
    del sd
    out = L0.run_stage(st, [h_in[i] for i in idx], sp["R"])
    del st
    return [M.to_hidden(h_in[i], o, sp) for i, o in zip(idx, out)]   # 'update' stages: residual added in fp32


def calm(outs):
    return C.layer_metrics([h_in[i] for i in cal], [h_out[i] for i in cal], outs)


# ---- input-channel maxima on the calibration prompts (baseline graph, raw weights)
sd0 = {k: f32(k) for k in SUB}
st0 = T.build_stage(cfg, sd0, dict(R_in=M.RVAL, R=M.RVAL, prefolded=True))
xm = {}
for i in cal:
    h = h_in[i]
    ins = T.stage_inputs(h, h.shape[0], M.RVAL)
    t = st0.taps(*[torch.from_numpy(ins[k]) for k in ("hidden", "key_bias", "row_mask")])
    for tap in ("lin_in_qkv", "lin_in_o", "lin_in_wi", "lin_in_wo"):
        v = t[tap][0, :h.shape[0]].abs().amax(0).numpy()
        xm[tap] = np.maximum(xm.get(tap, 0), v)
del st0
groups = dict(c_att=("lin_in_qkv", ["q", "k", "v"]), c_o=("lin_in_o", ["o"]), c_ff=("lin_in_wi", ["wi0", "wi1"]),
              c_wo=("lin_in_wo", ["wo"]))
wmax = {g: np.max([np.abs(sd0[LIN[l]].numpy()).max(0) for l in lins], 0) for g, (tap, lins) in groups.items()}
del sd0


def cvec(g, alpha):
    x = np.maximum(xm[groups[g][0]], 1e-6 * xm[groups[g][0]].max())
    c = x ** alpha / np.maximum(wmax[g], 1e-12) ** (1 - alpha)
    return torch.from_numpy((c / np.exp(np.mean(np.log(c)))).astype(np.float32))


m0 = calm(sim({}, cal))
search = dict(none=[m0["e_upd_all"], m0["e_upd_normal"]])
best = {}
for g in groups:
    cur = (m0["e_upd_normal"], 0.0)
    for alpha in (0.25, 0.5, 0.75):
        m = calm(sim({g: cvec(g, alpha)}, cal))
        search[f"{g}_a{alpha}"] = [m["e_upd_all"], m["e_upd_normal"]]
        C.plog(f"B L{L:02d} eq search {g} a{alpha}: cal e_upd_all {m['e_upd_all']:.5f} normal {m['e_upd_normal']:.5f} "
               f"(none {m0['e_upd_all']:.5f} / {m0['e_upd_normal']:.5f})")
        if m["e_upd_normal"] < cur[0] * 0.97:
            cur = (m["e_upd_normal"], alpha)
    best[g] = cur[1]
cs = {g: cvec(g, a) for g, a in best.items() if a > 0}
res = dict(search=search, chosen_alpha=best, rule="per group, alpha with the lowest cal e_upd_normal if >= 3% better than none")
if cs:
    full = sim(cs, list(range(len(P))))
    res["combined_all_prompts"] = M.metrics(P, h_in, h_out, full)
    comb_cal = res["combined_all_prompts"]["cal"]["e_upd_normal"]
    res["applied"] = comb_cal < m0["e_upd_normal"]
else:
    res["applied"] = False
if res["applied"]:
    q8 = M.q8_path(L)
    shutil.copy(q8, q8.with_name(f"layer{L:02d}_noeq_replaced.npz"))
    sdr = sd_folded(cs, quant=False)
    L0.save_q8(q8, sdr, dict(R_in=M.RVAL, R=M.RVAL, prefolded=True, alpha=best), f"layer {L}, equalisation {best}")
    np.savez(M.ldir(L) / "eq_cvecs.npz", **{g: c.numpy() for g, c in cs.items()})
    # statistics / knobs of the equalised layer (raw weights with c folded), G1, int8 simulation
    st = M.layer_stats(cfg, sdr, [x.astype(np.float32) for x in h_in], P, q8)
    shutil.copy(M.ldir(L) / "knobs.json", M.ldir(L) / "knobs_noeq.json")
    M.save_stats(L, st, "raw weights with the equalisation folded")
    z = np.load(q8)
    kn = M.choose_knobs(L, st["bound"], st["chmax"], {k: z[f"{k}_s"] for k in M.GROUP_OF}, st["max_score"])
    kn["range"] = M.range_report(kn, st)
    kn["equalisation"] = best
    (M.ldir(L) / "knobs.json").write_text(json.dumps(kn, indent=1, default=float))
    spec = M.knobs_to_spec(kn)
    sims = G["sims"]
    sims["noeq"] = dict(G1=sims.get("G1"), sim_int8=sims.get("sim_int8"))
    sims["G1"] = M.metrics(P, h_in, h_out, M.sim_stage(cfg, sdr, dict(spec, prefolded=True), h_in))
    del sdr
    sdq, _ = L0.load_q8(q8)
    sims["sim_int8"] = M.metrics(P, h_in, h_out, M.sim_stage(cfg, sdq, spec, h_in))
    del sdq
    sims["equalisation"] = res
    (M.ldir(L) / "sims.json").write_text(json.dumps(sims, indent=1, default=float))
    C.plog(f"B L{L:02d} equalisation applied {best}: G1 { {g: sims['G1'][g]['e_upd_all'] for g in sims['G1']} } int8 sim "
           f"{ {g: [round(sims['sim_int8'][g]['e_upd_all'], 5), round(sims['sim_int8'][g]['e_upd_normal'], 5)] for g in sims['sim_int8']} } "
           f"knobs a1 {kn['a1']} a2 {kn['a2']} ao {kn['ao']} e {kn['e']} rows {kn['rows_rescaled']}")
else:
    G["sims"]["equalisation"] = res
    (M.ldir(L) / "sims.json").write_text(json.dumps(G["sims"], indent=1, default=float))
    C.plog(f"B L{L:02d} equalisation not applied: {json.dumps(res, default=float)[:600]}")
RESULT = json.dumps(dict(applied=res["applied"], chosen=best, seconds=round(time.time() - t_start, 1)), default=float)
