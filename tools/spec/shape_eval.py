"""Draft-shape acceptance, teacher-forced on greedy outputs, target on CPU (HF bf16), EAGLE-3 head (AngelSlim).
For every verify start m (S[m] the last emitted token), walks the TRUE continuation S[m+1..m+D] through the draft
head (step 1 from the target's aux features at m-1 and S[m]; later steps from the draft's own pre-norm hidden, as in
spec_accept.py) and records, at each depth, the rank of the true token in the draft's ranking (raw, and with the
forced-tool-call grammar mask applied to the draft logits), and the draft's top-1 probability. Any tree of draft
token ranks (a chain is ranks 0,0,0...) then accepts the longest root path whose ranks match the true path; only
nodes on the true path matter, so the ranks are enough to score every chain and tree offline.
Depth steps run batched over all starts (each start attends to the teacher-forced draft cache below m plus its own
chain).
Usage: shape_eval.py --eagle DIR --samples a.json[,b.json] --kinds chat,tool,... --out o.pt [--D 5] [--shard i/n]"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spec_accept import Eagle3, rms, rope_cos_sin, rot
from acc_common import tool_grammar

RCAP = 99


def step_batched(E, emb, hid, pos, Kf, Vf, plen, Kc, Vc):
    """One draft layer for M rows. Row r attends to Kf[:plen[r]] (shared teacher-forced cache), its chain keys
    Kc[r] ([c, nkv, hd], c >= 0) and itself. Returns h2, logits, k, v."""
    w = E.w
    e = rms(emb, w["input_layernorm.weight"], E.eps)
    hn = rms(hid, w["hidden_norm.weight"], E.eps)
    resid = hn if E.nbr else hid
    x = torch.cat([e, hn], -1)
    M = x.shape[0]
    q = (x @ w["self_attn.q_proj.weight"].T).view(M, E.nh, E.hd)
    k = (x @ w["self_attn.k_proj.weight"].T).view(M, E.nkv, E.hd)
    v = (x @ w["self_attn.v_proj.weight"].T).view(M, E.nkv, E.hd)
    cos, sin = rope_cos_sin(pos, E.theta, E.hd)
    q, k = rot(q, cos, sin), rot(k, cos, sin)
    g = E.nh // E.nkv
    sc = 1.0 / (E.hd ** 0.5)
    qg = q.view(M, E.nkv, g, E.hd)
    s1 = torch.einsum("mkgd,tkd->mkgt", qg, Kf) * sc                      # [M, nkv, g, Tk]
    cols = torch.arange(Kf.shape[0])
    s1 = s1.masked_fill(~(cols[None, :] < plen[:, None])[:, None, None, :], float("-inf"))
    Kl = torch.cat([Kc, k[:, None]], 1)                                    # [M, c+1, nkv, hd]
    Vl = torch.cat([Vc, v[:, None]], 1)
    s2 = torch.einsum("mkgd,mckd->mkgc", qg, Kl) * sc
    p = torch.softmax(torch.cat([s1, s2], -1), -1)
    o = torch.einsum("mkgt,tkd->mkgd", p[..., : Kf.shape[0]], Vf) + torch.einsum("mkgc,mckd->mkgd", p[..., Kf.shape[0]:], Vl)
    o = o.reshape(M, -1) @ w["self_attn.o_proj.weight"].T
    h = o + resid
    m = rms(h, w["post_attention_layernorm.weight"], E.eps)
    m = (F.silu(m @ w["mlp.gate_proj.weight"].T) * (m @ w["mlp.up_proj.weight"].T)) @ w["mlp.down_proj.weight"].T
    h2 = m + h
    logits = rms(h2, E.norm, E.eps) @ E.lm.T
    return h2, logits, k, v


def ranks_of(logits, tgt_d, allowed=None):
    """rank of the true draft-vocab id in each row (RCAP if outside the draft vocab or masked out)."""
    lg = logits if allowed is None else logits.masked_fill(~allowed, float("-inf"))
    tv = lg.gather(1, tgt_d.clamp(min=0)[:, None])
    r = (lg > tv).sum(1)
    bad = (tgt_d < 0) | torch.isinf(tv[:, 0])
    return torch.where(bad, torch.full_like(r, RCAP), r.clamp(max=RCAP))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eagle", required=True); ap.add_argument("--samples", required=True)
    ap.add_argument("--kinds", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--D", type=int, default=5); ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--layers", default="2,24,45")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    mdir = open("/tmp/model_dir").read().strip()
    proc = AutoProcessor.from_pretrained(mdir)
    tok = proc.tokenizer
    samples = []
    for f in a.samples.split(","):
        samples += json.load(open(f))
    if a.kinds:
        samples = [s for s in samples if s["kind"] in a.kinds.split(",")]
    samples.sort(key=lambda s: (s["kind"], s["i"]))
    si, sn = map(int, a.shard.split("/"))
    samples = samples[si::sn]
    if a.limit:
        samples = samples[: a.limit]
    t0 = time.time()
    tgt = AutoModelForImageTextToText.from_pretrained(mdir, dtype=torch.bfloat16).eval()
    print(f"target loaded {time.time() - t0:.0f}s", flush=True)
    lm = tgt.model.language_model
    vocab = tgt.config.text_config.vocab_size
    E = Eagle3(a.eagle, lm.embed_tokens.weight.detach().float())
    Vd = E.lm.shape[0]
    t2d = torch.full((vocab,), -1, dtype=torch.long)
    t2d[torch.arange(Vd) + E.d2t] = torch.arange(Vd)
    LS = [int(x) for x in a.layers.split(",")]
    cg = None
    rows = []
    for s in samples:
        t1 = time.time()
        S = torch.tensor(s["prompt_ids"] + s["output_ids"])
        P, T = len(s["prompt_ids"]), S.shape[0]
        D = a.D
        with torch.no_grad():
            kw = {}
            if s.get("image"):
                m = [{"role": "user", "content": [{"type": "image", "image": s["image"]}, {"type": "text", "text": s["text_in"]}]}]
                inp = proc.apply_chat_template(m, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
                assert inp["input_ids"][0].tolist() == s["prompt_ids"], "image prompt ids differ"
                kw = {k: v for k, v in inp.items() if k not in ("input_ids", "attention_mask")}
                if "mm_token_type_ids" in kw:   # extend over the output tokens (text)
                    mt_ = kw["mm_token_type_ids"]
                    kw["mm_token_type_ids"] = torch.cat([mt_, torch.zeros(1, T - mt_.shape[1], dtype=mt_.dtype)], 1)
            o = tgt.model(input_ids=S[None], attention_mask=torch.ones(1, T, dtype=torch.long), output_hidden_states=True, **kw)
            hs = o.hidden_states
            feats = torch.cat([hs[l][0] for l in LS], -1).float()
            tl = tgt.lm_head(o.last_hidden_state[0, P - 1:]).float()          # predicts S[P..T]
            # grammar masks for output positions (tool_g): allowed[q] for predicting S[P+q]
            allowed_t = None
            if s["kind"] in ("tool_g", "tool_s"):
                import xgrammar as xgr
                cg = tool_grammar(tok, vocab, strict=s["kind"] == "tool_s")
                mt = xgr.GrammarMatcher(cg)
                bm = xgr.allocate_token_bitmask(1, vocab)
                al = []
                for q in range(T - P):
                    mt.fill_next_token_bitmask(bm)
                    z = torch.zeros(1, vocab)
                    xgr.apply_token_bitmask_inplace(z, bm)
                    al.append(~torch.isinf(z[0]))
                    if not mt.accept_token(int(S[P + q])):
                        print(f"GRAMMAR reject at q={q} tok={int(S[P + q])}", flush=True)
                        al.append(torch.ones(vocab, dtype=torch.bool)); break
                while len(al) < T - P:
                    al.append(torch.ones(vocab, dtype=torch.bool))
                allowed_t = torch.stack(al[: T - P])                          # [n, vocab]
                tl_m = tl[:-1].masked_fill(~allowed_t, float("-inf"))
                agree = (tl_m.argmax(-1) == S[P:]).float().mean().item()
                nforced = int((allowed_t.sum(1) == 1).sum())
            else:
                agree = (tl[:-1].argmax(-1) == S[P:]).float().mean().item()
                nforced = 0
            # teacher-forced draft over all positions: position i takes (feat i, S[i+1])
            hid = feats[: T - 1] @ E.fc.T
            pos = torch.arange(T - 1)
            h2, pred, Kf, Vf = E.layer(E.embed[S[1:]].float(), hid, pos)
            ms = torch.arange(P, T - 1)                                         # starts
            M = ms.shape[0]
            # depth-1 logits come from position m-1
            lg1 = rms(h2[ms - 1], E.norm, E.eps) @ E.lm.T
            R_raw = torch.full((M, D), RCAP, dtype=torch.long)
            R_msk = torch.full((M, D), RCAP, dtype=torch.long)
            PT = torch.zeros(M, D)
            NF = torch.zeros(M, D, dtype=torch.bool)                          # forced (one allowed token)
            h = h2[ms - 1]
            Kc = torch.zeros(M, 0, E.nkv, E.hd); Vc = torch.zeros(M, 0, E.nkv, E.hd)
            lg = lg1
            for j in range(1, D + 1):
                tpos = ms + j                                                   # true token index predicted
                valid = tpos < T
                tt = S[tpos.clamp(max=T - 1)]
                td = t2d[tt]
                R_raw[:, j - 1] = torch.where(valid, ranks_of(lg, td), RCAP)
                PT[:, j - 1] = torch.softmax(lg, -1).max(-1).values
                if allowed_t is not None:
                    q = (tpos - P).clamp(max=T - P - 1)
                    alw_t = allowed_t[q]                                         # [M, vocab]
                    alw_d = alw_t[:, torch.arange(Vd) + E.d2t]                  # [M, Vd]
                    forced = alw_t.sum(1) == 1
                    rm = ranks_of(lg, td, alw_d)
                    rm = torch.where(forced, torch.zeros_like(rm), rm)          # the grammar names the token
                    R_msk[:, j - 1] = torch.where(valid, rm, RCAP)
                    NF[:, j - 1] = forced & valid
                if j == D:
                    break
                # next depth along the true path: input S[m+j] at position m+j-1, hidden = this depth's h2
                emb = E.embed[S[(ms + j).clamp(max=T - 1)]].float()
                plen = ms
                h, lg, k, v = step_batched(E, emb, h, ms + j - 1, Kf, Vf, plen, Kc, Vc)
                Kc = torch.cat([Kc, k[:, None]], 1); Vc = torch.cat([Vc, v[:, None]], 1)
            # sanity: chain-of-ranks k=1 agrees with the teacher-forced pred
            tf = (R_raw[:, 0] == 0).float().mean().item()
        row = {"kind": s["kind"], "i": s["i"], "P": P, "n": T - P, "S": S.tolist(), "agree": agree, "nforced": nforced,
               "R_raw": R_raw, "R_msk": R_msk if allowed_t is not None else None, "PT": PT, "NF": NF}
        rows.append(row)
        print(f"ROW {s['kind']} {s['i']} P={P} n={T - P} agree={agree:.3f} forced={nforced} tf1={tf:.3f} "
              f"chain_r0={[round((R_raw[:, :j] == 0).all(1).float().mean().item(), 3) for j in range(1, D + 1)]} "
              f"{time.time() - t1:.0f}s", flush=True)
        torch.save(rows, a.out)


if __name__ == "__main__":
    main()
