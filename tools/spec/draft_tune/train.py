"""train.py --feats DIR --head DIR --out DIR [...]: fine-tune the EAGLE-3 head (one layer, the serving shape) on the
target's own outputs, CPU, starting from --head's weights.

Objective (EAGLE-3 training-time test, 2 steps, as serving drafts 2):
- step 1, every row p: x = [rms(E[S[p+1]]), rms(H[p])], H = fc(aux[p]); causal attention over the step-1 K/V at RoPE
  position p; h = attn + H; h2 = mlp(rms(h)) + h; logits = lm(rms(h2)) on the draft vocabulary -> S[p+2].
- step 2: x = [rms(E[S[p+2]]), rms(h2_1[p])] at RoPE position p+1, attending the step-1 K/V at positions <= p and its
  own K/V (what the serving chain sees); h, h2 as above -> S[p+3]. Weight --w2.
- cross-entropy on the served (target) tokens, output rows only (p >= P-1), targets outside the draft vocabulary
  skipped. The target's embedding is frozen (the head has none of its own).
Held-out eval (the held split): per kind, step-1 top-1 (a1), step-2 top-1 given step 1 right (a2|1), and a tokens-a-step
proxy 1 + a1 + a1*a2|1; tool rows also per JSON class of the target token (argument text, key, structure, closing
quote, literal, tag). The best checkpoint by the tool proxy, with chat within --chat-tol of the start, is saved."""
import argparse
import glob
import json
import math
import os
import random
import shutil
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--feats", required=True); ap.add_argument("--head", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--accum", type=int, default=8); ap.add_argument("--w2", type=float, default=0.8)
ap.add_argument("--warmup", type=int, default=50); ap.add_argument("--eval-every", type=int, default=100)
ap.add_argument("--threads", type=int, default=90); ap.add_argument("--chat-tol", type=float, default=0.01)
ap.add_argument("--max-train", type=int, default=0); ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--wd", type=float, default=0.0)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(0)
random.seed(0)
os.makedirs(a.out, exist_ok=True)

cfg = json.load(open(f"{a.head}/config.json"))
H, NH, NKV, HD, I = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["intermediate_size"]
EPS, THETA = cfg["rms_norm_eps"], cfg["rope_theta"]
sd0 = load_file(f"{a.head}/model.safetensors")
print("head keys", {k: tuple(v.shape) for k, v in sd0.items()}, flush=True)
d2t = sd0["d2t"].long()
Vd = d2t.numel()
tgt_of_draft = torch.arange(Vd) + d2t
t2d = torch.full((cfg["vocab_size"],), -1, dtype=torch.long)
t2d[tgt_of_draft] = torch.arange(Vd)
TRAIN_KEYS = [k for k in sd0 if k not in ("d2t", "t2d")]
P = {k: torch.nn.Parameter(sd0[k].float().clone()) for k in TRAIN_KEYS}

# the target's input embedding (frozen)
mdir = open("/tmp/model_dir").read().strip()
idx = json.load(open(f"{mdir}/model.safetensors.index.json"))["weight_map"]
ek = [k for k in idx if k.endswith("embed_tokens.weight") and "visual" not in k][0]
EMB = load_file(f"{mdir}/{idx[ek]}")[ek].to(torch.bfloat16)
print("embedding", ek, tuple(EMB.shape), flush=True)

inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))


def cos_sin(pos):
    f = pos.double()[:, None] * inv[None]
    e = torch.cat([f, f], -1)
    return e.cos().float(), e.sin().float()


def rot(x, cos, sin):  # [T, h, d]
    h = x.shape[-1] // 2
    return x * cos[:, None] + torch.cat([-x[..., h:], x[..., :h]], -1) * sin[:, None]


def rms(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)) * w


def qkv(x, pos):
    T = x.shape[0]
    q = (x @ P["midlayer.self_attn.q_proj.weight"].T).view(T, NH, HD)
    k = (x @ P["midlayer.self_attn.k_proj.weight"].T).view(T, NKV, HD)
    v = (x @ P["midlayer.self_attn.v_proj.weight"].T).view(T, NKV, HD)
    c, s = cos_sin(pos)
    return rot(q, c, s), rot(k, c, s), v


def mlp_out(h):
    m = rms(h, P["midlayer.post_attention_layernorm.weight"])
    g = m @ P["midlayer.mlp.gate_proj.weight"].T
    u = m @ P["midlayer.mlp.up_proj.weight"].T
    return (F.silu(g) * u) @ P["midlayer.mlp.down_proj.weight"].T + h


def inputs(emb, hid):
    return torch.cat([rms(emb, P["midlayer.input_layernorm.weight"]), rms(hid, P["midlayer.hidden_norm.weight"])], -1)


def forward(S, aux, lo):
    """S [T] ids, aux [T, 3H]; rows p in [0, T-2) (step 1 needs S[p+1], predicts S[p+2]). Returns the step-1 and step-2
    logits on rows >= lo (draft vocab), for targets S[lo+2:], S[lo+3:]."""
    T = S.shape[0]
    R = T - 2
    g = NH // NKV
    with torch.autocast("cpu", dtype=torch.bfloat16):
        hid = aux[:R].float() @ P["fc.weight"].T
        x1 = inputs(EMB[S[1:R + 1]].float(), hid)
        pos = torch.arange(R)
        q1, k1, v1 = qkv(x1, pos)
        o1 = F.scaled_dot_product_attention(q1.transpose(0, 1)[None], k1.transpose(0, 1)[None],
                                            v1.transpose(0, 1)[None], is_causal=True, enable_gqa=True)[0]
        h1 = o1.transpose(0, 1).reshape(R, NH * HD) @ P["midlayer.self_attn.o_proj.weight"].T + hid
        h2_1 = mlp_out(h1)
        lg1 = rms(h2_1[lo:], P["norm.weight"]) @ P["lm_head.weight"].T
        # step 2 on rows lo..R-2 (needs S[p+2] as input, S[p+3] as target)
        R2 = R - 1
        x2 = inputs(EMB[S[2:R2 + 2]].float(), h2_1[:R2])
        q2, k2, v2 = qkv(x2, torch.arange(R2) + 1)
        q2l = q2[lo:]                                                        # [n, NH, HD]
        n = q2l.shape[0]
        K1 = k1.repeat_interleave(g, 1)                                      # [R, NH, HD]
        V1 = v1.repeat_interleave(g, 1)
        sc = torch.einsum("nhd,thd->hnt", q2l.float(), K1.float()) / math.sqrt(HD)   # [NH, n, R]
        rows = torch.arange(lo, lo + n)
        mask = torch.arange(R)[None, :] <= rows[:, None]
        sc = sc.masked_fill(~mask[None], float("-inf"))
        k2l = k2[lo:].repeat_interleave(g, 1)
        v2l = v2[lo:].repeat_interleave(g, 1)
        ss = (q2l.float() * k2l.float()).sum(-1).transpose(0, 1)[..., None] / math.sqrt(HD)  # [NH, n, 1]
        pr = torch.softmax(torch.cat([sc, ss], -1), -1)
        o2 = torch.einsum("hnt,thd->nhd", pr[..., :R], V1.float()) + pr[..., R:].transpose(0, 1) * v2l.float()
        h_2 = o2.reshape(n, NH * HD) @ P["midlayer.self_attn.o_proj.weight"].T + h2_1[lo:R2]
        h2_2 = mlp_out(h_2)
        lg2 = rms(h2_2, P["norm.weight"]) @ P["lm_head.weight"].T
    return lg1.float(), lg2.float()


# JSON class of each output token (tool rows), by a character scanner over the decoded output
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(mdir)
CLASSES = ("arg_text", "key", "structure", "close_quote", "literal", "tag")


def token_classes(out_ids):
    pieces = [tok.decode([t]) for t in out_ids]
    cls, stack, in_str, esc, is_key, started, expect_key = [], [], False, False, False, False, False
    for pc in pieces:
        c0, closed = None, False
        for ch in pc:
            if not started or not stack:
                if not started and ch == "{":
                    started, stack, expect_key = True, ["o"], True
                    c0 = c0 or "structure"
                else:
                    c0 = c0 or "tag"
                continue
            if in_str:
                if c0 is None:
                    c0 = "key" if is_key else "arg_text"
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                    closed = closed or not is_key
            elif ch == '"':
                in_str, is_key = True, expect_key
                c0 = c0 or "structure"
            elif ch == "{":
                stack.append("o"); expect_key = True; c0 = c0 or "structure"
            elif ch == "[":
                stack.append("a"); expect_key = False; c0 = c0 or "structure"
            elif ch in "}]":
                stack.pop(); c0 = c0 or "structure"
            elif ch == ":":
                expect_key = False; c0 = c0 or "structure"
            elif ch == ",":
                expect_key = stack[-1] == "o"; c0 = c0 or "structure"
            elif not ch.isspace():
                c0 = c0 or "literal"
        if closed and c0 == "arg_text" and pc.lstrip().startswith('"'):
            c0 = "close_quote"
        cls.append(c0 or "structure")
    return cls


files = sorted(glob.glob(f"{a.feats}/*.pt"))
meta = []
for f in files:
    d = torch.load(f, mmap=True)
    meta.append((f, d["kind"], d["split"], d["P"], d["ids"].numel()))
train = [m for m in meta if m[2] == "train"]
held = [m for m in meta if m[2] == "held"]
if a.max_train:
    random.shuffle(train)
    train = train[: a.max_train]
print(f"train {len(train)} rows ({sum(m[4] for m in train)} tokens), held {len(held)}", flush=True)
held_cls = {}
for f, kind, _, Pl, _ in held:
    if kind == "tool":
        ids = torch.load(f, mmap=True)["ids"]
        held_cls[f] = token_classes(ids[Pl:].tolist())


def evaluate():
    st = {}
    with torch.no_grad():
        for f, kind, _, Pl, T in held:
            d = torch.load(f)
            S, aux = d["ids"], d["aux"]
            lo = Pl - 1
            if T - 3 <= lo:
                continue
            lg1, lg2 = forward(S, aux, lo)
            p1 = tgt_of_draft[lg1.argmax(-1)]                 # rows lo..T-3 -> S[lo+2 .. T-1]
            p2 = tgt_of_draft[lg2.argmax(-1)]                 # rows lo..T-4 -> S[lo+3 .. T-1]
            ok1 = (p1 == S[lo + 2:]).float()
            ok2 = (p2 == S[lo + 3:]).float()
            n2 = ok2.numel()
            both = ok1[:n2] * ok2
            for key, sel in [(kind, slice(None))]:
                s = st.setdefault(key, [0.0, 0.0, 0.0, 0])
                s[0] += ok1[:n2].sum().item(); s[1] += both.sum().item(); s[3] += n2
            if kind == "tool":
                cl = held_cls[f]           # class of output token j = S[Pl + j]; row p targets S[p+2] -> j = p + 2 - Pl
                for r in range(n2):
                    c = cl[r + 1]          # p = lo + r -> j = r + 1
                    s = st.setdefault("tool/" + c, [0.0, 0.0, 0.0, 0])
                    s[0] += ok1[r].item(); s[1] += both[r].item(); s[3] += 1
    res = {}
    for k, (a1, b, _, n) in st.items():
        res[k] = {"n": n, "a1": a1 / n, "a2|1": b / max(a1, 1), "proxy": 1 + a1 / n + b / n}
    return res


def show(tag, res):
    for k in sorted(res):
        r = res[k]
        print(f"EVAL {tag} {k:18s} n={r['n']:6d} a1={r['a1']:.4f} a2|1={r['a2|1']:.4f} proxy={r['proxy']:.4f}", flush=True)


t0 = time.time()
base = evaluate()
show("start", base)
json.dump({"start": base}, open(f"{a.out}/eval_start.json", "w"))
if a.eval_only:
    raise SystemExit
opt = torch.optim.AdamW(list(P.values()), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
total = int(len(train) * a.epochs / a.accum)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(total, 1)))))
best, best_res, step, order, ntok = -1.0, None, 0, [], 0
hist = [{"step": 0, "res": base}]


def save(path):
    os.makedirs(path, exist_ok=True)
    sd = {k: P[k].detach().to(sd0[k].dtype).contiguous() for k in TRAIN_KEYS}
    for k in sd0:
        if k not in sd:
            sd[k] = sd0[k]
    save_file(sd, f"{path}/model.safetensors", metadata={"format": "pt"})
    shutil.copy(f"{a.head}/config.json", f"{path}/config.json")


print(f"optimizer steps {total}, lr {a.lr}, accum {a.accum}", flush=True)
while step < total:
    if not order:
        order = list(range(len(train)))
        random.shuffle(order)
    loss_acc, n_acc = 0.0, 0
    for _ in range(a.accum):
        if not order:
            order = list(range(len(train))); random.shuffle(order)
        f, kind, _, Pl, T = train[order.pop()]
        d = torch.load(f)
        S, aux = d["ids"], d["aux"]
        lo = Pl - 1
        if T - 4 <= lo:
            continue
        lg1, lg2 = forward(S, aux, lo)
        y1, y2 = t2d[S[lo + 2:]], t2d[S[lo + 3:]]
        l1 = F.cross_entropy(lg1, y1.clamp(min=0), reduction="none")[y1 >= 0].mean()
        l2 = F.cross_entropy(lg2, y2.clamp(min=0), reduction="none")[y2 >= 0].mean()
        loss = (l1 + a.w2 * l2) / a.accum
        loss.backward()
        loss_acc += loss.item(); n_acc += 1; ntok += T
    torch.nn.utils.clip_grad_norm_(list(P.values()), 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    step += 1
    if step % 10 == 0:
        print(f"STEP {step}/{total} loss {loss_acc:.4f} lr {sched.get_last_lr()[0]:.2e} {ntok / (time.time() - t0):.0f} tok/s "
              f"{time.time() - t0:.0f}s", flush=True)
    if step % a.eval_every == 0 or step == total:
        res = evaluate()
        show(f"step{step}", res)
        hist.append({"step": step, "res": res})
        json.dump(hist, open(f"{a.out}/eval_hist.json", "w"))
        chat_ok = res["chat"]["proxy"] >= base["chat"]["proxy"] - a.chat_tol
        if chat_ok and res["tool"]["proxy"] > best:
            best, best_res = res["tool"]["proxy"], res
            save(f"{a.out}/best")
            json.dump({"step": step, "res": res}, open(f"{a.out}/best/eval.json", "w"))
            print(f"BEST step {step} tool proxy {best:.4f} chat {res['chat']['proxy']:.4f}", flush=True)
save(f"{a.out}/last")
print(f"TRAIN DONE {time.time() - t0:.0f}s best tool proxy {best:.4f}", flush=True)
