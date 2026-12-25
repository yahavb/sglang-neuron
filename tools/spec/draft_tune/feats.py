"""feats.py <gen jsonl> <out dir> <worker> <workers> [threads]: the target's EAGLE-3 features on CPU (HF bf16), the
inputs the head reads in serving: hidden_states[2], [24], [45] (layers 1 / 23 / 44, eagle3.AUX_LAYERS), concatenated
[T, 6144] bf16 over prompt + output ids, one file <out>/<id>.pt each ({"ids", "P", "aux", "agree"}: agree = the CPU
target's argmax vs the served output). Rows with no output ids are skipped (tool calls cut at max_tokens kept); existing files too."""
import json
import os
import sys
import time

import torch

src, out, w, nw = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
torch.set_num_threads(int(sys.argv[5]) if len(sys.argv) > 5 else 46)
os.makedirs(out, exist_ok=True)
rows = [json.loads(ln) for ln in open(src) if ln.strip()]
rows = [r for r in rows if r.get("output_ids") and r.get("prompt_ids")]
import random  # noqa: E402

rows.sort(key=lambda r: (r["split"] != "held", r["id"]))
held, train = [r for r in rows if r["split"] == "held"], [r for r in rows if r["split"] != "held"]
random.Random(7).shuffle(train)
rows = held + train  # held first, then train in a fixed shuffled order (a partial run is a balanced subset)
mine = [r for i, r in enumerate(rows) if i % nw == w and not os.path.exists(f"{out}/{r['id']}.pt")]
from transformers import AutoModelForImageTextToText  # noqa: E402

t0 = time.time()
m = AutoModelForImageTextToText.from_pretrained(open("/tmp/model_dir").read().strip(), dtype=torch.bfloat16).eval()
lm, head = m.model.language_model, m.lm_head
print(f"FEATS worker {w}/{nw} rows {len(mine)} loaded {time.time() - t0:.0f}s", flush=True)
ntok, t1 = 0, time.time()
for j, r in enumerate(mine):
    S = torch.tensor(r["prompt_ids"] + r["output_ids"])
    P = len(r["prompt_ids"])
    with torch.no_grad():
        o = lm(input_ids=S[None], output_hidden_states=True)
        hs = o.hidden_states
        aux = torch.cat([hs[2][0], hs[24][0], hs[45][0]], -1).to(torch.bfloat16).contiguous()
        pred = head(o.last_hidden_state[0, P - 1:-1]).argmax(-1)
    agree = (pred == S[P:]).float().mean().item()
    tmp = f"{out}/{r['id']}.pt.tmp"
    torch.save({"ids": S, "P": P, "aux": aux, "agree": agree, "kind": r["kind"], "split": r["split"]}, tmp)
    os.replace(tmp, f"{out}/{r['id']}.pt")
    ntok += S.numel()
    if j % 20 == 0:
        print(f"FEATS w{w} {j + 1}/{len(mine)} {r['id']} T={S.numel()} agree={agree:.3f} "
              f"{ntok / (time.time() - t1):.0f} tok/s", flush=True)
print(f"FEATS DONE w{w} {len(mine)} rows {ntok} tokens {time.time() - t1:.0f}s", flush=True)
