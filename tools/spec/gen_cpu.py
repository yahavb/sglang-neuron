"""Greedy outputs from the HF bf16 target on CPU for the draft-shape acceptance (self-consistent: the target's own
argmax). Kinds: tool_g (the forced submit_report call under the served grammar, prompts from samples_A), image
(one JPEG + report + question, 400 out), mod (moderation, ~500 in, 20 out).
Usage: gen_cpu.py --kind K --samples samples_A.json --out o.json [--images DIR] [--shard i/n]"""
import argparse, json, time, os, sys, glob
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acc_common import tool_grammar, articles, IMG_HEAD, MOD_HEAD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True); ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--images", default="/cache/acc/images")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    mdir = open("/tmp/model_dir").read().strip()
    proc = AutoProcessor.from_pretrained(mdir)
    tok = proc.tokenizer
    samples = json.load(open(a.samples))
    arts = articles(samples, tok)
    jobs = []
    if a.kind in ("tool_g", "tool_s"):
        for s in sorted([s for s in samples if s["kind"] == "tool"], key=lambda s: s["i"]):
            jobs.append({"i": s["i"], "prompt_ids": s["prompt_ids"], "max_new": 400})
    elif a.kind == "image":
        ims = sorted(glob.glob(a.images + "/*.jpg"))
        for i, p in enumerate(ims):
            body = tok.decode(tok(arts[i % len(arts)])["input_ids"][:700])
            jobs.append({"i": i, "image": p, "text": IMG_HEAD + body, "max_new": 400})
    elif a.kind == "mod":
        for i in range(20):
            ids = tok(arts[i % len(arts)])["input_ids"]
            off = 0 if i < len(arts) else 420
            body = tok.decode(ids[off: off + 420])
            m = [{"role": "user", "content": MOD_HEAD + body}]
            jobs.append({"i": i, "prompt_ids": tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"],
                         "max_new": 20})
    if a.n:
        jobs = jobs[: a.n]
    si, sn = map(int, a.shard.split("/"))
    jobs = jobs[si::sn]
    t0 = time.time()
    tgt = AutoModelForImageTextToText.from_pretrained(mdir, dtype=torch.bfloat16).eval()
    print(f"loaded {time.time() - t0:.0f}s", flush=True)
    vocab = tgt.config.text_config.vocab_size
    lp = None
    if a.kind in ("tool_g", "tool_s"):
        import xgrammar as xgr
        cg = tool_grammar(tok, vocab, strict=a.kind == "tool_s")
    out = []
    for j in jobs:
        t1 = time.time()
        if "image" in j:
            from PIL import Image
            m = [{"role": "user", "content": [{"type": "image", "image": j["image"]}, {"type": "text", "text": j["text"]}]}]
            inp = proc.apply_chat_template(m, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt")
        else:
            inp = {"input_ids": torch.tensor([j["prompt_ids"]]), "attention_mask": torch.ones(1, len(j["prompt_ids"]), dtype=torch.long)}
        kw = {}
        if a.kind in ("tool_g", "tool_s"):
            kw["logits_processor"] = [xgr.contrib.hf.LogitsProcessor(cg)]
        with torch.no_grad():
            g = tgt.generate(**inp, max_new_tokens=j["max_new"], do_sample=False, temperature=None, top_p=None,
                             top_k=None, **kw)
        P = inp["input_ids"].shape[1]
        rec = {"kind": a.kind, "i": j["i"], "prompt_ids": inp["input_ids"][0].tolist(), "output_ids": g[0, P:].tolist()}
        if "image" in j:
            rec["image"] = j["image"]; rec["text_in"] = j["text"]
        rec["text"] = tok.decode(rec["output_ids"])
        out.append(rec)
        print(f"GEN {a.kind} {j['i']} P={P} n={len(rec['output_ids'])} {time.time() - t1:.0f}s {rec['text'][:100]!r}", flush=True)
        json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
