"""gen.py <prompts jsonl> <out jsonl> <url,url,...> [workers per url]: one non-streamed chat completion per prompt row
(return_token_ids: the templated prompt's ids and the output ids as served), spread over the given balancers. Rows
already in <out> are skipped, so a rerun resumes. Each output row: the prompt row's id/kind/src/split, prompt_ids,
output_ids, finish_reason, the text and tool calls, and whether every tool call's arguments parse as JSON."""
import http.client
import json
import os
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

src, out, urls = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
W = int(sys.argv[4]) if len(sys.argv) > 4 else 13
rows = [json.loads(ln) for ln in open(src)]
done = set()
if os.path.exists(out):
    done = {json.loads(ln)["id"] for ln in open(out) if ln.strip()}
todo = [r for r in rows if r["id"] not in done]
lock = threading.Lock()
fo = open(out, "a")
stats = {"ok": 0, "err": 0, "bad_json": 0, "tok": 0}
t0 = time.time()


def post(url, body):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {data[:300]!r}")
    return json.loads(data)


def one(i_row):
    i, r = i_row
    url = urls[i % len(urls)]
    body = {"model": "Qwen3-VL-30B-A3B", "messages": r["messages"], "max_tokens": r["max_tokens"],
            "temperature": r["temperature"], "return_token_ids": True, "rid": f"dt-{r['id']}"}
    if "top_p" in r:
        body["top_p"] = r["top_p"]
    if r["kind"] == "tool":
        body.update(tools=r["tools"], tool_choice=r["tool_choice"])
    try:
        o = post(url, body)
        ch = o["choices"][0]
        m = ch.get("message") or {}
        pids = o.get("prompt_token_ids") or ch.get("prompt_token_ids")
        oids = ch.get("response_token_ids") or ch.get("token_ids")
        tcs = m.get("tool_calls") or []
        ok_json = True
        for tc in tcs:
            try:
                json.loads(tc["function"]["arguments"])
            except Exception:
                ok_json = False
        rec = {k: r[k] for k in ("id", "kind", "src", "split", "temperature")}
        rec.update(prompt_ids=pids, output_ids=oids, finish=ch.get("finish_reason"), text=m.get("content"),
                   tool_calls=tcs, json_ok=ok_json if r["kind"] == "tool" else None)
        with lock:
            if r["kind"] == "tool" and (not tcs or not ok_json):
                stats["bad_json"] += 1
            stats["ok"] += 1
            stats["tok"] += len(oids or [])
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            n = stats["ok"] + stats["err"]
            if n % 100 == 0:
                print(f"GEN {n}/{len(todo)} {stats} {time.time() - t0:.0f}s", flush=True)
    except Exception as e:
        with lock:
            stats["err"] += 1
            print(f"GEN ERR {r['id']} {str(e)[:300]}", flush=True)


with ThreadPoolExecutor(W * len(urls)) as ex:
    list(ex.map(one, list(enumerate(todo))))
print(f"GEN DONE {stats} {time.time() - t0:.0f}s", flush=True)
