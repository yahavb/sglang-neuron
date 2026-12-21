"""Scores draft shapes from shape_eval.py ranks (JSON export) and turns tokens a verify step into tok/s a stream from
the measured verify-step costs. Pure Python.
Shapes:
- EAGLE chain k (ranks 0,0,..): k draft forwards, 1 + k verify rows a stream.
- EAGLE trees (sets of rank paths): forwards = depth, each forward expanding that depth's parents.
- Best tree of N nodes: the N most frequent true rank-path prefixes over all kinds pooled (EAGLE-2 style).
- Prompt lookup (n-gram, no model): latest earlier match of the longest suffix (n = nmax..nmin) of prompt+output so
  far; the tokens after it are the draft. Alone, or as a fallback for an unsure EAGLE draft (top-1 prob < t), or as
  one more branch beside the EAGLE chain.
For the grammar kinds the EAGLE ranks come with the grammar mask applied to the draft (forced tokens rank 0), or raw
(a forbidden draft cannot match the true token, so it is rejected).
Usage: shape_cost.py ranks.json [more.json ...] > report.txt"""
import json, sys, math, itertools, collections

RCAP = 99
# verify step ms by (streams, rows a stream); True = measured in serving (QWEN3_VL_LOWC_WIDE=1)
VER = {
    (1, 1): (3.74, True), (1, 2): (4.61, False), (1, 3): (5.00, True), (1, 4): (5.39, False), (1, 5): (5.88, False),
    (1, 6): (6.37, False), (1, 7): (6.71, False), (1, 8): (7.04, False), (1, 9): (7.30, False),
    (6, 1): (6.29, True), (6, 2): (7.04, True), (6, 3): (8.11, True), (6, 4): (8.50, False), (6, 5): (8.89, False),
    (6, 6): (9.99, False), (6, 7): (10.38, False), (6, 8): (10.77, False), (6, 9): (11.87, False),
    (13, 1): (8.05, True), (13, 2): (8.93, True), (13, 3): (10.53, True), (13, 4): (12.09, False),
    (13, 5): (13.65, False), (13, 6): (14.50, False), (13, 7): (16.06, False), (13, 8): (16.91, False),
    (13, 9): (18.47, False),
}


def draft_ms(rows):
    """one TP16 draft forward over `rows` rows: 0.18 / 0.22 / 0.28 ms measured at 1 / 6 / 13, linear between and past"""
    if rows in (1, 6, 13):
        return {1: 0.18, 6: 0.22, 13: 0.28}[rows], True
    return 0.18 + (rows - 1) * (0.10 / 12), False


def tree_forwards(tree):
    """rows a stream of each draft forward: forward d expands the nodes at depth d-1 that have children"""
    depth = max(len(p) for p in tree)
    out = []
    for d in range(1, depth + 1):
        parents = {p[:-1] for p in tree if len(p) == d}
        out.append(len(parents))
    return out


def chain(k):
    return frozenset(tuple([0] * j) for j in range(1, k + 1))


def tree_accept(r, tree, maxd):
    a = 0
    for j in range(1, maxd + 1):
        if tuple(r[:j]) in tree:
            a = j
        else:
            break
    return a


def ngram_draft(S, m, k, nmax, nmin, idx):
    """draft for start m from idx[n][tuple] = latest end index (< m) of that n-gram"""
    for n in range(nmax, nmin - 1, -1):
        if m - n + 1 < 0:
            continue
        key = tuple(S[m - n + 1: m + 1])
        e = idx[n].get(key)
        if e is not None:
            return S[e + 1: min(e + 1 + k, m + 1)]
    return None


def walk(n_tok, P, T, acc_fn):
    """acc_fn(m) -> accepted drafts at start m; returns steps, emitted, per-step (out pos, emitted)"""
    m, steps, emitted, hist = P, 0, 0, []
    while m < T - 1:
        a = acc_fn(m)
        e = min(a + 1, T - 1 - m)
        hist.append((m - P, e))
        m += e; steps += 1; emitted += e
    return steps, emitted, hist


def main():
    rows = []
    for f in sys.argv[1:]:
        rows += json.load(open(f))
    kinds = sorted({r["kind"] for r in rows})
    D = len(rows[0]["R_raw"][0])
    # n-gram indexes per row
    for r in rows:
        S, P, T = r["S"], r["P"], len(r["S"])
        r["T"] = T
        ng = {}
        for (nmax, nmin) in ((4, 1), (4, 2), (4, 3)):
            idx = {n: {} for n in range(1, nmax + 1)}
            drafts = {}
            # fill idx with n-grams ending before P (the prompt), then step through outputs
            for e in range(0, T - 1):
                if e >= P:
                    drafts[e] = ngram_draft(S, e, D, nmax, nmin, idx)
                for n in range(1, nmax + 1):
                    if e - n + 1 >= 0:
                        idx[n][tuple(S[e - n + 1: e + 1])] = e
            ng[(nmax, nmin)] = drafts
        r["ng"] = ng
    out = []
    pr = lambda *x: print(*x, flush=True)

    def ranks(r, masked):
        R = r["R_msk"] if (masked and r.get("R_msk") is not None) else r["R_raw"]
        return R

    def ng_acc(r, m, k, key):
        d = r["ng"][key].get(m)
        if not d:
            return 0, False
        a = 0
        for j, t in enumerate(d[:k]):
            if m + 1 + j < r["T"] and S_(r)[m + 1 + j] == t:
                a += 1
            else:
                break
        return a, True

    S_ = lambda r: r["S"]

    def score(kind, fn):
        """fn(r, m) -> accepted; pooled tokens a step for a kind and by output position bucket"""
        st = em = 0
        buck = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            if r["kind"] != kind:
                continue
            s, e, h = walk(r["n"], r["P"], r["T"], lambda m: fn(r, m))
            st += s; em += e
            for pos, ee in h:
                b = 0 if pos < 16 else 1 if pos < 64 else 2 if pos < 200 else 3
                buck[b][0] += 1; buck[b][1] += ee
        return (em / st if st else float("nan")), {b: v[1] / v[0] for b, v in buck.items()}

    # best trees by node budget from pooled true rank-path prefix frequencies (masked ranks where present)
    freq = collections.Counter()
    nstart = 0
    for r in rows:
        R = ranks(r, True)
        for v in R:
            nstart += 1
            for j in range(1, D + 1):
                if v[j - 1] >= 8:
                    break
                freq[tuple(v[:j])] += 1
    best_trees = {}
    for N in range(1, 9):
        best_trees[N] = frozenset(p for p, _ in freq.most_common(N))
    named = {f"chain{k}": chain(k) for k in range(1, D + 1)}
    named.update({
        "2@1": frozenset({(0,), (1,)}),
        "3@1": frozenset({(0,), (1,), (2,)}),
        "2@1+chain2": frozenset({(0,), (1,), (0, 0)}),
        "2@1+chain3": frozenset({(0,), (1,), (0, 0), (0, 0, 0)}),
        "2@1 each chain2": frozenset({(0,), (1,), (0, 0), (1, 0)}),
        "3@1+chain2": frozenset({(0,), (1,), (2,), (0, 0)}),
        "chain2+2@2": frozenset({(0,), (0, 0), (0, 1)}),
        "chain3+2@2": frozenset({(0,), (0, 0), (0, 1), (0, 0, 0)}),
    })
    for N, t in best_trees.items():
        if N >= 2:
            named[f"best{N}"] = t
    pr("BEST TREES (pooled, masked ranks):")
    for N, t in best_trees.items():
        pr(f"  N={N}: {sorted(t, key=lambda p: (len(p), p))}  forwards={tree_forwards(t)}")
    pr(f"FIRST DRAFT rank distribution (pooled raw): " + " ".join(
        f"r{k}={sum(1 for r in rows for v in r['R_raw'] if v[0] == k) / sum(len(r['R_raw']) for r in rows):.3f}" for k in range(4)))

    res = {}  # (kind, shape) -> (tps, buckets, rows_per_stream, forwards)
    for kind in kinds:
        masked_avail = any(r.get("R_msk") is not None for r in rows if r["kind"] == kind)
        for name, t in named.items():
            maxd = max(len(p) for p in t)
            for masked in ([False, True] if masked_avail else [False]):
                tps, b = score(kind, lambda r, m, t=t, maxd=maxd, masked=masked: tree_accept(ranks(r, masked)[m - r["P"]], t, maxd))
                res[(kind, name + ("/mask" if masked else ""))] = (tps, b, 1 + len(t), tree_forwards(t), "eagle")
        for key in ((4, 1), (4, 2), (4, 3)):
            for k in range(1, D + 1):
                tps, b = score(kind, lambda r, m, k=k, key=key: ng_acc(r, m, k, key)[0])
                # match rate
                hits = sum(1 for r in rows if r["kind"] == kind for m in r["ng"][key] if r["ng"][key][m])
                tot = sum(len(r["ng"][key]) for r in rows if r["kind"] == kind)
                res[(kind, f"ngram{key[1]}-{key[0]} k{k}")] = (tps, b, 1 + k, [], "ngram", hits / tot)
        # fallback and union with the EAGLE chain (masked if available)
        for k in range(1, D + 1):
            for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
                def fb(r, m, k=k, th=th):
                    i = m - r["P"]
                    p1 = r["PT"][i][0]
                    if p1 < th:
                        a, hit = ng_acc(r, m, k, (4, 2))
                        if hit:
                            return a
                    return tree_accept(ranks(r, True)[i], chain(k), k)
                tps, b = score(kind, fb)
                res[(kind, f"chain{k}|ngram-if-p1<{th}")] = (tps, b, 1 + k, [1] * k, "eagle")
            for kn in (1, 2, 3):
                def un(r, m, k=k, kn=kn):
                    i = m - r["P"]
                    return max(tree_accept(ranks(r, True)[i], chain(k), k), ng_acc(r, m, kn, (4, 2))[0])
                tps, b = score(kind, un)
                res[(kind, f"chain{k}+ngram{kn}")] = (tps, b, 1 + k + kn, [1] * k, "eagle")

    def cost(streams, rps, fwd):
        v, vm = VER.get((streams, rps), (float("nan"), False))
        dm, dmm = 0.0, True
        for f in fwd:
            x, mm = draft_ms(streams * f)
            dm += x; dmm = dmm and mm
        return v + dm, vm and dmm

    pr("\nTOKENS A VERIFY STEP (by output position 0-15 / 16-63 / 64-199 / 200+), rows a stream")
    for kind in kinds:
        pr(f"== {kind} ({sum(1 for r in rows if r['kind'] == kind)} samples, "
           f"{sum(r['n'] for r in rows if r['kind'] == kind)} tokens, target agree "
           f"{sum(r['agree'] for r in rows if r['kind'] == kind) / max(1, sum(1 for r in rows if r['kind'] == kind)):.3f})")
        for (kd, name), v in res.items():
            if kd != kind:
                continue
            tps, b, rps = v[0], v[1], v[2]
            extra = f" match {v[5]:.2f}" if len(v) > 5 else ""
            pr(f"  {name:28s} {tps:.3f}  [{' / '.join(f'{b.get(i, float(chr(110)+chr(97)+chr(110))):.2f}' for i in range(4))}] rows {rps}{extra}")
    pr("\nTOK/S A STREAM (device-bound: verify step + draft forwards; * = a cost estimate in the sum)")
    base = {s: 1000 / VER[(s, 1)][0] for s in (1, 6, 13)}
    pr(f"  plain decode: " + " / ".join(f"{base[s]:.0f}" for s in (1, 6, 13)))
    summary = {}
    for kind in kinds:
        pr(f"== {kind}")
        lines = []
        for (kd, name), v in res.items():
            if kd != kind:
                continue
            tps, rps, fwd = v[0], v[2], v[3]
            cells = []
            for s in (1, 6, 13):
                c, meas = cost(s, rps, fwd)
                cells.append((1000 * tps / c, meas))
            lines.append((name, tps, rps, cells))
        for s_i, s in enumerate((1, 6, 13)):
            top = sorted(lines, key=lambda x: -x[3][s_i][0])[:6]
            pr(f"  {s} streams best: " + "; ".join(f"{n} {c[s_i][0]:.0f}{'' if c[s_i][1] else '*'}" for n, t, rr, c in top))
            summary[(kind, s)] = top[0]
        for name, tps, rps, cells in lines:
            if name.startswith(("chain1", "chain2", "chain3", "chain4", "2@1", "3@1", "best", "ngram2-4", "chain2+2@2")) and "|" not in name:
                pr(f"  {name:28s} tps {tps:.3f} rows {rps}: " + " / ".join(f"{x:.0f}{'' if m else '*'}" for x, m in cells))
    json.dump({f"{k[0]}|{k[1]}": [v[0], v[1], v[2], [c for c in v[3]]] for k, v in summary.items()}, open("/tmp/acc_summary.json", "w"))


if __name__ == "__main__":
    main()
