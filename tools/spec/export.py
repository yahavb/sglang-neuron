"""shape_eval.py .pt rows to JSON for shape_cost.py. Usage: export.py out.json in.pt [...]"""
import sys, json, torch
rows = []
for f in sys.argv[2:]:
    for r in torch.load(f, weights_only=False):
        r = dict(r)
        for k in ("R_raw", "R_msk", "PT", "NF"):
            if r.get(k) is not None:
                r[k] = r[k].tolist() if k != "PT" else [[round(x, 4) for x in v] for v in r[k].tolist()]
        rows.append(r)
json.dump(rows, open(sys.argv[1], "w"))
print(len(rows))
