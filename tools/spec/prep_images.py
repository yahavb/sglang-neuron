"""12 test images for the text-plus-image kind: 6 COCO photos, 3 ChartQA charts, 3 TextVQA scenes, each resized to
512 px on the longer side and saved as JPEG (the customer's traffic). Usage: prep_images.py OUTDIR"""
import sys, os, io
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
src = [("lmms-lab/COCO-Caption2017", "data/test-00000-of-00014.parquet", 6, "coco"),
       ("HuggingFaceM4/ChartQA", "data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet", 3, "chart"),
       ("lmms-lab/textvqa", "data/test-00000-of-00004.parquet", 3, "text")]
n = 0
for repo, f, k, tag in src:
    p = hf_hub_download(repo, f, repo_type="dataset")
    t = pq.ParquetFile(p)
    col = [c for c in t.schema_arrow.names if c == "image"][0]
    rows = t.read_row_group(0, columns=[col]).column(col).to_pylist()
    step = max(1, len(rows) // (k + 1))
    for j in range(k):
        r = rows[(j + 1) * step]
        im = Image.open(io.BytesIO(r["bytes"])).convert("RGB")
        s = 512 / max(im.size)
        im = im.resize((max(16, round(im.size[0] * s)), max(16, round(im.size[1] * s))), Image.BICUBIC)
        im.save(f"{out}/{n:02d}_{tag}.jpg", quality=90); print(n, tag, im.size, flush=True); n += 1
