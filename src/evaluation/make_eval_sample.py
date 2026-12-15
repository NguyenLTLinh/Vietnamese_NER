"""Tạo tập mẫu để người gán nhãn "vàng" (gold) cho việc đánh giá.

Chọn NGẪU NHIÊN theo tài liệu (không theo câu) để tránh rò rỉ giữa các câu cùng bài.
Loại trừ các tài liệu đã dùng làm seed/huấn luyện mô hình gán nhãn bán tự động.

Ví dụ:
  python make_eval_sample.py --n-docs 12 --exclude-docs seed_docs.txt
"""
import argparse
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--blank", default=ROOT / "data/annotated/ner_annotation.csv")
ap.add_argument("--prelabeled", default=ROOT / "data/annotated/ner_annotation_prelabeled.csv")
ap.add_argument("--n-docs", type=int, default=12, help="~600 token/tài liệu => 12 tài liệu ≈ 7k token")
ap.add_argument("--exclude-docs", default=None, help="file txt, mỗi dòng 1 document_id đã dùng làm seed")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--prefill", action="store_true",
                help="điền sẵn nhãn tự động vào gold_label (nhanh hơn nhưng dễ làm người gán thiên vị theo mô hình)")
ap.add_argument("--out", default=ROOT / "data/annotated/gold_test_to_annotate.csv")
a = ap.parse_args()

pre = pd.read_csv(a.prelabeled, keep_default_na=False, encoding="utf-8-sig")
docs = list(dict.fromkeys(pre["document_id"]))
if a.exclude_docs:
    ex = set(Path(a.exclude_docs).read_text(encoding="utf-8").split())
    docs = [d for d in docs if d not in ex]
random.Random(a.seed).shuffle(docs)
chosen = docs[: a.n_docs]

s = pre[pre["document_id"].isin(chosen)].copy()
s = s.rename(columns={"label": "pred_label"})
s["gold_label"] = s["pred_label"] if a.prefill else ""
s = s[["document_id", "sentence_id", "token_id", "token", "gold_label", "pred_label"]]
s.to_csv(a.out, index=False, encoding="utf-8-sig")
Path(str(a.out).replace(".csv", "_docs.txt")).write_text("\n".join(chosen), encoding="utf-8")
print(f"{len(chosen)} tài liệu, {len(s)} token -> {a.out}")
print("Người gán chỉ điền cột gold_label (BIO: B-PER/I-PER/B-LOC/I-LOC/B-ORG/I-ORG/O); KHÔNG xem cột pred_label.")