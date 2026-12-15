"""Đánh giá nhãn NER ở mức thực thể (seqeval) + khoảng tin cậy bootstrap.

  python evaluate_ner.py --gold gold_test_annotated.csv                 # pred lấy từ cột pred_label
  python evaluate_ner.py --gold gold.csv --pred-a a.csv --pred-b b.csv  # so sánh 2 mô hình (bootstrap cặp)

File pred (a/b) cần có cột document_id, sentence_id, token_id, label.
"""
import argparse

import numpy as np
import pandas as pd
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

KEY = ["document_id", "sentence_id", "token_id"]


def load(path):
    return pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")


def to_seqs(df, col):
    return [g[col].tolist() for _, g in df.groupby("chunk", sort=False)]


def add_chunks(df):
    """Nối câu bắt đầu bằng nhãn gold I- vào câu trước (thực thể bị tách ngang ranh giới câu)."""
    first = df.groupby(["document_id", "sentence_id"], sort=False)["gold_label"].first()
    chunk, cid, prev_doc = {}, -1, None
    for (doc, sid), lab in first.items():
        if not (lab.startswith("I-") and doc == prev_doc):
            cid += 1
        chunk[(doc, sid)] = cid
        prev_doc = doc
    df["chunk"] = [chunk[(d, s)] for d, s in zip(df.document_id, df.sentence_id)]
    return df


def strip_type(seqs):  # chỉ xét ranh giới thực thể, bỏ loại nhãn
    return [[l if l == "O" else l[:2] + "X" for l in s] for s in seqs]


def boot(fn, n, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    return [fn(rng.integers(0, n, n)) for _ in range(B)]


ap = argparse.ArgumentParser()
ap.add_argument("--gold", required=True)
ap.add_argument("--pred-a", default=None)
ap.add_argument("--pred-b", default=None)
a = ap.parse_args()

g = load(a.gold)
assert (g["gold_label"] != "").all(), "Còn token chưa có gold_label"
if a.pred_a:
    p = load(a.pred_a).rename(columns={"label": "pred_a"})[KEY + ["token", "pred_a"]]
else:
    p = g.rename(columns={"pred_label": "pred_a"})[KEY + ["token", "pred_a"]]
m = g[KEY + ["token", "gold_label"]].merge(p, on=KEY, suffixes=("", "_p"), how="left")
assert m["pred_a"].notna().all() and (m["token"] == m["token_p"]).all(), "Gold/pred lệch token hoặc thiếu câu"
if a.pred_b:
    pb = load(a.pred_b).rename(columns={"label": "pred_b"})[KEY + ["pred_b"]]
    m = m.merge(pb, on=KEY, how="left")
    assert m["pred_b"].notna().all(), "pred_b thiếu token"

m = add_chunks(m)
gold = to_seqs(m, "gold_label")
A = to_seqs(m, "pred_a")
n = len(gold)
print(f"{n} câu, {len(m)} token, {sum(l.startswith('B-') for s in gold for l in s)} thực thể vàng\n")
print("== Khớp chính xác (ranh giới + loại), theo từng loại ==")
print(classification_report(gold, A, digits=4, zero_division=0))
print("== Chỉ xét ranh giới (bỏ loại) ==")
print(f"P={precision_score(strip_type(gold), strip_type(A)):.4f}  R={recall_score(strip_type(gold), strip_type(A)):.4f}  "
      f"F1={f1_score(strip_type(gold), strip_type(A)):.4f}")

pick = lambda seqs, idx: [seqs[i] for i in idx]
ci = np.percentile(boot(lambda i: f1_score(pick(gold, i), pick(A, i)), n), [2.5, 97.5])
print(f"\nMicro-F1 = {f1_score(gold, A):.4f}  (95% CI bootstrap: {ci[0]:.4f} – {ci[1]:.4f})")

if a.pred_b:
    B = to_seqs(m, "pred_b")
    d = boot(lambda i: f1_score(pick(gold, i), pick(B, i)) - f1_score(pick(gold, i), pick(A, i)), n)
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"\nF1(B) - F1(A) = {f1_score(gold, B) - f1_score(gold, A):+.4f}  (95% CI: {lo:+.4f} – {hi:+.4f})")
    print("=> B khác A có ý nghĩa" if lo > 0 or hi < 0 else "=> Chưa đủ bằng chứng B khác A (CI chứa 0)")
