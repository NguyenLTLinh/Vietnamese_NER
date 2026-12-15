"""Kiểm tra file gold đã gán xong trước khi chấm điểm.

  python src/evaluation/validate_gold.py --gold data/annotated/gold_test_to_annotate.csv

In ra từng dòng lỗi và ghi báo cáo đầy đủ vào validate_report.csv (mở bằng Excel).
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
VALID = {"O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG"}
KEY = ["document_id", "sentence_id", "token_id"]

ap = argparse.ArgumentParser()
ap.add_argument("--gold", required=True)
ap.add_argument("--prelabeled", default=ROOT / "data/annotated/ner_annotation_prelabeled.csv")
ap.add_argument("--report", default="validate_report.csv")
a = ap.parse_args()

g = pd.read_csv(a.gold, keep_default_na=False, encoding="utf-8-sig", dtype=str)
ref = pd.read_csv(a.prelabeled, keep_default_na=False, encoding="utf-8-sig", dtype=str)
g["gold_label"] = g["gold_label"].str.strip()
rows = []  # (loại lỗi, doc, câu, token_id, chi tiết)


def add(kind, df, detail):
    for i, r in df.iterrows():
        rows.append((kind, r["document_id"], r["sentence_id"], r["token_id"], detail(r)))


blank = g[g["gold_label"] == ""]
add("1_TRONG", blank, lambda r: f"token='{r['token']}'")
bad = g[(g["gold_label"] != "") & (~g["gold_label"].isin(VALID))]
add("2_NHAN_SAI", bad, lambda r: f"token='{r['token']}' nhãn='{r['gold_label']}'")

prev = None
bio = []
for i, r in g.iterrows():
    l = r["gold_label"]
    if l.startswith("I-") and prev not in (None, "") and prev[2:] != l[2:]:
        bio.append(i)
    prev = l
add("3_I_LAC", g.loc[bio], lambda r: f"token='{r['token']}' nhãn='{r['gold_label']}'")

m = g[KEY + ["token"]].merge(ref[KEY + ["token"]], on=KEY, how="left", suffixes=("", "_goc"))
diff = m[m["token"] != m["token_goc"]]
add("4_TOKEN_LECH", diff, lambda r: f"file gold='{r['token']}' | file gốc='{r['token_goc']}'")
dup = g[g.duplicated(KEY, keep=False)]
add("5_TRUNG_KHOA", dup, lambda r: f"token='{r['token']}' nhãn='{r['gold_label']}'")

rep = pd.DataFrame(rows, columns=["loai_loi", "document_id", "sentence_id", "token_id", "chi_tiet"])
rep.to_csv(a.report, index=False, encoding="utf-8-sig")

n_ent = g["gold_label"].str.startswith("B-").sum()
print(f"{len(g)} token (file gốc: {len(ref[ref.document_id.isin(g.document_id.unique())])}), "
      f"{g.groupby(['document_id','sentence_id']).ngroups} câu, {n_ent} thực thể")
if rep.empty:
    print("OK: file gold hợp lệ, có thể chạy evaluate_ner.py")
else:
    print(f"\nCÓ LỖI. Báo cáo đầy đủ: {a.report}\n")
    for kind, grp in rep.groupby("loai_loi"):
        print(f"[{kind}] {len(grp)} dòng. Ví dụ:")
        for _, r in grp.head(8 if kind != "1_TRONG" else 4).iterrows():
            print(f"   {r.document_id},{r.sentence_id},{r.token_id}  {r.chi_tiet}")
        print()
