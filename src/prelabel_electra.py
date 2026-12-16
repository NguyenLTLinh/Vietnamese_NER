#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prelabel_electra.py - Gán nhãn NER nháp (pre-annotation) cho file ner_annotation.csv bằng model ELECTRA.

Cách hoạt động
--------------
1. Đọc CSV (5 cột: document_id, sentence_id, token_id, token, label).
2. Bài (document) nào đã có nhãn tay (có ít nhất một ô `label` khác rỗng) -> GIỮ NGUYÊN, không đụng tới.
3. Bài chưa có nhãn nào -> model ELECTRA gán nhãn. Chỉ giữ PER / ORG / LOC theo dạng BIO
   (O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC). Loại khác của model (vd. MISC) -> O và được ghi vào
   file "review flags" để bạn xem lại.
4. Ghi ra file CSV mới (cùng 5 cột, cùng thứ tự dòng) + file cờ cần xem lại + file trạng thái từng bài.

Các chế độ chạy
---------------
  --validate-only   Chỉ kiểm tra nhãn tay (nhãn trống, sai chính tả nhãn, lỗi BIO, mất dòng...), không chạy model.
  --evaluate        Chạy model trên các bài đã gán tay và so với nhãn tay (F1 mức thực thể, seqeval).
  (mặc định)        Gán nhãn nháp cho các bài chưa gán.

Ví dụ
-----
  python src/annotation/prelabel_electra.py --input data/annotated/ner_annotation.csv --validate-only
  python src/annotation/prelabel_electra.py --input data/annotated/ner_annotation.csv --evaluate
  python src/annotation/prelabel_electra.py --input data/annotated/ner_annotation.csv --limit-docs 2   # chạy thử 2 bài
  python src/annotation/prelabel_electra.py --input data/annotated/ner_annotation.csv                  # chạy toàn bộ
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd

DEFAULT_MODEL = "NlpHUST/ner-vietnamese-electra-base"
COLUMNS = ["document_id", "sentence_id", "token_id", "token", "label"]
VALID_LABELS = {"O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"}

# Tên loại thực thể của model -> nhãn của nhóm. Loại khác (MISC, ...) -> "OTHER" (gán O, đưa vào file cờ).
TYPE_MAP = {
    "PER": "PER", "PERSON": "PER",
    "LOC": "LOC", "LOCATION": "LOC",
    "ORG": "ORG", "ORGANIZATION": "ORG",
}

# Chức danh/xưng hô đứng đầu cụm PER -> bỏ ra (theo quy tắc nhóm: chức danh luôn là O). Sửa danh sách này nếu cần.
TITLES = {
    "ông", "bà", "anh", "chị", "cô", "chú", "bác", "ngài", "em", "cháu",
    "hlv", "bộ_trưởng", "thứ_trưởng", "chủ_tịch", "phó_chủ_tịch", "thủ_tướng", "phó_thủ_tướng",
    "tổng_bí_thư", "tổng_thống", "phó_tổng_thống", "giám_đốc", "phó_giám_đốc", "tổng_giám_đốc",
    "bí_thư", "phó_bí_thư", "chủ_nhiệm", "trưởng_phòng", "đại_tá", "thượng_tá", "trung_tá", "thiếu_tá",
    "đại_úy", "thượng_úy", "trung_úy", "thiếu_úy", "thiếu_tướng", "trung_tướng", "thượng_tướng", "đại_tướng",
    "ca_sĩ", "diễn_viên", "nghệ_sĩ", "nhà_báo", "luật_sư", "bác_sĩ", "tiến_sĩ", "giáo_sư", "phó_giáo_sư",
    "thạc_sĩ", "cầu_thủ", "tiền_đạo", "thủ_môn", "hậu_vệ", "tiền_vệ", "vua", "hoàng_đế", "đồng_chí",
    "ủy_viên", "đại_biểu", "nghị_sĩ", "thẩm_phán", "kiểm_sát_viên", "đại_diện",
}
ACADEMIC_RE = re.compile(r"^(?:pgs|gs|ts|ths|bs|bsck\w*|ks|cn|ds)(?:[.\-](?:pgs|gs|ts|ths|bs|ks|cn|ds))*\.?$")
PUNCT_RE = re.compile(r"^[^\w]+$")
STUCK_RE = re.compile(r"^(\W+?),?(O|[BI]-(?:PER|ORG|LOC))$")  # token bị dính nhãn, vd. "(O" hoặc ",O"


# --------------------------------------------------------------------------------------
# Tiện ích xử lý token / nhãn
# --------------------------------------------------------------------------------------
def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def split_syllables(word: str) -> list[str]:
    """'Đại_học' -> ['Đại', 'học']. Model được huấn luyện trên văn bản tách theo âm tiết nên phải tách '_'."""
    parts = [p for p in nfc(word).split("_") if p]
    return parts or [nfc(word)]


def is_title(word: str) -> bool:
    w = nfc(word).lower()
    return w in TITLES or bool(ACADEMIC_RE.match(w))


def parse_tag(tag: str) -> tuple[str | None, str | None]:
    """'B-PER' -> ('B', 'PER'); 'O' hoặc nhãn lạ -> (None, None)."""
    m = re.match(r"^([BI])-(.+)$", tag.strip())
    if not m:
        return None, None
    return m.group(1), m.group(2).upper()


def extract_spans(labels: list[str]) -> list[tuple[int, int, str]]:
    """Từ chuỗi nhãn BIO -> danh sách (start, end_exclusive, type). Chịu được I- đứng sai chỗ (coi như bắt đầu mới)."""
    spans, start, typ = [], None, None
    for i, lab in enumerate(list(labels) + ["O"]):
        if lab == "O":
            if start is not None:
                spans.append((start, i, typ))
                start, typ = None, None
            continue
        pre, t = lab[0], lab[2:]
        if pre == "B" or start is None or t != typ:
            if start is not None:
                spans.append((start, i, typ))
            start, typ = i, t
    return spans


def spans_to_labels(n: int, spans: list[tuple[int, int, str]]) -> list[str]:
    labels = ["O"] * n
    for s, e, t in spans:
        labels[s] = f"B-{t}"
        for k in range(s + 1, e):
            labels[k] = f"I-{t}"
    return labels


def render(words: list[str], labels: list[str]) -> str:
    """Hiển thị câu dạng: ... [Đại_học Bách_khoa|ORG] ... để dễ đọc khi so sánh lỗi."""
    starts = {s: (e, t) for s, e, t in extract_spans(labels)}
    out, i = [], 0
    while i < len(words):
        if i in starts:
            e, t = starts[i]
            out.append("[" + " ".join(words[i:e]) + "|" + t + "]")
            i = e
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)


# --------------------------------------------------------------------------------------
# Kiểm tra nhãn tay
# --------------------------------------------------------------------------------------
def validate_docs(df: pd.DataFrame, docs: list[str]) -> list[tuple[str, str, str, str, str]]:
    """Trả về danh sách lỗi (document_id, sentence_id, token_id, token, mô tả)."""
    issues = []
    sub = df[df["document_id"].isin(docs)]
    for (doc, sid), g in sub.groupby(["document_id", "sentence_id"], sort=False):
        prev, prev_tid = "O", None
        for r in g.itertuples(index=False):
            doc_, sid_, tid, tok, lab = r.document_id, r.sentence_id, r.token_id, r.token, r.label
            try:
                tid_i = int(tid)
            except ValueError:
                tid_i = None
            if prev_tid is not None and tid_i is not None and tid_i != prev_tid + 1:
                issues.append((doc_, sid_, tid, tok, f"token_id không liên tục (trước đó là {prev_tid}) - có thể đã xóa/thêm dòng"))
            prev_tid = tid_i if tid_i is not None else prev_tid
            if STUCK_RE.match(tok):
                issues.append((doc_, sid_, tid, tok, "token có vẻ bị dính nhãn (thiếu dấu phẩy khi gõ nhãn)"))
            if lab == "":
                issues.append((doc_, sid_, tid, tok, "nhãn trống"))
                prev = "O"
                continue
            if lab not in VALID_LABELS:
                base = "".join(c for c in unicodedata.normalize("NFD", lab) if not unicodedata.combining(c))
                hint = " (dính dấu tiếng Việt, kiểu gõ Telex?)" if base in VALID_LABELS else ""
                issues.append((doc_, sid_, tid, tok, f"nhãn không hợp lệ '{lab}'{hint}"))
                prev = "O"
                continue
            if lab.startswith("I-") and not (prev != "O" and prev[2:] == lab[2:]):
                issues.append((doc_, sid_, tid, tok, f"{lab} đứng sau '{prev}' (phải là B-/I- cùng loại)"))
            prev = lab
    return issues


def print_issues(issues, limit=40):
    if not issues:
        print("  Không phát hiện lỗi nào trong các bài đã gán tay.")
        return
    print(f"  Phát hiện {len(issues)} vấn đề trong các bài đã gán tay (hiển thị tối đa {limit}):")
    for doc, sid, tid, tok, msg in issues[:limit]:
        print(f"   - {doc}, câu {sid}, token_id {tid}, '{tok}': {msg}")
    if len(issues) > limit:
        print(f"   ... và {len(issues) - limit} vấn đề khác (dùng --issues-output để xuất đầy đủ).")


# --------------------------------------------------------------------------------------
# Model ELECTRA (import thư viện nặng ở đây để phần còn lại test được mà không cần torch)
# --------------------------------------------------------------------------------------
class ElectraTagger:
    """Chạy model token-classification trên chuỗi ÂM TIẾT, lấy nhãn của subword đầu tiên mỗi âm tiết."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "auto", batch_size: int = 16, max_subwords: int = 250):
        try:
            import torch
            from transformers import AutoModelForTokenClassification, AutoTokenizer
        except ImportError:
            sys.exit("Thiếu thư viện. Hãy cài: pip install -r requirements-annotation.txt")
        self.torch = torch
        self.batch_size = batch_size
        self.max_subwords = max_subwords
        print(f"[model] Đang tải '{model_name}' (lần đầu sẽ tải về vài trăm MB)...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(model_name)
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        print(f"[model] Thiết bị: {self.device} | Nhãn của model: {sorted(set(self.id2label.values()))}")
        # Tự ghép [CLS] ... [SEP] (không dùng build_inputs_with_special_tokens vì bản transformers mới đã bỏ hàm này)
        self.cls_id = getattr(self.tokenizer, "cls_token_id", None)
        self.sep_id = getattr(self.tokenizer, "sep_token_id", None)
        self.pad_id = getattr(self.tokenizer, "pad_token_id", None)
        self.unk_id = getattr(self.tokenizer, "unk_token_id", None)
        self.pad_id = 0 if self.pad_id is None else self.pad_id
        self.prefix = 1 if self.cls_id is not None else 0

    def predict(self, sentences: list[list[str]]) -> list[list[tuple[str, float]]]:
        """sentences: mỗi câu là danh sách âm tiết. Trả về, cho mỗi âm tiết, (nhãn, xác suất)."""
        tok = self.tokenizer
        chunks = []  # (chỉ số câu, vị trí âm tiết đầu của chunk, danh sách id subword, vị trí subword đầu của từng âm tiết)
        for si, syls in enumerate(sentences):
            cur_ids, cur_first, cur_start = [], [], 0
            for j, syl in enumerate(syls):
                pid = list(tok(syl, add_special_tokens=False)["input_ids"])
                if not pid:  # ký tự lạ mà tokenizer bỏ qua -> dùng [UNK] để vẫn giữ đúng vị trí âm tiết
                    pid = [self.unk_id if self.unk_id is not None else self.pad_id]
                if cur_ids and len(cur_ids) + len(pid) > self.max_subwords:  # câu quá dài -> cắt thành nhiều đoạn
                    chunks.append((si, cur_start, cur_ids, cur_first))
                    cur_ids, cur_first, cur_start = [], [], j
                cur_first.append(len(cur_ids))
                cur_ids.extend(pid)
            if cur_ids:
                chunks.append((si, cur_start, cur_ids, cur_first))
        out: list[list] = [[None] * len(s) for s in sentences]
        order = sorted(range(len(chunks)), key=lambda k: len(chunks[k][2]))
        torch, t0 = self.torch, time.time()
        for b in range(0, len(order), self.batch_size):
            batch = [chunks[k] for k in order[b:b + self.batch_size]]
            fulls = [([self.cls_id] if self.cls_id is not None else []) + c[2] + ([self.sep_id] if self.sep_id is not None else []) for c in batch]
            width = max(len(f) for f in fulls)
            ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
            att = torch.zeros((len(batch), width), dtype=torch.long)
            for i, f in enumerate(fulls):
                ids[i, :len(f)] = torch.tensor(f)
                att[i, :len(f)] = 1
            with torch.inference_mode():
                logits = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device)).logits
            probs = logits.softmax(-1).cpu()
            for i, (si, start, _, first) in enumerate(batch):
                for k, pos in enumerate(first):
                    p = probs[i, self.prefix + pos]
                    idx = int(p.argmax())
                    out[si][start + k] = (self.id2label[idx], float(p[idx]))
            done = min(b + self.batch_size, len(order))
            if (b // self.batch_size) % 20 == 0 or done == len(order):
                print(f"[model] {done}/{len(order)} đoạn ({time.time() - t0:.0f}s)")
        return out


# --------------------------------------------------------------------------------------
# Quy tắc hậu xử lý theo Annotation Guideline (bật/tắt bằng --rules). Mọi chỗ do quy tắc sửa đều được ghi cờ "rule:..."
# --------------------------------------------------------------------------------------
# Từ chỉ loại tổ chức: "Sở Tài_chính", "Bộ Công_an"... -> cả cụm là ORG (model thường bỏ sót các cụm này)
ORG_HEADS = {"Sở", "Bộ", "Cục", "Tổng_cục", "Ủy_ban", "UBND", "Viện", "Học_viện", "Liên_đoàn", "Tổng_công_ty",
             "Tập_đoàn", "Công_ty", "Ngân_hàng", "Bệnh_viện", "Đại_học", "Tòa_án"}
# Cụm đứng ngay trước một ORG mà theo guideline thuộc cùng tên tổ chức (viết thường). Cụm dài đặt trước.
ORG_PREFIXES = [("cơ_quan", "cảnh_sát", "điều_tra"), ("cơ_quan",), ("văn_phòng",)]
# Hướng đứng một mình không phải địa danh: "đường dây Bắc - Nam"
DIRECTIONS = {"Bắc", "Nam", "Đông", "Tây", "Đông_Bắc", "Đông_Nam", "Tây_Bắc", "Tây_Nam"}
ALL_RULES = ("direction", "org_head", "org_prefix", "org_loc")


def apply_rules(words, spans, rules):
    """spans: [(start, end_exclusive, type)] -> (spans mới, flags [(chỉ số token, 'rule:...')])."""
    spans = sorted(spans)
    flags = []
    n = len(words)

    def owner(i):
        for k, (s, e, t) in enumerate(spans):
            if s <= i < e:
                return k
        return None

    if "direction" in rules:
        spans = [(s, e, t) for s, e, t in spans if not (t == "LOC" and e - s == 1 and words[s] in DIRECTIONS)]
    if "org_head" in rules:
        for i, w in enumerate(words):
            if w not in ORG_HEADS or owner(i) is not None:
                continue
            nxt = next((k for k, (s, e, t) in enumerate(spans) if s == i + 1), None)
            if nxt is not None and spans[nxt][2] == "ORG":          # model đã gán ORG nhưng thiếu từ chỉ loại ở đầu
                s, e, t = spans[nxt]
                spans[nxt] = (i, e, "ORG")
                flags.append((i, "rule:org_head"))
            elif nxt is not None and spans[nxt][2] == "LOC":         # "Sở" + địa danh -> cả cụm là ORG
                s, e, t = spans[nxt]
                spans[nxt] = (i, e, "ORG")
                flags.append((i, "rule:org_head"))
            else:                                                    # "Sở" + các từ viết hoa chưa có nhãn
                j = i + 1
                while j < n and j - i <= 4 and owner(j) is None and words[j][:1].isupper() and not PUNCT_RE.match(words[j]):
                    j += 1
                if j > i + 1:
                    spans.append((i, j, "ORG"))
                    flags.append((i, "rule:org_head"))
            spans.sort()
    if "org_prefix" in rules:
        for k, (s, e, t) in enumerate(list(spans)):
            if t != "ORG":
                continue
            for pre in ORG_PREFIXES:
                L = len(pre)
                if s >= L and tuple(nfc(x).lower() for x in words[s - L:s]) == pre and all(owner(q) is None for q in range(s - L, s)):
                    spans[k] = (s - L, e, t)
                    flags.append((s - L, "rule:org_prefix"))
                    break
        spans.sort()
    if "org_loc" in rules:                                           # ORG liền kề LOC -> LOC là phần của tên tổ chức
        merged = []
        for sp in spans:
            if merged and merged[-1][2] == "ORG" and sp[2] == "LOC" and merged[-1][1] == sp[0]:
                merged[-1] = (merged[-1][0], sp[1], "ORG")
                flags.append((sp[0], "rule:org_loc"))
            else:
                merged.append(sp)
        spans = merged
    return sorted(spans), flags


# --------------------------------------------------------------------------------------
# Từ nhãn âm tiết của model -> nhãn BIO theo token (từ) của dự án
# --------------------------------------------------------------------------------------
def label_words(words: list[str], syl_preds: list[tuple[str, float]], low_conf: float = 0.70, fix_titles: bool = True, rules=ALL_RULES):
    """
    words: các token của một câu (như trong CSV). syl_preds: dự đoán (nhãn, xác suất) cho từng âm tiết, theo thứ tự.
    Trả về (labels, flags). flags = [(chỉ số token, lý do)].
    """
    syl_counts = [len(split_syllables(w)) for w in words]
    assert sum(syl_counts) == len(syl_preds), "Số âm tiết không khớp số dự đoán"
    # 1) Gom nhãn âm tiết thành các thực thể (ent_id) ở mức âm tiết
    ent_of_syl, ent_type, ent_raw, cur, cur_t, nxt = [], {}, {}, None, None, 0
    for tag, _ in syl_preds:
        pre, raw = parse_tag(tag)
        if raw is None:
            ent_of_syl.append(None)
            cur = None
            continue
        t = TYPE_MAP.get(raw, "OTHER")
        if pre == "B" or cur is None or raw != cur_t:
            cur, cur_t = nxt, raw
            ent_type[cur], ent_raw[cur] = t, raw
            nxt += 1
        ent_of_syl.append(cur)
    # 2) Mỗi token lấy thực thể của âm tiết đầu tiên có thực thể; độ tin cậy = min xác suất các âm tiết
    labels, flags, prev_e, pos = [], [], None, 0
    conf = []
    for w, n in zip(words, syl_counts):
        ents = [e for e in ent_of_syl[pos:pos + n] if e is not None]
        conf.append(min(p for _, p in syl_preds[pos:pos + n]))
        e = ents[0] if ents else None
        pos += n
        if e is None:
            labels.append("O")
            prev_e = None
            continue
        t = ent_type[e]
        if t == "OTHER":
            labels.append("O")
            flags.append((len(labels) - 1, f"model_type:{ent_raw[e]}"))
            prev_e = None
            continue
        labels.append(("I-" if e == prev_e else "B-") + t)
        prev_e = e
    # 3) Làm sạch: bỏ dấu câu ở đầu/cuối thực thể, bỏ chức danh ở đầu thực thể PER, rồi áp quy tắc theo guideline
    spans = []
    for s, e, t in extract_spans(labels):
        while s < e and PUNCT_RE.match(words[s]):
            s += 1
        while e > s and PUNCT_RE.match(words[e - 1]):
            e -= 1
        if t == "PER" and fix_titles:
            while s < e and is_title(words[s]):
                s += 1
        if s < e:
            spans.append((s, e, t))
    if rules:
        spans, rule_flags = apply_rules(words, spans, set(rules))
        flags.extend(rule_flags)
    labels = spans_to_labels(len(words), spans)
    # 4) Cờ độ tin cậy thấp trên các token thuộc thực thể
    for s, e, t in spans:
        for k in range(s, e):
            if conf[k] < low_conf:
                flags.append((k, f"low_conf:{conf[k]:.2f}"))
    return labels, sorted(flags)


# --------------------------------------------------------------------------------------
# Luồng chính
# --------------------------------------------------------------------------------------
def doc_sort_key(d: str):
    m = re.search(r"(\d+)$", d)
    return int(m.group(1)) if m else 0


def sentence_groups(df: pd.DataFrame):
    """Trả về list ((doc, sent), mảng vị trí dòng) theo thứ tự xuất hiện trong file."""
    groups = df.groupby(["document_id", "sentence_id"], sort=False).indices
    return sorted(groups.items(), key=lambda kv: kv[1].min())


def run_model(tagger, df, groups, low_conf, fix_titles, rules=ALL_RULES):
    sent_words = [df["token"].iloc[idx].tolist() for _, idx in groups]
    syl_lists = [[s for w in words for s in split_syllables(w)] for words in sent_words]
    preds = tagger.predict(syl_lists)
    return [label_words(w, p, low_conf, fix_titles, rules) for w, p in zip(sent_words, preds)], sent_words


def parse_list(s):
    return {x.strip() for x in s.split(",") if x.strip()} if s else set()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Gán nhãn NER nháp bằng ELECTRA cho các bài chưa gán trong ner_annotation.csv")
    ap.add_argument("--input", required=True, help="File CSV đầu vào (5 cột)")
    ap.add_argument("--output", help="File CSV đầu ra (mặc định: <input>_prelabeled.csv)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Tên model trên Hugging Face (mặc định {DEFAULT_MODEL})")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--low-conf", type=float, default=0.70, help="Ngưỡng xác suất; thực thể thấp hơn ngưỡng sẽ bị đánh cờ")
    ap.add_argument("--only-docs", help="Chỉ xử lý các bài này, vd. doc_10,doc_11")
    ap.add_argument("--exclude-docs", help="Bỏ qua các bài này, vd. doc_6,doc_7")
    ap.add_argument("--limit-docs", type=int, help="Chỉ xử lý N bài chưa gán đầu tiên (để chạy thử)")
    ap.add_argument("--no-title-fix", action="store_true", help="Tắt bước tự bỏ chức danh khỏi thực thể PER")
    ap.add_argument("--rules", default=",".join(ALL_RULES), help=f"Quy tắc hậu xử lý, cách nhau bằng dấu phẩy, hoặc 'none'. Mặc định: {','.join(ALL_RULES)}")
    ap.add_argument("--validate-only", action="store_true", help="Chỉ kiểm tra nhãn tay rồi thoát")
    ap.add_argument("--evaluate", action="store_true", help="Chạy model trên bài đã gán tay và tính F1 so với nhãn tay")
    ap.add_argument("--strict", action="store_true", help="Dừng nếu nhãn tay có lỗi")
    ap.add_argument("--issues-output", help="Xuất toàn bộ lỗi nhãn tay ra CSV")
    args = ap.parse_args(argv)

    inp = Path(args.input)
    df = pd.read_csv(inp, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    miss = [c for c in COLUMNS if c not in df.columns]
    if miss:
        sys.exit(f"File thiếu cột: {miss}. Cần đủ: {COLUMNS}")
    df = df[COLUMNS].copy()
    all_docs = list(dict.fromkeys(df["document_id"]))
    labeled = [d for d in all_docs if (df.loc[df["document_id"] == d, "label"] != "").any()]
    print(f"[dữ liệu] {len(df)} dòng, {len(all_docs)} bài; đã có nhãn tay: {len(labeled)} bài ({', '.join(sorted(labeled, key=doc_sort_key))})")

    print("[kiểm tra] nhãn tay:")
    issues = validate_docs(df, labeled)
    print_issues(issues)
    if args.issues_output and issues:
        pd.DataFrame(issues, columns=["document_id", "sentence_id", "token_id", "token", "problem"]).to_csv(args.issues_output, index=False, encoding="utf-8")
        print(f"  Đã ghi danh sách lỗi: {args.issues_output}")
    if args.validate_only:
        return 1 if issues else 0
    if issues and args.strict:
        sys.exit("Dừng vì --strict và nhãn tay còn lỗi. Hãy sửa rồi chạy lại.")

    groups = sentence_groups(df)
    do_fix = not args.no_title_fix
    rules = () if args.rules.strip().lower() == "none" else tuple(r.strip() for r in args.rules.split(",") if r.strip())
    bad_rules = [r for r in rules if r not in ALL_RULES]
    if bad_rules:
        sys.exit(f"Quy tắc không tồn tại: {bad_rules}. Hợp lệ: {ALL_RULES} hoặc none")
    print(f"[quy tắc] hậu xử lý: {', '.join(rules) if rules else 'không dùng'}")

    # ---------------------------------------------------------------- chế độ đánh giá
    if args.evaluate:
        try:
            from seqeval.metrics import classification_report
            from seqeval.scheme import IOB2
        except ImportError:
            sys.exit("Thiếu seqeval. Hãy cài: pip install -r requirements-annotation.txt")
        lab_set = set(labeled)
        ev = [(k, idx) for k, idx in groups if k[0] in lab_set and all(l in VALID_LABELS for l in df["label"].iloc[idx])]
        skipped = sum(1 for k, _ in groups if k[0] in lab_set) - len(ev)
        print(f"[đánh giá] {len(ev)} câu hợp lệ trong {len(labeled)} bài gán tay (bỏ {skipped} câu có nhãn lỗi/trống)")
        tagger = ElectraTagger(args.model, args.device, args.batch_size)
        res, words = run_model(tagger, df, ev, args.low_conf, do_fix, rules)
        gold = [df["label"].iloc[idx].tolist() for _, idx in ev]
        pred = [r[0] for r in res]
        print("\n" + classification_report(gold, pred, mode="strict", scheme=IOB2, digits=3, zero_division=0))
        rows = [(k[0], k[1], render(w, g), render(w, p)) for (k, _), w, g, p in zip(ev, words, gold, pred) if g != p]
        out = inp.with_name(inp.stem + "_eval_diff.csv")
        pd.DataFrame(rows, columns=["document_id", "sentence_id", "gold", "model"]).to_csv(out, index=False, encoding="utf-8")
        print(f"[đánh giá] {len(rows)}/{len(ev)} câu có khác biệt. Chi tiết: {out}")
        return 0

    # ---------------------------------------------------------------- chế độ gán nháp
    only, excl = parse_list(args.only_docs), parse_list(args.exclude_docs)
    todo_docs = [d for d in all_docs if d not in set(labeled) and (not only or d in only) and d not in excl]
    if args.limit_docs:
        todo_docs = todo_docs[: args.limit_docs]
    if not todo_docs:
        sys.exit("Không có bài nào cần gán (tất cả đã có nhãn hoặc bị lọc).")
    todo = set(todo_docs)
    sel = [(k, idx) for k, idx in groups if k[0] in todo]
    print(f"[gán nháp] {len(todo_docs)} bài, {len(sel)} câu, {sum(len(i) for _, i in sel)} token")
    tagger = ElectraTagger(args.model, args.device, args.batch_size)
    res, words = run_model(tagger, df, sel, args.low_conf, do_fix, rules)

    new_labels = df["label"].tolist()
    flag_rows = []
    for ((doc, sid), idx), (labels, flags), w in zip(sel, res, words):
        for pos, lab in zip(idx, labels):
            new_labels[pos] = lab
        for k, reason in flags:
            flag_rows.append((doc, sid, df["token_id"].iloc[idx[k]], w[k], labels[k], reason))
    out_df = df.copy()
    out_df["label"] = new_labels

    out = Path(args.output) if args.output else inp.with_name(inp.stem + "_prelabeled.csv")
    out_df.to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    flags_path = out.with_name(out.stem + "_review_flags.csv")
    pd.DataFrame(flag_rows, columns=["document_id", "sentence_id", "token_id", "token", "label_model", "reason"]).to_csv(flags_path, index=False, encoding="utf-8")
    status = []
    for d in all_docs:
        lab = out_df.loc[out_df["document_id"] == d, "label"]
        st = "hand" if d in set(labeled) else ("model" if d in todo else "unlabeled")
        status.append((d, st, int(lab.str.startswith("B-").sum())))
    status_path = out.with_name(out.stem + "_status.csv")
    pd.DataFrame(status, columns=["document_id", "status", "num_entities"]).to_csv(status_path, index=False, encoding="utf-8")

    bad = validate_docs(out_df, todo_docs)
    ents = out_df.loc[out_df["document_id"].isin(todo), "label"]
    print(f"[xong] Thực thể model gán: PER={int((ents == 'B-PER').sum())}, ORG={int((ents == 'B-ORG').sum())}, LOC={int((ents == 'B-LOC').sum())}")
    print(f"[xong] Lỗi BIO trong phần model gán: {len(bad)} (phải là 0)")
    print(f"[xong] Kết quả: {out}\n       Cần xem lại ({len(flag_rows)} dòng): {flags_path}\n       Trạng thái từng bài: {status_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
