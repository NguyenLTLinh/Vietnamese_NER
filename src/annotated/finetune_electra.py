#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finetune_electra.py - Fine-tune ELECTRA trên các bài ĐÃ gán tay, rồi gán nhãn nháp cho các bài CHƯA gán.

Script này hỗ trợ quy trình gán nhãn bán tự động (pre-labeling): học từ một tập bài đã gán tay theo đúng
guideline của nhóm (chức danh là O, từ chỉ loại nằm trong LOC, cả cụm tổ chức là ORG...) để sinh nhãn nháp
cho các bài còn lại trước khi rà soát thủ công. Việc huấn luyện và đánh giá mô hình NER chính (Word2Vec +
BiLSTM-CRF) trên `data/splits/document_splits.csv` được thực hiện riêng tại `src/models/train.py`.

Quy trình
---------
1. Đọc CSV (document_id, sentence_id, token_id, token, label). Token là âm tiết, dấu câu có thể đã tách hoặc còn dính.
2. Bài có nhãn (không còn ô trống) = dữ liệu huấn luyện. Bài cuối cùng trong số đó (mặc định 4 bài) để kiểm tra (dev).
3. Khởi tạo từ NlpHUST/ner-vietnamese-electra-base, thay đầu phân loại 9 nhãn bằng 7 nhãn (O, B/I-PER, B/I-ORG, B/I-LOC),
   sao chép trọng số của các nhãn tương ứng (PERSON->PER, ORGANIZATION->ORG, LOCATION->LOC) nên điểm xuất phát đã khá tốt.
4. Huấn luyện vài epoch, giữ epoch có F1 dev cao nhất, in F1 trước và sau khi fine-tune.
5. Gán nhãn cho các bài chưa gán. Bài đã gán tay KHÔNG bị đụng tới.

Ví dụ
-----
  python src/annotated/finetune_electra.py --input data/annotation/ner_annotation.csv --epochs 1 --limit-docs 1   # chạy thử
  python src/annotated/finetune_electra.py --input data/annotation/ner_annotation.csv                           # chạy đầy đủ
  python src/annotated/finetune_electra.py --input data/annotation/ner_annotation.csv --load-dir electra_ner_ft # dùng model đã lưu, không train lại
"""
from __future__ import annotations

import argparse
import copy
import math
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd

DEFAULT_MODEL = "NlpHUST/ner-vietnamese-electra-base"
COLUMNS = ["document_id", "sentence_id", "token_id", "token", "label"]
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
L2I = {l: i for i, l in enumerate(LABELS)}
TYPE_MAP = {"PER": "PER", "PERSON": "PER", "LOC": "LOC", "LOCATION": "LOC", "ORG": "ORG", "ORGANIZATION": "ORG"}


# Tiện ích nhãn BIO
def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def extract_spans(labels):
    """Chuỗi nhãn BIO -> [(start, end_exclusive, type)]. I- đứng sai chỗ được coi là bắt đầu thực thể mới."""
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


def spans_to_labels(n, spans):
    labels = ["O"] * n
    for s, e, t in spans:
        labels[s] = f"B-{t}"
        for k in range(s + 1, e):
            labels[k] = f"I-{t}"
    return labels


def repair_bio(labels):
    """Sửa các chuỗi BIO không hợp lệ (I- sau O, I- khác loại) thành BIO hợp lệ."""
    return spans_to_labels(len(labels), extract_spans(labels))


def render(words, labels):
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


def label_mapping(old_id2label):
    """Chỉ số nhãn mới -> chỉ số nhãn cũ của model gốc (để khởi tạo đầu phân loại)."""
    def norm(tag):
        if tag == "O":
            return "O"
        m = re.match(r"^([BI])-(.+)$", str(tag))
        t = TYPE_MAP.get(m.group(2).upper()) if m else None
        return f"{m.group(1)}-{t}" if t else None
    by_norm = {}
    for k, v in old_id2label.items():
        n = norm(v)
        if n and n not in by_norm:
            by_norm[n] = int(k)
    return {L2I[l]: by_norm[l] for l in LABELS if l in by_norm}


def validate_docs(df, docs):
    """Lỗi trong các bài đã gán: nhãn trống/không hợp lệ, lỗi BIO, token_id không liên tục."""
    issues = []
    for (doc, sid), g in df[df["document_id"].isin(docs)].groupby(["document_id", "sentence_id"], sort=False):
        prev, prev_tid = "O", None
        for r in g.itertuples(index=False):
            try:
                tid = int(r.token_id)
            except ValueError:
                tid = None
            if prev_tid is not None and tid is not None and tid != prev_tid + 1:
                issues.append((doc, sid, r.token_id, r.token, "token_id không liên tục (có thể đã xóa/thêm dòng)"))
            prev_tid = tid if tid is not None else prev_tid
            lab = r.label
            if lab == "":
                issues.append((doc, sid, r.token_id, r.token, "nhãn trống"))
                prev = "O"
                continue
            if lab not in L2I:
                issues.append((doc, sid, r.token_id, r.token, f"nhãn không hợp lệ '{lab}'"))
                prev = "O"
                continue
            if lab.startswith("I-") and not (prev != "O" and prev[2:] == lab[2:]):
                issues.append((doc, sid, r.token_id, r.token, f"{lab} đứng sau '{prev}'"))
            prev = lab
    return issues


def doc_sort_key(d):
    m = re.search(r"(\d+)$", str(d))
    return int(m.group(1)) if m else 0


def entity_f1(gold, pred):
    from seqeval.metrics import f1_score
    from seqeval.scheme import IOB2
    return float(f1_score(gold, pred, mode="strict", scheme=IOB2, zero_division=0))


# Model (import thư viện nặng ở đây để phần còn lại test được mà không cần torch)
class NerModel:
    def __init__(self, name_or_dir, device="auto", batch_size=8, max_subwords=250):
        try:
            import torch
            from transformers import AutoModelForTokenClassification, AutoTokenizer
        except ImportError:
            sys.exit("Thiếu thư viện. Hãy cài: pip install -r requirements.txt")
        self.torch = torch
        self.batch_size = batch_size
        self.max_subwords = max_subwords
        print(f"[model] Đang tải '{name_or_dir}'...")
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_dir)
        try:
            self.model = AutoModelForTokenClassification.from_pretrained(name_or_dir, use_kernels=False)
        except TypeError:
            self.model = AutoModelForTokenClassification.from_pretrained(name_or_dir)
        if hasattr(self.model, "set_use_kernels"):
            try:
                self.model.set_use_kernels(False)
            except Exception:
                pass
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(device)
        self.cls_id = getattr(self.tokenizer, "cls_token_id", None)
        self.sep_id = getattr(self.tokenizer, "sep_token_id", None)
        self.pad_id = getattr(self.tokenizer, "pad_token_id", None) or 0
        self.unk_id = getattr(self.tokenizer, "unk_token_id", None)
        self.prefix = 1 if self.cls_id is not None else 0
        self._setup_head(AutoModelForTokenClassification, name_or_dir)
        self.model.to(self.device)
        print(f"[model] Thiết bị: {self.device} | Nhãn: {[self.model.config.id2label[i] for i in range(len(self.model.config.id2label))]}")

    # --- thay đầu phân loại 9 nhãn bằng 7 nhãn của nhóm, giữ lại tri thức của các nhãn tương ứng
    def _setup_head(self, auto_cls, name_or_dir):
        torch, cfg = self.torch, self.model.config
        cur = [cfg.id2label[i] for i in range(len(cfg.id2label))]
        if cur == LABELS:                                   # model đã fine-tune từ trước
            return
        old = {int(k): v for k, v in cfg.id2label.items()}
        clf = getattr(self.model, "classifier", None)
        if isinstance(clf, torch.nn.Linear):
            mapping = label_mapping(old)
            new = torch.nn.Linear(clf.in_features, len(LABELS))
            with torch.no_grad():
                for i in range(len(LABELS)):
                    if i in mapping:
                        new.weight[i] = clf.weight[mapping[i]]
                        new.bias[i] = clf.bias[mapping[i]]
                    else:
                        new.weight[i].normal_(0, 0.02)
                        new.bias[i].zero_()
            self.model.classifier = new
            print(f"[model] Khởi tạo đầu 7 nhãn từ {len(mapping)} nhãn tương ứng của model gốc")
        else:                                               # dự phòng: khởi tạo ngẫu nhiên
            self.model = auto_cls.from_pretrained(name_or_dir, num_labels=len(LABELS), ignore_mismatched_sizes=True)
            print("[model] CẢNH BÁO: không sao chép được đầu phân loại, khởi tạo ngẫu nhiên (cần nhiều dữ liệu hơn)")
        self.model.config.num_labels = len(LABELS)          # đặt num_labels TRƯỚC, rồi mới đặt id2label
        self.model.num_labels = len(LABELS)
        self.model.config.id2label = {i: l for i, l in enumerate(LABELS)}
        self.model.config.label2id = dict(L2I)

    # --- mã hóa: mỗi token -> các subword; nhãn/dự đoán lấy ở subword đầu tiên của token
    def _chunks(self, tokens):
        tok, chunks = self.tokenizer, []
        cur_ids, cur_first, cur_start = [], [], 0
        for j, t in enumerate(tokens):
            pid = list(tok(nfc(t), add_special_tokens=False)["input_ids"])
            if not pid:
                pid = [self.unk_id if self.unk_id is not None else self.pad_id]
            if cur_ids and len(cur_ids) + len(pid) > self.max_subwords:
                chunks.append((cur_start, cur_ids, cur_first))
                cur_ids, cur_first, cur_start = [], [], j
            cur_first.append(len(cur_ids))
            cur_ids.extend(pid)
        if cur_ids:
            chunks.append((cur_start, cur_ids, cur_first))
        return chunks

    def _pad(self, items):
        """items: [(ids, first_positions, label_ids hoặc None)] -> (input_ids, attention_mask, labels)."""
        torch = self.torch
        seqs = [([self.cls_id] if self.cls_id is not None else []) + ids + ([self.sep_id] if self.sep_id is not None else []) for ids, _, _ in items]
        width = max(len(s) for s in seqs)
        input_ids = torch.full((len(items), width), self.pad_id, dtype=torch.long)
        att = torch.zeros((len(items), width), dtype=torch.long)
        lab = torch.full((len(items), width), -100, dtype=torch.long)
        for i, ((ids, first, labels), seq) in enumerate(zip(items, seqs)):
            input_ids[i, :len(seq)] = torch.tensor(seq)
            att[i, :len(seq)] = 1
            if labels is not None:
                for k, pos in enumerate(first):
                    lab[i, self.prefix + pos] = labels[k]
        return input_ids, att, lab

    # --- dự đoán: trả về với mỗi câu một danh sách (nhãn, xác suất) theo từng token
    def predict(self, sentences, progress=True):
        torch = self.torch
        self.model.eval()
        chunks = [(si, start, ids, first) for si, toks in enumerate(sentences) for start, ids, first in self._chunks(toks)]
        out = [[None] * len(t) for t in sentences]
        order = sorted(range(len(chunks)), key=lambda k: len(chunks[k][2]))
        t0 = time.time()
        for b in range(0, len(order), self.batch_size):
            batch = [chunks[k] for k in order[b:b + self.batch_size]]
            input_ids, att, _ = self._pad([(c[2], c[3], None) for c in batch])
            with torch.inference_mode():
                logits = self.model(input_ids=input_ids.to(self.device), attention_mask=att.to(self.device)).logits
            probs = logits.softmax(-1).cpu()
            for i, (si, start, _, first) in enumerate(batch):
                for k, pos in enumerate(first):
                    p = probs[i, self.prefix + pos]
                    idx = int(p.argmax())
                    out[si][start + k] = (self.model.config.id2label[idx], float(p[idx]))
            if progress and ((b // self.batch_size) % 25 == 0 or b + self.batch_size >= len(order)):
                print(f"[dự đoán] {min(b + self.batch_size, len(order))}/{len(order)} đoạn ({time.time() - t0:.0f}s)")
        return out

    def predict_labels(self, sentences, progress=True):
        return [[l for l, _ in s] for s in self.predict(sentences, progress)]

    # --- huấn luyện
    def fit(self, train, dev, epochs=10, lr=3e-5, seed=42):
        """train, dev: danh sách (tokens, labels). Trả về dict tóm tắt; giữ lại trọng số của epoch có F1 dev tốt nhất."""
        torch = self.torch
        random.seed(seed)
        torch.manual_seed(seed)
        items = []
        for toks, labs in train:
            ids_lab = [L2I[l] for l in labs]
            for start, ids, first in self._chunks(toks):
                items.append((ids, first, ids_lab[start:start + len(first)]))
        bs = self.batch_size
        steps = max(1, epochs * math.ceil(len(items) / bs))
        warm = max(1, int(0.1 * steps))
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
        dev_gold = [l for _, l in dev]

        def dev_f1():
            if not dev:
                return None
            pred = [repair_bio(p) for p in self.predict_labels([t for t, _ in dev], progress=False)]
            return entity_f1(dev_gold, pred)

        baseline = dev_f1()
        print(f"[huấn luyện] {len(train)} câu ({len(items)} đoạn), {len(dev)} câu dev, {epochs} epoch, {steps} bước")
        if baseline is not None:
            print(f"[huấn luyện] Epoch 0 (chưa fine-tune): F1 dev = {baseline:.3f}")
        best_f1, best_ep, best_state = -1.0, 0, None
        for ep in range(1, epochs + 1):
            self.model.train()
            random.shuffle(items)
            total, t0 = 0.0, time.time()
            for b in range(0, len(items), bs):
                input_ids, att, lab = self._pad(items[b:b + bs])
                logits = self.model(input_ids=input_ids.to(self.device), attention_mask=att.to(self.device)).logits
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), lab.to(self.device).reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                total += float(loss.item())
            f1 = dev_f1()
            msg = f"[huấn luyện] Epoch {ep}/{epochs}: loss = {total / max(1, math.ceil(len(items) / bs)):.4f}"
            msg += f" | F1 dev = {f1:.3f}" if f1 is not None else ""
            print(msg + f" ({time.time() - t0:.0f}s)")
            score = f1 if f1 is not None else float(ep)       # không có dev: lấy epoch cuối
            if score > best_f1:
                best_f1, best_ep = score, ep
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if best_state is not None:
            self.model.load_state_dict(best_state)
        print(f"[huấn luyện] Giữ epoch {best_ep}" + (f" (F1 dev = {best_f1:.3f})" if dev else ""))
        return {"baseline_f1": baseline, "best_f1": best_f1 if dev else None, "best_epoch": best_ep}

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"[model] Đã lưu model fine-tune vào: {path}")


# Luồng chính
def parse_list(s):
    return {x.strip() for x in s.split(",") if x.strip()} if s else set()


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Fine-tune ELECTRA trên bài đã gán tay và gán nhãn nháp cho bài chưa gán")
    ap.add_argument("--input", required=True, help="File CSV đầu vào (5 cột)")
    ap.add_argument("--output", help="File CSV đầu ra (mặc định: <input>_prelabeled.csv)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Model gốc trên Hugging Face (mặc định {DEFAULT_MODEL})")
    ap.add_argument("--save-dir", default="electra_ner_ft", help="Thư mục lưu model sau fine-tune")
    ap.add_argument("--no-save", action="store_true", help="Không lưu model")
    ap.add_argument("--load-dir", help="Dùng model đã fine-tune từ thư mục này, bỏ qua bước huấn luyện")
    ap.add_argument("--dev-docs", type=int, default=4, help="Số bài gán tay cuối cùng dùng để kiểm tra (0 = train trên tất cả)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--low-conf", type=float, default=0.70, help="Thực thể có xác suất thấp hơn ngưỡng sẽ bị đánh cờ")
    ap.add_argument("--only-docs", help="Chỉ gán các bài này, vd. 21,22")
    ap.add_argument("--exclude-docs", help="Bỏ qua các bài này khi gán")
    ap.add_argument("--limit-docs", type=int, help="Chỉ gán N bài chưa gán đầu tiên (để chạy thử)")
    ap.add_argument("--issues-output", help="Xuất lỗi nhãn tay ra CSV")
    args = ap.parse_args(argv)

    inp = Path(args.input)
    df = pd.read_csv(inp, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    miss = [c for c in COLUMNS if c not in df.columns]
    if miss:
        sys.exit(f"File thiếu cột: {miss}")
    df = df[COLUMNS].copy()
    all_docs = list(dict.fromkeys(df["document_id"]))
    labeled = [d for d in all_docs if (df.loc[df["document_id"] == d, "label"] != "").any()]
    print(f"[dữ liệu] {len(df)} dòng, {len(all_docs)} bài; có nhãn tay: {len(labeled)} bài")

    issues = validate_docs(df, labeled)
    partial = sorted({i[0] for i in issues if i[4] == "nhãn trống"}, key=doc_sort_key)
    hard = [i for i in issues if i[4] != "nhãn trống"]
    if args.issues_output and issues:
        pd.DataFrame(issues, columns=["document_id", "sentence_id", "token_id", "token", "problem"]).to_csv(args.issues_output, index=False, encoding="utf-8")
    for doc, sid, tid, tok, msg in hard[:30]:
        print(f"  - bài {doc}, câu {sid}, token_id {tid}, '{tok}': {msg}")
    if hard:
        sys.exit(f"Dừng: có {len(hard)} lỗi trong nhãn tay (nhãn sai/lỗi BIO/thiếu dòng). Hãy sửa rồi chạy lại.")
    if partial:
        print(f"[cảnh báo] Bài gán dở (còn ô trống), sẽ KHÔNG dùng để train và KHÔNG gán nháp: {partial}")
    complete = [d for d in labeled if d not in set(partial)]

    groups = df.groupby(["document_id", "sentence_id"], sort=False).indices
    groups = sorted(groups.items(), key=lambda kv: kv[1].min())

    def sents_of(docs):
        dset = set(docs)
        return [(k, idx) for k, idx in groups if k[0] in dset]

    # --huấn luyện / nạp model
    if args.load_dir:
        model = NerModel(args.load_dir, args.device, args.batch_size)
    else:
        if not complete:
            sys.exit("Chưa có bài nào gán tay hoàn chỉnh để huấn luyện.")
        dev_docs = complete[-args.dev_docs:] if args.dev_docs > 0 and len(complete) > args.dev_docs else []
        train_docs = [d for d in complete if d not in set(dev_docs)]
        print(f"[chia] train: {len(train_docs)} bài | dev: {len(dev_docs)} bài ({', '.join(dev_docs) if dev_docs else 'không có'})")

        def pack(docs):
            return [(df["token"].iloc[idx].tolist(), df["label"].iloc[idx].tolist()) for _, idx in sents_of(docs)]

        train, dev = pack(train_docs), pack(dev_docs)
        model = NerModel(args.model, args.device, args.batch_size)
        summary = model.fit(train, dev, args.epochs, args.lr, args.seed)
        if dev:
            pred = [repair_bio(p) for p in model.predict_labels([t for t, _ in dev], progress=False)]
            gold = [l for _, l in dev]
            try:
                from seqeval.metrics import classification_report
                from seqeval.scheme import IOB2
                print("\n" + classification_report(gold, pred, mode="strict", scheme=IOB2, digits=3, zero_division=0))
            except ImportError:
                pass
            diff = [(k[0], k[1], render(t, g), render(t, p)) for (k, _), (t, g), p in zip(sents_of(dev_docs), dev, pred) if g != p]
            dpath = inp.with_name(inp.stem + "_dev_diff.csv")
            pd.DataFrame(diff, columns=["document_id", "sentence_id", "gold", "model"]).to_csv(dpath, index=False, encoding="utf-8")
            print(f"[dev] F1 trước fine-tune {summary['baseline_f1']:.3f} -> sau fine-tune {summary['best_f1']:.3f}; "
                  f"{len(diff)}/{len(dev)} câu còn khác nhãn tay. Chi tiết: {dpath}")
        if not args.no_save:
            model.save(args.save_dir)

    # --gán nhãn các bài chưa gán
    only, excl = parse_list(args.only_docs), parse_list(args.exclude_docs)
    skip = set(labeled)
    todo_docs = [d for d in all_docs if d not in skip and (not only or d in only) and d not in excl]
    if args.limit_docs:
        todo_docs = todo_docs[: args.limit_docs]
    if not todo_docs:
        print("Không có bài nào cần gán nhãn.")
        return 0
    sel = sents_of(todo_docs)
    print(f"[gán nháp] {len(todo_docs)} bài, {len(sel)} câu, {sum(len(i) for _, i in sel)} token")
    words = [df["token"].iloc[idx].tolist() for _, idx in sel]
    preds = model.predict(words)

    new_labels = df["label"].tolist()
    flags = []
    for ((doc, sid), idx), w, p in zip(sel, words, preds):
        raw = [l for l, _ in p]
        fixed = repair_bio(raw)
        for k, pos in enumerate(idx):
            new_labels[pos] = fixed[k]
            if fixed[k] != raw[k]:
                flags.append((doc, sid, df["token_id"].iloc[pos], w[k], fixed[k], "bio_repair"))
            elif fixed[k] != "O" and p[k][1] < args.low_conf:
                flags.append((doc, sid, df["token_id"].iloc[pos], w[k], fixed[k], f"low_conf:{p[k][1]:.2f}"))
    out_df = df.copy()
    out_df["label"] = new_labels
    out = Path(args.output) if args.output else inp.with_name(inp.stem + "_prelabeled.csv")
    out_df.to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    fpath = out.with_name(out.stem + "_review_flags.csv")
    pd.DataFrame(flags, columns=["document_id", "sentence_id", "token_id", "token", "label_model", "reason"]).to_csv(fpath, index=False, encoding="utf-8")
    status = []
    for d in all_docs:
        lab = out_df.loc[out_df["document_id"] == d, "label"]
        st = "hand" if d in set(complete) else ("model" if d in set(todo_docs) else ("partial" if d in set(partial) else "unlabeled"))
        status.append((d, st, int(lab.str.startswith("B-").sum())))
    spath = out.with_name(out.stem + "_status.csv")
    pd.DataFrame(status, columns=["document_id", "status", "num_entities"]).to_csv(spath, index=False, encoding="utf-8")
    ents = out_df.loc[out_df["document_id"].isin(set(todo_docs)), "label"]
    bad = validate_docs(out_df, todo_docs)
    print(f"[xong] Thực thể model gán: PER={int((ents == 'B-PER').sum())}, ORG={int((ents == 'B-ORG').sum())}, LOC={int((ents == 'B-LOC').sum())}")
    print(f"[xong] Lỗi BIO trong phần model gán: {len(bad)} (phải là 0)")
    print(f"[xong] Kết quả: {out}\n       Cần xem lại ({len(flags)} dòng): {fpath}\n       Trạng thái từng bài: {spath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
