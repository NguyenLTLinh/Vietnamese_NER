"""Evaluate BiLSTM-CRF: label distribution stats, error analysis (BIO confusion matrix & OOV impact), and BiLSTM baseline comparison.

Run:
    python src/models/evaluate.py                 # run both error analysis and BiLSTM (no CRF) baseline comparison
    python src/models/evaluate.py --stats-only    # print per-split (train/valid/test) entity & BIO label statistics only
    python src/models/evaluate.py --error-only    # only generate results/error_analysis.md (includes label stats)
    python src/models/evaluate.py --baseline-only # only generate results/baseline_comparison.json
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.model import BiLSTMCRF, BiLSTMTagger, load_embedding_matrix
from src.models.train import extract_entities, load_split


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


# ---------------------------------------------------------------------------
# Part 1: Error analysis & 7x7 BIO confusion matrix
# ---------------------------------------------------------------------------

def analyze_split(model, loader, id_to_label, id_to_token, unk_id, device, split_name):
    model.eval()
    label_names = [id_to_label[i] for i in range(len(id_to_label))]
    confusion = {g: {p: 0 for p in label_names} for g in label_names}
    error_categories = Counter()
    type_confusions = Counter()
    oov_stats = {"tp_with_oov": 0, "fn_with_oov": 0, "tp_no_oov": 0, "fn_no_oov": 0}
    examples = defaultdict(list)

    total_tp = total_fp = total_fn = 0
    per_type = {t: {"tp": 0, "fp": 0, "fn": 0} for t in ("PER", "ORG", "LOC")}

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["mask"].to(device)
            pred_labels = model.predict_labels(input_ids, mask=mask)
            for i, pred in enumerate(pred_labels):
                n = int(mask[i].sum())
                ids = batch["input_ids"][i, :n].tolist()
                tokens = [id_to_token[tid] for tid in ids]
                gold = [id_to_label[int(x)] for x in batch["labels"][i, :n]]

                for g, p in zip(gold, pred):
                    confusion[g][p] += 1

                gold_ents = extract_entities(gold)
                pred_ents = extract_entities(pred)

                for et, st, en in gold_ents & pred_ents:
                    per_type[et]["tp"] += 1
                    total_tp += 1
                    has_oov = any(tid == unk_id for tid in ids[st:en + 1])
                    oov_stats["tp_with_oov" if has_oov else "tp_no_oov"] += 1

                missed = gold_ents - pred_ents
                spurious = pred_ents - gold_ents
                matched_spurious = set()

                for g_ent in sorted(missed, key=lambda x: (x[1], x[2])):
                    g_type, gs, ge = g_ent
                    per_type[g_type]["fn"] += 1
                    total_fn += 1
                    has_oov = any(tid == unk_id for tid in ids[gs:ge + 1])
                    oov_stats["fn_with_oov" if has_oov else "fn_no_oov"] += 1
                    span_txt = " ".join(tokens[gs:ge + 1])
                    ctx = " ".join(tokens)

                    exact_wrong_type = [p for p in spurious if p[1] == gs and p[2] == ge and p[0] != g_type]
                    same_type_overlap = [p for p in spurious if p[0] == g_type and not (p[2] < gs or p[1] > ge)]
                    diff_type_overlap = [p for p in spurious if p[0] != g_type and not (p[2] < gs or p[1] > ge)]

                    if exact_wrong_type:
                        p_ent = exact_wrong_type[0]
                        matched_spurious.add(p_ent)
                        error_categories["type_confusion"] += 1
                        type_confusions[f"{g_type}->{p_ent[0]}"] += 1
                        if len(examples["type_confusion"]) < 10:
                            examples["type_confusion"].append({
                                "span": span_txt, "gold": g_type, "pred": p_ent[0],
                                "has_oov": has_oov, "sentence": ctx,
                            })
                    elif same_type_overlap:
                        p_ent = same_type_overlap[0]
                        matched_spurious.add(p_ent)
                        error_categories["boundary_error"] += 1
                        if len(examples["boundary_error"]) < 10:
                            examples["boundary_error"].append({
                                "gold_span": span_txt, "pred_span": " ".join(tokens[p_ent[1]:p_ent[2] + 1]),
                                "type": g_type, "has_oov": has_oov, "sentence": ctx,
                            })
                    elif diff_type_overlap:
                        p_ent = diff_type_overlap[0]
                        matched_spurious.add(p_ent)
                        error_categories["boundary_and_type_error"] += 1
                        if len(examples["boundary_and_type_error"]) < 10:
                            examples["boundary_and_type_error"].append({
                                "gold_span": f"{span_txt} ({g_type})",
                                "pred_span": f"{' '.join(tokens[p_ent[1]:p_ent[2] + 1])} ({p_ent[0]})",
                                "has_oov": has_oov, "sentence": ctx,
                            })
                    else:
                        error_categories["missed_fn"] += 1
                        if len(examples["missed_fn"]) < 10:
                            examples["missed_fn"].append({
                                "span": span_txt, "gold": g_type, "has_oov": has_oov, "sentence": ctx,
                            })

                for p_ent in sorted(spurious, key=lambda x: (x[1], x[2])):
                    p_type, ps, pe = p_ent
                    per_type[p_type]["fp"] += 1
                    total_fp += 1
                    if p_ent not in matched_spurious:
                        error_categories["spurious_fp"] += 1
                        if len(examples["spurious_fp"]) < 10:
                            examples["spurious_fp"].append({
                                "span": " ".join(tokens[ps:pe + 1]),
                                "pred": p_type,
                                "has_oov": any(tid == unk_id for tid in ids[ps:pe + 1]),
                                "sentence": " ".join(tokens),
                            })

    def metrics(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "support": tp + fn}

    oov_total = oov_stats["tp_with_oov"] + oov_stats["fn_with_oov"]
    no_oov_total = oov_stats["tp_no_oov"] + oov_stats["fn_no_oov"]
    return {
        "split": split_name,
        "metrics": {**{t: metrics(v["tp"], v["fp"], v["fn"]) for t, v in per_type.items()},
                    "ALL": metrics(total_tp, total_fp, total_fn)},
        "error_categories": dict(error_categories),
        "type_confusions": dict(type_confusions.most_common()),
        "oov_entity_recall": {
            "with_oov_recall": round(oov_stats["tp_with_oov"] / oov_total, 4) if oov_total else 0.0,
            "with_oov_count": oov_total,
            "without_oov_recall": round(oov_stats["tp_no_oov"] / no_oov_total, 4) if no_oov_total else 0.0,
            "without_oov_count": no_oov_total,
        },
        "token_confusion_matrix": confusion,
        "examples": dict(examples),
    }


def compute_split_label_stats(data, id_to_label, splits_csv_path: Path):
    """Compute per-split BIO token counts and entity counts for train, valid, test, and ALL."""
    label_names = [id_to_label[i] for i in range(len(id_to_label))]
    doc_counts = {}
    if splits_csv_path.is_file():
        import csv
        with splits_csv_path.open(encoding="utf-8-sig", newline="") as f:
            doc_counts = Counter(r["split"].strip() for r in csv.DictReader(f))

    stats = {}
    for split in ("train", "valid", "test"):
        labels_arr = data[f"{split}_label_ids"]
        mask_arr = data[f"{split}_mask"]
        bio_counts = {name: 0 for name in label_names}
        ent_counts = {"PER": 0, "ORG": 0, "LOC": 0}
        for i in range(labels_arr.shape[0]):
            n = int(mask_arr[i].sum())
            seq = [id_to_label[int(x)] for x in labels_arr[i, :n]]
            for lbl in seq:
                bio_counts[lbl] += 1
            for et, _, _ in extract_entities(seq):
                if et in ent_counts:
                    ent_counts[et] += 1
        total_tokens = sum(bio_counts.values())
        total_ents = sum(ent_counts.values())
        stats[split] = {
            "documents": int(doc_counts.get(split, 0)),
            "sentences": int(labels_arr.shape[0]),
            "tokens": total_tokens,
            "bio_counts": bio_counts,
            "entity_counts": ent_counts,
            "total_entities": total_ents,
            "entity_token_ratio": round((total_tokens - bio_counts.get("O", 0)) / total_tokens, 4) if total_tokens else 0.0,
        }

    # Aggregate ALL
    all_bio = {name: sum(stats[s]["bio_counts"][name] for s in ("train", "valid", "test")) for name in label_names}
    all_ent = {et: sum(stats[s]["entity_counts"][et] for s in ("train", "valid", "test")) for et in ("PER", "ORG", "LOC")}
    all_tok = sum(all_bio.values())
    stats["ALL"] = {
        "documents": sum(stats[s]["documents"] for s in ("train", "valid", "test")),
        "sentences": sum(stats[s]["sentences"] for s in ("train", "valid", "test")),
        "tokens": all_tok,
        "bio_counts": all_bio,
        "entity_counts": all_ent,
        "total_entities": sum(all_ent.values()),
        "entity_token_ratio": round((all_tok - all_bio.get("O", 0)) / all_tok, 4) if all_tok else 0.0,
    }
    return stats


def render_split_stats_markdown(split_stats):
    lines = [
        "## Thống kê loại nhãn theo từng tập (`train` / `valid` / `test`)",
        "",
        "### 1. Thống kê mức thực thể (Entity-level)",
        "",
        "| Tập | Số bài | Số câu | PER | ORG | LOC | Tổng thực thể | % PER | % ORG | % LOC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in ("train", "valid", "test", "ALL"):
        st = split_stats[sp]
        ec = st["entity_counts"]
        tot = max(1, st["total_entities"])
        name = "**Tổng**" if sp == "ALL" else f"`{sp}`"
        lines.append(
            f"| {name} | {st['documents']} | {st['sentences']} | {ec['PER']} | {ec['ORG']} | {ec['LOC']} | "
            f"{st['total_entities']} | {ec['PER']/tot*100:.1f}% | {ec['ORG']/tot*100:.1f}% | {ec['LOC']/tot*100:.1f}% |"
        )
    bio_cols = list(split_stats["ALL"]["bio_counts"].keys())
    lines.extend([
        "",
        "### 2. Thống kê mức token BIO (Token-level)",
        "",
        "| Tập | " + " | ".join(bio_cols) + " | Tổng token | Tỷ lệ token thực thể |",
        "|---|" + "|".join(["---:"] * (len(bio_cols) + 2)) + "|",
    ])
    for sp in ("train", "valid", "test", "ALL"):
        st = split_stats[sp]
        name = "**Tổng**" if sp == "ALL" else f"`{sp}`"
        vals = " | ".join(str(st["bio_counts"][c]) for c in bio_cols)
        lines.append(f"| {name} | {vals} | {st['tokens']} | {st['entity_token_ratio']*100:.2f}% |")
    return lines


def render_markdown(report, split_stats=None):
    lines = ["# Báo cáo phân tích lỗi mô hình BiLSTM-CRF", ""]
    if split_stats:
        lines.extend(render_split_stats_markdown(split_stats))
        lines.append("")
    if all(sp in report for sp in ("train", "valid", "test")):
        lines.extend([
            "## Tổng hợp kết quả đánh giá trên `train` / `valid` / `test`",
            "",
            "| Tập | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 | Support |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sp in ("train", "valid", "test"):
            m = report[sp]["metrics"]
            lines.append(
                f"| `{sp}` | {m['ALL']['precision']:.4f} | {m['ALL']['recall']:.4f} | "
                f"{m['ALL']['f1']:.4f} | {m['PER']['f1']:.4f} | {m['ORG']['f1']:.4f} | "
                f"{m['LOC']['f1']:.4f} | {m['ALL']['support']} |"
            )
        lines.append("")
    for split_name in ("train", "valid", "test"):
        if split_name not in report:
            continue
        s = report[split_name]
        lines.extend([
            f"## Tập `{split_name}`",
            "",
            "| Loại | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ])
        for et in ("PER", "ORG", "LOC", "ALL"):
            m = s["metrics"][et]
            lines.append(f"| {et} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |")
        lines.extend([
            "",
            f"- **Recall trên thực thể có `<UNK>`**: **{s['oov_entity_recall']['with_oov_recall']:.4f}** ({s['oov_entity_recall']['with_oov_count']} thực thể)",
            f"- **Recall trên thực thể không có `<UNK>`**: **{s['oov_entity_recall']['without_oov_recall']:.4f}** ({s['oov_entity_recall']['without_oov_count']} thực thể)",
            "",
            "### Phân loại lỗi thực thể",
        ])
        for k, v in sorted(s["error_categories"].items(), key=lambda x: -x[1]):
            lines.append(f"- `{k}`: **{v}**")
        if s["type_confusions"]:
            lines.append("")
            lines.append("### Nhầm lẫn loại thực thể (đúng biên, sai nhãn)")
            for k, v in s["type_confusions"].items():
                lines.append(f"- `{k}`: {v}")

        labels = list(s["token_confusion_matrix"].keys())
        lines.extend([
            "",
            "### Ma trận nhầm lẫn mức token (hàng: gold, cột: pred)",
            "",
            "| Gold \\ Pred | " + " | ".join(labels) + " |",
            "|---|" + "|".join(["---:"] * len(labels)) + "|",
        ])
        for g in labels:
            row = " | ".join(str(s["token_confusion_matrix"][g][p]) for p in labels)
            lines.append(f"| `{g}` | {row} |")

        if split_name == "test":
            lines.extend(["", "### Ví dụ lỗi tiêu biểu trên tập `test`"])
            for cat in ("type_confusion", "boundary_error", "missed_fn", "spurious_fp"):
                exs = s["examples"].get(cat, [])[:5]
                if not exs:
                    continue
                lines.append(f"\n**`{cat}`**")
                for ex in exs:
                    lines.append(f"- `{json.dumps(ex, ensure_ascii=False)}`")
        lines.append("")
    return "\n".join(lines) + "\n"


def run_error_analysis(data, model_path, vocab_path, label_path, emb_path, splits_path, md_out, json_out, device):
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    id_to_token = {i: t for t, i in vocab.items()}
    label_to_id = json.loads(label_path.read_text(encoding="utf-8"))
    id_to_label = {i: l for l, i in label_to_id.items()}
    emb = load_embedding_matrix(emb_path)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    hidden_size = state_dict["encoder.classifier.weight"].shape[1] // 2

    model = BiLSTMCRF(
        embedding_matrix=emb,
        label_to_id=label_to_id,
        hidden_size=hidden_size,
        padding_idx=vocab["<PAD>"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(state_dict)

    split_stats = compute_split_label_stats(data, id_to_label, splits_path)
    report = {
        "split_label_stats": split_stats,
        "train": analyze_split(model, load_split(data, "train"), id_to_label, id_to_token, vocab["<UNK>"], device, "train"),
        "valid": analyze_split(model, load_split(data, "valid"), id_to_label, id_to_token, vocab["<UNK>"], device, "valid"),
        "test": analyze_split(model, load_split(data, "test"), id_to_label, id_to_token, vocab["<UNK>"], device, "test"),
    }
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(render_markdown(report, split_stats=split_stats), encoding="utf-8")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {md_out} and {json_out}")
    else:
        print(f"Wrote {md_out}")
    for split_name in ("train", "valid", "test"):
        m = report[split_name]["metrics"]["ALL"]
        oov = report[split_name]["oov_entity_recall"]
        print(
            f"  {split_name}: F1={m['f1']:.4f} | "
            f"recall(OOV)={oov['with_oov_recall']:.4f} ({oov['with_oov_count']}) vs "
            f"recall(in-vocab)={oov['without_oov_recall']:.4f} ({oov['without_oov_count']})"
        )


# ---------------------------------------------------------------------------
# Part 2: Baseline comparison — BiLSTM (Softmax, no CRF) vs BiLSTM-CRF
# ---------------------------------------------------------------------------

def eval_bilstm_only(model, loader, id_to_label, device):
    model.eval()
    gold_all, pred_all = [], []
    invalid_bio_transitions = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["mask"].to(device)
            emissions = model(input_ids, mask=mask)
            pred_ids = emissions.argmax(dim=-1).cpu()
            for i in range(input_ids.shape[0]):
                n = int(mask[i].sum())
                gold = [id_to_label[int(x)] for x in batch["labels"][i, :n]]
                pred = [id_to_label[int(x)] for x in pred_ids[i, :n]]
                if pred and pred[0].startswith("I-"):
                    invalid_bio_transitions += 1
                for a, b in zip(pred, pred[1:]):
                    if b.startswith("I-") and a not in (f"B-{b[2:]}", f"I-{b[2:]}"):
                        invalid_bio_transitions += 1
                gold_all.append(gold)
                pred_all.append(pred)

    gold_sets = [extract_entities(g) for g in gold_all]
    pred_sets = [extract_entities(p) for p in pred_all]
    stats = {}
    t_tp = t_fp = t_fn = 0
    for et in ("PER", "ORG", "LOC"):
        tp = fp = fn = 0
        for gs, ps in zip(gold_sets, pred_sets):
            g = {e for e in gs if e[0] == et}
            p = {e for e in ps if e[0] == et}
            tp += len(g & p)
            fp += len(p - g)
            fn += len(g - p)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        stats[et] = {"precision": pr, "recall": rc, "f1": f1, "support": tp + fn}
        t_tp += tp
        t_fp += fp
        t_fn += fn
    pr = t_tp / (t_tp + t_fp) if t_tp + t_fp else 0.0
    rc = t_tp / (t_tp + t_fn) if t_tp + t_fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    stats["ALL"] = {"precision": pr, "recall": rc, "f1": f1, "support": t_tp + t_fn}
    return stats, invalid_bio_transitions


def run_baseline_comparison(data, label_path, emb_path, train_results_path, out_path, device):
    seed, epochs, patience, batch_size, lr, hidden_size, dropout = 42, 30, 5, 32, 0.001, 128, 0.5
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    label_to_id = json.loads(label_path.read_text(encoding="utf-8"))
    id_to_label = {i: l for l, i in label_to_id.items()}
    emb = load_embedding_matrix(emb_path)

    train_loader = load_split(data, "train", batch_size=batch_size, shuffle=True)
    valid_loader = load_split(data, "valid", batch_size=batch_size)
    test_loader = load_split(data, "test", batch_size=batch_size)

    model = BiLSTMTagger(
        embedding_matrix=emb,
        hidden_size=hidden_size,
        num_labels=len(label_to_id),
        padding_idx=0,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    best_val_f1, best_epoch, wait, best_state = -1.0, -1, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            mask = batch["mask"].to(device)
            targets = labels.masked_fill(~mask, -100)
            optimizer.zero_grad()
            emissions = model(input_ids, mask=mask)
            loss = criterion(emissions.view(-1, len(label_to_id)), targets.view(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        val_stats, _ = eval_bilstm_only(model, valid_loader, id_to_label, device)
        val_f1 = val_stats["ALL"]["f1"]
        if val_f1 > best_val_f1:
            best_val_f1, best_epoch, wait = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_stats, test_invalid = eval_bilstm_only(model, test_loader, id_to_label, device)
    crf_results = json.loads(train_results_path.read_text(encoding="utf-8"))

    out = {
        "config": {"seed": seed, "lr": lr, "hidden_size": hidden_size, "dropout": dropout,
                   "batch_size": batch_size, "epochs": epochs, "patience": patience, "device": device},
        "bilstm_softmax": {
            "best_epoch": best_epoch,
            "best_valid_f1": best_val_f1,
            "test": test_stats,
            "invalid_bio_transitions_on_test": test_invalid,
        },
        "bilstm_crf": {
            "best_epoch": crf_results["best_epoch"],
            "best_valid_f1": crf_results["best_valid_f1"],
            "test": crf_results["test"],
            "invalid_bio_transitions_on_test": 0,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"BiLSTM (no CRF): best_epoch={best_epoch}, Valid F1={best_val_f1:.4f}, Test F1={test_stats['ALL']['f1']:.4f}, invalid_BIO={test_invalid}")
    print(f"BiLSTM-CRF     : best_epoch={crf_results['best_epoch']}, Valid F1={crf_results['best_valid_f1']:.4f}, Test F1={crf_results['test']['ALL']['f1']:.4f}, invalid_BIO=0")
    print(f"Saved {out_path}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/ner_sequences.npz"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits/document_splits.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/best_model.pt"))
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--label-mapping", type=Path, default=Path("models/label_mapping.json"))
    parser.add_argument("--embedding", type=Path, default=Path("models/embedding_matrix.npy"))
    parser.add_argument("--train-results", type=Path, default=Path("results/train_results.json"))
    parser.add_argument("--md-out", type=Path, default=Path("results/error_analysis.md"))
    parser.add_argument("--json-out", type=Path, default=None,
                        help="Optional path to also write raw JSON error analysis.")
    parser.add_argument("--baseline-out", type=Path, default=Path("results/baseline_comparison.json"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stats-only", action="store_true",
                      help="Print per-split entity & BIO label statistics without loading the model.")
    mode.add_argument("--error-only", action="store_true")
    mode.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()

    data = np.load(resolve(args.data))

    if args.stats_only:
        label_to_id = json.loads(resolve(args.label_mapping).read_text(encoding="utf-8"))
        id_to_label = {i: l for l, i in label_to_id.items()}
        split_stats = compute_split_label_stats(data, id_to_label, resolve(args.splits))
        print("\n".join(render_split_stats_markdown(split_stats)))
        if args.json_out is not None:
            json_path = resolve(args.json_out)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json.dumps(split_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote {json_path}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not args.baseline_only:
        run_error_analysis(
            data,
            resolve(args.model),
            resolve(args.vocab),
            resolve(args.label_mapping),
            resolve(args.embedding),
            resolve(args.splits),
            resolve(args.md_out),
            resolve(args.json_out) if args.json_out else None,
            device,
        )
    if not args.error_only:
        run_baseline_comparison(
            data,
            resolve(args.label_mapping),
            resolve(args.embedding),
            resolve(args.train_results),
            resolve(args.baseline_out),
            device,
        )


if __name__ == "__main__":
    main()
