"""Detailed error analysis and BIO confusion matrix for BiLSTM-CRF on valid/test splits."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.model import BiLSTMCRF, load_embedding_matrix
from src.models.train import extract_entities, load_split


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


def render_markdown(report):
    lines = ["# Báo cáo phân tích lỗi mô hình BiLSTM-CRF", ""]
    for split_name in ("valid", "test"):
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

        # Token confusion matrix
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/ner_sequences.npz")
    parser.add_argument("--model", type=Path, default=ROOT / "models/best_model.pt")
    parser.add_argument("--vocab", type=Path, default=ROOT / "models/vocab.json")
    parser.add_argument("--label-mapping", type=Path, default=ROOT / "models/label_mapping.json")
    parser.add_argument("--embedding", type=Path, default=ROOT / "models/embedding_matrix.npy")
    parser.add_argument("--json-out", type=Path, default=None,
                        help="Optional path to also write raw JSON error analysis.")
    parser.add_argument("--md-out", type=Path, default=ROOT / "results/error_analysis.md")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    id_to_token = {i: t for t, i in vocab.items()}
    label_to_id = json.loads(args.label_mapping.read_text(encoding="utf-8"))
    id_to_label = {i: l for l, i in label_to_id.items()}
    emb = load_embedding_matrix(args.embedding)
    state_dict = torch.load(args.model, map_location=device, weights_only=True)
    hidden_size = state_dict["encoder.classifier.weight"].shape[1] // 2

    model = BiLSTMCRF(
        embedding_matrix=emb,
        label_to_id=label_to_id,
        hidden_size=hidden_size,
        padding_idx=vocab["<PAD>"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(state_dict)

    data = np.load(args.data)
    report = {
        "valid": analyze_split(model, load_split(data, "valid"), id_to_label, id_to_token, vocab["<UNK>"], device, "valid"),
        "test": analyze_split(model, load_split(data, "test"), id_to_label, id_to_token, vocab["<UNK>"], device, "test"),
    }
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(render_markdown(report), encoding="utf-8")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.md_out} and {args.json_out}")
    else:
        print(f"Wrote {args.md_out}")
    for split_name in ("valid", "test"):
        m = report[split_name]["metrics"]["ALL"]
        oov = report[split_name]["oov_entity_recall"]
        print(f"  {split_name}: F1={m['f1']:.4f} | recall(OOV)={oov['with_oov_recall']:.4f} ({oov['with_oov_count']}) vs recall(in-vocab)={oov['without_oov_recall']:.4f} ({oov['without_oov_count']})")


if __name__ == "__main__":
    main()
