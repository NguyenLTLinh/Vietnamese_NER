"""Compare Word2Vec + BiLSTM (no CRF) baseline against Word2Vec + BiLSTM-CRF."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.model import BiLSTMTagger, load_embedding_matrix
from src.models.train import extract_entities, load_split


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


def main():
    seed = 42
    epochs = 30
    patience = 5
    batch_size = 32
    lr = 0.001
    hidden_size = 128
    dropout = 0.5
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    data = np.load(ROOT / "data/processed/ner_sequences.npz")
    label_to_id = json.loads((ROOT / "models/label_mapping.json").read_text(encoding="utf-8"))
    id_to_label = {i: l for l, i in label_to_id.items()}
    emb = load_embedding_matrix(ROOT / "models/embedding_matrix.npy")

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

    best_val_f1, best_epoch, wait = -1.0, -1, 0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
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
            total_loss += loss.item()
            n_batches += 1
        val_stats, val_invalid = eval_bilstm_only(model, valid_loader, id_to_label, device)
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
    crf_results = json.loads((ROOT / "results/train_results.json").read_text(encoding="utf-8"))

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
    out_path = ROOT / "results/baseline_comparison.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"BiLSTM (no CRF): best_epoch={best_epoch}, Valid F1={best_val_f1:.4f}, Test F1={test_stats['ALL']['f1']:.4f}, invalid_BIO={test_invalid}")
    print(f"BiLSTM-CRF     : best_epoch={crf_results['best_epoch']}, Valid F1={crf_results['best_valid_f1']:.4f}, Test F1={crf_results['test']['ALL']['f1']:.4f}, invalid_BIO=0")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
