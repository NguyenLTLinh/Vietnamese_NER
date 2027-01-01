import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))

from model import BiLSTMCRF, load_embedding_matrix


EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HIDDEN_SIZE = 128
DROPOUT = 0.5
PATIENCE = 5
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



class NERDataset(Dataset):

    def __init__(self, input_ids, label_ids, mask):
        self.input_ids = input_ids
        self.label_ids = label_ids
        self.mask = mask

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "labels": torch.tensor(self.label_ids[idx], dtype=torch.long),
            "mask": torch.tensor(self.mask[idx], dtype=torch.bool),
        }


def load_split(data, name, batch_size=BATCH_SIZE, shuffle=False):
    dataset = NERDataset(
        data[name + "_input_ids"],
        data[name + "_label_ids"],
        data[name + "_mask"],
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def extract_entities(labels):
    entities, start, ent_type = [], None, None
    for i, label in enumerate(labels + ["O"]):
        if label.startswith("B-"):
            if start is not None:
                entities.append((ent_type, start, i - 1))
            start, ent_type = i, label[2:]
        elif label.startswith("I-") and start is not None and label[2:] == ent_type:
            continue
        else:
            if start is not None:
                entities.append((ent_type, start, i - 1))
                start, ent_type = None, None
            if label.startswith("I-"):
                start, ent_type = i, label[2:]
    return set(entities)


def evaluate(model, loader, id_to_label):
    model.eval()
    gold_all, pred_all = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            pred_labels = model.predict_labels(input_ids, mask=mask)
            for i, pred in enumerate(pred_labels):
                n = int(mask[i].sum())
                gold = [id_to_label[int(x)] for x in batch["labels"][i, :n]]
                gold_all.append(gold)
                pred_all.append(pred)

    gold_entity_sets = [extract_entities(gold) for gold in gold_all]
    pred_entity_sets = [extract_entities(pred) for pred in pred_all]

    stats = {}
    total_tp = total_fp = total_fn = 0
    for ent_type in ["PER", "ORG", "LOC"]:
        tp = fp = fn = 0
        for gold_entities, pred_entities in zip(gold_entity_sets, pred_entity_sets):
            gold_set = {e for e in gold_entities if e[0] == ent_type}
            pred_set = {e for e in pred_entities if e[0] == ent_type}
            tp += len(gold_set & pred_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        stats[ent_type] = {"precision": precision, "recall": recall,
                           "f1": f1, "support": tp + fn}
        total_tp += tp
        total_fp += fp
        total_fn += fn

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    stats["ALL"] = {"precision": precision, "recall": recall,
                    "f1": f1, "support": total_tp + total_fn}
    return stats


def print_stats(title, stats):
    print(title)
    print(f"{'Loai':<6} {'Precision':>10} {'Recall':>8} {'F1':>8} {'So thuc the':>12}")
    for ent_type in ["PER", "ORG", "LOC", "ALL"]:
        s = stats[ent_type]
        print(f"{ent_type:<6} {s['precision']:>10.4f} {s['recall']:>8.4f} "
              f"{s['f1']:>8.4f} {s['support']:>12}")


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate BiLSTM-CRF for Vietnamese NER.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-model", type=Path, default=ROOT / "models" / "best_model.pt")
    parser.add_argument("--output-results", type=Path, default=ROOT / "results" / "train_results.json")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only evaluate the saved checkpoint without retraining.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print("Thiet bi train:", DEVICE)


    data = np.load(ROOT / "data" / "processed" / "ner_sequences.npz")
    with open(ROOT / "models" / "label_mapping.json", encoding="utf-8") as f:
        label_to_id = json.load(f)
    id_to_label = {i: label for label, i in label_to_id.items()}

    train_loader = load_split(data, "train", batch_size=args.batch_size, shuffle=True)
    train_eval_loader = load_split(data, "train", batch_size=args.batch_size, shuffle=False)
    valid_loader = load_split(data, "valid", batch_size=args.batch_size)
    test_loader = load_split(data, "test", batch_size=args.batch_size)
    for name in ("train", "valid", "test"):
        print(f"{name}: {data[name + '_input_ids'].shape[0]} cau, "
              f"do dai padding {data[name + '_input_ids'].shape[1]}")

    embedding_matrix = load_embedding_matrix(ROOT / "models" / "embedding_matrix.npy")
    model = BiLSTMCRF(
        embedding_matrix=embedding_matrix,
        label_to_id=label_to_id,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
    ).to(DEVICE)

    best_path = args.output_model if args.output_model.is_absolute() else ROOT / args.output_model
    results_path = args.output_results if args.output_results.is_absolute() else ROOT / args.output_results

    if args.eval_only:
        if not best_path.is_file():
            raise FileNotFoundError(f"Khong tim thay checkpoint: {best_path}")
        model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
        train_stats = evaluate(model, train_eval_loader, id_to_label)
        valid_stats = evaluate(model, valid_loader, id_to_label)
        test_stats = evaluate(model, test_loader, id_to_label)
        print_stats("Ket qua tren tap Train:", train_stats)
        print_stats("Ket qua tren tap Valid:", valid_stats)
        print_stats("Ket qua tren tap Test:", test_stats)
        return

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_f1, best_epoch, wait = -1.0, -1, 0
    history = []
    best_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            optimizer.zero_grad()
            loss = model(input_ids, mask=mask, tags=labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        val_stats = evaluate(model, valid_loader, id_to_label)
        val_f1 = val_stats["ALL"]["f1"]
        avg_loss = total_loss / max(n_batches, 1)
        history.append({"epoch": epoch, "loss": avg_loss, "valid_f1": val_f1})
        print(f"Epoch {epoch:2d} | loss {avg_loss:.4f} | "
              f"Valid P {val_stats['ALL']['precision']:.4f} "
              f"R {val_stats['ALL']['recall']:.4f} F1 {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1, best_epoch, wait = val_f1, epoch, 0
            torch.save(model.state_dict(), best_path)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Dung som o epoch {epoch}, tot nhat la epoch {best_epoch}.")
                break

    print(f"Mo hinh tot nhat: epoch {best_epoch}, Valid F1 = {best_val_f1:.4f}")


    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
    train_stats = evaluate(model, train_eval_loader, id_to_label)
    valid_stats = evaluate(model, valid_loader, id_to_label)
    test_stats = evaluate(model, test_loader, id_to_label)
    print_stats("Ket qua tren tap Train:", train_stats)
    print_stats("Ket qua tren tap Valid:", valid_stats)
    print_stats("Ket qua tren tap Test:", test_stats)

    config = {
        "lr": args.lr,
        "hidden_size": args.hidden_size,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "device": DEVICE,
    }
    results = {
        "config": config,
        "best_epoch": best_epoch,
        "best_valid_f1": best_val_f1,
        "history": history,
        "train": train_stats,
        "valid": valid_stats,
        "test": test_stats,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Da luu {best_path} va {results_path}")


if __name__ == "__main__":
    main()
