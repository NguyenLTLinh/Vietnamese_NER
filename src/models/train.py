import json
import os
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
DROPOUT = 0.3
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


def load_split(data, name, shuffle=False):
    dataset = NERDataset(
        data[name + "_input_ids"],
        data[name + "_label_ids"],
        data[name + "_mask"],
    )
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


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

    stats = {}
    total_tp = total_fp = total_fn = 0
    for ent_type in ["PER", "ORG", "LOC"]:
        tp = fp = fn = 0
        for gold, pred in zip(gold_all, pred_all):
            gold_set = {e for e in extract_entities(gold) if e[0] == ent_type}
            pred_set = {e for e in extract_entities(pred) if e[0] == ent_type}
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
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print("Thiet bi train:", DEVICE)


    data = np.load(ROOT / "data" / "processed" / "ner_sequences.npz")
    with open(ROOT / "models" / "label_mapping.json", encoding="utf-8") as f:
        label_to_id = json.load(f)
    id_to_label = {i: label for label, i in label_to_id.items()}

    train_loader = load_split(data, "train", shuffle=True)
    valid_loader = load_split(data, "valid")
    test_loader = load_split(data, "test")
    for name in ("train", "valid", "test"):
        print(f"{name}: {data[name + '_input_ids'].shape[0]} cau, "
              f"do dai padding {data[name + '_input_ids'].shape[1]}")

    embedding_matrix = load_embedding_matrix(ROOT / "models" / "embedding_matrix.npy")
    model = BiLSTMCRF(
        embedding_matrix=embedding_matrix,
        label_to_id=label_to_id,
        hidden_dim=HIDDEN_SIZE,
        dropout=DROPOUT,
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


    best_val_f1, best_epoch, wait = -1.0, -1, 0
    history = []
    best_path = ROOT / "models" / "best_model.pt"
    for epoch in range(1, EPOCHS + 1):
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
            if wait >= PATIENCE:
                print(f"Dung som o epoch {epoch}, tot nhat la epoch {best_epoch}.")
                break

    print(f"Mo hinh tot nhat: epoch {best_epoch}, Valid F1 = {best_val_f1:.4f}")


    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    test_stats = evaluate(model, test_loader, id_to_label)
    print_stats("Ket qua tren tap Test:", test_stats)

    results = {"best_epoch": best_epoch, "best_valid_f1": best_val_f1,
               "history": history, "test": test_stats}
    os.makedirs(ROOT / "results", exist_ok=True)
    with open(ROOT / "results" / "train_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("Da luu models/best_model.pt va results/train_results.json")


if __name__ == "__main__":
    main()
