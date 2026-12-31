"""Inference CLI and helpers for the trained Vietnamese Word2Vec + BiLSTM-CRF NER model."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.model import BiLSTMCRF, load_embedding_matrix
from src.preprocessing.tokenize_sentences import tokenize_text


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def extract_entity_spans(tokens: List[str], labels: List[str]) -> List[Dict]:
    """Convert BIO labels to structured entity spans with token indices."""
    entities: List[Dict] = []
    start: Optional[int] = None
    ent_type: Optional[str] = None

    for idx, label in enumerate(labels + ["O"]):
        if label.startswith("B-"):
            if start is not None and ent_type is not None:
                entities.append({
                    "text": " ".join(tokens[start:idx]),
                    "type": ent_type,
                    "start": start,
                    "end": idx - 1,
                })
            start = idx
            ent_type = label[2:]
        elif label.startswith("I-") and start is not None and label[2:] == ent_type:
            continue
        else:
            if start is not None and ent_type is not None:
                entities.append({
                    "text": " ".join(tokens[start:idx]),
                    "type": ent_type,
                    "start": start,
                    "end": idx - 1,
                })
                start = None
                ent_type = None
            if label.startswith("I-"):
                start = idx
                ent_type = label[2:]
    return entities


def load_predictor(
    model_path: Path = Path("models/best_model.pt"),
    vocab_path: Path = Path("models/vocab.json"),
    label_mapping_path: Path = Path("models/label_mapping.json"),
    embedding_path: Path = Path("models/embedding_matrix.npy"),
    device: Optional[str] = None,
) -> Tuple[BiLSTMCRF, Dict[str, int], str]:
    """Load trained BiLSTM-CRF artifacts and infer hidden_size from checkpoint."""
    model_file = resolve_path(model_path)
    vocab_file = resolve_path(vocab_path)
    label_file = resolve_path(label_mapping_path)
    emb_file = resolve_path(embedding_path)

    for path in (model_file, vocab_file, label_file, emb_file):
        if not path.is_file():
            raise FileNotFoundError(f"Cannot find required artifact: {path}")

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vocab = json.loads(vocab_file.read_text(encoding="utf-8"))
    label_to_id = json.loads(label_file.read_text(encoding="utf-8"))
    embedding_matrix = load_embedding_matrix(emb_file)
    state_dict = torch.load(model_file, map_location=target_device, weights_only=True)

    classifier_in = state_dict["encoder.classifier.weight"].shape[1]
    hidden_size = classifier_in // 2
    num_layers = 1 + max(
        (int(k.split("_l")[1].split("_")[0]) for k in state_dict if k.startswith("encoder.bilstm.weight_ih_l")),
        default=0,
    )

    model = BiLSTMCRF(
        embedding_matrix=embedding_matrix,
        label_to_id=label_to_id,
        hidden_size=hidden_size,
        padding_idx=vocab["<PAD>"],
        num_layers=num_layers,
        dropout=0.0,
    ).to(target_device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, vocab, target_device


def predict_text(
    text: str,
    model: BiLSTMCRF,
    vocab: Dict[str, int],
    device: str,
) -> Dict:
    """Run NER prediction on a raw Vietnamese string."""
    tokens = tokenize_text(text)
    if not tokens:
        return {"text": text, "tokens": [], "labels": [], "oov_tokens": [], "entities": []}

    unk_id = vocab["<UNK>"]
    token_ids = [vocab.get(token, unk_id) for token in tokens]
    oov_tokens = [token for token, tid in zip(tokens, token_ids) if tid == unk_id]

    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(input_ids, dtype=torch.bool, device=device)
    labels = model.predict_labels(input_ids, mask=mask)[0]
    entities = extract_entity_spans(tokens, labels)
    return {
        "text": text,
        "tokens": tokens,
        "labels": labels,
        "oov_tokens": oov_tokens,
        "entities": entities,
    }


def format_result(result: Dict) -> str:
    lines = [
        f"Câu: {result['text']}",
        "Thực thể nhận diện:",
    ]
    if not result["entities"]:
        lines.append("  (không tìm thấy thực thể PER/ORG/LOC)")
    else:
        for ent in result["entities"]:
            lines.append(f"  - [{ent['type']}] {ent['text']} (token {ent['start']}..{ent['end']})")
    if result["oov_tokens"]:
        lines.append(f"Từ ngoài vocabulary (<UNK>): {', '.join(result['oov_tokens'])}")
    lines.append("Nhãn BIO từng token:")
    lines.append("  " + " ".join(f"{t}/{l}" for t, l in zip(result["tokens"], result["labels"])))
    return "\n".join(lines)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Single Vietnamese sentence to tag.")
    group.add_argument("--input", type=Path, help="UTF-8 text file (one sentence per line).")
    parser.add_argument("--model", type=Path, default=Path("models/best_model.pt"))
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--label-mapping", type=Path, default=Path("models/label_mapping.json"))
    parser.add_argument("--embedding", type=Path, default=Path("models/embedding_matrix.npy"))
    parser.add_argument("--device", type=str, default=None, help="Force cpu or cuda.")
    parser.add_argument("--json", action="store_true", help="Print output as JSON.")
    args = parser.parse_args()

    model, vocab, device = load_predictor(
        model_path=args.model,
        vocab_path=args.vocab,
        label_mapping_path=args.label_mapping,
        embedding_path=args.embedding,
        device=args.device,
    )

    if args.text is not None:
        texts = [args.text]
    else:
        input_file = resolve_path(args.input)
        texts = [line.strip() for line in input_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    results = [predict_text(t, model, vocab, device) for t in texts]
    if args.json:
        output = results[0] if args.text is not None else results
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print("\n\n".join(format_result(r) for r in results))


if __name__ == "__main__":
    main()
