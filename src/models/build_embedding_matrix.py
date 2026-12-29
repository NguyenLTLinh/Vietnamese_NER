"""Align Word2Vec vectors to models/vocab.json and save a NumPy matrix."""

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def resolve(path):
    return path if path.is_absolute() else ROOT / path


def display_path(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--vectors", type=Path, default=Path("models/word2vec.kv"))
    parser.add_argument("--output", type=Path, default=Path("models/embedding_matrix.npy"))
    args = parser.parse_args()
    vocab_path, vectors_path, output_path = map(resolve, (args.vocab, args.vectors, args.output))

    try:
        import numpy as np
        from gensim.models import KeyedVectors
    except ImportError as exc:
        raise RuntimeError("NumPy and Gensim are required. Activate the project .venv first.") from exc

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    if not isinstance(vocab, dict) or vocab.get("<PAD>") != 0 or vocab.get("<UNK>") != 1:
        raise ValueError("Vocabulary must map <PAD> to 0 and <UNK> to 1.")
    ids = list(vocab.values())
    if not all(isinstance(index, int) for index in ids) or sorted(ids) != list(range(len(vocab))):
        raise ValueError("Vocabulary IDs must be unique, contiguous integers starting at zero.")

    vectors = KeyedVectors.load(str(vectors_path), mmap="r")
    matrix = np.zeros((len(vocab), vectors.vector_size), dtype=np.float32)
    for token, index in vocab.items():
        if token in ("<PAD>", "<UNK>"):
            continue
        if token not in vectors.key_to_index:
            raise ValueError(f"Vocabulary token {token!r} has no matching Word2Vec vector.")
        matrix[index] = vectors[token]
    # Keep padding exactly zero. Use the pretrained mean as a stable initial
    # vector for tokens that Word2Vec did not retain because of min_count.
    matrix[vocab["<UNK>"]] = vectors.vectors.mean(axis=0, dtype=np.float64).astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, matrix, allow_pickle=False)
    print(json.dumps({
        "matrix_file": display_path(output_path),
        "shape": list(matrix.shape),
        "dtype": str(matrix.dtype),
        "pad_vector_is_zero": bool(np.all(matrix[vocab["<PAD>"]] == 0)),
        "unk_initialized_from": "mean Word2Vec vector",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
