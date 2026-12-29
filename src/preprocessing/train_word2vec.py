"""Train and save a Word2Vec model from the prepared training corpus."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def display_path(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_corpus(path):
    sentences = []
    with path.open(encoding="utf-8") as corpus_file:
        for line_number, line in enumerate(corpus_file, start=1):
            tokens = line.strip().split()
            if not tokens:
                raise ValueError(f"Corpus contains an empty sentence on line {line_number}.")
            sentences.append(tokens)
    if not sentences:
        raise ValueError(f"Corpus is empty: {path}")
    return sentences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus_w2v.txt"))
    parser.add_argument("--model", type=Path, default=Path("models/word2vec.model"))
    parser.add_argument("--vectors", type=Path, default=Path("models/word2vec.kv"))
    parser.add_argument("--config", type=Path, default=Path("results/word2vec_config.json"))
    parser.add_argument("--vector-size", type=int, default=100)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--sg", type=int, choices=(0, 1), default=1,
                        help="0 selects CBOW and 1 selects Skip-gram.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.vector_size <= 0 or args.window <= 0 or args.min_count <= 0 or args.epochs <= 0:
        parser.error("vector-size, window, min-count, and epochs must all be positive.")

    corpus_path = args.corpus if args.corpus.is_absolute() else ROOT / args.corpus
    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    vectors_path = args.vectors if args.vectors.is_absolute() else ROOT / args.vectors
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    if not corpus_path.is_file():
        parser.error(f"Cannot find corpus: {corpus_path}")

    try:
        import gensim
        import numpy as np
        from gensim.models import KeyedVectors, Word2Vec
    except ImportError as exc:
        raise RuntimeError(
            "Gensim is required. Install it in the active environment with `uv pip install gensim`."
        ) from exc

    sentences = read_corpus(corpus_path)
    token_count = sum(len(sentence) for sentence in sentences)
    model = Word2Vec(
        sentences=sentences,
        vector_size=args.vector_size,
        window=args.window,
        min_count=args.min_count,
        sg=args.sg,
        epochs=args.epochs,
        seed=args.seed,
        workers=1,
    )
    if not model.wv.key_to_index:
        raise ValueError("Training produced an empty vocabulary. Lower min_count or check the corpus.")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    vectors_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    model.wv.save(str(vectors_path))

    loaded_model = Word2Vec.load(str(model_path))
    loaded_vectors = KeyedVectors.load(str(vectors_path), mmap="r")
    check_word = next(iter(model.wv.key_to_index))
    reload_check_passed = (
        np.array_equal(loaded_model.wv[check_word], model.wv[check_word])
        and np.array_equal(loaded_vectors[check_word], model.wv[check_word])
    )
    if not reload_check_passed:
        raise RuntimeError("Saved Word2Vec files failed the reload and vector lookup check.")

    config = {
        "corpus_file": display_path(corpus_path),
        "model_file": display_path(model_path),
        "vectors_file": display_path(vectors_path),
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "training": {
            "vector_size": args.vector_size,
            "window": args.window,
            "min_count": args.min_count,
            "sg": args.sg,
            "sg_name": "skip-gram" if args.sg == 1 else "CBOW",
            "epochs": args.epochs,
            "seed": args.seed,
            "workers": 1,
        },
        "sentences": len(sentences),
        "tokens": token_count,
        "vocabulary_size": len(model.wv),
        "embedding_dimensions": model.wv.vector_size,
        "gensim_version": gensim.__version__,
        "python_version": sys.version.split()[0],
        "reload_check": {
            "word": check_word,
            "vector_retrieved": reload_check_passed,
        },
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
