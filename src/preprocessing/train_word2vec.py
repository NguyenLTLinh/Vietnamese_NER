"""Train and qualitatively evaluate Word2Vec embeddings on the training corpus.

Run:
    python src/preprocessing/train_word2vec.py              # train + write evaluation report
    python src/preprocessing/train_word2vec.py --eval-only  # evaluate existing model only
    python src/preprocessing/train_word2vec.py --train-only # train without writing report
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional


ROOT = Path(__file__).resolve().parents[2]


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_corpus(path: Path) -> List[List[str]]:
    sentences: List[List[str]] = []
    with path.open(encoding="utf-8") as corpus_file:
        for line_number, line in enumerate(corpus_file, start=1):
            tokens = line.strip().split()
            if not tokens:
                raise ValueError(f"Corpus contains an empty sentence on line {line_number}.")
            sentences.append(tokens)
    if not sentences:
        raise ValueError(f"Corpus is empty: {path}")
    return sentences


def train_word2vec(
    corpus_path: Path,
    model_path: Path,
    vectors_path: Path,
    config_path: Optional[Path] = None,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    sg: int = 1,
    epochs: int = 20,
    seed: int = 42,
) -> dict:
    if vector_size <= 0 or window <= 0 or min_count <= 0 or epochs <= 0:
        raise ValueError("vector-size, window, min-count, and epochs must all be positive.")
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Cannot find corpus: {corpus_path}")

    try:
        import gensim
        import numpy as np
        from gensim.models import KeyedVectors, Word2Vec
    except ImportError as exc:
        raise RuntimeError("Gensim and NumPy are required. Install them with `pip install -r requirements.txt`.") from exc

    sentences = read_corpus(corpus_path)
    token_count = sum(len(sentence) for sentence in sentences)
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        epochs=epochs,
        seed=seed,
        workers=1,
    )
    if not model.wv.key_to_index:
        raise ValueError("Training produced an empty vocabulary. Lower min_count or check the corpus.")

    for path in (model_path, vectors_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    model.wv.save(str(vectors_path))

    loaded_model = Word2Vec.load(str(model_path))
    loaded_vectors = KeyedVectors.load(str(vectors_path), mmap="r")
    check_word = next(iter(model.wv.key_to_index))
    reload_ok = (
        np.array_equal(loaded_model.wv[check_word], model.wv[check_word])
        and np.array_equal(loaded_vectors[check_word], model.wv[check_word])
    )
    if not reload_ok:
        raise RuntimeError("Saved Word2Vec files failed the reload and vector lookup check.")

    config = {
        "corpus_file": display_path(corpus_path),
        "model_file": display_path(model_path),
        "vectors_file": display_path(vectors_path),
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "training": {
            "vector_size": vector_size,
            "window": window,
            "min_count": min_count,
            "sg": sg,
            "sg_name": "skip-gram" if sg == 1 else "CBOW",
            "epochs": epochs,
            "seed": seed,
            "workers": 1,
        },
        "sentences": len(sentences),
        "tokens": token_count,
        "vocabulary_size": len(model.wv),
        "embedding_dimensions": model.wv.vector_size,
        "gensim_version": gensim.__version__,
        "python_version": sys.version.split()[0],
        "reload_check": {"word": check_word, "vector_retrieved": reload_ok},
    }
    if config_path is not None:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return config


def evaluate_word2vec(
    corpus_path: Path,
    model_path: Path,
    vectors_path: Path,
    report_path: Path,
    config_path: Optional[Path] = None,
    neighbors: int = 5,
    check_words_path: Optional[Path] = None,
) -> str:
    if neighbors <= 0:
        raise ValueError("--neighbors must be positive.")
    for path in (corpus_path, model_path, vectors_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file was not found: {path}")

    import numpy as np
    from gensim.models import KeyedVectors, Word2Vec

    sentences = read_corpus(corpus_path)
    token_counts = Counter(token for sentence in sentences for token in sentence)
    model = Word2Vec.load(str(model_path))
    vectors = KeyedVectors.load(str(vectors_path), mmap="r")
    if config_path is not None and config_path.is_file():
        training_info = json.loads(config_path.read_text(encoding="utf-8")).get("training", {})
    else:
        training_info = {
            "vector_size": model.wv.vector_size,
            "window": model.window,
            "min_count": model.min_count,
            "sg": model.sg,
            "sg_name": "skip-gram" if model.sg == 1 else "CBOW",
            "epochs": model.epochs,
            "seed": model.seed,
            "workers": model.workers,
        }

    vocab = model.wv.key_to_index
    if set(vocab) != set(vectors.key_to_index) or model.wv.vector_size != vectors.vector_size:
        raise ValueError("The full model and standalone vectors disagree on vocabulary or dimensions.")
    probe = next(iter(vocab))
    if not np.array_equal(model.wv[probe], vectors[probe]):
        raise ValueError("Reloaded vector files do not agree for the probe token.")

    dropped_types = [t for t, c in token_counts.items() if c < model.min_count]
    dropped_tokens = sum(token_counts[t] for t in dropped_types)

    rare_words = [
        w for w, c in sorted(token_counts.items(), key=lambda x: (x[1], x[0]))
        if c == model.min_count and w in vocab and w[0].isalnum() and w[-1].isalnum() and any(ch.isalpha() for ch in w)
    ][:3]
    groups = [
        ("Từ xuất hiện nhiều", ["điện", "tỉnh", "người", "đồng", "cho"]),
        ("Từ hiếm nhưng có trong vocabulary", rare_words),
        ("Thành phần tên người", ["Nguyễn", "Trần", "Văn", "Thị", "Ngọc", "Hoàng", "Minh"]),
        ("Tổ chức và cơ quan", ["EVNSPC", "UBND", "VnExpress", "APEC"]),
        ("Thành phần địa danh", ["TP.HCM", "Việt", "Nam", "Hà", "Nội", "Phú", "Quốc", "An", "Giang"]),
    ]

    lines = [
        "BÁO CÁO KIỂM TRA WORD2VEC",
        "=" * 30,
        f"Corpus: {display_path(corpus_path)}",
        f"Số câu huấn luyện: {len(sentences):,}",
        f"Tổng số token: {sum(token_counts.values()):,}",
        f"Kích thước vocabulary: {len(vocab):,}",
        f"Số chiều vector: {vectors.vector_size}",
        f"min_count: {model.min_count}",
        f"Tham số huấn luyện: {json.dumps(training_info, ensure_ascii=False)}",
        f"Từ bị loại do tần suất thấp hơn min_count: {len(dropped_types):,} loại / {dropped_tokens:,} lượt xuất hiện",
        f"Kiểm tra tải lại: đạt, model và KeyedVectors trùng vector của {probe!r}",
        "",
        "Các từ gần nhất theo cosine similarity",
        "-" * 38,
    ]
    for heading, candidates in groups:
        present = [w for w in candidates if w in vocab]
        lines.append(f"{heading}:")
        if not present:
            lines.append("  Không có từ ứng viên nào trong vocabulary.")
        for word in present:
            top = ", ".join(f"{nb} ({sc:.3f})" for nb, sc in vectors.most_similar(word, topn=neighbors))
            lines.append(f"  {word!r} (count={token_counts[word]}): {top}")

    if check_words_path:
        checked = [ln.strip() for ln in check_words_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        missing = [w for w in checked if w not in vocab]
        lines.extend([
            "",
            f"Độ phủ vocabulary: {len(checked) - len(missing)}/{len(checked)} có trong vocab",
            "Ngoài vocabulary: " + (", ".join(repr(w) for w in missing) or "không có"),
        ])

    report = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return report


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus_w2v.txt"))
    parser.add_argument("--model", type=Path, default=Path("models/word2vec.model"))
    parser.add_argument("--vectors", type=Path, default=Path("models/word2vec.kv"))
    parser.add_argument("--config", type=Path, default=None,
                        help="Optional path to save Word2Vec training config JSON.")
    parser.add_argument("--report", type=Path, default=Path("results/word2vec_report.txt"))
    parser.add_argument("--vector-size", type=int, default=100)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--sg", type=int, choices=(0, 1), default=1, help="0=CBOW, 1=Skip-gram.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--check-words", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true")
    mode.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    corpus_path, model_path, vectors_path, report_path = map(
        resolve, (args.corpus, args.model, args.vectors, args.report)
    )
    config_path = resolve(args.config) if args.config else None
    if not args.eval_only:
        config = train_word2vec(
            corpus_path, model_path, vectors_path, config_path,
            vector_size=args.vector_size, window=args.window,
            min_count=args.min_count, sg=args.sg, epochs=args.epochs, seed=args.seed,
        )
        print(json.dumps(config, ensure_ascii=False, indent=2))
    if not args.train_only:
        check_words = resolve(args.check_words) if args.check_words else None
        report = evaluate_word2vec(
            corpus_path, model_path, vectors_path, report_path,
            config_path=config_path, neighbors=args.neighbors, check_words_path=check_words,
        )
        if args.eval_only:
            print(report)
        else:
            print(f"Đã lưu báo cáo Word2Vec tại {display_path(report_path)}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
