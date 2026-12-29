"""Inspect saved Word2Vec embeddings and write a human-readable report."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def resolve(path):
    return path if path.is_absolute() else ROOT / path


def display_path(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_corpus(path):
    sentences = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            tokens = line.strip().split()
            if not tokens:
                raise ValueError(f"Empty corpus sentence on line {line_number}.")
            sentences.append(tokens)
    if not sentences:
        raise ValueError(f"Corpus is empty: {path}")
    return sentences


def format_neighbors(vectors, word, limit=5):
    neighbors = vectors.most_similar(word, topn=limit)
    return ", ".join(f"{neighbor} ({score:.3f})" for neighbor, score in neighbors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus_w2v.txt"))
    parser.add_argument("--model", type=Path, default=Path("models/word2vec.model"))
    parser.add_argument("--vectors", type=Path, default=Path("models/word2vec.kv"))
    parser.add_argument("--config", type=Path, default=Path("results/word2vec_config.json"))
    parser.add_argument("--check-words", type=Path,
                        help="Optional UTF-8 file with one token per line to check vocabulary coverage.")
    parser.add_argument("--output", type=Path, default=Path("results/word2vec_report.txt"))
    parser.add_argument("--neighbors", type=int, default=5)
    args = parser.parse_args()
    if args.neighbors <= 0:
        parser.error("--neighbors must be positive.")

    corpus_path, model_path, vectors_path, config_path = map(
        resolve, (args.corpus, args.model, args.vectors, args.config)
    )
    output_path = resolve(args.output)
    try:
        import numpy as np
        from gensim.models import KeyedVectors, Word2Vec
    except ImportError as exc:
        raise RuntimeError("Gensim and NumPy are required. Activate the project .venv first.") from exc

    for path in (corpus_path, model_path, vectors_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file was not found: {path}")
    sentences = read_corpus(corpus_path)
    token_counts = Counter(token for sentence in sentences for token in sentence)
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    model = Word2Vec.load(str(model_path))
    vectors = KeyedVectors.load(str(vectors_path), mmap="r")
    vocabulary = model.wv.key_to_index
    vector_vocabulary = vectors.key_to_index
    if set(vocabulary) != set(vector_vocabulary):
        raise ValueError("The full model and standalone vectors have different vocabularies.")
    if model.wv.vector_size != vectors.vector_size:
        raise ValueError("The full model and standalone vectors have different dimensions.")

    probe = next(iter(vocabulary))
    stable_reload = np.array_equal(model.wv[probe], vectors[probe])
    if not stable_reload:
        raise ValueError("Reloaded vector files do not agree for the probe token.")
    vocabulary_size = len(vocabulary)
    dimensions = vectors.vector_size
    sentence_count = len(sentences)
    token_count = sum(token_counts.values())
    dropped_types = sorted(token for token, count in token_counts.items() if count < model.min_count)
    dropped_tokens = sum(count for count in token_counts.values() if count < model.min_count)

    frequent_candidates = ["điện", "tỉnh", "người", "đồng", "cho", "Việt_Nam", "thành_phố"]
    person_candidates = ["Nguyễn", "Trần", "Văn", "Thị", "Ngọc", "Hoàng", "Minh"]
    organization_candidates = ["EVNSPC", "UBND", "VnExpress", "APEC"]
    place_candidates = ["TP.HCM", "Việt", "Nam", "Hà", "Nội", "Phú", "Quốc", "An", "Giang"]
    frequent_words = [word for word in frequent_candidates if word in vocabulary]
    if not frequent_words:
        frequent_words = [word for word, _ in token_counts.most_common(20) if word in vocabulary][:3]
    entity_groups = {
        "Person name components": [word for word in person_candidates if word in vocabulary],
        "Organization and agency candidates": [word for word in organization_candidates if word in vocabulary],
        "Location name components": [word for word in place_candidates if word in vocabulary],
    }
    rare_words = [
        word for word, count in sorted(token_counts.items(), key=lambda item: (item[1], item[0]))
        if count == model.min_count and word in vocabulary and word[0].isalnum()
        and word[-1].isalnum() and any(char.isalpha() for char in word)
    ][:3]

    checked_words = []
    if args.check_words:
        check_words_path = resolve(args.check_words)
        checked_words = [line.strip() for line in check_words_path.read_text(encoding="utf-8").splitlines()
                         if line.strip()]
    missing_words = [word for word in checked_words if word not in vocabulary]

    lines = [
        "BÁO CÁO KIỂM TRA WORD2VEC",
        "=" * 30,
        f"Corpus: {display_path(corpus_path)}",
        f"Số câu huấn luyện: {sentence_count:,}",
        f"Tổng số token: {token_count:,}",
        f"Kích thước vocabulary: {vocabulary_size:,}",
        f"Số chiều vector: {dimensions}",
        f"min_count: {model.min_count}",
        f"Tham số huấn luyện: {json.dumps(config.get('training', {}), ensure_ascii=False)}",
        f"Từ bị loại do tần suất thấp hơn min_count: {len(dropped_types):,} loại / {dropped_tokens:,} lượt xuất hiện",
        f"Kiểm tra tải lại: đạt, model và KeyedVectors trùng vector của {probe!r}",
        "",
        "Ví dụ vector (10 chiều đầu)",
        "-" * 30,
    ]
    entity_words = [word for words in entity_groups.values() for word in words]
    example_words = list(dict.fromkeys(frequent_words + rare_words + entity_words))
    if example_words:
        for word in example_words:
            preview = ", ".join(f"{value:.4f}" for value in vectors[word][:10])
            lines.append(f"{word!r} | count={token_counts[word]} | [{preview}, ...]")
    else:
        lines.append("Không có từ ví dụ được chọn trong vocabulary.")

    lines.extend(["", "Các từ gần nhất theo cosine similarity", "-" * 38])
    neighbor_groups = [("Từ xuất hiện nhiều", frequent_words),
                       ("Từ hiếm nhưng có trong vocabulary", rare_words),
                       ("Thành phần tên người", entity_groups["Person name components"]),
                       ("Tổ chức và cơ quan", entity_groups["Organization and agency candidates"]),
                       ("Thành phần địa danh", entity_groups["Location name components"])]
    for heading, words in neighbor_groups:
        lines.append(f"{heading}:")
        if not words:
            lines.append("  Không có từ ứng viên nào trong vocabulary.")
        for word in words:
            lines.append(f"  {word!r} (count={token_counts[word]}): {format_neighbors(vectors, word, args.neighbors)}")

    lines.extend(["", "Độ phủ vocabulary", "-" * 24])
    if checked_words:
        lines.append(f"Số từ được kiểm tra: {len(checked_words)}")
        lines.append(f"Ngoài vocabulary: {len(missing_words)}")
        lines.append("Các từ ngoài vocabulary: " + (", ".join(repr(word) for word in missing_words) or "không có"))
    else:
        lines.append("Chưa có file danh sách từ riêng. Dùng --check-words PATH để thống kê từ ngoài vocabulary.")

    lines.extend([
        "",
        "Nhận xét chất lượng",
        "-" * 38,
        "Mô hình đã học vector và có thể được thử làm đặc trưng đầu vào cho mô hình NER.",
        "Các từ gần nhất phản ánh ngữ cảnh phân bố, đôi khi là liên hệ chủ đề, nên không đồng nghĩa với nhau trong mọi trường hợp.",
        "Kiểm tra tên thực thể ở đây chỉ mang tính định tính. Tên nhiều từ đang được xem qua từng token vì corpus được tách theo khoảng trắng.",
        "Vector 100 chiều được huấn luyện trên 3.078 câu. Tên thực thể hiếm có thể được biểu diễn yếu; token chỉ xuất hiện một lần đã bị loại bởi min_count=2.",
        "Báo cáo này chưa chứng minh Word2Vec cải thiện độ chính xác NER.",
        "Cần huấn luyện và đánh giá mô hình NER có nhãn trên tập validation/test để xác nhận mức độ hữu ích.",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(lines))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
