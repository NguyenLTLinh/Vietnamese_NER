"""Build fixed token and BIO label ID mappings for the NER pipeline."""

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
LABEL_TO_ID = {
    "O": 0,
    "B-PER": 1,
    "I-PER": 2,
    "B-ORG": 3,
    "I-ORG": 4,
    "B-LOC": 5,
    "I-LOC": 6,
}


def resolve(path):
    return path if path.is_absolute() else ROOT / path


def display_path(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus_w2v.txt"))
    parser.add_argument("--vectors", type=Path, default=Path("models/word2vec.kv"))
    parser.add_argument("--vocab-output", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--labels-output", type=Path, default=Path("models/label_mapping.json"))
    args = parser.parse_args()

    corpus_path, vectors_path, vocab_path, labels_path = map(
        resolve, (args.corpus, args.vectors, args.vocab_output, args.labels_output)
    )
    for path in (corpus_path, vectors_path):
        if not path.is_file():
            parser.error(f"Cannot find input file: {path}")

    try:
        from gensim.models import KeyedVectors
    except ImportError as exc:
        raise RuntimeError("Gensim is required. Activate the project .venv first.") from exc

    sentences = []
    with corpus_path.open(encoding="utf-8") as corpus_file:
        for line_number, line in enumerate(corpus_file, start=1):
            tokens = line.strip().split()
            if not tokens:
                raise ValueError(f"Corpus contains an empty sentence on line {line_number}.")
            sentences.append(tokens)
    if not sentences:
        raise ValueError(f"Corpus is empty: {corpus_path}")

    vectors = KeyedVectors.load(str(vectors_path), mmap="r")
    vector_tokens = list(vectors.index_to_key)
    if PAD_TOKEN in vector_tokens or UNK_TOKEN in vector_tokens:
        raise ValueError("Word2Vec contains a reserved special token <PAD> or <UNK>.")

    token_to_id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    token_to_id.update({token: index + 2 for index, token in enumerate(vector_tokens)})
    if len(token_to_id) != len(set(token_to_id.values())):
        raise ValueError("Token mapping contains duplicate IDs.")
    if set(LABEL_TO_ID.values()) != set(range(7)) or len(set(LABEL_TO_ID.values())) != len(LABEL_TO_ID):
        raise ValueError("BIO label mapping must contain seven unique, fixed IDs from 0 to 6.")

    corpus_tokens = {token for sentence in sentences for token in sentence}
    token_counts = sum(len(sentence) for sentence in sentences)
    missing_from_word2vec = sorted(corpus_tokens.difference(vectors.key_to_index))
    for output_path, mapping in ((vocab_path, token_to_id), (labels_path, LABEL_TO_ID)):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "sentences": len(sentences),
        "tokens": token_counts,
        "word2vec_vocabulary_size": len(vector_tokens),
        "token_vocabulary_size_including_specials": len(token_to_id),
        "special_tokens": {PAD_TOKEN: token_to_id[PAD_TOKEN], UNK_TOKEN: token_to_id[UNK_TOKEN]},
        "corpus_types_mapped_to_UNK": len(missing_from_word2vec),
        "labels": LABEL_TO_ID,
        "vocab_file": display_path(vocab_path),
        "label_file": display_path(labels_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
