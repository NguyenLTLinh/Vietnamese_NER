
from pathlib import Path

import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SEGMENTED_INPUT = (
    PROJECT_ROOT / "data" / "processed" / "segmented_documents.csv"
)

ANNOTATION_INPUT = (
    PROJECT_ROOT / "data" / "annotated" / "ner_annotation.csv"
)

SEGMENTED_OUTPUT = (
    PROJECT_ROOT / "data" / "processed" / "segmented_documents_cleaned.csv"
)

ANNOTATION_OUTPUT = (
    PROJECT_ROOT / "data" / "annotated" / "ner_annotation_cleaned.csv"
)

VALID_LABELS = {
    "O",
    "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC",
}


# Các khoảng câu cần gộp do dấu chấm trong tên viết tắt
# bị nhận nhầm là ranh giới câu.

MERGE_RULES = {
    "doc_167": [
        (18, 20),
    ],
}

MERGE_BOUNDARY_PATTERNS = {
    "doc_167": {
        18: (("T", "."), "("),
        19: (("N", "."), "("),
    },
}


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    print("\nLoading datasets...")

    if not SEGMENTED_INPUT.exists():
        raise FileNotFoundError(
            f"Cannot find: {SEGMENTED_INPUT}"
        )

    if not ANNOTATION_INPUT.exists():
        raise FileNotFoundError(
            f"Cannot find: {ANNOTATION_INPUT}"
        )

    segmented_df = pd.read_csv(
        SEGMENTED_INPUT,
        keep_default_na=False
    )

    annotation_df = pd.read_csv(
        ANNOTATION_INPUT,
        keep_default_na=False
    )

    required_segmented_columns = {
        "id",
        "segmented_content",
        "sentence_count",
        "segmented_word_count",
    }

    required_annotation_columns = {
        "document_id",
        "sentence_id",
        "token_id",
        "token",
        "label",
    }

    if not required_segmented_columns.issubset(
        segmented_df.columns
    ):
        raise ValueError(
            "Missing required columns in segmented_documents.csv"
        )

    if not required_annotation_columns.issubset(
        annotation_df.columns
    ):
        raise ValueError(
            "Missing required columns in ner_annotation.csv"
        )

    print(f"Original documents: {len(segmented_df)}")
    print(f"Original annotation rows: {len(annotation_df)}")

    return segmented_df, annotation_df


# ============================================================
# 3. VALIDATE ORIGINAL DATA
# ============================================================

def validate_original_data(segmented_df, annotation_df):

    print("\nChecking original data...")

    if segmented_df["id"].duplicated().any():
        raise ValueError(
            "Duplicate document IDs in segmented data."
        )

    if annotation_df.duplicated(
        subset=["document_id", "sentence_id", "token_id"]
    ).any():
        raise ValueError(
            "Duplicate annotation row IDs."
        )

    segmented_ids = set(segmented_df["id"])
    annotation_ids = set(annotation_df["document_id"])

    if segmented_ids != annotation_ids:
        raise ValueError(
            "Document IDs do not match between the two files."
        )

    segmented_by_id = segmented_df.set_index("id")

    for document_id, group in annotation_df.groupby(
        "document_id",
        sort=False
    ):
        annotation_tokens = (
            group.sort_values(
                ["sentence_id", "token_id"]
            )["token"]
            .tolist()
        )

        segmented_tokens = str(
            segmented_by_id.at[document_id, "segmented_content"]
        ).split()

        if segmented_tokens != annotation_tokens:
            raise ValueError(
                f"{document_id}: segmented text and annotation "
                "tokens do not match."
            )

    if not set(annotation_df["label"]).issubset(VALID_LABELS):
        invalid_labels = (
            set(annotation_df["label"]) - VALID_LABELS
        )

        raise ValueError(
            f"Invalid NER labels: {invalid_labels}"
        )

    if (annotation_df["token"] == "").any():
        raise ValueError(
            "Empty tokens detected."
        )

    if (annotation_df["label"] == "").any():
        raise ValueError(
            "Empty labels detected. Complete annotation first."
        )

    # Kiểm tra thứ tự token và sentence ID
    for document_id, group in annotation_df.groupby(
        "document_id",
        sort=False
    ):

        group = group.sort_values(
            ["sentence_id", "token_id"]
        )

        sentence_ids = sorted(
            group["sentence_id"].unique()
        )

        expected_sentence_ids = list(
            range(1, len(sentence_ids) + 1)
        )

        if sentence_ids != expected_sentence_ids:
            raise ValueError(
                f"{document_id}: sentence IDs are not sequential."
            )

        for sentence_id, sentence in group.groupby(
            "sentence_id",
            sort=True
        ):

            token_ids = sentence["token_id"].tolist()

            expected_token_ids = list(
                range(1, len(token_ids) + 1)
            )

            if token_ids != expected_token_ids:
                raise ValueError(
                    f"{document_id}, sentence {sentence_id}: "
                    "token IDs are not sequential."
                )

    print("Original data validation: PASSED")


# ============================================================
# 4. CONVERT ANNOTATION INTO SENTENCES
# ============================================================

def build_sentence_map(annotation_df):

    sentence_map = {}

    for document_id, document in annotation_df.groupby(
        "document_id",
        sort=False
    ):

        sentence_map[document_id] = {}

        document = document.sort_values(
            ["sentence_id", "token_id"]
        )

        for sentence_id, sentence in document.groupby(
            "sentence_id",
            sort=True
        ):

            sentence_map[document_id][int(sentence_id)] = (
                sentence["token"].tolist()
            )

    return sentence_map


# ============================================================
# 5. VALIDATE MERGE RULES
# ============================================================

def validate_merge_rules(sentence_map):

    print("\nValidating sentence merge rules...")

    for document_id, merge_ranges in MERGE_RULES.items():

        if document_id not in sentence_map:
            raise ValueError(
                f"Missing document: {document_id}"
            )

        sentences = sentence_map[document_id]
        claimed_sentence_ids = set()

        for first_id, last_id in merge_ranges:

            if first_id not in sentences:
                raise ValueError(
                    f"{document_id}: missing sentence {first_id}"
                )

            if last_id not in sentences:
                raise ValueError(
                    f"{document_id}: missing sentence {last_id}"
                )

            if last_id <= first_id:
                raise ValueError(
                    f"{document_id}: merge range must include "
                    "at least two consecutive sentences."
                )

            range_ids = set(range(first_id, last_id + 1))

            if claimed_sentence_ids.intersection(range_ids):
                raise ValueError(
                    f"{document_id}: merge ranges overlap."
                )

            for boundary_id in range(first_id, last_id):
                if boundary_id not in sentences:
                    raise ValueError(
                        f"{document_id}: missing sentence {boundary_id}"
                    )

                next_id = boundary_id + 1
                if next_id not in sentences:
                    raise ValueError(
                        f"{document_id}: missing sentence {next_id}"
                    )

                expected_pattern = MERGE_BOUNDARY_PATTERNS.get(
                    document_id, {}
                ).get(boundary_id)

                if expected_pattern is None:
                    raise ValueError(
                        f"{document_id}: missing expected pattern "
                        f"for boundary {boundary_id}/{next_id}."
                    )

                expected_last_tokens, expected_first_token = (
                    expected_pattern
                )

                first_tokens = sentences[boundary_id]
                second_tokens = sentences[next_id]

                if tuple(first_tokens[-len(expected_last_tokens):]) != (
                    expected_last_tokens
                ):
                    raise ValueError(
                        f"{document_id}: unexpected ending tokens "
                        f"in sentence {boundary_id}: "
                        f"{first_tokens[-len(expected_last_tokens):]}"
                    )

                if second_tokens[0] != expected_first_token:
                    raise ValueError(
                        f"{document_id}: unexpected first token "
                        f"in sentence {next_id}: "
                        f"{second_tokens[0]}"
                    )

            claimed_sentence_ids.update(range_ids)

    print("Merge rules validation: PASSED")


# ============================================================
# 6. MERGE SENTENCES
# ============================================================

def merge_sentences(sentence_map):

    print("\nMerging incorrect sentence boundaries...")

    cleaned_sentence_map = {}

    for document_id, sentences in sentence_map.items():

        merge_ranges = MERGE_RULES.get(
            document_id,
            []
        )

        merge_lookup = {
            first: last
            for first, last in merge_ranges
        }

        skip_sentences = {
            sentence_id
            for first, last in merge_ranges
            for sentence_id in range(first + 1, last + 1)
        }

        cleaned_sentences = []

        sentence_ids = sorted(sentences.keys())

        for sentence_id in sentence_ids:

            if sentence_id in skip_sentences:
                continue

            current_tokens = sentences[sentence_id].copy()

            if sentence_id in merge_lookup:

                last_sentence_id = merge_lookup[sentence_id]

                for next_sentence_id in range(
                    sentence_id + 1,
                    last_sentence_id + 1
                ):
                    current_tokens.extend(
                        sentences[next_sentence_id]
                    )

            cleaned_sentences.append(current_tokens)

        cleaned_sentence_map[document_id] = cleaned_sentences

    print("Sentence merging completed.")

    return cleaned_sentence_map


# ============================================================
# 7. REBUILD SEGMENTED DATA
# ============================================================

def rebuild_segmented_data(
    segmented_df,
    cleaned_sentence_map
):

    print("\nRebuilding segmented documents...")

    result = segmented_df.copy()

    new_contents = []
    new_sentence_counts = []
    new_word_counts = []

    for _, row in result.iterrows():

        document_id = row["id"]

        sentences = cleaned_sentence_map[document_id]

        segmented_content = "\n".join(
            " ".join(tokens)
            for tokens in sentences
        )

        new_contents.append(segmented_content)

        new_sentence_counts.append(
            len(sentences)
        )

        new_word_counts.append(
            sum(len(tokens) for tokens in sentences)
        )

    result["segmented_content"] = new_contents

    result["sentence_count"] = new_sentence_counts

    result["segmented_word_count"] = new_word_counts

    return result


# ============================================================
# 8. REBUILD ANNOTATION DATA
# ============================================================

def rebuild_annotation_data(
    annotation_df,
    cleaned_sentence_map
):

    print("\nRebuilding annotation data...")

    result_rows = []

    original_labels_by_document = {
        document_id: group.sort_values(
            ["sentence_id", "token_id"]
        )["label"].tolist()
        for document_id, group in annotation_df.groupby(
            "document_id",
            sort=False
        )
    }

    for document_id, sentences in cleaned_sentence_map.items():

        # Lấy nhãn theo đúng thứ tự token ban đầu.
        original_labels = original_labels_by_document[document_id]

        label_index = 0

        for new_sentence_id, tokens in enumerate(
            sentences,
            start=1
        ):

            for new_token_id, token in enumerate(
                tokens,
                start=1
            ):

                if label_index >= len(original_labels):
                    raise ValueError(
                        f"{document_id}: label count mismatch."
                    )

                label = original_labels[label_index]

                result_rows.append({
                    "document_id": document_id,
                    "sentence_id": new_sentence_id,
                    "token_id": new_token_id,
                    "token": token,
                    "label": label,
                })

                label_index += 1

        if label_index != len(original_labels):
            raise ValueError(
                f"{document_id}: some original labels were not used."
            )

    result = pd.DataFrame(result_rows)

    return result


# ============================================================
# 9. CHECK BIO TAGGING
# ============================================================

def check_bio_violations(annotation_df):

    violations = []

    for (document_id, sentence_id), group in (
        annotation_df.groupby(
            ["document_id", "sentence_id"],
            sort=False
        )
    ):

        group = group.sort_values("token_id")

        previous_type = None

        for _, row in group.iterrows():

            token = row["token"]
            label = row["label"]

            if label == "O":
                previous_type = None
                continue

            prefix, entity_type = label.split("-", 1)

            if prefix == "I":

                if previous_type != entity_type:

                    violations.append({
                        "document_id": document_id,
                        "sentence_id": sentence_id,
                        "token": token,
                        "label": label,
                    })

            previous_type = entity_type

    return violations


# ============================================================
# 10. FINAL VALIDATION
# ============================================================

def validate_final_data(
    original_annotation,
    cleaned_segmented,
    cleaned_annotation,
    cleaned_sentence_map
):

    print("\nFinal validation...")

    # 1. Token count must remain unchanged.
    if len(original_annotation) != len(cleaned_annotation):
        raise ValueError(
            "Token count changed after cleaning."
        )

    # 2. Token sequence must remain unchanged.
    original_ordered = original_annotation.sort_values(
        ["document_id", "sentence_id", "token_id"]
    )

    cleaned_ordered = cleaned_annotation.sort_values(
        ["document_id", "sentence_id", "token_id"]
    )

    if (
        original_ordered["token"].tolist()
        != cleaned_ordered["token"].tolist()
    ):
        raise ValueError(
            "Token sequence changed after cleaning."
        )

    # 3. Labels must remain unchanged and in the same order.
    if (
        original_ordered["label"].tolist()
        != cleaned_ordered["label"].tolist()
    ):
        raise ValueError(
            "NER labels changed after cleaning."
        )

    # 4. Sentence count must match rebuilt annotation.
    sentence_count_from_annotation = (
        cleaned_annotation
        .groupby("document_id")["sentence_id"]
        .nunique()
    )

    sentence_count_from_segmented = (
        cleaned_segmented
        .set_index("id")["sentence_count"]
    )

    for document_id, count in (
        sentence_count_from_annotation.items()
    ):

        if count != sentence_count_from_segmented[document_id]:
            raise ValueError(
                f"{document_id}: sentence count mismatch."
            )

    # 5. Compare sentence-level tokens between two outputs.
    annotation_sentences = {}
    for (document_id, _), sentence in cleaned_ordered.groupby(
        ["document_id", "sentence_id"],
        sort=False
    ):
        annotation_sentences.setdefault(document_id, []).append(
            sentence["token"].tolist()
        )

    for document_id, sentences in cleaned_sentence_map.items():

        if annotation_sentences.get(document_id, []) != sentences:
            raise ValueError(
                f"{document_id}: sentence-level token mismatch."
            )

    # 6. Check BIO violations.
    violations = check_bio_violations(
        cleaned_annotation
    )

    if violations:

        print(f"BIO violations: {len(violations)}")

        for violation in violations[:10]:
            print(violation)

        raise ValueError(
            "BIO validation failed. Review entity boundaries."
        )

    # 7. Check sequential IDs.
    for (document_id, _), sentence in cleaned_ordered.groupby(
        ["document_id", "sentence_id"],
        sort=False
    ):
        token_ids = sentence["token_id"].tolist()

        if token_ids != list(range(1, len(token_ids) + 1)):
            raise ValueError(
                f"{document_id}: invalid token IDs."
            )

    print("Token count: PASSED")
    print("Token sequence: PASSED")
    print("NER labels preserved: PASSED")
    print("Sentence-level alignment: PASSED")
    print("Sentence counts: PASSED")
    print("Sequential IDs: PASSED")
    print("BIO violations: 0")


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("=" * 60)
    print("VIETNAMESE NER - DATA PREPARATION")
    print("=" * 60)

    # Không cho phép ghi đè dữ liệu đã xử lý.
    if SEGMENTED_OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {SEGMENTED_OUTPUT}\n"
            "Rename or inspect it before running again."
        )

    if ANNOTATION_OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {ANNOTATION_OUTPUT}\n"
            "Rename or inspect it before running again."
        )

    # Load original data.
    segmented_df, annotation_df = load_data()

    # Validate original data.
    validate_original_data(
        segmented_df,
        annotation_df
    )

    # Convert annotations into sentence structure.
    sentence_map = build_sentence_map(
        annotation_df
    )

    # Validate known incorrect sentence boundaries.
    validate_merge_rules(
        sentence_map
    )

    # Merge incorrect sentence boundaries.
    cleaned_sentence_map = merge_sentences(
        sentence_map
    )

    # Rebuild both datasets.
    cleaned_segmented = rebuild_segmented_data(
        segmented_df,
        cleaned_sentence_map
    )

    cleaned_annotation = rebuild_annotation_data(
        annotation_df,
        cleaned_sentence_map
    )

    # Validate final datasets.
    validate_final_data(
        annotation_df,
        cleaned_segmented,
        cleaned_annotation,
        cleaned_sentence_map
    )

    # Save outputs only after all validations pass.
    cleaned_segmented.to_csv(
        SEGMENTED_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    cleaned_annotation.to_csv(
        ANNOTATION_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    # Summary.
    total_documents = len(cleaned_segmented)

    total_sentences = len(cleaned_annotation[
        ["document_id", "sentence_id"]
    ].drop_duplicates())

    total_tokens = len(cleaned_annotation)

    print("\n" + "=" * 60)
    print("DATA PREPARATION COMPLETED")
    print("=" * 60)

    print(f"Documents : {total_documents:,}")
    print(f"Sentences : {total_sentences:,}")
    print(f"Tokens    : {total_tokens:,}")

    print("\nGenerated files:")

    print(SEGMENTED_OUTPUT)
    print(ANNOTATION_OUTPUT)

    print("\nAll validations passed.")


if __name__ == "__main__":
    main()
