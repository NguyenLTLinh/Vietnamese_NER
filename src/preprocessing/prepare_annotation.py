
"""Prepare sentence-segmented, whitespace-tokenized data for manual NER annotation."""

from pathlib import Path

import pandas as pd


# ==========================================
# 1. XÁC ĐỊNH ĐƯỜNG DẪN
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "segmented_documents.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "annotated"
    / "ner_annotation.csv"
)


# ==========================================
# 2. CHUYỂN VĂN BẢN THÀNH DANH SÁCH CÂU
# ==========================================

def split_document(text):
    """
    Mỗi dòng trong segmented_content tương ứng với một câu.

    Tách từng câu thành các token bằng whitespace.
    Không tự phân đoạn lại câu.
    """

    sentences = []

    for line in str(text).splitlines():

        line = line.strip()

        if not line:
            continue

        tokens = line.split()

        if tokens:
            sentences.append(tokens)

    return sentences


# ==========================================
# 3. ĐỌC DỮ LIỆU
# ==========================================

def main():

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_PATH}\n"
            "Refusing to overwrite an annotation file. Move or back "
            "up the existing file before creating a new template."
        )

    if not INPUT_PATH.is_file():
        raise FileNotFoundError(
            f"Input not found: {INPUT_PATH}"
        )

    df = pd.read_csv(
        INPUT_PATH,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    required_columns = {
        "id",
        "segmented_content"
    }

    missing = required_columns.difference(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("The segmented dataset contains no documents.")

    document_ids = df["id"].astype(str)
    if document_ids.str.strip().eq("").any():
        raise ValueError("Empty document IDs detected.")

    if document_ids.ne(document_ids.str.strip()).any():
        raise ValueError("Document IDs must not have surrounding whitespace.")

    if document_ids.duplicated().any():
        raise ValueError("Duplicate document IDs detected.")

    empty_content_ids = df.loc[
        df["segmented_content"].astype(str).str.strip().eq(""),
        "id"
    ].tolist()
    if empty_content_ids:
        raise ValueError(
            "Empty segmented content detected for IDs: "
            f"{empty_content_ids[:10]}"
        )

    df["id"] = document_ids

    # ======================================
    # 4. TẠO DỮ LIỆU ANNOTATION
    # ======================================

    rows = []

    original_tokens = {}

    for _, record in df.iterrows():

        doc_id = str(record["id"])

        sentences = split_document(
            record["segmented_content"]
        )

        original_tokens[doc_id] = [
            token
            for sentence in sentences
            for token in sentence
        ]

        for sentence_id, sentence in enumerate(
            sentences,
            start=1
        ):

            for token_id, token in enumerate(
                sentence,
                start=1
            ):

                rows.append({
                    "document_id": doc_id,
                    "sentence_id": sentence_id,
                    "token_id": token_id,
                    "token": token,
                    "label": ""
                })


    # ======================================
    # 5. TẠO DATAFRAME
    # ======================================

    result = pd.DataFrame(
        rows,
        columns=[
            "document_id",
            "sentence_id",
            "token_id",
            "token",
            "label"
        ]
    )

    if result.empty:
        raise ValueError("No annotation rows were generated.")

    if "sentence_count" in df.columns:
        expected_sentence_counts = pd.to_numeric(
            df.set_index("id")["sentence_count"],
            errors="coerce"
        )
        actual_sentence_counts = result.groupby(
            "document_id"
        )["sentence_id"].nunique()
        actual_sentence_counts = actual_sentence_counts.reindex(
            expected_sentence_counts.index
        )

        if (
            expected_sentence_counts.isna().any()
            or not expected_sentence_counts.equals(actual_sentence_counts)
        ):
            raise ValueError(
                "Sentence counts do not match segmented document metadata."
            )

    if "segmented_word_count" in df.columns:
        expected_word_counts = pd.to_numeric(
            df.set_index("id")["segmented_word_count"],
            errors="coerce"
        )
        actual_word_counts = result.groupby(
            "document_id"
        )["token"].size()
        actual_word_counts = actual_word_counts.reindex(
            expected_word_counts.index
        )

        if (
            expected_word_counts.isna().any()
            or not expected_word_counts.equals(actual_word_counts)
        ):
            raise ValueError(
                "Token counts do not match segmented document metadata."
            )


    # ======================================
    # 6. KIỂM TRA TÍNH NHẤT QUÁN
    # ======================================

    restored_tokens = {}

    for doc_id, group in result.groupby(
        "document_id",
        sort=False
    ):

        restored_tokens[doc_id] = (
            group["token"].tolist()
        )

    token_sequence_ok = all(
        restored_tokens.get(doc_id, []) == tokens
        for doc_id, tokens in original_tokens.items()
    )

    token_ids_ok = result.groupby(
        ["document_id", "sentence_id"],
        sort=False
    )["token_id"].apply(
        lambda ids: ids.tolist()
        == list(range(1, len(ids) + 1))
    ).all()

    sentence_ids_ok = result.groupby(
        "document_id",
        sort=False
    )["sentence_id"].apply(
        lambda ids: sorted(ids.unique().tolist())
        == list(range(1, len(ids.unique()) + 1))
    ).all()

    labels_empty = result["label"].eq("").all()

    ids_valid = (
        df["id"].ne("").all()
        and df["id"].is_unique
    )

    empty_tokens = result["token"].eq("").sum()


    # ======================================
    # 7. HIỂN THỊ KẾT QUẢ KIỂM TRA
    # ======================================

    print("\n===== ANNOTATION VALIDATION =====")

    print(
        f"Documents: {df['id'].nunique()} / {len(df)}"
    )

    print(
        "Sentences:",
        result[
            ["document_id", "sentence_id"]
        ].drop_duplicates().shape[0]
    )

    print("Tokens:", len(result))

    print("Empty tokens:", empty_tokens)

    print("Document IDs valid:", ids_valid)

    print("Sentence IDs sequential:", sentence_ids_ok)

    print("Token IDs sequential:", token_ids_ok)

    print("Token sequence reconstruction:", token_sequence_ok)

    print("Labels all blank:", labels_empty)


    # ======================================
    # 8. KIỂM TRA MẪU
    # ======================================

    print("\n===== SAMPLE SENTENCES =====")

    for (doc_id, sentence_id), group in result.groupby(
        ["document_id", "sentence_id"],
        sort=False
    ):

        print(
            f"{doc_id}/{sentence_id}: "
            f"{' '.join(group['token'].tolist())}"
        )

        if sentence_id >= 5:
            break


    # ======================================
    # 9. KIỂM TRA TRƯỚC KHI XUẤT FILE
    # ======================================

    if (
        not ids_valid
        or empty_tokens > 0
        or not token_sequence_ok
        or not token_ids_ok
        or not sentence_ids_ok
        or not labels_empty
    ):

        raise RuntimeError(
            "Annotation output validation failed."
        )


    # ======================================
    # 10. XUẤT DỮ LIỆU
    # ======================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
        mode="x"
    )

    print("\n===== ANNOTATION PREPARATION COMPLETED =====")

    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
