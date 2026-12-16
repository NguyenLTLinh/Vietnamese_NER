
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from underthesea import sent_tokenize, word_tokenize


# ==========================================
# 1. XÁC ĐỊNH ĐƯỜNG DẪN
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_documents.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "segmented_documents.csv"
)

ANNOTATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "annotated"
    / "ner_annotation.csv"
)

EXPECTED_UNDERTHESEA_VERSION = "9.5.0"


# ==========================================
# 2. PHÂN ĐOẠN CÂU VÀ TÁCH TỪ
# ==========================================

def segment_document(text):
    """
    Phân đoạn văn bản thành các câu, sau đó tách từ
    trong từng câu bằng Underthesea.

    Quy trình:
    1. Chia văn bản theo dòng.
    2. Phân đoạn câu trong từng dòng.
    3. Tách từ trong từng câu.

    Trả về danh sách các câu đã tách từ.
    """

    if pd.isna(text):
        return []

    text = str(text)

    sentences = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        line_sentences = sent_tokenize(line)

        for sentence in line_sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            segmented_sentence = word_tokenize(
                sentence,
                format="text"
            ).strip()

            if segmented_sentence:
                sentences.append(segmented_sentence)

    return sentences


# ==========================================
# 3. ĐỌC DỮ LIỆU
# ==========================================

def main():

    print("Loading cleaned dataset...")

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_PATH}\n"
            "Move or back up the existing file before generating "
            "a new segmentation."
        )

    if ANNOTATION_PATH.exists():
        raise FileExistsError(
            f"Annotation already exists: {ANNOTATION_PATH}\n"
            "Refusing to regenerate tokenization after annotation. "
            "Back up the annotation and explicitly move it before "
            "starting a new segmentation."
        )

    if not INPUT_PATH.is_file():
        raise FileNotFoundError(
            f"Input not found: {INPUT_PATH}"
        )

    installed_version = version("underthesea")
    if installed_version != EXPECTED_UNDERTHESEA_VERSION:
        raise RuntimeError(
            f"Expected underthesea=={EXPECTED_UNDERTHESEA_VERSION}, "
            f"found {installed_version}. Install the pinned "
            "preprocessing requirements before running."
        )

    df = pd.read_csv(
        INPUT_PATH,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    print("Original dataset shape:", df.shape)

    required_columns = {"id", "content"}

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("The cleaned dataset contains no documents.")

    document_ids = df["id"].astype(str)
    if document_ids.str.strip().eq("").any():
        raise ValueError("Empty document IDs detected.")

    if document_ids.ne(document_ids.str.strip()).any():
        raise ValueError("Document IDs must not have surrounding whitespace.")

    if document_ids.duplicated().any():
        raise ValueError("Duplicate document IDs detected.")

    empty_content_ids = df.loc[
        df["content"].astype(str).str.strip().eq(""),
        "id"
    ].tolist()
    if empty_content_ids:
        raise ValueError(
            "Empty document content detected for IDs: "
            f"{empty_content_ids[:10]}"
        )

    # ======================================
    # 4. PHÂN ĐOẠN CÂU VÀ TÁCH TỪ
    # ======================================

    print("\nStarting sentence segmentation and word tokenization...")

    segmented_sentences = df["content"].apply(
        segment_document
    )

    # Mỗi câu được lưu trên một dòng.
    df["segmented_content"] = segmented_sentences.apply(
        lambda sentences: "\n".join(sentences)
    )

    # Đếm số câu.
    df["sentence_count"] = segmented_sentences.apply(
        len
    )

    # Đếm tổng số token sau khi tách từ.
    df["segmented_word_count"] = df["segmented_content"].apply(
        lambda text: len(text.split())
    )

    empty_segmented_ids = df.loc[
        df["sentence_count"].eq(0),
        "id"
    ].tolist()
    if empty_segmented_ids:
        raise ValueError(
            "Segmentation produced no sentences for IDs: "
            f"{empty_segmented_ids[:10]}"
        )

    print("Segmentation completed.")


    # ======================================
    # 5. KIỂM TRA KẾT QUẢ
    # ======================================

    print("\n===== SEGMENTATION VALIDATION =====")

    print("Total documents:", len(df))

    print(
        "Empty segmented documents:",
        (df["segmented_content"].str.strip() == "").sum()
    )

    print(
        "Missing segmented documents:",
        df["segmented_content"].isna().sum()
    )

    print(
        "Total sentences:",
        df["sentence_count"].sum()
    )

    print(
        "Total segmented words:",
        df["segmented_word_count"].sum()
    )

    print(
        "Documents with zero sentences:",
        (df["sentence_count"] == 0).sum()
    )


    # ======================================
    # 6. XUẤT DỮ LIỆU
    # ======================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
        mode="x"
    )

    print("\n===== SEGMENTATION COMPLETED =====")

    print("Output:", OUTPUT_PATH)


    # ======================================
    # 7. HIỂN THỊ MỘT SỐ VÍ DỤ
    # ======================================

    print("\n===== SEGMENTATION SAMPLES =====")

    for _, row in df.head(3).iterrows():

        print("\nDocument ID:", row["id"])

        print("Sentence count:", row["sentence_count"])

        print("Original text:")
        print(str(row["content"])[:300])

        print("\nSegmented text:")
        print(str(row["segmented_content"])[:500])

        print("-" * 80)


if __name__ == "__main__":
    main()
