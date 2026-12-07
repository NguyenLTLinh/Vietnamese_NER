
from pathlib import Path
import pandas as pd
import re

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "raw_documents.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_documents.csv"
LOG_PATH = PROJECT_ROOT / "data" / "processed" / "cleaning_log.csv"

# ==========================================
# 2. LOAD RAW DATA
# ==========================================

df = pd.read_csv(RAW_PATH, encoding="utf-8-sig")

# Nhật ký các nội dung bị loại bỏ
cleaning_logs = []

# Nhật ký các trường hợp khôi phục dateline
dateline_corrections = []

# Những tên tác giả đã xác định từ dữ liệu
AUTHOR_NAMES = {
    "Hoàng Lan",
    "Minh Phương",
    "Anh Minh",
    "Thanh Tâm",
    "Bảo Nhiên",
    "Như Tâm",
    "Phạm Giang",
}

# Những dateline đã được xác minh từ bài báo gốc.
# Cấu trúc:
# ID bài báo: (các cách viết địa danh, cụm từ bắt đầu nội dung)

DATELINE_MAP = {
    "doc_1": (("An Giang",), "Ba công trình"),
    "doc_124": (("TP HCM", "TPHCM"), "Sau va chạm"),
}


# ==========================================
# 3. CLEANING FUNCTION
# ==========================================

def clean_content(text, doc_id):

    original_text = str(text)
    content = original_text

    # 3.1. Xóa dòng XEM VIDEO
    lines = content.splitlines()
    kept_lines = []

    for line in lines:

        if re.match(
            r"^\s*XEM VIDEO\b.*$",
            line,
            flags=re.IGNORECASE
        ):

            cleaning_logs.append({
                "id": doc_id,
                "removed_text": line.strip(),
                "reason": "video_prompt"
            })

        else:
            kept_lines.append(line)

    content = "\n".join(kept_lines)

    # 3.2. Xóa dòng Website
    lines = content.splitlines()
    kept_lines = []

    for line in lines:

        if re.match(
            r"^\s*Website\s*:\s*https?://\S+\s*$",
            line,
            flags=re.IGNORECASE
        ):

            cleaning_logs.append({
                "id": doc_id,
                "removed_text": line.strip(),
                "reason": "website_footer"
            })

        else:
            kept_lines.append(line)

    content = "\n".join(kept_lines)

    # 3.3. Xóa tên tác giả nếu nằm ở cuối bài
    lines = content.rstrip().splitlines()

    if lines and lines[-1].strip() in AUTHOR_NAMES:

        removed = lines.pop().strip()

        cleaning_logs.append({
            "id": doc_id,
            "removed_text": removed,
            "reason": "author_byline"
        })

    content = "\n".join(lines)

    # 3.4. Xóa phần ghi công ảnh/video ở cuối dòng
    lines = content.splitlines()
    cleaned_lines = []

    for line in lines:

        pattern = r"\s+(?:Ảnh|Video)\s*:\s*.*$"

        match = re.search(
            pattern,
            line,
            flags=re.IGNORECASE
        )

        if match:

            removed = match.group().strip()
            line = line[:match.start()].rstrip()

            cleaning_logs.append({
                "id": doc_id,
                "removed_text": removed,
                "reason": "media_credit"
            })

        cleaned_lines.append(line)

    content = "\n".join(cleaned_lines)

    # 3.5. Chuẩn hóa khoảng trắng
    content = re.sub(r"[ \t]+", " ", content)
    content = re.sub(r" *\n *", "\n", content)
    content = re.sub(r"\n{3,}", "\n\n", content)

    return content.strip()


# ==========================================
# 4. RESTORE VERIFIED DATELINE SEPARATORS
# ==========================================

def restore_dateline_separator(content, doc_id):

    # Bài báo không nằm trong danh sách cần sửa
    if doc_id not in DATELINE_MAP:
        return content

    locations, body_start = DATELINE_MAP[doc_id]

    # Thử lần lượt các cách viết địa danh đã xác minh
    for location in locations:

        # Chỉ khớp khi địa danh và nội dung đứng liền nhau,
        # chưa có dấu phân cách ở giữa.
        pattern = (
            rf"^({re.escape(location)})"
            rf"\s+({re.escape(body_start)})(?=\s|$)"
        )

        corrected_content, count = re.subn(
            pattern,
            r"\1 - \2",
            content,
            count=1
        )

        if count > 0:

            dateline_corrections.append({
                "id": doc_id,
                "location": location,
                "body_start": body_start,
                "reason": "restored_dateline_separator"
            })

            return corrected_content

    # Không khớp cấu trúc dự kiến thì giữ nguyên
    return content


# ==========================================
# 5. APPLY CLEANING
# ==========================================

df["content"] = df.apply(
    lambda row: clean_content(
        row["content"],
        row["id"]
    ),
    axis=1
)


# ==========================================
# 6. RESTORE DATELINE
# ==========================================

df["content"] = df.apply(
    lambda row: restore_dateline_separator(
        row["content"],
        row["id"]
    ),
    axis=1
)


# ==========================================
# 7. UPDATE WORD COUNT
# ==========================================

df["word_count"] = df["content"].str.split().str.len()


# ==========================================
# 8. EXPORT RESULTS
# ==========================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Xuất dữ liệu đã làm sạch
df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

# Xuất nhật ký cleaning
pd.DataFrame(
    cleaning_logs,
    columns=["id", "removed_text", "reason"]
).to_csv(
    LOG_PATH,
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 9. DISPLAY SUMMARY
# ==========================================

print("===== CLEANING COMPLETED =====")

print("Original documents:", len(df))
print("Cleaned documents:", len(df))

print("Removed fragments:", len(cleaning_logs))

print(
    "Restored dateline separators:",
    len(dateline_corrections)
)

print("\n===== DATELINE CORRECTIONS =====")

for item in dateline_corrections:

    print(
        f'{item["id"]}: '
        f'{item["location"]} - {item["body_start"]}'
    )

print("\n===== OUTPUT FILES =====")

print("Cleaned data:", OUTPUT_PATH)
print("Cleaning log:", LOG_PATH)
