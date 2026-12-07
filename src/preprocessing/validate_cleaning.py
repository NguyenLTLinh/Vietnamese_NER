
from pathlib import Path
import pandas as pd

# 1. Xác định đường dẫn
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "raw_documents.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_documents.csv"
LOG_PATH = PROJECT_ROOT / "data" / "processed" / "cleaning_log.csv"

# 2. Đọc dữ liệu
raw_df = pd.read_csv(RAW_PATH, encoding="utf-8-sig")
clean_df = pd.read_csv(CLEAN_PATH, encoding="utf-8-sig")
log_df = pd.read_csv(LOG_PATH, encoding="utf-8-sig")

# 3. Kiểm tra số lượng bài báo
print("===== DOCUMENT COUNT =====")
print("Raw:", len(raw_df))
print("Cleaned:", len(clean_df))

# 4. Kiểm tra ID
print("\n===== ID VALIDATION =====")
print("Missing IDs:", clean_df["id"].isna().sum())
print("Duplicate IDs:", clean_df["id"].duplicated().sum())

# 5. Kiểm tra nội dung
print("\n===== CONTENT VALIDATION =====")
print("Missing content:", clean_df["content"].isna().sum())
print(
    "Empty content:",
    clean_df["content"].fillna("").str.strip().eq("").sum()
)

# 6. Kiểm tra các từ khóa nhiễu còn sót
patterns = {
    "Ảnh:": r"Ảnh\s*:",
    "Video:": r"Video\s*:",
    "XEM VIDEO": r"XEM VIDEO",
    "Website:": r"Website\s*:",
}

print("\n===== REMAINING NOISE =====")

for name, pattern in patterns.items():
    count = clean_df["content"].str.contains(
        pattern,
        case=False,
        na=False,
        regex=True
    ).sum()

    print(f"{name}: {count}")

# 7. Kiểm tra nhật ký
print("\n===== CLEANING LOG =====")
print("Total removed fragments:", len(log_df))
print("\nRemoval reasons:")
print(log_df["reason"].value_counts())

# 8. Kiểm tra word_count
print("\n===== WORD COUNT VALIDATION =====")
expected = clean_df["content"].str.split().str.len()
mismatch = (clean_df["word_count"] != expected).sum()

print("Incorrect word_count:", mismatch)

# 9. So sánh metadata
print("\n===== METADATA VALIDATION =====")
print("Title changed:", (raw_df["title"].values != clean_df["title"].values).sum())
print("URL changed:", (raw_df["url"].values != clean_df["url"].values).sum())
print("\n===== REMAINING XEM VIDEO =====")

# Chỉ kiểm tra dòng bắt đầu bằng XEM VIDEO
remaining_video_prompt = clean_df[
    clean_df["content"].str.contains(
        r"(?im)^\s*XEM VIDEO\s*$",
        regex=True,
        na=False
    )
]

print("Remaining standalone video prompts:", len(remaining_video_prompt))


for _, row in remaining_video_prompt.iterrows():
    print("ID:", row["id"])
    print("Content:")
    print(row["content"])
    print("-" * 80)