
from pathlib import Path
import pandas as pd

# ==========================================
# 1. ĐỌC DỮ LIỆU
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FILE_PATH = PROJECT_ROOT / "data" / "raw" / "raw_documents.csv"

df = pd.read_csv(FILE_PATH, encoding="utf-8-sig")

print("Total documents:", len(df))


# ==========================================
# 2. KIỂM TRA NHIỄU TRONG BÀI BÁO
# ==========================================

patterns = {
    "image_credit": r"Ảnh\s*:",
    "video_credit": r"Video\s*:",
    "video_prompt": r"XEM VIDEO",
    "website": r"Website\s*:",
    "source_credit": r"Nguồn\s*:",
}

for name, pattern in patterns.items():

    matched = df[
        df["content"].str.contains(
            pattern,
            case=False,
            na=False,
            regex=True
        )
    ]

    print(f"\n===== {name.upper()} =====")
    print("Số bài tìm thấy:", len(matched))

    for _, row in matched.head(5).iterrows():
        print("\nID:", row["id"])
        print("TITLE:", row["title"])


# ==========================================
# 3. KIỂM TRA PHẦN CUỐI BÀI BÁO
# ==========================================

print("\n===== ARTICLE ENDING =====")

for _, row in df.head(10).iterrows():

    content = str(row["content"]).strip()

    print("\nID:", row["id"])
    print("ENDING:", content[-200:])


# ==========================================
# 4. KIỂM TRA DÒNG CUỐI CÓ THỂ LÀ TÊN TÁC GIẢ
# ==========================================

print("\n===== POSSIBLE AUTHOR BYLINES =====")

for _, row in df.iterrows():

    content = str(row["content"]).strip()

    if not content:
        continue

    last_line = content.splitlines()[-1].strip()

    if 2 <= len(last_line.split()) <= 5 and len(last_line) <= 50:

        print(f'{row["id"]}: {last_line}')


# ==========================================
# 5. KIỂM TRA DATELINE / ĐỊA DANH ĐẦU BÀI
# ==========================================

print("\n===== ARTICLE OPENING / POSSIBLE DATELINE =====")

START_INDEX = 120
REVIEW_LIMIT = 30

sample_df = df.iloc[
    START_INDEX:START_INDEX + REVIEW_LIMIT
]

for _, row in sample_df.iterrows():

    content = str(row["content"]).strip()

    print("\nID:", row["id"])
    print("TITLE:", row["title"])
    print("OPENING:", content[:180])
    print("-" * 80)
