from pathlib import Path
import pandas as pd

# Xác định thư mục gốc của project
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Đường dẫn dữ liệu thô
file_path = PROJECT_ROOT / "data" / "raw" / "raw_documents.csv"

# Đọc dữ liệu
df = pd.read_csv(file_path, encoding="utf-8-sig")

# Kiểm tra tổng quan
print("===== DATASET SHAPE =====")
print(df.shape)

print("\n===== DATASET INFO =====")
df.info()

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DUPLICATE ID =====")
print(df["id"].duplicated().sum())

print("\n===== DUPLICATE URL =====")
print(df["url"].duplicated().sum())

print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== EMPTY CONTENT =====")
print(df["content"].isna().sum())
# ===== CONTENT QUALITY INSPECTION =====

print("\n===== CONTENT LENGTH =====")
print("Shortest:", df["content"].str.len().min())
print("Longest:", df["content"].str.len().max())
print("Average:", df["content"].str.len().mean())

print("\n===== EMPTY OR WHITESPACE CONTENT =====")
empty_content = df["content"].str.strip().eq("").sum()
print(empty_content)

print("\n===== DUPLICATE CONTENT =====")
print(df["content"].duplicated().sum())

print("\n===== SAMPLE ARTICLES =====")

for _, row in df.head(3).iterrows():
    print("\n" + "=" * 60)
    print("ID:", row["id"])
    print("TITLE:", row["title"])
    print("CONTENT:")
    print(row["content"][:1500])