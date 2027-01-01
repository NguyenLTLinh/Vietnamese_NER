"""Quick CLI demo running Vietnamese NER on sample news sentences."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import format_result, load_predictor, predict_text


SAMPLE_SENTENCES = [
    "Sáng nay, TS. Nguyễn Minh Khoa từ VNU-HCM gặp đại diện công ty Zorvatek tại TP.HCM để bàn về dự án BioNex-27..",
    "Đội tuyển Việt Nam có chuyến tập huấn tại Hàn Quốc trước khi gặp Nhật Bản.",
    "Bà Trần Thị Lan, đại diện Vietnam Airlines, phát biểu tại hội nghị ở Hà Nội.",
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    model, vocab, device = load_predictor()
    print(f"Đã tải mô hình BiLSTM-CRF trên thiết bị: {device}\n")
    for idx, sentence in enumerate(SAMPLE_SENTENCES, start=1):
        print(f"=== Ví dụ {idx} ===")
        result = predict_text(sentence, model, vocab, device)
        print(format_result(result))
        print()


if __name__ == "__main__":
    main()
