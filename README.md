# Vietnamese NER — Word2Vec + BiLSTM-CRF

Hệ thống nhận dạng thực thể có tên tiếng Việt (Named Entity Recognition) cho 3 lớp thực thể: **`PER`** (người), **`ORG`** (tổ chức), **`LOC`** (địa điểm) theo lược đồ gán nhãn **BIO** (`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`), sử dụng **Word2Vec (Skip-gram)** kết hợp **BiLSTM hai chiều + Linear-chain CRF**.

---

## Cấu trúc dự án

```text
Vietnamese_NER-main/
├── data/
│   ├── raw/raw_documents.csv                  # 194 bài báo gốc (160 cũ + 34 bài VietnamPlus mới)
│   ├── processed/                             # Dữ liệu làm sạch, tách câu, tách token, corpus W2V, NPZ
│   ├── annotation/ner_annotation_labeled.csv  # 160.713 dòng token có nhãn BIO
│   └── splits/document_splits.csv             # Chia train/valid/test theo document_id (128/16/50)
├── models/
│   ├── word2vec.model, word2vec.kv            # Word2Vec Skip-gram (100 chiều, min_count=2)
│   ├── vocab.json                             # 3.202 token (<PAD>=0, <UNK>=1 + 3.200 từ NFC)
│   ├── label_mapping.json                     # 7 nhãn BIO cố định (0..6)
│   ├── embedding_matrix.npy                   # Ma trận embedding [3202, 100], float32
│   └── best_model.pt                          # Checkpoint BiLSTM-CRF tốt nhất theo Valid F1
├── src/
│   ├── crawl.py                               # Thu thập bài báo từ 5 trang tin (RSS + nội dung) ra raw_documents.csv
│   ├── finetune_electra.py                    # Hỗ trợ gán nhãn bán tự động (fine-tune ELECTRA trên bài đã gán tay)
│   ├── preprocessing/
│   │   ├── clean_documents.py                 # Bước 1: Làm sạch văn bản thô & chuẩn hóa Unicode NFC
│   │   ├── split_sentences.py                 # Bước 2: Tách câu (Underthesea) + bảo vệ URL/viết tắt + kiểm định
│   │   ├── tokenize_sentences.py              # Bước 3: Tách token thống nhất (NFC) & xuất bảng gán nhãn BIO
│   │   ├── prepare_w2v_corpus.py              # Bước 4: Chia split theo document_id & xuất corpus W2V (chỉ train)
│   │   └── train_word2vec.py                  # Bước 5: Huấn luyện Word2Vec & xuất báo cáo đánh giá
│   ├── models/
│   │   ├── build_vocab.py                     # Xây dựng vocab.json & label_mapping.json
│   │   ├── build_embedding_matrix.py          # Tạo embedding_matrix.npy
│   │   ├── prepare_ner_data.py                # Đóng gói ner_sequences.npz & thống kê OOV
│   │   ├── crf.py                             # Linear-chain CRF có ràng buộc BIO & Viterbi
│   │   ├── model.py                           # BiLSTMTagger & BiLSTMCRF
│   │   ├── train.py                           # Huấn luyện / đánh giá (--eval-only)
│   │   ├── compare_baselines.py               # Đối chứng BiLSTM (no CRF) vs BiLSTM-CRF
│   │   └── error_analysis.py                  # Phân tích lỗi & ma trận nhầm lẫn BIO
│   └── predict.py                             # Suy luận NER trên câu/file văn bản mới
├── demo/run_demo.py                           # Demo nhanh với câu tin tức tiếng Việt
├── report/summary_report.md                   # Báo cáo tổng kết kỹ thuật & thực nghiệm
├── results/                                   # Log kết quả, báo cáo W2V, audit, ablation, phân tích lỗi
├── tests/                                     # Unit test (prepare_ner_data, model, predict)
└── requirements.txt
```

---

## Cài đặt

```powershell
python -m pip install -r requirements.txt
```

*(Các phiên bản đã kiểm thử: Python 3.12, PyTorch 2.14.1+cu130, NumPy 2.5.3, Gensim 4.4.0, Underthesea 9.5.0.)*

---

## Hướng dẫn chạy

### 1. Chạy toàn bộ unit test
```powershell
python tests\test_prepare_ner_data.py -v
python tests\test_model.py -v
python tests\test_predict.py -v
```

### Chia dữ liệu

Tập test hiện cố định 50 bài. Chạy:

```powershell
python src\preprocessing\prepare_w2v_corpus.py
```

script sẽ đọc và bảo toàn `data/splits/document_splits.csv`, không tự thay split bằng tỷ lệ 80/10/10. Chỉ khi cần tạo lại manifest mới, dùng:

```powershell
python src\preprocessing\prepare_w2v_corpus.py --recreate-splits --train-document-count 128 --valid-document-count 16 --test-document-count 50
```

### 2. Chạy demo & suy luận văn bản mới
```powershell
python demo\run_demo.py
python src\predict.py --text "Ông Nguyễn Văn Ngọc làm việc với UBND TP.HCM tại Phú Quốc."
python src\predict.py --text "Đội tuyển Việt Nam gặp Hàn Quốc." --json
```

### 3. Đánh giá checkpoint hiện có / Huấn luyện lại
```powershell
python src\models\train.py --eval-only
python src\models\train.py --epochs 30 --batch-size 32 --lr 0.001 --hidden-size 128 --dropout 0.5
```

### 4. Phân tích lỗi & so sánh baseline
```powershell
python src\models\error_analysis.py
python src\models\compare_baselines.py
```

### 5. Thu thập dữ liệu, hỗ trợ gán nhãn & tái tạo pipeline Word2Vec → dữ liệu NER
```powershell
# (Tùy chọn) Thu thập bài báo từ 5 nguồn tin (VnExpress, Tuoi Tre, Thanh Nien, Dan Tri, VietnamNet)
python src\crawl.py --source all --max-per-source 32 --output data\raw\raw_documents.csv

# (Tùy chọn) Tiền xử lý từ raw_documents.csv -> segmented -> tokenized (+ xuất bảng gán nhãn)
python src\preprocessing\clean_documents.py data\raw\raw_documents.csv --output-dir data\processed
python src\preprocessing\split_sentences.py
python src\preprocessing\tokenize_sentences.py --annotation-output data\annotation\ner_annotation.csv

# (Tùy chọn) Hỗ trợ gán nhãn bán tự động bằng ELECTRA cho các bài chưa có nhãn trong CSV
python src\finetune_electra.py --input data\annotation\ner_annotation.csv

# Tái tạo pipeline Word2Vec -> vocab -> embedding -> tensor NER
python src\preprocessing\tokenize_sentences.py
python src\preprocessing\prepare_w2v_corpus.py
python src\preprocessing\train_word2vec.py
python src\models\build_vocab.py
python src\models\build_embedding_matrix.py
python src\models\prepare_ner_data.py
```

---

## Kết quả baseline gốc (chạy trên 16 bài test ban đầu: 361 câu, 560 thực thể)

> Tập test hiện đã được mở rộng lên 50 bài. Bảng dưới đây là kết quả của phiên baseline trước khi mở rộng, chưa tái đánh giá lại trên 50 bài test mới.

| Mô hình | Valid F1 | Test F1 | PER F1 | ORG F1 | LOC F1 | Lỗi BIO |
|---|---:|---:|---:|---:|---:|---:|
| Word2Vec + BiLSTM (không CRF) | 0.4986 | 0.6288 | 0.5914 | 0.5280 | 0.7262 | 53 |
| **Word2Vec + BiLSTM-CRF** | **0.5844** | **0.7086** | **0.6912** | **0.5879** | **0.8017** | **0** |

Chi tiết đầy đủ xem tại [report/summary_report.md](report/summary_report.md), [results/error_analysis.md](results/error_analysis.md) và [results/priority3_data_audit.md](results/priority3_data_audit.md).
