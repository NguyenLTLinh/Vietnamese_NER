# Vietnamese NER — Word2Vec + BiLSTM-CRF

Hệ thống nhận dạng thực thể có tên tiếng Việt (Named Entity Recognition) cho 3 lớp thực thể: **`PER`** (người), **`ORG`** (tổ chức), **`LOC`** (địa điểm) theo lược đồ gán nhãn **BIO** (`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`), sử dụng **Word2Vec (Skip-gram)** kết hợp **BiLSTM hai chiều + Linear-chain CRF**.

---

## Cấu trúc dự án

```text
Vietnamese_NER-main/
├── data/
│   ├── raw/raw_documents.csv                              # 194 bài báo gốc (160 ban đầu + 34 bài test mới)
│   ├── processed/                                         # 5 file: cleaned, segmented, tokenized, corpus_w2v.txt, ner_sequences.npz
│   ├── annotation/
│   │   ├── ner_annotation.csv                             # Bảng token chưa gán nhãn (194 bài)
│   │   ├── ner_annotation_gold.csv                        # 40 bài gán tay chuẩn (1..40) + 154 bài trống
│   │   └── ner_annotation_prelabeled_electra.csv          # 194 bài có đủ nhãn BIO (4.104 câu, 136.641 token, 0 lỗi BIO)
│   └── splits/document_splits.csv                         # Chia theo document_id: 128 train / 16 valid / 50 test
├── models/
│   ├── word2vec.model, word2vec.kv                        # Word2Vec Skip-gram (100 chiều, min_count=2, chỉ train trên 128 bài)
│   ├── vocab.json                                         # 3.202 token (<PAD>=0, <UNK>=1 + 3.200 từ NFC)
│   ├── label_mapping.json                                 # 7 nhãn BIO cố định (0..6)
│   ├── embedding_matrix.npy                               # Ma trận embedding [3202, 100], float32
│   └── best_model.pt                                      # Checkpoint BiLSTM-CRF tốt nhất theo Valid F1
├── src/
│   ├── annotated/
│   │   └── finetune_electra.py                            # Fine-tune ELECTRA trên 40 bài gold để hỗ trợ gán nhãn bán tự động
│   ├── preprocessing/
│   │   ├── crawl.py                                       # Thu thập bài báo từ 5 trang tin (RSS + nội dung) ra CSV 9 cột
│   │   ├── clean_documents.py                             # Bước 1: Làm sạch văn bản thô & chuẩn hóa Unicode NFC
│   │   ├── split_sentences.py                             # Bước 2: Tách câu (Underthesea) + bảo vệ URL/viết tắt + kiểm định
│   │   ├── tokenize_sentences.py                          # Bước 3: Tách token thống nhất (NFC) & xuất bảng gán nhãn BIO
│   │   ├── prepare_w2v_corpus.py                          # Bước 4: Chia split theo document_id & xuất corpus W2V (chỉ train)
│   │   └── train_word2vec.py                              # Bước 5: Huấn luyện Word2Vec & xuất báo cáo đánh giá
│   ├── models/
│   │   ├── crf.py                                         # Linear-chain CRF có ràng buộc BIO & Viterbi
│   │   ├── model.py                                       # BiLSTMTagger & BiLSTMCRF
│   │   ├── prepare_ner_data.py                            # Dựng vocab, embedding_matrix & đóng gói ner_sequences.npz
│   │   ├── train.py                                       # Huấn luyện / đánh giá (--eval-only)
│   │   └── evaluate.py                                    # Thống kê nhãn theo tập, phân tích lỗi & đối chứng BiLSTM vs BiLSTM-CRF
│   └── predict.py                                         # Suy luận NER trên câu/file văn bản mới
├── demo/run_demo.py                                       # Demo nhanh với câu tin tức tiếng Việt
├── report/summary_report.md                               # Báo cáo tổng kết kỹ thuật & thực nghiệm
├── results/
│   ├── word2vec_report.txt                                # Báo cáo huấn luyện & kiểm tra Word2Vec
│   ├── train_results.json                                 # Kết quả huấn luyện BiLSTM-CRF (history, Valid/Test F1)
│   ├── baseline_comparison.json                           # Đối chứng BiLSTM (không CRF) vs BiLSTM-CRF trên 50 bài test
│   └── error_analysis.md                                  # Thống kê nhãn theo tập, phân tích lỗi & ma trận nhầm lẫn 7x7
├── tests/                                                 # Unit test (prepare_ner_data, model, predict)
└── requirements.txt
```

---

## Cài đặt

```powershell
python -m pip install -r requirements.txt
```

*(Các phiên bản đã kiểm thử: Python 3.12, PyTorch 2.14.1+cu130, NumPy 2.5.3, Gensim 4.4.0, Underthesea 9.5.0, Requests, Pandas, Transformers, Seqeval.)*

---

## Hướng dẫn chạy

### 1. Chạy toàn bộ unit test
```powershell
python tests\test_prepare_ner_data.py -v
python tests\test_model.py -v
python tests\test_predict.py -v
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

### 4. Thống kê nhãn, phân tích lỗi & so sánh baseline
```powershell
python src\models\evaluate.py                 # chạy cả thống kê/phân tích lỗi và đối chứng BiLSTM vs BiLSTM-CRF
python src\models\evaluate.py --stats-only    # chỉ in nhanh bảng thống kê nhãn theo từng tập (không cần load model)
python src\models\evaluate.py --error-only    # chỉ xuất results/error_analysis.md
python src\models\evaluate.py --baseline-only # chỉ xuất results/baseline_comparison.json
```

### 5. Thu thập dữ liệu, bảo toàn split 50 bài test & tái tạo pipeline
```powershell
# (Tùy chọn) Thu thập bài báo mới tránh trùng URL/tiêu đề với raw_documents.csv
python src\preprocessing\crawl.py --source all --existing data\raw\raw_documents.csv --output data\raw\new_articles.csv --target-new 34

# (Tùy chọn) Tiền xử lý -> tách câu -> tách token (+ bảng gán nhãn BIO)
python src\preprocessing\clean_documents.py data\raw\raw_documents.csv --output-dir data\processed
python src\preprocessing\split_sentences.py
python src\preprocessing\tokenize_sentences.py --annotation-output data\annotation\ner_annotation.csv

# Tạo corpus Word2V (mặc định đọc và bảo toàn data/splits/document_splits.csv với 50 bài test)
python src\preprocessing\prepare_w2v_corpus.py
# Chỉ tạo lại split mới khi thực sự cần:
# python src\preprocessing\prepare_w2v_corpus.py --recreate-splits --train-document-count 128 --valid-document-count 16 --test-document-count 50

# (Tùy chọn) Hỗ trợ gán nhãn bán tự động bằng ELECTRA trên các bài chưa gán
python src\annotated\finetune_electra.py --input data\annotation\ner_annotation_gold.csv

# Tái tạo dữ liệu NER (Word2Vec -> vocab/embedding -> ner_sequences.npz)
python src\preprocessing\train_word2vec.py
python src\models\prepare_ner_data.py --build-embeddings
```

---

## Thống kê phân bố nhãn theo từng tập (194 bài: 128 / 16 / 50)

### Mức thực thể (Entity-level)
| Tập | Số bài | Số câu | PER | ORG | LOC | Tổng thực thể | % PER | % ORG | % LOC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 128 | 3.050 | 1.287 | 1.158 | 1.400 | 3.845 | 33.5% | 30.1% | 36.4% |
| `valid` | 16 | 357 | 182 | 165 | 116 | 463 | 39.3% | 35.6% | 25.1% |
| `test` | 50 | 692 | 263 | 375 | 380 | 1.018 | 25.8% | 36.8% | 37.3% |
| **Tổng** | **194** | **4.099** | **1.732** | **1.698** | **1.896** | **5.326** | **32.5%** | **31.9%** | **35.6%** |

### Mức token BIO (Token-level)
| Tập | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC | Tổng token | Tỷ lệ token thực thể |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 91.147 | 1.287 | 1.203 | 1.158 | 3.134 | 1.400 | 1.433 | 100.762 | 9.54% |
| `valid` | 10.513 | 182 | 158 | 165 | 340 | 116 | 106 | 11.580 | 9.21% |
| `test` | 21.548 | 263 | 263 | 375 | 884 | 380 | 412 | 24.125 | 10.68% |
| **Tổng** | **123.208** | **1.732** | **1.624** | **1.698** | **4.358** | **1.896** | **1.951** | **136.467** | **9.72%** |

---

## Kết quả chính trên tập `test` mở rộng (50 bài, 692 câu, 1.018 thực thể)

### Trạng thái gold test mở rộng

- 34 bài bổ sung được gán bằng quy trình ELECTRA và đã gộp vào annotation tổng hợp.
- Tensor test sau lọc annotation/segmentation có đúng `50` document và `692` câu tương ứng phiên bản upstream hiện tại.
- Candidate hiện nằm trong `data/annotation/ner_annotation_gold.csv` và `ner_annotation_labeled.csv`.
- Candidate cần rà thủ công theo guideline trước khi tuyên bố là gold test hoàn toàn.

## Kết quả đánh giá trên các tập `train` / `valid` / `test` (`Word2Vec + BiLSTM-CRF`, epoch 9)

| Tập | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` (128 bài) | 0.9480 | 0.9475 | **0.9477** | 0.9691 | 0.9290 | 0.9433 | 3.845 |
| `valid` (16 bài) | 0.6340 | 0.5724 | **0.6016** | 0.6845 | 0.4963 | 0.6036 | 463 |
| `test` (50 bài) | 0.6955 | 0.6709 | **0.6830** | 0.6513 | 0.6017 | 0.7788 | 1.018 |

## Kết quả chính trên tập `test` mở rộng (50 bài)

| Mô hình | Valid F1 | Test F1 | PER F1 | ORG F1 | LOC F1 | Lỗi BIO |
|---|---:|---:|---:|---:|---:|---:|
| Word2Vec + BiLSTM (không CRF) | 0.5235 | 0.5979 | 0.6008 | 0.4858 | 0.7015 | 120 |
| **Word2Vec + BiLSTM-CRF** | **0.6016** | **0.6830** | **0.6513** | **0.6017** | **0.7788** | **0** |

Chi tiết đầy đủ xem tại [report/summary_report.md](report/summary_report.md) và [results/error_analysis.md](results/error_analysis.md).
