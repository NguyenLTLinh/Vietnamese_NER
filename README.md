# Vietnamese NER — Word2Vec + BiLSTM-CRF

Hệ thống nhận dạng thực thể có tên tiếng Việt (Named Entity Recognition) cho 3 lớp thực thể: **`PER`** (người), **`ORG`** (tổ chức), **`LOC`** (địa điểm) theo lược đồ gán nhãn **BIO** (`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`), sử dụng **Word2Vec (Skip-gram)** kết hợp **BiLSTM hai chiều + Linear-chain CRF**.

---

## Cấu trúc dự án

```text
Vietnamese_NER-main/
├── data/
│   ├── raw/raw_documents.csv                              # 194 bài báo gốc (160 ban đầu + 34 bài test mới)
│   ├── processed/                                         # cleaned, segmented, tokenized, corpus_w2v.txt, ner_sequences.{npz,json}
│   ├── annotation/
│   │   ├── ner_annotation.csv                             # Bảng token chưa gán nhãn (194 bài)
│   │   ├── ner_annotation_gold_dataset.csv                # 40 bài gán tay chuẩn (1..40, 29.395 token, 0 lỗi BIO)
│   │   ├── ner_annotation_prelabeled_electra.csv          # 194 bài gán nháp bằng ELECTRA (giữ nguyên để đối chiếu)
│   │   └── ner_annotation_corrected.csv                   # 194 bài chính thức (160 bài đã rà soát + 34 bài test mới, 136.641 token, 0 lỗi BIO)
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
python src\annotated\finetune_electra.py --input data\annotation\ner_annotation_gold_dataset.csv

# Tái tạo dữ liệu NER từ ner_annotation_corrected.csv (Word2Vec -> vocab/embedding -> ner_sequences.npz)
python src\preprocessing\train_word2vec.py
python src\models\prepare_ner_data.py --build-embeddings --stats-output data\processed\ner_sequences.json
```

---

## Thống kê phân bố nhãn theo từng tập (194 bài: 128 / 16 / 50)

### Mức thực thể (Entity-level)
| Tập | Số bài | Số câu | PER | ORG | LOC | Tổng thực thể | % PER | % ORG | % LOC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 128 | 3.050 | 1.279 | 1.143 | 1.391 | 3.813 | 33.5% | 30.0% | 36.5% |
| `valid` | 16 | 357 | 181 | 162 | 116 | 459 | 39.4% | 35.3% | 25.3% |
| `test` | 50 | 692 | 263 | 384 | 373 | 1.020 | 25.8% | 37.6% | 36.6% |
| **Tổng** | **194** | **4.099** | **1.723** | **1.689** | **1.880** | **5.292** | **32.6%** | **31.9%** | **35.5%** |

### Mức token BIO (Token-level)
| Tập | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC | Tổng token | Tỷ lệ token thực thể |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 91.253 | 1.279 | 1.200 | 1.143 | 3.082 | 1.391 | 1.414 | 100.762 | 9.44% |
| `valid` | 10.536 | 181 | 158 | 162 | 323 | 116 | 104 | 11.580 | 9.02% |
| `test` | 21.542 | 263 | 263 | 384 | 890 | 373 | 410 | 24.125 | 10.71% |
| **Tổng** | **123.331** | **1.723** | **1.621** | **1.689** | **4.295** | **1.880** | **1.928** | **136.467** | **9.63%** |

---

## Trạng thái dữ liệu gán nhãn hợp nhất (`ner_annotation_corrected.csv`)

- Bộ dữ liệu huấn luyện & đánh giá chính thức lưu tại `data/annotation/ner_annotation_corrected.csv` (**194 bài**, `4.104` câu gốc → `4.099` câu khớp `segmented_documents.csv`, `136.641` token, **`0` lỗi BIO**), gộp từ **160 bài đầu (`1..160`) đã rà soát hiệu chỉnh** và **34 bài test mới (`161..194`)**.
- File `data/annotation/ner_annotation_gold_dataset.csv` lưu riêng **40 bài gán tay gốc (`1..40`)** và `data/annotation/ner_annotation_prelabeled_electra.csv` được giữ nguyên làm mốc đối chiếu trước hiệu chỉnh.

## Kết quả đánh giá trên các tập `train` / `valid` / `test` (`Word2Vec + BiLSTM-CRF`, epoch 10)

| Tập | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` (128 bài) | 0.9714 | 0.9541 | **0.9627** | 0.9744 | 0.9471 | 0.9646 | 3.813 |
| `valid` (16 bài) | 0.7060 | 0.5599 | **0.6245** | 0.7091 | 0.5040 | 0.6337 | 459 |
| `test` (50 bài) | 0.7595 | 0.6657 | **0.7095** | 0.6801 | 0.6191 | 0.8184 | 1.020 |

## Đối chứng trên tập `test` mở rộng (50 bài, 692 câu, 1.020 thực thể)

| Mô hình | Valid F1 | Test F1 | PER F1 | ORG F1 | LOC F1 | Lỗi BIO |
|---|---:|---:|---:|---:|---:|---:|
| Word2Vec + BiLSTM (không CRF) | 0.5254 | 0.6103 | 0.5927 | 0.4968 | 0.7313 | 166 |
| **Word2Vec + BiLSTM-CRF** | **0.6245** | **0.7095** | **0.6801** | **0.6191** | **0.8184** | **0** |

Chi tiết đầy đủ xem tại [report/summary_report.md](report/summary_report.md) và [results/error_analysis.md](results/error_analysis.md).
