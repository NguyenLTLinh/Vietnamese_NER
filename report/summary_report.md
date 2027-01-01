# Báo cáo tổng kết dự án Vietnamese NER (Word2Vec + BiLSTM-CRF)

## 1. Mục tiêu và phạm vi
- Bài toán: Nhận dạng thực thể có tên tiếng Việt (Named Entity Recognition) theo lược đồ **BIO**.
- 3 loại thực thể mục tiêu: **`PER`** (người), **`ORG`** (tổ chức), **`LOC`** (địa điểm) — tổng cộng 7 nhãn (`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`).
- Kiến trúc chính: **Word2Vec (Skip-gram, 100 chiều)** + **BiLSTM hai chiều (`hidden_size=128`)** + **Linear-chain CRF** (có ràng buộc BIO hợp lệ và giải mã Viterbi).

## 2. Dữ liệu, mở rộng tập test lên 50 bài và tiền xử lý
- Nguồn dữ liệu: `194` bài báo tiếng Việt (`194` URL duy nhất, gồm `160` bài ban đầu + `34` bài báo mới ID `161..194` thu thập bổ sung qua `src/preprocessing/crawl.py` từ Thanh Niên và Tuổi Trẻ trên 9 chuyên mục, 0 trùng URL/tiêu đề) → `4.131` câu trong `segmented_documents.csv`.
- Quy trình gán nhãn BIO (`data/annotation/`):
  - `40` bài gán tay chuẩn (`1..40`, lưu tại `ner_annotation_gold_dataset.csv`).
  - Fine-tune `NlpHUST/ner-vietnamese-electra-base` bằng `src/annotated/finetune_electra.py` trên 40 bài chuẩn (`F1 dev = 0.918`: PER `1.000`, LOC `0.905`, ORG `0.852`) để gán nhãn bán tự động (`ner_annotation_prelabeled_electra.csv`, giữ nguyên để đối chiếu).
  - Rà soát hiệu chỉnh `160` bài đầu (`1..160`, sửa `411` nhãn trên `164` câu) và gộp cùng `34` bài test mới (`161..194`) thành bộ dữ liệu chính thức `data/annotation/ner_annotation_corrected.csv` (`194` bài, `136.641` token, **`0` lỗi BIO**).
- Chia tập theo `document_id` (giữ nguyên `128 train / 16 valid`, bổ sung `34` bài mới vào `test` → **`50` bài test**, **0 câu trùng chéo tập** và **0 rò rỉ dữ liệu**; `prepare_w2v_corpus.py` mặc định đọc và khóa bảo toàn `data/splits/document_splits.csv` để tránh vô tình ghi đè):
  - `train`: 128 bài (`3.050` câu, `100.762` token, `3.813` thực thể)
  - `valid`: 16 bài (`357` câu, `11.580` token, `459` thực thể)
  - `test`: 50 bài (`692` câu, `24.125` token, `1.020` thực thể)
- Chuẩn hóa & tách token thống nhất (`src/preprocessing/tokenize_sentences.py`):
  - Chuẩn hóa **Unicode NFC** toàn bộ dữ liệu (0 token NFD trong vocab).
  - Tách rời dấu câu xung quanh nhưng giữ nguyên ngày tháng (`3/12`, `12-13/12`), số (`186.000`, `1,5`), viết tắt có dấu chấm (`TP.HCM`, `TS.BS`), chữ cái đầu tên người (`H.`, `Đ.`), viết tắt có gạch nối (`PGS-TS-BS`) và đơn vị (`đồng/lượng`).
  - Vocabulary Word2Vec huấn luyện **chỉ trên 128 bài `train`** (`100.695` token, `min_count=2`, `vector_size=100`, `window=5`, `epochs=20`, `sg=1`): **3.200 từ** (+ `<PAD>=0`, `<UNK>=1`).

## 3. Thống kê phân bố loại nhãn theo từng tập

*(Xác minh nhanh bằng code: `python src/models/evaluate.py --stats-only` hoặc tái tạo toàn bộ báo cáo bằng `python src/models/evaluate.py --error-only`.)*

### 3.1. Mức thực thể (Entity-level)
| Tập | Số bài | Số câu | PER | ORG | LOC | Tổng thực thể | % PER | % ORG | % LOC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 128 | 3.050 | 1.279 | 1.143 | 1.391 | 3.813 | 33.5% | 30.0% | 36.5% |
| `valid` | 16 | 357 | 181 | 162 | 116 | 459 | 39.4% | 35.3% | 25.3% |
| `test` | 50 | 692 | 263 | 384 | 373 | 1.020 | 25.8% | 37.6% | 36.6% |
| **Tổng** | **194** | **4.099** | **1.723** | **1.689** | **1.880** | **5.292** | **32.6%** | **31.9%** | **35.5%** |

### 3.2. Mức token BIO (Token-level)
| Tập | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC | Tổng token | Tỷ lệ token thực thể |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 91.253 | 1.279 | 1.200 | 1.143 | 3.082 | 1.391 | 1.414 | 100.762 | 9.44% |
| `valid` | 10.536 | 181 | 158 | 162 | 323 | 116 | 104 | 11.580 | 9.02% |
| `test` | 21.542 | 263 | 263 | 384 | 890 | 373 | 410 | 24.125 | 10.71% |
| **Tổng** | **123.331** | **1.723** | **1.621** | **1.689** | **4.295** | **1.880** | **1.928** | **136.467** | **9.63%** |

## 4. Quá trình hoàn thiện kỹ thuật
1. **Sửa lỗi tái lập & kiểm thử**: sửa `hidden_dim` → `hidden_size` trong `train.py`, đồng bộ `dropout=0.5`, lưu `"config"`, thêm `weights_only=True`, sửa import trong `tests/test_model.py`, tối ưu `crf.py` chỉ validate đường BIO 1 lần/batch.
2. **Chuẩn hóa NFC & giảm OOV**: thống nhất tokenizer NFC cho cả Word2Vec, dữ liệu NER và `predict.py`; loại bỏ hoàn toàn 121 token NFD và ~1.270 token rác dính dấu câu khỏi vocab (`4.276` → `3.200` từ sạch).
3. **Tinh gọn kiến trúc repo & khóa bảo toàn split**:
   - `src/preprocessing/`: thu gọn 11 file → 5 file chính (`clean_documents.py`, `split_sentences.py`, `tokenize_sentences.py`, `prepare_w2v_corpus.py`, `train_word2vec.py`) + `crawl.py`; khóa bảo toàn `document_splits.csv` (128/16/50) kèm unit test.
   - `src/models/`: thu gọn 8 file → 5 file (`crf.py`, `model.py`, `prepare_ner_data.py`, `train.py`, `evaluate.py` có cờ `--stats-only`).
   - `data/processed/`: giữ đúng 5 file cốt lõi; `results/`: giữ đúng 4 file đánh giá cốt lõi.
4. **Mở rộng tập test 16 → 50 bài & hiệu chỉnh nhãn**: thu thập thêm 34 bài báo sạch (ID `161..194`), tách câu đạt Validation PASS (`331` câu, `0` mảnh vỡ URL), gán nhãn bằng ELECTRA fine-tune trên 40 bài gold (`ner_annotation_prelabeled_electra.csv`), rà soát hiệu chỉnh 160 bài đầu và hợp nhất thành `ner_annotation_corrected.csv` (194 bài, `0` lỗi BIO) rồi huấn luyện và đánh giá lại toàn bộ trên tập test 50 bài (`1.020` thực thể).

## 5. Kết quả thực nghiệm trên tập `train`, `valid` và `test`

### 5.1. Tổng hợp đánh giá `BiLSTM-CRF` trên cả 3 tập (epoch tốt nhất = 10)
| Tập | Số bài | Số câu | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 128 | 3.050 | 0.9714 | 0.9541 | **0.9627** | 0.9744 | 0.9471 | 0.9646 | 3.813 |
| `valid` | 16 | 357 | 0.7060 | 0.5599 | **0.6245** | 0.7091 | 0.5040 | 0.6337 | 459 |
| `test` | 50 | 692 | 0.7595 | 0.6657 | **0.7095** | 0.6801 | 0.6191 | 0.8184 | 1.020 |

### 5.2. Chi tiết theo từng loại thực thể trên `train` (128 bài) và `test` (50 bài)
| Tập | Loại thực thể | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| `train` | `PER` | 0.9810 | 0.9679 | 0.9744 | 1.279 |
| `train` | `ORG` | 0.9629 | 0.9318 | 0.9471 | 1.143 |
| `train` | `LOC` | 0.9695 | 0.9597 | 0.9646 | 1.391 |
| `train` | **ALL** | **0.9714** | **0.9541** | **0.9627** | **3.813** |
| `test` | `PER` | 0.7222 | 0.6426 | 0.6801 | 263 |
| `test` | `ORG` | 0.6845 | 0.5651 | 0.6191 | 384 |
| `test` | `LOC` | 0.8542 | 0.7855 | 0.8184 | 373 |
| `test` | **ALL** | **0.7595** | **0.6657** | **0.7095** | **1.020** |

### 5.3. Đối chứng BiLSTM (không CRF) vs BiLSTM-CRF (`seed=42`, cùng split 128/16/50)
| Mô hình | Epoch tốt nhất | Valid F1 (16 bài) | Test F1 (50 bài) | PER F1 | ORG F1 | LOC F1 | Lỗi BIO (test) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Word2Vec + BiLSTM (Softmax) | 9 | 0.5254 | 0.6103 | 0.5927 | 0.4968 | 0.7313 | 166 |
| **Word2Vec + BiLSTM-CRF** | **10** | **0.6245** | **0.7095** | **0.6801** | **0.6191** | **0.8184** | **0** |

Tầng CRF cải thiện **+9.91 F1 trên `valid`**, **+9.92 F1 trên `test`**, và loại bỏ hoàn toàn **166 lỗi chuyển tiếp BIO**.

## 6. Phân tích lỗi trọng yếu
- **Nút thắt lớn nhất là từ ngoài từ điển (OOV / `<UNK>`)**:
  - Tập `train`: Recall thực thể có `<UNK>` là **`0.8296`** (446 thực thể) vs **`0.9706`** khi in-vocab (3.367 thực thể).
  - Tập `valid`: Recall thực thể có `<UNK>` chỉ **`0.3211`** (246 thực thể) vs **`0.8357`** khi in-vocab (213 thực thể).
  - Tập `test` (50 bài): Recall thực thể có `<UNK>` là **`0.4199`** (362 thực thể) vs **`0.8009`** khi in-vocab (658 thực thể).
- **Cơ cấu lỗi trên tập `test` 50 bài**: `missed_fn=163`, `boundary_error=91`, `spurious_fp=65`, `boundary_and_type_error=49`, `type_confusion=38`.
- **Nhầm lẫn nhãn phổ biến**: `ORG->LOC` (9), `ORG->PER` (8), `PER->LOC` (7) — chủ yếu xảy ra trên các tên riêng nước ngoài hoặc tổ chức chưa từng xuất hiện trong 128 bài train.

## 7. Hướng phát triển tiếp
1. **Bổ sung đặc trưng mức ký tự (Char-CNN / Char-BiLSTM) hoặc đặc trưng viết hoa** để cải thiện recall của thực thể OOV (hiện chênh lệch >30 điểm recall giữa in-vocab và OOV).
2. **Pretrained Word2Vec/FastText tiếng Việt lớn hơn** (giảm tỷ lệ `<UNK>` trên tên riêng hiếm).
3. **So sánh mở rộng với PhoBERT / ELECTRA** đánh giá trực tiếp trên cùng tập `test` 50 bài (`document_splits.csv`).
