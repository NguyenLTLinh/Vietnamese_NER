# Báo cáo tổng kết dự án Vietnamese NER (Word2Vec + BiLSTM-CRF)

## 1. Mục tiêu và phạm vi
- Bài toán: Nhận dạng thực thể có tên tiếng Việt (Named Entity Recognition) theo lược đồ **BIO**.
- 3 loại thực thể mục tiêu: **`PER`** (người), **`ORG`** (tổ chức), **`LOC`** (địa điểm) — tổng cộng 7 nhãn (`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`).
- Kiến trúc chính: **Word2Vec (Skip-gram, 100 chiều)** + **BiLSTM hai chiều (`hidden_size=128`)** + **Linear-chain CRF** (có ràng buộc BIO hợp lệ và giải mã Viterbi).

## 2. Dữ liệu, mở rộng tập test lên 50 bài và tiền xử lý
- Nguồn dữ liệu: `194` bài báo tiếng Việt (`194` URL duy nhất, gồm `160` bài ban đầu + `34` bài báo mới ID `161..194` thu thập bổ sung qua `src/preprocessing/crawl.py` từ Thanh Niên và Tuổi Trẻ trên 9 chuyên mục, 0 trùng URL/tiêu đề) → `4.131` câu trong `segmented_documents.csv`.
- Quy trình gán nhãn BIO (`data/annotation/`):
  - `40` bài gán tay chuẩn (`1..40`, lưu tại `ner_annotation_gold.csv`).
  - Fine-tune `NlpHUST/ner-vietnamese-electra-base` bằng `src/annotated/finetune_electra.py` trên 40 bài chuẩn (`F1 dev = 0.918`: PER `1.000`, LOC `0.905`, ORG `0.852`) để gán nhãn bán tự động, sau đó rà soát cờ `review_flags` và kiểm toán lỗi BIO (`0` lỗi trên toàn bộ 194 bài trong `ner_annotation_prelabeled_electra.csv`).
- Chia tập theo `document_id` (giữ nguyên `128 train / 16 valid`, bổ sung `34` bài mới vào `test` → **`50` bài test**, **0 câu trùng chéo tập** và **0 rò rỉ dữ liệu**; `prepare_w2v_corpus.py` mặc định đọc và khóa bảo toàn `data/splits/document_splits.csv` để tránh vô tình ghi đè):
  - `train`: 128 bài (`3.055` câu, `100.936` token, `3.849` thực thể)
  - `valid`: 16 bài (`357` câu, `11.580` token, `463` thực thể)
  - `test`: 50 bài (`692` câu, `24.125` token, `1.018` thực thể)
- Chuẩn hóa & tách token thống nhất (`src/preprocessing/tokenize_sentences.py`):
  - Chuẩn hóa **Unicode NFC** toàn bộ dữ liệu (0 token NFD trong vocab).
  - Tách rời dấu câu xung quanh nhưng giữ nguyên ngày tháng (`3/12`, `12-13/12`), số (`186.000`, `1,5`), viết tắt có dấu chấm (`TP.HCM`, `TS.BS`), chữ cái đầu tên người (`H.`, `Đ.`), viết tắt có gạch nối (`PGS-TS-BS`) và đơn vị (`đồng/lượng`).
  - Vocabulary Word2Vec huấn luyện **chỉ trên 128 bài `train`** (`100.695` token, `min_count=2`, `vector_size=100`, `window=5`, `epochs=20`, `sg=1`): **3.200 từ** (+ `<PAD>=0`, `<UNK>=1`).

## 3. Thống kê phân bố loại nhãn theo từng tập

*(Xác minh nhanh bằng code: `python src/models/evaluate.py --stats-only` hoặc tái tạo toàn bộ báo cáo bằng `python src/models/evaluate.py --error-only`.)*

### 3.1. Mức thực thể (Entity-level)
| Tập | Số bài | Số câu | PER | ORG | LOC | Tổng thực thể | % PER | % ORG | % LOC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 128 | 3.055 | 1.288 | 1.161 | 1.400 | 3.849 | 33.5% | 30.2% | 36.4% |
| `valid` | 16 | 357 | 182 | 165 | 116 | 463 | 39.3% | 35.6% | 25.1% |
| `test` | 50 | 692 | 263 | 375 | 380 | 1.018 | 25.8% | 36.8% | 37.3% |
| **Tổng** | **194** | **4.104** | **1.733** | **1.701** | **1.896** | **5.330** | **32.5%** | **31.9%** | **35.6%** |

### 3.2. Mức token BIO (Token-level)
| Tập | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC | Tổng token | Tỷ lệ token thực thể |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 91.312 | 1.288 | 1.203 | 1.161 | 3.139 | 1.400 | 1.433 | 100.936 | 9.53% |
| `valid` | 10.513 | 182 | 158 | 165 | 340 | 116 | 106 | 11.580 | 9.21% |
| `test` | 21.548 | 263 | 263 | 375 | 884 | 380 | 412 | 24.125 | 10.68% |
| **Tổng** | **123.373** | **1.733** | **1.624** | **1.701** | **4.363** | **1.896** | **1.951** | **136.641** | **9.71%** |

## 4. Quá trình hoàn thiện kỹ thuật
1. **Sửa lỗi tái lập & kiểm thử**: sửa `hidden_dim` → `hidden_size` trong `train.py`, đồng bộ `dropout=0.5`, lưu `"config"`, thêm `weights_only=True`, sửa import trong `tests/test_model.py`, tối ưu `crf.py` chỉ validate đường BIO 1 lần/batch.
2. **Chuẩn hóa NFC & giảm OOV**: thống nhất tokenizer NFC cho cả Word2Vec, dữ liệu NER và `predict.py`; loại bỏ hoàn toàn 121 token NFD và ~1.270 token rác dính dấu câu khỏi vocab (`4.276` → `3.200` từ sạch).
3. **Tinh gọn kiến trúc repo & khóa bảo toàn split**:
   - `src/preprocessing/`: thu gọn 11 file → 5 file chính (`clean_documents.py`, `split_sentences.py`, `tokenize_sentences.py`, `prepare_w2v_corpus.py`, `train_word2vec.py`) + `crawl.py`; khóa bảo toàn `document_splits.csv` (128/16/50) kèm unit test.
   - `src/models/`: thu gọn 8 file → 5 file (`crf.py`, `model.py`, `prepare_ner_data.py`, `train.py`, `evaluate.py` có cờ `--stats-only`).
   - `data/processed/`: giữ đúng 5 file cốt lõi; `results/`: giữ đúng 4 file đánh giá cốt lõi.
4. **Mở rộng tập test 16 → 50 bài**: thu thập thêm 34 bài báo sạch (ID `161..194`), tách câu đạt Validation PASS (`331` câu, `0` mảnh vỡ URL), gán nhãn bằng ELECTRA fine-tune trên 40 bài gold + rà soát `review_flags` và kiểm toán NLP toàn diện (sửa 100% lỗi biên/nhãn khách quan, `0` lỗi BIO) rồi đánh giá lại toàn bộ trên tập test 50 bài (1.018 thực thể).

## 5. Kết quả thực nghiệm trên tập `test` 50 bài (692 câu, 1.018 thực thể)

### 5.1. Chi tiết theo từng loại thực thể (`BiLSTM-CRF`, epoch tốt nhất = 9)
| Loại thực thể | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `PER` | 0.6602 | 0.6426 | 0.6513 | 263 |
| `ORG` | 0.6396 | 0.5680 | 0.6017 | 375 |
| `LOC` | 0.7659 | 0.7921 | 0.7788 | 380 |
| **ALL** | **0.6955** | **0.6709** | **0.6830** | **1.018** |

### 5.2. Đối chứng BiLSTM (không CRF) vs BiLSTM-CRF (`seed=42`, cùng split 128/16/50)
| Mô hình | Epoch tốt nhất | Valid F1 (16 bài) | Test F1 (50 bài) | PER F1 | ORG F1 | LOC F1 | Lỗi BIO (test) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Word2Vec + BiLSTM (Softmax) | 18 | 0.5235 | 0.5979 | 0.6008 | 0.4858 | 0.7015 | 120 |
| **Word2Vec + BiLSTM-CRF** | **9** | **0.6016** | **0.6830** | **0.6513** | **0.6017** | **0.7788** | **0** |

Tầng CRF cải thiện **+7.81 F1 trên `valid`**, **+8.51 F1 trên `test`**, và loại bỏ hoàn toàn **120 lỗi chuyển tiếp BIO**.

## 6. Phân tích lỗi trọng yếu
- **Nút thắt lớn nhất là từ ngoài từ điển (OOV / `<UNK>`)**:
  - Tập `valid`: Recall thực thể có `<UNK>` chỉ **`0.3846`** (247 thực thể) vs **`0.7870`** khi in-vocab (216 thực thể).
  - Tập `test` (50 bài): Recall thực thể có `<UNK>` là **`0.4711`** (363 thực thể) vs **`0.7817`** khi in-vocab (655 thực thể).
- **Cơ cấu lỗi trên tập `test` 50 bài**: `missed_fn=141`, `spurious_fp=125`, `boundary_error=97`, `type_confusion=54`, `boundary_and_type_error=43`.
- **Nhầm lẫn nhãn phổ biến**: `PER->LOC` (14), `ORG->PER` (12), `ORG->LOC` (11) — chủ yếu xảy ra trên các tên riêng nước ngoài hoặc tổ chức chưa từng xuất hiện trong 128 bài train.

## 7. Hướng phát triển tiếp
1. **Bổ sung đặc trưng mức ký tự (Char-CNN / Char-BiLSTM) hoặc đặc trưng viết hoa** để cải thiện recall của thực thể OOV (hiện chênh lệch >30 điểm recall giữa in-vocab và OOV).
2. **Pretrained Word2Vec/FastText tiếng Việt lớn hơn** (giảm tỷ lệ `<UNK>` trên tên riêng hiếm).
3. **So sánh mở rộng với PhoBERT / ELECTRA** đánh giá trực tiếp trên cùng tập `test` 50 bài (`document_splits.csv`).
