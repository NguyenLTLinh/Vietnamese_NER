# Báo cáo tổng kết dự án Vietnamese NER (Word2Vec + BiLSTM-CRF)

## 1. Mục tiêu và phạm vi
- Bài toán: Nhận dạng thực thể có tên tiếng Việt (Named Entity Recognition) theo lược đồ **BIO**.
- 3 loại thực thể mục tiêu: **`PER`** (người), **`ORG`** (tổ chức), **`LOC`** (địa điểm) — tổng cộng 7 nhãn (`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`).
- Kiến trúc chính: **Word2Vec (Skip-gram, 100 chiều)** + **BiLSTM hai chiều (`hidden_size=128`)** + **Linear-chain CRF** (có ràng buộc BIO hợp lệ và giải mã Viterbi).

## 2. Dữ liệu và tiền xử lý
- Nguồn dữ liệu ban đầu: `160` bài báo tiếng Việt (`160` URL duy nhất) thu thập từ 5 báo điện tử (`VnExpress`, `Tuoi Tre`, `Thanh Nien`, `Dan Tri`, `VietnamNet`) thuộc 13 chuyên mục qua `src/crawl.py`.
- Mở rộng test: bổ sung `34` bài mới từ VietnamPlus (TTXVN), đưa tổng corpus lên `194` bài và tập test lên `50` bài. Các bài mới nằm trong `document_id 161-194` và chỉ thuộc split `test`.
- Dữ liệu tổng hợp được lưu trong `data/raw/raw_documents.csv` (9 cột: `id, title, url, source, category, published_date, description, content, word_count`), sau đó làm sạch và tách câu trong `data/processed/segmented_documents.csv`.
- Quy trình gán nhãn BIO: `160` bài gốc đã gán tay theo guideline; `34` bài test mới được pre-label BIO bằng mô hình ELECTRA tiền huấn luyện `NlpHUST/ner-vietnamese-electra-base` rồi lưu cùng bảng nhãn trong `data/annotation/ner_annotation_labeled.csv`. Các nhãn bài mới nên được rà soát thủ công trước khi dùng làm gold test cuối cùng.
- Chia tập theo `document_id` với tập test cố định 50 bài (128 train / 16 valid / 50 test; tỷ lệ thực tế khoảng 66/8/26, không tiếp tục ép tỷ lệ cũ 80/10/10):
  - `train`: 128 bài
  - `valid`: 16 bài
  - `test`: 50 bài
- `src/preprocessing/prepare_w2v_corpus.py` mặc định đọc và bảo toàn `data/splits/document_splits.csv`, thay vì tạo lại split bằng tỷ lệ 80/10/10; có thể dùng `--recreate-splits --train-document-count 128 --valid-document-count 16 --test-document-count 50` để tạo lại manifest cố định.
- Chuẩn hóa & tách token thống nhất (`src/preprocessing/tokenize_sentences.py`):
  - Chuẩn hóa **Unicode NFC** toàn bộ dữ liệu (loại bỏ hoàn toàn 121 token NFD trong vocab).
  - Tách rời dấu câu xung quanh nhưng giữ nguyên ngày tháng (`3/12`, `12-13/12`), số thập phân/hàng nghìn (`186.000`, `1,5`), viết tắt có dấu chấm (`TP.HCM`, `TS.BS`), chữ cái đầu tên người (`H.`, `Đ.`), viết tắt có gạch nối (`PGS-TS-BS`) và đơn vị (`đồng/lượng`).
  - Vocabulary Word2Vec huấn luyện **chỉ trên tập `train`** (`100.695` token, `min_count=2`, `vector_size=100`, `window=5`, `epochs=20`, `sg=1`): **3.200 từ** (+ `<PAD>=0`, `<UNK>=1`).

## 3. Quá trình rà soát và cải thiện (Ưu tiên 1 → 4)
1. **Ưu tiên 1 — Sửa lỗi chạy lại & tái lập**:
   - Sửa crash `hidden_dim` → `hidden_size` trong `src/models/train.py`, đồng bộ `dropout=0.5`, ghi `"config"` vào `train_results.json`, thêm `weights_only=True` cho `torch.load` và cờ `--eval-only`.
   - Sửa import trong `tests/test_model.py` (`from src.models.model import BiLSTMCRF`).
   - Tinh gọn thư mục `src/preprocessing/` từ **11 file xuống 5 file theo đúng 5 bước** (`clean_documents.py`, `split_sentences.py`, `tokenize_sentences.py`, `prepare_w2v_corpus.py`, `train_word2vec.py`), tích hợp bảo vệ URL/viết tắt + tự kiểm định ngay trong `split_sentences.py` và loại bỏ 2 file trung gian thừa (`sentences.csv`, `sentence_boundary_errors.csv`).
   - Tối ưu `crf.py` để `log_likelihood()` chỉ validate đường BIO 1 lần/batch thay vì 3 lần.
2. **Ưu tiên 2 — Đồng nhất NFC, tokenize & giảm OOV**:
   - Loại bỏ 121 token NFD và ~1.270 token rác dính dấu câu khỏi vocab (`4.276` → `3.200` từ sạch).
   - Giảm OOV tổng thể trên `test` từ `6.08%` → **`4.36%`** (`valid`: `7.46%` → `6.16%`).
   - Kết quả đối chứng đầy đủ lưu tại `results/priority2_ablation.json`. Chọn `A_mc2_exact` theo **Valid F1** (không nhìn Test để chọn siêu tham số).
3. **Ưu tiên 3 — Kiểm toán nhãn & quy tắc kiểm định**:
   - Sửa **63 token sai nhãn khách quan** (`train: 40`, `valid: 20`, `test: 3`), giữ nguyên các trường hợp hoán dụ/đa nghĩa đúng ngữ cảnh, bảo toàn **0 lỗi chuyển tiếp BIO** (`results/priority3_data_audit.{md,json}`).
   - Mở rộng regex lọc `Video:` / `Ảnh cắt từ clip`, kích hoạt `merge_initial_adjacency`, và nâng cấp `validate_segmentation.py` (kiểm tra thật `--errors` và báo cáo trung thực `broken_url_fragments=7`).
4. **Ưu tiên 4 — Hoàn thiện suy luận, phân tích lỗi & đối chứng**:
   - Bổ sung `requirements.txt`, `src/predict.py`, `demo/run_demo.py`, `tests/test_predict.py`.
   - Bổ sung `src/models/error_analysis.py` (`results/error_analysis.{md,json}`) và `src/models/compare_baselines.py` (`results/baseline_comparison.json`).

## 4. Kết quả thực nghiệm

### 4.1. Tiến triển qua các phiên bản (cùng split, `seed=42`)
| Phiên bản | Vocab | Token NFD | Sửa nhãn | Valid F1 | ORG Valid | Test F1 | PER Test | ORG Test | LOC Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gốc (ban đầu) | 4.276 | 121 | 0 | 0.5808 | 0.4775 | 0.6981 | 0.6714 | 0.5908 | 0.7881 |
| Sau Ưu tiên 2 (NFC + tokenize) | 3.200 | 0 | 0 | 0.5787 | 0.4749 | **0.7176** | 0.6909 | **0.5976** | **0.8140** |
| **Sau Ưu tiên 3 (+ audit nhãn)** | **3.200** | **0** | **63** | **0.5844** | **0.5018** | **0.7086** | **0.6912** | 0.5879 | 0.8017 |

### 4.2. Đối chứng BiLSTM (không CRF) vs BiLSTM-CRF
| Mô hình | Epoch tốt nhất | Valid F1 | Test F1 | PER F1 | ORG F1 | LOC F1 | Lỗi BIO (test) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Word2Vec + BiLSTM (Softmax) | 13 | 0.4986 | 0.6288 | 0.5914 | 0.5280 | 0.7262 | 53 |
| **Word2Vec + BiLSTM-CRF** | **9** | **0.5844** | **0.7086** | **0.6912** | **0.5879** | **0.8017** | **0** |

Tầng CRF cải thiện **+8.58 F1 trên `valid`**, **+7.98 F1 trên `test`**, và loại bỏ hoàn toàn **53 lỗi chuyển tiếp BIO**.

## 5. Phân tích lỗi trọng yếu
- **Nút thắt lớn nhất là từ ngoài từ điển (OOV / `<UNK>`)**:
  - Tập `valid`: Recall thực thể có `<UNK>` chỉ **`0.3694`** (268 thực thể) vs **`0.7371`** khi in-vocab (251 thực thể).
  - Tập `test`: Recall thực thể có `<UNK>` là **`0.4813`** (187 thực thể) vs **`0.7855`** khi in-vocab (373 thực thể).
- **Cơ cấu lỗi trên `test`**: `missed_fn=71`, `boundary_error=45`, `spurious_fp=44`, `type_confusion=40`, `boundary_and_type_error=21`.
- **Nhầm lẫn nhãn phổ biến**: `ORG->LOC` và `ORG->PER` (do tổ chức nhiều từ, tên viết tắt hiếm hoặc chứa địa danh/tên người bên trong).

## 6. Hạn chế và hướng phát triển tiếp
1. **Giảm OOV thực thể**: bổ sung đặc trưng mức ký tự (Char-CNN/Char-BiLSTM) hoặc đặc trưng hình thái (viết hoa, chữ số, tiền tố/hậu tố) và dùng pretrained Word2Vec/FastText tiếng Việt huấn luyện trên kho văn bản lớn hơn.
2. **Đánh giá ổn định hơn**: tập `test` đã mở rộng lên 50 bài, trong khi `valid` vẫn còn 16 bài; tiếp tục dùng seed/K-fold theo `document_id` để kiểm tra độ ổn định.
3. **Đồng bộ dữ liệu gốc**: gán nhãn bổ sung 25 câu tin tức thật còn thiếu trong `ner_annotation_labeled.csv`, loại 7 mảnh vỡ URL khỏi `segmented_documents.csv`, và căn chỉnh lại phiên bản `sentence_id` của 4 tài liệu (`37, 57, 61, 122`).
4. **Kiến trúc hiện đại hơn (so sánh mở rộng)**: fine-tune PhoBERT / XLM-RoBERTa cho NER tiếng Việt để đặt mốc tham chiếu trên cùng bộ dữ liệu.
