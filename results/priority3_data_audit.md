# Báo cáo làm sạch & kiểm toán nhãn (Ưu tiên 3)

- Tổng số token được sửa nhãn: **63** (phân bổ: `train=40`, `valid=20`, `test=3`)
- Lỗi chuyển tiếp BIO sau khi sửa: **0**
- Bản gốc được sao lưu trước khi sửa; mọi thay đổi đều chỉ nhắm tới lỗi khách quan rõ ràng theo ngữ cảnh câu.

## Các nhóm sửa nhãn đã áp dụng
- **6 thực thể dấu câu/số đơn lẻ bất thường → `O`**: `'` (67:14), `"` (67:18), `2027` (78:5), `975` (47:45), `360` (62:5), `101` (90:12).
- **4 cụm phi thực thể → `O`**: `Oscar` (31:18, 154:10), `người Việt` (95:34, 150:2).
- **Sửa thực thể `PER` bị gán nhầm `ORG`/`LOC`**: `HIEUTHUHAI`, `Dangrangto`, `MCK` (doc 71), `Shark` (trước `Bình`/`Thủy`), `England` (trọng tài Darren England), `Xuân Son`, `Gyokeres`, `Maresca`, `Lan`, `H.`, `Bình`, `Tôn`, `Lê Quốc Phong`, và sửa biên bị vỡ `Dương/B-PER Huy/I-PER Toàn/B-LOC` → `I-PER` (74:11).
- **Sửa thực thể `ORG` bị gán nhầm `PER`/`LOC`**: `Bernard`, `HUFLIT`, `RFAF`, `AFU`, `NBR`, `Svay Rieng`, `Phnom Penh Crown`, `Vanderlande`, `Dotha Lotus`, `Phong Thảo`.

## Các trường hợp giữ nguyên (đúng ngữ cảnh hoặc cần gán nhãn bổ sung thủ công)
- **Hoán dụ / đa nghĩa theo ngữ cảnh thật**: `Thanh Hóa` (tỉnh `LOC` / đội bóng `ORG`), `Tây Ban Nha`/`Argentina` (quốc gia `LOC` / đội tuyển `ORG`), `Nhà Trắng`, `Điện Kremlin`, `Đại học VinUni`, `Phú Mỹ`, `GIGAVERSAL` (địa điểm vs thương hiệu), `Ả Rập Xê Út`.
- **5 câu lệch phiên bản `sentence_id`**: docs `36:22`, `37:17`, `57:21`, `61:15`, `122:40` (do 4 tài liệu 37, 57, 61, 122 lệch +1 từ một câu tách khác trong bản segmented cũ; toàn bộ vẫn là câu thật có nhãn hợp lệ, không tự ý đè ID).
- **32 câu trong `segmented_documents.csv` thiếu trong `ner_annotation_labeled.csv`**: gồm **7 mảnh vỡ URL** (`com.`, `vn`, `facebook.`, `com/vinasoycorp`, `fptplay.`, `vn/KQyFwB`) và **25 câu tin tức thật** (28 train, 1 valid, 3 test tính cả mảnh URL). Không tự điền nhãn giả.

## Chi tiết toàn bộ thay đổi token
| Split | Doc | Sent | Token ID | Token | Cũ | Mới | Lý do |
|---|---:|---:|---:|---|---|---|---|
| train | 67 | 14 | 16 | `'` | `B-ORG` | `O` | single punctuation mislabeled as ORG |
| train | 67 | 18 | 21 | `"` | `B-LOC` | `O` | single quotation mark mislabeled as LOC |
| train | 78 | 5 | 14 | `2027` | `B-LOC` | `O` | year number mislabeled as LOC |
| train | 47 | 45 | 1 | `975` | `B-LOC` | `O` | standalone number mislabeled as LOC |
| train | 62 | 5 | 31 | `360` | `B-ORG` | `O` | standalone game number mislabeled as ORG |
| train | 90 | 12 | 23 | `101` | `B-LOC` | `O` | standalone route number mislabeled as LOC |
| valid | 31 | 18 | 7 | `Oscar` | `B-PER` | `O` | award name mislabeled as PER |
| train | 154 | 10 | 15 | `Oscar` | `B-LOC` | `O` | award name mislabeled as LOC |
| test | 95 | 34 | 19 | `người` | `B-ORG` | `O` | common demonym phrase mislabeled as ORG |
| test | 95 | 34 | 20 | `Việt` | `I-ORG` | `O` | common demonym phrase mislabeled as ORG |
| train | 150 | 2 | 58 | `người` | `B-LOC` | `O` | common demonym phrase mislabeled as LOC |
| train | 150 | 2 | 59 | `Việt` | `I-LOC` | `O` | common demonym phrase mislabeled as LOC |
| valid | 71 | 2 | 7 | `HIEUTHUHAI` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 2 | 18 | `HIEUTHUHAI` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 8 | 14 | `HIEUTHUHAI` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 14 | 25 | `HIEUTHUHAI` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 26 | 23 | `HIEUTHUHAI` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 2 | 4 | `Dangrangto` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 17 | 12 | `Dangrangto` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 20 | 28 | `Dangrangto` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 25 | 4 | `Dangrangto` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 2 | 16 | `MCK` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 9 | 9 | `MCK` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 10 | 20 | `MCK` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| valid | 71 | 25 | 16 | `MCK` | `B-ORG` | `B-PER` | solo artist mislabeled as ORG |
| train | 104 | 6 | 17 | `Shark` | `B-ORG` | `B-PER` | person title/nickname before Shark Binh mislabeled as ORG |
| train | 118 | 9 | 15 | `Shark` | `B-LOC` | `B-PER` | person title/nickname before Shark Thuy mislabeled as LOC |
| train | 148 | 24 | 15 | `Shark` | `B-ORG` | `B-PER` | person title/nickname before Shark Thuy mislabeled as ORG |
| train | 94 | 20 | 17 | `Shark` | `B-ORG` | `B-PER` | person title/nickname before Shark Thuy mislabeled as ORG |
| valid | 50 | 7 | 1 | `England` | `B-ORG` | `B-PER` | referee Darren England mislabeled as ORG |
| valid | 50 | 25 | 3 | `England` | `B-LOC` | `B-PER` | referee Darren England mislabeled as LOC |
| valid | 38 | 11 | 10 | `Xuân` | `B-ORG` | `B-PER` | football player mislabeled as ORG |
| valid | 38 | 11 | 11 | `Son` | `I-ORG` | `I-PER` | football player mislabeled as ORG |
| valid | 50 | 15 | 20 | `Gyokeres` | `B-ORG` | `B-PER` | football player mislabeled as ORG |
| valid | 50 | 24 | 7 | `Maresca` | `B-ORG` | `B-PER` | football coach mislabeled as ORG |
| train | 159 | 23 | 13 | `Lan` | `B-LOC` | `B-PER` | athlete Quach Thi Lan mislabeled as LOC |
| train | 159 | 28 | 26 | `Lan` | `B-LOC` | `B-PER` | athlete Quach Thi Lan mislabeled as LOC |
| train | 26 | 18 | 14 | `H.` | `B-LOC` | `B-PER` | person initial in 'nhà H.' mislabeled as LOC |
| train | 39 | 6 | 7 | `Bình` | `B-ORG` | `B-PER` | person name in 'nhóm Bình' mislabeled as ORG |
| train | 122 | 27 | 1 | `Tôn` | `B-ORG` | `B-PER` | person surname (Justin Sun / Ton Vu Than) mislabeled as ORG |
| train | 119 | 9 | 3 | `Lê` | `B-LOC` | `B-PER` | person name (Chairman of HCMC) mislabeled as LOC |
| train | 119 | 9 | 4 | `Quốc` | `I-LOC` | `I-PER` | person name (Chairman of HCMC) mislabeled as LOC |
| train | 119 | 9 | 5 | `Phong` | `I-LOC` | `I-PER` | person name (Chairman of HCMC) mislabeled as LOC |
| test | 74 | 11 | 5 | `Toàn` | `B-LOC` | `I-PER` | broken PER span inside 'Dương Huy Toàn' |
| train | 22 | 15 | 8 | `Bernard` | `B-PER` | `B-ORG` | healthcare system mislabeled as PER |
| train | 101 | 23 | 26 | `HUFLIT` | `B-LOC` | `B-ORG` | university mislabeled as LOC |
| train | 93 | 40 | 20 | `RFAF` | `B-LOC` | `B-ORG` | Russian Armed Forces mislabeled as LOC |
| train | 93 | 23 | 18 | `AFU` | `B-LOC` | `B-ORG` | Ukrainian Armed Forces mislabeled as LOC |
| train | 154 | 10 | 4 | `NBR` | `B-LOC` | `B-ORG` | National Board of Review mislabeled as LOC |
| train | 36 | 5 | 10 | `Svay` | `B-LOC` | `B-ORG` | football club mislabeled as LOC |
| train | 36 | 5 | 11 | `Rieng` | `I-LOC` | `I-ORG` | football club mislabeled as LOC |
| train | 36 | 16 | 4 | `Svay` | `B-LOC` | `B-ORG` | football club mislabeled as LOC |
| train | 36 | 16 | 5 | `Rieng` | `I-LOC` | `I-ORG` | football club mislabeled as LOC |
| train | 36 | 18 | 12 | `Phnom` | `B-LOC` | `B-ORG` | football club mislabeled as LOC |
| train | 36 | 18 | 13 | `Penh` | `I-LOC` | `I-ORG` | football club mislabeled as LOC |
| train | 36 | 18 | 14 | `Crown` | `I-LOC` | `I-ORG` | football club mislabeled as LOC |
| train | 47 | 28 | 7 | `Vanderlande` | `B-LOC` | `B-ORG` | Dutch company mislabeled as LOC |
| train | 91 | 20 | 4 | `Dotha` | `B-LOC` | `B-ORG` | brand/company mislabeled as LOC |
| train | 91 | 20 | 5 | `Lotus` | `I-LOC` | `I-ORG` | brand/company mislabeled as LOC |
| train | 91 | 13 | 4 | `Phong` | `B-PER` | `B-ORG` | OCOP company mislabeled as PER |
| train | 91 | 13 | 5 | `Thảo` | `I-PER` | `I-ORG` | OCOP company mislabeled as PER |
| train | 91 | 19 | 2 | `Phong` | `B-LOC` | `B-ORG` | OCOP company mislabeled as LOC |
| train | 91 | 19 | 3 | `Thảo` | `I-LOC` | `I-ORG` | OCOP company mislabeled as LOC |
