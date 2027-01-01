# Báo cáo phân tích lỗi mô hình BiLSTM-CRF

## Thống kê loại nhãn theo từng tập (`train` / `valid` / `test`)

### 1. Thống kê mức thực thể (Entity-level)

| Tập | Số bài | Số câu | PER | ORG | LOC | Tổng thực thể | % PER | % ORG | % LOC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 128 | 3050 | 1287 | 1158 | 1400 | 3845 | 33.5% | 30.1% | 36.4% |
| `valid` | 16 | 357 | 182 | 165 | 116 | 463 | 39.3% | 35.6% | 25.1% |
| `test` | 50 | 692 | 263 | 375 | 380 | 1018 | 25.8% | 36.8% | 37.3% |
| **Tổng** | 194 | 4099 | 1732 | 1698 | 1896 | 5326 | 32.5% | 31.9% | 35.6% |

### 2. Thống kê mức token BIO (Token-level)

| Tập | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC | Tổng token | Tỷ lệ token thực thể |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 91147 | 1287 | 1203 | 1158 | 3134 | 1400 | 1433 | 100762 | 9.54% |
| `valid` | 10513 | 182 | 158 | 165 | 340 | 116 | 106 | 11580 | 9.21% |
| `test` | 21548 | 263 | 263 | 375 | 884 | 380 | 412 | 24125 | 10.68% |
| **Tổng** | 123208 | 1732 | 1624 | 1698 | 4358 | 1896 | 1951 | 136467 | 9.72% |

## Tổng hợp kết quả đánh giá trên `train` / `valid` / `test`

| Tập | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 0.9480 | 0.9475 | 0.9477 | 0.9691 | 0.9290 | 0.9433 | 3845 |
| `valid` | 0.6340 | 0.5724 | 0.6016 | 0.6845 | 0.4963 | 0.6036 | 463 |
| `test` | 0.6955 | 0.6709 | 0.6830 | 0.6513 | 0.6017 | 0.7788 | 1018 |

## Tập `train`

| Loại | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PER | 0.9639 | 0.9744 | 0.9691 | 1287 |
| ORG | 0.9376 | 0.9206 | 0.9290 | 1158 |
| LOC | 0.9416 | 0.9450 | 0.9433 | 1400 |
| ALL | 0.9480 | 0.9475 | 0.9477 | 3845 |

- **Recall trên thực thể có `<UNK>`**: **0.8625** (451 thực thể)
- **Recall trên thực thể không có `<UNK>`**: **0.9588** (3394 thực thể)

### Phân loại lỗi thực thể
- `boundary_error`: **113**
- `spurious_fp`: **61**
- `type_confusion`: **37**
- `missed_fn`: **29**
- `boundary_and_type_error`: **23**

### Nhầm lẫn loại thực thể (đúng biên, sai nhãn)
- `ORG->LOC`: 10
- `LOC->ORG`: 10
- `ORG->PER`: 8
- `LOC->PER`: 3
- `PER->ORG`: 3
- `PER->LOC`: 3

### Ma trận nhầm lẫn mức token (hàng: gold, cột: pred)

| Gold \ Pred | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `O` | 91022 | 20 | 11 | 20 | 26 | 25 | 23 |
| `B-PER` | 2 | 1262 | 11 | 3 | 3 | 3 | 3 |
| `I-PER` | 5 | 4 | 1189 | 0 | 3 | 0 | 2 |
| `B-ORG` | 25 | 9 | 0 | 1100 | 13 | 11 | 0 |
| `I-ORG` | 24 | 0 | 4 | 4 | 3060 | 9 | 33 |
| `B-LOC` | 13 | 6 | 1 | 10 | 8 | 1347 | 15 |
| `I-LOC` | 16 | 0 | 4 | 0 | 10 | 10 | 1393 |

## Tập `valid`

| Loại | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PER | 0.7468 | 0.6319 | 0.6845 | 182 |
| ORG | 0.6381 | 0.4061 | 0.4963 | 165 |
| LOC | 0.5220 | 0.7155 | 0.6036 | 116 |
| ALL | 0.6340 | 0.5724 | 0.6016 | 463 |

- **Recall trên thực thể có `<UNK>`**: **0.3846** (247 thực thể)
- **Recall trên thực thể không có `<UNK>`**: **0.7870** (216 thực thể)

### Phân loại lỗi thực thể
- `missed_fn`: **95**
- `type_confusion`: **64**
- `spurious_fp`: **56**
- `boundary_error`: **26**
- `boundary_and_type_error`: **13**

### Nhầm lẫn loại thực thể (đúng biên, sai nhãn)
- `ORG->LOC`: 20
- `ORG->PER`: 20
- `PER->LOC`: 14
- `PER->ORG`: 7
- `LOC->PER`: 2
- `LOC->ORG`: 1

### Ma trận nhầm lẫn mức token (hàng: gold, cột: pred)

| Gold \ Pred | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `O` | 10388 | 16 | 8 | 21 | 26 | 28 | 26 |
| `B-PER` | 42 | 115 | 1 | 7 | 0 | 17 | 0 |
| `I-PER` | 15 | 1 | 110 | 0 | 3 | 0 | 29 |
| `B-ORG` | 45 | 20 | 0 | 74 | 6 | 20 | 0 |
| `I-ORG` | 33 | 0 | 20 | 2 | 244 | 7 | 34 |
| `B-LOC` | 20 | 2 | 0 | 1 | 3 | 85 | 5 |
| `I-LOC` | 8 | 0 | 0 | 0 | 0 | 2 | 96 |

## Tập `test`

| Loại | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PER | 0.6602 | 0.6426 | 0.6513 | 263 |
| ORG | 0.6396 | 0.5680 | 0.6017 | 375 |
| LOC | 0.7659 | 0.7921 | 0.7788 | 380 |
| ALL | 0.6955 | 0.6709 | 0.6830 | 1018 |

- **Recall trên thực thể có `<UNK>`**: **0.4711** (363 thực thể)
- **Recall trên thực thể không có `<UNK>`**: **0.7817** (655 thực thể)

### Phân loại lỗi thực thể
- `missed_fn`: **141**
- `spurious_fp`: **125**
- `boundary_error`: **97**
- `type_confusion`: **54**
- `boundary_and_type_error`: **43**

### Nhầm lẫn loại thực thể (đúng biên, sai nhãn)
- `PER->LOC`: 14
- `ORG->PER`: 12
- `ORG->LOC`: 11
- `PER->ORG`: 9
- `LOC->PER`: 6
- `LOC->ORG`: 2

### Ma trận nhầm lẫn mức token (hàng: gold, cột: pred)

| Gold \ Pred | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `O` | 21247 | 52 | 35 | 62 | 88 | 33 | 31 |
| `B-PER` | 39 | 174 | 9 | 9 | 16 | 14 | 2 |
| `I-PER` | 21 | 1 | 188 | 0 | 29 | 0 | 24 |
| `B-ORG` | 81 | 13 | 1 | 249 | 15 | 13 | 3 |
| `I-ORG` | 97 | 2 | 14 | 11 | 723 | 11 | 26 |
| `B-LOC` | 39 | 8 | 1 | 2 | 6 | 316 | 8 |
| `I-LOC` | 55 | 6 | 14 | 0 | 5 | 6 | 326 |

### Ví dụ lỗi tiêu biểu trên tập `test`

**`type_confusion`**
- `{"span": "<UNK> <UNK>", "gold": "PER", "pred": "LOC", "has_oov": true, "sentence": "Nghiên cứu của tiến sĩ <UNK> <UNK> <UNK> , tiến sĩ <UNK> <UNK> và tiến sĩ <UNK> <UNK> tại ĐH <UNK> ( 2023 ) cho thấy tập kiểu thở này 5 phút mỗi ngày cải thiện tâm trạng rõ hơn so với nhóm tập <UNK> căn bản ."}`
- `{"span": "ĐH <UNK>", "gold": "ORG", "pred": "LOC", "has_oov": true, "sentence": "Nghiên cứu của tiến sĩ <UNK> <UNK> <UNK> , tiến sĩ <UNK> <UNK> và tiến sĩ <UNK> <UNK> tại ĐH <UNK> ( 2023 ) cho thấy tập kiểu thở này 5 phút mỗi ngày cải thiện tâm trạng rõ hơn so với nhóm tập <UNK> căn bản ."}`
- `{"span": "<UNK>", "gold": "PER", "pred": "ORG", "has_oov": true, "sentence": "Trong lúc <UNK> <UNK> , <UNK> ( sinh năm <UNK> , trú phường Tân Hưng , TP Hải Phòng ) , học sinh một trường THPT trên địa bàn tỉnh Hưng Yên , bị hai học sinh nhóm còn lại dùng tay , chân đánh ."}`
- `{"span": "<UNK> <UNK> <UNK>", "gold": "PER", "pred": "ORG", "has_oov": true, "sentence": "Giáo sư <UNK> <UNK> <UNK> , nhà phẫu thuật tim mạch danh tiếng người Pháp , được biết đến với những đóng góp quan trọng trong lĩnh vực sửa chữa <UNK> tim hiện đại và là người đồng sáng lập Viện <UNK> TPHCM , qua đời ngày 1/12 tại Pháp , hưởng <UNK> <UNK> tuổi ."}`
- `{"span": "<UNK> de <UNK>", "gold": "ORG", "pred": "PER", "has_oov": true, "sentence": "Không dừng lại ở việc hỗ trợ thành lập bệnh viện , GS <UNK> <UNK> còn thành lập Quỹ <UNK> <UNK> dưới sự bảo trợ của <UNK> de <UNK> nhằm hỗ trợ hoạt động của Viện <UNK> , đồng thời thúc đẩy các nghiên cứu khoa học có ý nghĩa nhân đạo ."}`

**`boundary_error`**
- `{"gold_span": "tổ công tác Đội CSGT đường bộ số 1 , Phòng CSGT Công an tỉnh Khánh Hòa", "pred_span": "Đội CSGT đường bộ số 1", "type": "ORG", "has_oov": false, "sentence": "Trước đó , tối 1/12 , trong lúc tuần tra trên đường Thái Nguyên ( phường Nha Trang ) , tổ công tác Đội CSGT đường bộ số 1 , Phòng CSGT Công an tỉnh Khánh Hòa phát hiện ô tô màu xanh không bật đèn chiếu sáng , bộ phận giảm thanh có dấu hiệu bị độ chế ."}`
- `{"gold_span": "Phòng CSGT", "pred_span": "Phòng CSGT phối hợp Công an phường Tây Nha Trang", "type": "ORG", "has_oov": false, "sentence": "Ngay sau đó , Phòng CSGT phối hợp Công an phường Tây Nha Trang khám nghiệm hiện trường , xác minh phương tiện và người điều khiển ."}`
- `{"gold_span": "Công an phường Tây Nha Trang", "pred_span": "Phòng CSGT phối hợp Công an phường Tây Nha Trang", "type": "ORG", "has_oov": false, "sentence": "Ngay sau đó , Phòng CSGT phối hợp Công an phường Tây Nha Trang khám nghiệm hiện trường , xác minh phương tiện và người điều khiển ."}`
- `{"gold_span": "Báo Thanh Niên", "pred_span": "<UNK> Báo Thanh Niên", "type": "ORG", "has_oov": false, "sentence": "<UNK> tuần lễ qua , nhiều giáo viên ở nhiều phường , xã của TP.HCM chia sẻ với <UNK> Báo Thanh Niên họ mất ăn mất ngủ vì chờ các thông tin cập nhật liên quan thăng hạng chức danh nhà giáo ."}`
- `{"gold_span": "TP.HCM", "pred_span": "TP.HCM 2026", "type": "LOC", "has_oov": false, "sentence": "Sở GD - ĐT TP.HCM đã ban hành Đề án tổ chức xét thăng hạng chức danh nhà giáo trong cơ sở giáo dục công lập trên địa bàn TP.HCM 2026 ( gọi <UNK> là đề án ) ngày <UNK> ."}`

**`missed_fn`**
- `{"span": "Nhân", "gold": "PER", "has_oov": false, "sentence": "Ông Nhân trò chuyện cùng phóng viên Báo Thanh Niên : \" Mong muốn lớn nhất của tôi là <UNK> biến sức khỏe tinh thần của giáo viên thành thêm một đầu việc , một dạng <UNK> ."}`
- `{"span": "xã <UNK> Phụ", "gold": "LOC", "has_oov": true, "sentence": "Công an xác định trước khi xảy ra vụ việc , hai nhóm học sinh không có <UNK> <UNK> hoặc từng <UNK> <UNK> với nhau trên địa bàn xã <UNK> Phụ ."}`
- `{"span": "<UNK>", "gold": "LOC", "has_oov": true, "sentence": "Dự án hướng tới xây dựng một trung tâm phẫu thuật tim hiện đại , tiếp nhận kỹ thuật từ Bệnh viện <UNK> ( <UNK> , Pháp ) ."}`
- `{"span": "nút giao", "gold": "LOC", "has_oov": false, "sentence": "Với chặng dài nhất từ vành đai 3 Hà Nội đến nút giao Tân Vũ ( Hải Phòng ) , <UNK> dưới 12 chỗ , xe tải dưới 2 tấn và xe buýt ( nhóm 1 ) sẽ phải trả <UNK> đồng mỗi lượt , tăng <UNK> đồng so với hiện nay ."}`
- `{"span": "quốc lộ 5", "gold": "LOC", "has_oov": false, "sentence": "Cao tốc có 6 làn xe , hai làn dừng khẩn cấp , tốc độ thiết kế <UNK> <UNK> , kết nối Hà Nội với thành phố cảng Hải Phòng , góp phần giảm tải cho quốc lộ 5 ."}`

**`spurious_fp`**
- `{"span": "Phòng CSGT Công an tỉnh Khánh Hòa", "pred": "ORG", "has_oov": false, "sentence": "Trước đó , tối 1/12 , trong lúc tuần tra trên đường Thái Nguyên ( phường Nha Trang ) , tổ công tác Đội CSGT đường bộ số 1 , Phòng CSGT Công an tỉnh Khánh Hòa phát hiện ô tô màu xanh không bật đèn chiếu sáng , bộ phận giảm thanh có dấu hiệu bị độ chế ."}`
- `{"span": "ĐH California", "pred": "LOC", "has_oov": false, "sentence": "Ông Nhân dẫn ra ý kiến của nhà tâm lý học <UNK> <UNK> , ĐH California , <UNK> và nhà tâm lý học Michael <UNK> ( <UNK> ) , họ chỉ ra rằng kiệt sức nghề nghiệp hiếm khi chỉ đến từ khối lượng công việc ."}`
- `{"span": "<UNK> <UNK>", "pred": "PER", "has_oov": true, "sentence": "Theo ông Nhân , cần <UNK> <UNK> lại hệ thống hồ sơ và công việc hành chính bằng tiêu chí : biểu mẫu này giúp học sinh học tốt hơn ở chỗ nào ?"}`
- `{"span": "thôn", "pred": "LOC", "has_oov": false, "sentence": "Theo thông tin ban đầu , khoảng <UNK> ngày 2/12 , Công an xã <UNK> Phụ nhận tin báo về vụ <UNK> <UNK> giữa hai nhóm học sinh tại đường liên thôn , thuộc thôn Lương Cụ , khiến ba người bị thương ."}`
- `{"span": "thôn", "pred": "LOC", "has_oov": false, "sentence": "Khi đến khu vực đường liên thôn thuộc thôn Lương Cụ , <UNK> <UNK> tiếp tục phát sinh , dẫn đến đánh nhau ."}`

