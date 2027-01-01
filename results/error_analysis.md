# Báo cáo phân tích lỗi mô hình BiLSTM-CRF

## Thống kê loại nhãn theo từng tập (`train` / `valid` / `test`)

### 1. Thống kê mức thực thể (Entity-level)

| Tập | Số bài | Số câu | PER | ORG | LOC | Tổng thực thể | % PER | % ORG | % LOC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 128 | 3050 | 1279 | 1143 | 1391 | 3813 | 33.5% | 30.0% | 36.5% |
| `valid` | 16 | 357 | 181 | 162 | 116 | 459 | 39.4% | 35.3% | 25.3% |
| `test` | 50 | 692 | 263 | 384 | 373 | 1020 | 25.8% | 37.6% | 36.6% |
| **Tổng** | 194 | 4099 | 1723 | 1689 | 1880 | 5292 | 32.6% | 31.9% | 35.5% |

### 2. Thống kê mức token BIO (Token-level)

| Tập | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC | Tổng token | Tỷ lệ token thực thể |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 91253 | 1279 | 1200 | 1143 | 3082 | 1391 | 1414 | 100762 | 9.44% |
| `valid` | 10536 | 181 | 158 | 162 | 323 | 116 | 104 | 11580 | 9.02% |
| `test` | 21542 | 263 | 263 | 384 | 890 | 373 | 410 | 24125 | 10.71% |
| **Tổng** | 123331 | 1723 | 1621 | 1689 | 4295 | 1880 | 1928 | 136467 | 9.63% |

## Tổng hợp kết quả đánh giá trên `train` / `valid` / `test`

| Tập | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 0.9714 | 0.9541 | 0.9627 | 0.9744 | 0.9471 | 0.9646 | 3813 |
| `valid` | 0.7060 | 0.5599 | 0.6245 | 0.7091 | 0.5040 | 0.6337 | 459 |
| `test` | 0.7595 | 0.6657 | 0.7095 | 0.6801 | 0.6191 | 0.8184 | 1020 |

## Tập `train`

| Loại | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PER | 0.9810 | 0.9679 | 0.9744 | 1279 |
| ORG | 0.9629 | 0.9318 | 0.9471 | 1143 |
| LOC | 0.9695 | 0.9597 | 0.9646 | 1391 |
| ALL | 0.9714 | 0.9541 | 0.9627 | 3813 |

- **Recall trên thực thể có `<UNK>`**: **0.8296** (446 thực thể)
- **Recall trên thực thể không có `<UNK>`**: **0.9706** (3367 thực thể)

### Phân loại lỗi thực thể
- `boundary_error`: **84**
- `missed_fn`: **54**
- `type_confusion`: **21**
- `spurious_fp`: **20**
- `boundary_and_type_error`: **16**

### Nhầm lẫn loại thực thể (đúng biên, sai nhãn)
- `ORG->LOC`: 8
- `ORG->PER`: 6
- `LOC->ORG`: 4
- `PER->LOC`: 2
- `LOC->PER`: 1

### Ma trận nhầm lẫn mức token (hàng: gold, cột: pred)

| Gold \ Pred | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `O` | 91180 | 3 | 7 | 9 | 28 | 14 | 12 |
| `B-PER` | 19 | 1245 | 9 | 0 | 4 | 2 | 0 |
| `I-PER` | 14 | 3 | 1178 | 0 | 5 | 0 | 0 |
| `B-ORG` | 23 | 7 | 0 | 1092 | 12 | 9 | 0 |
| `I-ORG` | 11 | 0 | 7 | 1 | 3058 | 0 | 5 |
| `B-LOC` | 17 | 4 | 0 | 4 | 7 | 1349 | 10 |
| `I-LOC` | 12 | 0 | 1 | 0 | 8 | 3 | 1390 |

## Tập `valid`

| Loại | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PER | 0.7852 | 0.6464 | 0.7091 | 181 |
| ORG | 0.7159 | 0.3889 | 0.5040 | 162 |
| LOC | 0.6063 | 0.6638 | 0.6337 | 116 |
| ALL | 0.7060 | 0.5599 | 0.6245 | 459 |

- **Recall trên thực thể có `<UNK>`**: **0.3211** (246 thực thể)
- **Recall trên thực thể không có `<UNK>`**: **0.8357** (213 thực thể)

### Phân loại lỗi thực thể
- `missed_fn`: **127**
- `type_confusion`: **39**
- `spurious_fp`: **37**
- `boundary_error`: **23**
- `boundary_and_type_error`: **13**

### Nhầm lẫn loại thực thể (đúng biên, sai nhãn)
- `ORG->PER`: 16
- `ORG->LOC`: 15
- `PER->ORG`: 5
- `PER->LOC`: 1
- `LOC->PER`: 1
- `LOC->ORG`: 1

### Ma trận nhầm lẫn mức token (hàng: gold, cột: pred)

| Gold \ Pred | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `O` | 10433 | 14 | 8 | 10 | 33 | 20 | 18 |
| `B-PER` | 52 | 117 | 1 | 5 | 0 | 6 | 0 |
| `I-PER` | 28 | 1 | 116 | 0 | 2 | 0 | 11 |
| `B-ORG` | 53 | 16 | 0 | 72 | 5 | 15 | 1 |
| `I-ORG` | 34 | 0 | 16 | 0 | 238 | 6 | 29 |
| `B-LOC` | 30 | 1 | 0 | 1 | 1 | 79 | 4 |
| `I-LOC` | 10 | 0 | 0 | 0 | 0 | 1 | 93 |

## Tập `test`

| Loại | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PER | 0.7222 | 0.6426 | 0.6801 | 263 |
| ORG | 0.6845 | 0.5651 | 0.6191 | 384 |
| LOC | 0.8542 | 0.7855 | 0.8184 | 373 |
| ALL | 0.7595 | 0.6657 | 0.7095 | 1020 |

- **Recall trên thực thể có `<UNK>`**: **0.4199** (362 thực thể)
- **Recall trên thực thể không có `<UNK>`**: **0.8009** (658 thực thể)

### Phân loại lỗi thực thể
- `missed_fn`: **163**
- `boundary_error`: **91**
- `spurious_fp`: **65**
- `boundary_and_type_error`: **49**
- `type_confusion`: **38**

### Nhầm lẫn loại thực thể (đúng biên, sai nhãn)
- `ORG->LOC`: 9
- `ORG->PER`: 8
- `PER->LOC`: 7
- `PER->ORG`: 6
- `LOC->PER`: 4
- `LOC->ORG`: 4

### Ma trận nhầm lẫn mức token (hàng: gold, cột: pred)

| Gold \ Pred | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `O` | 21303 | 33 | 25 | 40 | 125 | 11 | 5 |
| `B-PER` | 49 | 174 | 8 | 7 | 16 | 7 | 2 |
| `I-PER` | 20 | 3 | 198 | 0 | 30 | 0 | 12 |
| `B-ORG` | 94 | 9 | 1 | 254 | 15 | 10 | 1 |
| `I-ORG` | 87 | 0 | 8 | 12 | 757 | 8 | 18 |
| `B-LOC` | 47 | 6 | 2 | 4 | 10 | 301 | 3 |
| `I-LOC` | 59 | 9 | 19 | 0 | 18 | 6 | 299 |

### Ví dụ lỗi tiêu biểu trên tập `test`

**`type_confusion`**
- `{"span": "ĐH <UNK>", "gold": "ORG", "pred": "LOC", "has_oov": true, "sentence": "Nghiên cứu của tiến sĩ <UNK> <UNK> <UNK> , tiến sĩ <UNK> <UNK> và tiến sĩ <UNK> <UNK> tại ĐH <UNK> ( 2023 ) cho thấy tập kiểu thở này 5 phút mỗi ngày cải thiện tâm trạng rõ hơn so với nhóm tập <UNK> căn bản ."}`
- `{"span": "<UNK> <UNK> <UNK>", "gold": "PER", "pred": "ORG", "has_oov": true, "sentence": "Giáo sư <UNK> <UNK> <UNK> , nhà phẫu thuật tim mạch danh tiếng người Pháp , được biết đến với những đóng góp quan trọng trong lĩnh vực sửa chữa <UNK> tim hiện đại và là người đồng sáng lập Viện <UNK> TPHCM , qua đời ngày 1/12 tại Pháp , hưởng <UNK> <UNK> tuổi ."}`
- `{"span": "<UNK> de <UNK>", "gold": "ORG", "pred": "PER", "has_oov": true, "sentence": "Không dừng lại ở việc hỗ trợ thành lập bệnh viện , GS <UNK> <UNK> còn thành lập Quỹ <UNK> <UNK> dưới sự bảo trợ của <UNK> de <UNK> nhằm hỗ trợ hoạt động của Viện <UNK> , đồng thời thúc đẩy các nghiên cứu khoa học có ý nghĩa nhân đạo ."}`
- `{"span": "<UNK> <UNK>", "gold": "LOC", "pred": "PER", "has_oov": true, "sentence": "Ngày 3/12 , đại diện Tập đoàn Trung Nam ( nhà đầu tư dự án giải quyết <UNK> do triều khu vực TPHCM có xét đến yếu tố biến đổi khí hậu ) đã thông tin về tình trạng mất an toàn giao thông đường thủy tại khu vực <UNK> ngăn triều <UNK> <UNK> ( xã Hiệp Phước , TPHCM ) ."}`
- `{"span": "<UNK> <UNK>", "gold": "LOC", "pred": "PER", "has_oov": true, "sentence": "<UNK> ngăn triều <UNK> <UNK> là hạng mục lớn nhất trong số 8 <UNK> kiểm soát triều thuộc dự án chống <UNK> 10.000 tỷ đồng của TPHCM , có vùng bảo vệ giai đoạn một rộng khoảng <UNK> ( gồm 20 phường , xã ) và công suất <UNK> đạt <UNK> , vận hành đồng bộ qua hệ thống <UNK> dựa trên dữ liệu từ 19 điểm quan <UNK> ."}`

**`boundary_error`**
- `{"gold_span": "Đội CSGT đường bộ số 1 , Phòng CSGT Công an tỉnh Khánh Hòa", "pred_span": "Đội CSGT đường bộ số 1", "type": "ORG", "has_oov": false, "sentence": "Trước đó , tối 1/12 , trong lúc tuần tra trên đường Thái Nguyên ( phường Nha Trang ) , tổ công tác Đội CSGT đường bộ số 1 , Phòng CSGT Công an tỉnh Khánh Hòa phát hiện ô tô màu xanh không bật đèn chiếu sáng , bộ phận giảm thanh có dấu hiệu bị độ chế ."}`
- `{"gold_span": "Phòng CSGT", "pred_span": "Phòng CSGT phối hợp Công an phường Tây Nha Trang", "type": "ORG", "has_oov": false, "sentence": "Ngay sau đó , Phòng CSGT phối hợp Công an phường Tây Nha Trang khám nghiệm hiện trường , xác minh phương tiện và người điều khiển ."}`
- `{"gold_span": "Công an phường Tây Nha Trang", "pred_span": "Phòng CSGT phối hợp Công an phường Tây Nha Trang", "type": "ORG", "has_oov": false, "sentence": "Ngay sau đó , Phòng CSGT phối hợp Công an phường Tây Nha Trang khám nghiệm hiện trường , xác minh phương tiện và người điều khiển ."}`
- `{"gold_span": "Báo Thanh Niên", "pred_span": "<UNK> Báo Thanh Niên", "type": "ORG", "has_oov": false, "sentence": "<UNK> tuần lễ qua , nhiều giáo viên ở nhiều phường , xã của TP.HCM chia sẻ với <UNK> Báo Thanh Niên họ mất ăn mất ngủ vì chờ các thông tin cập nhật liên quan thăng hạng chức danh nhà giáo ."}`
- `{"gold_span": "Lương Dũng Nhân", "pred_span": "Dũng Nhân", "type": "PER", "has_oov": false, "sentence": "Tại Ngày hội An lạc , sự kiện chăm sóc sức khỏe tinh thần chủ động cho các nhà giáo , diễn ra hôm <UNK> vừa qua , thạc sĩ lãnh đạo giáo dục , nghiên cứu sinh , nhà tham vấn tâm lý Lương Dũng Nhân , cho rằng công cuộc chuyển đổi số đang diễn ra mạnh mẽ trong các lĩnh vực , trong đó có giáo dục ."}`

**`missed_fn`**
- `{"span": "TP.HCM", "gold": "LOC", "has_oov": false, "sentence": "Sở GD - ĐT TP.HCM đã ban hành Đề án tổ chức xét thăng hạng chức danh nhà giáo trong cơ sở giáo dục công lập trên địa bàn TP.HCM 2026 ( gọi <UNK> là đề án ) ngày <UNK> ."}`
- `{"span": "Nhân", "gold": "PER", "has_oov": false, "sentence": "Ông Nhân trò chuyện cùng phóng viên Báo Thanh Niên : \" Mong muốn lớn nhất của tôi là <UNK> biến sức khỏe tinh thần của giáo viên thành thêm một đầu việc , một dạng <UNK> ."}`
- `{"span": "xã <UNK> Phụ", "gold": "LOC", "has_oov": true, "sentence": "Qua xác minh , khoảng <UNK> cùng ngày , hai nhóm học sinh thuộc hai trường THPT trên địa bàn tỉnh gặp nhau tại một quán nước ở xã <UNK> Phụ ."}`
- `{"span": "<UNK>", "gold": "PER", "has_oov": true, "sentence": "Trong lúc <UNK> <UNK> , <UNK> ( sinh năm <UNK> , trú phường Tân Hưng , TP Hải Phòng ) , học sinh một trường THPT trên địa bàn tỉnh Hưng Yên , bị hai học sinh nhóm còn lại dùng tay , chân đánh ."}`
- `{"span": "D.", "gold": "PER", "has_oov": false, "sentence": "Sau đó , D. dùng dao <UNK> hoa quả gây thương tích cho hai người này ."}`

**`spurious_fp`**
- `{"span": "Phòng CSGT Công an tỉnh Khánh Hòa", "pred": "ORG", "has_oov": false, "sentence": "Trước đó , tối 1/12 , trong lúc tuần tra trên đường Thái Nguyên ( phường Nha Trang ) , tổ công tác Đội CSGT đường bộ số 1 , Phòng CSGT Công an tỉnh Khánh Hòa phát hiện ô tô màu xanh không bật đèn chiếu sáng , bộ phận giảm thanh có dấu hiệu bị độ chế ."}`
- `{"span": "ĐH California", "pred": "ORG", "has_oov": false, "sentence": "Ông Nhân dẫn ra ý kiến của nhà tâm lý học <UNK> <UNK> , ĐH California , <UNK> và nhà tâm lý học Michael <UNK> ( <UNK> ) , họ chỉ ra rằng kiệt sức nghề nghiệp hiếm khi chỉ đến từ khối lượng công việc ."}`
- `{"span": "thôn", "pred": "LOC", "has_oov": false, "sentence": "Theo thông tin ban đầu , khoảng <UNK> ngày 2/12 , Công an xã <UNK> Phụ nhận tin báo về vụ <UNK> <UNK> giữa hai nhóm học sinh tại đường liên thôn , thuộc thôn Lương Cụ , khiến ba người bị thương ."}`
- `{"span": "thôn", "pred": "LOC", "has_oov": false, "sentence": "Khi đến khu vực đường liên thôn thuộc thôn Lương Cụ , <UNK> <UNK> tiếp tục phát sinh , dẫn đến đánh nhau ."}`
- `{"span": "<UNK> <UNK>", "pred": "LOC", "has_oov": true, "sentence": "Khi đến khu vực đường liên thôn thuộc thôn Lương Cụ , <UNK> <UNK> tiếp tục phát sinh , dẫn đến đánh nhau ."}`

