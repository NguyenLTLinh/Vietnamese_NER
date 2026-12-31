# Báo cáo phân tích lỗi mô hình BiLSTM-CRF

## Tập `valid`

| Loại | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PER | 0.7582 | 0.6270 | 0.6864 | 185 |
| ORG | 0.6228 | 0.4201 | 0.5018 | 169 |
| LOC | 0.5215 | 0.5879 | 0.5527 | 165 |
| ALL | 0.6269 | 0.5472 | 0.5844 | 519 |

- **Recall trên thực thể có `<UNK>`**: **0.3694** (268 thực thể)
- **Recall trên thực thể không có `<UNK>`**: **0.7371** (251 thực thể)

### Phân loại lỗi thực thể
- `missed_fn`: **107**
- `type_confusion`: **61**
- `spurious_fp`: **50**
- `boundary_error`: **41**
- `boundary_and_type_error`: **26**

### Nhầm lẫn loại thực thể (đúng biên, sai nhãn)
- `ORG->LOC`: 24
- `ORG->PER`: 17
- `PER->LOC`: 10
- `PER->ORG`: 8
- `LOC->PER`: 1
- `LOC->ORG`: 1

### Ma trận nhầm lẫn mức token (hàng: gold, cột: pred)

| Gold \ Pred | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `O` | 10307 | 15 | 9 | 23 | 16 | 21 | 21 |
| `B-PER` | 42 | 117 | 3 | 8 | 0 | 15 | 0 |
| `I-PER` | 22 | 1 | 111 | 0 | 2 | 0 | 21 |
| `B-ORG` | 39 | 18 | 0 | 81 | 4 | 26 | 1 |
| `I-ORG` | 41 | 0 | 16 | 1 | 242 | 9 | 36 |
| `B-LOC` | 41 | 2 | 0 | 1 | 9 | 106 | 6 |
| `I-LOC` | 22 | 0 | 0 | 0 | 1 | 9 | 115 |

## Tập `test`

| Loại | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PER | 0.7344 | 0.6528 | 0.6912 | 144 |
| ORG | 0.6178 | 0.5607 | 0.5879 | 173 |
| LOC | 0.8136 | 0.7901 | 0.8017 | 243 |
| ALL | 0.7351 | 0.6839 | 0.7086 | 560 |

- **Recall trên thực thể có `<UNK>`**: **0.4813** (187 thực thể)
- **Recall trên thực thể không có `<UNK>`**: **0.7855** (373 thực thể)

### Phân loại lỗi thực thể
- `missed_fn`: **71**
- `boundary_error`: **45**
- `spurious_fp`: **44**
- `type_confusion`: **40**
- `boundary_and_type_error`: **21**

### Nhầm lẫn loại thực thể (đúng biên, sai nhãn)
- `ORG->LOC`: 10
- `ORG->PER`: 10
- `PER->ORG`: 6
- `LOC->ORG`: 6
- `PER->LOC`: 5
- `LOC->PER`: 3

### Ma trận nhầm lẫn mức token (hàng: gold, cột: pred)

| Gold \ Pred | O | B-PER | I-PER | B-ORG | I-ORG | B-LOC | I-LOC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `O` | 11180 | 13 | 1 | 26 | 19 | 6 | 5 |
| `B-PER` | 23 | 98 | 4 | 6 | 7 | 6 | 0 |
| `I-PER` | 11 | 2 | 95 | 0 | 15 | 0 | 8 |
| `B-ORG` | 34 | 11 | 0 | 109 | 7 | 12 | 0 |
| `I-ORG` | 43 | 0 | 10 | 7 | 216 | 6 | 17 |
| `B-LOC` | 28 | 3 | 1 | 7 | 5 | 198 | 1 |
| `I-LOC` | 36 | 1 | 5 | 2 | 2 | 8 | 170 |

### Ví dụ lỗi tiêu biểu trên tập `test`

**`type_confusion`**
- `{"span": "Lương Dũng Nhân", "gold": "PER", "pred": "LOC", "has_oov": false, "sentence": "Tại Ngày hội An lạc , sự kiện chăm sóc sức khỏe tinh thần chủ động cho các nhà giáo , diễn ra hôm <UNK> vừa qua , thạc sĩ lãnh đạo giáo dục , nghiên cứu sinh , nhà tham vấn tâm lý Lương Dũng Nhân , cho rằng công cuộc chuyển đổi số đang diễn ra mạnh mẽ trong các lĩnh vực , trong đó có giáo dục ."}`
- `{"span": "<UNK> <UNK>", "gold": "PER", "pred": "LOC", "has_oov": true, "sentence": "Nghiên cứu của tiến sĩ <UNK> <UNK> <UNK> , tiến sĩ <UNK> <UNK> và tiến sĩ <UNK> <UNK> tại ĐH <UNK> ( 2023 ) cho thấy tập kiểu thở này 5 phút mỗi ngày cải thiện tâm trạng rõ hơn so với nhóm tập <UNK> căn bản ."}`
- `{"span": "ĐH <UNK>", "gold": "ORG", "pred": "LOC", "has_oov": true, "sentence": "Nghiên cứu của tiến sĩ <UNK> <UNK> <UNK> , tiến sĩ <UNK> <UNK> và tiến sĩ <UNK> <UNK> tại ĐH <UNK> ( 2023 ) cho thấy tập kiểu thở này 5 phút mỗi ngày cải thiện tâm trạng rõ hơn so với nhóm tập <UNK> căn bản ."}`
- `{"span": "<UNK> <UNK> <UNK>", "gold": "PER", "pred": "ORG", "has_oov": true, "sentence": "Giáo sư <UNK> <UNK> <UNK> , nhà phẫu thuật tim mạch danh tiếng người Pháp , được biết đến với những đóng góp quan trọng trong lĩnh vực sửa chữa <UNK> tim hiện đại và là người đồng sáng lập Viện <UNK> TPHCM , qua đời ngày 1/12 tại Pháp , hưởng <UNK> <UNK> tuổi ."}`
- `{"span": "<UNK> de <UNK>", "gold": "ORG", "pred": "PER", "has_oov": true, "sentence": "Không dừng lại ở việc hỗ trợ thành lập bệnh viện , GS <UNK> <UNK> còn thành lập Quỹ <UNK> <UNK> dưới sự bảo trợ của <UNK> de <UNK> nhằm hỗ trợ hoạt động của Viện <UNK> , đồng thời thúc đẩy các nghiên cứu khoa học có ý nghĩa nhân đạo ."}`

**`boundary_error`**
- `{"gold_span": "tổ công tác Đội CSGT đường bộ số 1 , Phòng CSGT Công an tỉnh Khánh Hòa", "pred_span": "Phòng CSGT Công an tỉnh Khánh Hòa", "type": "ORG", "has_oov": false, "sentence": "Trước đó , tối 1/12 , trong lúc tuần tra trên đường Thái Nguyên ( phường Nha Trang ) , tổ công tác Đội CSGT đường bộ số 1 , Phòng CSGT Công an tỉnh Khánh Hòa phát hiện ô tô màu xanh không bật đèn chiếu sáng , bộ phận giảm thanh có dấu hiệu bị độ chế ."}`
- `{"gold_span": "Phòng CSGT", "pred_span": "Phòng CSGT phối hợp Công an phường Tây Nha Trang", "type": "ORG", "has_oov": false, "sentence": "Ngay sau đó , Phòng CSGT phối hợp Công an phường Tây Nha Trang khám nghiệm hiện trường , xác minh phương tiện và người điều khiển ."}`
- `{"gold_span": "Công an phường Tây Nha Trang", "pred_span": "Phòng CSGT phối hợp Công an phường Tây Nha Trang", "type": "ORG", "has_oov": false, "sentence": "Ngay sau đó , Phòng CSGT phối hợp Công an phường Tây Nha Trang khám nghiệm hiện trường , xác minh phương tiện và người điều khiển ."}`
- `{"gold_span": "Báo Thanh Niên", "pred_span": "<UNK> Báo Thanh Niên", "type": "ORG", "has_oov": false, "sentence": "<UNK> tuần lễ qua , nhiều giáo viên ở nhiều phường , xã của TP.HCM chia sẻ với <UNK> Báo Thanh Niên họ mất ăn mất ngủ vì chờ các thông tin cập nhật liên quan thăng hạng chức danh nhà giáo ."}`
- `{"gold_span": "Báo Thanh Niên", "pred_span": "<UNK> Báo Thanh Niên", "type": "ORG", "has_oov": false, "sentence": "Trao đổi với <UNK> Báo Thanh Niên , ông Lương Dũng Nhân cho rằng , 2 chữ \" quá tải \" vẫn chưa nói hết thực trạng ."}`

**`missed_fn`**
- `{"span": "<UNK> <UNK>", "gold": "PER", "has_oov": true, "sentence": "Ông Nhân dẫn ra ý kiến của nhà tâm lý học <UNK> <UNK> , ĐH California , <UNK> và nhà tâm lý học Michael <UNK> ( <UNK> ) , họ chỉ ra rằng kiệt sức nghề nghiệp hiếm khi chỉ đến từ khối lượng công việc ."}`
- `{"span": "D.", "gold": "PER", "has_oov": false, "sentence": "Sau đó , D. dùng dao <UNK> hoa quả gây thương tích cho hai người này ."}`
- `{"span": "xã <UNK> Phụ", "gold": "LOC", "has_oov": true, "sentence": "Công an xác định trước khi xảy ra vụ việc , hai nhóm học sinh không có <UNK> <UNK> hoặc từng <UNK> <UNK> với nhau trên địa bàn xã <UNK> Phụ ."}`
- `{"span": "<UNK>", "gold": "LOC", "has_oov": true, "sentence": "Dự án hướng tới xây dựng một trung tâm phẫu thuật tim hiện đại , tiếp nhận kỹ thuật từ Bệnh viện <UNK> ( <UNK> , Pháp ) ."}`
- `{"span": "quốc lộ 5", "gold": "LOC", "has_oov": false, "sentence": "Cao tốc có 6 làn xe , hai làn dừng khẩn cấp , tốc độ thiết kế <UNK> <UNK> , kết nối Hà Nội với thành phố cảng Hải Phòng , góp phần giảm tải cho quốc lộ 5 ."}`

**`spurious_fp`**
- `{"span": "Đội CSGT đường bộ số 1", "pred": "ORG", "has_oov": false, "sentence": "Trước đó , tối 1/12 , trong lúc tuần tra trên đường Thái Nguyên ( phường Nha Trang ) , tổ công tác Đội CSGT đường bộ số 1 , Phòng CSGT Công an tỉnh Khánh Hòa phát hiện ô tô màu xanh không bật đèn chiếu sáng , bộ phận giảm thanh có dấu hiệu bị độ chế ."}`
- `{"span": "CSGT", "pred": "ORG", "has_oov": false, "sentence": "Một chiến sĩ CSGT sử dụng mô tô đặc chủng truy đuổi , đồng thời yêu cầu người này dừng phương tiện ."}`
- `{"span": "<UNK>", "pred": "ORG", "has_oov": true, "sentence": "Sở GD - ĐT TP.HCM đã ban hành Đề án tổ chức xét thăng hạng chức danh nhà giáo trong cơ sở giáo dục công lập trên địa bàn TP.HCM 2026 ( gọi <UNK> là đề án ) ngày <UNK> ."}`
- `{"span": "<UNK>", "pred": "PER", "has_oov": true, "sentence": "Cũng có giáo viên buồn <UNK> , lo lắng , mất nhiều thời gian làm đơn hỏi lãnh đạo trường học , cơ quan quản lý cấp phường , xã , sở , ngành vì đã chờ đợt xét thăng hạng này trong nhiều năm dù họ có nhiều thành tích trong công tác , đảm bảo hết các tiêu chí ."}`
- `{"span": "ĐH California", "pred": "LOC", "has_oov": false, "sentence": "Ông Nhân dẫn ra ý kiến của nhà tâm lý học <UNK> <UNK> , ĐH California , <UNK> và nhà tâm lý học Michael <UNK> ( <UNK> ) , họ chỉ ra rằng kiệt sức nghề nghiệp hiếm khi chỉ đến từ khối lượng công việc ."}`

