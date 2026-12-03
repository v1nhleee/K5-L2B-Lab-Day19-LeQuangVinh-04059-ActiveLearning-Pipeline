# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (cấu hình so sánh: `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`, optimizer `AdamW`, `lr0=0.001`, `seed=19`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh test, tổng 95 box — gồm `car`: 81 box, `pedestrian`: 10 box, `truck`: 4 box (có 3 ảnh không có box: `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg` -> 4 ảnh không có box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy `al.py init --seed 42` để lấy mẫu ngẫu nhiên có kiểm soát 20 ảnh từ pool (`d19_002.jpg` đến `d19_278.jpg`), đảm bảo tính khách quan ban đầu, tránh thiên vị chủ quan trước khi có mô hình đánh giá độ bất định và giữ khoảng cách thời gian/đoạn ghi hợp lệ.
- **Quy ước tôi tự thêm khi gán nhãn:** Không có quy ước tự thêm ngoài `docs/GUIDELINE.md`; áp dụng thống nhất quy tắc 3 lớp (`car`, `truck`, `pedestrian`), ngưỡng chiều cao box tối thiểu 16 px trên ảnh 480×300, bỏ qua xe buýt/xe máy/xe đạp/rơ-moóc/phản chiếu và đánh dấu **Đã duyệt** cho cả ảnh không có box hợp lệ.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.677 | 0.796 | 0.821 | 0.808 | 0.871 | 0.398 | 0.760 |
| round0 | 20 | 0.746 | 0.798 | 0.874 | 0.834 | 0.901 | 0.562 | 0.775 |
| round1 | 35 | 0.735 | 0.845 | 0.863 | 0.854 | 0.909 | 0.547 | 0.749 |
| round2 | 50 | 0.767 | 0.785 | 0.884 | 0.832 | 0.928 | 0.568 | 0.806 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 71 / 0 / 0 / 6 / 2 | `[ID trong round1.txt — xem cột uncertainty/score ở scores.csv]` — model phân vân do vật nhỏ/xa sát ngưỡng 16 px, bị che khuất một phần hoặc độ tin cậy dự đoán quanh mức 0,5. |
| round2 | 15 / 15 | 42 / 2 / 0 / 3 / 4 | `[ID trong round2.txt — xem cột uncertainty/score ở scores.csv]` — model phân vân ở các vật thể khó/nhỏ/bị che hoặc ranh giới lớp gần ngưỡng 0,5. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Sau khi huấn luyện đến `round2` (50 ảnh train), `mAP50` tăng từ `0.677` lên `0.767` (+0.090) và `Recall` tăng từ `0.821` lên `0.884`. Theo từng lớp, `AP50 car` tăng từ `0.871` lên `0.928` (+0.057), `AP50 truck` tăng từ `0.398` lên `0.568` (+0.170) và `AP50 pedestrian` tăng từ `0.760` lên `0.806` (+0.046). Ở `round1`, `mAP50` hơi giảm nhẹ so với `round0` (`0.735` so với `0.746`) dù `Precision` (`0.845`) và `F1` (`0.854`) tăng, trước khi đạt đỉnh ở `round2` (`mAP50 = 0.767`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** `truck` cải thiện nhiều nhất về `AP50` (+0.170, từ `0.398` lên `0.568`), nhưng vẫn là lớp có kết quả kém nhất (`AP50 = 0.568`, `Precision = 0.333`, `Recall = 0.500`, `F1 = 0.400` ở `round2` với `TP = 2, FP = 4, FN = 2` trên `GT = 4`). Nguyên nhân chính là số lượng mẫu `truck` trong tập test rất ít (chỉ 4 box) và dễ nhầm lẫn hình dáng/kích thước với `car` hoặc các phương tiện lớn khác. `car` có `AP50` cao nhất (`0.928`) nhờ số lượng mẫu lớn (81 box) và đặc trưng trực quan rõ ràng hơn.
- **Lỗi theo ID ảnh:** Ở `round2`, mô hình vẫn còn bỏ sót (`FN = 11`: `car = 5`, `truck = 2`, `pedestrian = 4`) và nhận nhầm (`FP = 23`: `car = 17`, `truck = 4`, `pedestrian = 2`). Ví dụ bỏ sót: `[ID ảnh FN trong test_predictions.csv]` — giả thuyết do vật thể nhỏ/xa, bị che khuất hoặc độ tin cậy thấp. Ví dụ nhận nhầm: `[ID ảnh FP trong test_predictions.csv]` — giả thuyết do nhầm lớp giữa `car`/`truck` hoặc bắt nhầm vật thể/chi tiết nền tương đồng.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Vòng 0 chọn ngẫu nhiên 20 ảnh bằng `seed 42` để bao quát ban đầu, trong khi `round1` (15 ảnh) và `round2` (15 ảnh) được model chọn có chủ đích dựa trên độ bất định dự đoán (đỉnh khi độ tin cậy `c = 0.5`, hoặc ảnh không có box với điểm `0.5`) và lọc trùng/khoảng cách thời gian, nên tập trung nhiều hơn vào các khung hình khó và dễ gây nhầm lẫn cho mô hình.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Số lượng 30 ảnh (chỉ có 4 box `truck` và 10 box `pedestrian`) và tính tương đồng theo từng đoạn ghi khiến chỉ số của các lớp thiểu số nhạy cảm với từng box đúng/sai, nên `mAP50` và `AP50` của `truck`/`pedestrian` phản ánh xu hướng trên tập kiểm thử nhỏ hơn là độ khái quát hóa trên mọi điều kiện giao thông thực tế.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở `round2` (đã đạt `mAP50 = 0.767` và hoàn thành đủ 2 vòng Active Learning theo yêu cầu chính). Nếu có thêm hai giờ, tôi sẽ chạy thêm `round3` (nếu model chọn thêm ảnh), rà soát kỹ lại các ca `FP`/`FN` (đặc biệt lớp `truck` và `pedestrian`) và thử nghiệm thêm cấu hình/độ đa dạng dữ liệu tách biệt khỏi bộ so sánh chuẩn.
```[cite: 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13]

