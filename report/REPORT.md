# Báo cáo bài thực hành Ngày 1 – Đọc prediction YOLO11 để hiểu định dạng nhãn

**Ngày chạy:** 06/11/2026

**Runtime Colab:** CPU/GPU

**Python / PyTorch / Ultralytics:** 3.13.18 / 2.11.0+cpu / 8.4.145

**Checkpoint:** `yolo11n-cls.pt`, `yolo11n.pt`, `yolo11n-seg.pt`

**Ngưỡng detection/segmentation dùng khi tạo JSON:** `0.35` (chỉ đổi nếu GV cho phép; nếu đổi hãy ghi rõ)

**Thay đổi so với notebook nguồn:** Không

> **Cách dùng mẫu này:** copy/điền trên máy, lưu thành `REPORT.md`, rồi **upload** vào panel Files
> của Colab (notebook không tự tạo file này). Ô cuối Colab sẽ đóng ZIP cùng `day1_lab_outputs/`.
> Giải nén và đưa vào `report/` trên GitHub, rồi nộp **link repo** trên LMS.
> Không ghi họ tên, MSSV, email, số điện thoại hoặc dữ liệu cá nhân khác vào báo cáo/output;
> họ tên/MSSV chỉ nằm trong tên repository.

### Từ cần nhớ (đọc nhanh trước khi viết)

| Từ            | Nghĩa ngắn                                                    |
| ------------- | ------------------------------------------------------------- |
| Prediction    | Kết quả model vừa đoán ra; chưa phải nhãn đúng                |
| Ground truth  | Nhãn do người gán theo quy tắc                                |
| Taxonomy      | Danh sách tên lớp có sẵn kèm model (vd. ImageNet-1K, COCO-80) |
| Checkpoint    | File model `.pt` đã huấn luyện sẵn                            |
| Guideline     | Quy tắc gán nhãn do người viết                                |
| Annotator     | Người gán nhãn                                                |
| Reviewer / QC | Người kiểm tra nhãn                                           |
| Escalation    | Ca khó → hỏi Lab Coach, không tự bịa                          |
| Model score   | Số “tin” của model; không phải điểm chất lượng nhãn người     |

## 1. Phân loại ảnh

**Mở file:** `day1_lab_outputs/classification_predictions.json` và `visuals/classification_top5.png`.  
Chỉ dùng ảnh `sample_id = traffic`, lấy dòng `rank = 1`.

1. Chép record hạng 1: `class_id`=468 ; `class_name`=cab ; `rank`=1 ; `score`=0.510915 ; `taxonomy_name`=ImageNet-1K

Mô hình sử dụng checkpoint yolo11n-cls.pt và dự đoán lớp cab (xe taxi) đứng hạng 1 với score khoảng 0.5109 (51,09%).

2. Record này nói về **cả bức ảnh**. Lý do là mô hình Image Classification đưa ra một nhãn đại diện cho nội dung của cả ảnh, thay vì xác định vị trí từng vật thể. Trong file JSON, kết quả chỉ gồm các thông tin như class_id, class_name, rank và score, không có tọa độ bounding box hay vùng phân đoạn của từng đối tượng.

3. Danh sách tên lớp (class list) do được xác định trước bởi taxonomy/checkpoint được sử dụng.

Trong bài lab, mô hình yolo11n-cls.pt sử dụng taxonomy ImageNet-1K, gồm 1.000 lớp phân loại. Mô hình dự đoán score cho các lớp đã được định nghĩa, sau đó chọn lớp có score cao nhất.

4. Vì sao cần ghi cả `class_id`, `class_name` và `taxonomy_name`, không chỉ ghi mỗi tên lớp?

Cần ghi đầy đủ ba thông tin vì:

class_id: Mã định danh của lớp trong taxonomy, giúp máy tính xử lý và đối chiếu dữ liệu.

class_name: Tên lớp giúp con người đọc và hiểu kết quả dự đoán.

taxonomy_name: Xác định hệ thống phân loại đang được sử dụng, vì các taxonomy khác nhau có thể sử dụng mã lớp hoặc tên lớp khác nhau.

Việc ghi đầy đủ giúp kết quả rõ ràng, nhất quán và tránh nhầm lẫn khi so sánh dữ liệu từ nhiều mô hình hoặc bộ nhãn khác nhau.

5. Nếu trong ảnh có nhiều vật / nhiều chủ đề, guideline cần nói rõ điều gì để người gán nhãn chọn **một** lớp?

Guideline cần quy định rõ tiêu chí lựa chọn một nhãn đại diện cho toàn bộ ảnh, chẳng hạn:

Ưu tiên đối tượng hoặc chủ đề chính của bức ảnh.

Xác định đối tượng chính dựa trên mức độ nổi bật, kích thước, vị trí hoặc ngữ cảnh.

Quy định cách xử lý khi ảnh có nhiều đối tượng cùng nổi bật.

Chỉ sử dụng nhãn nằm trong taxonomy được quy định.

Có quy tắc xử lý khi không có lớp nào phù hợp hoặc ảnh không đủ rõ để phân loại.

Ví dụ, trong ảnh traffic có nhiều phương tiện như xe buýt và ô tô. Nếu mục tiêu là phân loại cảnh giao thông, guideline phải quy định cách chọn một lớp đại diện thay vì để mỗi người tự lựa chọn theo cảm nhận.

6. Vì sao không được lấy `score` của model làm ground truth?

score chỉ thể hiện mức độ tin cậy của mô hình đối với lớp được dự đoán, không phải bằng chứng xác nhận nhãn đó chính xác.

Trong kết quả thực tế, mô hình dự đoán cab với score = 0.510915, nhưng điều này không có nghĩa nhãn cab chắc chắn đúng hoặc ảnh có 51,09% độ chính xác.

Mô hình vẫn có thể dự đoán sai do ảnh chứa nhiều đối tượng, điều kiện ánh sáng, góc chụp hoặc sự khác biệt giữa dữ liệu huấn luyện và dữ liệu thực tế.

Ground truth phải được xác định thông qua quy trình gán nhãn và kiểm tra độc lập theo guideline, không được tự động lấy dự đoán của mô hình làm nhãn đúng.

## 2. Phát hiện vật thể

**Mở file:** `day1_lab_outputs/detection_predictions.json` và `visuals/detection_predictions.png`.  
Chỉ dùng ảnh `sample_id = kitchen`. Chọn **một** record.  
Số lượng prediction theo ngưỡng: xem output ô so sánh `0.20` / `0.35` / `0.60` trong notebook.

1. Chép một record: `class_name`=… ; `score`=… ; `bbox_xyxy`=[…, …, …, …] ; `bbox_width`=… ; `bbox_height`=…

Chọn record phát hiện một người (person) trong ảnh:

class_name = person

score = 0.912625

bbox_xyxy = [385.33, 69.24, 498.92, 348.92]

bbox_width = 113.58

bbox_height = 279.68

Mô hình yolo11n.pt sử dụng taxonomy COCO-80, với ngưỡng confidence là 0.35. Record này dự đoán một người trong ảnh với score khoảng 91,26%

2. Giải thích box bằng lời thường: góc trên-trái ở đâu, góc dưới-phải ở đâu, rộng/cao bao nhiêu pixel?

Bounding box là hình chữ nhật bao quanh người được phát hiện trong ảnh kitchen, có kích thước gốc 640 × 427 pixel.

Góc trên bên trái nằm tại tọa độ (385.33, 69.24).

Góc dưới bên phải nằm tại tọa độ (498.92, 348.92).

Chiều rộng của box là 113.58 pixel.

Chiều cao của box là 279.68 pixel.

Hệ tọa độ lấy góc trên bên trái của ảnh làm gốc (0, 0). Trục x tăng từ trái sang phải, còn trục y tăng từ trên xuống dưới.

Trong ảnh, bounding box này bao quanh người đang đứng quay lưng trong khu vực bếp.

3. Chọn hai ngưỡng (vd. 0.20 và 0.60). Mỗi ngưỡng có bao nhiêu prediction?

0.35 có 11 prediction
0.60 có 6 prediction

4. Khi hạ ngưỡng (giữ nhiều hộp hơn), người **reviewer** phải làm thêm việc gì?

Khi giảm ngưỡng confidence, mô hình giữ lại nhiều bounding box hơn, bao gồm cả những dự đoán có độ tin cậy thấp.

Reviewer cần kiểm tra thêm các bounding box mới xuất hiện để:

Xác định đối tượng được phát hiện có thực sự tồn tại trong ảnh không.

Kiểm tra nhãn lớp có đúng với vật thể không.

Kiểm tra vị trí và kích thước bounding box.

Phát hiện các box trùng lặp hoặc dự đoán sai.

Loại bỏ những dự đoán không phù hợp và kiểm tra các vật thể còn bị bỏ sót.

Việc hạ ngưỡng có thể giúp phát hiện thêm đối tượng nhưng cũng làm tăng khối lượng kiểm tra và nguy cơ xuất hiện false positive.

5. Viết **một quy tắc box** để người gán nhãn làm theo (áp dụng được cho nhiều ảnh, không chỉ ảnh này).

Quy tắc: Với mỗi vật thể cần gán nhãn, vẽ một bounding box hình chữ nhật nhỏ nhất có thể bao quanh toàn bộ phần nhìn thấy của vật thể, sao cho các cạnh box bám sát ranh giới ngoài của phần vật thể nhìn thấy và hạn chế chứa vùng nền không liên quan.

Quy tắc này giúp các bounding box được tạo ra nhất quán giữa những người gán nhãn và có thể áp dụng cho nhiều loại vật thể khác nhau.

6. Trên ảnh `kitchen`, chỉ ra **một** vật bị che khuất hoặc cắt mép. Bạn sẽ viết thành quy tắc trong guideline, hay đưa lên hỏi Lab Coach (escalation)? Vì sao?

Trong ảnh kitchen, có một người ở mép trái bị che khuất phần lớn cơ thể bởi khu vực bàn bếp và giới hạn ảnh. Chỉ một phần cơ thể của người này xuất hiện trong khung hình.

Tôi đề xuất đưa trường hợp này thành quy tắc trong guideline, vì đây là tình huống thường gặp khi gán nhãn ảnh.

Quy tắc đề xuất:

Đối với vật thể bị che khuất hoặc cắt bởi mép ảnh, nếu vẫn nhận diện được lớp của vật thể một cách đủ rõ ràng thì gán nhãn và vẽ bounding box theo phần nhìn thấy, không tự suy đoán phần nằm ngoài ảnh hoặc bị che khuất. Nếu không đủ thông tin để xác định lớp thì đánh dấu trường hợp chưa chắc chắn và chuyển cho Lab Coach xem xét.

Việc đưa quy tắc vào guideline giúp người gán nhãn xử lý nhất quán các trường hợp tương tự. Chỉ cần escalation khi tình huống không thể giải quyết rõ ràng bằng quy tắc đã quy định.

## 3. Phân đoạn theo từng đối tượng

**Mở file:** `day1_lab_outputs/segmentation_predictions.json` và `visuals/segmentation_prediction.png`.  
Chỉ dùng ảnh `sample_id = kitchen`. Chọn **một** record.

1. Chép một record: `instance_id`=… ; `class_name`=… ; `score`=… ; số điểm polygon=`polygon_point_count`=… ; 3–5 điểm đầu của `polygon_xy`=…
   Chọn record phát hiện người đang đứng quay lưng trong khu vực bếp.

instance_id = kitchen-001

class_name = person

score = 0.899318

polygon_point_count = 348

5 điểm đầu tiên của polygon_xy:

[
[446.0, 70.0],
[445.0, 71.0],
[444.0, 71.0],
[443.0, 72.0],
[442.0, 72.0]
]

Mô hình sử dụng checkpoint yolo11n-seg.pt, taxonomy COCO-80. Kết quả cho thấy mô hình dự đoán một người với score khoảng 89,93% và sử dụng polygon gồm 348 điểm để biểu diễn đường biên đối tượng. 2. So với box, polygon cho thêm thông tin gì về hình dạng vật thể?
Bounding box chỉ xác định vị trí và kích thước vật thể bằng một hình chữ nhật, nên thường bao gồm cả vùng nền xung quanh.

Trong khi đó, polygon sử dụng nhiều điểm tọa độ để mô tả đường biên của vật thể, giúp thể hiện hình dạng chi tiết hơn, chẳng hạn như đường viền đầu, vai, tay và chân của người trong ảnh kitchen.

Nhờ đó, polygon giúp xác định vùng ảnh thuộc về đối tượng chính xác hơn so với bounding box, đặc biệt với các vật thể có hình dạng không đều. 3. `instance_id` dùng để làm gì? Nó **không** phải class ID và **không** phải tracking ID — bạn hiểu câu này thế nào?
instance_id là mã định danh dùng để phân biệt từng đối tượng cụ thể được phát hiện trong một ảnh.

Ví dụ, kitchen-001 dùng để định danh một đối tượng riêng trong ảnh kitchen.

class_id: Xác định đối tượng thuộc lớp nào, ví dụ class_id = 0 tương ứng với person trong COCO-80. Nhiều đối tượng có thể cùng class ID.

instance_id: Phân biệt từng đối tượng riêng biệt, kể cả khi chúng cùng thuộc một lớp.

tracking ID: Dùng để theo dõi cùng một đối tượng qua nhiều khung hình trong video.

Vì bài lab thực hiện phân đoạn trên ảnh tĩnh nên instance_id chỉ giúp quản lý các đối tượng trong ảnh, không có nghĩa là theo dõi đối tượng theo thời gian. 4. Viết **một quy tắc vẽ biên mask** để người gán nhãn làm theo.

Quy tắc: Khi vẽ mask, cần đặt các điểm polygon bám sát đường biên thực tế của phần vật thể nhìn thấy được, không lấy thêm vùng nền hoặc phần thuộc vật thể khác. Nếu vật thể bị che khuất, chỉ vẽ phần có thể quan sát được và không tự suy đoán phần bị che.

Quy tắc này giúp việc phân đoạn chính xác và nhất quán giữa những người gán nhãn 5. Trên ảnh `kitchen`, chỉ ra **một** chỗ biên mờ / hai vật chạm nhau / bị che. Bạn dùng guideline hay escalation? Vì sao?

Trong ảnh kitchen, người đứng quay lưng có phần tay và thân tiếp giáp với các đồ vật trong bếp. Một số vùng biên giữa cơ thể người và đồ vật phía sau khó phân biệt rõ ràng.

Tôi chọn xử lý bằng guideline, vì đây là trường hợp thường gặp khi phân đoạn ảnh.

Quy tắc đề xuất là chỉ vẽ mask theo phần cơ thể có thể quan sát được, cố gắng bám sát đường biên và không đưa các vùng thuộc đồ vật xung quanh vào mask của người.

Nếu ranh giới quá mờ hoặc bị che khuất đến mức không thể xác định một cách nhất quán thì cần đánh dấu trường hợp chưa chắc chắn và chuyển cho Lab Coach xem xét (escalation).

Cách xử lý này giúp duy trì tính nhất quán trong việc gán nhãn và hạn chế suy đoán chủ quan.

## 4. Vòng đời và kiểm tra chất lượng (QC)

Trong bài lab này, chúng ta chỉ quan sát prediction của mô hình. Trong thực tế, quy trình xây dựng dữ liệu AI gồm:

**Ảnh thô → Guideline → Ground Truth → Huấn luyện → Prediction → QC/Rework**

| Tác vụ | Ground truth trông như thế nào? (đơn vị nhãn) | Lỗi hoặc chỗ khó quyết định trên ảnh/JSON | Annotator làm gì? | Reviewer xem gì? |
|---|---|---|---|---|
| **Phân loại ảnh** | Một nhãn lớp đại diện cho toàn bộ ảnh, được xác định theo taxonomy và guideline. | Ảnh `traffic` chứa nhiều phương tiện nhưng mô hình dự đoán `cab` với score `0.510915`. Khó quyết định một nhãn đại diện cho cả ảnh. | Quan sát toàn bộ ảnh, xác định nội dung chính và chọn một nhãn theo guideline. Đánh dấu trường hợp không rõ ràng. | Kiểm tra nhãn có phù hợp với nội dung ảnh, taxonomy và guideline hay không. |
| **Phát hiện vật thể** | Mỗi vật thể được gán một nhãn lớp và một bounding box có tọa độ `[x1, y1, x2, y2]`. | Ảnh `kitchen` có nhiều vật thể như người và bát. Ví dụ, mô hình phát hiện `person` với score `0.912625`. Các vật thể bị che khuất hoặc chồng lấn có thể khiến box chưa chính xác. | Vẽ box bám sát phần nhìn thấy của từng vật thể, chọn đúng class và đánh dấu trường hợp khó xác định. | Kiểm tra nhãn, vị trí, kích thước box, vật thể bị bỏ sót, box trùng lặp và dự đoán sai. |
| **Instance Segmentation** | Mỗi đối tượng có nhãn lớp và một mask/polygon thể hiện vùng pixel thuộc đối tượng. | Trong ảnh `kitchen`, đối tượng `kitchen-001` thuộc lớp `person`, có polygon gồm `348` điểm. Biên cơ thể tiếp giáp với đồ vật xung quanh gây khó khăn khi xác định vùng mask chính xác. | Vẽ mask theo đường biên phần vật thể nhìn thấy, không lấy vùng nền hoặc vật thể khác. | Kiểm tra mask có bám đúng biên, có bỏ sót vùng đối tượng hoặc lấn sang đối tượng khác không. |

**Nhận xét:**

Mỗi tác vụ có đơn vị nhãn khác nhau: Classification gán nhãn cho cả ảnh, Detection gán nhãn và bounding box cho từng vật thể, còn Instance Segmentation tạo mask riêng cho từng đối tượng.

Prediction của mô hình chỉ là kết quả dự đoán, không phải ground truth. Trong quy trình production, annotator tạo hoặc chỉnh sửa nhãn theo guideline, sau đó reviewer kiểm tra để phát hiện lỗi và yêu cầu rework nếu cần.

---

## 5. An toàn dữ liệu

**1. Quy tắc bảo vệ dữ liệu của bạn cho bài lab này là gì?**

Chỉ sử dụng dữ liệu được cung cấp hoặc cho phép trong phạm vi bài lab, giữ nguyên thông tin nguồn và giấy phép ảnh, không đưa thông tin cá nhân hoặc dữ liệu nhạy cảm vào báo cáo, output hay repository công khai.

**2. Nếu gặp ảnh hoặc dữ liệu không đúng phạm vi, bạn sẽ dừng và báo cho ai?**

Tôi sẽ dừng xử lý dữ liệu đó, không tự ý sử dụng hoặc chia sẻ, đồng thời báo cho **Lab Coach** để được hướng dẫn và xác nhận cách xử lý phù hợp.

---

## 6. Checklist trước khi nộp link repo

Kiểm tra trên GitHub trong thư mục `report/`:

- [ ] `REPORT.md` đã điền đầy đủ nội dung.
- [ ] `day1_lab_outputs/classification_predictions.json`
- [ ] `day1_lab_outputs/detection_predictions.json`
- [ ] `day1_lab_outputs/segmentation_predictions.json`
- [ ] `day1_lab_outputs/IMAGE_ATTRIBUTION.md`
- [ ] `day1_lab_outputs/visuals/classification_top5.png`
- [ ] `day1_lab_outputs/visuals/detection_predictions.png`
- [ ] `day1_lab_outputs/visuals/segmentation_prediction.png`
- [ ] Ô validation cuối notebook báo `PASS`.
- [ ] Không có họ tên, MSSV hoặc dữ liệu nhạy cảm trong báo cáo/output.
- [ ] Đã nộp **link repository** trên LMS.
