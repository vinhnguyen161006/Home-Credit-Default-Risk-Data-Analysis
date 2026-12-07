# Power BI

Mười một trang báo cáo trong `HomeCredit.pbix`, nối trực tiếp vào SQL Server (Import). Dữ liệu nạp
lại bằng **Refresh**.

## Chạy lần đầu

1. `make all` (hoặc `make serve` nếu bước 1–7 đã xong) để dựng mart và nạp SQL Server.
2. Mở `HomeCredit.pbix`, đăng nhập SQL Server khi được hỏi, bấm **Refresh**.
3. Địa chỉ SQL Server là hai tham số `SqlServer` (`host,port`) và `SqlDatabase`. Đổi ở **Transform
   data → Edit parameters** cho khớp `MSSQL_HOST`, `MSSQL_PORT`, `MSSQL_DATABASE` trong `.env`.

## Mô hình ngữ nghĩa

- `Fact_Application` (307.511 dòng) với 17 dimension `Dim_*` có dòng khóa `-1`, cộng `Dim_Threshold`.
- Bảng kết quả, không nối với fact: `Fact_ModelMetrics`, `Fact_ShapGlobal`, `Fact_LeakageChecks`
  (AUC đơn biến và ablation), `Fact_FeatureIV`, `Fact_FairnessMetrics`.
- `Fact_ThresholdCurve` nối một chiều sang `Dim_Threshold`; `Fact_ShapLocal` (3 lý do mỗi hồ sơ
  holdout) nối một chiều sang `Fact_Application` qua `SK_ID_CURR`.
- Bảng chọn rời: `Portfolio Metric`, `Risk Metric`, `Risk Segment`, `History Source`, `LGD`,
  `Margin`, và bảng tính `Fairness Group` (giới tính và nhóm tuổi trên một trục).
- **Không nạp** `Dim_Customer`, `Fact_BureauLoan`, `Fact_PreviousApplication`: ba bảng của Task 12
  vẫn ở trong database nhưng nằm ngoài dashboard.
- Measure ở bảng `_Measures`, chia thư mục: Model results, Threshold curve, Fairness, Applicant detail.

Bốn quy tắc:

1. **Mọi quan hệ một chiều**, từ fact sang dimension. Quan hệ hai chiều làm mẫu số của tỷ lệ bị lọc
   theo tử số và cho ra 100%.
2. **Quan hệ tạo thủ công**, không auto-detect.
3. **Ngưỡng DAX viết dạng phân số** (`> 0.07`, không `> 7`); định dạng phần trăm đặt ở thuộc tính.
4. **Tắt auto date/time**: dữ liệu không có cột ngày.

Cột cờ, cột tỷ lệ và `SK_ID_CURR` để "không tổng hợp"; mọi con số đi qua measure.

## Mười một trang

Khung chung: cột điều hướng trái (nút trang, 4 bộ lọc, Reset Filters), dải tiêu đề, thẻ KPI bằng ảnh
SVG do measure dựng. Trang ẩn `Segment Tooltip` làm tooltip cho các biểu đồ nhóm.

| Trang | Nội dung |
| --- | --- |
| Portfolio | 6 thẻ KPI chọn được; chỉ số theo nghề, trình độ, loại thu nhập, cư trú, dải khoản vay |
| Risk Factors | chọn chỉ số và chiều; scatter, bảng xếp hạng nhóm, nhận xét tự sinh |
| Signals | thiếu dữ liệu, IV, decile `EXT_SOURCE`, dải `CREDIT_INCOME_RATIO` |
| Applicant Context | tỷ lệ vỡ nợ theo hợp đồng và giới, gia đình, số con, số lần tra cứu bureau, ngày nộp đơn |
| Credit History | mức trễ nặng nhất, từ chối trước, độ phủ 5 nguồn lịch sử |
| Model Quality | AUC holdout kèm CI, PR-AUC, Brier, KS; AUC đơn biến kèm vạch 0,95; bảng decile; reliability theo decile; tỷ lệ vỡ nợ theo dải A–E; top 15 SHAP; ablation |
| Threshold | dropdown ngưỡng, LGD, margin, tập dữ liệu; thẻ tại ngưỡng; đường tỷ lệ duyệt và đường chi phí |
| Fairness | AUC biến proxy giới tính; tỷ lệ duyệt kèm adverse impact ratio; AUC theo nhóm kèm CI; dự báo so với thực tế theo nhóm; tỷ lệ duyệt của người đã trả nợ |
| Applicant Detail | bảng hồ sơ holdout xếp theo PD; thẻ hồ sơ đang chọn; 3 lý do SHAP; so với trung vị danh mục |
| Method and Limits | sơ đồ 8 bước và giới hạn dữ liệu |
| Definitions | định nghĩa chỉ số; số đơn có giá trị Unknown theo từng chiều |

Model Quality, Fairness và Applicant Detail khóa `IsHoldout = 1`. Trên trang Threshold, dropdown
ngưỡng không lọc hai đường cong (tương tác đặt "None"), nên đường cong luôn hiện đủ 60 ngưỡng; các
thẻ đọc ngưỡng đang chọn.

Chi phí là **giả định** (LGD và margin chọn trên trang), không phải số đo. Xác suất không phải PD theo
chuẩn Basel.

## Kiểm tra sau khi Refresh

1. Portfolio: 307.511 đơn, 24.825 vỡ nợ, 8,07%.
2. Model Quality: 61.502 đơn holdout; AUC 0,794 (0,787–0,802); decile giảm đơn điệu.
3. Threshold: ngưỡng chi phí thấp nhất 0,18 với LGD 0,60 và margin 0,15.
4. Applicant Detail: chọn hồ sơ 100009 thấy dải B, PD 0,0078, ba lý do.
5. Nếu Refresh báo "A cyclic reference was encountered", đóng hộp lỗi và Refresh lại; lỗi nhất thời
   khi nạp nhiều truy vấn song song.

## Khác so với kế hoạch

- Không có slicer năm hay xu hướng theo tháng: dữ liệu không có ngày.
- Không có bản đồ: không có dữ liệu địa lý.
- Trang Portfolio chưa có thẻ AUC và biểu đồ dải rủi ro (hết chỗ); cả hai nằm ở trang Model Quality.
