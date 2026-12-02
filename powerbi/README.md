# Power BI

Tám trang báo cáo trong một file `HomeCredit.pbix`, nối trực tiếp vào SQL Server. File nhị phân nên
git không hiện diff; mọi thay đổi xem trong Power BI Desktop.

## Nạp mart trước ML

File `.env` ở thư mục gốc repository đã được cấu hình Windows Authentication và được Git ignore.
Với SQL Authentication, dạng cấu hình thay thế là:

```text
MSSQL_HOST=localhost
MSSQL_PORT=1433
MSSQL_DATABASE=HomeCredit
MSSQL_TRUSTED_CONNECTION=false
MSSQL_SA_PASSWORD=your-existing-sa-password
```

Đặt `MSSQL_TRUSTED_CONNECTION=true` để dùng Windows Authentication; khi đó không cần khai báo
`MSSQL_SA_PASSWORD` và tiến trình phải chạy dưới tài khoản Windows được SQL Server cấp quyền. Thay
host và port bằng địa chỉ TCP thực tế của SQL Server. Tài khoản cần quyền tạo database nếu
`MSSQL_DATABASE` chưa tồn tại, cùng quyền tạo/thay bảng trong database đích. Không dùng
`make mssql-up` nếu đã có SQL Server đang chạy.

Chạy `make serve` để tạo mart từ bảy Silver Parquet rồi nạp các bảng mart vào database. Nếu không có lệnh
`make`, chạy lần lượt `uv run python -m hcr.serving.build_star` và
`uv run python -m hcr.serving.load_sqlserver`.

Muốn chạy từng bước trong VS Code/Jupyter thay vì nhập lệnh, mở
[`notebooks/04_serving_workflow.ipynb`](../notebooks/04_serving_workflow.ipynb). Chọn kernel `.venv`;
notebook kiểm tra Silver files, dựng mart và kiểm tra kết nối. Xử lý raw CSV và publish vào SQL
Server là các lựa chọn bật riêng; notebook không tự khởi động SQL Server.

## Mart theo CLAUDE.md §4

Database còn ba bảng của Task 12 (`Dim_Customer`, `Fact_BureauLoan`, `Fact_PreviousApplication`). Khi Get data **không tick** ba bảng này; giới tính lấy từ `Dim_Gender`.

- Fact: `Fact_Application` (307.511 dòng, một dòng một đơn vay).
- 15 dimension: `Dim_Occupation`, `Dim_Organization`, `Dim_Education`, `Dim_ContractType`,
  `Dim_HousingType`, `Dim_FamilyStatus`, `Dim_AgeBand`, `Dim_IncomeBand`, `Dim_RiskBand`,
  `Dim_Gender`, `Dim_IncomeType`, `Dim_ExtSourceBand`, `Dim_DelinquencyBand`,
  `Dim_PrevRefusalBand`, và `Dim_Threshold` (bảng tham số, không có quan hệ).
- Bảng kết quả độc lập, không nối với fact: `Fact_LeakageChecks` (AUC đơn biến),
  `Fact_FeatureIV` (IV theo bin), `Fact_FairnessMetrics` (biến proxy giới tính).

Chạy `make dashboard-inputs` trước `make serve` để sinh ba bảng kết quả độc lập. Cả ba chỉ tính trên
tập train, nên không dòng holdout nào ảnh hưởng đến chúng.

## Mở dự án Power BI

`HomeCredit.pbix` được làm và sửa trực tiếp trong Power BI Desktop. Measure, bảng và trang chỉ sửa
trong Desktop rồi **File → Save**.

Thứ tự lần đầu: `make dashboard-inputs`, `make serve`, rồi mở `powerbi/HomeCredit.pbix` bằng Power BI
Desktop. Desktop hỏi thông tin đăng nhập SQL Server ở lần đầu; bấm **Refresh** để nạp dữ liệu.

Địa chỉ SQL Server là hai tham số `SqlServer` (dạng `host,port`) và `SqlDatabase`. Trên máy có cổng
khác, đổi ở **Transform data → Edit parameters** cho khớp `MSSQL_HOST`, `MSSQL_PORT`, `MSSQL_DATABASE`
trong `.env`.

Cần Power BI Desktop bản gần đây (mức tương thích mô hình 1606).

## Mô hình ngữ nghĩa

- Nạp: `Fact_Application`, 15 `Dim_*`, `Fact_LeakageChecks`, `Fact_FeatureIV`, `Fact_FairnessMetrics`.
- **Không nạp** `Dim_Customer`, `Fact_BureauLoan`, `Fact_PreviousApplication`: ba bảng của Task 12 vẫn
  nằm trong database nhưng ngoài dashboard. Cột `CustomerKey` của fact cũng bị bỏ.
- 14 quan hệ một chiều từ `Fact_Application` sang dimension, khớp `FOREIGN_KEYS` của
  `load_sqlserver.py`.
- Auto date/time tắt. Mọi cột đặt "không tổng hợp"; mọi con số đi qua measure.
- Cột khóa, `SortOrder` và các cột biên được ẩn; 8 dimension có thứ tự sắp theo `SortOrder`.
- Bảng chọn rời (không có quan hệ): `Portfolio Metric`, `Risk Metric`, `Risk Segment`, `History Source`,
  `LGD`, `Margin`. Measure đọc dòng đang chọn rồi `SWITCH`, nên không cần field parameter.
- Cột tính trên fact: `Population` (Train hoặc Holdout) và ba dải `Credit Band`, `Credit Income Band`,
  `Late Share Band`, mỗi dải có cột thứ tự.

## Tám trang

Khung chung theo template DataCo: cột điều hướng trái rộng 133 px (nút trang, 4 bộ lọc, nút Reset
Filters), dải tiêu đề kèm nút chọn loại hợp đồng, thẻ KPI và thẻ nhận xét bằng ảnh SVG do measure
dựng. Bảng xếp hạng cũng là ảnh SVG (measure `Segment Ranking`, `Information Value Ranking`,
`Univariate AUC Ranking`) vì bảng gốc không hiện cột measure trong báo cáo này. Ô giữ chỗ giai đoạn B
là ảnh SVG tĩnh viền nét đứt (measure `Panel *`).

| Trang | Nội dung |
| --- | --- |
| Portfolio | dải 6 thẻ KPI chọn được; chỉ số đã chọn theo nghề; donut trình độ; thanh nhiều màu theo loại thu nhập; cột kép theo cư trú; đường nét đứt theo dải khoản vay kèm nhận xét |
| Risk Factors | chọn chỉ số và chiều (8 chiều); scatter, bảng xếp hạng nhóm (chấm màu theo risk index, nhóm dưới 1.000 đơn tô xám), ba thẻ, nhận xét tự sinh, cột theo tuổi, cột nhóm tuổi × vùng |
| Signals | 5 thẻ thiếu dữ liệu và IV; decile `EXT_SOURCE`; bảng IV có nhãn Strong/Medium/Weak; dải `CREDIT_INCOME_RATIO`; thiếu và có tín hiệu |
| Credit History | combo mức trễ nặng nhất, từ chối trước, độ phủ 5 nguồn (cột chồng 100%), dải kỳ trả muộn, nhận xét |
| Model Quality | 3 thẻ; bảng AUC đơn biến kèm đường 0.95; 3 ô giữ chỗ giai đoạn B. Khóa `IsHoldout = 1` |
| Threshold | 3 dropdown ngưỡng, LGD, margin; 2 thẻ; ô giả định; 2 ô giữ chỗ đường cong |
| Fairness | thẻ AUC biến proxy giới tính; tỷ lệ vỡ nợ theo giới và tuổi; ô giữ chỗ giai đoạn B. Khóa `IsHoldout = 1` |
| Method and Limits | 4 thẻ số liệu; sơ đồ 8 bước; 4 ghi chú giới hạn dữ liệu |

Các measure dùng `PD_Predicted` trả về trống cho tới giai đoạn B. Các measure chi phí và đường cong
ngưỡng đọc `Fact_ThresholdCurve`, thêm ở giai đoạn B.

## Khác so với template và kế hoạch

- Không có slicer năm, so sánh năm trước hay xu hướng theo tháng: dữ liệu không có ngày. Hàng dưới thẻ
  KPI so bộ lọc hiện tại với toàn danh mục.
- Không có bản đồ và Deneb: không có dữ liệu địa lý; thay bằng biểu đồ cột.
- Chưa làm: Key influencers (2.8), đường tham chiếu 8,07% trên biểu đồ, đồng bộ slicer giữa các
  trang. Các nhận xét tự sinh chỉ xét nhóm từ 1.000 đơn trở lên.
- Giá trị tham chiếu như 8,07% không gõ vào trang; thẻ luôn đọc từ dữ liệu.

## Kiểm tra sau khi mở

1. Trang Portfolio: thẻ đầu ghi 307.511 đơn, thẻ thứ hai 24.825 vỡ nợ, thẻ thứ ba 8,07%.
2. Trang Model Quality: bộ lọc trang giữ đúng 61.502 đơn holdout.
3. Model view: 14 quan hệ, tất cả một chiều.
4. Nếu Desktop báo "A cyclic reference was encountered" khi Refresh, đóng hộp lỗi và Refresh lại;
   lỗi này nhất thời khi nạp nhiều truy vấn song song.

## Bốn quy tắc mô hình ngữ nghĩa

1. **Mọi quan hệ một chiều**, từ fact sang dimension. Quan hệ hai chiều làm mẫu số của measure tỷ
   lệ bị lọc theo điều kiện tử số, cho ra kết quả bằng 100% — trông như một con số, thực ra là một
   lỗi.
2. **Quan hệ tạo thủ công**, không dùng auto-detect.
3. **Ngưỡng trong DAX viết dạng phân số.** `DIVIDE` trả giá trị 0–1, nên viết `> 0.07`, không viết
   `> 7`. Định dạng phần trăm đặt ở thuộc tính hiển thị, không đặt trong công thức.
4. **Tắt auto date/time.** Dữ liệu không có cột ngày nào, nên tính năng này chỉ sinh bảng ẩn vô
   ích và làm phình mô hình.
