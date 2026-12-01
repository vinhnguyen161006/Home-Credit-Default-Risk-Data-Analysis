# Kế hoạch dashboard Power BI — Home Credit Default Risk

Bản này rút gọn từ bản kế hoạch đầy đủ ban đầu (9 trang, khoảng 60 hạng mục) xuống 8 trang và khoảng 45 hạng mục, trong đó khoảng 10 hạng mục là tùy chọn. Mục tiêu là giữ đúng điểm tạo khác biệt cho đồ án, bỏ những phần tốn công mà ít cộng điểm.

## 1. Điểm nhấn của dashboard

Phần lớn dự án Home Credit chỉ dừng ở "tỷ lệ vỡ nợ theo nhóm nhân khẩu". Dashboard này đi hết một chuỗi liền mạch:

**phân khúc rủi ro → hành vi tín dụng → chất lượng mô hình trên holdout → bằng chứng không rò rỉ → ngưỡng quyết định theo chi phí → kiểm tra công bằng → lý do cho từng hồ sơ**

Đây cũng là các yêu cầu bắt buộc của [CLAUDE.md](CLAUDE.md) §5, §7, §8 và §10 (giải thích SHAP ở mức tổng thể và từng hồ sơ, kiểm định AUC đơn biến và bỏ đặc trưng, bảng decile, reliability diagram, Calibration Gap, ngưỡng theo chi phí, công bằng theo giới và tuổi). Chiều sâu đến từ việc nối các mắt xích này với nhau và nói rõ giới hạn của dữ liệu, không đến từ số lượng biểu đồ.

## 2. Danh sách trang

| # | Trang | Câu hỏi trả lời | Cần mô hình? |
| --- | --- | --- | --- |
| 1 | Danh mục (kèm thẻ KPI tổng quan) | Đang cho vay những ai, rủi ro dồn vào đâu? | Không |
| 2 | Yếu tố rủi ro | Nhóm nào vỡ nợ nhiều hơn? | Không |
| 3 | Lịch sử tín dụng | Hành vi trả nợ cũ có báo trước vỡ nợ không? | Không |
| 4 | Chất lượng mô hình | Mô hình xếp hạng và ước lượng xác suất tốt đến đâu? | Có |
| 5 | Ngưỡng quyết định | Nên duyệt đến đâu nếu có chi phí? | Có |
| 6 | Công bằng | Kết quả có lệch theo giới và tuổi không? | Có |
| 7 | Phương pháp và giới hạn | Số liệu này đáng tin đến mức nào? | Không |
| 8 | Chi tiết hồ sơ (drill-through) | Vì sao hồ sơ này bị đánh giá rủi ro cao? | Có |

So với bản đầy đủ: gộp trang Tổng quan vào trang Danh mục, bỏ trang Giải thích mô hình riêng (SHAP toàn cục chuyển thành một biểu đồ trên trang 4, SHAP từng hồ sơ nằm ở trang 8).

## 3. Dữ liệu cần bổ sung vào star schema

Nguyên tắc: thêm cột vào `Fact_Application` thay vì tạo bảng 1:1, giữ mọi quan hệ một chiều từ fact sang dimension. Các bảng kết quả mô hình là bảng độc lập, không nối vào fact.

### Giai đoạn A — không cần mô hình

| # | Bổ sung | Dùng cho |
| --- | --- | --- |
| A1 | `Dim_Gender` (F, M, -1 cho `XNA`) và `GenderKey` trong Fact | Trang 2, 6 |
| A2 | `Dim_IncomeType` từ `NAME_INCOME_TYPE`, có `SortOrder`, gộp nhóm dưới 1.000 hồ sơ vào "Other" | Trang 2 |
| A3 | Cột trong Fact: `EXT_SOURCE_1/2/3`, `EXT_SOURCE_MEAN`, `REGION_RATING_CLIENT`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `FLAG_NO_EMPLOYMENT`, `YEARS_EMPLOYED`, `FLAG_MISSING_EXT_SOURCE_1`, `FLAG_MISSING_OWN_CAR_AGE` | Trang 2 |
| A4 | `Dim_ExtSourceBand`: decile của `EXT_SOURCE_MEAN`, điểm cắt tính trên tập train; dòng không có điểm nào thì khóa `-1` | Trang 2, 3 |
| A5 | Cột `IsHoldout` điền từ `data/splits/holdout_ids.parquet` | Mọi trang |
| A6 | Sáu cột lịch sử trong Fact (xem bên dưới) và hai dimension dải: `Dim_DelinquencyBand`, `Dim_PrevRefusalBand` | Trang 3 |
| A7 | `Dim_Threshold` (0,01–0,60, bước 0,01) và hai tham số what-if `LGD` (0,10–0,90), `Margin` (0,02–0,30). Bảng tham số thuần, không phụ thuộc mô hình | Trang 5, 6 |
| A8 | `Fact_LeakageChecks` phần `CheckType = UnivariateAUC`: AUC đơn biến của mọi cột đặc trưng, tính trên train. Chỉ cần ma trận đặc trưng và `TARGET` | Trang 4 |
| A9 | `Fact_FeatureIV`: `Feature`, `Bin`, `N`, `BadRate`, `WOE`, `IV`, tính trên train | Trang 2 |
| A10 | `Fact_FairnessMetrics` với dòng `Attribute = GenderProxy`: AUC của logistic regression dự đoán `CODE_GENDER` từ các đặc trưng, tính trên train | Trang 6 |

Sáu cột lịch sử: `HAS_BUREAU`, `BURO_HAS_OVERDUE`, `PREV_REFUSED_CNT`, `INST_MAX_DPD`, `INST_LATE_SHARE`, `CC_UTIL_MEAN`. Đây là tên tạm. `data/features/features_v1_full.parquet` đã có `FLAG_NO_*_HISTORY` và `BURO_*`, nhưng `INST_DPD_MAX` và `CC_UTILIZATION_MEAN` không tồn tại với tên đó. Khi làm phải ánh xạ sang cột thật, hoặc tính thêm bằng một truy vấn DuckDB từ silver. Nếu `CC_UTIL_MEAN` mất quá nhiều công thì bỏ hạng mục utilization, không kéo cả giai đoạn.

### Giai đoạn B — sau khi có mô hình

| # | Bổ sung | Dùng cho |
| --- | --- | --- |
| B1 | Điền `PD_Predicted`, `CreditScore`, `Model_Version`; điền `Dim_RiskBand` (dải A–E) | Trang 1, 4, 5, 6 |
| B2 | Cột `DecileKey` (1–10) theo PD, điểm cắt tính trên dự báo out-of-fold của train rồi áp cho mọi dòng | Trang 4 |
| B3 | `Fact_ModelMetrics`: `Model_Version`, `Dataset` (CV hoặc Holdout), `Metric` (AUC, PR_AUC, Brier, KS), `Value`, `CI_Low`, `CI_High`. Tính trong Python vì DAX không tính được khoảng tin cậy | Trang 4 |
| B4 | `Fact_ShapGlobal`: `Model_Version`, `Feature`, `SourcePrefix`, `MeanAbsSHAP`, `Rank` | Trang 4 |
| B5 | `Fact_ThresholdCurve`: với mỗi `Dataset` (OOF, Holdout) và mỗi ngưỡng từ 0,01 đến 0,60, bước 0,01, lưu tổng số hồ sơ (`TotalCount`), số hồ sơ được duyệt (`ApprovedCount`), số vỡ nợ trong nhóm duyệt (`ApprovedDefaultCount`), tổng `AMT_CREDIT` của nhóm duyệt mà vỡ nợ (`ApprovedDefaultCredit`), tổng `AMT_CREDIT` của nhóm bị từ chối nhưng không vỡ nợ (`RejectedRepaidCredit`). Nối một chiều với `Dim_Threshold` | Trang 5 |
| B6 | Bổ sung vào `Fact_FairnessMetrics` (đã tạo ở A10): `Attribute` (giới, nhóm tuổi), `Group`, `N`, `AUC`, `CI_Low`, `CI_High` | Trang 6 |
| B7 | `Fact_ShapLocal`: `SK_ID_CURR`, `Rank` (1–3), `Feature`, `FeatureValue`, `SHAP`. Chỉ cho holdout: 61.502 × 3 ≈ 185 nghìn dòng. Tính bằng `pred_contrib=True` của LightGBM, nối một chiều vào Fact qua `SK_ID_CURR` | Trang 8 |
| B8 | Bổ sung vào `Fact_LeakageChecks` (đã tạo ở A8) phần `CheckType = Ablation`: AUC khi bỏ lần lượt 5 đặc trưng mạnh nhất, cột `DeltaAUC` | Trang 4 |
| B9 | `Fact_ModelCurve` chỉ cho đường ROC (khoảng 100 điểm mỗi mô hình). Tùy chọn | Trang 4 |

Lý do thiết kế B5: LGD và margin là tham số what-if, nhưng chi phí chỉ là tổ hợp tuyến tính của hai tổng đã tính sẵn. Tính sẵn trong Python giúp measure DAX chỉ còn là phép cộng và nhân, thay vì `SUMX(FILTER(...))` trên 61.502 đến 307.511 dòng cho mỗi điểm trên đường cong.

### Đồng bộ với CLAUDE.md

[CLAUDE.md](CLAUDE.md) §4 đã được cập nhật theo kế hoạch này: thêm 5 Dim (`Dim_Gender`, `Dim_IncomeType`, `Dim_ExtSourceBand`, `Dim_DelinquencyBand`, `Dim_PrevRefusalBand`), `Dim_Threshold`, các bảng Fact độc lập, và quy định không dựng `Dim_Customer`, `Fact_BureauLoan`, `Fact_PreviousApplication`.

## 4. Measure DAX cốt lõi

Ngưỡng viết dạng phân số. Mọi measure đặt trong một bảng `_Measures`.

```DAX
Application Count   = COUNTROWS ( Fact_Application )
Default Count       = SUM ( Fact_Application[TARGET] )
Actual Default Rate = DIVIDE ( [Default Count], [Application Count] )
Average PD          = AVERAGE ( Fact_Application[PD_Predicted] )
Calibration Gap     = [Average PD] - [Actual Default Rate]
Risk Index          = DIVIDE ( [Actual Default Rate],
                        CALCULATE ( [Actual Default Rate], REMOVEFILTERS ( Fact_Application ) ) )
Share of Apps       = DIVIDE ( [Application Count], CALCULATE ( [Application Count], ALLSELECTED () ) )
Share of Defaults   = DIVIDE ( [Default Count], CALCULATE ( [Default Count], ALLSELECTED () ) )
```

Trang 5, dùng `Fact_ThresholdCurve`:

```DAX
LGD Value        = SELECTEDVALUE ( LGD[LGD], 0.45 )
Margin Value     = SELECTEDVALUE ( Margin[Margin], 0.10 )
Breakeven PD     = DIVIDE ( [Margin Value], [LGD Value] + [Margin Value] )
Cost Approve Bad = SUM ( Fact_ThresholdCurve[ApprovedDefaultCredit] ) * [LGD Value]
Cost Reject Good = SUM ( Fact_ThresholdCurve[RejectedRepaidCredit] ) * [Margin Value]
Total Cost       = [Cost Approve Bad] + [Cost Reject Good]
Approval Rate    = DIVIDE ( SUM ( Fact_ThresholdCurve[ApprovedCount] ),
                            SUM ( Fact_ThresholdCurve[TotalCount] ) )
Bad Rate Approved = DIVIDE ( SUM ( Fact_ThresholdCurve[ApprovedDefaultCount] ),
                             SUM ( Fact_ThresholdCurve[ApprovedCount] ) )
```

Điểm hòa vốn: duyệt khi `p × LGD < (1 − p) × margin`, tức `p < margin / (LGD + margin)`. Với LGD 0,45 và margin 0,10 là khoảng 0,182. LGD và margin là giả định, phải ghi rõ trên trang.

Trang 6 và 8 đọc trực tiếp `Fact_Application`, vì `Fact_ThresholdCurve` không tách theo giới hay tuổi. Ngưỡng phải lấy vào biến trước, vì bộ lọc boolean của `CALCULATE` không được tham chiếu measure:

```DAX
Selected Threshold     = SELECTEDVALUE ( Dim_Threshold[Threshold], 0.18 )
Approval Rate By Group =
    VAR threshold = [Selected Threshold]
    RETURN DIVIDE (
        CALCULATE ( [Application Count], KEEPFILTERS ( Fact_Application[PD_Predicted] < threshold ) ),
        [Application Count] )
Approval Rate Repaid   = CALCULATE ( [Approval Rate By Group], KEEPFILTERS ( Fact_Application[TARGET] = 0 ) )
```

Tỷ lệ duyệt của nhóm thấp nhất chia cho nhóm cao nhất là chỉ số tác động bất lợi (quy tắc 4/5, ngưỡng 0,8). Đây là thông lệ tham chiếu của Mỹ, không phải nghĩa vụ pháp lý ở Việt Nam. `Approval Rate Repaid` là phép đo equal opportunity: chỉ xét những người đã trả được nợ, nên chênh lệch còn lại không thể giải thích bằng rủi ro thực.

## 5. Nội dung từng trang

### Trang 1 — Danh mục (kèm KPI tổng quan)

| Hạng mục | Nội dung | Ưu tiên |
| --- | --- | --- |
| 1.1 Thẻ KPI | Application Count (307.511), Default Count (24.825), Actual Default Rate (8,07%), tổng `AMT_CREDIT`, AUC holdout (từ B3) | Bắt buộc |
| 1.2 Cơ cấu theo loại hợp đồng | Số đơn, tỷ lệ, Actual DR theo `Dim_ContractType` | Bắt buộc |
| 1.3 Tập trung rủi ro | Share of Apps và Share of Defaults theo `Dim_Organization` hoặc `Dim_Occupation` (biểu đồ Pareto hoặc thanh đôi) | Bắt buộc |
| 1.4 Rủi ro theo dải điểm A–E | Count, Actual DR, Average PD theo `Dim_RiskBand`, kiểm tra tăng đơn điệu | Bắt buộc, cần B1 |
| 1.5 Phân bố `AMT_CREDIT` và `AMT_INCOME_TOTAL` | Histogram theo bin; dùng trung vị chứ không dùng trung bình vì thu nhập lệch | Nên có |
| 1.6 Tỷ lệ của tổng | `SUM(AMT_ANNUITY) / SUM(AMT_INCOME_TOTAL)` đặt cạnh trung vị của `ANNUITY_INCOME_RATIO` | Nên có |

### Trang 2 — Yếu tố rủi ro

| Hạng mục | Nội dung | Ưu tiên |
| --- | --- | --- |
| 2.1 Xếp hạng phân khúc | Actual DR, Risk Index, n, đường tham chiếu 8,07%; tô mờ nhóm dưới 1.000 hồ sơ | Bắt buộc |
| 2.2 Field parameter | Một biểu đồ dùng chung, người xem đổi chiều giữa nghề, trình độ, loại thu nhập, hôn nhân, cư trú, nhóm tuổi, nhóm thu nhập, loại hợp đồng; tiêu đề tự đổi theo lựa chọn | Bắt buộc |
| 2.3 Tuổi | Actual DR theo `Dim_AgeBand`, kèm Share of Apps và Share of Defaults | Bắt buộc |
| 2.4 EXT_SOURCE theo decile | Actual DR theo `Dim_ExtSourceBand`, kỳ vọng giảm đơn điệu | Bắt buộc |
| 2.5 Ma trận tuổi × vùng | Heatmap Actual DR theo `Dim_AgeBand` × `REGION_RATING_CLIENT`, có conditional formatting | Bắt buộc |
| 2.6 Gánh nặng nợ | Actual DR theo dải `CREDIT_INCOME_RATIO`; tín hiệu yếu, đáng nhấn mạnh như phát hiện phản trực giác | Nên có |
| 2.7 Thiếu dữ liệu như tín hiệu | Actual DR khi `EXT_SOURCE_1` thiếu so với khi có; khi `OWN_CAR_AGE` thiếu so với khi có | Nên có |
| 2.8 Key influencers và decomposition tree | Visual có sẵn của Power BI, phân tích `TARGET = 1` theo các Dim. Cần model ở chế độ Import; chú thích "gợi ý giả thuyết, không phải quan hệ nhân quả" | Nên có |
| 2.9 Bảng IV | Xếp hạng sức mạnh biến theo IV, tô màu theo ngưỡng Siddiqi (dưới 0,02 vô dụng; 0,02–0,1 yếu; 0,1–0,3 trung bình; 0,3–0,5 mạnh; trên 0,5 đáng ngờ). Cần A9 | Nên có |

### Trang 3 — Lịch sử tín dụng

| Hạng mục | Nội dung | Ưu tiên |
| --- | --- | --- |
| 3.1 Mức trễ nặng nhất | Actual DR theo `Dim_DelinquencyBand` (không có lịch sử, chưa từng trễ, 1–30, 31–60, 61–90, trên 90 ngày); chú thích nhóm trên 90 ngày có thể là hiện tượng dữ liệu | Bắt buộc |
| 3.2 Tỷ lệ kỳ trả muộn | Actual DR theo dải `INST_LATE_SHARE` | Bắt buộc |
| 3.3 Hồ sơ trước bị từ chối | Actual DR theo `Dim_PrevRefusalBand` | Bắt buộc |
| 3.4 Thin-file | Actual DR khi `HAS_BUREAU = 0` so với `= 1`, kèm Share of Apps | Bắt buộc |
| 3.5 Quá hạn ở bureau | Actual DR theo `BURO_HAS_OVERDUE` | Nên có |
| 3.6 Độ phủ lịch sử | Phần trăm khách có bureau, previous application, POS, thẻ tín dụng, installments (từ các cờ `FLAG_NO_*_HISTORY`) | Bắt buộc |
| 3.7 Utilization thẻ | Actual DR theo dải `CC_UTIL_MEAN`; không nguồn nào công bố, nên là phát hiện riêng nếu tính được | Tùy chọn |

### Trang 4 — Chất lượng mô hình (khóa bộ lọc `IsHoldout = 1`)

Mọi measure trên trang này bọc trong `CALCULATE ( ..., KEEPFILTERS ( Fact_Application[IsHoldout] = 1 ) )`, đồng thời đặt bộ lọc mức trang và khóa lại. Kiểm tra tổng số dòng là 61.502.

| Hạng mục | Nội dung | Ưu tiên |
| --- | --- | --- |
| 4.1 Bảng chỉ số | AUC, PR-AUC, Brier, KS kèm khoảng tin cậy; cột CV và Holdout; so sánh `full` với `no_ext_source` | Bắt buộc |
| 4.2 Bảng decile | Theo `DecileKey`: n, số vỡ nợ, Actual DR, Average PD; điều kiện chấp nhận là Actual DR giảm đơn điệu | Bắt buộc |
| 4.3 Reliability diagram | Average PD so với Actual DR theo decile, có đường 45° | Bắt buộc |
| 4.4 Calibration Gap theo phân khúc | Calibration Gap theo `Dim_RiskBand` hoặc `Dim_ContractType` | Bắt buộc |
| 4.5 Gains | Phần trăm vỡ nợ nằm trong 10% và 20% hồ sơ rủi ro nhất | Nên có |
| 4.6 SHAP toàn cục | Top 15 đặc trưng theo `MeanAbsSHAP` và tổng theo tiền tố nguồn (APP_, BURO_, PREV_, INST_, ...) | Nên có |
| 4.7 Bằng chứng không rò rỉ | Hai bảng từ `Fact_LeakageChecks`: top 10 AUC đơn biến cạnh đường ngưỡng 0,95, và AUC khi bỏ lần lượt 5 đặc trưng mạnh nhất kèm mức giảm so với mô hình đầy đủ. Ít dự án có phần này | Bắt buộc |
| 4.8 Đường ROC | Hai đường `full` và `no_ext_source`, có đường chéo | Tùy chọn |

### Trang 5 — Ngưỡng quyết định

| Hạng mục | Nội dung | Ưu tiên |
| --- | --- | --- |
| 5.1 Tham số what-if | Slicer ngưỡng, LGD (0,10–0,90), margin (0,02–0,30), lọc `Dataset` | Bắt buộc |
| 5.2 Đường đánh đổi | Approval Rate và Bad Rate Approved theo ngưỡng | Bắt buộc |
| 5.3 Đường chi phí | Total Cost theo ngưỡng, đánh dấu điểm thấp nhất và Breakeven PD | Bắt buộc |
| 5.4 Ma trận nhầm lẫn theo tiền | Duyệt đúng, duyệt sai, từ chối đúng, từ chối sai, theo số đơn và theo `AMT_CREDIT` | Nên có |
| 5.5 Ghi chú giả định | LGD và margin là giả định, đơn vị tiền không công bố, không có reject inference | Bắt buộc |
| 5.6 Ba vùng quyết định | Duyệt (PD dưới PD* − 0,035), xem xét (trong khoảng PD* ± 0,035), từ chối (trên PD* + 0,035); số đơn và Actual DR mỗi vùng. Đọc từ `Fact_ThresholdCurve` tại hai ngưỡng biên, không cần dữ liệu mới | Nên có |

### Trang 6 — Công bằng (theo giới và nhóm tuổi, trên holdout)

| Hạng mục | Nội dung | Ưu tiên |
| --- | --- | --- |
| 6.1 Tỷ lệ duyệt theo nhóm | `Approval Rate By Group` theo giới và nhóm tuổi tại ngưỡng đã chọn, đặt cạnh Actual DR, kèm tỷ lệ so với nhóm cao nhất và đường 0,8 | Bắt buộc |
| 6.2 AUC theo nhóm | AUC và khoảng tin cậy từ `Fact_FairnessMetrics` | Bắt buộc |
| 6.3 Calibration Gap theo nhóm | Phép đo quan trọng nhất: PD dự báo có khớp tỷ lệ vỡ nợ thực tế trong từng nhóm không | Bắt buộc |
| 6.4 Equal opportunity | `Approval Rate Repaid` theo giới và nhóm tuổi: trong số người đã trả được nợ, nhóm nào bị từ chối nhiều hơn | Bắt buộc |
| 6.5 Biến proxy | Card hiển thị AUC dự đoán giới tính từ các đặc trưng (A10). AUC cao nghĩa là bỏ cột giới tính khỏi mô hình chưa đủ để loại thiên lệch | Nên có |

Phạm vi dừng ở đo và báo cáo. Kết quả phải được công bố kể cả khi bất lợi. Tuyệt đối không dùng giới tính hay tuổi làm quy tắc quyết định.

### Trang 7 — Phương pháp và giới hạn

Một trang chữ, không cần số liệu động. Nội dung:
- Ba giới hạn của dữ liệu ở [CLAUDE.md](CLAUDE.md) §1: không có ngày tuyệt đối, xác suất không phải PD theo chuẩn Basel, mọi đo lường dựa trên holdout tách từ `application_train`.
- Holdout 20% tách trước khi tổng hợp đặc trưng; xác suất đã hiệu chỉnh isotonic; điểm tín dụng neo 600, odds nhân đôi mỗi 20 điểm.
- Cấu trúc chi phí giả định và đơn vị tiền không công bố.

### Trang 8 — Chi tiết hồ sơ (drill-through)

Nhận drill-through qua `SK_ID_CURR` từ bảng hoặc biểu đồ ở trang 4 và 6. Chỉ áp dụng cho hồ sơ holdout, để lý do phản ánh dự báo ngoài mẫu.

| Hạng mục | Nội dung | Ưu tiên |
| --- | --- | --- |
| 8.1 Thẻ hồ sơ | `SK_ID_CURR`, PD, `CreditScore`, dải rủi ro, quyết định tại ngưỡng đang chọn | Bắt buộc |
| 8.2 Top 3 lý do | Biểu đồ thanh từ `Fact_ShapLocal`: tên đặc trưng, giá trị của hồ sơ, đóng góp SHAP (dương là tăng rủi ro) | Bắt buộc |
| 8.3 So với trung vị | Các tỷ lệ chính của hồ sơ (`CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `EXT_SOURCE_MEAN`) đặt cạnh trung vị toàn danh mục | Nên có |

Không tạo tên giả; chỉ hiển thị `SK_ID_CURR`. Không hiển thị giới tính hay tuổi như một lý do, kể cả khi SHAP xếp chúng vào top 3: lọc các đặc trưng đó khỏi `Fact_ShapLocal` khi xuất.

## 6. Số tham chiếu để kiểm tra kết quả

Các số này lấy từ README, bài viết và kernel cộng đồng, không qua bình duyệt, và định nghĩa phân khúc khác nhau giữa các nguồn. Chỉ dùng để đối chiếu hướng và mức độ; luôn tính lại trên dữ liệu của mình.

| Hạng mục | Giá trị tham chiếu |
| --- | --- |
| Tổng quan | 307.511 đơn, 24.825 vỡ nợ, tỷ lệ 8,07% |
| Tuổi | dưới 25 tuổi khoảng 12,3%, từ 65 tuổi trở lên khoảng 3,7% |
| Giới tính | nam khoảng 10,1%, nữ khoảng 7,0% |
| Loại hợp đồng | tiền mặt khoảng 8,3% (90,5% số đơn), revolving khoảng 5,5% |
| `EXT_SOURCE_2` theo decile | thấp nhất khoảng 18,3%, cao nhất khoảng 3,0% |
| Vùng hạng 3 so với hạng 1 | khoảng 11,1% so với 4,8% |
| Từng trễ góp 61–90 ngày | khoảng 14,4%, chưa từng trễ khoảng 6,8% |
| Từ chối từ 2 lần trở lên ở hồ sơ trước | khoảng 11,6%, chưa từng bị từ chối khoảng 7,1% |
| Thin-file (không có bureau) | khoảng 10,1% so với 7,7% (chỉ từ snippet, kiểm tra kỹ) |
| `CREDIT_INCOME_RATIO` | chỉ dao động khoảng 7,2% đến 8,8%, tín hiệu yếu |
| AUC LightGBM làm cẩn thận | khoảng 0,79 trên holdout; lời giải Kaggle hạng nhất 0,8057 trên private leaderboard |

Điều kiện nghiệm thu của [CLAUDE.md](CLAUDE.md) §7 vẫn áp dụng: AUC holdout trong khoảng 0,74–0,80; vượt 0,85 là cảnh báo rò rỉ cần dừng và điều tra.

## 7. Các bẫy cần tránh

1. **Dùng accuracy làm KPI.** Đoán tất cả là không vỡ nợ đã đạt 91,93%. Dùng AUC, PR-AUC, Brier, chi phí.
2. **Lẫn train với holdout trên trang 4 và 6.** Khóa `IsHoldout = 1`. Với các trang còn lại, dự báo trên dòng train phải là dự báo out-of-fold, không phải in-sample, nếu không Calibration Gap và gains đẹp giả tạo.
3. **Gọi `PD_Predicted` là PD Basel.** Gọi là "xác suất khó khăn thanh toán dự báo (đã hiệu chỉnh)".
4. **Vẽ xu hướng theo tháng, quý, năm.** Dữ liệu không có ngày tuyệt đối, không có vintage, không dùng YoY hay YTD.
5. **Trung bình của tỷ lệ.** `AVERAGE(CREDIT_INCOME_RATIO)` khác `SUM(AMT_CREDIT) / SUM(AMT_INCOME_TOTAL)`; ghi rõ đang dùng loại nào. Actual DR của tổng phải là tổng vỡ nợ chia tổng hồ sơ, không phải trung bình các tỷ lệ phân khúc.
6. **Nhóm quá nhỏ.** Luôn hiển thị n bên cạnh tỷ lệ; tô mờ nhóm dưới 1.000 hồ sơ.
7. **Quan hệ hai chiều.** Giữ mọi quan hệ một chiều; tắt auto date/time; đặt aggregation mặc định của `TARGET`, `PD_Predicted` và các cột tỷ lệ là không tổng hợp.
8. **Tên giả và đơn vị tiền.** Chỉ hiển thị `SK_ID_CURR`; không gắn nhãn VND hay USD.

## 8. Thiết kế chung

- Bố cục chữ Z: KPI ở trên, biểu đồ chính ở giữa, chi tiết ở dưới. Mỗi trang tối đa 6 đến 8 biểu đồ.
- Một bảng màu đỏ–xanh nhất quán cho rủi ro, một màu trung tính cho số lượng.
- Dimension có thứ tự (tuổi, thu nhập, dải điểm, trình độ, decile) phải sắp theo cột `SortOrder`. Ẩn dòng `-1` khỏi biểu đồ chính.
- Thanh điều hướng giữa các trang bằng nút bookmark ở mọi trang.
- Đường tham chiếu 8,07% trên mọi biểu đồ tỷ lệ vỡ nợ.

## 9. Thứ tự làm việc

1. **Giai đoạn A (làm được ngay, không cần mô hình):**
   - Dữ liệu: A1–A10. Ba bảng Task 12 được giữ trong database nhưng không import vào Power BI (mục 11).
   - Model Power BI: tạo quan hệ thủ công một chiều, sort theo `SortOrder`, tắt auto date/time, dựng bảng `_Measures` với toàn bộ measure ở mục 4 (measure dùng PD trả về trống cho đến giai đoạn B).
   - Trang 1 (trừ mục 1.4 và thẻ AUC), trang 2 (gồm 2.8 và 2.9), trang 3 (gồm 3.7 nếu tính được), trang 7.
   - Khung trang 5: slicer ngưỡng, LGD, margin và thẻ Breakeven PD chạy được ngay; các đường cong chờ B5.
   - Một phần trang 4 và 6: bảng AUC đơn biến (A8) và thẻ biến proxy (A10).
   - Kiểm tra số: 307.511 đơn, 24.825 vỡ nợ, tỷ lệ 8,07%; không cột nào có AUC đơn biến trên 0,95.
2. **Giai đoạn B (sau khi có mô hình đã hiệu chỉnh):** thực hiện B1–B8, rồi hoàn thiện trang 4, 5, 6, 8 và bổ sung mục 1.4 cùng thẻ AUC ở trang 1. Xuất các bảng B3–B8 bằng một script cố định đọc từ MLflow, gắn `Model_Version`.
3. **Tùy chọn nếu còn thời gian:** B9 (ROC), ma trận nhầm lẫn theo tiền.

A8 và A9 đọc ma trận đặc trưng, nên cần merge nhánh `task-6-features` vào trước, hoặc ít nhất dùng file `data/features/features_v1_full.parquet` đã có trên đĩa.

Tiêu chí xong cho từng trang: tiêu đề nêu một câu hỏi kinh doanh, có ít nhất một nhận xét bằng số trong phụ đề, và mọi tỷ lệ đều hiển thị kèm n.

## 10. Đã bỏ so với bản đầy đủ

Những phần dưới đây được bỏ có chủ ý vì khó, tốn công, hoặc ít cộng điểm so với một đồ án môn học:

- Câu chữ reason code tự sinh (`ReasonText`); trang 8 chỉ hiện tên đặc trưng, giá trị và SHAP.
- Biểu đồ WOE theo bin, so sánh cửa sổ thời gian 3/6/12/24 tháng bằng IV.
- Mô hình challenger làm cột trong Fact (`PD_Challenger`, `Score_Challenger`), swap-set, `Dim_Model`. So sánh `full` và `no_ext_source` chỉ làm ở mức bảng chỉ số.
- Đường cong KS, Precision–Recall, ECE, slope và intercept hiệu chỉnh. KS và PR-AUC vẫn có ở dạng số trong bảng chỉ số.
- PSI giữa train và test, PSI giữa train và holdout (CLAUDE.md §1 xếp giám sát drift ngoài phạm vi).
- Tooltip page, bookmark "Story mode".
- Bảng tra điểm, ngưỡng theo phân khúc.
- FPR/FNR theo nhóm, fairness theo ngưỡng.
- `Dim_RegionRating`, `Dim_UtilizationBand`, `Dim_BureauStatus` (dùng cột trực tiếp hoặc bỏ).

## 11. Quyết định đã chốt

1. **Mở rộng star schema theo mục 3.** [CLAUDE.md](CLAUDE.md) §4 đã cập nhật cho khớp. Lý do: giới tính, `EXT_SOURCE` và lịch sử tín dụng là ba nhóm tín hiệu mạnh nhất, mà schema cũ không có nhóm nào; thiếu chúng thì trang 2, 3 và 6 không làm được.

2. **Trang 1–3 đọc toàn bộ 307.511 dòng, kể cả holdout.** Lý do:
   - Đây là trang mô tả danh mục, cần khớp các số chuẩn 307.511 đơn, 24.825 vỡ nợ, 8,07%.
   - Rủi ro rò rỉ thực tế không có: danh sách đặc trưng đã khai báo sẵn trong `configs/features.yml` và tiêu chí lọc cột đã cố định từ trước ([CLAUDE.md](CLAUDE.md) §6), nên những gì thấy trên dashboard không thể quay lại ảnh hưởng mô hình.

   Hai ràng buộc đi kèm:
   - Không sửa `configs/features.yml` hay siêu tham số dựa trên điều quan sát được từ dashboard.
   - Mọi thứ phục vụ mô hình đều tính trên train: điểm cắt `Dim_ExtSourceBand`, điểm cắt `DecileKey`, AUC đơn biến (A8), IV (A9), biến proxy (A10).

   Trang 4, 6 và 8 vẫn khóa `IsHoldout = 1`.

3. **Giữ `Dim_Customer`, `Fact_BureauLoan`, `Fact_PreviousApplication` của Task 12 trong database** (người dùng quyết định giữ, không gỡ). Chúng nằm ngoài dashboard:
   - Khi Get data trong Power BI không import ba bảng này. Model chỉ gồm `Fact_Application`, các `Dim_*` và ba bảng kết quả độc lập.
   - Giới tính lấy từ `Dim_Gender` (khóa `-1` cho `XNA`), không lấy từ `Dim_Customer`, vì bảng đó gán `CODE_GENDER = 'Unknown'`, trái [CLAUDE.md](CLAUDE.md) §3.6.
   - Cái giá chấp nhận: `make serve` nạp chậm hơn (khoảng 8 phút, phần lớn do hai bảng 1,7 triệu dòng).
