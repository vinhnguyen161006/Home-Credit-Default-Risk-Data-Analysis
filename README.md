# Home Credit Default Risk

Chấm điểm rủi ro vỡ nợ cho đơn vay tiêu dùng trên bộ dữ liệu Home Credit: 8 bảng quan hệ, ~58,4 triệu
dòng, 307.511 đơn có nhãn (8,07% vỡ nợ).

Đầu ra:

1. Xác suất vỡ nợ đã hiệu chỉnh (isotonic), điểm tín dụng và dải A–E.
2. Ngưỡng duyệt chọn theo cấu trúc chi phí **giả định**, không dùng 0,5.
3. Star schema trên SQL Server và dashboard Power BI mười một trang.

Xác suất **không** phải PD theo chuẩn Basel: ngưỡng định nghĩa nhãn không được công bố.

## Chạy

Cần Python 3.12, [uv](https://docs.astral.sh/uv/), Docker và Power BI Desktop. Tải dữ liệu từ
[Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data) vào `data/raw/`.

```bash
uv sync --locked
cp .env.example .env    # đổi MSSQL_SA_PASSWORD; cổng SQL Server chỉ khai báo ở MSSQL_PORT
make mssql-up           # SQL Server trên Docker
make all                # bước 1-8, dừng ngay khi một gate fail
make readme             # ghi số liệu từ MLflow vào phần Kết quả
make check              # ruff, mypy, pytest
```

Holdout chỉ được đọc **một lần**. Lần chạy `make all` đầu tiên đọc nó ở bước 8, sau khi mô hình đã đóng
băng. Từ lần sau, bước 7 tự bỏ qua và bước 8 dùng lại kết quả đánh giá cũ. Chạy lại `make all` cho bronze,
silver, holdout và manifest giống hệt từng byte; cột tổng hợp số thực lệch ở bit cuối (DuckDB cộng
song song), nên điểm lệch dưới 1e-5 và AUC holdout lệch 2e-6. `make help` liệt kê target của từng bước; `--from N --to M` trong
`python -m hcr.pipeline.run_all` chạy một đoạn.

Dashboard: xem [powerbi/README.md](powerbi/README.md).

## Kiến trúc

```text
CSV ──1──▶ bronze Parquet ──2,3──▶ silver Parquet ──4──▶ holdout ids
                                         │                  │
                                         └──────5───────────┴──▶ features Parquet (~540 cột)
                                                                    │ 6 gate rò rỉ
                                                                    ▼
                         MLflow ◀──7── LightGBM CV + isotonic + ngưỡng chi phí
                                                                    │
                                    8: holdout (một lần), mart Parquet ──▶ SQL Server ──▶ Power BI
```

Lớp tính toán (DuckDB, Polars, LightGBM trên Parquet) tách khỏi lớp phục vụ: SQL Server chỉ giữ mart
nhỏ cho Power BI, không chứa dữ liệu thô. Mỗi bước là module Python nhận đường dẫn vào và ghi đường
dẫn ra mới, không ghi đè đầu vào.

| # | Bước | Lệnh | Gate dừng pipeline |
| --- | --- | --- | --- |
| 1 | Ingest CSV sang Parquet | `make ingest` | |
| 2 | Hợp đồng dữ liệu (Pandera) | `make contracts` | số dòng, số cột, dtype, khóa chính duy nhất |
| 3 | Silver: 7 bẫy giá trị, cờ thiếu | `make silver` | không còn `365243`, mọi `DAYS_*` ≤ 0 |
| 4 | Tách holdout 20% phân tầng | `make split` | train ∩ holdout rỗng, lệch `TARGET` < 0,1 điểm % |
| 5 | Tổng hợp hai tầng bằng DuckDB | `make features` | số dòng sau join = số đơn |
| 6 | Lọc cột, gate chất lượng và rò rỉ | `make gates` | không cột vô cực, không AUC đơn biến > 0,95 |
| 7 | Baseline, LightGBM CV 5 fold, hiệu chỉnh, ngưỡng | `make train` | AUC giữa các fold lệch < 0,02 (cảnh báo) |
| 8 | Holdout, bảng kết quả, star schema, SQL Server | `make serve` | FK đủ, fact = 307.511 dòng |

**Bước 4 luôn xong trước bước 5**: tổng hợp trước khi chia là nguồn rò rỉ số một. `flow.py` từ chối
mọi thứ tự khác.

Chống rò rỉ: mọi biến đổi phụ thuộc dữ liệu nằm trong `sklearn.pipeline.Pipeline`, fit trong fold.
Không SMOTE; mất cân bằng xử lý bằng `scale_pos_weight`. Hai cấu hình đặc trưng: `full`, và
`no_ext_source` (bỏ điểm bên thứ ba) dùng cho phân tích nghiệp vụ và SHAP.

Star schema: `Fact_Application` (một dòng một đơn, 17 FK nguyên, không FK null) cùng 17 `Dim_*` có
dòng `-1` và `SortOrder`. Các bảng kết quả `Fact_ModelMetrics`, `Fact_ThresholdCurve`,
`Fact_FairnessMetrics`, `Fact_ShapGlobal`, `Fact_ShapLocal` và `Fact_LeakageChecks` nằm cạnh
fact. Nạp qua bảng `stg_*`, đổi tên trong một transaction, rồi tạo PK và FK thật.

## Kết quả

<!-- BEGIN GENERATED METRICS -->
### Model sequence (5-fold CV on training rows)

| Step | Model | AUC | Expected |
| --- | --- | --- | --- |
| 0 | Constant base rate | 0.500 (95% CI 0.496 to 0.504) | 0.500 |
| 1 | Logistic, EXT_SOURCE only | 0.722 (95% CI 0.718 to 0.727) | ~0.70 |
| 2 | Logistic, application + ratios | 0.748 (95% CI 0.744 to 0.752) | ~0.74 |
| 3 | LightGBM, all features | 0.791 (95% CI 0.787 to 0.795) | 0.78-0.79 |
| 4 | LightGBM without EXT_SOURCE | 0.767 (95% CI 0.763 to 0.771) | ~0.74 |

### Holdout acceptance (read once)

| Configuration | Holdout AUC | PR-AUC | Brier | CV AUC | CV minus holdout |
| --- | --- | --- | --- | --- | --- |
| full | 0.794 (95% CI 0.787 to 0.802) | 0.289 | 0.0650 | 0.791 | -0.004 |
| no_ext_source | 0.772 (95% CI 0.764 to 0.780) | 0.255 | 0.0668 | 0.767 | -0.006 |

### Calibration and decision threshold

- Isotonic calibration lowers the Brier score: `full` 0.1600 to 0.0657; `no_ext_source` 0.1690 to 0.0675. AUC is unchanged by design, so it is not used to judge calibration. Reliability diagram: [reports/figures/holdout_reliability_v1_full.png](reports/figures/holdout_reliability_v1_full.png).
- Threshold 0.197 (`full`, out-of-fold) approves 88.8% of applications; the default rate among approved is 5.4% against 8.1% overall.
- The cost structure is an **assumption**, not a measurement: a wrongly rejected good applicant costs AMT_CREDIT x 0.15 (margin), a wrongly approved defaulter costs AMT_CREDIT x 0.60 (loss given default).

### Decile table (`full`, out-of-fold)

| Decile | Applications | Observed default rate | Mean predicted |
| --- | --- | --- | --- |
| 1 | 19,681 | 30.5% | 31.0% |
| 2 | 19,681 | 15.8% | 16.6% |
| 3 | 19,681 | 10.3% | 10.1% |
| 4 | 19,681 | 7.5% | 7.5% |
| 5 | 19,681 | 5.4% | 5.7% |
| 6 | 19,681 | 3.9% | 3.4% |
| 7 | 19,681 | 3.0% | 2.7% |
| 8 | 19,680 | 2.0% | 2.1% |
| 9 | 19,680 | 1.6% | 1.4% |
| 10 | 19,680 | 0.9% | 0.7% |

### Fairness on holdout

Calibration gap is mean predicted minus observed default rate; positive means the group is priced as riskier than it is. Measured and published, not corrected.

| Attribute | Group | n | Calibration gap | Approval | AUC | Note |
| --- | --- | --- | --- | --- | --- | --- |
| CODE_GENDER | F | 40,560 | +0.10 pp | 91.4% | 0.788 (95% CI 0.778 to 0.798) |  |
| CODE_GENDER | M | 20,940 | -0.10 pp | 84.6% | 0.794 (95% CI 0.783 to 0.806) |  |
| CODE_GENDER | Unknown | 2 | +16.79 pp | 50.0% | n/a | too small to read |
| AGE_BAND | 35-44 | 16,888 | -0.07 pp | 88.9% | 0.799 (95% CI 0.785 to 0.813) |  |
| AGE_BAND | 25-34 | 14,368 | +0.24 pp | 82.4% | 0.792 (95% CI 0.778 to 0.806) |  |
| AGE_BAND | 45-54 | 14,039 | -0.25 pp | 91.6% | 0.800 (95% CI 0.783 to 0.816) |  |
| AGE_BAND | 55-64 | 12,165 | +0.03 pp | 95.4% | 0.755 (95% CI 0.733 to 0.776) |  |
| AGE_BAND | <25 | 2,392 | +1.29 pp | 77.1% | 0.746 (95% CI 0.712 to 0.780) |  |
| AGE_BAND | 65+ | 1,650 | -0.12 pp | 98.7% | 0.754 (95% CI 0.682 to 0.827) |  |

### Leave-one-out ablation (CV AUC without the feature)

| Removed feature | AUC without | AUC drop |
| --- | --- | --- |
| `APP_CREDIT_ANNUITY_RATIO` | 0.7885 | +0.0023 |
| `EXT_SOURCE_1` | 0.7873 | +0.0035 |
| `EXT_SOURCE_2` | 0.7800 | +0.0108 |
| `EXT_SOURCE_3` | 0.7843 | +0.0065 |
| `ORGANIZATION_TYPE` | 0.7913 | -0.0005 |

### Limitations

- **No absolute dates.** Every time field is a day offset from the application, so there is no calendar trend, no vintage and no time-based validation. SK_ID_CURR is not guaranteed to follow application order, so it cannot stand in for time; validation is stratified 5-fold cross-validation plus a 20% holdout.
- **The probability is not a Basel PD.** The label thresholds X and Y are unpublished, so the calibrated probability is the probability of this dataset's event and does not convert into realised loss.
- **application_test has no label.** Every measurement rests on the holdout carved from application_train before any feature was computed.

Generated by `make readme` from MLflow runs: `constant_rate` 35868029, `logistic_ext_source_only` 8778e5f9, `logistic_application_and_ratios` c3aa41e0, `lightgbm_full` 28d7c44a, `lightgbm_no_ext_source` e02b7561, `holdout_full` af22ab09, `holdout_no_ext_source` 6b75b3d3, `isotonic_calibration_full` 007fc336, `isotonic_calibration_no_ext_source` fbe4926d, `cost_threshold_full` 09d4ad33, `lightgbm_feature_ablation` 2f297136.
<!-- END GENERATED METRICS -->

## Cấu trúc

```text
configs/            YAML: hợp đồng dữ liệu, luật silver, đặc trưng, mô hình, chi phí, dashboard
src/hcr/
  ingest/ contracts/ silver/ split/      bước 1-4
  features/ (+ sql/)                     bước 5, SQL DuckDB sinh từ configs/features.yml
  quality/                               bước 6
  modeling/                              bước 7
  evaluation/                            holdout, SHAP, công bằng, khoảng tin cậy
  serving/ (+ sql/, ddl/)                bước 8: mart và nạp SQL Server
  pipeline/                              thứ tự 8 bước, `make all`
reports/readme_fill.py  sinh phần Kết quả từ MLflow
powerbi/HomeCredit.pbix dashboard 11 trang
notebooks/              chỉ khám phá và trình bày
tests/                  unit, gate, fixture nhỏ; không chạm dữ liệu thật
data/, mlruns/          sinh ra khi chạy, gitignored
```

## Tech stack

| Lớp | Công nghệ | Lý do |
| --- | --- | --- |
| Lưu trữ | Parquet | 58 triệu dòng CSV đọc chậm |
| Tổng hợp | DuckDB | `bureau_balance` 27 triệu dòng vượt RAM với DataFrame |
| Bảng nhỏ | Polars | 307 nghìn đơn vừa bộ nhớ |
| Mô hình | LightGBM, scikit-learn | null native; `Pipeline` giữ biến đổi trong fold |
| Hiệu chỉnh, giải thích | isotonic, SHAP `TreeExplainer` | class weight làm lệch xác suất |
| Thực nghiệm | MLflow | truy mọi con số về một run |
| Chất lượng | Pandera, pytest, ruff, mypy strict | gate chạy độc lập với pipeline |
| Phục vụ | SQL Server (Docker), Power BI | ràng buộc khóa thật, dashboard what-if |

Tài liệu khác: [đặc tả nghiệp vụ](docs/Đặc%20tả%20hệ%20thống%20—%20Home%20Credit%20Default%20Risk.md),
[kế hoạch dashboard](DASHBOARD_PLAN.md), [nhật ký task](WORKLOG.md).
