# Hoàn thành dashboard giai đoạn A — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Đưa mart và file `powerbi/HomeCredit.pbix` đến trạng thái hoàn thành mọi hạng mục giai đoạn A của [DASHBOARD_PLAN.md](../../DASHBOARD_PLAN.md), gồm phần bổ sung sau rà soát (A11–A13, các mục 1.5–1.9, 2.10–2.18, 3.4–3.9).

**Architecture:** Phần dữ liệu đi qua pipeline có sẵn: thêm cột và dimension vào `application_fact.sql`, đăng ký dimension trong `dimensions.py` và `build_star.py`, khai báo khóa trong `load_sqlserver.py`, rồi `make serve` nạp SQL Server. Phần báo cáo làm tay trong Power BI Desktop trên `powerbi/HomeCredit.pbix`, vì project không còn trình sinh PBIP.

**Tech Stack:** DuckDB SQL, Polars, pytest, SQL Server trên Docker (`hcr-mssql`), Power BI Desktop (DAX).

**Spec:** [DASHBOARD_PLAN.md](../../DASHBOARD_PLAN.md), [CLAUDE.md](../../CLAUDE.md) §3, §4, §9, §10.

## Phạm vi

Kế hoạch này chỉ hoàn thành **giai đoạn A**. Giai đoạn B (B1–B9, trang 4, 5, 6 đầy đủ và trang drill-through) cần mô hình đã huấn luyện và hiệu chỉnh, mà repo hiện chưa có: không có `data/models/`, không có `mlruns/`, và 31 test bước 7 còn ở dạng skeleton. Giai đoạn B cần một kế hoạch riêng sau khi bước 7 chạy xong.

Ngoài phạm vi kế hoạch này:
- Mục 3.10 (hồ sơ cũ ở `previous_application`): tùy chọn, và cần thêm một bảng kết quả độc lập vào CLAUDE.md §4 trước khi làm.
- `build_star.py` đã dài 482 dòng, vượt mốc ~400 dòng của CLAUDE.md §3.1. Các task dưới chỉ thêm vài dòng hằng số vào file này; tách module là việc riêng.
- Ba file trong `src/hcr/serving/ddl/` không được code nào đọc và đã cũ (thiếu `Dim_PrevRefusalBand`). Không sửa ở đây.

## Quyết định bố cục trang

CLAUDE.md và DASHBOARD_PLAN §8 giới hạn mỗi trang 6 đến 8 biểu đồ. Trang 2 sau rà soát có 18 hạng mục, nên tách thành ba trang. File pbix hiện có 8 trang; sau kế hoạch này có 9 trang (trang drill-through của giai đoạn B sẽ là trang 10).

| Trang trong pbix | Hạng mục DASHBOARD_PLAN | Số biểu đồ |
| --- | --- | --- |
| Portfolio | thẻ: 1.1, 1.6, 1.9; biểu đồ: 1.2, 1.3 (nghề), 1.3 (tổ chức), 1.5, 1.7, 1.8 | 6 |
| Risk Factors | 2.1, 2.2, 2.3, 2.5, 2.11, 2.13 (hôn nhân), 2.8 (key influencers) | 7 |
| Signals | 2.4, 2.7, 2.9, 2.10 (bốn biểu đồ nhỏ, gộp cả 2.6), 2.12 (EXT_SOURCE × trễ hạn) | 8 |
| Applicant Context (mới) | 2.12 (giới × hợp đồng, học vấn × thu nhập), 2.13 (số con), 2.14, 2.15, 2.16, 2.17 (giờ, thứ), 2.8 (decomposition tree) | 8 |
| Credit History | 3.1, 3.2, 3.3, 3.5, 3.6 (gộp cả 3.4), 3.7, 3.8, 3.9 | 8 |
| Model Quality, Threshold, Fairness, Method and Limits | giữ phần giai đoạn A đã có | không đổi |

2.18 (tooltip page) là trang ẩn, không tính vào số trang hiển thị.

## Global Constraints

- Code, tên cột, tên test, log, docstring bằng tiếng Anh; không comment `#` (CLAUDE.md §0).
- Mọi join từ bảng cha là `LEFT JOIN`; không `SELECT *` ngoài ingest (CLAUDE.md §3.5).
- Thiếu dữ liệu giữ null, không điền 0 (CLAUDE.md §3.6).
- Mỗi dimension: khóa nguyên tự sinh, một dòng khóa `-1`, có `SortOrder`; fact không chứa FK null (CLAUDE.md §4).
- Điểm cắt mọi dải cố định trong kế hoạch này, **trước khi xem tỷ lệ vỡ nợ**. Không chỉnh điểm cắt sau khi thấy biểu đồ.
- `make serve` hai lần cho Parquet giống từng byte (CLAUDE.md §0 luật 3).
- Measure DAX: ngưỡng viết dạng phân số; mọi quan hệ một chiều từ fact sang dimension; cột cờ và tỷ lệ đặt "Don't summarize" (CLAUDE.md §10).
- Không commit nếu người dùng chưa yêu cầu (CLAUDE.md §11). Các bước "Commit" dưới đây chỉ chạy khi người dùng đồng ý.

## Review Focus

1. **Cửa sổ ngắn có nhiều null hơn.** AUC đơn biến của cột `_3M` tính trên ít dòng hơn cột toàn lịch sử, vì khách không có giao dịch gần đây bị loại. Người xem sẽ so AUC giữa các cửa sổ như thể cùng tập khách. Task 3 giữ `NullFraction` và biểu đồ 3.9 phải hiện nó trong tooltip.
2. **Tỷ lệ với mẫu số bằng 0 hoặc null.** `AMT_ANNUITY` có null, `AMT_GOODS_PRICE` có null. Tỷ lệ phải là null, không phải vô cực, và không được rơi vào quintile nào. Test ở Task 1.
3. **Khách không đi làm.** `YEARS_EMPLOYED` null vì sentinel `365243`; phải vào dải "Not employed", không vào "Unknown" hay "<1 year". Test ở Task 2.
4. **Khách không có thẻ hoặc không có trả góp.** Utilization và payment ratio null vì không có lịch sử, khác với null vì dữ liệu hỏng. Hai trường hợp phải vào hai dải khác nhau. Test ở Task 2.
5. **Giá trị nằm đúng trên điểm cắt.** `CC_UTILIZATION_MEAN_MEAN = 0.3`, `INST_PAYMENT_RATIO_MEAN_MEAN = 0.99` hoặc `1.01`. Quy ước biên phải đúng như bảng dải trong Task 2. Test ở Task 2.

---

## Phần 1 — Dữ liệu (code, TDD)

### Task 1: Cột ngữ cảnh hồ sơ và quintile tỷ lệ trong `Fact_Application` (A11, 2.10)

**Files:**
- Modify: `src/hcr/serving/sql/application_fact.sql`
- Modify: `tests/serving_fixtures.py` (`make_applications`: thêm giá trị mặc định cho 12 cột mới)
- Modify: `CLAUDE.md` §4 (danh sách cột thuộc tính hồ sơ: thêm bốn cột quintile và `WEEKDAY_ORDER`)
- Test: `tests/unit/test_serving_mart.py`

**Interfaces:**
- Consumes: view `source_application` (silver `application_train`), đã có đủ 12 cột nguồn.
- Produces: 19 cột mới trong `Fact_Application`:
  - nguyên giá trị từ silver: `CNT_CHILDREN`, `CNT_FAM_MEMBERS`, `DEF_30_CNT_SOCIAL_CIRCLE`, `AMT_REQ_CREDIT_BUREAU_YEAR`, `REG_REGION_NOT_LIVE_REGION`, `REG_REGION_NOT_WORK_REGION`, `LIVE_REGION_NOT_WORK_REGION`, `REG_CITY_NOT_LIVE_CITY`, `REG_CITY_NOT_WORK_CITY`, `LIVE_CITY_NOT_WORK_CITY`, `HOUR_APPR_PROCESS_START`, `WEEKDAY_APPR_PROCESS_START`;
  - `WEEKDAY_ORDER` TINYINT, 1 = `MONDAY` đến 7 = `SUNDAY`;
  - `CREDIT_GOODS_RATIO = AMT_CREDIT / NULLIF(AMT_GOODS_PRICE, 0)`, `CREDIT_ANNUITY_RATIO = AMT_CREDIT / NULLIF(AMT_ANNUITY, 0)`;
  - `CREDIT_INCOME_QUINTILE`, `ANNUITY_INCOME_QUINTILE`, `CREDIT_ANNUITY_QUINTILE`, `CREDIT_GOODS_QUINTILE`: TINYINT 1–5, null khi tỷ lệ null.

- [ ] **Step 1: Write the failing tests**

```python
def test_fact_carries_application_context_columns(tmp_path: Path) -> None:
    applications = {"CNT_CHILDREN": [2], "DEF_30_CNT_SOCIAL_CIRCLE": [1.0],
                    "AMT_REQ_CREDIT_BUREAU_YEAR": [None], "REG_CITY_NOT_WORK_CITY": [1],
                    "HOUR_APPR_PROCESS_START": [9], "WEEKDAY_APPR_PROCESS_START": ["SUNDAY"]}
    row = <build mart with one application using these overrides, read Fact_Application>
    assert row["CNT_CHILDREN"] == 2
    assert row["DEF_30_CNT_SOCIAL_CIRCLE"] == 1.0
    assert row["AMT_REQ_CREDIT_BUREAU_YEAR"] is None
    assert row["REG_CITY_NOT_WORK_CITY"] == 1
    assert row["HOUR_APPR_PROCESS_START"] == 9
    assert row["WEEKDAY_ORDER"] == 7


def test_credit_ratios_are_null_on_zero_or_missing_denominator(tmp_path: Path) -> None:
    rows = <three applications: AMT_CREDIT 200000.0 each;
            AMT_ANNUITY [10000.0, 0.0, None]; AMT_GOODS_PRICE [160000.0, None, 0.0]>
    assert [r["CREDIT_ANNUITY_RATIO"] for r in rows] == [20.0, None, None]
    assert [r["CREDIT_GOODS_RATIO"] for r in rows] == [1.25, None, None]
    assert rows[1]["CREDIT_ANNUITY_QUINTILE"] is None


def test_ratio_quintiles_split_non_null_rows_evenly(tmp_path: Path) -> None:
    rows = <ten applications, AMT_INCOME_TOTAL 100000.0,
            AMT_CREDIT 100000.0 * (1..10), plus an eleventh with AMT_INCOME_TOTAL None>
    assert [r["CREDIT_INCOME_QUINTILE"] for r in rows[:10]] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert rows[10]["CREDIT_INCOME_QUINTILE"] is None
```

Dùng `build` và `query_parquet` trong `tests/serving_fixtures.py` như `test_years_employed_stays_null_for_unemployed`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_serving_mart.py -k "context_columns or credit_ratios or ratio_quintiles" -v`
Expected: FAIL, Binder Error cột `CNT_CHILDREN` không tồn tại trong `Fact_Application` (hoặc trong fixture).

- [ ] **Step 3: Thêm 12 cột vào `make_applications` trong `tests/serving_fixtures.py`**

Giá trị mặc định: các cột đếm `0`, các cờ địa chỉ `0`, `HOUR_APPR_PROCESS_START` `10`, `WEEKDAY_APPR_PROCESS_START` `"MONDAY"`.

- [ ] **Step 4: Sửa `application_fact.sql`**

Thêm 12 cột nguồn vào CTE `application_bands`. Thêm CTE `ratio_quintiles` tính bốn quintile bằng `NTILE(5) OVER (ORDER BY <ratio>, SK_ID_CURR)` chỉ trên dòng có tỷ lệ khác null, rồi `LEFT JOIN` vào câu chọn cuối. `WEEKDAY_ORDER` là một `CASE` trên bảy giá trị. Thứ tự `ORDER BY ... , SK_ID_CURR` giữ kết quả tất định khi tỷ lệ bằng nhau.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_serving_mart.py tests/gates/test_star_integrity.py -q`
Expected: tất cả PASS, kể cả `test_mart_build_is_byte_identical_across_runs`.

- [ ] **Step 6: Cập nhật CLAUDE.md §4** — thêm `WEEKDAY_ORDER` và bốn cột `*_QUINTILE` vào nhóm thuộc tính hồ sơ của `Fact_Application`.

- [ ] **Step 7: Commit**

```bash
git add src/hcr/serving/sql/application_fact.sql tests/serving_fixtures.py tests/unit/test_serving_mart.py CLAUDE.md
git commit -m "Add applicant context columns and ratio quintiles to fact"
```

### Task 2: Ba dimension dải mới (A12, 2.11, 3.7, 3.8)

**Files:**
- Modify: `src/hcr/serving/dimensions.py` (hằng số dải, `DIMENSION_SPECS`, `FIXED_BAND_TABLES`)
- Modify: `src/hcr/serving/sql/application_fact.sql` (ba `CASE`, ba `LEFT JOIN`, ba cột khóa)
- Modify: `src/hcr/serving/build_star.py` (`FEATURE_COLUMNS`, `DIMENSION_TABLES`, `DIMENSION_SQL_VIEWS`)
- Modify: `src/hcr/serving/load_sqlserver.py` (`PRIMARY_KEYS`, `FOREIGN_KEYS`)
- Modify: `tests/gates/test_star_integrity.py` (`ORDERED_DIMENSIONS`)
- Modify: `CLAUDE.md` §4 (số dòng ba dimension: 8, 8, 7)
- Test: `tests/unit/test_serving_mart.py`

**Interfaces:**
- Consumes: `CC_UTILIZATION_MEAN_MEAN`, `FLAG_NO_CREDIT_CARD_HISTORY`, `FLAG_NO_INSTALMENT_HISTORY` từ `source_features`; thêm `INST_PAYMENT_RATIO_MEAN_MEAN` vào `FEATURE_COLUMNS` (cột đã có trong `features_v1_full.parquet`). `EMPLOYMENT_YEARS`, `FLAG_NO_EMPLOYMENT` từ `source_application`.
- Produces:

| Dimension | View SQL | Khóa | Cột nhãn | Số dòng |
| --- | --- | --- | --- | --- |
| `Dim_UtilizationBand` | `dim_utilization_band` | `UtilizationBandKey` | `UTILIZATION_BAND` | 8 |
| `Dim_EmploymentBand` | `dim_employment_band` | `EmploymentBandKey` | `EMPLOYMENT_BAND` | 8 |
| `Dim_PaymentRatioBand` | `dim_payment_ratio_band` | `PaymentRatioBandKey` | `PAYMENT_RATIO_BAND` | 7 |

Điểm cắt (cố định ở đây, không chỉnh sau khi xem tỷ lệ vỡ nợ). Mỗi dải chưa tính dòng `Unknown`:

| Hằng số | Nhãn theo `SortOrder` | Quy tắc |
| --- | --- | --- |
| `UTILIZATION_BANDS` | `No credit card`, `0%`, `0-30%`, `30-50%`, `50-80%`, `80-100%`, `Over 100%` | `FLAG_NO_CREDIT_CARD_HISTORY = 1` → No credit card; null → Unknown; `= 0` → 0%; `< 0.3`; `< 0.5`; `< 0.8`; `<= 1.0`; còn lại Over 100% |
| `EMPLOYMENT_BANDS` | `Not employed`, `<1 year`, `1-3 years`, `3-5 years`, `5-10 years`, `10-20 years`, `20+ years` | `FLAG_NO_EMPLOYMENT = 1` → Not employed; null → Unknown; `< 1`; `< 3`; `< 5`; `< 10`; `< 20`; còn lại 20+ |
| `PAYMENT_RATIO_BANDS` | `No instalment history`, `Under 50%`, `50-90%`, `90-99%`, `Paid in full`, `Overpaid` | `FLAG_NO_INSTALMENT_HISTORY = 1` → No instalment history; null → Unknown; `< 0.5`; `< 0.9`; `< 0.99`; `<= 1.01` → Paid in full; còn lại Overpaid |

Lý do điểm cắt: 30% là mốc utilization phổ biến trong chấm điểm tín dụng; dải việc làm theo các mốc năm thường dùng; dải trả góp tách rõ trả đủ (sai số làm tròn ±1%) khỏi trả thiếu nhẹ và trả thiếu nặng.

- [ ] **Step 1: Write the failing tests**

```python
def test_utilization_band_separates_no_card_from_unknown(tmp_path: Path) -> None:
    bands = <bands for features FLAG_NO_CREDIT_CARD_HISTORY [1, 0], CC_UTILIZATION_MEAN_MEAN [None, None]>
    assert bands == ["No credit card", "Unknown"]


def test_utilization_band_edges(tmp_path: Path) -> None:
    bands = <bands for CC_UTILIZATION_MEAN_MEAN [0.0, 0.29, 0.3, 0.8, 1.0, 1.2]>
    assert bands == ["0%", "0-30%", "30-50%", "80-100%", "80-100%", "Over 100%"]


def test_employment_band_puts_unemployed_in_own_band(tmp_path: Path) -> None:
    bands = <bands for FLAG_NO_EMPLOYMENT [1, 0, 0, 0], EMPLOYMENT_YEARS [None, None, 0.5, 20.0]>
    assert bands == ["Not employed", "Unknown", "<1 year", "20+ years"]


def test_payment_ratio_band_edges(tmp_path: Path) -> None:
    bands = <bands for INST_PAYMENT_RATIO_MEAN_MEAN [0.49, 0.9, 0.99, 1.01, 1.02]>
    assert bands == ["Under 50%", "90-99%", "Paid in full", "Paid in full", "Overpaid"]


def test_payment_ratio_band_separates_no_history_from_unknown(tmp_path: Path) -> None:
    bands = <bands for FLAG_NO_INSTALMENT_HISTORY [1, 0], INST_PAYMENT_RATIO_MEAN_MEAN [None, None]>
    assert bands == ["No instalment history", "Unknown"]
```

`<bands ...>` nghĩa là: dựng mart bằng `build`, nối khóa trong `Fact_Application` với dimension tương ứng, đọc cột nhãn theo `SK_ID_CURR`. Theo mẫu `test_delinquency_band_separates_no_history_from_unknown`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_serving_mart.py -k "utilization_band or employment_band or payment_ratio_band" -v`
Expected: FAIL, không tìm thấy `Dim_UtilizationBand.parquet`.

- [ ] **Step 3: Khai báo ba dải trong `dimensions.py`**

Ba hằng số theo bảng trên; ba `DimensionSpec` (số dòng 8, 8, 7); thêm ba bảng vào `FIXED_BAND_TABLES`.

- [ ] **Step 4: Đăng ký trong `build_star.py` và `load_sqlserver.py`**

Thêm `INST_PAYMENT_RATIO_MEAN_MEAN` vào `FEATURE_COLUMNS`; ba bảng vào `DIMENSION_TABLES` và `DIMENSION_SQL_VIEWS`; ba khóa chính vào `PRIMARY_KEYS`; ba dòng `("Fact_Application", "<Key>", "<Dim>", "<Key>")` vào `FOREIGN_KEYS`. Thêm ba tên vào `ORDERED_DIMENSIONS` trong `tests/gates/test_star_integrity.py`.

- [ ] **Step 5: Sửa `application_fact.sql`**

Ba `CASE` theo bảng quy tắc (utilization và payment ratio trong CTE `history_bands`, employment trong `application_bands`); ba `LEFT JOIN` trên cột nhãn; ba cột `COALESCE(<view>.<Key>, -1) AS <Key>` đặt sau `PrevRefusalBandKey`.

- [ ] **Step 6: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_serving_mart.py tests/gates/test_star_integrity.py -q`
Expected: tất cả PASS. Các gate có sẵn (`test_every_dimension_has_exactly_one_unknown_member`, `test_dimension_row_counts_match_the_specification`, `test_no_foreign_key_column_contains_null`) tự áp cho ba dimension mới.

- [ ] **Step 7: Cập nhật CLAUDE.md §4** — thay "chốt khi cố định điểm cắt" bằng 8, 8, 7 trong bảng dimension.

- [ ] **Step 8: Commit**

```bash
git add src/hcr/serving tests CLAUDE.md
git commit -m "Add utilization, employment and payment ratio band dimensions"
```

### Task 3: Tách họ chỉ số và cửa sổ trong `Fact_LeakageChecks` (A13, 3.9)

**Files:**
- Modify: `src/hcr/serving/build_star.py` (câu `Fact_LeakageChecks` trong `INDEPENDENT_FACT_QUERIES`)
- Modify: `tests/serving_fixtures.py` (`write_analysis_tables` nhận thêm `features: tuple[str, ...] = ("EXT_SOURCE_3",)`)
- Test: `tests/unit/test_serving_mart.py`

**Interfaces:**
- Produces: hai cột mới trong `Fact_LeakageChecks`: `MetricFamily` VARCHAR (tên cột bỏ hậu tố `_<n>M`), `WindowMonths` INTEGER (n, hoặc null cho toàn lịch sử). Khóa chính giữ nguyên.

- [ ] **Step 1: Write the failing test**

```python
def test_leakage_checks_split_feature_into_family_and_window(tmp_path: Path) -> None:
    rows = <mart built with univariate features
            ("INST_IS_LATE_MEAN_MEAN", "INST_IS_LATE_MEAN_MEAN_3M", "INST_IS_LATE_MEAN_MEAN_24M"),
            read Feature, MetricFamily, WindowMonths ordered by Feature>
    assert rows == [
        ("INST_IS_LATE_MEAN_MEAN", "INST_IS_LATE_MEAN_MEAN", None),
        ("INST_IS_LATE_MEAN_MEAN_24M", "INST_IS_LATE_MEAN_MEAN", 24),
        ("INST_IS_LATE_MEAN_MEAN_3M", "INST_IS_LATE_MEAN_MEAN", 3),
    ]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/test_serving_mart.py -k family_and_window -v`
Expected: FAIL, Binder Error cột `MetricFamily`.

- [ ] **Step 3: Sửa câu SELECT của `Fact_LeakageChecks`**

`regexp_replace(Feature, '_[0-9]+M$', '') AS MetricFamily` và `TRY_CAST(regexp_extract(Feature, '_([0-9]+)M$', 1) AS INTEGER) AS WindowMonths`. `regexp_extract` trả chuỗi rỗng khi không khớp, nên `TRY_CAST` cho null.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_serving_mart.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/hcr/serving/build_star.py tests/serving_fixtures.py tests/unit/test_serving_mart.py
git commit -m "Split leakage check features into metric family and window"
```

### Task 4: Dựng lại mart, nạp SQL Server, chạy gate

Task chỉ kiểm chứng, không viết code mới.

- [ ] **Step 1: Cổng chất lượng code**

Run: `uv run ruff format --check . ; uv run ruff check . ; uv run mypy src/hcr ; uv run pytest -m "not integration" -q`
Expected: không lỗi; pytest báo số pass tăng thêm 9 so với trước kế hoạch, không có fail.

- [ ] **Step 2: Dựng mart hai lần, so byte**

Run: `make serve` (đã gồm `build_star` và `load_sqlserver`). Sau đó lưu `sha256sum data/mart/*.parquet`, chạy lại `uv run python -m hcr.serving.build_star` và so.
Expected: hai bộ hash giống nhau; log ghi `Fact_Application` 307511 dòng; `orphan_keys` 0.

- [ ] **Step 3: Kiểm tra số dòng ba dimension mới trong SQL Server**

Run (trong `docker exec hcr-mssql` với `sqlcmd`, hoặc qua `pyodbc`): `SELECT COUNT(*) FROM Dim_UtilizationBand`, tương tự hai bảng còn lại.
Expected: 8, 8, 7. Ba khóa ngoại mới có trong `sys.foreign_keys`.

- [ ] **Step 4: Kiểm tra họ cửa sổ cho 3.9**

Run: truy vấn `Fact_LeakageChecks` lấy `MetricFamily`, `WindowMonths`, `AUC`, `NullFraction` cho `INST_IS_LATE_MEAN_MEAN`, `INST_PAYMENT_DELAY_DAYS_MAX_MEAN`, `INST_PAYMENT_RATIO_MEAN_MEAN`.
Expected: mỗi họ đủ 5 dòng (null, 3, 6, 12, 24). Không ghi AUC vào kế hoạch; chỉ kiểm tra đủ dòng.

---

## Phần 2 — Power BI (làm tay trong Desktop)

Mọi task dưới làm trên `powerbi/HomeCredit.pbix`. Mỗi task kết thúc bằng **File → Save** và một lần kiểm tra số. Không có test tự động: tiêu chí kiểm là con số và hình ghi trong từng task.

Quy tắc chung cho mọi biểu đồ tỷ lệ vỡ nợ trong Phần 2:
- trục giá trị là `[Actual Default Rate]`, định dạng phần trăm một chữ số;
- tooltip dùng trang tooltip ở Task 11 (hiện n, khoảng tin cậy, Share of Defaults);
- đường tham chiếu: Analytics → Constant line, giá trị fx = `[Portfolio Default Rate]`;
- conditional formatting màu cột theo `[Is Small Segment]`: 1 → xám nhạt `#C8CDD3`;
- dimension có thứ tự sắp theo `SortOrder`; lọc bỏ dòng `Unknown` (khóa `-1`) khỏi biểu đồ chính bằng filter của visual.

### Task 5: Cập nhật model

- [ ] **Step 1: Refresh** để nhận 19 cột mới của Task 1 và hai cột mới của Task 3.
- [ ] **Step 2: Get data → SQL Server**, thêm `Dim_UtilizationBand`, `Dim_EmploymentBand`, `Dim_PaymentRatioBand`. Không tick ba bảng Task 12.
- [ ] **Step 3: Model view**: tạo tay ba quan hệ `Fact_Application[<Key>]` → `Dim_*[<Key>]`, many-to-one, cross filter **Single**. Tắt auto-detect nếu Desktop tự tạo.
- [ ] **Step 4: Thuộc tính cột**: ẩn ba cột khóa và `SortOrder`; `UTILIZATION_BAND`, `EMPLOYMENT_BAND`, `PAYMENT_RATIO_BAND` sort by `SortOrder`; `WEEKDAY_APPR_PROCESS_START` sort by `WEEKDAY_ORDER`; mọi cột mới có tên chứa `RATIO`, `QUINTILE`, `FLAG`, `REG_`, `LIVE_` đặt Summarization = Don't summarize.
- [ ] **Step 5: Thêm measure vào `_Measures`**

```DAX
Default Rate By Amount =
    DIVIDE (
        CALCULATE ( SUM ( Fact_Application[AMT_CREDIT] ), Fact_Application[TARGET] = 1 ),
        SUM ( Fact_Application[AMT_CREDIT] ) )
Is Small Segment = IF ( [Application Count] < 1000, 1, 0 )
Portfolio Default Rate = CALCULATE ( [Actual Default Rate], REMOVEFILTERS ( Fact_Application ) )
Default Rate CI Low =
    VAR p = [Actual Default Rate]
    VAR n = [Application Count]
    RETURN MAX ( 0, p - 1.96 * SQRT ( DIVIDE ( p * ( 1 - p ), n ) ) )
Default Rate CI High =
    VAR p = [Actual Default Rate]
    VAR n = [Application Count]
    RETURN MIN ( 1, p + 1.96 * SQRT ( DIVIDE ( p * ( 1 - p ), n ) ) )
Credit P25 = PERCENTILE.INC ( Fact_Application[AMT_CREDIT], 0.25 )
Credit Median = MEDIAN ( Fact_Application[AMT_CREDIT] )
Credit P75 = PERCENTILE.INC ( Fact_Application[AMT_CREDIT], 0.75 )
```

Thêm ba measure P25, Median, P75 tương tự cho `AMT_INCOME_TOTAL` (`Income P25`, `Income Median`, `Income P75`) và `AMT_ANNUITY` (`Annuity P25`, `Annuity Median`, `Annuity P75`).

- [ ] **Step 6: Cột tính nhóm số đếm trên `Fact_Application`** (dải cố định ở đây, trước khi xem tỷ lệ):

| Cột tính | Nguồn | Nhóm |
| --- | --- | --- |
| `Children Group` | `CNT_CHILDREN` | `0`, `1`, `2`, `3`, `4+` |
| `Social Circle Group` | `DEF_30_CNT_SOCIAL_CIRCLE` | `0`, `1`, `2`, `3+`, blank khi null |
| `Bureau Enquiry Group` | `AMT_REQ_CREDIT_BUREAU_YEAR` | `0`, `1-2`, `3-6`, `7+`, blank khi null |

Mỗi cột có cột thứ tự đi kèm (`Children Group Order`, ...) và sort by cột đó.

- [ ] **Step 7: Kiểm tra**: thẻ tạm `[Application Count]` = 307.511, `[Default Count]` = 24.825, `[Portfolio Default Rate]` = 8,07%. Model view: 17 quan hệ một chiều. Xóa thẻ tạm, **Save**.

### Task 6: Trang Portfolio (1.1–1.9)

- [ ] **Step 1: Hàng thẻ trên cùng**: `[Application Count]`, `[Default Count]`, `[Actual Default Rate]`, tổng `AMT_CREDIT`, `[Default Rate By Amount]` (1.9, đặt cạnh Actual DR), và cặp 1.6 (`SUM(AMT_ANNUITY)/SUM(AMT_INCOME_TOTAL)` cạnh trung vị `ANNUITY_INCOME_RATIO`). Thẻ AUC holdout chờ giai đoạn B.
- [ ] **Step 2: 1.2** — clustered column theo `Dim_ContractType`: cột số đơn, tooltip Actual DR.
- [ ] **Step 3: 1.3** — hai visual thanh đôi Share of Apps / Share of Defaults: một theo `Dim_Occupation`, một theo `Dim_Organization` (filter Top N = 15 theo `[Share of Defaults]`, sắp giảm dần). Thanh Share of Defaults dài hơn Share of Apps là nơi rủi ro dồn vào.
- [ ] **Step 4: 1.5** — bảng nhỏ 3 dòng (Credit, Income, Annuity) × 3 cột (P25, Median, P75) bằng 9 measure ở Task 5, cùng một histogram `AMT_CREDIT` theo nhóm (Power BI "New group" → Bin, kích thước bin 100.000).
- [ ] **Step 5: 1.7** — thay donut học vấn bằng line and clustered column: cột `[Application Count]`, đường `[Actual Default Rate]`, trục `Dim_Education`, sắp theo `SortOrder`.
- [ ] **Step 6: 1.8** — cột Actual DR theo `Dim_IncomeBand`, sắp `SortOrder`.
- [ ] **Step 7: Kiểm tra**: trang có đúng 6 biểu đồ (không tính thẻ); Academic degree hiện màu xám (khoảng 164 hồ sơ); **Save**.

### Task 7: Trang Risk Factors (2.1, 2.2, 2.3, 2.5, 2.11, 2.13, 2.8)

- [ ] **Step 1: Giữ** 2.1, 2.2, 2.3, 2.5 đã có; áp quy tắc chung (tooltip, đường 8,07%, làm mờ nhóm nhỏ).
- [ ] **Step 2: 2.11** — cột Actual DR theo `Dim_EmploymentBand`, sắp `SortOrder`, có cả cột "Not employed".
- [ ] **Step 3: 2.13** — cột Actual DR theo `Dim_FamilyStatus`.
- [ ] **Step 4: 2.8** — visual Key influencers: Analyze = `TARGET` (đổi kiểu thành categorical trong visual), Explain by = các cột nhãn của `Dim_AgeBand`, `Dim_Education`, `Dim_IncomeType`, `Dim_FamilyStatus`, `Dim_HousingType`, `Dim_EmploymentBand`. Không đưa `CODE_GENDER`. Tiêu đề phụ: "Hypotheses to investigate, not causal effects".
- [ ] **Step 5: Kiểm tra**: tối đa 7 biểu đồ; slicer `Population` đang là All; **Save**.

### Task 8: Trang Signals (2.4, 2.6 + 2.10, 2.7, 2.9, 2.12 EXT_SOURCE × trễ hạn)

- [ ] **Step 1: Giữ** 2.4, 2.7, 2.9 đã có; áp quy tắc chung.
- [ ] **Step 2: 2.10** — bốn clustered column cùng kích thước, đặt một hàng: Actual DR theo `CREDIT_INCOME_QUINTILE`, `ANNUITY_INCOME_QUINTILE`, `CREDIT_ANNUITY_QUINTILE`, `CREDIT_GOODS_QUINTILE` (trục 1–5, lọc bỏ blank). Cố định trục Y cả bốn cùng khoảng 0 đến 0,15 để so độ dốc. Xóa biểu đồ "Credit Income Band" cũ (2.6 nay là ô đầu tiên của hàng này). Tiêu đề hàng: "Credit/Income looks strong but barely separates risk".
- [ ] **Step 3: 2.12 (bắt buộc)** — matrix: hàng `Dim_ExtSourceBand`, cột `Dim_DelinquencyBand`, giá trị `[Actual DR]`, conditional formatting nền theo màu đỏ–xanh; tooltip hiện n.
- [ ] **Step 4: Kiểm tra**: 8 biểu đồ; bốn biểu đồ 2.10 cùng trục Y; **Save**.

### Task 9: Trang mới Applicant Context (2.12 còn lại, 2.13 số con, 2.14–2.17, decomposition tree)

- [ ] **Step 1: Thêm trang**, copy khung (nền, dải tiêu đề, điều hướng, 4 slicer bên trái, nút Reset) từ trang Signals. Đặt sau Signals. Thêm nút trang vào page navigator.
- [ ] **Step 2: 2.12** — hai matrix: `Dim_Gender` × `Dim_ContractType`; `Dim_Education` × `Dim_IncomeType`. Giá trị Actual DR, nền theo màu, n trong tooltip.
- [ ] **Step 3: 2.13 + 2.14 + 2.15** — ba cột Actual DR theo `Children Group`, `Social Circle Group`, `Bureau Enquiry Group`.
- [ ] **Step 4: 2.16** — clustered bar: Actual DR khi cờ = 1 và = 0 cho `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `REG_CITY_NOT_WORK_CITY`, `LIVE_CITY_NOT_WORK_CITY` (một visual, small multiples theo cờ, hoặc bốn cặp thanh).
- [ ] **Step 5: 2.17** — hai biểu đồ: đường Actual DR theo `HOUR_APPR_PROCESS_START` (0–23, kèm cột n); cột theo `WEEKDAY_APPR_PROCESS_START` sắp `WEEKDAY_ORDER`. Ghi chú dưới biểu đồ: "Hour of day and day of week only; the data has no calendar dates, so this is not a trend over time."
- [ ] **Step 6: 2.8** — decomposition tree: Analyze `[Actual Default Rate]`, Explain by `Dim_ContractType`, `Dim_IncomeType`, `Dim_Education`, `Dim_EmploymentBand`. Cùng chú thích như Key influencers.
- [ ] **Step 7: Cập nhật DASHBOARD_PLAN.md §2** — thêm trang "Applicant Context" và bảng ánh xạ trang ở mục "Quyết định bố cục trang" của kế hoạch này.
- [ ] **Step 8: Kiểm tra**: tối đa 8 biểu đồ; giờ 0–23 đủ 24 điểm hoặc ít hơn nếu dữ liệu thiếu giờ nào; **Save**.

### Task 10: Trang Credit History (3.1–3.9)

- [ ] **Step 1: 3.1** — giữ combo hiện có; thêm data label n. Nếu cột "90+ days" thấp hơn "61-90 days", thêm text box ngay trên cột: "Lower rate in the 90+ group may be a data artefact (few, older cases), not lower risk."
- [ ] **Step 2: 3.5** — cột Actual DR theo `FLAG_BURO_OVERDUE` (0, 1), lọc bỏ blank (không có bureau).
- [ ] **Step 3: 3.6 (gộp 3.4)** — bảng 5 dòng nguồn lịch sử, các cột: Coverage, Actual DR khi có, Actual DR khi không có. Xóa biểu đồ cột chồng 100% cũ nếu không còn chỗ.
- [ ] **Step 4: 3.7** — cột Actual DR theo `Dim_UtilizationBand`, sắp `SortOrder`.
- [ ] **Step 5: 3.8** — cột Actual DR theo `Dim_PaymentRatioBand`, đặt ngay cạnh 3.2.
- [ ] **Step 6: 3.9** — line chart từ `Fact_LeakageChecks`: trục X `WindowMonths` (cột tính `Window Label`: blank → "Full", n → "<n>M"; thứ tự Full, 24M, 12M, 6M, 3M), legend `MetricFamily` lọc 3 họ `INST_IS_LATE_MEAN_MEAN`, `INST_PAYMENT_DELAY_DAYS_MAX_MEAN`, `INST_PAYMENT_RATIO_MEAN_MEAN`, giá trị AUC. Tooltip thêm `NullFraction`. Bảng này không nối với `Fact_Application`, nên slicer bên trái không lọc biểu đồ: ghi chú "Training rows, not affected by filters".
- [ ] **Step 7: Kiểm tra**: 8 biểu đồ; 3.9 có 3 đường, mỗi đường 5 điểm; **Save**.

### Task 11: Tooltip page, n và làm mờ trên mọi trang (2.18, mục 8)

- [ ] **Step 1: Tạo trang tooltip** (Page information → Allow use as tooltip, kích thước Tooltip), ẩn khỏi điều hướng. Nội dung: `[Application Count]`, `[Actual Default Rate]`, `[Default Rate CI Low]`–`[Default Rate CI High]`, `[Share of Defaults]`.
- [ ] **Step 2: Gán** tooltip page này cho mọi biểu đồ tỷ lệ vỡ nợ trên Portfolio, Risk Factors, Signals, Applicant Context, Credit History (Format → Tooltips → Page).
- [ ] **Step 3: Rà từng trang**: mỗi biểu đồ tỷ lệ có đường `[Portfolio Default Rate]` và màu xám cho nhóm nhỏ.
- [ ] **Step 4: Slicer `Population`**: trên Portfolio, Risk Factors, Signals, Applicant Context, Credit History, Method and Limits đặt về "All" rồi **Save** (Desktop lưu trạng thái slicer trong file).
- [ ] **Step 5: Kiểm tra**: hover một cột bất kỳ hiện n và khoảng tin cậy; **Save**.

### Task 12: Nghiệm thu giai đoạn A

- [ ] **Step 1: Số chuẩn** — Portfolio: 307.511 đơn, 24.825 vỡ nợ, 8,07%. Model Quality: bộ lọc trang giữ 61.502 đơn holdout.
- [ ] **Step 2: Rò rỉ** — thẻ Max Univariate AUC dưới 0,95.
- [ ] **Step 3: Đối chiếu tham chiếu** — với từng dòng ở DASHBOARD_PLAN §6 có biểu đồ tương ứng, ghi giá trị dữ liệu dự án vào một cột mới "Giá trị dự án" của bảng đó. Lệch hướng so với tham chiếu thì ghi chú, không sửa điểm cắt.
- [ ] **Step 4: Tiêu chí trang** (DASHBOARD_PLAN §9): mỗi trang có tiêu đề là một câu hỏi, phụ đề có ít nhất một nhận xét bằng số, mọi tỷ lệ có n.
- [ ] **Step 5: File nộp** — quyết định với người dùng: commit `HomeCredit.pbix` (25 MB, chứa dữ liệu và cổng `localhost,14330`) hay xuất `HomeCredit.pbit` (template, không chứa dữ liệu). CLAUDE.md §2 cấm commit dữ liệu và §11 cấm hardcode cổng, nên mặc định đề xuất `.pbit`.
