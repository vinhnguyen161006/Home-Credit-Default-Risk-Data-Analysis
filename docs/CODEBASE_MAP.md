# Bản đồ codebase — Home Credit Default Risk

Tài liệu này mô tả từng thư mục và từng file trong repo: file làm gì, vì sao cần, và nằm ở bước nào của pipeline. Đọc phần 1 và 2 trước, rồi tra phần 3 khi cần biết một file cụ thể.

Cập nhật: 2026-11-30, nhánh `task-13-dashboard`, commit `0529d55`.

## 1. Dự án làm gì

Hệ thống ước lượng xác suất một khách vay tiêu dùng sẽ vỡ nợ, dựa trên bộ dữ liệu Home Credit (8 bảng, khoảng 58,4 triệu dòng). Đầu ra gồm:

- xác suất vỡ nợ đã hiệu chỉnh, và điểm tín dụng A–E;
- ngưỡng duyệt hồ sơ chọn theo chi phí, không dùng ngưỡng 0,5;
- các bảng dimension và fact để làm dashboard Power BI.

Pipeline chạy theo 8 bước, mỗi bước là một module Python. Có một ràng buộc thứ tự không được đảo: **bước 4 (tách holdout) phải xong trước bước 5 (tổng hợp đặc trưng)**. Nếu đảo, mô hình học được thông tin từ dữ liệu kiểm thử và kết quả bị đẹp giả.

Lớp tính toán (DuckDB, Parquet, LightGBM) tách khỏi lớp phục vụ (SQL Server). SQL Server chỉ giữ bảng tổng hợp nhỏ cho Power BI; dữ liệu thô không bao giờ vào đó.

### Cách đọc cột "Trạng thái"

Trạng thái được suy ra bằng cách tìm `NotImplementedError` trong từng file. Không chạy test để xác nhận.

- **Đã có code**: không có `NotImplementedError`.
- **Khung (n chỗ)**: file có `n` hàm hoặc chỗ còn là khung, phần thân chưa viết.

## 2. Cây thư mục

```text
Home-Credit-Data-Analysis/
├── .github/workflows/ci.yml        CI trên GitHub: lint, kiểm luật nguồn, test
├── configs/                        6 file YAML: mọi con số điều chỉnh nằm đây
├── data/                           dữ liệu sinh ra khi chạy, không commit
├── docs/                           đặc tả, kế hoạch, tài liệu này
├── notebooks/                      4 notebook khám phá và trình bày
├── powerbi/                        file dashboard HomeCredit.pbix và hướng dẫn
├── reports/                        script ghi số liệu vào README
├── src/hcr/                        toàn bộ mã pipeline (package Python)
│   ├── config/                     đọc cấu hình, biến môi trường
│   ├── contracts/                  bước 2: kiểm hợp đồng dữ liệu thô
│   ├── ingest/                     bước 1: CSV sang Parquet
│   ├── silver/                     bước 3: làm sạch, sinh cờ thiếu dữ liệu
│   ├── split/                      bước 4: tách holdout
│   ├── features/                   bước 5: tổng hợp đặc trưng
│   │   └── sql/                    các câu SQL tổng hợp
│   ├── quality/                    bước 6: cổng chất lượng và rò rỉ
│   ├── modeling/                   bước 7: huấn luyện, hiệu chỉnh, chọn ngưỡng
│   ├── evaluation/                 đo lường trên holdout, công bằng, giải thích
│   ├── serving/                    bước 8: star schema và nạp SQL Server
│   │   ├── ddl/                    khung câu lệnh tạo bảng SQL Server
│   │   └── sql/                    câu SQL dựng fact và dimension
│   ├── pipeline/                   điều phối: chạy 8 bước theo thứ tự
│   ├── paths.py                    nơi duy nhất định nghĩa đường dẫn
│   └── sql_quoting.py              escape giá trị và tên khi ghép vào SQL
├── tests/                          kiểm thử, cấu trúc mirror src/
│   ├── gates/                      kiểm các cổng chất lượng
│   ├── unit/                       kiểm từng hàm
│   ├── evaluation/, quality/       kiểm thử cho phần đo lường và IV
│   └── fixtures/                   dữ liệu mẫu nhỏ cho test
├── .env.example                    mẫu biến môi trường
├── .gitignore                      danh sách file git bỏ qua
├── .python-version                 phiên bản Python: 3.12
├── CLAUDE.md                       luật viết code cho người và AI
├── DASHBOARD_PLAN.md               kế hoạch dashboard Power BI
├── Makefile                        menu lệnh: make all, make check...
├── README.md                       trang giới thiệu và hướng dẫn chạy
├── WORKLOG.md                      danh sách việc còn lại
├── docker-compose.yml              chạy SQL Server trong Docker
├── pyproject.toml                  khai báo package, thư viện, công cụ
└── uv.lock                         khóa phiên bản thư viện
```

Ngoài git, còn các thư mục sinh ra khi làm việc: `.venv/` (môi trường Python), `.env` (bí mật thật, copy từ `.env.example`), `.mypy_cache/`, `.pytest_cache/`, `.ruff_cache/` (cache công cụ), `.sentry-native/`, `.superpowers/`. Không cần đụng vào chúng.

## 3. Chi tiết từng thư mục và file

### 3.1 Thư mục gốc

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `README.md` | Trang đầu cho người mới: bài toán, cách chạy, bảng 8 bước, tech stack. Phần số liệu do `reports/readme_fill.py` ghi vào, không gõ tay. | Có nội dung |
| `CLAUDE.md` | Luật viết code: code bằng tiếng Anh, cấm comment `#`, cấm ghi đè dữ liệu đầu vào, quy ước đặt tên, luật xử lý thiếu dữ liệu. Ai viết code trong repo cần đọc trước. | Có nội dung |
| `DASHBOARD_PLAN.md` | Kế hoạch dashboard Power BI: các trang, measure, quan hệ giữa bảng, điều kiện chấp nhận. | Có nội dung |
| `WORKLOG.md` | Danh sách task còn lại, ghi rõ phần nào đã dựng khung, phần nào cần viết ruột. | Có nội dung |
| `Makefile` | Menu lệnh. Mỗi target gọi một module, ví dụ `make silver` chạy ba module làm sạch, `make check` chạy lint, mypy và test. Chạy `make help` để xem đủ. | Có nội dung |
| `pyproject.toml` | Khai báo tên package `hcr`, Python 3.12, các thư viện với phiên bản cố định, cấu hình ruff, mypy và pytest. Có lệnh `hcr` trỏ tới `run_all`. | Có nội dung |
| `uv.lock` | Khóa phiên bản chính xác của mọi thư viện, kể cả thư viện phụ thuộc gián tiếp. Nhờ đó máy khác cài đúng bộ đã chạy. Không sửa tay. | Tự sinh |
| `.python-version` | Ghi `3.12` để công cụ `uv` chọn đúng Python. | Có nội dung |
| `.env.example` | Mẫu biến môi trường: cổng và mật khẩu SQL Server, tên database, địa chỉ MLflow. Sao chép thành `.env` rồi điền. | Có nội dung |
| `.gitignore` | Liệt kê những gì git không được commit: `data/`, CSV, Parquet, mô hình, `.env`, cache. Dòng `!powerbi/HomeCredit.pbix` là ngoại lệ cho file dashboard. | Có nội dung |
| `docker-compose.yml` | Khởi chạy SQL Server 2022 trong Docker. Mật khẩu và cổng đọc từ `.env`, để ba nơi (compose, script nạp, Power BI) luôn dùng cùng một cổng. | Có nội dung |

### 3.2 `.github/workflows/ci.yml`

File cấu hình GitHub Actions. Chạy khi push lên `main` hoặc khi mở pull request, gồm ba job:

- `lint`: kiểm định dạng (`ruff format --check`), lint (`ruff check`), và kiểu dữ liệu (`mypy src/hcr`).
- `source-rules`: chạy `tests/unit/test_source_rules.py` để chặn comment `#` và chữ tiếng Việt trong code.
- `test`: chạy toàn bộ pytest.

### 3.3 `configs/` — bảng điều chỉnh

Các con số và luật nghiệp vụ nằm trong YAML, không nằm trong code. Muốn đổi ngưỡng hay danh sách cột, sửa file YAML, không sửa module. Mỗi file có khối `meta:` giải thích mục đích, và các giải thích đó được đọc như dữ liệu (CLAUDE.md cấm comment).

| File | Làm gì | Dùng ở bước |
| --- | --- | --- |
| `data_contract.yml` | Hình dạng mỗi bảng thô: số dòng, số cột, kiểu dữ liệu, khóa chính. Bước 2 đối chiếu file thô với nó. Nếu lệch, pipeline dừng. | 2 |
| `silver_rules.yml` | Quy tắc chuẩn hóa các giá trị không dùng được như vậy: sentinel `365243`, mã `XNA`, `XAP`, và cách xử lý từng trường. | 3 |
| `features.yml` | Danh sách cột × phép tổng hợp (mean, max, std...) và các cửa sổ thời gian 3, 6, 12, 24 tháng. SQL đặc trưng được sinh từ file này, không lặp qua mọi cột. | 5 |
| `model.yml` | Chia dữ liệu, seed cố định, mô hình mốc (baseline), siêu tham số LightGBM, cấu hình hiệu chỉnh, ngưỡng chấp nhận. | 7 |
| `cost.yml` | Giả định chi phí khi từ chối nhầm và khi duyệt nhầm. Dùng để chọn ngưỡng. File ghi rõ đây là giả định, không đo từ dữ liệu. | 7 |
| `dashboard.yml` | Nhóm giá trị cho các chiều dashboard và thiết lập phân tích information value trên tập train. | 6, 8 |

### 3.4 `data/` — kho dữ liệu theo tầng

Thư mục này không commit. Pipeline tạo nó khi chạy. Mỗi tầng là đầu ra của một bước, nên xóa một tầng không làm hỏng tầng trước.

| Thư mục | Chứa gì | Ai ghi |
| --- | --- | --- |
| `raw/` | 8 file CSV gốc từ Kaggle, file mô tả cột `HomeCredit_columns_description.csv`, và thư mục `home-credit-default-risk/` (chỗ giải nén). | Người dùng tải về |
| `bronze/` | Bản sao Parquet nén của CSV, nội dung không đổi. | Bước 1 |
| `silver/` | Bảng đã chuẩn hóa, mỗi bảng nguồn một file, giữ nguyên grain. Có `history_presence_flags.parquet` chứa cờ "không có lịch sử". | Bước 3 |
| `splits/` | `holdout_ids.parquet`: danh sách `SK_ID_CURR` của 20% holdout. Ghi ra file để chia cố định qua các lần chạy. | Bước 4 |
| `features/` | Ma trận đặc trưng hai cấu hình `full` và `no_ext_source`, kèm file manifest JSON ghi nguồn gốc từng cột. | Bước 5 |
| `quality/` | Kết quả kiểm: AUC đơn biến, information value, đo proxy giới tính. | Bước 6 và dashboard |
| `mart/` | Các bảng `Dim_*`, `Fact_*` dạng Parquet, sẵn để nạp SQL Server. | Bước 8 |
| `duckdb_tmp/` | Thư mục tạm của DuckDB khi dữ liệu tràn RAM. | Bước 5 |

Hai thư mục khác sẽ xuất hiện khi chạy đủ: `mlruns/` (MLflow, tạo khi huấn luyện, ngoài git) và `models/` (mô hình đã lưu, ngoài git).

### 3.5 `src/hcr/` — mã pipeline

Package `hcr` là nơi có toàn bộ logic. Mỗi thư mục con là một bước hoặc một nhóm trách nhiệm. Các file `__init__.py` chủ yếu là docstring mô tả nhóm đó; code khác chỉ nên import từ package, không import file con.

#### 3.5.1 Gốc của package

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring của toàn package: mô tả 8 bước và ràng buộc thứ tự. Không có logic. | Có nội dung |
| `paths.py` | Nơi duy nhất định nghĩa mọi đường dẫn thư mục và file dữ liệu. Muốn đổi vị trí một tầng dữ liệu, chỉ sửa file này. | Đã có code |
| `sql_quoting.py` | Hai hàm `quote_literal` và `quote_identifier`. DuckDB không nhận tham số cho tên bảng, tên cột và đường dẫn Parquet, nên phải ghép vào câu SQL. Mọi chỗ ghép đều đi qua hai hàm này để việc escape được định nghĩa một lần. | Đã có code |

#### 3.5.2 `config/` — đọc cấu hình và biến môi trường

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Cửa vào duy nhất: code khác viết `from hcr.config import ...`, không import file con. Nhờ vậy có thể tách lại file con mà không đổi chỗ gọi. | Đã có code |
| `constants.py` | Tên bảng, tên cột và khóa dùng chung giữa nhiều bước. Khai báo một lần để bước ghi và bước đọc không lệch tên. | Đã có code |
| `values.py` | Bộ đọc YAML duy nhất và bộ kiểm kiểu từng giá trị. Lỗi nêu rõ tên file và khóa, để sai cấu hình được phát hiện trước khi chạy tổng hợp vài phút. | Đã có code |
| `models.py` | Các dataclass bất biến mô tả cấu hình. Đã đọc xong thì không ai sửa được ngưỡng của bước khác. | Đã có code |
| `rules.py` | Luật nghiệp vụ mà cấu hình phải thỏa, ngoài việc đúng khóa. Ví dụ: cấu hình không được nới lỏng một ràng buộc đã chốt trong đặc tả. | Đã có code |
| `loaders.py` | Hàm đọc từng file YAML. Không bao giờ điền giá trị mặc định khi thiếu khóa: thiếu là lỗi. | Đã có code |
| `environment.py` | Đọc biến môi trường và `.env`: cổng SQL Server, chuỗi kết nối, địa chỉ MLflow. Bí mật không nằm trong file cấu hình. | Đã có code |

#### 3.5.3 `ingest/` — bước 1

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring bước 1: đọc 8 CSV, ghi Parquet, không đổi nội dung. | Có nội dung |
| `to_parquet.py` | Chuyển CSV thành Parquet nén, chỉ suy kiểu số và chữ. Không tự suy kiểu boolean, vì nếu không sẽ đổi chữ `Yes`/`No` trong `EMERGENCYSTATE_MODE` thành giá trị khác và làm hỏng hợp đồng bước 2. Lệnh: `make ingest`. | Đã có code |

#### 3.5.4 `contracts/` — bước 2

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring bước 2. | Có nội dung |
| `measure.py` | Đo các sự thật từ file: số dòng và số cột (đọc từ footer Parquet, không cần đọc cả file), dòng trùng khóa, số nhãn `TARGET`, độ phủ. Các phép đếm nặng chạy bằng DuckDB. | Đã có code |
| `schemas.py` | Schema Pandera dựng từ `data_contract.yml`, kiểm kiểu dữ liệu. Được dựng từ YAML nên định nghĩa hình dạng chỉ có một nơi. | Đã có code |
| `validate_raw.py` | Cổng bước 2: kiểm số dòng, số cột, khóa chính duy nhất, cột thiếu, và nhãn `TARGET` nằm trong {0, 1}. Sai thì dừng. Lệnh: `make contracts`. | Đã có code |

#### 3.5.5 `silver/` — bước 3

Silver làm sạch bẫy giá trị và giữ nguyên grain. Nguyên tắc: **thiếu dữ liệu không phải là số không**. Một khách không có lịch sử giữ null cộng với cờ hiện diện, không điền 0.

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring bước 3. | Có nội dung |
| `clean_application.py` | Sửa các bẫy của bảng đơn vay: sentinel `365243` trong `DAYS_EMPLOYED` thành null, đổi dấu `DAYS_*`, giới tính `XNA` thành null, xử lý thu nhập cực đoan. Mọi hàm nhận frame và trả frame mới. Lệnh: `make silver`. | Đã có code |
| `clean_history.py` | Chuẩn hóa sáu bảng lịch sử: `XNA` và `XAP` là thiếu, `DAYS_*` và `MONTHS_BALANCE` phải không dương, tính sẵn các cột hành vi để mọi bước sau dùng cùng một định nghĩa. | Đã có code |
| `flags.py` | Sinh cờ "không có bản ghi" cho từng nguồn sau LEFT JOIN. Quy ước: `1` nghĩa là không có bản ghi. | Đã có code |
| `row_flags.py` | Cờ chất lượng cấp dòng, ví dụ khoản vay đã đóng nhưng thiếu ngày kết thúc. Không sửa giá trị, vì sửa sẽ che mất dấu hiệu mà mô hình có thể học. Cờ không bao giờ null. | Đã có code |
| `profile_missing.py` | Khám phá: xem null tập trung ở cột nào của bảng thô, bằng pandas. Không phải bước pipeline, chỉ chạy khi cần xem. | Đã có code |

#### 3.5.6 `split/` — bước 4

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring bước 4. | Có nội dung |
| `make_holdout.py` | Rút 20% `SK_ID_CURR` làm holdout, phân tầng theo `TARGET`, ghi danh sách id ra `data/splits/holdout_ids.parquet`. Chạy trước mọi phép tổng hợp. Lệnh: `make split`. | Đã có code |

#### 3.5.7 `features/` — bước 5

Tổng hợp 58 triệu dòng lịch sử về 307.511 dòng khách hàng, bằng SQL trên DuckDB, qua hai tầng: tầng 1 gộp `bureau_balance` về `SK_ID_BUREAU`, `POS_CASH`, `installments`, `credit_card` về `SK_ID_PREV`; tầng 2 gộp tiếp về `SK_ID_CURR`.

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring bước 5. | Có nội dung |
| `build.py` | Điều phối hai tầng tổng hợp: chạy từng câu SQL, điền `{select_list}`, ghi ma trận Parquet. Đây là file lớn nhất của bước này (528 dòng). Lệnh: `make features`. | Đã có code |
| `columns.py` | Đọc `features.yml`, sinh tên cột (ví dụ `BURO_AMT_CREDIT_SUM_MEAN`) và biểu thức SQL tương ứng. Có logic cửa sổ thời gian. Không chạm vào cơ sở dữ liệu, nên đếm và kiểm được mà không cần đọc bảng. | Đã có code |
| `manifest.py` | Ghi file manifest cạnh ma trận: mỗi cột đến từ bảng nào, cột gốc nào, phép tổng hợp gì, cùng hash nội dung đầu vào. Output xác định: hai lần chạy cùng đầu vào cho cùng byte. | Đã có code |
| `select.py` | Lọc ma trận theo tiêu chí cố định trước khi nhìn kết quả: bỏ cột quá nhiều null, cột hằng, cặp cột tương quan trên 0,98. Không được chỉnh ngưỡng theo AUC. | Khung (7 chỗ) |
| `sql/application_ratios.sql` | Các tỷ lệ tại chính đơn vay: ví dụ credit chia thu nhập, annuity chia thu nhập. Không join bảng khác. | SQL |
| `sql/bureau_balance_agg.sql` | Tổng hợp `bureau_balance` về `SK_ID_BUREAU` (tầng 1). | SQL |
| `sql/bureau_agg.sql` | Gộp `bureau` về `SK_ID_CURR` (tầng 2), dùng kết quả tầng 1. | SQL |
| `sql/pos_cash_agg.sql` | Tổng hợp `POS_CASH_balance` về `SK_ID_PREV` (tầng 1). | SQL |
| `sql/installments_agg.sql` | Tổng hợp `installments_payments` về `SK_ID_PREV`: trả muộn, tỷ lệ trả đủ (tầng 1). | SQL |
| `sql/credit_card_agg.sql` | Tổng hợp `credit_card_balance` về `SK_ID_PREV` (tầng 1). | SQL |
| `sql/previous_agg.sql` | Gộp `previous_application` về `SK_ID_CURR` (tầng 2), dùng kết quả các bảng tầng 1. | SQL |

#### 3.5.8 `quality/` — bước 6

Các cổng chặn trước khi huấn luyện. Cổng AUC đơn biến là lớp phòng thủ quan trọng nhất: một cột đạt AUC trên 0,95 gần như chắc chắn là rò rỉ.

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring bước 6. | Có nội dung |
| `feature_gates.py` | Bốn cổng cấu trúc trên ma trận. Một cổng bỏ cột toàn null hoặc một giá trị và ghi log; ba cổng còn lại dừng pipeline, ví dụ khi có giá trị vô cực. Lệnh: `make gates`. | Khung (7 chỗ) |
| `leakage_checks.py` | Hai kiểm tra rò rỉ bắt buộc: AUC đơn biến cho từng cột, và kiểm tra bỏ-một-đặc-trưng (ablation) với 5 đặc trưng mạnh nhất. Cột vượt 0,95 thì dừng. Lệnh: `make leakage`. | Khung (1 chỗ) |
| `information_value.py` | Tính information value và weight of evidence cho các biến dashboard, chỉ trên dòng train. Lệnh: `make iv`. | Đã có code |

#### 3.5.9 `modeling/` — bước 7

Mô hình được xây theo trình tự mốc: hằng số, rồi logistic chỉ `EXT_SOURCE_*`, rồi logistic cơ sở, rồi LightGBM. Mọi biến đổi phụ thuộc dữ liệu nằm trong `Pipeline`, nên được fit trong từng fold.

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring bước 7. | Có nội dung |
| `baselines.py` | Ba mô hình mốc bắt buộc (0 đến 2): hằng số theo tỷ lệ nền 8,07%, chỉ `EXT_SOURCE_*`, logistic cơ sở. Không có mốc thì con số 0,78 không có gì để so sánh. Lệnh: `make baselines`. | Đã có code |
| `pipeline.py` | Dựng `sklearn.pipeline.Pipeline`: imputer, scaler, encoder và LightGBM trong cùng một chuỗi. Đây là ràng buộc kỹ thuật nền của thiết kế huấn luyện. | Đã có code |
| `train.py` | LightGBM với cross-validation 5 fold phân tầng, chạy hai cấu hình có và không `EXT_SOURCE_*`, ghi vào MLflow. Không đụng holdout. Lệnh: `make train`. | Khung (5 chỗ) |
| `calibrate.py` | Hiệu chỉnh xác suất bằng isotonic regression trên fold riêng. Bắt buộc vì LightGBM có class weight cho xác suất lệch cao. | Khung (5 chỗ) |
| `threshold.py` | Chọn ngưỡng quyết định từ `cost.yml`, không dùng 0,5. Tính tổn thất theo ngưỡng và tìm điểm tối ưu. | Khung (5 chỗ) |
| `scorecard.py` | Đổi xác suất thành điểm tín dụng `Score = Offset − Factor × ln(p / (1 − p))`, odds nhân đôi mỗi 20 điểm, neo tại 600, cắt thành dải A–E. | Khung (6 chỗ) |

#### 3.5.10 `evaluation/` — đo lường trên holdout

Holdout chỉ được mở đúng một lần. Sau khi có kết quả từ holdout, không được dùng nó để ra quyết định nào nữa.

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring: AUC luôn kèm khoảng tin cậy, không báo cáo accuracy. | Có nội dung |
| `metrics.py` | Các chỉ số được báo cáo: AUC, PR-AUC, Brier, decile lift, calibration gap. Có lớp `MetricSet` gom kết quả. | Khung (2 chỗ) |
| `confidence.py` | Khoảng tin cậy 95% cho AUC theo Hanley–McNeil, và phương án bootstrap. Với holdout 61.502 đơn, khoảng rộng khoảng 0,016. | Khung (1 chỗ) |
| `holdout_report.py` | Mở holdout một lần, sinh số liệu cuối, và ghi usage record để chặn lần chạy thứ hai. Lệnh: `make evaluate`. | Khung (6 chỗ) |
| `fairness.py` | Ba phép đo công bằng theo giới và nhóm tuổi trên holdout: tỷ lệ duyệt, AUC theo nhóm, độ hiệu chỉnh theo nhóm. Chỉ đo và báo cáo, không sửa. | Khung (5 chỗ) |
| `explain.py` | Giải thích SHAP ở hai mức: toàn danh mục, và từng hồ sơ (top 3 lý do). Gộp hơn 800 cột về nhóm nghĩa được. | Khung (6 chỗ) |
| `gender_proxy.py` | Đo mức các đặc trưng còn đoán được giới tính, dù đã bỏ `CODE_GENDER`. AUC cao nghĩa là bỏ một cột chưa đủ để loại bỏ giới. Lệnh: `make gender-proxy`. | Đã có code |

#### 3.5.11 `serving/` — bước 8

Dựng star schema và nạp SQL Server. Số dòng fact phải đúng 307.511.

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring bước 8. | Có nội dung |
| `dimensions.py` | Sinh các bảng `Dim_*`: khóa là số nguyên tự sinh (không dùng chuỗi nghiệp vụ), có dòng không xác định khóa `-1`, có cột `SortOrder` cho dimension có thứ tự. Gom nhóm hiếm (ví dụ `Dim_IncomeType`). | Đã có code |
| `build_star.py` | Dựng fact và dimension từ silver, features và kết quả phân tích, ghi Parquet vào `data/mart/`. Đây là file lớn thứ hai của src (482 dòng). Lệnh: `make serve` (phần đầu). | Đã có code |
| `load_sqlserver.py` | Nạp Parquet vào SQL Server bằng bulk insert vào bảng `stg_*`, rồi đổi tên trong một transaction. Bảng đích không bao giờ dở dang khi Power BI đọc. Lệnh: `make serve` (phần sau). | Đã có code |
| `ddl/01_dimensions.sql` | Ghi chú TODO liệt kê chín bảng dimension, số dòng và cột cần `SortOrder`. Chưa có câu `CREATE TABLE` nào. | Khung (chưa có lệnh) |
| `ddl/02_fact.sql` | Ghi chú TODO cho `Fact_Application`: ba nhóm cột. Chưa có câu lệnh. | Khung (chưa có lệnh) |
| `ddl/03_constraints.sql` | Ghi chú TODO cho khóa chính và khóa ngoại thật, chạy sau khi swap staging. Chưa có câu lệnh. | Khung (chưa có lệnh) |
| `sql/application_fact.sql` | Câu SQL dựng `Fact_Application` (280 dòng): khóa, measure, thuộc tính hồ sơ, tổng hợp lịch sử, cờ thiếu dữ liệu. | SQL |
| `sql/application_ext_source.sql` | Lấy `EXT_SOURCE_1/2/3` cho fact. | SQL |
| `sql/customer_dimension.sql` | Dựng `Dim_Customer`, phần của Task 12. Giữ trong database nhưng không nằm trong dashboard. | SQL |
| `sql/bureau_loan_fact.sql` | Dựng `Fact_BureauLoan`, phần của Task 12. Giữ trong database, không nằm trong dashboard. | SQL |
| `sql/previous_application_fact.sql` | Dựng `Fact_PreviousApplication`, phần của Task 12. Giữ trong database, không nằm trong dashboard. | SQL |

#### 3.5.12 `pipeline/` — điều phối

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring một dòng: chạy 8 bước theo thứ tự từ một điểm vào. | Có nội dung |
| `flow.py` | Danh sách 8 bước theo thứ tự, gate của từng bước, và kiểm tra thứ tự (bước 4 trước bước 5). Hàm `run_from` cho phép chạy từ một bước đến một bước. | Khung (4 chỗ) |
| `run_all.py` | Điểm vào của `make all` và lệnh `hcr`. Chạy bước 1 đến 8 nhưng dừng trước đánh giá holdout. Có log cấu hình và mã thoát. | Khung (2 chỗ) |

### 3.6 `reports/` — số liệu cho tài liệu

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `__init__.py` | Docstring: sinh số liệu tài liệu từ kết quả pipeline. | Có nội dung |
| `readme_fill.py` | Đọc metric từ MLflow và ghi vào README, giữa hai dòng đánh dấu. Số liệu không gõ tay, để tránh lệch khi chạy lại. Lệnh: `make readme`. | Khung (7 chỗ) |

### 3.7 `notebooks/` — khám phá và trình bày

Notebook không chứa logic pipeline. Đoạn code nào cần chạy lại thì phải chuyển vào `src/`.

| File | Làm gì | Trạng thái |
| --- | --- | --- |
| `01_eda_application.ipynb` | Dành để khám phá bảng đơn vay (EDA). Hiện chỉ có tiêu đề, chưa có nội dung phân tích. | Khung |
| `02_eda_history_tables.ipynb` | Dành để khám phá các bảng lịch sử (EDA). Hiện chỉ có tiêu đề. | Khung |
| `03_model_diagnostics.ipynb` | Dành để chẩn đoán mô hình. Hiện chỉ có tiêu đề. | Khung |
| `04_serving_workflow.ipynb` | Chạy bước 8 từng bước trong Jupyter: kiểm file silver, dựng mart, kiểm kết nối SQL Server. Không tự bật SQL Server. | Có nội dung |

### 3.8 `powerbi/` — dashboard

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `HomeCredit.pbix` | File dashboard Power BI, nối trực tiếp SQL Server. Là file nhị phân nên git không hiện diff, mọi thay đổi xem trong Power BI Desktop. Được commit có chủ đích. | Nhị phân |
| `README.md` | Hướng dẫn: cấu hình `.env` cho SQL Server, nạp mart, chạy `make dashboard-inputs` rồi `make serve`, mở pbix và Refresh, danh sách 15 dimension và 3 bảng kết quả độc lập. | Có nội dung |

### 3.9 `docs/` — tài liệu

| File | Làm gì, để làm gì | Trạng thái |
| --- | --- | --- |
| `Đặc tả hệ thống — Home Credit Default Risk.md` | Đặc tả nghiệp vụ: hệ thống cần làm gì, các con số phải đạt. Là nguồn chân lý về nghiệp vụ, đọc trước khi đổi logic. | Có nội dung |
| `PROJECT_STRUCTURE.md` | Bản đồ codebase cũ, viết trước khi có một số module mới. Thiếu khoảng 27 file, ví dụ `gender_proxy.py`, `information_value.py`, `dimensions.py`, năm file SQL trong `serving/sql/`. Nên đọc cùng tài liệu này và cập nhật lại. | Cũ |
| `CODEBASE_MAP.md` | Chính là tài liệu này. | Có nội dung |
| `plans/2026-11-23-dashboard-completion.md` | Kế hoạch từng task để hoàn thành giai đoạn A của dashboard. | Có nội dung |

### 3.10 `tests/` — kiểm thử

Cấu trúc mirror `src/`. Test không chạm dữ liệu thật: dùng fixture nhỏ dựng trong code hoặc file dưới 100 dòng. Test cho cổng chất lượng luôn có cả nhánh pass và nhánh fail.

| File | Kiểm gì | Trạng thái |
| --- | --- | --- |
| `conftest.py` | Fixture dùng chung, dựng dữ liệu nhỏ trong code, có chứa đủ các bẫy giá trị. | Khung (2 chỗ) |
| `serving_fixtures.py` | Hàm dựng silver, feature và analysis giả cho test mart. | Đã có code |
| `fixtures/README.md` | Quy định fixture: phải chứa bẫy (`365243`, `XNA`, null, `AMT_INSTALMENT = 0`), dưới 100 dòng, không lấy mẫu ngẫu nhiên từ dữ liệu thật. | Có nội dung |
| `gates/test_contract_raw.py` | Cổng bước 2 với cặp pass/fail. | Đã có code |
| `gates/test_split_disjoint.py` | Cổng bước 4: train và holdout không giao nhau, lệch `TARGET` dưới 0,1 điểm. | Khung (1 chỗ) |
| `gates/test_feature_gates.py` | Cổng bước 6, gồm AUC đơn biến. Có nhiều test nhất vì đây là lớp phòng thủ quan trọng nhất. | Khung (10 chỗ) |
| `gates/test_star_integrity.py` | Cổng bước 8: khóa ngoại đủ, số dòng fact bằng 307.511. | Đã có code |
| `evaluation/test_gender_proxy.py` | Phép đo proxy giới tính trên dòng train. | Đã có code |
| `quality/test_information_value.py` | IV và WoE trên dòng train. | Đã có code |
| `unit/test_baselines.py` | Chuỗi mô hình mốc trên bảng giả nhỏ. | Đã có code |
| `unit/test_calibration.py` | Isotonic giữ nguyên thứ tự xếp hạng, và Brier cải thiện. | Khung (9 chỗ) |
| `unit/test_config.py` | Mọi file YAML đọc được; thiếu khóa thì lỗi rõ. | Đã có code |
| `unit/test_contract_measure.py` | Đo footer Parquet, trùng khóa, nhãn, độ phủ. | Đã có code |
| `unit/test_contract_schemas.py` | Schema khớp `data_contract.yml` thật. | Đã có code |
| `unit/test_features_sql.py` | Tổng hợp không nhân dòng, null không bị đổi thành 0. | Đã có code |
| `unit/test_fixtures.py` | Fixture vẫn giữ đủ bẫy đã hứa. | Đã có code |
| `unit/test_history_flags.py` | Cờ lịch sử: khách không có bản ghi nào vẫn có một dòng, các cờ bằng 1. | Đã có code |
| `unit/test_ingest.py` | CSV sang Parquet giữ nguyên nội dung. | Đã có code |
| `unit/test_metrics.py` | Các chỉ số và khoảng tin cậy trên ca tính tay. | Đã có code |
| `unit/test_model_pipeline.py` | Pipeline dựng đúng, và có chốt chặn biến đổi nằm ngoài fold. | Đã có code |
| `unit/test_paths.py` | Mọi đường dẫn lấy từ `hcr.paths`. | Đã có code |
| `unit/test_scorecard.py` | Biến đổi điểm và cắt dải A–E. | Khung (11 chỗ) |
| `unit/test_serving_mart.py` | Dựng mart, cột dimension, fact, độ dài cột SQL Server. | Đã có code |
| `unit/test_silver_rules.py` | Mỗi bẫy giá trị một test, cả hai nhánh. | Đã có code |
| `unit/test_source_rules.py` | Chặn comment `#` và chữ tiếng Việt trong code. Chạy trong CI job `source-rules`. | Đã có code |

## 4. Luồng chạy từ đầu đến cuối

| Bước | Module chính | Lệnh make | Đầu vào → đầu ra |
| --- | --- | --- | --- |
| 1 | `ingest/to_parquet.py` | `make ingest` | `raw/*.csv` → `bronze/*.parquet` |
| 2 | `contracts/validate_raw.py` | `make contracts` | bronze + `configs/data_contract.yml` → kiểm, dừng nếu sai |
| 3 | `silver/clean_*.py`, `silver/flags.py` | `make silver` | bronze → `silver/` |
| 4 | `split/make_holdout.py` | `make split` | silver → `splits/holdout_ids.parquet` |
| 5 | `features/build.py` + `sql/` | `make features` | silver + holdout → `features/*.parquet` và manifest |
| 6 | `quality/*.py`, `features/select.py` | `make gates`, `make leakage`, `make iv` | features → kiểm, log, `quality/` |
| 7 | `modeling/*.py` | `make train` | features (train) → mô hình, ngưỡng, điểm |
| 8 | `serving/build_star.py`, `load_sqlserver.py` | `make serve` | silver, features, kết quả → `mart/` → SQL Server |

Holdout chỉ được đọc khi chạy `make evaluate`, sau mọi quyết định mô hình.

## 5. Chỗ lệch và việc còn lại

Các điểm dưới đây được phát hiện khi viết tài liệu, chưa sửa:

1. **Tên package lệch đặc tả.** `CLAUDE.md` ghi `src/home_credit/`, code thực tế là `src/hcr/` (pyproject và Makefile đều dùng `hcr`). Tài liệu này theo code thực tế.
2. **Vị trí CSV lệch đặc tả.** `CLAUDE.md` ghi dữ liệu thô ở `archive/`, thực tế nằm ở `data/raw/`. `.gitignore` chặn cả hai.
3. **`make all` hiện chưa chạy được.** `pipeline/run_all.py` (`main`, `configure_logging`) và `pipeline/flow.py` (`build_steps`, `assert_ordering`, `run_step`, `run_from`) còn `raise NotImplementedError`. `data/` đã có kết quả từ lần chạy trước (bronze, silver, features, quality, mart), nhưng chưa kiểm chứng lại bằng code hiện tại.
4. **Số YAML không khớp.** `config/loaders.py` và `config/models.py` ghi "năm file YAML", nhưng `configs/` có sáu file (`dashboard.yml` là file thứ sáu). `config/__init__.py` ghi đúng là sáu.
5. **File vượt ngưỡng 400 dòng.** `CLAUDE.md` mục 3.1 yêu cầu tách khi vượt khoảng 400 dòng: `features/build.py` (528), `serving/build_star.py` (482), `modeling/baselines.py` (464), `config/loaders.py` (422).
6. **DDL SQL Server chưa có lệnh.** Ba file trong `serving/ddl/` chỉ có ghi chú TODO dạng `--`, chưa có `CREATE TABLE` hay khóa nào. Cần kiểm xem `load_sqlserver.py` có tạo bảng và khóa theo cách khác hay không, rồi quyết định giữ hay bỏ các file DDL.
7. **Tài liệu cũ.** `docs/PROJECT_STRUCTURE.md` thiếu khoảng 27 file. Nên cập nhật hoặc thay bằng tài liệu này.
