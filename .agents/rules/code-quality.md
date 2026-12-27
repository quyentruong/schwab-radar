# Code Quality, Quant Causality & Engineering Guidelines

Khi thực hiện **planning**, **thiết kế giải pháp**, **viết code** hoặc **review thay đổi** trong dự án **schwab-radar**, luôn chủ động áp dụng các nguyên tắc sau mà không cần người dùng nhắc lại:

---

## 1. Refactor, Modularity & Type Safety (Zero Pylance Errors)
* **Type Annotations Đầy Đủ**: Mọi module Python sử dụng `from __future__ import annotations`, khai báo type hints rõ ràng cho tham số và giá trị trả về; ưu tiên `@dataclass(frozen=True)` cho cấu hình và record bất biến (`SchwabConfig`, `BacktestConfig`, `ScannerConfig`, `TradeRecord`, `SignalEvent`).
* **Bất Biến Zero Pylance / Pyright Errors (Production, Tests & Scripts)**:
  * Mọi lần viết code mới, refactor, hoặc áp dụng bản vá từ PR Review (`pr-review` fix) **tuyệt đối không** được tạo ra lỗi hay cảnh báo Pylance/Pyright trong bất kỳ file `.py` nào (kể cả `tests/*.py` và script trong `.agents/skills/`).
  * **Narrowing `Optional` (`T | None`) tường minh**: Trước khi truy cập thuộc tính, index, ép kiểu hoặc truyền vào hàm yêu cầu non-optional, bắt buộc thu hẹp kiểu bằng `if x is None: raise ...` / `if x is not None:` / fallback (`x if x is not None else ...`) hoặc `assert x is not None` sau kiểm tra hợp lệ. Không dùng `# type: ignore` để che lỗi; chỉ dùng khi bất khả kháng do thư viện ngoài thiếu stub và phải ghi rõ mã lỗi cụ thể.
  * **Không để biến có thể unbound hoặc redeclare type (`reportPossiblyUnboundVariable`, `reportRedeclaration`)**: Khai báo biến kèm type annotation một lần ở scope ngoài trước `if/elif/else` hoặc `try/except` (ví dụ `files: list[Path]`), không gán lại cùng tên biến với type annotation mới trong nhánh khác, và bảo đảm mọi nhánh đều gán giá trị trước khi dùng.
  * **An toàn với Pandas / NumPy Stubs**:
    * Tránh dùng `df.loc[idx, col]` trực tiếp trong phép tính hay `assert` vì type stub trả về union quá rộng (`Scalar | Series | DataFrame`); ưu tiên `df.iloc[0]["col"]` kèm ép kiểu tường minh (`str(...)`, `float(...)`, `int(...)`) hoặc kiểm tra `pd.isna(...)`.
    * Ép kiểu tường minh `float(...)` / `int(...)` cho giá trị scalar trả về từ NumPy (như `np.linalg.slogdet`, phần tử `ndarray`) trước khi gán vào biến/field kiểu `float` hoặc `int`.
    * Luôn thu hẹp `pd.DataFrame | None` (ví dụ `store.load(...)`) trước khi gọi `len(...)`, indexing, hoặc truyền vào hàm nhận `pd.DataFrame`.
  * **Collection Variance & Mock Signatures**:
    * Không nối 2 `list` khác kiểu con bằng `+` (ví dụ `handles + regime_patches`); dùng unpacking `[*handles, *regime_patches]` và ưu tiên nhận `Sequence[...]` / `Mapping[...]` cho tham số chỉ đọc.
    * Trong `tests/`, helper mock nhận payload đa dạng phải dùng signature tương thích (ví dụ `json_data: object = None` thay vì `dict | None` nếu test truyền `list`), và class/hàm fake cho `monkeypatch` phải khớp tham số/kiểu trả về.
  * **Sạch Import, Unpack & Optional Platform Module**:
    * Xóa ngay `unused import` và `unused variable`; thay biến unpack không dùng bằng `_` (`handles, _ = ...`).
    * Module nhập qua `try/except ImportError` (như `fcntl = None`) phải kiểm tra `if fcntl is not None:` tại mọi điểm sử dụng.
  * **Async / Discord (`discord.py`)**: Kiểm tra thuộc tính có thể là `None` (`embed.fields[i].value or ""`), kiểm tra `isinstance(cmd, app_commands.Command)` khi duyệt `tree.get_commands()`, và tránh để coroutine/task không được gán kiểu rõ ràng.
* **Cổng Xác Minh Bắt Buộc Sau Mọi Lần Sửa Code / PR Review Fix**:
  1. Chạy `.venv/bin/python -m py_compile <changed_py_files>` cho mọi file `.py` bị sửa hoặc tạo mới.
  2. Chạy trình kiểm tra tương thích Pylance (Pyright engine) nếu khả dụng trong môi trường: ưu tiên `.venv/bin/pyright <changed_py_files>`, `pyright --pythonpath .venv/bin/python <changed_py_files>`, `.venv/bin/basedpyright`, hoặc `basedpyright` trên các file bị sửa (hoặc toàn repo nếu sửa interface/type dùng chung), và sửa cho tới khi đạt `0 errors`. Nếu chưa cài `pyright`/`basedpyright`, **bắt buộc** rà soát thủ công từng dòng diff + ngữ cảnh hàm của tất cả file `.py` vừa sửa (kể cả `tests/*.py`) theo 7 quy tắc Pylance ở trên và ghi rõ trạng thái trong báo cáo.
  3. **Chỉ chạy test file liên quan đến file đang chỉnh sửa** (`.venv/bin/python -m pytest -q <related_test_files>`) sau lần sửa cuối cùng; **không** chạy toàn bộ bộ test khi chỉ sửa một vài module cục bộ (trừ khi sửa cấu hình pytest/dependency dùng chung hoặc người dùng yêu cầu rõ). Nếu thay đổi chỉ nằm ở tài liệu, `.agents/`, hoặc file không có test tương ứng thì bỏ qua `pytest`. Khi dùng skill `commit`, **tuyệt đối không chạy test**.
     * Ánh xạ module → file test tương ứng:
       * `src/radar/data/regime_map.py` → `tests/test_regime_map.py`
       * `src/radar/data/symbol_params.py` → `tests/test_symbol_params.py`
       * `src/radar/data/earnings.py`, `src/radar/data/news.py` → `tests/test_event_guards.py`
       * `src/radar/data/holdings.py` → `tests/test_data_loader.py tests/test_signal_scanner.py tests/test_discord_bot.py`
       * `src/radar/data/paths.py` → `tests/test_data_loader.py`
       * `src/radar/data/*` → `tests/test_data_loader.py` (+ `tests/test_regime_map.py tests/test_symbol_params.py tests/test_event_guards.py` nếu sửa `__init__.py`/interface dùng chung; + `tests/test_cli.py` nếu sửa `cli.py`)
       * `src/radar/quant/crash_guard.py` → `tests/test_crash_guard.py tests/test_backtest_engine.py tests/test_signal_scanner.py`
       * `src/radar/quant/*` → `tests/test_backtest_engine.py tests/test_signal_scanner.py` (+ `tests/test_crash_guard.py` nếu sửa `__init__.py`/interface dùng chung)
       * `src/radar/backtest/optimizer.py` → `tests/test_auto_tuner.py`
       * `src/radar/backtest/tune_cli.py` → `tests/test_auto_tuner.py tests/test_cli.py`
       * `src/radar/backtest/*` → `tests/test_backtest_engine.py` (+ `tests/test_auto_tuner.py` nếu sửa `__init__.py`/engine/models; + `tests/test_cli.py` nếu sửa `cli.py`)
       * `src/radar/i18n/*` → `tests/test_i18n.py`
       * `src/radar/scanner/*` → `tests/test_signal_scanner.py tests/test_i18n.py` (+ `tests/test_cli.py` nếu sửa `cli.py`)
       * `src/radar/bot/*` → `tests/test_discord_bot.py tests/test_i18n.py` (+ `tests/test_cli.py` nếu sửa `cli.py`)
       * `src/radar/execution/*` → `tests/test_paper_trader.py`
       * `src/radar/telemetry/*` → `tests/test_scanner_logging.py tests/test_analyze_logs.py` (+ `tests/test_cli.py` nếu sửa `cli.py`)
       * `main.py`, `src/radar/cli.py`, `src/radar/__init__.py`, `src/radar/__main__.py` → `tests/test_cli.py`
       * `tests/test_*.py` → chạy đúng file `tests/test_*.py` đang chỉnh sửa.
* **Phân Tầng Rõ Ràng**:
  * Giao tiếp Schwab/Alpaca API, `DataPaths` (`paths.py`), `WatchlistStore`, `HoldingsStore`, `RegimeMapStore`, `SymbolParamsStore`, `EarningsCalendarStore`, `NewsRiskMonitor` & lưu trữ cache OHLCV → `src/radar/data/`.
  * Mô hình định lượng nhân quả dùng chung (`HMMRegimeFilter`, `KalmanSignalGenerator`, `CrashGuardEvaluator`, `BullExitEvaluator`) → `src/radar/quant/`.
  * Bản dịch `en`/`vi` zero-dependency (`locales/*.json`, `LanguageStore`) → `src/radar/i18n/`.
  * Mô phỏng danh mục, auto-tuner Kalman (`optimizer.py`, `tune_cli.py`), báo cáo & biểu đồ → `src/radar/backtest/`.
  * Thực thi Paper Trading (`paper-api.alpaca.markets`) → `src/radar/execution/`.
  * Lập lịch giờ thị trường ET, cooldown, thông báo Discord & vòng lặp quét → `src/radar/scanner/`.
  * Discord Gateway Bot (`QuantRadarService`, `HoldingsService`, `RadarCommandTranslator`, `AutoDeleteManager`, `AutoTuneSchedulerManager`, Slash Commands) → `src/radar/bot/`.
  * Logging & JSONL audit/analysis → `src/radar/telemetry/`.
* **Single Responsibility**: Tách hàm lớn (> 60–80 dòng) hoặc logic lồng nhiều tầng thành các helper thuần, dễ kiểm thử đơn vị bằng dữ liệu tổng hợp (synthetic DataFrame) mà không cần mạng thật.

---

## 2. Quant Causality, Numerical Stability & Performance
* **Zero Look-Ahead Bias (Bất Biến Số 1)**:
  * Tuyệt đối **không** fit scaler, HMM (`predict_proba` toàn chuỗi), smoothing hai chiều (Viterbi/RTS smoother trên toàn chuỗi), hoặc tính rolling stats có `center=True` trên dữ liệu tương lai.
  * Mọi biến đổi mới trong `src/radar/quant/` hoặc `src/radar/backtest/` phải thỏa mãn kiểm định **truncation invariance**: kết quả tại bar `t` khi chạy trên `df[:t+1]` phải khớp với kết quả tại bar `t` khi chạy trên `df[:T]` (`T > t`).
  * Trong live scanner, luôn gọi `filter_closed_bars()` trước khi đưa chuỗi giá vào model.
* **Ổn Định Số Học**:
  * Luôn chặn chia cho `0`, `std <= 1e-12`, giá `<= 0` trước khi lấy `log`, `NaN`/`Inf`, và regularize ma trận hiệp phương sai (`cov + I * 1e-9`) khi tính mật độ Gaussian.
  * Dùng `_logsumexp_1d` khi cập nhật xác suất ẩn (`alpha`) để tránh underflow.
* **Hiệu Năng & Cache**:
  * Dùng incremental update (`merge_ohlcv`) thay vì tải lại toàn bộ lịch sử 5 năm / 6 tháng ở mỗi chu kỳ quét.
  * Ghi file cache/state nguyên tử (`data/cache/ohlcv/{tf}/*.parquet|csv`, `data/cache/{earnings_calendar,news_cache}.json`, và 8 file `data/state/*.json`: `watchlist.json`, `holdings.json`, `regime_map.json`, `symbol_params.json`, `language.json`, `alert_cooldowns.json`, `autodelete.json`, `autotune_schedules.json`) qua file tạm `.tmp.<pid>*` + `os.replace(...)` để không làm hỏng dữ liệu khi ngắt ngang tiến trình.

---

## 3. Duplicate Logic (DRY & Consistency)
* **Train / Serve Parity**: `radar.scanner`, `radar.bot` và `radar.backtest` **bắt buộc** dùng lại `HMMRegimeFilter`, `KalmanSignalGenerator`, `CrashGuardEvaluator`, `BullExitEvaluator` từ `radar.quant` và `DataPaths`, `MarketDataStore`, `SchwabDataLoader`, `AlpacaDataLoader`, `EarningsCalendarStore`, `NewsRiskMonitor`, `HoldingsStore` từ `radar.data`. Tuyệt đối không sao chép hoặc viết lại công thức HMM/Kalman/CrashGuard/BullExit riêng trong scanner hoặc bot.
* **Dùng Chung Constants, Helpers & i18n**: Tái sử dụng `OHLCV_COLUMNS`, `SUPPORTED_TIMEFRAMES`, `TIMEZONE_ET`, `FALLBACK_WATCHLIST`, `_normalize_ohlcv_df`, `REGIME_LABELS` và dùng `radar.i18n` (`t()`, `get_regime_label()`, `LanguageStore`) với parity tuyệt đối giữa `en.json` và `vi.json` thay vì hardcode chuỗi thông báo rời rạc.

---

## 4. Edge Cases, Defense in Depth & Error Handling
* **Phân Loại Exception Chuẩn (`src/radar/data/exceptions.py`)**:
  * `ConfigurationError`: thiếu/sai biến môi trường hoặc dependency (`pyarrow`).
  * `AuthenticationError`: HTTP `401`/`403` từ Schwab — **fail-fast, tuyệt đối không retry** để tránh bị khóa token/app.
  * `NetworkConnectionError`: lỗi kết nối/timeout sau khi đã thử retry backoff.
  * `APIResponseError`: HTTP `429` (sau khi retry `Retry-After`) hoặc lỗi `4xx`/`5xx`/payload thiếu trường bắt buộc.
* **Phòng Thủ Dữ Liệu Biên**:
  * Kiểm tra DataFrame `None`/rỗng, số bar ít hơn `hmm_min_train_bars` (`252`), timestamp không khớp giữa `SPY` và mã mục tiêu (`load_aligned_data`), hoặc thiếu múi giờ (luôn chuẩn hóa về UTC để lưu/tính toán và chuyển `America/New_York` khi xử lý phiên giao dịch RTH).
  * Trong `DiscordNotifier` và `AlertCooldownManager`: tôn trọng cờ `--dry-run` (không gửi webhook và **không** ghi nhận cooldown khi dry-run), retry khi Discord trả `429`.

---

## 5. Resource Cleanup, Security & Operational Safety
* **100% Alert-Only Guarantee**: Không thêm bất kỳ lệnh nào tạo/sửa/hủy order giao dịch ngoài `src/radar/execution/` (chỉ kết nối `paper-api.alpaca.markets`).
* **Bảo Mật Bí Mật**: Không bao giờ log giá trị `APP_KEY`, `APP_SECRET`, `ALPACA_API_KEY`, `ALPACA_API_SECRET`, `DISCORD_WEBHOOK_URL`, `DISCORD_BOT_TOKEN` đầy đủ; không commit `.env`, `tokens.json`, `data/`, `logs/`, hoặc `outputs/`.
* **Giải Phóng Tài Nguyên**:
  * Luôn đóng figure Matplotlib (`plt.close(fig)`) sau khi lưu ảnh PNG để tránh rò rỉ RAM khi chạy nhiều backtest liên tiếp.
  * Bảo đảm vòng lặp `run_forever` hỗ trợ graceful shutdown (`SIGINT`/`SIGTERM`) và dọn dẹp file tạm trong `finally`.
