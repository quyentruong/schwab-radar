# schwab-radar Architecture & Technical Context

Tài liệu này tóm tắt kiến trúc, Data Schema, bất biến nhân quả (causality invariants) và quy ước phát triển hiện tại của **schwab-radar** để agent nắm context ngay lập tức khi mở phiên chat mới.

---

## 1. Thành Phần Hệ Thống & Tech Stack
* **Ngôn ngữ & Môi trường**: Python `3.13` chạy qua virtualenv `.venv/` (`.venv/bin/python`).
* **Dữ liệu thị trường & Auth**: `schwabdev` (`>=2.5.0`), `requests`, `python-dotenv` (đọc `APP_KEY`, `APP_SECRET`, `CALLBACK_URL`, `DISCORD_WEBHOOK_URL` từ `.env`).
* **Xử lý dữ liệu & Lưu trữ cục bộ**: `pandas`, `pyarrow`, `numpy`. Cache OHLCV lưu tại `data/{SYMBOL}_{timeframe}.{parquet|csv}` với index `timestamp` kiểu UTC `DatetimeIndex` và 5 cột `open, high, low, close, volume`.
* **Mô hình định lượng & Trực quan hóa**:
  * **Tier 1 (Regime Filter)**: `hmmlearn` (`GaussianHMM`), `scikit-learn`.
  * **Tier 2 (Signal Generator)**: Bộ lọc Kalman 1D Local-Level viết thuần bằng `numpy` trên log-close.
  * **Plotting**: `matplotlib` dùng backend non-interactive `Agg` xuất ảnh PNG vào `outputs/`.
* **Kiểm thử**: `pytest` trong `tests/` (chạy qua `.venv/bin/python -m pytest -q`).

---

## 2. Nguyên Tắc Cốt Lõi & Bất Biến Hệ Thống (Core Invariants)
1. **Strict Causality / Zero Look-Ahead Bias (`src/radar/quant/` & `src/radar/backtest/`)**:
   * **Tier 1 (`HMMRegimeFilter`)**: Walk-forward `GaussianHMM` 3 trạng thái trên `SPY` (`spy_log_return`, `spy_rolling_vol` cửa sổ 20 bar). Chuẩn hóa đặc trưng (`scaler_mean`, `scaler_std`) **chỉ fit trên cửa sổ training**, gán nhãn trạng thái xác định (`raw_to_canonical`: `0` = Calm Growth có volatility thấp nhất, `1` = Noisy Sideways, `2` = High-Vol Crash có volatility cao nhất) và lọc tiến nhân quả (`_FittedHMMState.step`) tới bar `t-1`.
   * **Tier 2 (`KalmanSignalGenerator`)**: Lọc Kalman 1D thuần NumPy trên `log(close)`, tính innovation Z-score nhân quả chỉ dùng các bar `<= i`.
   * **Khớp lệnh mô phỏng (`run_backtest`)**: Tín hiệu tại `t-1` (`kalman_zscore[t-1]`, `regime[t-1]`) chỉ được phép khớp lệnh tại `open[t]` với trượt giá mặc định `0.05%` mỗi chiều (`slippage_rate = 0.0005`).
   * **A/B Comparison (`run_ab_comparison`)**: So sánh Scenario A (chỉ Kalman) và Scenario B (HMM Regime Filter + Kalman, chặn mở long mới khi `regime == 2`, tùy chọn `--exit-on-crash`) cùng Buy & Hold trên đúng cùng tập out-of-sample (`eval_start_idx`).
2. **100% Alert-Only Safety (`src/radar/scanner/`)**:
   * Hệ thống scanner mặc định **chỉ đọc dữ liệu thị trường và gửi thông báo Discord Webhook Embeds**. Tuyệt đối **không** thêm API đặt lệnh ngoài `src/radar/execution/` (chỉ kết nối `paper-api.alpaca.markets`).
3. **Train / Serve Parity (`radar.quant` ↔ `radar.backtest` & `radar.scanner`)**:
   * `SignalScanner` và `run_ab_comparison` tái sử dụng trực tiếp `HMMRegimeFilter`, `KalmanSignalGenerator` từ `radar.quant` và `SchwabDataLoader`, `AlpacaDataLoader`, `MarketDataStore` từ `radar.data` với cùng tham số mặc định (`hmm_n_states=3`, `hmm_min_train_bars=252`, `entry_zscore=-1.5`, `exit_zscore=1.0`, v.v.).
   * Trước khi đánh giá model trong live scan, bắt buộc gọi `filter_closed_bars()` để loại bỏ nến đang chạy chưa đóng cửa.
4. **Schwab Intraday Resampling & Incremental Cache (`src/radar/data/`)**:
   * API `/marketdata/v1/pricehistory` của Schwab hỗ trợ tần suất phút `1, 5, 10, 15, 30` (không có `60`). Do đó timeframe `1h` được tải ở mức `30m` theo từng chunk 30 ngày (`INTRADAY_CHUNK_SIZE`) và resample về RTH `1h` (`origin="start_day"`, `offset="30min"`, `America/New_York`) qua `resample_30m_to_1h()`.
   * Hỗ trợ `SUPPORTED_TIMEFRAMES = ("1d", "1h", "15m")`; lưu trữ tăng tiến bằng `MarketDataStore.merge_ohlcv()` và ghi nguyên tử (`os.replace`).

---

## 3. Cấu Trúc Thư Mục & Module
* `main.py` & `src/radar/cli.py`: Entrypoint thống nhất duy nhất ở thư mục gốc (`scan`, `bot`, `backtest`, `data`, `logs`).
* `src/radar/data/`: Load cấu hình `.env`, `create_data_loader`, `MarketDataStore`, `resample_30m_to_1h`, `SchwabDataLoader`, `AlpacaDataLoader`.
* `src/radar/telemetry/`: Rotating logging ẩn bí mật, `JsonlAuditWriter`, và bộ phân tích log (`logs`).
* `src/radar/quant/`: `HMMRegimeFilter`, `KalmanSignalGenerator`, `load_aligned_data` dùng chung cho cả backtest và live scanner.
* `src/radar/execution/`: `AlpacaPaperTrader` (chỉ kết nối `paper-api.alpaca.markets`).
* `src/radar/backtest/`: `BacktestConfig`, `TradeRecord`, `BacktestResult`, `ABComparisonResult`, `compute_metrics`, `run_backtest`, `run_ab_comparison`, `plot_backtest_results`.
* `src/radar/scanner/`: `ScannerConfig`, `RegimeSnapshot`, `SignalEvent`, `HeartbeatReport`, `ScanSummary`, lịch phiên ET, `AlertCooldownManager`, `DiscordNotifier`, `SignalScanner`.
* `src/radar/bot/`: `BotConfig`, `AuthorizationGuard`, `SystemdServiceInspector`, `LogInspector`, `QuantRadarService`, `SchwabRadarBot`.
* `tests/`:
  * `test_data_loader.py`: Config, resampling RTH, incremental merge, batch quotes, HTTP `401`/`429`/network retry (`src/radar/data/`).
  * `test_backtest_engine.py`: Truncation invariance (expanding & rolling HMM), khớp lệnh `t-1 -> open[t]`, canonical state ordering, Kalman, metrics, A/B gating, plotting (`src/radar/quant/`, `src/radar/backtest/`).
  * `test_signal_scanner.py`: `15m` RTH bars, lịch đóng nến ET, `filter_closed_bars`, `next_scheduled_event`, cooldown 4h persistence, Discord embed & `429` retry, heartbeat (`src/radar/quant/`, `src/radar/scanner/`).
  * `test_discord_bot.py`: Authorization guard, systemd inspector, bot commands (`src/radar/bot/`).
  * `test_paper_trader.py`: Alpaca paper trading API (`src/radar/execution/`).
  * `test_scanner_logging.py` & `test_analyze_logs.py`: Rotating log, redaction, JSONL audit & log analyzer (`src/radar/telemetry/`).
  * `test_cli.py`: Entrypoint thống nhất `main.py` / `src/radar/cli.py` và các subcommand CLI.
* `data/`: Cache `.parquet`/`.csv` và `alert_cooldowns.json` (đã có trong `.gitignore`, **không** commit).
* `outputs/`: Biểu đồ backtest PNG (đã có trong `.gitignore`, **không** commit).
* `.env.example` & `.env`: Cấu hình credential Schwab và Discord Webhook (`.env` bị gitignore, **không** commit).

---

## 4. Quy Ước Chạy Lệnh & Kiểm Thử
* **Chạy Unit Tests Theo File Liên Quan (Mặc Định Khi Chỉnh Sửa Code)**:
  ```bash
  .venv/bin/python -m pytest -q <related_test_files>
  ```
  *(Chỉ chạy test file liên quan đến file đang chỉnh sửa theo ánh xạ trong `.agents/rules/code-quality.md`; chỉ chạy toàn bộ `.venv/bin/python -m pytest -q` khi người dùng yêu cầu hoặc sửa cấu hình test dùng chung. Luôn dùng `.venv/bin/python -m pytest` thay vì gọi thẳng `.venv/bin/pytest` để thư mục gốc workspace nằm trong `sys.path`.)*
* **Kiểm tra Static Type Check tương thích Pylance (`[tool.pyright]` trong `pyproject.toml`)**:
  ```bash
  .venv/bin/pyright
  ```
  *(Dùng `pyright` + `pandas-stubs` trong `.venv/` với `typeCheckingMode = "standard"`, khớp cấu hình Pylance trong `.vscode/settings.json`; nếu môi trường mới chưa có thì cài bằng `uv pip install --python .venv/bin/python pyright pandas-stubs`.)*
* **Chạy A/B Backtest trên dữ liệu cache**:
  ```bash
  .venv/bin/python main.py backtest --symbol NVDA --timeframe 1d
  ```
* **Chạy Live Scanner kiểm tra an toàn (Dry-Run 1 vòng)**:
  ```bash
  .venv/bin/python main.py scan --run-once --dry-run
  ```
* **Kiểm tra dữ liệu cache**: Dùng skill `quant-backtest-audit` (`.agents/skills/quant-backtest-audit/scripts/validate-data-cache.py`).
