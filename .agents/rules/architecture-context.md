# schwab-radar Architecture & Technical Context

Tài liệu này tóm tắt kiến trúc, Data Schema, bất biến nhân quả (causality invariants) và quy ước phát triển hiện tại của **schwab-radar** để agent nắm context ngay lập tức khi mở phiên chat mới.

---

## 1. Thành Phần Hệ Thống & Tech Stack
* **Ngôn ngữ & Môi trường**: Python `3.13` chạy qua virtualenv `.venv/` (`.venv/bin/python`).
* **Dữ liệu thị trường & Auth**: `schwabdev` (`>=2.5.0`), Alpaca REST API (qua `requests`), `python-dotenv` (đọc `DATA_PROVIDER`, `ALPACA_*`, `APP_KEY`, `APP_SECRET`, `CALLBACK_URL`, `DISCORD_WEBHOOK_URL`, `DISCORD_BOT_*`, `RADAR_LANG`, `DEFAULT_WATCHLIST`, `REGIME_MODE` từ `.env`).
* **Xử lý dữ liệu & Lưu trữ cục bộ**: `pandas`, `pyarrow`, `numpy`. Cache OHLCV lưu tại `data/{SYMBOL}_{timeframe}.{parquet|csv}` với index `timestamp` kiểu UTC `DatetimeIndex` và 5 cột `open, high, low, close, volume`. Các file state JSON nguyên tử lưu cùng `data/` (`alert_cooldowns.json`, `watchlist.json`, `autodelete.json`, `language.json`, `regime_map.json`, `symbol_params.json`, `autotune_schedules.json`).
* **Bot & Đa ngôn ngữ**: `discord.py` (`>=2.4.0`) cho Discord Gateway Bot 2 chiều (Slash Commands); package `src/radar/i18n/` zero-dependency quản lý bản dịch `en`/`vi` (`locales/{en,vi}.json`, `LanguageStore`).
* **Mô hình định lượng & Trực quan hóa**:
  * **Tier 1 (Regime Filter)**: `hmmlearn` (`GaussianHMM`), `scikit-learn`.
  * **Tier 2 (Signal Generator)**: Bộ lọc Kalman 1D Local-Level viết thuần bằng `numpy` trên log-close.
  * **Plotting**: `matplotlib` dùng backend non-interactive `Agg` xuất ảnh PNG vào `outputs/` (nhãn biểu đồ hỗ trợ `en`/`vi`).
* **Kiểm thử & Type Check**: `pytest` trong `tests/` (chạy qua `.venv/bin/python -m pytest -q`) và `pyright` (`.venv/bin/pyright`, cấu hình `[tool.pyright]` trong `pyproject.toml`).

---

## 2. Nguyên Tắc Cốt Lõi & Bất Biến Hệ Thống (Core Invariants)
1. **Strict Causality / Zero Look-Ahead Bias (`src/radar/quant/` & `src/radar/backtest/`)**:
   * **Tier 1 (`HMMRegimeFilter`)**: Walk-forward `GaussianHMM` 3 trạng thái trên `SPY` hoặc ETF ngành SPDR tương ứng từng mã khi `REGIME_MODE=auto` (`RegimeMapStore` / `data/regime_map.json`, fallback `SPY`), dùng đặc trưng `(log_return, rolling_vol` cửa sổ 20 bar). Chuẩn hóa đặc trưng (`scaler_mean`, `scaler_std`) **chỉ fit trên cửa sổ training**; kiểm tra ma trận xác suất sau EM (`_has_valid_prob_matrices`), fallback `diag` và sửa hàng suy biến zero-sum (`_sanitize_hmm_probs`) giữ nguyên tính nhân quả; gán nhãn trạng thái xác định (`raw_to_canonical`: `0` = Calm Growth có volatility thấp nhất, `1` = Noisy Sideways, `2` = High-Vol Crash có volatility cao nhất) và lọc tiến nhân quả (`_FittedHMMState.step`) tới bar `t-1`.
   * **Tier 2 (`KalmanSignalGenerator`)**: Lọc Kalman 1D thuần NumPy trên `log(close)`, tính innovation Z-score nhân quả chỉ dùng các bar `<= i`.
   * **Auto-Tuning (`radar.backtest.optimizer`)**: Tối ưu tham số Tier 2 (`Q`, `zscore_window`, `entry_z`, `exit_z`; giữ cố định `R = 1e-3`) qua **Train/Holdout Validation Gate** (`train_ratio = 0.70`, plateau smoothing `0.70`, chỉ chấp nhận `auto_tuned` khi `val_trades >= 2`, `val_score > 0`, `|val_max_dd| <= 25%`, `improvement >= 0.10` so với baseline mặc định trên Holdout Val). Khi chạy hàng loạt (không `--force`), luôn giữ nguyên profile được ghim `manual`.
   * **Khớp lệnh mô phỏng (`run_backtest`)**: Tín hiệu tại `t-1` (`kalman_zscore[t-1]`, `regime[t-1]`) chỉ được phép khớp lệnh tại `open[t]` với trượt giá mặc định `0.05%` mỗi chiều (`slippage_rate = 0.0005`).
   * **A/B Comparison (`run_ab_comparison`)**: So sánh Scenario A (chỉ Kalman) và Scenario B (HMM Regime Filter + Kalman, chặn mở long mới khi `regime == 2`, tùy chọn `--exit-on-crash`) cùng Buy & Hold trên đúng cùng tập out-of-sample (`eval_start_idx`).
2. **100% Alert-Only Safety (`src/radar/scanner/`)**:
   * Hệ thống scanner mặc định **chỉ đọc dữ liệu thị trường và gửi thông báo Discord Webhook Embeds**. Tuyệt đối **không** thêm API đặt lệnh ngoài `src/radar/execution/` (chỉ kết nối `paper-api.alpaca.markets`).
3. **Train / Serve Parity (`radar.quant` ↔ `radar.backtest` & `radar.scanner`)**:
   * `SignalScanner` và `run_ab_comparison` tái sử dụng trực tiếp `HMMRegimeFilter`, `KalmanSignalGenerator` từ `radar.quant` và `SchwabDataLoader`, `AlpacaDataLoader`, `MarketDataStore` từ `radar.data` với cùng tham số mặc định (`hmm_n_states=3`, `hmm_min_train_bars=252`, `entry_zscore=-1.5`, `exit_zscore=1.0`, v.v.).
   * `SignalScanner`, `SchwabRadarBot` (và `main.py backtest`/`main.py tune` với các store tương ứng) dùng chung `WatchlistStore` (`data/watchlist.json`), `LanguageStore` (`data/language.json`), `RegimeMapStore` (`data/regime_map.json`) và `SymbolParamsStore` (`data/symbol_params.json`) với cơ chế hot-reload nguyên tử (trừ khi ghi đè tường minh bằng cờ `--symbols`, `--lang`, `--regime-mode`/`--regime-symbol`, cờ Kalman, hoặc `--no-symbol-params`/`--no-saved-params`).
   * Trước khi đánh giá model trong live scan, bắt buộc gọi `filter_closed_bars()` để loại bỏ nến đang chạy chưa đóng cửa.
4. **Schwab Intraday Resampling & Incremental Cache (`src/radar/data/`)**:
   * API `/marketdata/v1/pricehistory` của Schwab hỗ trợ tần suất phút `1, 5, 10, 15, 30` (không có `60`). Do đó timeframe `1h` được tải ở mức `30m` theo từng chunk 30 ngày (`INTRADAY_CHUNK_SIZE`) và resample về RTH `1h` (`origin="start_day"`, `offset="30min"`, `America/New_York`) qua `resample_30m_to_1h()`.
   * Hỗ trợ `SUPPORTED_TIMEFRAMES = ("1d", "1h", "15m")`; lưu trữ tăng tiến bằng `MarketDataStore.merge_ohlcv()` và ghi nguyên tử (`os.replace`).

---

## 3. Cấu Trúc Thư Mục & Module
* `main.py` & `src/radar/cli.py`: Entrypoint thống nhất duy nhất ở thư mục gốc (`scan`, `bot`, `backtest`, `tune`, `data`, `logs`).
* `src/radar/data/`: Load cấu hình `.env`, `create_data_loader`, `MarketDataStore`, `WatchlistStore` (`data/watchlist.json`), `RegimeMapStore` (`regime_map.py`, `data/regime_map.json`, built-in SPDR sector mapping + Yahoo Finance lookup cache), `SymbolParamsStore` (`symbol_params.py`, `data/symbol_params.json`, `KalmanParamSet`, `SymbolParamProfile`), `resample_30m_to_1h`, `SchwabDataLoader`, `AlpacaDataLoader`.
* `src/radar/telemetry/`: Rotating logging ẩn bí mật, `JsonlAuditWriter`, và bộ phân tích log (`logs`).
* `src/radar/quant/`: `HMMRegimeFilter`, `KalmanSignalGenerator`, `load_aligned_data` dùng chung cho cả backtest và live scanner.
* `src/radar/i18n/`: Bản dịch `en`/`vi` zero-dependency (`locales/en.json`, `locales/vi.json`), `t()`, `get_regime_label()`, `resolve_effective_language()`, `LanguageState`, `LanguageStore` (`data/language.json`).
* `src/radar/execution/`: `AlpacaPaperTrader` (chỉ kết nối `paper-api.alpaca.markets`).
* `src/radar/backtest/`: `BacktestConfig`, `TradeRecord`, `BacktestResult`, `ABComparisonResult`, `compute_metrics`, `run_backtest`, `run_ab_comparison`, `reporting.py`, `plot_backtest_results` (hỗ trợ `lang`), `optimizer.py` (`AutoTuneConfig`, `tune_symbol_params`, `tune_watchlist_params`), `tune_cli.py` (`main.py tune`).
* `src/radar/scanner/`: `ScannerConfig`, `RegimeSnapshot`, `SignalEvent`, `HeartbeatReport`, `ScanSummary`, lịch phiên ET, `AlertCooldownManager`, `DiscordNotifier` (hỗ trợ `en`/`vi`), `preflight.py`, `SignalScanner` (hot-reload watchlist, language, regime_map & symbol_params).
* `src/radar/bot/`: `BotConfig`, `AuthorizationGuard`, `SystemdServiceInspector`, `LogInspector`, `QuantRadarService`, `AutoDeleteManager` (`autodelete.py`), `AutoTuneScheduleStore` & `AutoTuneScheduler` (`scheduler.py`, `data/autotune_schedules.json`), `RadarCommandTranslator` (`translator.py`), `SchwabRadarBot` (Slash Commands: `/status`, `/logs`, `/radar`, `/chart`, `/backtest` [1 mã PNG & nhiều mã summary], `/portfolio`, `/cooldowns`, `/scan-now`, `/restart`, `/language`, `/watchlist` [`list`/`add`/`remove`/`reset`/`regime`], `/params` [`view`/`tune`/`set`/`reset`], `/schedule` [`set`/`status`/`pause`/`resume`/`off`/`run`], `/autodelete` [`set`/`off`/`status`/`run`]; CLI parameter parity cho các lệnh quant).
* `deploy/`: Script cài đặt `.venv` và `systemd` service (`install_systemd.sh`).
* `tests/`:
  * `test_data_loader.py`: Config, resampling RTH, incremental merge, batch quotes, HTTP `401`/`429`/network retry (`src/radar/data/`).
  * `test_regime_map.py`: `RegimeMapStore` sector ETF mapping, override precedence, online lookup caching & atomic persistence (`src/radar/data/regime_map.py`).
  * `test_symbol_params.py`: `KalmanParamSet` validation, `SymbolParamsStore` hot-reload, stale checks & atomic persistence (`src/radar/data/symbol_params.py`).
  * `test_auto_tuner.py`: `compute_objective_score`, plateau scoring, causal Holdout Validation Gate, `manual` profile preservation & `main.py tune` CLI (`src/radar/backtest/optimizer.py`, `src/radar/backtest/tune_cli.py`).
  * `test_backtest_engine.py`: Truncation invariance (expanding & rolling HMM), regression sanitize `transmat_`/`startprob_` suy biến, khớp lệnh `t-1 -> open[t]`, canonical state ordering, Kalman, metrics, A/B gating, plotting, saved params & `regime_symbol=auto` (`src/radar/quant/`, `src/radar/backtest/`).
  * `test_signal_scanner.py`: `15m` RTH bars, lịch đóng nến ET, `filter_closed_bars`, `next_scheduled_event`, cooldown 4h persistence, Discord embed & `429` retry, heartbeat, hot-reload language/regime_map/symbol_params (`src/radar/quant/`, `src/radar/scanner/`).
  * `test_discord_bot.py`: Authorization guard, systemd inspector, CLI parameter parity, multi-symbol `/backtest`, `/watchlist` (kể cả `regime`), `/params`, `/schedule`, `/autodelete` (`src/radar/bot/`).
  * `test_i18n.py`: Parity khóa/placeholder `en.json`↔`vi.json`, `LanguageStore` atomic persistence & hot-reload, `RadarCommandTranslator`, localized bot/scanner embeds, `/language` re-sync & HTTP error feedback (`src/radar/i18n/`, `src/radar/bot/`, `src/radar/scanner/`).
  * `test_paper_trader.py`: Alpaca paper trading API (`src/radar/execution/`).
  * `test_scanner_logging.py` & `test_analyze_logs.py`: Rotating log, redaction, JSONL audit & log analyzer (`src/radar/telemetry/`).
  * `test_cli.py`: Entrypoint thống nhất `main.py` / `src/radar/cli.py` và các subcommand CLI (kể cả `tune`).
* `data/`: Cache `.parquet`/`.csv` và 7 state JSON (`alert_cooldowns.json`, `watchlist.json`, `autodelete.json`, `language.json`, `regime_map.json`, `symbol_params.json`, `autotune_schedules.json` — đã có trong `.gitignore`, **không** commit).
* `logs/`: `signal_scanner.log` và `scanner_evaluations*.jsonl` (đã có trong `.gitignore`, **không** commit).
* `outputs/`: Biểu đồ backtest PNG (đã có trong `.gitignore`, **không** commit).
* `pyproject.toml`: Cấu hình build (`package-data` gồm `radar.i18n` `locales/*.json`), console script, `pytest` và `pyright`.
* `.env.example` & `.env`: Cấu hình Alpaca, Schwab, Discord Webhook, Discord Bot, `RADAR_LANG`, `DEFAULT_WATCHLIST`, `REGIME_MODE` (`.env` bị gitignore, **không** commit).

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
* **Chạy Auto-Tune Kalman (Dry-Run xem trước Holdout Gate)**:
  ```bash
  .venv/bin/python main.py tune --timeframe 1h --dry-run
  ```
* **Chạy Live Scanner kiểm tra an toàn (Dry-Run 1 vòng)**:
  ```bash
  .venv/bin/python main.py scan --run-once --dry-run
  ```
* **Kiểm tra dữ liệu cache**: Dùng skill `quant-backtest-audit` (`.agents/skills/quant-backtest-audit/scripts/validate-data-cache.py`).
