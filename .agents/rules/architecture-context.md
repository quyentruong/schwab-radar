# schwab-radar Architecture & Technical Context

Tài liệu này tóm tắt kiến trúc, Data Schema, bất biến nhân quả (causality invariants) và quy ước phát triển hiện tại của **schwab-radar** để agent nắm context ngay lập tức khi mở phiên chat mới.

---

## 1. Thành Phần Hệ Thống & Tech Stack
* **Ngôn ngữ & Môi trường**: Python `3.13` chạy qua virtualenv `.venv/` (`.venv/bin/python`).
* **Dữ liệu thị trường & Auth**: `schwabdev` (`>=2.5.0`), Alpaca REST API (qua `requests`), `python-dotenv` (đọc `DATA_PROVIDER`, `ALPACA_*`, `APP_KEY`, `APP_SECRET`, `CALLBACK_URL`, `DISCORD_WEBHOOK_URL`, `DISCORD_BOT_*`, `RADAR_LANG`, `DEFAULT_WATCHLIST`, `REGIME_MODE` từ `.env`).
* **Xử lý dữ liệu & Lưu trữ cục bộ**: `pandas`, `pyarrow`, `numpy`. Cấu trúc `data/` phân tầng quản lý qua `DataPaths` (`src/radar/data/paths.py`, tự động migrate an toàn từ layout phẳng cũ qua `migrate_legacy_data_layout()`):
  * `data/cache/ohlcv/{1d,1h,15m}/{SYMBOL}_{timeframe}.{parquet|csv}` với index `timestamp` kiểu UTC `DatetimeIndex` và 5 cột `open, high, low, close, volume`.
  * `data/cache/`: `earnings_calendar.json`, `news_cache.json`.
  * `data/state/`: 8 state JSON nguyên tử (`watchlist.json`, `holdings.json`, `regime_map.json`, `symbol_params.json`, `language.json`, `alert_cooldowns.json`, `autodelete.json`, `autotune_schedules.json`).
* **Bot & Đa ngôn ngữ**: `discord.py` (`>=2.4.0`) cho Discord Gateway Bot 2 chiều (Slash Commands); package `src/radar/i18n/` zero-dependency quản lý bản dịch `en`/`vi` (`locales/{en,vi}.json`, `LanguageStore`).
* **Mô hình định lượng & Trực quan hóa**:
  * **Tier 1 (Regime Filter)**: `hmmlearn` (`GaussianHMM`), `scikit-learn`.
  * **Tier 2 (Signal Generator)**: Bộ lọc Kalman 1D Local-Level viết thuần bằng `numpy` trên log-close.
  * **Risk Shields & Dynamic Exit**: `CrashGuardEvaluator` (Layer 1 OHLCV shock/cooldown/ATR stop), `EarningsCalendarStore` (Layer 2a Yahoo Finance blackout), `NewsRiskMonitor` (Layer 2b Alpaca News / Yahoo RSS), và `BullExitEvaluator` (nới `exit_z` & khóa Profit-Ride khi Bull Regime xác nhận).
  * **Plotting**: `matplotlib` dùng backend non-interactive `Agg` xuất ảnh PNG vào `outputs/` (nhãn biểu đồ hỗ trợ `en`/`vi`).
* **Kiểm thử & Type Check**: `pytest` trong `tests/` (chạy qua `.venv/bin/python -m pytest -q`) và `pyright` (`.venv/bin/pyright`, cấu hình `[tool.pyright]` trong `pyproject.toml`).

---

## 2. Nguyên Tắc Cốt Lõi & Bất Biến Hệ Thống (Core Invariants)
1. **Strict Causality / Zero Look-Ahead Bias (`src/radar/quant/` & `src/radar/backtest/`)**:
   * **Tier 1 (`HMMRegimeFilter`)**: Walk-forward `GaussianHMM` 3 trạng thái trên `SPY` hoặc ETF ngành SPDR tương ứng từng mã khi `REGIME_MODE=auto` (`RegimeMapStore` / `data/state/regime_map.json`, fallback `SPY`), dùng đặc trưng `(log_return, rolling_vol` cửa sổ 20 bar). Chuẩn hóa đặc trưng (`scaler_mean`, `scaler_std`) **chỉ fit trên cửa sổ training**; kiểm tra ma trận xác suất sau EM (`_has_valid_prob_matrices`), fallback `diag` và sửa hàng suy biến zero-sum (`_sanitize_hmm_probs`) giữ nguyên tính nhân quả; gán nhãn trạng thái xác định (`raw_to_canonical`: `0` = Calm Growth có volatility thấp nhất, `1` = Noisy Sideways, `2` = High-Vol Crash có volatility cao nhất) và lọc tiến nhân quả (`_FittedHMMState.step`) tới bar `t-1`.
   * **Tier 2 (`KalmanSignalGenerator`)**: Lọc Kalman 1D thuần NumPy trên `log(close)`, tính innovation Z-score nhân quả chỉ dùng các bar `<= i`.
   * **Layer 1 Crash Guard (`CrashGuardEvaluator`)**: Hoàn toàn nhân quả (`shift(1)` baseline ATR/volume), chặn BUY khi `regime == 2`, `prob_crash >= 0.40`, đang trong `shock_cooldown_bars = 3` (ATR `2.5x`, gap-down `>= 7%`, volume climax, market shock `2.5%`/1 bar hoặc `4%`/3 bar), `live_daily_change_pct <= -7%`, hoặc `zscore < -3.5`; thoát khẩn cấp khi `prob_crash >= 0.60`, phát hiện shock, hoặc trailing stop `3.0 * ATR`.
   * **Layer 2a/2b Event Risk Shields (`EarningsCalendarStore`, `NewsRiskMonitor`)**: Layer 2a cache lịch earnings Yahoo Finance tại `data/cache/earnings_calendar.json` (TTL dương 24h / âm 12h, bỏ qua ETF, chặn `[-2d, +1d]`). Layer 2b quét tin xấu qua Alpaca News API (fallback Yahoo Finance RSS, cache 10 phút tại `data/cache/news_cache.json`) cho cổ phiếu, ETF ngành và macro `SPY`.
   * **Bull-Regime Dynamic Exit (`BullExitEvaluator`)**: Hoàn toàn nhân quả (`evaluate_bull_exit`, `infer_causal_position_context`). Khi vị thế đang giữ nằm trong Bull Regime xác nhận (`regime == 0`, `prob_calm >= 0.65`, `prob_crash <= 0.15`, không shock cooldown, ETF ngành `>= SMA20`, Kalman slope dương, tin sạch & không blackout earnings), nới `exit_z` thêm `+0.75` (trần `2.5`); sau khi vượt ngưỡng cơ sở hoặc lãi `>= 2%`, bật khóa Profit-Ride (`2.0 * ATR` trailing, gãy Kalman trend `z <= 0`, hoặc thoát khi rủi ro tin/earnings).
   * **Auto-Tuning (`radar.backtest.optimizer`)**: Tối ưu tham số Tier 2 (`Q`, `zscore_window`, `entry_z`, `exit_z`; giữ cố định `R = 1e-3`) qua **Train/Holdout Validation Gate** (`train_ratio = 0.70`, plateau smoothing `0.70`, chỉ chấp nhận `auto_tuned` khi `val_trades >= 2`, `val_score > 0`, `|val_max_dd| <= 25%`, `improvement >= 0.10` so với baseline mặc định trên Holdout Val). Optimizer áp dụng `CrashGuardEvaluator` & `BullExitEvaluator` đồng bộ với backtest; khi chạy hàng loạt (không `--force`), luôn giữ nguyên profile được ghim `manual`.
   * **Khớp lệnh mô phỏng (`run_backtest`)**: Tín hiệu tại `t-1` (`kalman_zscore[t-1]`, `regime[t-1]`) chỉ được phép khớp lệnh tại `open[t]` với trượt giá mặc định `0.05%` mỗi chiều (`slippage_rate = 0.0005`).
   * **A/B Comparison (`run_ab_comparison`)**: So sánh Scenario A (**giữ nguyên chỉ Kalman**) và Scenario B (HMM Regime Filter + Layer 1 Crash Guard + Bull-Regime Dynamic Exit + Kalman, tùy chọn `--exit-on-crash`, `--no-crash-guard`, `--no-bull-exit`) cùng Buy & Hold trên đúng cùng tập out-of-sample (`eval_start_idx`).
2. **100% Alert-Only Safety (`src/radar/scanner/`)**:
   * Hệ thống scanner mặc định **chỉ đọc dữ liệu thị trường và gửi thông báo Discord Webhook Embeds**. Tuyệt đối **không** thêm API đặt lệnh ngoài `src/radar/execution/` (chỉ kết nối `paper-api.alpaca.markets`).
3. **Train / Serve Parity (`radar.quant` ↔ `radar.backtest` & `radar.scanner`)**:
   * `SignalScanner` và `run_ab_comparison` tái sử dụng trực tiếp `HMMRegimeFilter`, `KalmanSignalGenerator`, `CrashGuardEvaluator`, `BullExitEvaluator` từ `radar.quant` và `SchwabDataLoader`, `AlpacaDataLoader`, `MarketDataStore`, `EarningsCalendarStore`, `NewsRiskMonitor` từ `radar.data` với cùng tham số mặc định (`hmm_n_states=3`, `hmm_min_train_bars=252`, `entry_zscore=-1.5`, `exit_zscore=1.0`, `shock_gap_down_pct=0.07`, `bull_exit_boost=0.75`, v.v.).
   * `SignalScanner`, `SchwabRadarBot` (và `main.py backtest`/`main.py tune` với các store tương ứng) dùng chung `DataPaths` và hot-reload nguyên tử cho `WatchlistStore` (`data/state/watchlist.json`), `HoldingsStore` (`data/state/holdings.json`), `LanguageStore` (`data/state/language.json`), `RegimeMapStore` (`data/state/regime_map.json`) và `SymbolParamsStore` (`data/state/symbol_params.json`) (trừ khi ghi đè tường minh bằng cờ `--symbols`, `--lang`, `--regime-mode`/`--regime-symbol`, cờ Kalman, hoặc `--no-symbol-params`/`--no-saved-params`).
   * `QuantRadarService` (`/radar`) dùng báo giá live batch mặc định (`radar_live_quotes=True`, fallback cache), hỗ trợ `refresh=True` tải nến đóng mới nhất, và phản ánh đầy đủ guard parity với `SignalScanner` (CrashGuard, `live_gap_down`, earnings blackout, bad news cổ phiếu / ETF ngành / macro `SPY`, cooldown, `RIDE`).
   * Trước khi đánh giá model trong live scan, bắt buộc gọi `filter_closed_bars()` để loại bỏ nến đang chạy chưa đóng cửa.
4. **Schwab Intraday Resampling & Incremental Cache (`src/radar/data/`)**:
   * API `/marketdata/v1/pricehistory` của Schwab hỗ trợ tần suất phút `1, 5, 10, 15, 30` (không có `60`). Do đó timeframe `1h` được tải ở mức `30m` theo từng chunk 30 ngày (`INTRADAY_CHUNK_SIZE`) và resample về RTH `1h` (`origin="start_day"`, `offset="30min"`, `America/New_York`) qua `resample_30m_to_1h()`.
   * Hỗ trợ `SUPPORTED_TIMEFRAMES = ("1d", "1h", "15m")`; lưu trữ tăng tiến bằng `MarketDataStore.merge_ohlcv()` và ghi nguyên tử (`os.replace`) vào `data/cache/ohlcv/{tf}/`. `MarketDataStore.prune_unused()` dọn cache cũ không còn thuộc watchlist/holdings/regime ETF (`main.py data --prune`).

---

## 3. Cấu Trúc Thư Mục & Module
* `main.py` & `src/radar/cli.py`: Entrypoint thống nhất duy nhất ở thư mục gốc (`scan`, `bot`, `backtest`, `tune`, `data`, `logs`).
* `src/radar/data/`: Load cấu hình `.env`, `DataPaths` & `migrate_legacy_data_layout` (`paths.py`), `create_data_loader`, `MarketDataStore` (`list_cached_files`, `prune_unused`), `WatchlistStore` (`data/state/watchlist.json`), `HoldingsStore` (`holdings.py`, `data/state/holdings.json`), `RegimeMapStore` (`regime_map.py`, `data/state/regime_map.json`, built-in SPDR sector mapping + Yahoo Finance lookup cache), `SymbolParamsStore` (`symbol_params.py`, `data/state/symbol_params.json`, `KalmanParamSet`, `SymbolParamProfile`), `EarningsCalendarStore` (`earnings.py`, `data/cache/earnings_calendar.json`), `NewsRiskMonitor` (`news.py`, `data/cache/news_cache.json`), `resample_30m_to_1h`, `SchwabDataLoader`, `AlpacaDataLoader`.
* `src/radar/telemetry/`: Rotating logging ẩn bí mật, `JsonlAuditWriter` (các quyết định `HOLD_BULL_RIDE`, `BLOCKED_SHOCK_GUARD`, `BLOCKED_EARNINGS_BLACKOUT`, `BLOCKED_BAD_NEWS`, v.v.), và bộ phân tích log (`logs`).
* `src/radar/quant/`: `HMMRegimeFilter`, `KalmanSignalGenerator`, `CrashGuardEvaluator` (`crash_guard.py`), `BullExitEvaluator` (`bull_exit.py`), `load_aligned_data` dùng chung cho backtest, auto-tuner, live scanner và bot.
* `src/radar/i18n/`: Bản dịch `en`/`vi` zero-dependency (`locales/en.json`, `locales/vi.json`), `t()`, `get_regime_label()`, `resolve_effective_language()`, `LanguageState`, `LanguageStore` (`data/state/language.json`).
* `src/radar/execution/`: `AlpacaPaperTrader` (chỉ kết nối `paper-api.alpaca.markets`).
* `src/radar/backtest/`: `BacktestConfig`, `TradeRecord`, `BacktestResult`, `ABComparisonResult`, `compute_metrics`, `run_backtest`, `run_ab_comparison`, `reporting.py`, `plot_backtest_results` (hỗ trợ `lang`), `optimizer.py` (`AutoTuneConfig`, `tune_symbol_params`, `tune_watchlist_params`), `tune_cli.py` (`main.py tune`).
* `src/radar/scanner/`: `ScannerConfig`, `RegimeSnapshot`, `SignalEvent`, `HeartbeatReport`, `ScanSummary`, lịch phiên ET, `AlertCooldownManager`, `DiscordNotifier` (hỗ trợ `en`/`vi`), `preflight.py`, `SignalScanner` (hot-reload watchlist, holdings, language, regime_map & symbol_params; 3-layer shields & Bull Profit-Ride).
* `src/radar/bot/`: `BotConfig`, `AuthorizationGuard`, `SystemdServiceInspector`, `LogInspector`, `QuantRadarService` (live quotes & guard parity), `HoldingsService`, `AutoDeleteManager` (`autodelete.py`), `AutoTuneScheduleStore` & `AutoTuneSchedulerManager` (`scheduler.py`, `data/state/autotune_schedules.json`), `RadarCommandTranslator` (`translator.py`), `SchwabRadarBot` (Slash Commands: `/status`, `/logs`, `/radar` [live quotes + `refresh` + `RIDE`], `/chart`, `/backtest` [1 mã PNG & nhiều mã summary, `bull_exit`], `/portfolio`, `/cooldowns`, `/scan-now` [`bull_exit`], `/restart`, `/language`, `/watchlist` [`list`/`add`/`remove`/`reset`/`regime`], `/holdings` [`list`/`add`/`remove`/`clear`], `/params` [`view`/`tune`/`set`/`reset`], `/schedule` [`set`/`status`/`pause`/`resume`/`off`/`run`], `/autodelete` [`set`/`off`/`status`/`run`]; CLI parameter parity cho các lệnh quant).
* `deploy/`: Script cài đặt `.venv` và `systemd` service (`install_systemd.sh`).
* `tests/`:
  * `test_data_loader.py`: Config, `DataPaths`, idempotent legacy migration, cache pruning, `HoldingsStore`, resampling RTH, incremental merge, batch quotes, HTTP `401`/`429`/network retry (`src/radar/data/`).
  * `test_regime_map.py`: `RegimeMapStore` sector ETF mapping, override precedence, online lookup caching & atomic persistence (`src/radar/data/regime_map.py`).
  * `test_symbol_params.py`: `KalmanParamSet` validation, `SymbolParamsStore` hot-reload, stale checks & atomic persistence (`src/radar/data/symbol_params.py`).
  * `test_crash_guard.py`: Tính nhân quả `CrashGuardEvaluator`, soft `prob_crash` gates, shock/gap-down `7%`, market circuit breaker, cooldown bars, Z-score floor & ATR trailing stop (`src/radar/quant/crash_guard.py`).
  * `test_event_guards.py`: `EarningsCalendarStore` blackout/ETF skip/TTL cache & `NewsRiskMonitor` Alpaca/Yahoo RSS scoring/caching (`src/radar/data/earnings.py`, `src/radar/data/news.py`).
  * `test_auto_tuner.py`: `compute_objective_score`, plateau scoring, causal Holdout Validation Gate, `manual` profile preservation & `main.py tune` CLI (`src/radar/backtest/optimizer.py`, `src/radar/backtest/tune_cli.py`).
  * `test_backtest_engine.py`: Truncation invariance (expanding/rolling HMM & `BullExitEvaluator` / Profit-Ride locks), regression sanitize `transmat_`/`startprob_` suy biến, khớp lệnh `t-1 -> open[t]`, canonical state ordering, Kalman, metrics, A/B gating, plotting, saved params & `regime_symbol=auto` (`src/radar/quant/`, `src/radar/backtest/`).
  * `test_signal_scanner.py`: `15m` RTH bars, lịch đóng nến ET, `filter_closed_bars`, `next_scheduled_event`, cooldown 4h persistence, Discord embed & `429` retry, heartbeat, 3-layer shields, `HoldingsStore` / Bull Profit-Ride lifecycle, hot-reload language/regime_map/symbol_params (`src/radar/quant/`, `src/radar/scanner/`).
  * `test_discord_bot.py`: Authorization guard, systemd inspector, CLI parameter parity, `/radar` live quotes & guard/sector-news parity, multi-symbol `/backtest`, `/watchlist` (kể cả `regime`), `/holdings`, `/params`, `/schedule`, `/autodelete` (`src/radar/bot/`).
  * `test_i18n.py`: Parity khóa/placeholder `en.json`↔`vi.json`, `LanguageStore` atomic persistence & hot-reload, `RadarCommandTranslator`, localized bot/scanner embeds, `/language` re-sync & HTTP error feedback (`src/radar/i18n/`, `src/radar/bot/`, `src/radar/scanner/`).
  * `test_paper_trader.py`: Alpaca paper trading API (`src/radar/execution/`).
  * `test_scanner_logging.py` & `test_analyze_logs.py`: Rotating log, redaction, JSONL audit & log analyzer (`src/radar/telemetry/`).
  * `test_cli.py`: Entrypoint thống nhất `main.py` / `src/radar/cli.py` và các subcommand CLI (kể cả `tune`).
* `data/`: Layout phân tầng `data/state/` (8 state JSON: `watchlist.json`, `holdings.json`, `regime_map.json`, `symbol_params.json`, `language.json`, `alert_cooldowns.json`, `autodelete.json`, `autotune_schedules.json`) và `data/cache/` (`ohlcv/{1d,1h,15m}/{SYMBOL}_{tf}.{parquet|csv}`, `earnings_calendar.json`, `news_cache.json`) — đã có trong `.gitignore`, **không** commit.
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
