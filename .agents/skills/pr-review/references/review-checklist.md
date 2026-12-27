# schwab-radar Code Quality & PR Review Checklist

Tài liệu tham chiếu này quy định chi tiết các tiêu chí để đánh giá chất lượng code và tính toàn vẹn định lượng khi thực hiện PR Review trong dự án **schwab-radar**.

---

## Phần 1: 5 Trụ Cột Cốt Lõi (Áp dụng cho mọi phân hệ)

### 1. Refactor, Modularity & Type Safety (Pylance Clean)
* [ ] **Type Annotations & Dataclasses**: Có `from __future__ import annotations`, type hints đầy đủ, dùng `@dataclass(frozen=True)` cho cấu hình/record bất biến không?
* [ ] **Zero Pylance Diagnostics (`Optional`, Unbound, Redeclaration)**:
  * Mọi biến `T | None` có được narrow (`if x is None: raise ...` / `if x is not None:` / fallback) trước khi truy cập thuộc tính, index hoặc truyền hàm không? Không lạm dụng `# type: ignore`?
  * Không có biến bị dùng trước khi gán ở một nhánh (`reportPossiblyUnboundVariable`) hoặc re-annotate kiểu ở nhánh khác (`reportRedeclaration`)?
  * Module optional kiểu `try/except ImportError` (ví dụ `fcntl = None`) có được kiểm tra `if fcntl is not None:` trước khi dùng không?
* [ ] **Pandas / NumPy / Collection Typing**:
  * Không truyền `pd.DataFrame | None` vào hàm nhận `pd.DataFrame`; cell lookup trên DataFrame tránh `df.loc[i, col]` trả union rộng (ưu tiên `df.iloc[i]["col"]` + ép kiểu tường minh).
  * Scalar trả về từ NumPy (`np.linalg.slogdet`, phần tử `ndarray`) được ép `float(...)`/`int(...)` khi gán cho biến/field chuẩn.
  * Không nối `list` khác kiểu con bằng `+` (dùng `[*a, *b]` hoặc `Sequence[...]`), không để `unused import` hay `unused variable` (dùng `_`).
* [ ] **Phân Tầng Đúng Nơi**:
  * I/O Schwab/Alpaca API, `DataPaths` (`paths.py`), `WatchlistStore`, `HoldingsStore`, `RegimeMapStore`, `SymbolParamsStore`, `EarningsCalendarStore`, `NewsRiskMonitor` & OHLCV storage → `src/radar/data/`
  * Mô hình nhân quả dùng chung (`HMMRegimeFilter`, `KalmanSignalGenerator`, `CrashGuardEvaluator`, `BullExitEvaluator`) → `src/radar/quant/`
  * Bản dịch `en`/`vi` zero-dependency (`locales/*.json`, `LanguageStore`) → `src/radar/i18n/`
  * Thực thi Paper Trading (`paper-api.alpaca.markets`) → `src/radar/execution/`
  * Mô phỏng backtest, auto-tuner Kalman (`optimizer.py`, `tune_cli.py`), báo cáo & biểu đồ → `src/radar/backtest/`
  * Live scheduling, cooldown & Discord Webhook → `src/radar/scanner/`
  * Discord Gateway Bot (`QuantRadarService`, `HoldingsService`, `AutoDeleteManager`, `AutoTuneSchedulerManager`, Slash Commands) → `src/radar/bot/`
  * Logging xoay vòng, JSONL audit & phân tích log → `src/radar/telemetry/`
* [ ] **Single Responsibility**: Hàm dài hoặc lồng nhiều tầng đã được tách helper thuần, dễ test không?

### 2. Quant Causality, Numerical Stability & Performance
* [ ] **Zero Look-Ahead Bias**: Có bất kỳ phép fit scaler, HMM smoothing toàn chuỗi (`predict_proba` trên toàn bộ chuỗi), `shift(-1)`, hoặc `rolling(..., center=True)` nào nhìn trước dữ liệu tương lai không?
* [ ] **Ổn Định Số Học**: Có phòng vệ chia `0`, `std <= 1e-12`, giá `<= 0` trước `np.log`, `NaN`/`Inf`, và regularize covariance trước khi nghịch đảo/tính định thức không?
* [ ] **Ghi File Nguyên Tử & Incremental**: Ghi cache `data/cache/ohlcv/{tf}/*.parquet|csv`, `data/cache/{earnings_calendar,news_cache}.json` và 8 state JSON trong `data/state/` (`watchlist.json`, `holdings.json`, `regime_map.json`, `symbol_params.json`, `language.json`, `alert_cooldowns.json`, `autodelete.json`, `autotune_schedules.json`) có qua file tạm `.tmp.<pid>*` + `os.replace` không?

### 3. Khử Trùng Lặp Mã Nguồn (DRY & Consistency)
* [ ] **Train / Serve Parity**: `radar.scanner`, `radar.bot` và `radar.backtest` có tái sử dụng trực tiếp `HMMRegimeFilter`, `KalmanSignalGenerator`, `CrashGuardEvaluator`, `BullExitEvaluator` từ `radar.quant` và `DataPaths`, `MarketDataStore`, `SchwabDataLoader`, `AlpacaDataLoader`, `EarningsCalendarStore`, `NewsRiskMonitor`, `HoldingsStore` từ `radar.data` thay vì sao chép công thức không?
* [ ] **Dùng Chung Constants & i18n**: Có tái sử dụng `OHLCV_COLUMNS`, `TIMEZONE_ET`, `REGIME_LABELS`, `FALLBACK_WATCHLIST` và `radar.i18n` (`t()`, `get_regime_label()`, `en.json`/`vi.json` parity) thay vì hardcode rời rạc không?

### 4. Edge Cases, Defense in Depth & Error Handling
* [ ] **Exception Hierarchy**: Có dùng đúng `ConfigurationError`, `AuthenticationError`, `NetworkConnectionError`, `APIResponseError` thay vì nuốt lỗi chung chung không?
* [ ] **Biên Dữ Liệu**: Có xử lý an toàn DataFrame `None`/rỗng, `< hmm_min_train_bars` (`252` bar), timestamp lệch giữa `SPY` và target symbol, hoặc missing timezone không?

### 5. Resource Cleanup, Security & Operational Safety
* [ ] **100% Alert-Only Guarantee (Paper-Only Execution)**: Xác nhận không có lệnh đặt/sửa/hủy order nào ngoài `src/radar/execution/` (và `AlpacaPaperTrader` bị khóa cứng chỉ kết nối `paper-api.alpaca.markets`).
* [ ] **Secrets & `.gitignore`**: Không hardcode hay log `APP_KEY`, `APP_SECRET`, `ALPACA_API_KEY`, `ALPACA_API_SECRET`, `DISCORD_WEBHOOK_URL`, `DISCORD_BOT_TOKEN`; `.env`, `tokens.json`, `data/`, `logs/`, `outputs/` không bị lộ vào git.
* [ ] **Cleanup**: Biểu đồ Matplotlib có gọi `plt.close(fig)` sau khi lưu không? Vòng lặp chạy nền có bắt `SIGINT`/`SIGTERM` gọn gàng không?

---

## Phần 2: Checklist Đặc Thù Theo Phân Hệ schwab-radar

### A. Data Loader & API (`src/radar/data/`)
* [ ] **Intraday Resampling `30m → 1h`**: `resample_30m_to_1h` có chuyển sang `TIMEZONE_ET` (`America/New_York`), lọc RTH (`09:30 <= bar < 16:00 ET` khi `extended_hours=False`), và resample bằng `origin="start_day", offset="30min", label="left", closed="left"` không?
* [ ] **Chunking & Incremental Merge**: Tải intraday có chia chunk tối đa `30` ngày (`INTRADAY_CHUNK_SIZE`) và merge giữ nến mới nhất khi trùng timestamp (`keep="last"`) không?
* [ ] **HTTP Error Semantics**:
  * HTTP `401` / `403` có raise `AuthenticationError` **ngay lập tức (không retry)** không?
  * HTTP `429` có tôn trọng `Retry-After` và retry theo backoff không?
  * Lỗi kết nối/timeout có retry rồi mới raise `NetworkConnectionError` không?

### B. Quant Models & Backtest Engine (`src/radar/quant/` & `src/radar/backtest/`)
* [ ] **HMM Walk-Forward (`HMMRegimeFilter`)**:
  * Scaler (`scaler_mean`, `scaler_std`) chỉ fit trên `train_raw` trong cửa sổ training (`expanding` hoặc `rolling`).
  * Sau EM fit, kiểm tra tính hợp lệ của `startprob_`/`transmat_` (`_has_valid_prob_matrices`), fallback `diag` và chỉ sửa hàng suy biến zero-sum (`_sanitize_hmm_probs`) mà không nhìn dữ liệu tương lai.
  * `raw_to_canonical` sắp xếp xác định theo `(mean_vol, -mean_ret)` (`0=Calm`, `1=Noisy`, `2=High-Vol Crash`) để tránh label switching.
  * Lọc tiến dùng `_FittedHMMState.step()` cập nhật `alpha` từng bước một, không dùng smoothing backward.
* [ ] **Kalman Filter (`KalmanSignalGenerator`)**: Innovation `log_prices[i] - x_pred` chỉ dùng trạng thái `x_hat` trước bar `i`; rolling Z-score chỉ dùng cửa sổ `<= i`.
* [ ] **Portfolio Simulation (`run_backtest`, `run_ab_comparison`)**:
  * Quyết định tại bar `t` chỉ đọc `zscores[t-1]` và `regimes[t-1]`, khớp lệnh tại `opens[t]` với slippage 2 chiều (`1 + slippage_rate` khi mua, `1 - slippage_rate` khi bán).
  * Scenario A giữ nguyên **chỉ Kalman**; Scenario B áp dụng HMM + Layer 1 Crash Guard + Bull-Regime Dynamic Exit; Scenario A, Scenario B và Buy & Hold đánh giá trên **cùng một `eval_start_idx`** và cùng chuỗi `aligned_df`.
  * `compute_metrics` dùng `ANNUALIZATION_BARS` phù hợp timeframe (`252.0` cho `1d`, `252.0 * 7.0` cho `1h`, `252.0 * 26.0` cho `15m`).
* [ ] **Crash Guard & Bull-Regime Dynamic Exit (`crash_guard.py`, `bull_exit.py`)**:
  * Baseline ATR & volume của `CrashGuardEvaluator` bắt buộc `shift(1)` (chỉ dùng dữ liệu `<= i`). Kiểm tra soft `prob_crash`, shock cooldown (`shock_gap_down_pct=0.07`), `min_entry_zscore`, và ATR trailing stop.
  * `BullExitEvaluator` chỉ nới `exit_z` khi Bull Regime xác nhận (không shock, ETF ngành `>= SMA20`, Kalman slope dương, tin sạch & không blackout earnings) và giữ khóa Profit-Ride (`2.0 * ATR`, gãy xu hướng Kalman `z <= 0`, hoặc sự kiện rủi ro) nhân quả.
* [ ] **Auto-Tuner Holdout Validation Gate (`optimizer.py`)**:
  * Chỉ sweep grid trên cửa sổ Train (`train_ratio = 0.70`), Holdout Validation tách biệt không rò rỉ; dùng plateau smoothing trước khi shortlist.
  * Chỉ chấp nhận `auto_tuned` khi vượt qua toàn bộ gate (`val_trades >= min_val_trades`, `val_score > 0`, `|val_max_dd| <= max_val_drawdown_pct`, `improvement >= min_val_improvement`).
  * Khi chạy batch (không `--force`), giữ nguyên profile có `source == "manual"`.

### C. Live Signal Scanner & Discord (`src/radar/scanner/`)
* [ ] **Closed-Bar Filtering**: Luôn gọi `filter_closed_bars()` để loại bỏ nến chưa đóng cửa trước khi chạy HMM/Kalman (đặc biệt lưu ý nến `1h` cuối ngày `15:30 ET` đóng cửa lúc `16:00 ET` chỉ dài 30 phút).
* [ ] **US Market Schedule**: Lịch `09:25 ET` heartbeat và `09:30–16:00 ET` scan bỏ qua cuối tuần, xử lý DST đúng qua `ZoneInfo("America/New_York")`.
* [ ] **Cooldown & Dry-Run**:
  * `AlertCooldownManager` khóa theo `(SYMBOL, SIGNAL_TYPE)` (mặc định 4h) và lưu bền vững ra JSON bằng ghi nguyên tử.
  * Khi `--dry-run`, tuyệt đối không gọi `requests.post` tới Discord và **không** ghi nhận cooldown mới.
* [ ] **Discord Retry & Hot-Reload**:
  * `DiscordNotifier` xử lý HTTP `429` (`retry_after`) và timeout hợp lý, không làm sập vòng lặp scanner khi lỗi mạng tạm thời.
  * Hot-reload `data/state/watchlist.json` (`WatchlistStore`), `data/state/holdings.json` (`HoldingsStore`), `data/state/language.json` (`LanguageStore`), `data/state/regime_map.json` (`RegimeMapStore`) và `data/state/symbol_params.json` (`SymbolParamsStore`) mỗi chu kỳ quét/heartbeat trừ khi bị ghi đè tường minh bằng cờ CLI.
  * Layer 2a/2b (`EarningsCalendarStore`, `NewsRiskMonitor`) fail-open khi nguồn ngoài lỗi mạng, cache nguyên tử vào `data/cache/`, bỏ qua ETF cho earnings, và quét tin xấu cả cổ phiếu, ETF ngành lẫn macro `SPY`.

### D. Discord Gateway Bot & i18n (`src/radar/bot/` & `src/radar/i18n/`)
* [ ] **Authorization Fail-Closed**: `AuthorizationGuard` từ chối mọi user ngoài `DISCORD_ALLOWED_USER_IDS` (và kênh ngoài `DISCORD_ALLOWED_CHANNEL_IDS` nếu cấu hình).
* [ ] **i18n Parity & Translation**: `en.json` và `vi.json` khớp 100% khóa và format placeholders; `RadarCommandTranslator` tôn trọng `mode_provider` cố định `en`/`vi` và `/language` re-sync mô tả command có xử lý `discord.HTTPException`.
* [ ] **State Overlay, Holdings, Guard Parity, Scheduler & Auto-Delete**: `/watchlist` chỉ ghi diff overlay vào `data/state/watchlist.json`; `/watchlist regime` ghi override vào `data/state/regime_map.json`; `/holdings` quản lý vị thế thủ công trong `data/state/holdings.json`; `/radar` dùng live quotes (fallback cache), phản ánh guard parity (CrashGuard, earnings, bad news cổ phiếu/ngành/macro `SPY`, `RIDE`) và tùy chọn `refresh`; `/params` lưu/bảo vệ profile `manual` trong `data/state/symbol_params.json`; `/schedule` khóa theo timeframe qua `heavy_semaphore` và tuân thủ `DISCORD_ALLOWED_CHANNEL_IDS` khi gửi báo cáo; `/autodelete` luôn bỏ qua tin nhắn đã ghim (`pinned`) và tuân thủ `DISCORD_ALLOWED_CHANNEL_IDS`.

### E. Unit Tests (`tests/`)
* [ ] **Offline & Deterministic**: Mọi unit test chạy nhanh, không gọi mạng Schwab/Discord thật (dùng mock/stub và synthetic OHLCV), đặt seed cố định.
* [ ] **Pylance Clean trong Tests**: Không có `unused import`/`unused variable`, helper mock nhận payload linh hoạt (`json_data: object = None`), narrowing `None` (ví dụ `loaded = store.load(...); assert loaded is not None`), `df.iloc[0]["col"]` với ép kiểu rõ ràng, và signature fake function/class cho `monkeypatch` khớp kiểu gọi.
* [ ] **Invariant Coverage**: Thay đổi trong `src/radar/quant/` hoặc `src/radar/backtest/` phải có test kiểm chứng truncation invariance (`df[:t+1]` vs `df[:T]`, gồm cả `crash_guard.py` / `bull_exit.py`); thay đổi trong `src/radar/data/earnings.py` / `news.py` phải pass `tests/test_event_guards.py`; thay đổi trong `src/radar/scanner/` phải test closed-bar filtering, cooldown và `--dry-run`; thay đổi trong `src/radar/i18n/` phải pass `tests/test_i18n.py`.
