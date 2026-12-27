# schwab-radar Quantitative Invariants & Schema Reference

Tài liệu tham chiếu các bất biến toán học, schema dữ liệu và quy tắc Train/Serve Parity bắt buộc trong pipeline 2 tầng của **schwab-radar**.

---

## 1. Schema Dữ Liệu OHLCV & Layout `data/` (`src/radar/data/`)
* **Layout phân tầng (`DataPaths`, `src/radar/data/paths.py`)**:
  * Cache OHLCV: `data/cache/ohlcv/{timeframe}/{SYMBOL}_{timeframe}.{parquet|csv}` với `timeframe` thuộc `("1d", "1h", "15m")`.
  * Cache feed sự kiện: `data/cache/earnings_calendar.json`, `data/cache/news_cache.json`.
  * State bền vững: `data/state/{watchlist,holdings,regime_map,symbol_params,language,alert_cooldowns,autodelete,autotune_schedules}.json`.
  * Auto-migrate idempotent từ layout phẳng cũ qua `migrate_legacy_data_layout()`.
* **Index**: `DatetimeIndex` tên `timestamp`, múi giờ **UTC**, sắp xếp tăng dần nghiêm ngặt và không trùng lặp (`~index.duplicated(keep="last")`).
* **Các cột bắt buộc (`OHLCV_COLUMNS`)**: `open`, `high`, `low`, `close`, `volume` (kiểu số hữu hạn `float64`):
  * Giá `open`, `high`, `low`, `close` phải `> 0` (để tính `np.log(close)` an toàn).
  * `volume >= 0`.
  * Toàn vẹn nến: `high >= max(open, close)` và `low <= min(open, close)` và `high >= low`.
* **Resampling `30m → 1h` (`resample_30m_to_1h`)**:
  * Chuyển sang `America/New_York`, lọc RTH (`09:30 <= open < 16:00 ET`), resample theo `1h` với `origin="start_day"`, `offset="30min"`, `label="left"`, `closed="left"`.
  * Thanh cuối ngày mở lúc `15:30 ET` chỉ chứa 30 phút (`15:30–16:00 ET`) và đóng lúc `16:00 ET`.

---

## 2. Tier 1: Walk-Forward Causal HMM (`HMMRegimeFilter`)
* **Tài sản tham chiếu chế độ thị trường**: Mặc định `SPY` hoặc ETF ngành SPDR tương ứng từng mã khi `REGIME_MODE=auto` (`RegimeMapStore` / `data/state/regime_map.json`: `overrides` → built-in offline → online Yahoo Finance lookup cache → fallback `SPY`).
* **Đặc trưng**: `spy_log_return = ln(close[t] / close[t-1])` và `spy_rolling_vol = std(log_ret, window=20)` (`vol_window=20`).
* **Chuẩn hóa & Fit**:
  * Yêu cầu tối thiểu `hmm_min_train_bars = 252` bar hợp lệ trước khi có tín hiệu regime đầu tiên.
  * Retrain mỗi `hmm_retrain_interval = 21` bar theo chế độ `expanding` hoặc `rolling` (`hmm_rolling_window = 504`).
  * `scaler_mean` và `scaler_std` **chỉ tính trên cửa sổ train**, không dùng thống kê toàn chuỗi.
  * Sau EM fit, kiểm tra `startprob_`/`transmat_` hợp lệ (`_has_valid_prob_matrices`); nếu suy biến zero-sum hoặc không hữu hạn, retry `covariance_type="diag"` trước khi sửa hàng zero-sum về phân phối đều `1/n_states` (`_sanitize_hmm_probs`).
* **Ánh xạ trạng thái chuẩn (`raw_to_canonical`)**:
  * Sắp xếp 3 trạng thái theo `(mean_vol, -mean_ret)` trên tập train để cố định ý nghĩa:
    * `0`: Calm Growth (biến động thấp nhất)
    * `1`: Noisy Sideways (biến động trung bình)
    * `2`: High-Vol Crash (biến động cao nhất — chặn mở vị thế Long mới)
* **Lọc tiến nhân quả (`_FittedHMMState.step`)**: Chỉ cập nhật phân phối ẩn `alpha` tiến từng bước tới `i`, dùng `_logsumexp_1d` tránh underflow.

---

## 3. Tier 2: Causal 1D Local-Level Kalman Filter (`KalmanSignalGenerator`)
* **Tham số mặc định**: `process_var = 1e-4`, `measurement_var = 1e-3`, `zscore_window = 20`.
* **Tính nhân quả**: Tại bar `i`, dự báo trước (`x_pred = x_hat`, `p_pred = p_cov + Q`), tính innovation `log_prices[i] - x_pred`, cập nhật Kalman gain, rồi tính `kalman_zscore[i]` trên cửa sổ tối đa `zscore_window` innovation kết thúc tại `i` (fallback `innov / sqrt(s_var)` khi `len(win) < 5` hoặc `std_w <= 1e-12`).
* **Ngưỡng tín hiệu mặc định**: `entry_zscore = -1.5`, `exit_zscore = 1.0`.

---

## 4. Crash Guard, Event Shields & Bull-Regime Dynamic Exit
* **Layer 1 — Causal Crash Guard (`src/radar/quant/crash_guard.py`)**:
  * Baseline ATR (`atr_window=14`) và volume (`volume_window=20`) bắt buộc `shift(1)` trước khi so sánh với bar hiện tại để thỏa mãn truncation invariance.
  * Chặn BUY khi `regime == 2`, `prob_crash >= 0.40`, `shock_cooldown_bars = 3` (ATR `2.5x`, gap-down `>= 7%`, volume climax, market shock `2.5%`/1 bar hoặc `4%`/3 bar), `live_daily_change_pct <= -7%`, hoặc `zscore < -3.5`.
  * Thoát khẩn cấp khi `prob_crash >= 0.60` (khi bật `exit_on_crash_regime`), phát hiện shock, hoặc trailing stop `3.0 * ATR`.
* **Layer 2a/2b — Event Shields (`src/radar/data/earnings.py`, `src/radar/data/news.py`)**:
  * `EarningsCalendarStore`: Cache ngày earnings Yahoo Finance (TTL dương 24h / âm 12h, bỏ qua ETF), chặn BUY trong `[-2d, +1d]`.
  * `NewsRiskMonitor`: Chấm điểm headline rủi ro qua Alpaca News API (fallback Yahoo RSS, cache 10 phút) cho cổ phiếu, ETF ngành và macro `SPY`.
* **Bull-Regime Dynamic Exit (`src/radar/quant/bull_exit.py`)**:
  * Nhân quả tuyệt đối (`BullExitEvaluator`, `evaluate_bull_exit`, `infer_causal_position_context`). Khi Bull Regime xác nhận (`regime == 0`, `prob_calm >= 0.65`, `prob_crash <= 0.15`, không shock cooldown, ETF ngành `>= SMA20`, Kalman trend tăng, tin sạch & không earnings blackout), nới `exit_z` thêm `+0.75` (trần `2.5`).
  * Khóa Profit-Ride kích hoạt sau khi vượt `base_exit_zscore` hoặc lãi `>= 2%`: trailing `2.0 * ATR`, gãy Kalman trend (`z <= 0`), hoặc sự kiện tin/earnings xấu.

---

## 5. Khớp Lệnh Backtest & Train/Serve Parity
* **Backtest Execution (`run_backtest`, `run_ab_comparison`)**:
  * Tại bar `t`, chỉ đọc `kalman_zscore[t - 1]` và `regime[t - 1]`.
  * Thực thi tại `open[t]` với trượt giá mặc định `0.05%` mỗi chiều (`slippage_rate = 0.0005`).
  * Scenario A giữ nguyên **chỉ Kalman**; Scenario B áp dụng Tier 1 HMM + Layer 1 Crash Guard + Bull-Regime Dynamic Exit trên cùng `eval_start_idx`.
  * `compute_metrics` chuẩn hóa Sharpe bằng `ANNUALIZATION_BARS`: `252.0` (`1d`), `252.0 * 7.0` (`1h`) và `252.0 * 26.0` (`15m`).
* **Auto-Tuning & Holdout Validation Gate (`radar.backtest.optimizer`, `data/state/symbol_params.json`)**:
  * Chỉ tìm kiếm grid tham số Tier 2 (`Q`, `zscore_window`, `entry_z`, `exit_z`; giữ cố định `R = 1e-3`) trên cửa sổ Train (`train_ratio = 0.70` trên tập OOS), đánh giá kèm `CrashGuardEvaluator` & `BullExitEvaluator`; dùng plateau smoothing (`plateau_self_weight = 0.70`) trước khi chọn `top_k_validate = 8` sang Holdout Validation.
  * Chỉ lưu profile `auto_tuned` khi vượt toàn bộ gate: `val_trades >= 2`, `val_score > 0`, `|val_max_dd| <= 25.0%`, và `val_score - baseline_val_score >= 0.10`.
  * Khi chạy batch không `--force`, giữ nguyên các profile ghim `manual`.
* **Live Scanner & Bot Parity (`src/radar/scanner/`, `src/radar/bot/`)**:
  * Gọi `filter_closed_bars()` trước khi đánh giá để loại nến đang hình thành.
  * Tái sử dụng nguyên vẹn `HMMRegimeFilter`, `KalmanSignalGenerator`, `CrashGuardEvaluator`, `BullExitEvaluator` từ `radar.quant` và `EarningsCalendarStore`, `NewsRiskMonitor`, `HoldingsStore` từ `radar.data`.
  * Mặc định **100% alert-only** (chỉ gửi Discord Embed, kèm cooldown mặc định `4.0h`, hỗ trợ `en`/`vi` và hot-reload `data/state/{watchlist,holdings,language,regime_map,symbol_params}.json`). Chế độ auto-trade tùy chọn chỉ được phép trong `src/radar/execution/` và khóa cứng tới `paper-api.alpaca.markets`.
