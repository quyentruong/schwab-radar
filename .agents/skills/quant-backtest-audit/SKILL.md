---
name: quant-backtest-audit
description: >-
  Kiểm định dữ liệu cache OHLCV, xác minh tính nhân quả (zero look-ahead bias) và chạy đánh giá A/B backtest
  cũng như kiểm tra train/serve parity cho schwab-radar. Kích hoạt skill này khi kiểm tra dữ liệu trong data/,
  tinh chỉnh hoặc kiểm toán chiến lược HMM + Kalman, chạy backtest A/B, hoặc kiểm tra parity trước khi chạy live scanner.
---

# schwab-radar Quant Data & Backtest Audit Skill

Quy trình chuẩn để kiểm định chất lượng dữ liệu OHLCV cục bộ (`data/`), xác minh bất biến nhân quả (causality invariants), chạy so sánh A/B trên `main.py backtest` (`radar.backtest`), và kiểm tra tính đồng nhất với `main.py scan` (`radar.scanner`).

---

## Quy Trình Thực Thi (4 Bước)

### Bước 1: Đọc Chuẩn Bất Biến Định Lượng
Đọc tài liệu [references/quant-invariants.md](./references/quant-invariants.md) để nắm các quy ước về schema OHLCV, Walk-Forward HMM, Kalman Filter và Train/Serve Parity.

### Bước 2: Kiểm Định Cache Dữ Liệu OHLCV (`data/`)
Chạy script kiểm định tự động (sử dụng môi trường `.venv` có sẵn):

```bash
.venv/bin/python .agents/skills/quant-backtest-audit/scripts/validate-data-cache.py data/
```

* Có thể truyền đường dẫn từng file (ví dụ `data/cache/ohlcv/1d/SPY_1d.parquet data/cache/ohlcv/1d/NVDA_1d.parquet`) hoặc cả thư mục `data/` (script quét đệ quy).
* Bắt buộc xử lý hết mọi `ERROR` (NaN/Inf, sai thứ tự thời gian, giá `<= 0`, `high < low`, thiếu timezone UTC) trước khi tin cậy kết quả backtest.
* Xem xét mọi `WARN` (đặc biệt khi số bar `< 252` không đủ `hmm_min_train_bars` cho Walk-Forward HMM).

### Bước 3: Xác Minh Bộ Kiểm Thử Nhân Quả & Parity
Chạy các test bất biến nhân quả và scanner parity:

```bash
.venv/bin/python -m pytest -q tests/test_backtest_engine.py tests/test_signal_scanner.py tests/test_auto_tuner.py tests/test_crash_guard.py tests/test_event_guards.py
```

Đảm bảo các test `test_truncation_invariance_zero_lookahead_bias`, `test_rolling_hmm_truncation_invariance`, `test_signal_uses_t_minus_1_and_executes_at_open_t`, và `test_filter_closed_bars_drops_in_progress_bar` đều **PASS**.

### Bước 4: Chạy A/B Backtest & Dry-Run Scanner (Theo Yêu Cầu)
1. **Chạy A/B Backtest** (ví dụ trên `NVDA` hoặc `QQQ`, khung `1d` hoặc `1h`):
   ```bash
   MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python main.py backtest --symbol NVDA --timeframe 1d
   ```
   *(Biểu đồ kết quả được xuất ra `outputs/backtest_<SYMBOL>_<TIMEFRAME>.png`.)*
2. **Kiểm Tra Auto-Tune Tham Số Kalman (Dry-Run)** *(tùy chọn khi kiểm toán `data/state/symbol_params.json`)*:
   ```bash
   .venv/bin/python main.py tune --timeframe 1h --dry-run
   ```
3. **Kiểm Tra Live Scanner Ở Chế Độ An Toàn (`--dry-run`)** *(chỉ chạy khi cần kiểm tra luồng live với nguồn dữ liệu đã cấu hình — Alpaca hoặc Schwab)*:
   ```bash
   .venv/bin/python main.py scan --run-once --dry-run
   ```
4. **Báo cáo kết quả ngắn gọn**:
   * Tóm tắt trạng thái dữ liệu cache (`OK` / `WARN` / `ERROR`, số bar, khoảng thời gian).
   * Kết quả test nhân quả (`pytest`).
   * So sánh Scenario A (Kalman Only) vs. Scenario B (HMM + Kalman) vs. Buy & Hold (Total Return, Sharpe Ratio, Max Drawdown, Win Rate, Exposure, số lệnh bị HMM State 2 chặn).
