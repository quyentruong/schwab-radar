# Code Quality, Quant Causality & Engineering Guidelines

Khi thực hiện **planning**, **thiết kế giải pháp**, **viết code** hoặc **review thay đổi** trong dự án **schwab-radar**, luôn chủ động áp dụng các nguyên tắc sau mà không cần người dùng nhắc lại:

---

## 1. Refactor, Modularity & Type Safety
* **Type Annotations Đầy Đủ**: Mọi module Python sử dụng `from __future__ import annotations`, khai báo type hints rõ ràng cho tham số và giá trị trả về; ưu tiên `@dataclass(frozen=True)` cho cấu hình và record bất biến (`SchwabConfig`, `BacktestConfig`, `ScannerConfig`, `TradeRecord`, `SignalEvent`).
* **Phân Tầng Rõ Ràng**:
  * Giao tiếp Schwab API & lưu trữ cache OHLCV → `data_loader.py`.
  * Mô hình định lượng nhân quả (`HMMRegimeFilter`, `KalmanSignalGenerator`), mô phỏng danh mục & biểu đồ → `backtest_engine.py`.
  * Lập lịch giờ thị trường ET, cooldown, thông báo Discord & vòng lặp quét → `signal_scanner.py`.
* **Single Responsibility**: Tách hàm lớn (> 60–80 dòng) hoặc logic lồng nhiều tầng thành các helper thuần, dễ kiểm thử đơn vị bằng dữ liệu tổng hợp (synthetic DataFrame) mà không cần mạng thật.

---

## 2. Quant Causality, Numerical Stability & Performance
* **Zero Look-Ahead Bias (Bất Biến Số 1)**:
  * Tuyệt đối **không** fit scaler, HMM (`predict_proba` toàn chuỗi), smoothing hai chiều (Viterbi/RTS smoother trên toàn chuỗi), hoặc tính rolling stats có `center=True` trên dữ liệu tương lai.
  * Mọi biến đổi mới trong `backtest_engine.py` phải thỏa mãn kiểm định **truncation invariance**: kết quả tại bar `t` khi chạy trên `df[:t+1]` phải khớp với kết quả tại bar `t` khi chạy trên `df[:T]` (`T > t`).
  * Trong live scanner, luôn gọi `filter_closed_bars()` trước khi đưa chuỗi giá vào model.
* **Ổn Định Số Học**:
  * Luôn chặn chia cho `0`, `std <= 1e-12`, giá `<= 0` trước khi lấy `log`, `NaN`/`Inf`, và regularize ma trận hiệp phương sai (`cov + I * 1e-9`) khi tính mật độ Gaussian.
  * Dùng `_logsumexp_1d` khi cập nhật xác suất ẩn (`alpha`) để tránh underflow.
* **Hiệu Năng & Cache**:
  * Dùng incremental update (`merge_ohlcv`) thay vì tải lại toàn bộ lịch sử 5 năm / 6 tháng ở mỗi chu kỳ quét.
  * Ghi file cache/state nguyên tử qua file tạm `.tmp.<pid>` + `os.replace(...)` để không làm hỏng dữ liệu khi ngắt ngang tiến trình.

---

## 3. Duplicate Logic (DRY & Consistency)
* **Train / Serve Parity**: `signal_scanner.py` **bắt buộc** dùng lại `HMMRegimeFilter`, `KalmanSignalGenerator` từ `backtest_engine.py` và `MarketDataStore`, `SchwabDataLoader` từ `data_loader.py`. Tuyệt đối không sao chép hoặc viết lại công thức HMM/Kalman riêng trong scanner.
* **Dùng Chung Constants & Helpers**: Tái sử dụng `OHLCV_COLUMNS`, `SUPPORTED_TIMEFRAMES`, `TIMEZONE_ET`, `_normalize_ohlcv_df`, `REGIME_LABELS` thay vì tự định nghĩa lại ở nơi khác.

---

## 4. Edge Cases, Defense in Depth & Error Handling
* **Phân Loại Exception Chuẩn (`data_loader.py`)**:
  * `ConfigurationError`: thiếu/sai biến môi trường hoặc dependency (`pyarrow`).
  * `AuthenticationError`: HTTP `401`/`403` từ Schwab — **fail-fast, tuyệt đối không retry** để tránh bị khóa token/app.
  * `NetworkConnectionError`: lỗi kết nối/timeout sau khi đã thử retry backoff.
  * `APIResponseError`: HTTP `429` (sau khi retry `Retry-After`) hoặc lỗi `4xx`/`5xx`/payload thiếu trường bắt buộc.
* **Phòng Thủ Dữ Liệu Biên**:
  * Kiểm tra DataFrame `None`/rỗng, số bar ít hơn `hmm_min_train_bars` (`252`), timestamp không khớp giữa `SPY` và mã mục tiêu (`load_aligned_data`), hoặc thiếu múi giờ (luôn chuẩn hóa về UTC để lưu/tính toán và chuyển `America/New_York` khi xử lý phiên giao dịch RTH).
  * Trong `DiscordNotifier` và `AlertCooldownManager`: tôn trọng cờ `--dry-run` (không gửi webhook và **không** ghi nhận cooldown khi dry-run), retry khi Discord trả `429`.

---

## 5. Resource Cleanup, Security & Operational Safety
* **100% Alert-Only Guarantee**: Không thêm bất kỳ lệnh nào tạo/sửa/hủy order giao dịch vào `signal_scanner.py` hay `data_loader.py`.
* **Bảo Mật Bí Mật**: Không bao giờ log giá trị `APP_KEY`, `APP_SECRET`, `DISCORD_WEBHOOK_URL` đầy đủ, không commit `.env`, `tokens.json`, `data/`, hoặc `outputs/`.
* **Giải Phóng Tài Nguyên**:
  * Luôn đóng figure Matplotlib (`plt.close(fig)`) sau khi lưu ảnh PNG để tránh rò rỉ RAM khi chạy nhiều backtest liên tiếp.
  * Bảo đảm vòng lặp `run_forever` hỗ trợ graceful shutdown (`SIGINT`/`SIGTERM`) và dọn dẹp file tạm trong `finally`.
