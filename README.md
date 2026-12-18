# schwab-radar

Hệ thống định lượng 2 tầng theo dõi thị trường Mỹ sử dụng dữ liệu từ **Charles Schwab API** (`schwabdev`), kết hợp **Causal HMM Regime Filter** trên `SPY` (Tier 1) và **Causal 1D Kalman Filter** (Tier 2) để:
1. Kiểm thử chiến lược qua **A/B Backtest Engine** (`backtest_engine.py`).
2. Quét thị trường theo lịch giao dịch US RTH và gửi cảnh báo qua **Discord Webhook** (`signal_scanner.py`).

> **An toàn Alert-Only:** `signal_scanner.py` chỉ đọc dữ liệu thị trường và gửi thông báo Discord. Hệ thống **không** đặt, xem trước, sửa hoặc hủy lệnh giao dịch.

---

## 1. Cấu trúc dự án

```text
schwab-radar/
├── data_loader.py        # Kết nối Alpaca / Schwab API, tải lịch sử tăng tiến & lưu cache OHLCV
├── backtest_engine.py    # Mô hình HMM + Kalman nhân quả, mô phỏng A/B backtest & vẽ biểu đồ
├── paper_trader.py       # Alpaca Paper Auto-Trading (chỉ kết nối paper-api.alpaca.markets)
├── signal_scanner.py     # Live scanner theo giờ ET (heartbeat 09:25 ET + đóng nến) -> Discord & Paper Trade
├── discord_bot.py        # Discord Gateway Bot (2-way Slash Commands: /status, /logs, /radar, /chart, ...)
├── scanner_logging.py    # Logging xoay vòng hàng ngày + structured JSONL audit telemetry theo tháng
├── analyze_logs.py       # CLI phân tích log đánh giá chiến lược, near-miss & forward return
├── deploy/               # Script cài đặt .venv + systemd tự động (install_systemd.sh)
├── tests/                # Bộ unit test (pytest)
├── data/                 # Cache OHLCV (.parquet/.csv) và alert_cooldowns.json (gitignore)
├── logs/                 # signal_scanner.log & scanner_evaluations*.jsonl (gitignore)
├── outputs/              # Biểu đồ backtest PNG (gitignore)
├── .env.example          # Mẫu cấu hình biến môi trường
├── requirements.txt      # Danh sách thư viện Python
└── pyproject.toml        # Cấu hình pytest
```

---

## 2. Yêu cầu & Cài đặt

### Môi trường Python
Dự án sử dụng **Python 3.13** và virtualenv `.venv/`.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Nếu đã có sẵn `.venv/`, có thể chạy trực tiếp bằng `.venv/bin/python` mà không cần kích hoạt shell.)*

### Cấu hình biến môi trường (`.env`)
Sao chép `.env.example` thành `.env` và điền thông tin của bạn:

```bash
cp .env.example .env
```

Nội dung `.env`:

```env
# Chọn nguồn dữ liệu: alpaca (API key tĩnh miễn phí) hoặc schwab
DATA_PROVIDER=alpaca

# Alpaca Market Data & Paper Trading
ALPACA_API_KEY=your_alpaca_api_key_here
ALPACA_API_SECRET=your_alpaca_api_secret_here
ALPACA_DATA_FEED=iex
ALPACA_PAPER_TRADE=false

# Charles Schwab Developer Portal credentials (tùy chọn nếu dùng DATA_PROVIDER=alpaca)
APP_KEY=your_schwab_app_key_here
APP_SECRET=your_schwab_app_secret_here
CALLBACK_URL=https://127.0.0.1
SCHWAB_NON_INTERACTIVE=true

# Discord Webhook for live signal & heartbeat alerts
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/your_webhook_id/your_webhook_token

# Discord Gateway Bot (tùy chọn - cài song song bởi install_systemd.sh nếu có DISCORD_BOT_TOKEN)
DISCORD_BOT_TOKEN=
DISCORD_ALLOWED_USER_IDS=
DISCORD_GUILD_ID=
DISCORD_ALLOWED_CHANNEL_IDS=
DISCORD_BOT_EPHEMERAL=auto

# Default watchlist symbols (comma-separated, fallback: SPY,QQQ,NVDA,AAPL,MSFT)
DEFAULT_WATCHLIST=SPY,QQQ,NVDA,AAPL,MSFT
```

> **Lưu ý nguồn dữ liệu & Xác thực:**
> - **Alpaca (`DATA_PROVIDER=alpaca`)**: Dùng API Key + Secret tĩnh miễn phí, không bao giờ hết hạn OAuth, tự động đọc lịch ngày lễ & half-day qua `/v2/calendar`. Nếu đổi sang Alpaca, hãy chạy lại `data_loader.py` để đồng bộ cache `data/` trước khi backtest.
> - **Schwab (`DATA_PROVIDER=schwab`)**: Refresh token có hiệu lực **7 ngày**. Nếu token hết hạn, xóa `~/.schwabdev/tokens.db` rồi chạy lại để xác thực mới. Khi chạy trên server nên dùng `--non-interactive`.

---

## 3. Hướng dẫn chạy

### Bước 1: Tải và cập nhật dữ liệu OHLCV (`data_loader.py`)
Chạy script sau để tải dữ liệu lịch sử (`1d` và `1h`) cho watchlist mặc định (`SPY`, `QQQ`, `NVDA`, `AAPL`, `MSFT`), lưu cache `.parquet` vào `data/` và kiểm tra báo giá real-time:

```bash
.venv/bin/python data_loader.py
```

* **Lưu ý kỹ thuật:** API Schwab hỗ trợ nến phút `1, 5, 10, 15, 30` (không có `60`), nên timeframe `1h` được tải ở mức `30m` và tự động resample về giờ giao dịch chính thức (RTH `America/New_York`).
* **Kiểm tra dữ liệu cache (tùy chọn):**

```bash
.venv/bin/python .agents/skills/quant-backtest-audit/scripts/validate-data-cache.py
```

---

### Bước 2: Chạy A/B Backtest (`backtest_engine.py`)
Chạy backtest trên dữ liệu đã lưu trong `data/`. Nếu không truyền `--symbol` hoặc `--symbols`, script sẽ tự động đọc `DEFAULT_WATCHLIST` từ `.env` (mặc định `SPY,QQQ,NVDA,AAPL,MSFT`) và đối chiếu regime với `SPY`:

```bash
# Chạy A/B backtest cho toàn bộ DEFAULT_WATCHLIST (mặc định khung 1d)
.venv/bin/python backtest_engine.py

# Hoặc chạy riêng một mã (ví dụ NVDA)
.venv/bin/python backtest_engine.py --symbol NVDA --timeframe 1d
```

Một số ví dụ khác:

```bash
# Chạy nhiều mã tùy chọn (cách nhau bởi dấu cách hoặc dấu phẩy) khung 1h với rolling HMM window
.venv/bin/python backtest_engine.py --symbols QQQ NVDA --timeframe 1h --window-type rolling --rolling-window 504 --exit-on-crash

# Hoặc truyền --symbols dạng dấu phẩy và xuất các biểu đồ vào thư mục riêng
.venv/bin/python backtest_engine.py --symbols QQQ,NVDA,AAPL --timeframe 1d --output outputs/custom_run/

# Chạy cho QQQ với ngưỡng Kalman tùy chỉnh và xuất file ảnh riêng
.venv/bin/python backtest_engine.py --symbol QQQ --timeframe 1d --entry-z -1.8 --exit-z 0.8 --output outputs/qqq_custom.png
```

Script sẽ in bảng so sánh hiệu suất **Scenario A (Kalman Only)**, **Scenario B (SPY HMM + Kalman)** và **Buy & Hold** cho từng mã (kèm bảng tổng hợp `WATCHLIST SUMMARY` nếu chạy nhiều mã) trên cùng tập out-of-sample, đồng thời lưu biểu đồ PNG vào `outputs/`.

#### Các tham số chính của `backtest_engine.py`

| Tham số | Mặc định | Mô tả |
| --- | --- | --- |
| `--symbol` | `None` | Mã cổ phiếu đơn lẻ cần backtest (không dùng chung với `--symbols`) |
| `--symbols` | `DEFAULT_WATCHLIST` | Danh sách nhiều mã cần backtest, tách bằng dấu cách hoặc dấu phẩy (vd: `--symbols QQQ NVDA` hoặc `--symbols QQQ,NVDA`) |
| `--regime-symbol` | `SPY` | Mã đại diện thị trường dùng cho Tier 1 HMM |
| `--timeframe` | `1d` | Khung thời gian (`1d`, `1h`) |
| `--data-dir` | `data` | Thư mục chứa cache OHLCV |
| `--format` | `parquet` | Định dạng cache (`parquet`, `csv`) |
| `--window-type` | `expanding` | Kiểu cửa sổ huấn luyện HMM (`expanding`, `rolling`) |
| `--rolling-window` | `504` | Số bar cửa sổ khi dùng `--window-type rolling` |
| `--min-train-bars` | `252` | Số bar tối thiểu trước lần fit HMM đầu tiên |
| `--retrain-interval` | `21` | Chu kỳ (số bar) refit HMM |
| `--entry-z` | `-1.5` | Ngưỡng Kalman Z-score kích hoạt mua |
| `--exit-z` | `1.0` | Ngưỡng Kalman Z-score đóng vị thế |
| `--slippage-bps` | `5.0` | Trượt giá mỗi chiều theo bps (`5.0` = `0.05%`) |
| `--exit-on-crash` | `False` | Đóng vị thế Long đang mở ở Scenario B nếu HMM vào State 2 |
| `--output` | `None` | Đường dẫn file ảnh PNG hoặc thư mục xuất ảnh khi chạy nhiều mã (mặc định lưu `outputs/backtest_<SYMBOL>_<TF>.png`) |
| `--show` | `False` | Mở cửa sổ hiển thị biểu đồ tương tác |

---

### Bước 3: Chạy Live Signal Scanner (`signal_scanner.py`)

#### 3.1. Chạy thử nghiệm an toàn (`--dry-run`)
Kiểm tra toàn bộ luồng tải nến đóng cửa, đánh giá HMM + Kalman và xem log cảnh báo mà **không** gửi Discord Webhook và **không** ghi nhận cooldown:

```bash
# Chạy 1 vòng quét ngay lập tức ở chế độ dry-run
.venv/bin/python signal_scanner.py --run-once --dry-run

# Kiểm tra Pre-Market Heartbeat (09:25 AM ET) ở chế độ dry-run
.venv/bin/python signal_scanner.py --test-heartbeat --dry-run
```

*(Khi `--dry-run` được bật, `DISCORD_WEBHOOK_URL` không bắt buộc phải cấu hình hợp lệ.)*

#### 3.2. Chạy live thực tế & Paper Auto-Trading
Gửi cảnh báo thật lên Discord (và tùy chọn đặt lệnh tự động trên **Alpaca Paper Account**):

```bash
# Kiểm tra toàn bộ điều kiện trước khi lên production (env, quyền ghi, API, Paper Account, cache)
.venv/bin/python signal_scanner.py --preflight --enable-paper-trade

# Test gửi 1 heartbeat lên Discord (kèm snapshot danh mục Paper nếu bật --enable-paper-trade)
.venv/bin/python signal_scanner.py --test-heartbeat --enable-paper-trade

# Chạy 1 chu kỳ quét ngay lập tức (Alert-Only)
.venv/bin/python signal_scanner.py --run-once --max-bar-lag 0

# Chạy daemon liên tục với Alpaca Paper Auto-Trade ($2,000/lệnh, chốt lời vị thế đang lãi khi Crash)
.venv/bin/python signal_scanner.py --provider alpaca --timeframe 1h --enable-paper-trade --order-notional 2000
```

#### 3.3. Cài đặt tự động với `systemd` (Production 24/7)
Script `deploy/install_systemd.sh` tự động tạo `.venv`, cài `requirements.txt`, chạy `--preflight` và bật `systemd` service (`schwab-radar.service`). Nếu `.env` có cấu hình `DISCORD_BOT_TOKEN`, script sẽ **tự động** cài thêm `schwab-radar-bot.service` chạy song song (có thể bỏ qua bằng `--skip-discord-bot`):

```bash
# Cài user-level service (không cần sudo) kèm Paper Auto-Trading
bash deploy/install_systemd.sh --user --timeframe 1h --provider alpaca --enable-paper-trade --order-notional 2000

# Xem trạng thái & log realtime
systemctl --user status schwab-radar schwab-radar-bot
journalctl --user -u schwab-radar -f
```

*(Để cài system-wide service cho toàn máy chủ, thay `--user` bằng `sudo bash deploy/install_systemd.sh --system ...`.)*

#### 3.4. Discord Gateway Bot (`discord_bot.py` — 2-way Slash Commands)
Chạy độc lập với vòng lặp `sleep` của scanner để trả lời lệnh từ Discord 24/7:
1. Tạo Application & Bot trên [Discord Developer Portal](https://discord.com/developers/applications) → copy token vào `DISCORD_BOT_TOKEN`.
2. Mời bot vào server qua **OAuth2 → URL Generator** (scopes: `bot`, `applications.commands`; quyền: `Send Messages`, `Embed Links`, `Attach Files`).
3. Bật Developer Mode trong Discord → copy User ID vào `DISCORD_ALLOWED_USER_IDS` (bắt buộc) và tùy chọn Server ID vào `DISCORD_GUILD_ID` để sync Slash Command tức thì.

```bash
# Kiểm tra cấu hình bot không mở kết nối
.venv/bin/python discord_bot.py --preflight

# Chạy bot thủ công
.venv/bin/python discord_bot.py --service-name schwab-radar --systemd-mode user --timeframe 1h
```

Danh sách Slash Commands hỗ trợ:
| Command | Mô tả |
| --- | --- |
| `/status` | Trạng thái `schwab-radar.service`, uptime, audit cuối và cooldown đang bật |
| `/logs` | Xem `1–100` dòng log gần nhất (`journal` hoặc `file`, lọc `all`/`error`/`signal`), tự đính kèm `.txt` nếu dài |
| `/radar` | Bảng xếp hạng Kalman Z-score của watchlist và SPY HMM Regime từ cache |
| `/chart` | Vẽ biểu đồ giá, đường Kalman Trend, Z-score và vùng nền HMM Regime (PNG) |
| `/backtest` | Chạy A/B backtest trên cache và gửi bảng metrics + ảnh PNG |
| `/portfolio` | Xem số dư, vị thế mở và lệnh chờ tài khoản Alpaca Paper (chỉ đọc) |
| `/cooldowns` | Xem hoặc xóa khóa chống spam 4h trong `data/alert_cooldowns.json` |
| `/scan-now` | Chạy thử 1 vòng `signal_scanner.py --run-once --dry-run` ngay lập tức |
| `/restart` | Restart `schwab-radar.service` (có nút xác nhận Confirm / Cancel) |

Ví dụ chạy khung `15m` cho watchlist tùy chỉnh và bật cảnh báo thoát lệnh:

```bash
.venv/bin/python signal_scanner.py --timeframe 15m --symbols SPY QQQ NVDA AAPL MSFT --alert-on-exit
```

#### Các tham số chính của `signal_scanner.py`

| Tham số | Mặc định | Mô tả |
| --- | --- | --- |
| `--provider` | `DATA_PROVIDER` (`.env`) | Nguồn dữ liệu thị trường (`alpaca`, `schwab`) |
| `--timeframe` | `1h` | Chu kỳ nến cần quét (`15m`, `1h`) |
| `--symbols` | `DEFAULT_WATCHLIST` trong `.env` (mặc định `SPY QQQ NVDA AAPL MSFT`) | Danh sách mã theo dõi |
| `--regime-symbol` | `SPY` | Mã dùng cho Tier 1 HMM |
| `--window-type` | `expanding` | Kiểu cửa sổ HMM (`expanding`, `rolling`) đồng bộ backtest |
| `--rolling-window` | `504` | Số bar cửa sổ khi dùng `--window-type rolling` |
| `--min-train-bars` | `252` | Số bar tối thiểu trước lần fit HMM đầu tiên |
| `--retrain-interval` | `21` | Chu kỳ (số bar) refit HMM |
| `--entry-z` | `-1.5` | Ngưỡng Z-score kích hoạt `BUY` |
| `--exit-z` | `1.0` | Ngưỡng Z-score kích hoạt `EXIT` (tự động với vị thế đang mở, hoặc khi bật `--alert-on-exit`) |
| `--alert-on-exit` | `False` | Gửi thêm cảnh báo Discord khi `Z-score >= --exit-z` |
| `--enable-paper-trade` | `False` | Bật auto-trade trên **Alpaca Paper Account** (`paper-api.alpaca.markets`) |
| `--order-notional` | `2000` | Số tiền cố định (`$`) mỗi lệnh BUY Paper |
| `--position-pct` | `None` | Tùy chọn sizing theo % Equity (vd `0.10`, ghi đè `--order-notional`) |
| `--max-open-positions` | `5` | Số vị thế mở tối đa đồng thời trên Paper Account |
| `--crash-exit-policy` | `profitable` | Khi SPY HMM vào State 2: `profitable` (chốt lời mã đang lãi, giữ mã lỗ), `all`, `none` |
| `--exit-on-crash` | `False` | Phím tắt tương đương `--crash-exit-policy all` |
| `--max-bar-lag` | `900` | Ngưỡng trễ tối đa (giây) trước khi chặn tín hiệu/lệnh (`STALE_DATA`); `0` để tắt |
| `--non-interactive` | `False` | Fail-fast nếu Schwab OAuth yêu cầu mở trình duyệt (khuyên dùng cho `systemd`) |
| `--preflight` | `False` | Kiểm tra cấu hình, API, Paper Account, cache rồi thoát |
| `--cooldown-hours` | `4.0` | Thời gian chống spam lặp lại cho mỗi mã & loại tín hiệu |
| `--settle-seconds` | `10` | Số giây chờ sau khi đóng nến trước khi gọi API |
| `--data-dir` | `data` | Thư mục lưu cache OHLCV và `alert_cooldowns.json` |
| `--format` | `parquet` | Định dạng cache (`parquet`, `csv`) |
| `--run-once` | `False` | Chạy 1 lần rồi thoát |
| `--test-heartbeat` | `False` | Chạy kiểm tra heartbeat rồi thoát |
| `--dry-run` | `False` | Đánh giá model và log, không gửi Discord / không đặt lệnh / không lưu cooldown |
| `--log-dir` | `logs` | Thư mục lưu `signal_scanner.log` và `scanner_evaluations*.jsonl` |
| `--log-level` | `INFO` | Mức log tối thiểu (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `--log-retention-days` | `30` | Số ngày lưu trữ file text log xoay vòng |
| `--audit-retention-months` | `12` | Số tháng lưu trữ file audit JSONL xoay vòng |
| `--no-file-log` | `False` | Chỉ in log ra console, không ghi file `.log` và `.jsonl` |

*(Cơ chế tự động: khi watchlist `<= 15` mã, từng mã đều log `INFO`; khi `> 15` mã, các mã `NO_SIGNAL` tự động hạ xuống `DEBUG` và chỉ in `INFO` cho các tín hiệu/chặn/cooldown cùng Top 3 mã `Z-score` thấp nhất.)*

---

### Bước 4: Phân tích hành vi & hiệu chỉnh chiến lược (`analyze_logs.py`)

Mỗi chu kỳ quét của `signal_scanner.py` đều ghi đầy đủ trạng thái Tier 1 HMM, Tier 2 Kalman (`kalman_zscore`, `kalman_trend`, `trend_deviation_pct`), độ trễ nến (`bar_lag_seconds`) và `decision` cho từng mã vào `logs/scanner_evaluations.jsonl`.

```bash
# Tổng hợp quyết định, độ trễ dữ liệu và danh sách near-miss (mặc định bỏ qua dry-run)
.venv/bin/python analyze_logs.py

# So sánh song song hai mã (vd. QQQI vs QNDX) và đo forward return từ cache parquet
.venv/bin/python analyze_logs.py --compare QQQI QNDX --with-outcomes

# Bao gồm cả các lần chạy --dry-run trong phạm vi ngày cụ thể
.venv/bin/python analyze_logs.py --include-dry-run --from-date 2026-12-16
```

---

## 4. Chạy kiểm thử (Unit Tests)

Luôn chạy `pytest` thông qua `.venv/bin/python -m pytest` để đảm bảo thư mục gốc dự án nằm trong `sys.path`:

```bash
.venv/bin/python -m pytest -q
```
