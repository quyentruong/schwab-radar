# schwab-radar

Hệ thống định lượng 2 tầng theo dõi thị trường Mỹ sử dụng dữ liệu từ **Alpaca** hoặc **Charles Schwab API** (`schwabdev`), kết hợp **Causal HMM Regime Filter** (Tier 1, tự động ánh xạ ETF ngành SPDR hoặc cố định `SPY`), **Causal 1D Kalman Filter** (Tier 2), **3-Layer Crash & Bad-News Shields** (`CrashGuardEvaluator`, `EarningsCalendarStore`, `NewsRiskMonitor`) và **Bull-Regime Dynamic Exit / Profit-Ride Lock** (`BullExitEvaluator`) để:
1. Kiểm thử chiến lược qua **A/B Backtest Engine** (`main.py backtest`).
2. Quét thị trường theo lịch giao dịch US RTH và gửi cảnh báo qua **Discord Webhook** (`main.py scan`).
3. Điều khiển và theo dõi hệ thống từ xa qua **Discord Gateway Bot** (`main.py bot`).

> **An toàn Alert-Only & Paper-Only:** Mặc định `main.py scan` chỉ đọc dữ liệu thị trường và gửi thông báo Discord. Chế độ giao dịch tự động (`--enable-paper-trade`) bị khóa cứng chỉ cho phép kết nối `https://paper-api.alpaca.markets`.

---

## Quick Start (`main.py`)

Toàn bộ dự án chạy qua **duy nhất 1 entrypoint ở thư mục gốc**: `main.py` (hoặc `PYTHONPATH=src .venv/bin/python -m radar`).

| Lệnh | Mục đích | Ví dụ nhanh |
| --- | --- | --- |
| `main.py data` | Tải / đồng bộ cache OHLCV & xem báo giá | `.venv/bin/python main.py data` |
| `main.py backtest` | Chạy A/B Backtest & vẽ biểu đồ PNG | `.venv/bin/python main.py backtest --symbol NVDA --timeframe 1d` |
| `main.py tune` | Auto-tune tham số Kalman từng mã (Holdout Gate) | `.venv/bin/python main.py tune --timeframe 1h --dry-run` |
| `main.py scan` | Chạy Live Signal Scanner (hỗ trợ `--dry-run`) | `.venv/bin/python main.py scan --run-once --dry-run` |
| `main.py bot` | Chạy Discord Gateway Bot (2-way Slash Commands) | `.venv/bin/python main.py bot --timeframe 1h` |
| `main.py logs` | Phân tích log đánh giá JSONL & forward return | `.venv/bin/python main.py logs --with-outcomes` |

Xem hướng dẫn chi tiết từng lệnh:
```bash
.venv/bin/python main.py --help
.venv/bin/python main.py scan --help
```

---

## 1. Cấu trúc dự án

```text
schwab-radar/
├── main.py                      # ⭐ Entrypoint DUY NHẤT ở thư mục gốc
├── src/
│   └── radar/                   # Package mã nguồn chính (kiến trúc phân tầng)
│       ├── cli.py               # Bộ định tuyến CLI thống nhất (scan, bot, backtest, tune, data, logs)
│       ├── data/                # Alpaca/Schwab API, DataPaths & auto-migration, cache OHLCV, watchlist/holdings/regime_map/symbol_params, earnings/news shields
│       ├── telemetry/           # Logging xoay vòng ẩn bí mật, JSONL audit & phân tích log
│       ├── quant/               # HMM, Kalman, CrashGuard & BullExit nhân quả dùng chung (Train/Serve Parity)
│       ├── i18n/                # Đa ngôn ngữ en/vi không phụ thuộc ngoài (locales JSON & LanguageStore)
│       ├── execution/           # Alpaca Paper Auto-Trading (chỉ paper-api.alpaca.markets)
│       ├── backtest/            # A/B backtest, Kalman auto-tuner (optimizer/tune_cli), báo cáo & biểu đồ PNG (en/vi)
│       ├── scanner/             # Live scanner theo giờ ET, cooldown 4h, hot-reload state JSON & Discord Webhook
│       └── bot/                 # Discord Gateway Bot (/status, /radar, /backtest, /watchlist, /holdings, /params, /schedule, /autodelete, ...)
├── deploy/                      # Script cài đặt .venv + systemd tự động (install_systemd.sh)
├── tests/                       # Bộ unit test (pytest)
├── data/                        # Dữ liệu cục bộ phân tầng (gitignore; tự migrate từ layout phẳng cũ khi khởi chạy)
│   ├── state/                   # 8 state JSON bền vững (watchlist, holdings, regime_map, symbol_params, language, alert_cooldowns, autodelete, autotune_schedules)
│   └── cache/                   # Cache tái tạo được: ohlcv/{1d,1h,15m}/{SYMBOL}_{tf}.{parquet|csv}, earnings_calendar.json, news_cache.json
├── logs/                        # signal_scanner.log & scanner_evaluations*.jsonl (gitignore)
├── outputs/                     # Biểu đồ backtest PNG (gitignore)
├── .env.example                 # Mẫu cấu hình biến môi trường
├── requirements.txt             # Danh sách thư viện Python
└── pyproject.toml               # Cấu hình build, console script, pytest & pyright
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

# Ngôn ngữ thông báo Discord: auto (Bot theo locale Discord; Scanner mặc định en), en hoặc vi
RADAR_LANG=auto

# Default watchlist symbols (comma-separated, fallback: SPY,QQQ,NVDA,AAPL,MSFT)
DEFAULT_WATCHLIST=SPY,QQQ,NVDA,AAPL,MSFT

# Tier 1 HMM regime mapping mode: auto (sector ETF per stock via data/state/regime_map.json) or fixed (single SPY)
REGIME_MODE=auto
```

> **Lưu ý nguồn dữ liệu & Xác thực:**
> - **Alpaca (`DATA_PROVIDER=alpaca`)**: Dùng API Key + Secret tĩnh miễn phí, không bao giờ hết hạn OAuth, tự động đọc lịch ngày lễ & half-day qua `/v2/calendar`. Nếu đổi sang Alpaca, hãy chạy lại `.venv/bin/python main.py data` để đồng bộ cache `data/` trước khi backtest.
> - **Schwab (`DATA_PROVIDER=schwab`)**: Refresh token có hiệu lực **7 ngày**. Nếu token hết hạn, xóa `~/.schwabdev/tokens.db` rồi chạy lại để xác thực mới. Khi chạy trên server nên dùng `--non-interactive`.

---

## 3. Hướng dẫn chạy chi tiết

### Bước 1: Tải và cập nhật dữ liệu OHLCV (`main.py data`)
Chạy lệnh sau để tải dữ liệu lịch sử (`1d` và `1h`) cho watchlist hiệu lực (`data/state/watchlist.json` overlay trên `DEFAULT_WATCHLIST` từ `.env`, mặc định `SPY`, `QQQ`, `NVDA`, `AAPL`, `MSFT`), lưu cache `.parquet` vào `data/cache/ohlcv/{timeframe}/` và kiểm tra báo giá real-time:

```bash
.venv/bin/python main.py data

# Xem trước / thực hiện migrate dữ liệu layout phẳng cũ sang data/state/ và data/cache/
.venv/bin/python main.py data --migrate --dry-run
.venv/bin/python main.py data --migrate

# Dọn cache OHLCV không còn thuộc watchlist / holdings / regime ETF (mặc định > 30 ngày)
.venv/bin/python main.py data --prune --prune-days 30 --dry-run
```

* **Lưu ý cấu trúc `data/`:** Mọi lệnh CLI (`data`, `backtest`, `tune`, `scan`, `bot`) tự động migrate an toàn và idempotent các file phẳng cũ trong `data/` sang `data/state/*.json`, `data/cache/*.json` và `data/cache/ohlcv/{1d,1h,15m}/` khi khởi động (trừ `--prune --dry-run` giữ nguyên read-only).
* **Lưu ý kỹ thuật:** API Schwab hỗ trợ nến phút `1, 5, 10, 15, 30` (không có `60`), nên timeframe `1h` được tải ở mức `30m` và tự động resample về giờ giao dịch chính thức (RTH `America/New_York`).
* **Kiểm tra dữ liệu cache (tùy chọn — quét đệ quy `data/cache/ohlcv/`):**

```bash
.venv/bin/python .agents/skills/quant-backtest-audit/scripts/validate-data-cache.py
```

---

### Bước 2: Chạy A/B Backtest (`main.py backtest`)
Chạy backtest trên dữ liệu đã lưu trong `data/`. Nếu không truyền `--symbol` hoặc `--symbols`, lệnh sẽ tự động đọc `DEFAULT_WATCHLIST` từ `.env` (mặc định `SPY,QQQ,NVDA,AAPL,MSFT`) và đối chiếu regime với `SPY`:

```bash
# Chạy A/B backtest cho toàn bộ DEFAULT_WATCHLIST (mặc định khung 1d)
.venv/bin/python main.py backtest

# Hoặc chạy riêng một mã (ví dụ NVDA)
.venv/bin/python main.py backtest --symbol NVDA --timeframe 1d
```

Một số ví dụ khác:

```bash
# Chạy nhiều mã tùy chọn (cách nhau bởi dấu cách hoặc dấu phẩy) khung 1h với rolling HMM window
.venv/bin/python main.py backtest --symbols QQQ NVDA --timeframe 1h --window-type rolling --rolling-window 504 --exit-on-crash

# Hoặc truyền --symbols dạng dấu phẩy và xuất các biểu đồ vào thư mục riêng
.venv/bin/python main.py backtest --symbols QQQ,NVDA,AAPL --timeframe 1d --output outputs/custom_run/

# Chạy cho QQQ với ngưỡng Kalman tùy chỉnh và xuất file ảnh riêng
.venv/bin/python main.py backtest --symbol QQQ --timeframe 1d --entry-z -1.8 --exit-z 0.8 --output outputs/qqq_custom.png
```

Script sẽ in bảng so sánh hiệu suất **Scenario A (Kalman Only)**, **Scenario B (HMM + Crash Guard + Bull Dynamic Exit + Kalman)** và **Buy & Hold** cho từng mã (kèm thống kê phân rã lý do thoát lệnh của Scenario B và bảng tổng hợp `WATCHLIST SUMMARY` nếu chạy nhiều mã) trên cùng tập out-of-sample, đồng thời lưu biểu đồ PNG vào `outputs/`.

#### Các tham số chính của `main.py backtest`

| Tham số | Mặc định | Mô tả |
| --- | --- | --- |
| `--symbol` | `None` | Mã cổ phiếu đơn lẻ cần backtest (không dùng chung với `--symbols`) |
| `--symbols` | `DEFAULT_WATCHLIST` | Danh sách nhiều mã cần backtest, tách bằng dấu cách hoặc dấu phẩy |
| `--regime-symbol` | `auto` (theo `REGIME_MODE`) | Mã đại diện thị trường dùng cho Tier 1 HMM, hoặc `auto` để tự chọn ETF ngành theo từng mã |
| `--timeframe` | `1d` | Khung thời gian (`1d`, `1h`, `15m`) |
| `--data-dir` | `data` | Thư mục chứa cache OHLCV |
| `--format` | `parquet` | Định dạng cache (`parquet`, `csv`) |
| `--window-type` | `expanding` | Kiểu cửa sổ huấn luyện HMM (`expanding`, `rolling`) |
| `--rolling-window` | `504` | Số bar cửa sổ khi dùng `--window-type rolling` |
| `--min-train-bars` | `252` | Số bar tối thiểu trước lần fit HMM đầu tiên |
| `--retrain-interval` | `21` | Chu kỳ (số bar) refit HMM |
| `--kalman-q` | profile / `1e-4` | Ghi đè phương sai nhiễu quá trình Kalman `Q` |
| `--kalman-r` | profile / `1e-3` | Ghi đè phương sai nhiễu đo lường Kalman `R` |
| `--kalman-window` | profile / `20` | Ghi đè cửa sổ rolling Z-score của Kalman |
| `--entry-z` | profile / `-1.5` | Ghi đè ngưỡng Kalman Z-score kích hoạt mua |
| `--exit-z` | profile / `1.0` | Ghi đè ngưỡng Kalman Z-score đóng vị thế |
| `--no-saved-params` | `False` | Bỏ qua profile đã lưu trong `data/state/symbol_params.json` |
| `--slippage-bps` | `5.0` | Trượt giá mỗi chiều theo bps (`5.0` = `0.05%`) |
| `--exit-on-crash` | `False` | Đóng vị thế Long đang mở ở Scenario B nếu HMM vào State 2 |
| `--no-crash-guard` | `False` | Tắt Layer 1 Crash Guard (soft `prob_crash`, shock cooldown, Z floor, ATR stop) ở Scenario B |
| `--crash-prob-threshold` | `0.40` | Ngưỡng xác suất mềm HMM `prob_crash` chặn mở Long ở Scenario B |
| `--min-entry-z` | `-3.5` | Sàn Z-score chống bắt dao rơi (chặn BUY khi `z < min_entry_z`) |
| `--stop-loss-atr` | `3.0` | Hệ số ATR trailing stop nhân quả (`0` để tắt) |
| `--shock-cooldown-bars` | `3` | Số bar chặn BUY sau khi phát hiện shock cổ phiếu hoặc thị trường |
| `--no-bull-exit` | `False` | Tắt Bull-Regime Dynamic Exit Z-score & Profit-Ride lock ở Scenario B |
| `--bull-exit-boost` | `0.75` | Mức cộng thêm vào `exit_z` khi Bull Regime được xác nhận |
| `--output` | `None` | Đường dẫn file ảnh PNG hoặc thư mục xuất ảnh |
| `--show` | `False` | Mở cửa sổ hiển thị biểu đồ tương tác |

---

### Bước 2b: Auto-Tune tham số Kalman theo từng mã (`main.py tune`)
Tối ưu nhân quả bộ tham số Tier 2 (`kalman_process_var`, `kalman_zscore_window`, `entry_zscore`, `exit_zscore`; giữ cố định `measurement_var = 1e-3`) cho từng mã qua **Train/Holdout Validation Gate** (`70%` Train / `30%` Holdout Val trên tập OOS, kết hợp plateau smoothing `0.70` lân cận để tránh overfit đỉnh nhọn). Tham số chỉ được chấp nhận (`auto_tuned`) và lưu vào `data/state/symbol_params.json` khi vượt qua đồng thời: `val_trades >= 2`, `val_score > 0`, `|val_max_dd| <= 25%`, và cải thiện ít nhất `+0.10` so với baseline mặc định trên Holdout Val.

```bash
# Xem trước kết quả auto-tune cho toàn bộ watchlist hiệu lực (không ghi file)
.venv/bin/python main.py tune --timeframe 1h --dry-run

# Chạy và lưu profile đạt chuẩn vào data/state/symbol_params.json (giữ nguyên profile 'manual')
.venv/bin/python main.py tune --timeframe 1h --objective sharpe_dd --apply

# Tune riêng 1 mã hoặc xem / xóa profile đã lưu
.venv/bin/python main.py tune --symbol NVDA --timeframe 1h --apply
.venv/bin/python main.py tune --list
.venv/bin/python main.py tune --symbol NVDA --timeframe 1h --reset
```

*(Dùng `--force` khi chạy hàng loạt nếu muốn ghi đè cả các profile đang ghim `manual`; hỗ trợ `--no-bull-exit` và `--bull-exit-boost` đồng bộ với backtest; mục tiêu `--objective` hỗ trợ `sharpe_dd` [mặc định], `sharpe`, `calmar`, `return`.)*

---

### Bước 3: Chạy Live Signal Scanner (`main.py scan`)

#### 3.1. Chạy thử nghiệm an toàn (`--dry-run`)
Kiểm tra toàn bộ luồng tải nến đóng cửa, đánh giá HMM + Kalman và xem log cảnh báo mà **không** gửi Discord Webhook và **không** ghi nhận cooldown:

```bash
# Chạy 1 vòng quét ngay lập tức ở chế độ dry-run
.venv/bin/python main.py scan --run-once --dry-run

# Kiểm tra Pre-Market Heartbeat (09:25 AM ET) ở chế độ dry-run
.venv/bin/python main.py scan --test-heartbeat --dry-run
```

#### 3.2. Chạy live thực tế & Paper Auto-Trading
Gửi cảnh báo thật lên Discord (và tùy chọn đặt lệnh tự động trên **Alpaca Paper Account**):

```bash
# Kiểm tra toàn bộ điều kiện trước khi lên production (env, quyền ghi, API, Paper Account, cache)
.venv/bin/python main.py scan --preflight --enable-paper-trade

# Test gửi 1 heartbeat lên Discord (kèm snapshot danh mục Paper nếu bật --enable-paper-trade)
.venv/bin/python main.py scan --test-heartbeat --enable-paper-trade

# Chạy 1 chu kỳ quét ngay lập tức (Alert-Only)
.venv/bin/python main.py scan --run-once --max-bar-lag 0

# Chạy daemon liên tục với Alpaca Paper Auto-Trade ($2,000/lệnh, tối đa 5 vị thế mở mặc định, chốt lời vị thế đang lãi khi Crash)
.venv/bin/python main.py scan --provider alpaca --timeframe 1h --enable-paper-trade --order-notional 2000 --max-open-positions 5

# Tùy chọn ghi đè ngôn ngữ Discord cho scanner (auto | en | vi; nếu bỏ qua sẽ đọc data/state/language.json / RADAR_LANG)
.venv/bin/python main.py scan --run-once --lang vi

# Tùy chọn cố định regime về 1 mã (bỏ qua mapping ngành tự động) hoặc tắt hot-reload symbol_params.json
.venv/bin/python main.py scan --run-once --regime-mode fixed --regime-symbol SPY --no-symbol-params

# Theo dõi thêm vị thế đang nắm giữ ngoài data/state/holdings.json và tùy chỉnh Crash/News/Bull Exit guards
.venv/bin/python main.py scan --run-once --held-symbols NVDA AAPL --bull-exit-boost 0.75 --news-lookback-hours 12
```

*(Các cờ bật/tắt khiên bảo vệ trên `main.py scan`: `--no-crash-guard`, `--no-earnings-blackout`, `--no-news-guard`, `--no-crash-exit-alerts`, `--crash-prob-threshold`, `--min-entry-z`, `--news-lookback-hours`, `--no-bull-exit`, `--bull-exit-boost`, `--held-symbols`.)*

#### 3.3. Cài đặt tự động với `systemd` (Production 24/7)
Script `deploy/install_systemd.sh` tự động tạo `.venv`, cài `requirements.txt`, chạy `main.py scan --preflight` và bật `systemd` service (`schwab-radar.service`). Nếu `.env` có cấu hình `DISCORD_BOT_TOKEN`, script sẽ **tự động** cài thêm `schwab-radar-bot.service` (`main.py bot`) chạy song song:

```bash
# Cài user-level service (không cần sudo) kèm Paper Auto-Trading (mặc định tối đa 5 vị thế/lệnh mở đồng thời)
bash deploy/install_systemd.sh --user --timeframe 1h --provider alpaca --enable-paper-trade --order-notional 2000 --max-open-positions 5

# Xem trạng thái & log realtime
systemctl --user status schwab-radar schwab-radar-bot
journalctl --user -u schwab-radar -f
```

*(Để cài system-wide service cho toàn máy chủ, thay `--user` bằng `sudo bash deploy/install_systemd.sh --system ...`.)*

#### 3.4. Discord Gateway Bot (`main.py bot` — 2-way Slash Commands)
Chạy độc lập với vòng lặp `sleep` của scanner để trả lời lệnh từ Discord 24/7:

1. **Tạo Application & lấy `DISCORD_BOT_TOKEN` (Developer Portal mới):**
   - Vào [Discord Developer Portal](https://discord.com/developers/applications) → nhấn **New Application** (góc trên bên phải), đặt tên và **Create**.
   - Chọn tab **Bot** ở thanh bên trái *(Discord mới tự tạo sẵn Bot User; nếu vẫn thấy nút **Add Bot** thì bấm xác nhận)*.
   - Tại mục **Token**, nhấn **Reset Token** (xác nhận 2FA nếu được hỏi). Discord **chỉ hiển thị token đúng 1 lần** nên hãy copy ngay vào `DISCORD_BOT_TOKEN` trong `.env` (lưu ý: từ khi Discord bỏ nút Copy token cũ, nếu lỡ đóng trang sẽ phải Reset Token lại).
   - **Privileged Gateway Intents:** Bot chỉ dùng Slash Commands (`discord.Intents.default()`), **không cần bật** `Presence Intent`, `Server Members Intent` hay `Message Content Intent`.
   - **Tab `Installation` & `Public Bot` (thay đổi mới của Discord):** Nếu dùng bot riêng tư cá nhân, tại tab **Installation** đặt **Install Link** thành `None` (hoặc chọn **Guild Install** nếu muốn), rồi tắt **Public Bot** trong tab **Bot** để người lạ không mời được bot. *(Nếu bạn giữ **Discord Provided Link** trong tab `Installation` mà tắt **Public Bot**, Discord sẽ báo lỗi `"Private application cannot have a default authorization link"` — lúc đó chỉ cần đặt Install Link về `None` và dùng **URL Generator** ở bước 2, hoặc bật tạm **Public Bot** để mời xong rồi tắt lại.)*
2. **Mời bot vào server qua `OAuth2 → URL Generator`:**
   - Ở thanh bên trái, mở **OAuth2 → URL Generator** *(không cần nhập Redirect URI hay bấm Save Changes)*.
   - Trong **Scopes**: tích `bot` và `applications.commands`.
   - Trong **Bot Permissions** (tự hiện bên dưới khi chọn `bot`): tích các quyền tối thiểu `View Channels`, `Send Messages`, `Embed Links`, `Attach Files` *(cấp thêm `Read Message History` và `Manage Messages` nếu dùng `/autodelete`; không nên cấp `Administrator`)*.
   - Copy đường dẫn tại **Generated URL** ở cuối trang, dán vào trình duyệt → chọn server đích (tài khoản cần quyền **Manage Server**) → **Continue** → **Authorize**.
3. **Bật Developer Mode & điền các ID vào `.env`:**
   - Trong Discord Desktop/Web: **User Settings** (⚙️ góc dưới trái) → **App Settings → Advanced** → bật **Developer Mode** *(trên Mobile: Avatar → ⚙️ → **Advanced → Developer Mode**)*.
   - Chuột phải vào tài khoản của bạn → **Copy User ID** → điền vào `DISCORD_ALLOWED_USER_IDS` (bắt buộc, hỗ trợ nhiều ID cách nhau bởi dấu `,`; bot mặc định **fail-closed** từ chối mọi user ngoài danh sách).
   - Chuột phải vào biểu tượng server → **Copy Server ID** → điền vào `DISCORD_GUILD_ID` *(rất khuyến nghị để sync Slash Command tức thì; nếu bỏ trống, global sync có thể mất tới ~1 giờ)*.
   - *(Tùy chọn)* Chuột phải vào kênh → **Copy Channel ID** để giới hạn kênh hợp lệ qua `DISCORD_ALLOWED_CHANNEL_IDS`, chỉnh `DISCORD_BOT_EPHEMERAL` (`auto` | `true` | `false`, mặc định `auto` sẽ trả lời riêng tư cho các lệnh vận hành như `/status`, `/logs`, `/portfolio`, `/cooldowns`, `/language`, `/watchlist add|remove|reset`, `/autodelete`, `/restart`), và đặt ngôn ngữ mặc định qua `RADAR_LANG` (`auto` | `en` | `vi`).

```bash
# Kiểm tra cấu hình bot không mở kết nối
.venv/bin/python main.py bot --preflight

# Chạy bot thủ công (có thể ghi đè --lang, --regime-mode, --regime-symbol và các mặc định HMM/Kalman)
.venv/bin/python main.py bot --service-name schwab-radar --systemd-mode user --timeframe 1h --regime-mode auto
```

Danh sách Slash Commands hỗ trợ:
| Command | Mô tả |
| --- | --- |
| `/status` | Trạng thái `schwab-radar.service`, uptime, audit cuối và cooldown đang bật |
| `/logs` | Xem `1–100` dòng log gần nhất (`journal` hoặc `file`, lọc `all`/`error`/`signal`), tự đính kèm `.txt` nếu dài |
| `/radar` | Bảng xếp hạng Kalman Z-score của watchlist kèm báo giá live batch (fallback cache), HMM Regime từng mã, trạng thái Crash/Earnings/News guard (kể cả macro `SPY` & ETF ngành) và nhãn `RIDE` cho mã đang giữ *(hỗ trợ `refresh=True` tải nến đóng mới nhất và ghi đè tham số HMM/Kalman như CLI)* |
| `/chart` | Vẽ biểu đồ giá, đường Kalman Trend, Z-score và vùng nền HMM Regime (PNG) *(hỗ trợ ghi đè tham số HMM/Kalman như CLI)* |
| `/backtest` | Chạy A/B backtest 1 mã (metrics + PNG) hoặc nhiều mã/toàn watchlist (summary embed) *(hỗ trợ ghi đè `--slippage-bps`, `--exit-on-crash`, `bull_exit`, `bull_exit_boost` & tham số HMM/Kalman)* |
| `/portfolio` | Xem số dư, vị thế mở và lệnh chờ tài khoản Alpaca Paper (chỉ đọc) |
| `/cooldowns` | Xem hoặc xóa khóa chống spam 4h trong `data/state/alert_cooldowns.json` |
| `/scan-now` | Chạy thử 1 vòng `main.py scan --run-once --dry-run` ngay lập tức *(hỗ trợ `--provider`, `--alert-on-exit`, `bull_exit`, `bull_exit_boost`, `--max-bar-lag` & tham số HMM/Kalman)* |
| `/restart` | Restart `schwab-radar.service` (có nút xác nhận Confirm / Cancel) |
| `/language` | Xem hoặc chuyển đổi ngôn ngữ Discord (`auto` \| `en` \| `vi`) lưu vào `data/state/language.json`; tự re-sync mô tả Slash Command khi đổi chế độ |
| `/watchlist list` | Xem watchlist hiệu lực, phần tùy chỉnh (`+added` / `-removed`) so với `.env` và trạng thái cache |
| `/watchlist add` | Thêm 1 hoặc nhiều mã (vd: `TSLA, AMD`); mặc định `validate=True` xác thực API & tải sẵn cache OHLCV trước khi lưu |
| `/watchlist remove` | Xóa 1 hoặc nhiều mã khỏi watchlist hiệu lực (giữ nguyên cache `.parquet` cũ) |
| `/watchlist reset` | Xóa overlay `data/state/watchlist.json` và khôi phục về `DEFAULT_WATCHLIST` trong `.env` |
| `/watchlist regime` | Xem, ghi đè thủ công (`regime_symbol`) hoặc xóa override (`auto`/`clear`/`reset`) ETF regime Tier 1 cho 1 mã trong `data/state/regime_map.json` |
| `/holdings list` | Xem danh sách cổ phiếu đang nắm giữ thủ công (`data/state/holdings.json`), giá vốn & ghi chú |
| `/holdings add` | Thêm/cập nhật mã đang giữ (tùy chọn `entry_price` khi nhập 1 mã, `note`, `validate=True` tải sẵn cache) |
| `/holdings remove` | Gỡ 1 hoặc nhiều mã khỏi `data/state/holdings.json` |
| `/holdings clear` | Xóa toàn bộ danh sách vị thế thủ công trong `data/state/holdings.json` |
| `/params view` | Xem profile tham số Kalman đang hiệu lực (theo mã hoặc toàn bộ timeframe) trong `data/state/symbol_params.json` |
| `/params tune` | Chạy auto-tune Kalman (Holdout Validation Gate) từ Discord (`objective`, `apply=True` lưu profile nếu đạt gate) |
| `/params set` | Ghim thủ công (`manual`) tham số Kalman (`entry_z`, `exit_z`, `kalman_q`, `kalman_r`, `kalman_window`) cho 1 mã |
| `/params reset` | Xóa profile đã lưu (theo mã hoặc toàn bộ timeframe) để quay về tham số mặc định |
| `/schedule set` | Đặt/cập nhật lịch auto-tune định kỳ theo timeframe (`daily`, `weekly`, `biweekly`, `monthly`, `quarterly`, `custom`; hỗ trợ `day_of_week`, `day_of_month`, `time_et`, `interval_days`, `objective`, `symbols`, `channel`, `notify`, `refresh_data`, `apply`) |
| `/schedule status` | Xem các lịch auto-tune đã cấu hình, trạng thái, lần chạy gần nhất và lịch kế tiếp (ET) |
| `/schedule pause` / `resume` | Tạm dừng hoặc bật lại lịch auto-tune của 1 timeframe |
| `/schedule off` | Tắt và xóa lịch auto-tune của 1 timeframe (hoặc `all`) |
| `/schedule run` | Chạy ngay lập tức 1 lịch auto-tune đã lưu (hỗ trợ `dry_run=True`) |
| `/autodelete set` | Bật hoặc cập nhật thời gian lưu tin nhắn cho kênh/thread (`duration`, vd: `30m`, `6h`, `24h`, `7d`, `1d12h`; tối thiểu `1m`, tối đa `365d`) |
| `/autodelete off` | Tắt và gỡ quy tắc tự động xóa của kênh/thread khỏi `data/state/autodelete.json` |
| `/autodelete status` | Xem tất cả quy tắc tự động xóa đang bật, thời hạn, lần quét cuối (ET), tổng số tin đã xóa và lỗi gần nhất |
| `/autodelete run` | Chạy quét dọn tin nhắn cũ ngay cho kênh đã cấu hình (hỗ trợ `dry_run=True` để xem trước không xóa thật) |

> **Cơ chế 3-Layer Crash & Bad-News Shields (`CrashGuardEvaluator`, `EarningsCalendarStore`, `NewsRiskMonitor`):**
> - **Layer 1 — Causal OHLCV Crash Guard (`src/radar/quant/crash_guard.py`)**: Chặn mở Long mới khi HMM `regime == 2`, xác suất mềm `prob_crash >= 0.40`, đang trong `shock_cooldown_bars` (3 bar sau cú sốc ATR `2.5x`, gap-down `>= 7%`, volume climax hoặc market shock `SPY`/ETF ngành giảm `2.5%`/1 bar hoặc `4%`/3 bar), `live_daily_change_pct <= -7%`, hoặc `zscore < -3.5` (chống bắt dao rơi). Hỗ trợ thoát khẩn cấp khi `prob_crash >= 0.60`, phát hiện shock, hoặc chạm trailing stop `3.0 * ATR`.
> - **Layer 2a — Earnings Blackout (`data/cache/earnings_calendar.json`)**: Tự tra cứu ngày báo cáo tài chính qua Yahoo Finance (cache dương 24h / âm 12h, tự bỏ qua ETF) và chặn BUY trong cửa sổ `[-2 ngày, +1 ngày]` quanh ngày earnings.
> - **Layer 2b — Live Bad-News Radar (`data/cache/news_cache.json`)**: Quét tin xấu theo từ khóa tài chính có trọng số qua Alpaca News API (fallback Yahoo Finance RSS, cache 10 phút) cho từng mã, ETF ngành và macro `SPY` để chặn BUY rủi ro và phát cảnh báo thoát khẩn cấp cho vị thế đang giữ.
>
> **Cơ chế Bull-Regime Dynamic Exit & Holdings (`src/radar/quant/bull_exit.py` & `data/state/holdings.json`):** Khi cổ phiếu đang được nắm giữ (qua `data/state/holdings.json`, cờ `--held-symbols`, hoặc vị thế Alpaca Paper) nằm trong Bull Regime xác nhận (`regime == 0`, `prob_calm >= 0.65`, `prob_crash <= 0.15`, không có shock cooldown, ETF ngành trên `SMA20`, Kalman trend đang đi lên, không dính earnings blackout và tin tức sạch), ngưỡng chốt lời tự động nới thêm `+0.75` (trần `2.5`) để gồng lãi (`HOLD_BULL_RIDE` / `RIDE` trên `/radar`). Sau khi đã vượt ngưỡng thoát cơ sở hoặc đạt lãi tối thiểu `2%`, khóa **Profit-Ride** kích hoạt để bảo vệ lợi nhuận (trailing `2.0 * ATR`, gãy xu hướng Kalman với `z <= 0`, hoặc gặp rủi ro tin tức/earnings).
>
> **Cơ chế Watchlist Overlay (`data/state/watchlist.json`):** Bot chỉ lưu phần chênh lệch `{"added": [...], "removed": [...]}` thay vì sửa trực tiếp `.env`. Watchlist hiệu lực luôn được tính là `(DEFAULT_WATCHLIST - removed) + added`, tối đa `50` mã và không cho phép rỗng. Live scanner (`schwab-radar.service`), `/radar`, `/scan-now` và `main.py data` tự động hot-reload thay đổi từ Discord ở chu kỳ tiếp theo mà **không cần restart**; nếu sửa `DEFAULT_WATCHLIST` trong `.env` rồi restart thì thay đổi mới vẫn được giữ song song với overlay. Khi truyền cờ `--symbols` tường minh trên CLI, danh sách đó sẽ được ưu tiên thay vì đọc `data/state/watchlist.json`.
>
> **Cơ chế Sector Regime Mapping (`data/state/regime_map.json` & `REGIME_MODE`):** Khi `REGIME_MODE=auto` (mặc định), `RegimeMapStore` tự ánh xạ từng cổ phiếu sang ETF ngành SPDR tương ứng (`XLK`, `XLF`, `XLI`, `XLV`, `XLY`, `XLP`, `XLE`, `XLU`, `XLRE`, `XLB`, `XLC`, hoặc `QQQ`/`SPY`) theo thứ tự ưu tiên: `overrides` (chỉnh qua `/watchlist regime`) → bảng built-in offline → tự tra cứu ngành online (Yahoo Finance search, có cache kết quả & negative TTL 6h) → fallback `SPY`. Scanner, bot (`/radar`, `/chart`, `/backtest`, `/scan-now`), `main.py backtest` và `main.py tune` đều dùng chung `RegimeMapStore` với hot-reload nguyên tử; đặt `REGIME_MODE=fixed` hoặc `--regime-mode fixed` để quay về dùng duy nhất `SPY`.
>
> **Cơ chế Per-Symbol Kalman Params (`data/state/symbol_params.json`):** `SymbolParamsStore` lưu profile theo khóa `SYMBOL:timeframe` với 3 nguồn (`auto_tuned`, `manual`, `fallback_default`). Live scanner, bot và `main.py backtest` tự động hot-reload profile đang hiệu lực (trừ khi ghi đè bằng cờ Kalman tường minh trên CLI hoặc `--no-symbol-params` / `--no-saved-params`). Khi chạy tune hàng loạt (CLI không `--force` hoặc lịch tự động toàn watchlist), profile được ghim `manual` qua `/params set` luôn được giữ nguyên không bị ghi đè.
>
> **Cơ chế Auto-Tune Scheduler (`data/state/autotune_schedules.json`):** Bot chạy tiến trình nền kiểm tra mỗi `60s` theo giờ `America/New_York` (xử lý DST đúng), khóa riêng theo từng timeframe và xếp hàng qua `heavy_semaphore` chung với các lệnh nặng khác. Nếu `refresh_data=True`, bot đồng bộ cache mới nhất trước khi tune; báo cáo kết quả gửi về kênh đã cấu hình (tuân thủ `DISCORD_ALLOWED_CHANNEL_IDS`).
>
> **Cơ chế Ngôn ngữ / Localization (`data/state/language.json` & `RADAR_LANG`):** Hỗ trợ tiếng Anh (`en`) và tiếng Việt (`vi`) không phụ thuộc thư viện ngoài (`src/radar/i18n/locales/{en,vi}.json`, tự fallback về `en` khi thiếu khóa). Chế độ `auto` (mặc định) cho phép Bot theo locale của người dùng Discord và Scanner mặc định dùng `en`. Khi đổi qua `/language`, `LanguageStore` ghi nguyên tử vào `data/state/language.json`, bot tự re-sync mô tả/choices của Slash Command qua `RadarCommandTranslator` (khi đặt cố định `en`/`vi`, mọi locale sẽ dùng ngôn ngữ đó), và live scanner tự hot-reload ở chu kỳ quét/heartbeat kế tiếp mà **không cần restart**. Cờ CLI `--lang` trên `main.py scan` hoặc `main.py bot` sẽ ghi đè `data/state/language.json` và tắt hot-reload cho tiến trình đó.
>
> **Cơ chế Auto-Delete (`data/state/autodelete.json`):** Tiến trình nền quét định kỳ mỗi `5 phút`, xóa **tất cả** tin nhắn cũ hơn ngưỡng thời gian trong kênh nhưng **luôn giữ lại tin nhắn đã ghim (`pinned`)**. Với tin nhắn `< 14 ngày` (trừ biên an toàn 5 phút), bot dùng bulk delete (tối đa `100` tin/lần); với tin nhắn `>= 14 ngày` (hoặc khi bulk delete lỗi), bot tự động fallback sang xóa lẻ có giới hạn (`50` tin/chu kỳ, giãn cách `1.1s`) để tránh rate limit của Discord. Cần cấp quyền `View Channel`, `Read Message History` và `Manage Messages` cho bot trong kênh áp dụng. Nếu `DISCORD_ALLOWED_CHANNEL_IDS` được thiết lập, `/autodelete set|off|run` chỉ cho phép tác động lên các kênh nằm trong danh sách.

---

### Bước 4: Phân tích hành vi & hiệu chỉnh chiến lược (`main.py logs`)

Mỗi chu kỳ quét đều ghi đầy đủ trạng thái Tier 1 HMM, Tier 2 Kalman (`kalman_zscore`, `kalman_trend`, `trend_deviation_pct`), trạng thái Crash/Event guards (`guard_reason`, `bad_news_headline`, `earnings_date`, `base_exit_zscore`, `bull_exit_active`, `is_owned_position`), độ trễ nến (`bar_lag_seconds`) và `decision` (bao gồm `HOLD_BULL_RIDE`, `BLOCKED_SHOCK_GUARD`, `BLOCKED_EARNINGS_BLACKOUT`, `BLOCKED_BAD_NEWS`) cho từng mã vào `logs/scanner_evaluations.jsonl`.

```bash
# Tổng hợp quyết định, độ trễ dữ liệu và danh sách near-miss (mặc định bỏ qua dry-run)
.venv/bin/python main.py logs

# So sánh song song hai mã (vd. QQQI vs QNDX) và đo forward return từ cache parquet
.venv/bin/python main.py logs --compare QQQI QNDX --with-outcomes

# Bao gồm cả các lần chạy --dry-run trong phạm vi ngày cụ thể
.venv/bin/python main.py logs --include-dry-run --from-date 2026-12-16
```

---

## 4. Chạy kiểm thử & Type Check

```bash
# Chạy toàn bộ unit tests
.venv/bin/python -m pytest -q

# Kiểm tra static types (tương thích Pylance)
.venv/bin/pyright
```
