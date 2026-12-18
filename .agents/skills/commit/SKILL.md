---
name: commit
description: >-
  Tự động stage toàn bộ thay đổi (unstaged và untracked), chạy kiểm tra cú pháp & pytest khi có thay đổi Python,
  phân tích git diff và tạo commit message tiếng Anh chuẩn Conventional Commits để thực hiện git commit.
  Kích hoạt skill này khi người dùng yêu cầu commit, tạo commit, stage và commit,
  hoặc viết commit message dựa trên những thay đổi hiện tại.
---

# schwab-radar Auto Stage & Commit Skill

Quy trình chuẩn để tự động stage toàn bộ thay đổi trong workspace, kiểm tra an toàn bí mật & quality gate, phân tích diff và tạo `git commit` cho dự án **schwab-radar**.

---

## Quy Trình Thực Thi (4 Bước)

### Bước 1: Kiểm Tra An Toàn & Stage Toàn Bộ Thay Đổi

Chạy script chuẩn bị ngữ cảnh commit:

```bash
bash .agents/skills/commit/scripts/prepare-commit-context.sh
```

Xử lý theo trạng thái `STATUS` trả về:
* **`STATUS=not_a_git_repo`** (exit `1`): Báo thư mục hiện tại không phải Git repository và **dừng lại**.
* **`STATUS=clean`**: Báo cho người dùng working tree hiện đang sạch (không có thay đổi nào để commit) và **dừng lại**.
* **`STATUS=sensitive_detected`**: Liệt kê các file trong mục `--- SENSITIVE FILES ---`, **dừng lại chưa stage/commit** và hỏi ý kiến người dùng (bỏ qua, thêm vào `.gitignore`, hay xác nhận xử lý thủ công).
* **`STATUS=staged`**: Toàn bộ thay đổi (modified, deleted, untracked) đã được stage bằng `git add -A`. Tiếp tục sang Bước 2.

---

### Bước 2: Chạy Quality Gate (Khi Có Thay Đổi Mã Nguồn Python)

Nếu output Bước 1 có `NEEDS_TEST=1` (có thay đổi trong `*.py`, `tests/`, `requirements.txt`, hoặc cấu hình test):

1. Kiểm tra cú pháp trên tất cả file `.py` đã stage và chạy toàn bộ bộ test:
   ```bash
   .venv/bin/python -m py_compile <staged_py_files> && .venv/bin/python -m pytest -q
   ```
2. Kiểm tra Pylance/Pyright (ưu tiên `.venv/bin/pyright`, `pyright --pythonpath .venv/bin/python`, `.venv/bin/basedpyright`, hoặc `basedpyright` nếu đã cài): phải đạt `0 errors` trên cả module chính và `tests/`. Nếu chưa cài `pyright`/`basedpyright`, rà soát thủ công diff `.py` theo quy tắc Pylance trong `.agents/rules/code-quality.md`.
3. Nếu `ruff` hoặc `mypy` đã được cài trong `.venv/bin/`, chạy bổ sung (không bắt buộc nếu chưa cài).
* Nếu kiểm tra cú pháp, `pyright`/`basedpyright`, hoặc `pytest` **thất bại**: **DỪNG LẠI**, không thực hiện `git commit` và báo chi tiết lỗi cho người dùng khắc phục.
* Nếu `NEEDS_TEST=0` hoặc mọi kiểm tra đều pass: tiếp tục sang Bước 3.

---

### Bước 3: Phân Tích Staged Diff & Tạo Commit Message

1. Đọc chi tiết diff đã stage (loại trừ file dữ liệu/ảnh nhị phân lớn nếu có):
   ```bash
   git diff --staged -- . ':(exclude)*.parquet' ':(exclude)*.csv' ':(exclude)*.png' ':(exclude)*.jpg' ':(exclude)*.pdf'
   ```
   *(Nếu là initial commit hoặc phần lớn là file mới, đọc bổ sung các file trọng tâm bằng `read_file`.)*
2. Đối chiếu `--- RECENT COMMITS ---` để giữ đồng bộ văn phong và scope của dự án.
3. Tạo commit message **bằng tiếng Anh** theo chuẩn **Conventional Commits**:
   * **Subject line**: `<type>(<optional-scope>): <imperative summary>`
     * `type` hợp lệ: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `style`, `perf`, `build`, `ci`.
     * `scope` gợi ý theo kiến trúc **schwab-radar**: `data`, `backtest`, `hmm`, `kalman`, `scanner`, `discord`, `tests`, `skills`, `docs`, `config`.
     * Viết ở dạng mệnh lệnh hiện tại (*add*, *fix*, *update*, *refactor*, *implement*), chữ thường sau `:`, không dấu chấm cuối câu, khuyến nghị `<= 72` ký tự.
   * **Body** (tùy chọn — dùng khi thay đổi chạm nhiều module hoặc cần làm rõ lý do):
     * Liệt kê ngắn gọn 2–5 gạch đầu dòng (`- ...`) mô tả những thay đổi cốt lõi có trong diff.
   * **Tuyệt đối không** bịa đặt thay đổi không tồn tại trong `git diff --staged`.

---

### Bước 4: Thực Hiện Commit & Xác Minh Kết Quả

1. Chạy `git commit` trực tiếp (không hỏi xác nhận lại message). Ưu tiên single-quoted heredoc `<<'EOF'` để tránh shell expand ký tự `` ` `` hoặc `$`:
   ```bash
   git commit -F - <<'EOF'
   <subject>

   <optional-body>
   EOF
   ```
   *(Hoặc `git commit -m "<subject>"` khi subject chỉ gồm một dòng không chứa `` ` `` hay `$`.)*
   * **Nguyên tắc an toàn**: Tuyệt đối **không** dùng `--no-verify`, **không** `--amend` (trừ khi người dùng yêu cầu rõ), và **không** tự động `git push`.
2. Xác minh lại trạng thái sau commit:
   ```bash
   git log -1 --stat && git status --short
   ```
3. Báo cáo ngắn gọn cho người dùng: commit hash, branch, commit message đã tạo, kết quả `pytest` (nếu có chạy), và danh sách file đã commit.
