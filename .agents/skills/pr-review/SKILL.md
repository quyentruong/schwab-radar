---
name: pr-review
description: >-
  Thực hiện PR Review và kiểm tra chất lượng code (Code Quality & Quant Audit) toàn diện cho dự án schwab-radar.
  Kích hoạt skill này khi người dùng yêu cầu review PR, review code, kiểm tra chất lượng code,
  audit thay đổi trước khi commit/merge, hoặc kiểm tra look-ahead bias, safety alert-only và cơ hội refactor.
---

# schwab-radar PR Review & Quant Code Quality Skill

Quy trình chuẩn để thực hiện **Pull Request Review & Code Quality Audit** cho dự án **schwab-radar** (`src/radar/`, `main.py`, `tests/`, `.agents/`).

> [!IMPORTANT]
> **Nguyên tắc vàng khi Review:**
> 1. **Read-Only Audit First**: Tuyệt đối **KHÔNG** tự ý sửa file mã nguồn trong quá trình review. Chỉ thu thập diff, chạy kiểm tra tự động, phân tích code và xuất báo cáo PR Review, sau đó hỏi ý kiến người dùng trước khi áp dụng bản vá.
> 2. **Đọc đủ ngữ cảnh (Context-Aware)**: Không chỉ đọc các dòng trong `git diff` hunk. Luôn đọc toàn bộ hàm/class chứa đoạn thay đổi để kiểm tra tính nhân quả (zero look-ahead bias), train/serve parity, xử lý exception chuẩn, và tính năng alert-only.

---

## Quy Trình Thực Thi (4 Bước)

### Bước 1: Thu thập phạm vi thay đổi (Scope Detection)

Chạy script thu thập ngữ cảnh để tự động xác định chế độ diff (`uncommitted`, `branch_diff`, `last_commit`, `custom_target`, `empty_git_repo`, hoặc `non_git_workspace`) và các phân hệ bị ảnh hưởng:

```bash
bash .agents/skills/pr-review/scripts/collect-pr-context.sh [optional_git_ref_or_path]
```

* Nếu người dùng không chỉ định phạm vi: chạy script không tham số.
* Nếu người dùng chỉ định commit, branch, hoặc đường dẫn cụ thể: truyền tham số đó vào script (ví dụ: `bash .agents/skills/pr-review/scripts/collect-pr-context.sh HEAD~1..HEAD` hoặc `bash .agents/skills/pr-review/scripts/collect-pr-context.sh src/radar/backtest/engine.py`).

---

### Bước 2: Chạy Automated Quality Gates theo phân hệ bị ảnh hưởng

Dựa vào trường `AFFECTED_COMPONENTS` và `CHANGED_PY_FILES` từ Bước 1, chạy các cổng kiểm tra khả dụng (kết hợp bằng `;` để ghi nhận đầy đủ kết quả). Nếu công cụ nào chưa cài trong môi trường (ví dụ `pyright`, `basedpyright`, `ruff`, hoặc `mypy`), ghi nhận trạng thái `⏭️ SKIPPED` kèm lý do và **bắt buộc thực hiện rà soát Pylance thủ công ở Bước 3**:

1. **Syntax Check (`py_compile`)** (khi có file `.py` thay đổi):
   Chạy trên toàn bộ file `.py` liệt kê trong `CHANGED_PY_FILES` (bao gồm `src/radar/**`, `main.py`, `tests/*.py`, hoặc script `.py` trong `.agents/`):
   ```bash
   .venv/bin/python -m py_compile <changed_py_files>
   ```
2. **Pylance / Pyright Typecheck (Ưu tiên cao nhất cho Zero Pylance Errors)**:
   Kiểm tra theo thứ tự ưu tiên công cụ dùng chung engine Pyright với Pylance:
   * Nếu `.venv/bin/pyright` tồn tại: `.venv/bin/pyright <changed_py_files>` (hoặc toàn repo nếu sửa public interface/shared types).
   * Hoặc nếu `pyright` có trong `PATH`: `pyright --pythonpath .venv/bin/python <changed_py_files>`.
   * Hoặc nếu `basedpyright` tồn tại (`.venv/bin/basedpyright` hoặc trong `PATH`): `basedpyright --pythonpath .venv/bin/python <changed_py_files>`.
   *(Mục tiêu bắt buộc là `0 errors`; bất kỳ lỗi Pyright/Pylance nào trong code chính hoặc `tests/` đều là finding cần sửa.)*
3. **Unit Tests (`pytest`)** (chỉ chạy các file test liên quan trong `RELATED_TEST_FILES` khi khác `none`; `RELATED_TEST_FILES` sẽ là `tests/` nếu có thay đổi cấu hình pytest/dependency dùng chung như `pyproject.toml`, `pytest.ini`, `requirements.txt`, `tests/conftest.py`; nếu `none`, đánh dấu `⏭️ SKIPPED`):
   ```bash
   .venv/bin/python -m pytest -q <RELATED_TEST_FILES>
   ```
4. **Linter / Typechecker bổ sung (Tùy chọn nếu có trong `.venv/bin/`)**:
   * Nếu `.venv/bin/ruff` tồn tại: `.venv/bin/ruff check .`
   * Nếu `.venv/bin/mypy` tồn tại: `.venv/bin/mypy <changed_py_files>`
5. **Data Cache Validation** (nếu kiểm định dữ liệu `data/` hoặc đổi schema OHLCV):
   ```bash
   .venv/bin/python .agents/skills/quant-backtest-audit/scripts/validate-data-cache.py data/
   ```

---

### Bước 3: Phân tích chuyên sâu theo Checklist (Deep Code Review & Pylance Audit)

1. Đọc tài liệu tiêu chí chi tiết tại [references/review-checklist.md](./references/review-checklist.md).
2. Xem chi tiết `git diff` của các file thay đổi và dùng `read_file` đọc ngữ cảnh xung quanh các hàm/class bị sửa (bao gồm cả file untracked mới tạo).
3. Đối chiếu từng thay đổi với **5 trụ cột Code Quality** (`.agents/rules/code-quality.md`) và **Checklist đặc thù từng phân hệ** trong `references/review-checklist.md`.
4. **Kiểm tra Pylance Diagnostic Audit (bắt buộc cho mọi file `.py` thay đổi, đặc biệt khi `pyright`/`basedpyright` chưa được cài)**:
   * Kiểm tra từng hàm/test mới hoặc bị sửa: narrowing `Optional` (`T | None`), không có `reportPossiblyUnboundVariable` / `reportRedeclaration`, an toàn kiểu Pandas (`df.iloc[i]["col"]` + ép kiểu thay vì `df.loc[i, col]` thô) & NumPy scalar (`float(...)`/`int(...)`), collection variance (`[*a, *b]` thay vì `list_a + list_b`), sạch `unused import`/biến unpack (`_`), guard optional module (`if fcntl is not None:`), và signature mock trong `tests/`.
   * Mọi lỗi có thể làm Pylance báo đỏ trong IDE đều phải được gắn cờ 🔴 Critical hoặc 🟡 Warning kèm bản vá sạch.

---

### Bước 4: Xuất Báo Cáo PR Review Ra File Artifact (`pr_review.md`)

1. **Ghi báo cáo ra file Artifact thay vì dán toàn bộ vào chat**:
   * Luôn xuất toàn bộ báo cáo PR Review theo mẫu chuẩn bên dưới vào `<appDataDir>/brain/<conversation-id>/pr_review.md` bằng `write_file` (hoặc `edit_file` khi cập nhật lại theo góp ý).
   * **Bắt buộc truyền đầy đủ `ArtifactMetadata`**:
     * `UserFacing: true`
     * `RequestFeedback: true`
     * `Summary`: Tóm tắt ngắn gọn phạm vi review, phán quyết (`APPROVE` / `APPROVE WITH SUGGESTIONS` / `REQUEST CHANGES`) và số lượng findings theo mức độ.
2. **Xử lý khi đang ở Plan Mode (`write_file` bị chặn)**:
   * Nếu đang ở pha `Planning` và `write_file` bị từ chối, hãy gọi `exit_plan_mode` với bản hand-off chứa đầy đủ nội dung báo cáo và chỉ thị pha `Execution` **chỉ làm đúng việc**: ghi `<appDataDir>/brain/<conversation-id>/pr_review.md` kèm `ArtifactMetadata`, gửi tóm tắt ngắn gọn + Verdict trong chat rồi **DỪNG LẠI**.
3. **Tóm tắt ngắn gọn trong khung chat & chờ xác nhận**:
   * Không lặp lại toàn bộ nội dung báo cáo trong chat. Chỉ gửi link tới file artifact, nêu Verdict và tóm tắt nhanh các điểm cần quyết định.
   * **Dừng lại** chờ người dùng thêm comment hoặc nhấn **Proceed** trước khi áp dụng sửa đổi.
4. **Cấu trúc chuẩn của `pr_review.md`** (sử dụng link file có số dòng `[file.py](file:///abs/path/file.py#L10-L25)`):

```markdown
## 📋 Báo Cáo PR Review & Quant Audit (schwab-radar)

### 1. Tổng quan phạm vi & Quality Gates
* **Chế độ quét**: `<uncommitted | branch_diff | last_commit | custom_target | empty_git_repo | non_git_workspace>`
* **Phân hệ ảnh hưởng**: `<data_loader / backtest / scanner / discord_bot / paper_trader / i18n / logging / tests / infra>`
* **Số file thay đổi**: `<N>` file

| Kiểm tra (Quality Gate) | Trạng thái | Chi tiết |
| :--- | :--- | :--- |
| Syntax (`py_compile`) | ✅ PASS / ❌ FAIL / ⏭️ SKIPPED | ... |
| Pylance / Pyright (`pyright` / `basedpyright`) | ✅ PASS / ❌ FAIL / ⏭️ SKIPPED | ... |
| Unit Tests (`pytest`) | ✅ PASS / ❌ FAIL / ⏭️ SKIPPED | ... |
| Lint / Extra Typecheck (`ruff`/`mypy`) | ✅ PASS / ❌ FAIL / ⏭️ SKIPPED | ... |
| Data Cache Audit | ✅ PASS / ❌ FAIL / ⏭️ SKIPPED | ... |

---

### 2. Chi tiết đánh giá (Findings)

#### 🔴 Critical / Blocker (Bắt buộc sửa trước khi commit/merge)
* **[Tên vấn đề]** tại [file.py](file:///abs/path/file.py#L10-L20)
  * **Nguyên nhân / Rủi ro**: Giải thích rõ rủi ro look-ahead bias, mất tính alert-only (ngoài `src/radar/execution/`), lộ secret, HTTP 401 retry lặp, sai lệch i18n parity, hoặc sai lệch train/serve parity.
  * **Đề xuất sửa**:
    ```python
    # Code gợi ý sửa
    ```

#### 🟡 Warning / Code Quality (Nên sửa để đảm bảo chuẩn dự án)
* **[Tên vấn đề]** tại [file.py](file:///abs/path/file.py#L45-L60)
  * **Phân tích**: Lặp logic (DRY), thiếu ổn định số học (`std == 0`, `log(<=0)`), thiếu xử lý biên (`< min_train_bars`, DataFrame rỗng), hoặc không đóng resource (`plt.close`).
  * **Đề xuất sửa**: ...

#### 🔵 Suggestion / Refactor (Gợi ý cải thiện độ sạch & khả năng bảo trì)
* **[Tên gợi ý]** tại [file.py](file:///abs/path/file.py#L12-L30): Tách helper, tăng type safety, hoặc bổ sung test case `pytest`.

#### 🟢 Điểm sáng (Good Practices)
* Ghi nhận ngắn gọn những điểm code viết tốt, giữ vững tính nhân quả và cấu trúc sạch.

---

### 3. Phán quyết (Verdict)
* **Kết luận**: `✅ APPROVE` | `⚠️ APPROVE WITH SUGGESTIONS` | `❌ REQUEST CHANGES`
* **Tóm tắt hành động tiếp theo**: Hỏi người dùng xem họ có muốn agent tự động áp dụng các đề xuất sửa đổi ở mục 🔴 / 🟡 / 🔵 hay không.
```

---

### Bước 5: Quy Trình Áp Dụng Bản Vá Sau Review (Post-Review Fix Gate)

Khi người dùng đồng ý hoặc yêu cầu sửa các điểm từ PR Review (`pr review fix`):

1. **Áp dụng bản vá sạch kiểu (Type-Safe Fix)**: Đọc ngữ cảnh đầy đủ trước khi sửa, tuân thủ toàn bộ quy tắc Pylance trong `.agents/rules/code-quality.md` (không tạo thêm biến unbound, redeclaration, hay `Optional` chưa narrow).
2. **Xác minh bắt buộc sau lần sửa cuối cùng**:
   * Chạy `.venv/bin/python -m py_compile` trên **tất cả** file `.py` vừa sửa (bao gồm cả `tests/*.py`).
   * Chạy `pyright` / `basedpyright` (nếu có trong `.venv/bin/` hoặc `PATH`) trên các file đã sửa (và/hoặc toàn dự án) cho tới khi `0 errors`. Nếu không có binary `pyright`/`basedpyright`, rà soát thủ công từng file `.py` đã chạm theo checklist Pylance và nêu rõ trong báo cáo.
   * Chạy `.venv/bin/python -m pytest -q <related_test_files>` chỉ cho các file test liên quan tới những file `.py` vừa sửa (theo ánh xạ trong `.agents/rules/code-quality.md`), và xác nhận toàn bộ các test liên quan đều pass.
