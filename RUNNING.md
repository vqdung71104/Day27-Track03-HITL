# Hướng dẫn chạy bài nộp HITL PR Review Agent

Repo này đã hoàn thiện toàn bộ phần chính và các bonus trong README gốc:

- Exercise 1: confidence routing.
- Exercise 2: HITL `interrupt()` + `Command(resume=...)`.
- Exercise 3: escalation Q&A + synthesis.
- Exercise 4: durable SQLite checkpointer + structured audit trail.
- Exercise 5: Streamlit approval UI.
- Bonus: time-travel checkpoints, confidence calibration, multi-reviewer fan-out bằng `Send`, auto-edit khi reviewer chọn `edit`.

## 1. Cài đặt

```bash
uv sync
cp .env.example .env
```

Mở `.env` và điền tối thiểu:

```bash
OPENROUTER_API_KEY=sk-or-v1-...
GITHUB_TOKEN=ghp_...
REVIEWER_ID=your-github-username
```

`GITHUB_TOKEN` cần scope `public_repo` để đọc PR demo và post comment lên PR public.

## 2. Chạy an toàn không post comment thật

Khi demo hoặc test local, nên bật dry-run:

```bash
export HITL_DRY_RUN=1
```

Nếu muốn smoke test flow mà không gọi LLM thật, bật thêm fake LLM:

```bash
export HITL_FAKE_LLM=1
```

Lưu ý: vẫn cần `GITHUB_TOKEN` để fetch PR từ GitHub, trừ khi bạn mock `fetch_pr` trong test riêng.

## 3. Chạy từng exercise

```bash
uv run python exercises/exercise_1_confidence.py --pr https://github.com/VinUni-AI20k/PR-Demo/pull/1
uv run python exercises/exercise_1_confidence.py --pr https://github.com/VinUni-AI20k/PR-Demo/pull/2
```

```bash
uv run python exercises/exercise_2_hitl.py --pr https://github.com/VinUni-AI20k/PR-Demo/pull/1
```

```bash
uv run python exercises/exercise_3_escalation.py --pr https://github.com/VinUni-AI20k/PR-Demo/pull/2
```

```bash
uv run python exercises/exercise_4_audit.py --pr https://github.com/VinUni-AI20k/PR-Demo/pull/1
uv run python exercises/exercise_4_audit.py --pr https://github.com/VinUni-AI20k/PR-Demo/pull/2
```

Sau khi chạy Exercise 4, copy `thread_id` được in ra và replay audit:

```bash
uv run python -m audit.replay --thread <thread_id>
uv run python -m audit.replay --list
```

## 4. Chạy Streamlit UI

```bash
uv run streamlit run app.py
```

UI hỗ trợ:

- Nhập PR URL và chạy graph.
- Approval card cho confidence 58–72%.
- Escalation card cho confidence dưới 58%.
- Final confirmation sau khi synthesize từ escalation answers.
- Auto-edit khi chọn `Edit then post`.
- Sidebar recent sessions từ `audit_events`.
- Calibration bonus và checkpoint preview.

## 5. Bonus commands

### Confidence calibration

```bash
uv run python -m audit.calibration
uv run python -m audit.calibration --json
```

### Time-travel checkpoints

```bash
uv run python -m bonus.time_travel --thread <thread_id> --list
```

Resume/fork từ checkpoint với câu trả lời khác:

```bash
uv run python -m bonus.time_travel \
  --thread <thread_id> \
  --checkpoint <checkpoint_id> \
  --resume-json '{"choice":"reject","feedback":"Testing reject branch"}'
```

### Multi-reviewer fan-out bằng Send

```bash
uv run python -m bonus.multi_reviewer \
  --pr https://github.com/VinUni-AI20k/PR-Demo/pull/2 \
  --reviewer alice \
  --reviewer bob
```

Để post kết quả tổng hợp lên GitHub, thêm `--post`. Khi demo, nên dùng `HITL_DRY_RUN=1` để không post thật.

## 6. Reset database

```bash
rm -f hitl_audit.db
```

Database này chứa cả LangGraph checkpoints và bảng audit có schema truy vấn được (`audit_events`).

## 7. Kiểm tra nhanh trước khi nộp

```bash
python -m py_compile \
  app.py \
  common/*.py \
  audit/*.py \
  exercises/*.py \
  bonus/*.py
```
