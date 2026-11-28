# Automated Coding Task Factory (Harbor v0.25.0)

Automated pipeline for generating, 3-state validating, and packaging reproducible feature and edge-case coding benchmarks in **Harbor v0.25.0** format, paired with a Developer Console UI.

## Included Sample Tasks (`output_click_final/`)
Five pre-generated Harbor v0.25.0 task packages (`task_001`–`task_005`) targeting `pallets/click` pinned to commit `8b19813f2bfca99f1018a587a8cf54fc959f2e5d` are included directly in this repository:
- Each folder contains `task.toml`, `instruction.md`, `environment/Dockerfile`, `solution/solve.sh`, and `tests/` (`test.sh`, `fail_to_pass.json`, `pass_to_pass.json`).
- Verified Harbor rewards across all 5 tasks: `nop` = `0.0` (5/5) and `oracle` = `1.0` (5/5).

## Setup & Running

### 1. Environment Setup
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

Copy `.env.example` to `.env` and add your `GEMINI_API_KEY`.

### 2. Launch the Developer Console UI
uvicorn web_ui:app --reload

Open `http://127.0.0.1:8000` to browse existing task bundles, inspect Harbor `nop` / `oracle` / solver results, view benchmark reports, or trigger new task generation.

### 3. Generate New Tasks (Optional)
python factory.py generate --repo ./repos/click --count 5 --output ./output_click_final

### 4. Run Harbor Validation (Optional)
harbor run -p output_click_final -a nop -k 1 -o jobs_nop --no-delete -y
harbor run -p output_click_final -a oracle -k 1 -o jobs_oracle --no-delete -y
