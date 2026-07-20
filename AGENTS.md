# AGENTS.md

## Cursor Cloud specific instructions

### What this project is
A single Python project implementing an LLM knowledge-distillation pipeline: it distills chain-of-thought math reasoning from a large teacher model into the small `Qwen/Qwen2.5-0.5B-Instruct` student model. The `data/` directory is already pre-populated with all generated/cleaned datasets, so the core training path runs without regenerating data.

### Python environment
- Dependencies live in a virtualenv at `.venv/` (gitignored). Run everything with `.venv/bin/python ...` (or `source .venv/bin/activate`). The update script creates/refreshes this venv.
- There is no dependency manifest in the repo; versions are inferred from imports and are pinned by the update script.
- No GPU is available; everything runs CPU-only (CPU-only `torch` is installed).

### Version-pinning gotcha (important)
The scripts mix APIs from different library eras, so the working set is a deliberate, slightly conflicting combination:
- `transformers==4.57.1` — needed for the `dtype=` kwarg to `AutoModelForCausalLM.from_pretrained` (older transformers only accept `torch_dtype`).
- `trl==0.12.2` — needed because `distill.py` imports `DataCollatorForCompletionOnlyLM` (removed in trl ≥0.20) AND passes a batched `formatting_func` that returns a list (per-example formatting in trl ≥0.13 breaks with `'list' object has no attribute 'endswith'`).
- `tokenizers==0.22.1` — required by transformers 4.57.1.

`trl==0.12.2` pins `transformers<4.47`, so a normal resolver downgrades transformers. The update script installs trl first, then force-installs `transformers`/`tokenizers` with `--no-deps`. Do not "fix" the resulting pip dependency-conflict warning by downgrading transformers — that breaks the `dtype=` kwarg.

### Running / testing
- Lint: no linter is configured. Use `.venv/bin/python -m py_compile *.py` and `.venv/bin/python -m pyflakes *.py`.
- Core end-to-end run (black-box distillation): `.venv/bin/python distill.py`. Downloads the 0.5B student from HuggingFace (needs network) and does LoRA SFT for 1 epoch (~13 min on CPU), writing the adapter to `./qwen2.5_0.5b_instruct_distilled_checkpoint/` (gitignored).
- Inference check: `.venv/bin/python distill_mode_test.py`. This requires the checkpoint produced by `distill.py` to exist first; it prints the base-model answer vs. the distilled-model answer (the distilled model produces the learned `[思考过程]`/`[最终答案]` format).

### Not part of the core runnable path here
- `distill_white.py` (white-box KL distillation) downloads the ~8GB `Qwen3-4B-Instruct-2507` teacher, and its teacher/student vocab sizes differ so it intentionally `sys.exit(1)`s the vocab-match check. It also uses the removed `Trainer(tokenizer=...)` arg. Treat it as not runnable end-to-end in this CPU setup.
- Pipeline data-generation stages (`get_data_from_qwen.py`, `get_big_model_thinks_and_answer.py`, `clear_distillation_data.py`) require external services (Alibaba DashScope API key in `model_api_config.py`, and a local Ollama server on port 11434). They are unnecessary because `data/` is already populated.
