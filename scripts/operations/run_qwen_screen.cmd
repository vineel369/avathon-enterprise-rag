@echo off
setlocal

cd /d "%~dp0\..\.."
.\.venv\Scripts\python.exe -m scripts.indexing.build_embeddings ^
  --chunks-dir data/processed/techqa/model_screen_subsets/5b5bd090d9c486904896 ^
  --model qwen ^
  --runtime torch ^
  --device cpu ^
  --threads 4 ^
  --batch-size 1 ^
  >> results\phase4\qwen-screen-50q.log 2>> results\phase4\qwen-screen-50q-errors.log
