@echo off
cd /d "%~dp0"
REM KEPF 대시보드 실행 (먼저 precompute 캐시가 있어야 함)
if not exist data_processed\dashboard\summary.json (
  echo [준비] 대시보드 캐시 생성 중... 수 분 소요
  .venv\Scripts\python.exe -m kepf.app.precompute
)
.venv\Scripts\python.exe -m streamlit run kepf\app\dashboard.py
pause
