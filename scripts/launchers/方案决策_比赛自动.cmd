@echo off
setlocal
pushd "%~dp0..\.." || exit /b 2
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src"
if "%~1"=="" (
  python -m cad2bim.decisions --mode competition --open
) else (
  if /i "%~1"=="--check" (
    python -m cad2bim.decisions --mode competition
  ) else (
    python -m cad2bim.decisions --mode competition --manifest "%~f1"
  )
)
set "rc=%errorlevel%"
popd
exit /b %rc%
