@echo off
setlocal
pushd "%~dp0..\.." || exit /b 2
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src"
if "%~1"=="" (
  python -m cad2bim.p13 --open
) else if /i "%~1"=="--check" (
  python -m cad2bim.p13
) else (
  python -m cad2bim.p13 %*
)
set "rc=%errorlevel%"
if not "%rc%"=="0" if "%~1"=="" pause
popd
exit /b %rc%

