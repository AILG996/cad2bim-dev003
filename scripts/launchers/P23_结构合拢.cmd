@echo off
setlocal
pushd "%~dp0..\.." || exit /b 2
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src"
if "%~1"=="" (
  python -m cad2bim.p23 --open
) else if /i "%~1"=="--check" (
  python -m cad2bim.p23
) else (
  python -m cad2bim.p23 %*
)
set "rc=%errorlevel%"
if not "%rc%"=="0" if "%~1"=="" pause
popd
exit /b %rc%
