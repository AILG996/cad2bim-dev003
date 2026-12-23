@echo off
setlocal
pushd "%~dp0..\.." || exit /b 2
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src"
if "%~1"=="" (
  python -m cad2bim.p08 --open
) else if /i "%~1"=="--check" (
  python -m cad2bim.p08
) else (
  python -m cad2bim.p08 --input "%~f1" --open
)
set "rc=%errorlevel%"
if "%rc%"=="2" pause
popd
exit /b %rc%
