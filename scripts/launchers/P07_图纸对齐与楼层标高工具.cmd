@echo off
setlocal
pushd "%~dp0..\.." || exit /b 2
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src"
set "view=--open"
if /i "%~1"=="--check" set "view="
python -m cad2bim.p07 %view%
set "rc=%errorlevel%"
if not "%rc%"=="0" if defined view pause
popd
exit /b %rc%

