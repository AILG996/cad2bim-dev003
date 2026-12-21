@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
python run.py
if errorlevel 1 goto fail
python compare.py
if errorlevel 1 goto fail
if /I "%~1"=="--check" goto done
for %%I in ("01_*.html") do start "" "%%~fI"
:done
popd
exit /b 0
:fail
popd
if /I not "%~1"=="--check" pause
exit /b 1
