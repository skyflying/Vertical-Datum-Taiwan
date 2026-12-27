@echo off
rem Builds dist\VerticalDatum on Windows. Needs Python 3.10 or newer (64-bit).
setlocal
cd /d "%~dp0"
python -m venv build_env || goto :error
call build_env\Scripts\activate.bat || goto :error
python -m pip install --upgrade pip || goto :error
pip install -r requirements.txt pyinstaller || goto :error
pyinstaller --noconfirm packaging\VerticalDatum.spec || goto :error
python packaging\check_build.py dist\VerticalDatum || goto :error
echo.
echo Done: dist\VerticalDatum\VerticalDatum.exe
pause
exit /b 0
:error
echo.
echo Build failed. See the message above.
pause
exit /b 1
