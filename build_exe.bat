@echo off
setlocal
cd /d %~dp0

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

pyinstaller --noconfirm --clean --windowed --onedir --name TossScriptRecorder ^
	--add-data ".venv\Lib\site-packages\PySide6\plugins\platforms;PySide6\plugins\platforms" ^
	--add-data ".venv\Lib\site-packages\PySide6\plugins\styles;PySide6\plugins\styles" ^
	app.py

if not exist "dist\TossScriptRecorder\_internal\PySide6\plugins\platforms" mkdir "dist\TossScriptRecorder\_internal\PySide6\plugins\platforms"
xcopy /Y /I ".venv\Lib\site-packages\PySide6\plugins\platforms\*.dll" "dist\TossScriptRecorder\_internal\PySide6\plugins\platforms\" >nul

echo.
echo Build completed.
echo Run: dist\TossScriptRecorder\TossScriptRecorder.exe
pause
