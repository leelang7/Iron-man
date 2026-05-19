@echo off
REM Serve the web/ folder over HTTP so ESM imports + WASM loading work
REM (file:// URLs are blocked by Chrome's module loader and MediaPipe wasm).
REM Then open http://localhost:8000 in Chrome/Edge.

cd /d "%~dp0web"
echo Serving web/ at http://localhost:8000  --  Ctrl+C to stop
"%~dp0.venv\Scripts\python.exe" -m http.server 8000
