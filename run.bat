@echo off
REM Launch Air Control using the `mediapipe` conda env's Python.
REM   run.bat              -> use camera 0 (usually built-in)
REM   run.bat --cam 1      -> use camera 1 (usually external USB webcam)
REM   run.bat --list-cams  -> probe which indexes work
"C:\Users\user\anaconda3\envs\mediapipe\python.exe" "%~dp0air_control.py" %*
