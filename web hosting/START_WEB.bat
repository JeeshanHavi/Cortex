@echo off
rem Cortex web bridge — serves the chat page on port 8000.
rem For remote access, run a tunnel in a second terminal (see server.py).
python "%~dp0server.py" %*
pause
