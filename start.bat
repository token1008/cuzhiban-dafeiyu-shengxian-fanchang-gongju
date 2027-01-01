@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 粗制版大肥鱼声线翻唱工具
echo 正在启动 粗制版大肥鱼声线翻唱工具 ...
call "D:\Anaconda\Scripts\activate.bat" intel
python server.py
pause
