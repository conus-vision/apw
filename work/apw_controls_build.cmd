@echo off
setlocal
cd /d "%~dp0.."
call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist work\apw-controls-build mkdir work\apw-controls-build
set "APW_BUILD=..\research\snapshot\work\llama-vram-build"
cl /nologo /O2 /EHsc /std:c++17 /MD /Iwork\llama-vram\include /Iwork\llama-vram\ggml\include /Iwork\llama-vram\vendor /Fo:work\apw-controls-build\apw_controls_runner.obj /Fe:work\apw-controls-build\apw-controls-runner.exe work\apw_controls_runner.cpp /link /LIBPATH:"%APW_BUILD%\src" /LIBPATH:"%APW_BUILD%\ggml\src" llama.lib ggml.lib ggml-base.lib dxgi.lib psapi.lib
exit /b %errorlevel%
