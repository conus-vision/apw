@echo off
setlocal
cd /d "%~dp0.."
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
if not defined APW_BUILD set "APW_BUILD=..\research\snapshot\work\llama-vram-build"
if not defined APW_BIN set "APW_BIN=..\runtime\windows-x64\bin"
cl /nologo /O2 /EHsc /std:c++17 /MD /Iwork\llama-vram\include /Iwork\llama-vram\ggml\include /Iwork\llama-vram\vendor /Fo:"%TEMP%\apw-studio-probe.obj" /Fe:"%APW_BIN%\studio-probe.exe" studio\probe.cpp /link /LIBPATH:"%APW_BUILD%\src" /LIBPATH:"%APW_BUILD%\ggml\src" llama.lib ggml.lib ggml-base.lib dxgi.lib
