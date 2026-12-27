@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /O2 /LD /EHsc /Fe:work\vram_memory.dll /Fo:work\vram_memory.obj work\vram_codec.cpp /link dxgi.lib
exit /b %errorlevel%
