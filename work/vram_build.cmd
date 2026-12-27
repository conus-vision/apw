@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /O2 /LD /EHsc /Fe:work\vram_codec.dll /Fo:work\vram_codec.obj work\vram_codec.cpp /link dxgi.lib
if errorlevel 1 exit /b 1
cl /nologo /O2 /LD /EHsc /Fe:work\vram_memory.dll /Fo:work\vram_memory.obj work\vram_codec.cpp /link dxgi.lib
if errorlevel 1 exit /b 1
"C:\AI\qwen38-local\tools\cuda-13.2\bin\nvcc.exe" -cubin -arch=sm_89 --fmad=false -O3 work\vram_gpu.cu -o work\vram_gpu.cubin
exit /b %errorlevel%
