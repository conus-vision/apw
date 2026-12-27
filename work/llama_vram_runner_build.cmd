@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /EHsc /std:c++17 /MD /Iwork\llama-vram\include /Iwork\llama-vram\ggml\include /Iwork\llama-vram\vendor /Fo:work\llama_vram_runner.obj /Fe:work\llama-vram-build\bin\llama-vram-runner.exe work\llama_vram_runner.cpp /link /LIBPATH:work\llama-vram-build\src /LIBPATH:work\llama-vram-build\ggml\src llama.lib ggml.lib ggml-base.lib dxgi.lib psapi.lib
