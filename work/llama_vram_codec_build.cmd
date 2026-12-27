@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /LD /O2 /EHsc /Fe:work\llama_vram_codec.dll /Fo:work\llama_vram_codec.obj work\llama_vram_codec.cpp
