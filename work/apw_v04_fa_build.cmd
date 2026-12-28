@echo off
setlocal
cd /d "%~dp0.."
call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
set "PATH=%CUDA_PATH%\bin;%PATH%"
cmake -S work\llama-vram -B work\apw-v04-fa-build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_CUDA=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=89-real ^
  "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%\bin\nvcc.exe" ^
  -DGGML_CUDA_FA=ON ^
  -DGGML_CUDA_FA_ALL_QUANTS=ON ^
  -DGGML_CUDA_NCCL=OFF ^
  -DGGML_CCACHE=OFF ^
  -DLLAMA_BUILD_APP=OFF ^
  -DLLAMA_BUILD_UI=OFF ^
  -DLLAMA_BUILD_MTMD=OFF ^
  -DLLAMA_BUILD_TESTS=OFF ^
  -DLLAMA_BUILD_EXAMPLES=OFF ^
  -DLLAMA_BUILD_SERVER=OFF ^
  -DLLAMA_BUILD_TOOLS=OFF ^
  -DLLAMA_CURL=OFF
if errorlevel 1 exit /b 1
cmake --build work\apw-v04-fa-build --target llama ggml-cuda --parallel 8
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /std:c++17 /MD ^
  /Iwork\llama-vram\include /Iwork\llama-vram\ggml\include /Iwork\llama-vram\vendor ^
  /Fo:work\apw-v04-fa-build\apw_controls_runner_fa.obj ^
  /Fe:work\apw-v04-fa-build\bin\apw-controls-runner-fa.exe ^
  work\apw_controls_runner.cpp ^
  /link /LIBPATH:work\apw-v04-fa-build\src /LIBPATH:work\apw-v04-fa-build\ggml\src llama.lib ggml.lib ggml-base.lib dxgi.lib psapi.lib
exit /b %errorlevel%
