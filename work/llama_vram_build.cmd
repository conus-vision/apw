@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "CUDA_PATH=C:\AI\qwen38-local\tools\cuda-13.2"
set "PATH=%CUDA_PATH%\bin;%PATH%"
cmake -S work\llama-vram -B work\llama-vram-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89-real -DCMAKE_CUDA_COMPILER=C:/AI/qwen38-local/tools/cuda-13.2/bin/nvcc.exe -DGGML_CUDA_FA=OFF -DGGML_CUDA_NCCL=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF
if errorlevel 1 exit /b 1
cmake --build work\llama-vram-build --target llama ggml-cuda test-backend-ops --parallel 6
exit /b %errorlevel%
