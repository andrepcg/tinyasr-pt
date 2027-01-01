@echo off
rem Builds k2 with CUDA for this PC's card. Everything it writes stays in this folder.
setlocal
set HERE=%~dp0
set VSCMAKE=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
set PATH=%CUDA_PATH%\bin;%VSCMAKE%\CMake\bin;%VSCMAKE%\Ninja;%PATH%
set TORCH_CUDA_ARCH_LIST=8.9
set TMP=%HERE%tmp
set TEMP=%HERE%tmp
set PY=%HERE%venv\Scripts\python.exe
if not exist "%HERE%build\build.ninja" (
cmake -G Ninja -S "%HERE%src\k2" -B "%HERE%build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 -DK2_ENABLE_TESTS=OFF -DK2_ENABLE_BENCHMARK=OFF -DK2_ENABLE_NVTX=OFF "-DPYTHON_EXECUTABLE=%PY:\=/%" "-DCMAKE_INSTALL_PREFIX=%HERE%install/k2" "-DCUDA_TOOLKIT_ROOT_DIR=%CUDA_PATH:\=/%" "-DCMAKE_CUDA_FLAGS=--compiler-options /bigobj" %K2_EXTRA% || exit /b 1
)
if "%1"=="configure" exit /b 0
cmake --build "%HERE%build" -j 6 -- -k 0 || exit /b 1
