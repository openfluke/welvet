# windows_arm64 — welvet.opencl (GPU)

Snapdragon X / Windows on ARM64 build of `libwelvet_opencl.dll` (Welvet OpenCL **0.79**).

Rebuild from the sibling `welvet.opencl` checkout (llvm-mingw Clang — same style as `welvet.qnn`):

```powershell
cmake -S . -B build-windows-arm64 -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER=aarch64-w64-mingw32-clang++ `
  -DOpenCL_INCLUDE_DIR=$PWD/.deps/OpenCL-Headers `
  -DOpenCL_LIBRARY=$PWD/.deps/libOpenCL.dll.a
cmake --build build-windows-arm64 -j
```

Or install into this Go tree:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_windows_arm64.ps1 -InstallGo
```

Requires **llvm-mingw** (`aarch64-w64-mingw32-clang++` on `PATH` or `LLVM_MINGW_BIN`), CMake, Ninja, and system `OpenCL.dll` (Adreno on Snapdragon X). No MSVC or Python for this toolchain.