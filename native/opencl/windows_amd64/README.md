# windows_amd64 — welvet.opencl (GPU)

Windows x86_64 build of `libwelvet_opencl.dll` (Welvet OpenCL **0.79**).

Rebuild from the sibling `welvet.opencl` checkout with llvm-mingw Clang:

```powershell
$env:LLVM_MINGW_BIN = 'C:\llvm-mingw\bin'
# cmake + ninja on PATH; OpenCL.dll present
cmake -S . -B build-windows-amd64 -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER="$env:LLVM_MINGW_BIN\x86_64-w64-mingw32-clang++.exe" `
  -DOpenCL_INCLUDE_DIR=$PWD/.deps/OpenCL-Headers `
  -DOpenCL_LIBRARY=$PWD/.deps/libOpenCL.dll.a `
  -DWELVET_BUILD_SHARED=ON -DWELVET_BUILD_TOOLS=OFF -DWELVET_BUILD_EXAMPLES=ON -DBUILD_TESTING=OFF
cmake --build build-windows-amd64 --parallel
Copy-Item build-windows-amd64\libwelvet_opencl.dll native\opencl\windows_amd64\ -Force
```

Requires **llvm-mingw** (`x86_64-w64-mingw32-clang++`), CMake, Ninja, and system `OpenCL.dll`. Ship the DLL beside your binary or set `WELVET_OPENCL_LIBRARY`. Keep mingw `libc++.dll` / `libunwind.dll` next to the OpenCL DLL when needed.
