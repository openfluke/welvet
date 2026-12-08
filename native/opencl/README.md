# Independent OpenCL GPU backend

Welvet's `nativeopencl` binding uses [welvet.opencl](https://github.com/openfluke/welvet.opencl) **0.79**, model-session ABI **1**. OpenCL is opt-in and GPU-only. A missing GPU, incompatible descriptor, or failed OpenCL operation returns an error; it never falls back to CPU or another backend.

## Go usage

Use the existing placement system for automatic routing:

```go
if err := accel.Ensure(core.BackendOpenCL); err != nil {
    return err
}
defer accel.Close()
// Set core.BackendOpenCL on layers or use {"default":"opencl"} with
// placement.Stack / placement.Grid before running the model.
```

Explicit placement overrides can still assign parts of the model to other backends. Routed updates write parameters back to Go automatically. For a manually managed session, call `nativeopencl.Mount(model)`, then use `Forward` or `TrainMSE`, call `SyncToGo()` before saving with Go, and `Close()` when done. Closing an explicit session does not save it or sync it to Go.

The ABI accepts Float32 activations and FormatNone weights in supported storage dtypes. See the [native model ABI](https://github.com/openfluke/welvet.opencl/blob/main/docs/MODEL_ABI.md) and [training parity results](https://github.com/openfluke/welvet.opencl/blob/main/docs/TRAINING_PARITY.md) for descriptor, topology, and device-precision limits. Packed quant formats are not supported. The validated FP64 arithmetic fixtures are not a guarantee of matching results on FP32-only GPUs.

## Build and deploy

- **Linux amd64:** `linux_x86_64/libwelvet_opencl.so`. The bundled build requires glibc 2.43 and libstdc++ with `GLIBCXX_3.4.32`, plus an OpenCL loader and GPU driver. On older distributions, run `bash scripts/build_native.sh linux` in a `welvet.opencl` checkout on the target distribution, then point `WELVET_OPENCL_LIBRARY` at `build-native-linux/libwelvet_opencl.so`.
- **Windows arm64:** `windows_arm64/libwelvet_opencl.dll` (Snapdragon X / Adreno OpenCL). Rebuild with llvm-mingw Clang via `scripts/build_windows_arm64.ps1 -InstallGo` in `welvet.opencl` (same toolchain pattern as `welvet.qnn`, not MSVC). Ship the DLL beside your binary or set `WELVET_OPENCL_LIBRARY`.
- **Windows amd64:** `windows_amd64/libwelvet_opencl.dll` (desktop NVIDIA/AMD/Intel OpenCL). Rebuild with llvm-mingw `x86_64-w64-mingw32-clang++` from `welvet.opencl` (CMake+Ninja; see `windows_amd64/README.md`).
- **Android (API 28+):** `android_x86/`, `android_x86_64/`, and `android_arm64-v8a/` contain the same library for their respective ABIs. Include the matching `.so` in the APK's `lib/<abi>/` or put it beside a standalone executable. The device must expose a vendor OpenCL driver to your process. For Android apps targeting API 31+, a driver exposed as a public native library may require a `<uses-native-library>` manifest entry. Bundling Welvet's library cannot make a private driver accessible.

Go requires cgo for this binding. `-tags welvet_opencl` disables the optional linked C++ CPU binding, as `-tags welvet_cuda` does for CUDA-only applications. Neither the tag nor installing the OpenCL library enables routing. Use `WELVET_OPENCL_LIBRARY` to select a deployed library explicitly. Otherwise, Welvet looks beside the executable and in the Go checkout before using the platform loader's library search path, including the APK. `accel.Probe()` checks library discovery; GPU initialization happens on first mount. For Android, cross-built artifacts do not imply on-device GPU validation.

To rebuild and install the Linux/Android artifacts from the sibling checkout, run `bash scripts/build_native.sh all --install-go` in `welvet.opencl`. On Windows arm64, use `scripts/build_windows_arm64.ps1 -InstallGo` (requires `aarch64-w64-mingw32-clang++` from llvm-mingw). Check each library with `sha256sum -c SHA256SUMS` from its platform directory. To check Go routing against the reference on a GPU, run `WELVET_TEST_OPENCL_GPU=1 go test -tags welvet_opencl ./tests/go_v_opencl -count=1 -v` from `w2a`.
