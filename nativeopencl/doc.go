// Package nativeopencl binds the independent GPU-only Welvet OpenCL runtime
// on Linux amd64, Windows amd64/arm64, and Android 386, amd64, and arm64 with cgo.
//
// Mount owns a copy of the supplied model. Use Session.Forward and
// Session.TrainMSE to execute it, then Session.SyncToGo before saving or
// resuming execution on the Go model. Close releases the native session.
// For Exec.Backend or JSON placements, EnableRouting installs a Router that
// synchronizes parameter updates back automatically. Close it when done.
//
// libwelvet_opencl.so can be provided via Options.LibraryPath,
// WELVET_OPENCL_LIBRARY, beside the executable, or in native/opencl under its
// platform directory (linux_x86_64, windows_arm64, android_x86, android_x86_64,
// or android_arm64-v8a). The native library and its OpenCL loader dependency must
// both be accessible to the process, including its linker namespace on Android.
//
// Activation and gradient tensors use Float32 on the ABI, independently of
// FormatNone weight dtype. The native runtime chooses FP64 arithmetic when the
// GPU supports it and otherwise uses FP32. WELVET_OPENCL_PRECISION=f32 forces
// the FP32 GPU path; f64 requires device FP64. Set it before the first mount.
// FP32 results can differ numerically, and SGD on Float64 stores requires FP64
// device arithmetic. Native errors are returned without retry or CPU fallback.
package nativeopencl
