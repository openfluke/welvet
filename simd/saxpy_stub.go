//go:build !amd64 && !arm64

package simd

import "unsafe"

func saxpyF32AccF64Simd(acc *float64, alpha float64, x *float32, n int) {
	saxpyF32AccF64Go(unsafe.Slice(acc, n), alpha, unsafe.Slice(x, n), n)
}
