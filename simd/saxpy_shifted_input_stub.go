//go:build !amd64 && !arm64

package simd

import "unsafe"

func saxpyI8ShiftedInputGradAccSimd(gradIn *int32, weights *int8, gradOut int32, n int) {
	if gradIn == nil || weights == nil || n <= 0 {
		return
	}
	saxpyI8ShiftedInputGradAccGo(unsafe.Slice(gradIn, n), unsafe.Slice(weights, n), 0, gradOut, n)
}

func saxpyU8ScaleI32AccSimd(gradW *int32, input *uint8, scale int32, n int) {
	if gradW == nil || input == nil || n <= 0 {
		return
	}
	saxpyU8ScaleI32AccGo(unsafe.Slice(gradW, n), 0, unsafe.Slice(input, n), scale, n)
}

func saxpyU8ShiftedInputGradAccSimd(gradIn *int32, weights *uint8, gradOut int32, n int) {
	if gradIn == nil || weights == nil || n <= 0 {
		return
	}
	saxpyU8ShiftedInputGradAccGo(unsafe.Slice(gradIn, n), unsafe.Slice(weights, n), 0, gradOut, n)
}
