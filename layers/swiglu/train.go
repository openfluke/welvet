package swiglu

import (
	"fmt"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/dense"
)

// ApplyGradSGD applies concatenated dW (Gate then Up then Down) with SGD.
func ApplyGradSGD[T core.Numeric](l *Layer, dW *core.Tensor[T], lr float64) error {
	if l != nil && l.Exec.Backend == core.BackendMetal {
		return core.MetalApplySGD(l, dW, lr)
	}
	if l != nil && l.Exec.Backend == core.BackendCuda {
		return core.CudaApplySGD(l, dW, lr)
	}
	if l != nil && l.Exec.Backend == core.BackendRocm {
		return core.RocmApplySGD(l, dW, lr)
	}
	if l != nil && l.Exec.Backend == core.BackendVulkan {
		return core.VulkanApplySGD(l, dW, lr)
	}
	if l != nil && l.Exec.Backend == core.BackendOpenCL {
		return core.OpenCLApplySGD(l, dW, lr)
	}
	if l == nil || dW == nil {
		return fmt.Errorf("swiglu: ApplyGradSGD nil")
	}
	need := l.GradWSize()
	if dW.Len() < need {
		return fmt.Errorf("swiglu: dW len %d < %d", dW.Len(), need)
	}
	off := 0
	for _, p := range []*dense.Layer{l.Gate, l.Up, l.Down} {
		n := p.Weights.Rows * p.Weights.Cols
		slice := core.NewTensor[T](p.Weights.Rows, p.Weights.Cols)
		copy(slice.Data, dW.Data[off:off+n])
		if err := dense.ApplyGradSGD(p, slice, lr); err != nil {
			return err
		}
		off += n
	}
	return nil
}
