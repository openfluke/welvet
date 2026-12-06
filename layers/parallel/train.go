package parallel

import (
	"fmt"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/dense"
)

// ApplyGradSGD splits concat dW across branches (+ gate) using each Op's GradWSize.
func ApplyGradSGD[T core.Numeric](l *Layer, dW *core.Tensor[T], lr float64) error {
	if l != nil && l.Exec.Backend == core.BackendMetal && wholeBackend(l, core.BackendMetal) {
		return core.MetalApplySGD(l, dW, lr)
	}
	if l != nil && l.Exec.Backend == core.BackendCuda && wholeBackend(l, core.BackendCuda) {
		return core.CudaApplySGD(l, dW, lr)
	}
	if l != nil && l.Exec.Backend == core.BackendRocm && wholeBackend(l, core.BackendRocm) {
		return core.RocmApplySGD(l, dW, lr)
	}
	if l != nil && l.Exec.Backend == core.BackendVulkan && wholeBackend(l, core.BackendVulkan) {
		return core.VulkanApplySGD(l, dW, lr)
	}
	if l != nil && l.Exec.Backend == core.BackendOpenCL && wholeBackend(l, core.BackendOpenCL) {
		return core.OpenCLApplySGD(l, dW, lr)
	}
	if l == nil {
		return fmt.Errorf("parallel: ApplyGradSGD nil")
	}
	if dW == nil {
		return nil
	}
	off := 0
	for i, ch := range l.Branches {
		n := branchGradWSize(ch)
		if n == 0 {
			continue
		}
		if off+n > dW.Len() {
			return fmt.Errorf("parallel: dW short at branch %d (need %d, have %d)", i, off+n, dW.Len())
		}
		slice := core.NewTensor[T](n)
		copy(slice.Data, dW.Data[off:off+n])
		if err := branchApplyGradSGD(ch, slice, lr); err != nil {
			return fmt.Errorf("parallel branch %d SGD: %w", i, err)
		}
		off += n
	}
	if l.Gate != nil {
		n := l.Gate.GradWSize()
		if n > 0 {
			if off+n > dW.Len() {
				return fmt.Errorf("parallel: dW short at gate")
			}
			slice := core.NewTensor[T](n)
			copy(slice.Data, dW.Data[off:off+n])
			if err := dense.ApplyGradSGD(l.Gate, slice, lr); err != nil {
				return err
			}
		}
	}
	return nil
}
