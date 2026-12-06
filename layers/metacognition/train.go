package metacognition

import (
	"fmt"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/dense"
)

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
	if l == nil || l.Observed == nil {
		return fmt.Errorf("metacognition: ApplyGradSGD nil")
	}
	return dense.ApplyGradSGD(l.Observed, dW, lr)
}
