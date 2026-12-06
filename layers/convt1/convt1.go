package convt1

import (
	"fmt"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/dense"
	"github.com/openfluke/welvet/nativecpp"
	"github.com/openfluke/welvet/quant"
)

// Layer is ConvTranspose1d. Weights live on Proj (Dense Filters × InChannels·Kernel).
type Layer struct {
	Core core.Layer
	Cfg  Config
	Exec core.ExecConfig
	Proj *dense.Layer
}

// New creates ConvT1 with zero FormatNone weights.
func New(cfg Config) (*Layer, error) {
	return NewConfigured[float64](cfg, core.DTypeFloat32, quant.FormatNone, nil)
}

// NewConfigured builds ConvT1 from flat init [filters × in × k] (loom / PyTorch layout).
func NewConfigured[T core.Numeric](cfg Config, dt core.DType, format quant.Format, init []T) (*Layer, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	outLen := cfg.OutLen()
	proj, err := dense.NewConfigured(cfg.PatchDim(), cfg.Filters, cfg.Activation, dt, format, init)
	if err != nil {
		return nil, fmt.Errorf("convt1 proj: %w", err)
	}
	l := &Layer{
		Core: core.Layer{
			Type:         core.LayerConvTransposed1D,
			DType:        dt,
			Activation:   cfg.Activation,
			InputHeight:  cfg.SeqLen,
			OutputHeight: outLen,
			TileSize:     32,
			MultiCore:    true,
		},
		Cfg:  cfg,
		Proj: proj,
		Exec: core.ExecConfig{
			Backend:   core.BackendCPUTiled,
			MultiCore: true,
			TileSize:  32,
		},
	}
	l.syncProjExec()
	return l, nil
}

func (l *Layer) syncProjExec() {
	if l == nil || l.Proj == nil {
		return
	}
	l.Proj.Exec = l.Exec
	l.Proj.Core.TileSize = l.Core.TileSize
	l.Proj.Core.MultiCore = l.Core.MultiCore
	l.Proj.Core.Activation = l.Cfg.Activation
	l.Core.Activation = l.Cfg.Activation
}

// SetDType sets projection dtype.
func (l *Layer) SetDType(dt core.DType) error {
	if l == nil || l.Proj == nil {
		return fmt.Errorf("convt1: nil")
	}
	if err := l.Proj.Weights.SetDType(dt); err != nil {
		return err
	}
	l.Core.DType = dt
	l.Proj.Core.DType = dt
	return nil
}

// Pack packs projection weights.
func (l *Layer) Pack(format quant.Format) error {
	if l == nil || l.Proj == nil {
		return fmt.Errorf("convt1: nil")
	}
	return l.Proj.Weights.Pack(format)
}

// Forward dispatches by Exec.Backend.
func Forward[T core.Numeric](l *Layer, input *core.Tensor[T]) (pre, post *core.Tensor[T], err error) {
	if l != nil && l.Exec.Backend == core.BackendMetal {
		return core.MetalForward(l, input)
	}
	if l != nil && l.Exec.Backend == core.BackendCuda {
		return core.CudaForward(l, input)
	}
	if l != nil && l.Exec.Backend == core.BackendRocm {
		return core.RocmForward(l, input)
	}
	if l != nil && l.Exec.Backend == core.BackendVulkan {
		return core.VulkanForward(l, input)
	}
	if l != nil && l.Exec.Backend == core.BackendOpenCL {
		return core.OpenCLForward(l, input)
	}
	if l == nil || l.Proj == nil || input == nil {
		return nil, nil, fmt.Errorf("convt1: nil layer/input")
	}
	l.syncProjExec()
	switch l.Exec.Backend {
	case core.BackendSIMD:
		return ForwardSIMD(l, input)
	case core.BackendWebGPU:
		return ForwardWebGPU(l, input)
	case core.BackendNativeCPU:
		if nativecpp.NativeCPUAvailable() {
			return ForwardNativeCPU(l, input)
		}
		return ForwardCPUTiled(l, input)
	default:
		return ForwardCPUTiled(l, input)
	}
}

// Backward dispatches by Exec.Backend.
func Backward[T core.Numeric](l *Layer, gradOut, input, pre *core.Tensor[T]) (gradIn, gradW *core.Tensor[T], err error) {
	if l != nil && l.Exec.Backend == core.BackendMetal {
		return core.MetalBackward(l, gradOut, input)
	}
	if l != nil && l.Exec.Backend == core.BackendCuda {
		return core.CudaBackward(l, gradOut, input)
	}
	if l != nil && l.Exec.Backend == core.BackendRocm {
		return core.RocmBackward(l, gradOut, input)
	}
	if l != nil && l.Exec.Backend == core.BackendVulkan {
		return core.VulkanBackward(l, gradOut, input)
	}
	if l != nil && l.Exec.Backend == core.BackendOpenCL {
		return core.OpenCLBackward(l, gradOut, input)
	}
	if l == nil || l.Proj == nil {
		return nil, nil, fmt.Errorf("convt1: nil layer")
	}
	l.syncProjExec()
	switch l.Exec.Backend {
	case core.BackendSIMD:
		return BackwardSIMD(l, gradOut, input, pre)
	case core.BackendWebGPU:
		return BackwardWebGPU(l, gradOut, input, pre)
	case core.BackendNativeCPU:
		if nativecpp.NativeCPUAvailable() {
			return BackwardNativeCPU(l, gradOut, input, pre)
		}
		return BackwardCPUTiled(l, gradOut, input, pre)
	default:
		return BackwardCPUTiled(l, gradOut, input, pre)
	}
}

// GradWSize is Filters × InChannels × Kernel.
func (l *Layer) GradWSize() int {
	if l == nil || l.Proj == nil || l.Proj.Weights == nil {
		return 0
	}
	return l.Proj.Weights.Rows * l.Proj.Weights.Cols
}

// PermutationOK — same coverage as Dense.
func PermutationOK(dt core.DType, format quant.Format, backend core.Backend) bool {
	return dense.PermutationOK(dt, format, backend)
}

// AllPermutations lists the ConvT1 coverage matrix.
func AllPermutations() (out []struct {
	DType   core.DType
	Format  quant.Format
	Backend core.Backend
}) {
	return dense.AllPermutations()
}
