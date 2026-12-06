package residual

import (
	"fmt"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/dense"
	"github.com/openfluke/welvet/nativecpp"
	"github.com/openfluke/welvet/quant"
)

// Layer is Residual: y = F(x) + x. F is Dense children, or mixed Ops
// (Dense, SwiGLU, RMSNorm, LayerNorm) via NewFromOps. Parallel-as-F is
// parallel.ResidualGraft (import cycle).
type Layer struct {
	Core     core.Layer
	Cfg      Config
	Exec     core.ExecConfig
	Children []*dense.Layer
	Ops      []any // heterogeneous F; when set, ChildOps prefers this

	nativeMir *nativecpp.Mirror // pending packed F W until SyncWeightsFromNative
}

// New creates Residual with Depth square Dense children (FormatNone Float32).
func New(cfg Config) (*Layer, error) {
	return NewConfigured[float32](cfg, core.DTypeFloat32, quant.FormatNone, nil)
}

// NewConfigured builds Residual. packed is optional concat of child weights.
func NewConfigured[T core.Numeric](cfg Config, dt core.DType, format quant.Format, packed []T) (*Layer, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	dim, depth := cfg.Dim, cfg.Depth
	childN := dim * dim
	children := make([]*dense.Layer, depth)
	for i := 0; i < depth; i++ {
		var init []T
		if packed != nil {
			off := i * childN
			if len(packed) < off+childN {
				return nil, fmt.Errorf("residual: packed short at child %d", i)
			}
			init = packed[off : off+childN]
		}
		ch, err := dense.NewConfigured(dim, dim, core.ActivationLinear, dt, format, init)
		if err != nil {
			return nil, fmt.Errorf("residual F child %d: %w", i, err)
		}
		children[i] = ch
	}
	l := &Layer{
		Core: core.Layer{
			Type:         core.LayerResidual,
			DType:        dt,
			Activation:   core.ActivationLinear,
			InputHeight:  dim,
			OutputHeight: dim,
			TileSize:     32,
			MultiCore:    true,
		},
		Cfg:      cfg,
		Children: children,
		Exec: core.ExecConfig{
			Backend:   core.BackendCPUTiled,
			MultiCore: true,
			TileSize:  32,
		},
	}
	l.syncChildExec()
	return l, nil
}

func (l *Layer) syncChildExec() {
	if l == nil {
		return
	}
	for _, ch := range l.Children {
		if ch == nil {
			continue
		}
		ch.Exec = core.InheritExec(ch.Exec, l.Exec)
		ch.Core.TileSize = l.Core.TileSize
		ch.Core.MultiCore = l.Core.MultiCore
	}
	for _, op := range l.Ops {
		childSetExec(op, l.Exec)
	}
}

// SetDType sets dtype on all F children.
func (l *Layer) SetDType(dt core.DType) error {
	if l == nil {
		return fmt.Errorf("residual: nil")
	}
	for i, op := range l.ChildOps() {
		if err := childSetDType(op, dt); err != nil {
			return fmt.Errorf("residual child %d: %w", i, err)
		}
	}
	l.Core.DType = dt
	return nil
}

// Pack packs all F children.
func (l *Layer) Pack(format quant.Format) error {
	if l == nil {
		return fmt.Errorf("residual: nil")
	}
	for i, op := range l.ChildOps() {
		if err := childPack(op, format); err != nil {
			return fmt.Errorf("residual child %d: %w", i, err)
		}
	}
	return nil
}

// Forward dispatches by Exec.Backend.
func Forward[T core.Numeric](l *Layer, input *core.Tensor[T]) (pre, post *core.Tensor[T], err error) {
	if l != nil && l.Exec.Backend == core.BackendMetal && wholePlacement(l) {
		return core.MetalForward(l, input)
	}
	if l != nil && l.Exec.Backend == core.BackendCuda && wholePlacement(l) {
		return core.CudaForward(l, input)
	}
	if l != nil && l.Exec.Backend == core.BackendRocm && wholePlacement(l) {
		return core.RocmForward(l, input)
	}
	if l != nil && l.Exec.Backend == core.BackendVulkan && wholePlacement(l) {
		return core.VulkanForward(l, input)
	}
	if l != nil && l.Exec.Backend == core.BackendOpenCL && wholePlacement(l) {
		return core.OpenCLForward(l, input)
	}
	if l == nil || input == nil {
		return nil, nil, fmt.Errorf("residual: nil layer/input")
	}
	l.syncChildExec()
	if l.Exec.Backend == core.BackendNativeCPU && !wholePlacement(l) {
		return ForwardCPUTiled(l, input)
	}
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

// Backward: gradIn = ∂F/∂x + ∂L/∂y; gradW concat of F child dWs.
func Backward[T core.Numeric](l *Layer, gradOut, input, pre *core.Tensor[T]) (gradIn, gradW *core.Tensor[T], err error) {
	if l != nil && l.Exec.Backend == core.BackendMetal && wholePlacement(l) {
		return core.MetalBackward(l, gradOut, input)
	}
	if l != nil && l.Exec.Backend == core.BackendCuda && wholePlacement(l) {
		return core.CudaBackward(l, gradOut, input)
	}
	if l != nil && l.Exec.Backend == core.BackendRocm && wholePlacement(l) {
		return core.RocmBackward(l, gradOut, input)
	}
	if l != nil && l.Exec.Backend == core.BackendVulkan && wholePlacement(l) {
		return core.VulkanBackward(l, gradOut, input)
	}
	if l != nil && l.Exec.Backend == core.BackendOpenCL && wholePlacement(l) {
		return core.OpenCLBackward(l, gradOut, input)
	}
	if l == nil {
		return nil, nil, fmt.Errorf("residual: nil layer")
	}
	l.syncChildExec()
	if l.Exec.Backend == core.BackendNativeCPU && !wholePlacement(l) {
		return BackwardCPUTiled(l, gradOut, input, pre)
	}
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

// GradWSize is sum of F child weight matrix lengths.
func (l *Layer) GradWSize() int {
	if l == nil {
		return 0
	}
	n := 0
	for _, op := range l.ChildOps() {
		n += childGradWSize(op)
	}
	return n
}

// PermutationOK — same coverage as Dense F children.
func PermutationOK(dt core.DType, format quant.Format, backend core.Backend) bool {
	return dense.PermutationOK(dt, format, backend)
}

// AllPermutations lists the Residual coverage matrix.
func AllPermutations() (out []struct {
	DType   core.DType
	Format  quant.Format
	Backend core.Backend
}) {
	return dense.AllPermutations()
}
