package sequential

import (
	"fmt"
	"time"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/dense"
	"github.com/openfluke/welvet/nativecpp"
	"github.com/openfluke/welvet/nativemlx"
	"github.com/openfluke/welvet/nativeqnn"
	"github.com/openfluke/welvet/quant"
)

// Layer is Sequential compose of Dense children, or mixed Ops
// (Dense, SwiGLU, RMSNorm, LayerNorm) via NewFromOps. Parallel/Stack
// nesting is parallel.Stack (import cycle).
type Layer struct {
	Core     core.Layer
	Cfg      Config
	Exec     core.ExecConfig
	Children []*dense.Layer
	Ops      []any // heterogeneous children; when set, ChildOps prefers this
	Tanhi    any   // optional *tanhi.UDPConfig; synced from grid on Place

	nativeMir *nativecpp.Mirror     // pending packed child W until SyncWeightsFromNative
	qnnSeq    *nativeqnn.Sequential // fused HTP stack after SyncToQNN
	qnnSynced bool
	mlxSeq    *nativemlx.Sequential // MLX Sequential after SyncToMLX
	mlxSynced bool
}

// New creates Sequential with Depth square Dense children (FormatNone Float32).
func New(cfg Config) (*Layer, error) {
	return NewConfigured[float32](cfg, core.DTypeFloat32, quant.FormatNone, nil)
}

// NewConfigured builds Sequential. packed is optional concat of child [out×in] weights
// (length Depth×Dim×Dim); nil → zeros.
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
				return nil, fmt.Errorf("sequential: packed short at child %d", i)
			}
			init = packed[off : off+childN]
		}
		ch, err := dense.NewConfigured(dim, dim, core.ActivationLinear, dt, format, init)
		if err != nil {
			return nil, fmt.Errorf("sequential child %d: %w", i, err)
		}
		children[i] = ch
	}
	l := &Layer{
		Core: core.Layer{
			Type:         core.LayerSequential,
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
	// Parent CPU-tiled: children may keep independent backends (Go / nativecpp / QNN).
	propagate := l.Exec.Backend != core.BackendCPUTiled || l.Exec.BackendPinned
	for _, ch := range l.Children {
		if ch == nil {
			continue
		}
		if propagate {
			ch.Exec = core.InheritExec(ch.Exec, l.Exec)
		}
		ch.Core.TileSize = l.Core.TileSize
		ch.Core.MultiCore = l.Core.MultiCore
	}
	for _, op := range l.Ops {
		if propagate {
			childSetExec(op, l.Exec)
		}
	}
}

// SetDType sets dtype on all children.
func (l *Layer) SetDType(dt core.DType) error {
	if l == nil {
		return fmt.Errorf("sequential: nil")
	}
	for i, op := range l.ChildOps() {
		if err := childSetDType(op, dt); err != nil {
			return fmt.Errorf("sequential child %d: %w", i, err)
		}
	}
	l.Core.DType = dt
	return nil
}

// Pack packs all children.
func (l *Layer) Pack(format quant.Format) error {
	if l == nil {
		return fmt.Errorf("sequential: nil")
	}
	for i, op := range l.ChildOps() {
		if err := childPack(op, format); err != nil {
			return fmt.Errorf("sequential child %d: %w", i, err)
		}
	}
	return nil
}

// Forward dispatches by Exec.Backend (propagated to children).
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
		return nil, nil, fmt.Errorf("sequential: nil layer/input")
	}
	l.syncChildExec()
	if l.Exec.Backend == core.BackendNativeCPU && !wholePlacement(l) {
		return ForwardCPUTiled(l, input)
	}
	t0 := time.Now()
	switch l.Exec.Backend {
	case core.BackendSIMD:
		pre, post, err = ForwardSIMD(l, input)
	case core.BackendWebGPU:
		pre, post, err = ForwardWebGPU(l, input)
	case core.BackendNativeCPU:
		if nativecpp.NativeCPUAvailable() {
			pre, post, err = ForwardNativeCPU(l, input)
		} else {
			pre, post, err = ForwardCPUTiled(l, input)
		}
	case core.BackendQNN:
		if nativeqnn.Available() {
			pre, post, err = ForwardQNN(l, input)
		} else {
			err = fmt.Errorf("sequential: BackendQNN but libwelvet_qnn unavailable")
		}
	case core.BackendMLX:
		if nativemlx.Available() {
			pre, post, err = ForwardMLX(l, input)
		} else {
			err = fmt.Errorf("sequential: BackendMLX but libwelvet_mlx unavailable")
		}
	default:
		pre, post, err = ForwardCPUTiled(l, input)
	}
	if err == nil {
		emitSequentialTanhi(l, "fwd", 0, t0, time.Now(), post)
	}
	return pre, post, err
}

// Backward chains child Dense backwards; gradW is concat of child dWs.
// pre is unused (tape recomputed from input); may be nil.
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
		return nil, nil, fmt.Errorf("sequential: nil layer")
	}
	l.syncChildExec()
	if l.Exec.Backend == core.BackendNativeCPU && !wholePlacement(l) {
		return BackwardCPUTiled(l, gradOut, input, pre)
	}
	t0 := time.Now()
	switch l.Exec.Backend {
	case core.BackendSIMD:
		gradIn, gradW, err = BackwardSIMD(l, gradOut, input, pre)
	case core.BackendWebGPU:
		gradIn, gradW, err = BackwardWebGPU(l, gradOut, input, pre)
	case core.BackendNativeCPU:
		if nativecpp.NativeCPUAvailable() {
			gradIn, gradW, err = BackwardNativeCPU(l, gradOut, input, pre)
		} else {
			gradIn, gradW, err = BackwardCPUTiled(l, gradOut, input, pre)
		}
	case core.BackendQNN:
		err = fmt.Errorf("sequential: BackendQNN is forward-only")
	case core.BackendMLX:
		err = fmt.Errorf("sequential: BackendMLX is forward-only")
	default:
		gradIn, gradW, err = BackwardCPUTiled(l, gradOut, input, pre)
	}
	if err == nil {
		emitSequentialTanhi(l, "bwd", 0, t0, time.Now(), gradIn)
	}
	return gradIn, gradW, err
}

// GradWSize is sum of child weight matrix lengths.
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

// PermutationOK — same coverage as Dense children.
func PermutationOK(dt core.DType, format quant.Format, backend core.Backend) bool {
	return dense.PermutationOK(dt, format, backend)
}

// AllPermutations lists the Sequential coverage matrix.
func AllPermutations() (out []struct {
	DType   core.DType
	Format  quant.Format
	Backend core.Backend
}) {
	return dense.AllPermutations()
}
