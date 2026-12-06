package nativeopencl

import (
	"bytes"
	"fmt"
	"slices"
	"sync"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/parallel"
)

// RoutingStats counts successful OpenCL dispatches.
type RoutingStats struct{ Mounts, Forwards, Backwards, Updates, TrainingSteps uint64 }

type routedModel struct {
	session    *Session
	descriptor []byte
}

// Router keeps a native mount per routed Go operation and synchronizes its
// parameter changes back to Go at the end of each successful dispatch.
type Router struct {
	mu         sync.Mutex
	closeOnce  sync.Once
	options    Options
	models     map[any]*routedModel
	unregister func()
	closed     bool
	stats      RoutingStats
}

// EnableRouting registers automatic routing for core.BackendOpenCL. Library
// and GPU initialization occur lazily on the first mount. Close the returned
// router when the workload ends; explicit Mount sessions are independent.
func EnableRouting(options ...Options) (*Router, error) {
	opts, err := parseOptions(options)
	if err != nil {
		return nil, err
	}
	if !supported {
		return nil, errUnsupported
	}
	r := &Router{options: opts, models: make(map[any]*routedModel)}
	r.unregister, err = core.RegisterOpenCLRuntime(r)
	if err != nil {
		return nil, err
	}
	return r, nil
}

// model runs under r.mu and uses the encoded contents and bound store
// identities to detect edits/replacements made by other executors.
func (r *Router) model(op any) (*routedModel, error) {
	if r.closed || r.models == nil {
		return nil, fmt.Errorf("nativeopencl: router is closed")
	}
	if pending, ok := op.(interface{ NativeWeightsPending() bool }); ok && !nilOp(op) && pending.NativeWeightsPending() {
		syncer, ok := op.(interface{ SyncWeightsFromNative() error })
		if !ok {
			return nil, fmt.Errorf("nativeopencl: pending native weights cannot be synchronized")
		}
		if err := syncer.SyncWeightsFromNative(); err != nil {
			return nil, err
		}
	}
	p, b, err := encodeModel(op)
	if err != nil {
		return nil, err
	}
	old := r.models[op]
	if old != nil && bytes.Equal(old.descriptor, p) &&
		slices.Equal(old.session.binding.stores, b.stores) &&
		slices.Equal(old.session.binding.extras, b.extras) {
		return old, nil
	}
	s, err := mountDescriptor(r.options, p, b)
	if err != nil {
		return nil, err
	}
	if old != nil {
		_ = old.session.Close()
	}
	m := &routedModel{session: s, descriptor: p}
	r.models[op] = m
	r.stats.Mounts++
	return m, nil
}

func syncModel(op any, m *routedModel) error {
	if err := m.session.SyncToGo(); err != nil {
		return err
	}
	p, _, err := encodeModel(op)
	if err == nil {
		m.descriptor = p
	}
	return err
}

func (r *Router) Forward(op any, x *core.Tensor[float32]) (*core.Tensor[float32], *core.Tensor[float32], error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	m, err := r.model(op)
	if err != nil {
		return nil, nil, err
	}
	pre, post, err := m.session.ForwardPair(x)
	if err != nil {
		return nil, nil, err
	}
	// Metacognition can update parameters during forward.
	if err := syncModel(op, m); err != nil {
		return nil, nil, err
	}
	r.stats.Forwards++
	return pre, post, nil
}

func (r *Router) Backward(op any, gy, x *core.Tensor[float32]) (*core.Tensor[float32], *core.Tensor[float32], error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	m, err := r.model(op)
	if err != nil {
		return nil, nil, err
	}
	gx, dw, err := m.session.Backward(x, gy)
	if err != nil {
		return nil, nil, err
	}
	if err := syncModel(op, m); err != nil {
		return nil, nil, err
	}
	r.stats.Backwards++
	return gx, dw, nil
}

func (r *Router) ApplySGD(op any, dw *core.Tensor[float32], lr float64) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	m, err := r.model(op)
	if err != nil {
		return err
	}
	if err := m.session.ApplySGD(dw, lr); err != nil {
		return err
	}
	if err := syncModel(op, m); err != nil {
		return err
	}
	r.stats.Updates++
	return nil
}

func (r *Router) TrainMSE(op any, x, target *core.Tensor[float32], mode int, lr float64) (float64, error) {
	if !validMode(mode) {
		return 0, fmt.Errorf("nativeopencl: invalid training mode")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	m, err := r.model(op)
	if err != nil {
		return 0, err
	}
	loss, err := m.session.TrainMSE(x, target, parallel.TrainMode(mode), lr)
	if err != nil {
		return 0, err
	}
	if err := syncModel(op, m); err != nil {
		return 0, err
	}
	r.stats.TrainingSteps++
	return loss, nil
}

func (r *Router) DenseProxy(op any, gy, x, pre *core.Tensor[float32], kind int) (*core.Tensor[float32], error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	m, err := r.model(op)
	if err != nil {
		return nil, err
	}
	out, err := m.session.denseProxy(x, gy, pre, kind)
	if err == nil {
		r.stats.Backwards++
	}
	return out, err
}

func (r *Router) TrainCredit(op any, gy, x, pre *core.Tensor[float32], mode int, lr float64) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	m, err := r.model(op)
	if err != nil {
		return err
	}
	if err := m.session.trainCredit(x, gy, pre, mode, lr); err != nil {
		return err
	}
	if err := syncModel(op, m); err != nil {
		return err
	}
	r.stats.TrainingSteps++
	return nil
}

// Stats returns the counters for this router.
func (r *Router) Stats() RoutingStats {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.stats
}

// Close unregisters routing and releases all owned sessions. It is idempotent.
func (r *Router) Close() error {
	if r == nil {
		return nil
	}
	r.closeOnce.Do(func() {
		// Unregister may wait for a core dispatch that holds its registry lock
		// and is about to acquire r.mu, so do not hold r.mu here.
		if r.unregister != nil {
			r.unregister()
		}
		r.mu.Lock()
		defer r.mu.Unlock()
		r.closed = true
		for _, m := range r.models {
			_ = m.session.Close()
		}
		r.models = nil
	})
	return nil
}
