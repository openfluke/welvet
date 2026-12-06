package core

import (
	"fmt"
	"sync"
)

// OpenCLExecutor is installed by nativeopencl.EnableRouting. Keeping this contract
// in core avoids a layer ↔ native binding import cycle. All numerical work is
// performed by the independent native OpenCL backend.
type OpenCLExecutor interface {
	TrainCredit(any, *Tensor[float32], *Tensor[float32], *Tensor[float32], int, float64) error
	DenseProxy(any, *Tensor[float32], *Tensor[float32], *Tensor[float32], int) (*Tensor[float32], error)
	Forward(any, *Tensor[float32]) (*Tensor[float32], *Tensor[float32], error)
	Backward(any, *Tensor[float32], *Tensor[float32]) (*Tensor[float32], *Tensor[float32], error)
	ApplySGD(any, *Tensor[float32], float64) error
	TrainMSE(any, *Tensor[float32], *Tensor[float32], int, float64) (float64, error)
}

var openclRoute struct {
	sync.RWMutex
	executor OpenCLExecutor
}

// RegisterOpenCLRuntime returns an unregister function. Only one router can own
// process-wide automatic placement at a time; explicit sessions are independent.
func RegisterOpenCLRuntime(e OpenCLExecutor) (func(), error) {
	openclRoute.Lock()
	defer openclRoute.Unlock()
	if e == nil || openclRoute.executor != nil {
		return nil, fmt.Errorf("opencl: routing already registered or nil executor")
	}
	openclRoute.executor = e
	var once sync.Once
	return func() {
		once.Do(func() {
			openclRoute.Lock()
			defer openclRoute.Unlock()
			openclRoute.executor = nil
		})
	}, nil
}
func OpenCLRoutingAvailable() bool {
	openclRoute.RLock()
	defer openclRoute.RUnlock()
	return openclRoute.executor != nil
}
func openclInput[T Numeric](t *Tensor[T]) (*Tensor[float32], error) {
	v, ok := any(t).(*Tensor[float32])
	if !ok || v == nil {
		return nil, fmt.Errorf("opencl: routing requires Float32 activation tensors")
	}
	return v, nil
}
func openclResult[T Numeric](t *Tensor[float32]) *Tensor[T] {
	if t == nil {
		return nil
	}
	return any(t).(*Tensor[T])
}
func OpenCLForward[T Numeric](op any, x *Tensor[T]) (*Tensor[T], *Tensor[T], error) {
	v, err := openclInput(x)
	if err != nil {
		return nil, nil, err
	}
	openclRoute.RLock()
	defer openclRoute.RUnlock()
	if openclRoute.executor == nil {
		return nil, nil, fmt.Errorf("opencl: call nativeopencl.EnableRouting before selecting BackendOpenCL")
	}
	pre, post, err := openclRoute.executor.Forward(op, v)
	return openclResult[T](pre), openclResult[T](post), err
}
func OpenCLBackward[T Numeric](op any, gy, x *Tensor[T]) (*Tensor[T], *Tensor[T], error) {
	v, err := openclInput(x)
	if err != nil {
		return nil, nil, err
	}
	g, err := openclInput(gy)
	if err != nil {
		return nil, nil, err
	}
	openclRoute.RLock()
	defer openclRoute.RUnlock()
	if openclRoute.executor == nil {
		return nil, nil, fmt.Errorf("opencl: routing is not enabled")
	}
	gx, dw, err := openclRoute.executor.Backward(op, g, v)
	return openclResult[T](gx), openclResult[T](dw), err
}
func OpenCLApplySGD[T Numeric](op any, dw *Tensor[T], lr float64) error {
	openclRoute.RLock()
	defer openclRoute.RUnlock()
	if openclRoute.executor == nil {
		return fmt.Errorf("opencl: routing is not enabled")
	}
	if dw == nil || len(dw.Data) == 0 {
		return nil
	}
	v, err := openclInput(dw)
	if err != nil {
		return err
	}
	return openclRoute.executor.ApplySGD(op, v, lr)
}
func OpenCLTrainMSE[T Numeric](op any, x, target *Tensor[T], mode int, lr float64) (float64, error) {
	v, err := openclInput(x)
	if err != nil {
		return 0, err
	}
	t, err := openclInput(target)
	if err != nil {
		return 0, err
	}
	openclRoute.RLock()
	defer openclRoute.RUnlock()
	if openclRoute.executor == nil {
		return 0, fmt.Errorf("opencl: routing is not enabled")
	}
	return openclRoute.executor.TrainMSE(op, v, t, mode, lr)
}

func OpenCLDenseProxy[T Numeric](op any, gy, x, pre *Tensor[T], kind int) (*Tensor[T], error) {
	v, err := openclInput(x)
	if err != nil {
		return nil, err
	}
	g, err := openclInput(gy)
	if err != nil {
		return nil, err
	}
	var p *Tensor[float32]
	if pre != nil {
		p, err = openclInput(pre)
		if err != nil {
			return nil, err
		}
	}
	openclRoute.RLock()
	defer openclRoute.RUnlock()
	if openclRoute.executor == nil {
		return nil, fmt.Errorf("opencl: routing is not enabled")
	}
	out, err := openclRoute.executor.DenseProxy(op, g, v, p, kind)
	return openclResult[T](out), err
}

func OpenCLTrainCredit[T Numeric](op any, gy, x, pre *Tensor[T], mode int, lr float64) error {
	v, err := openclInput(x)
	if err != nil {
		return err
	}
	g, err := openclInput(gy)
	if err != nil {
		return err
	}
	var p *Tensor[float32]
	if pre != nil {
		p, err = openclInput(pre)
		if err != nil {
			return err
		}
	}
	openclRoute.RLock()
	defer openclRoute.RUnlock()
	if openclRoute.executor == nil {
		return fmt.Errorf("opencl: routing is not enabled")
	}
	return openclRoute.executor.TrainCredit(op, g, v, p, mode, lr)
}
