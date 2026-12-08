package nativeopencl

import (
	"bytes"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/dense"
	"github.com/openfluke/welvet/layers/parallel"
	"github.com/openfluke/welvet/quant"
	"github.com/openfluke/welvet/weights"
)

func scalar(v float32) *core.Tensor[float32] {
	return &core.Tensor[float32]{Shape: []int{1, 1}, Data: []float32{v}}
}

func newDense(t *testing.T, value float32, dt core.DType) *dense.Layer {
	t.Helper()
	l, err := dense.NewConfigured(1, 1, core.ActivationLinear, dt, quant.FormatNone, []float32{value})
	if err != nil {
		t.Fatal(err)
	}
	return l
}

func checkScalar(t *testing.T, got *core.Tensor[float32], want float32) {
	t.Helper()
	if got == nil || len(got.Data) != 1 || math.Abs(float64(got.Data[0]-want)) > 1e-5 || math.IsNaN(float64(got.Data[0])) {
		t.Fatalf("tensor = %v, want one value %g", got, want)
	}
}

func checkWeight(t *testing.T, l *dense.Layer, want float32) {
	t.Helper()
	w, err := weights.MatrixF32(l.Weights)
	if err != nil {
		t.Fatal(err)
	}
	checkScalar(t, &core.Tensor[float32]{Data: w}, want)
}

func TestArtifactLayout(t *testing.T) {
	for _, tt := range []struct{ os, arch, want string }{
		{"linux", "amd64", "linux_x86_64"},
		{"linux", "386", ""},
		{"android", "386", "android_x86"},
		{"android", "amd64", "android_x86_64"},
		{"android", "arm64", "android_arm64-v8a"},
		{"android", "arm", ""},
		{"windows", "arm64", "windows_arm64"},
		{"windows", "amd64", "windows_amd64"},
	} {
		if got := artifactDir(tt.os, tt.arch); got != tt.want {
			t.Errorf("%s/%s: directory %q, want %q", tt.os, tt.arch, got, tt.want)
		}
	}
	path := filepath.Join(t.TempDir(), libraryName(runtime.GOOS))
	t.Setenv("WELVET_OPENCL_LIBRARY", path)
	if got := DefaultLibraryPath(); got != path || LibraryPresent() {
		t.Fatalf("library resolution = %q, present = %t", got, LibraryPresent())
	}
	if err := os.WriteFile(path, nil, 0600); err != nil {
		t.Fatal(err)
	}
	if !LibraryPresent() {
		t.Fatal("expected on-disk library to be present")
	}
}

func TestMissingLibraryNeverFallsBack(t *testing.T) {
	l := newDense(t, 2, core.DTypeFloat32)
	path := filepath.Join(t.TempDir(), libraryName(runtime.GOOS))
	opts := Options{LibraryPath: path}
	if s, err := Mount(l, opts); s != nil || err == nil {
		t.Fatalf("Mount = (%v, %v), want a load error", s, err)
	} else if supported && !strings.Contains(err.Error(), path) || !supported && !errors.Is(err, errUnsupported) {
		t.Fatalf("unexpected mount error: %v", err)
	}
	r, err := EnableRouting(opts)
	if !supported {
		if !errors.Is(err, errUnsupported) {
			t.Fatalf("EnableRouting = %v, want unsupported error", err)
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	if _, _, err = core.OpenCLForward(l, scalar(3)); err == nil || !strings.Contains(err.Error(), path) {
		t.Fatalf("routed OpenCLForward = %v, want the same load error", err)
	}
	if got := r.Stats(); got != (RoutingStats{}) {
		t.Fatalf("failed dispatch changed stats: %+v", got)
	}
}

func TestDescriptorRejectsUnsupportedModels(t *testing.T) {
	l := newDense(t, 1, core.DTypeFloat32)
	shared, err := parallel.NewStack(l, l)
	if err != nil {
		t.Fatal(err)
	}
	cycle := &parallel.Stack{}
	cycle.Children = []any{cycle}
	for _, root := range []any{nil, (*dense.Layer)(nil), shared, cycle, &parallel.Stack{}} {
		if _, _, err := encodeModel(root); err == nil {
			t.Errorf("accepted invalid %T", root)
		}
	}
}

func gpuOptions(t *testing.T) Options {
	t.Helper()
	if !supported {
		t.Skip("requires supported cgo platform")
	}
	path := os.Getenv("WELVET_OPENCL_TEST_LIBRARY")
	if path == "" {
		t.Skip("set WELVET_OPENCL_TEST_LIBRARY to run real OpenCL GPU tests")
	}
	return Options{LibraryPath: path}
}

func TestGPUSession(t *testing.T) {
	opts := gpuOptions(t)
	l := newDense(t, 2, core.DTypeFloat32)
	s, err := Mount(l, opts)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	id := s.Identity()
	if s.Version() == "" || !strings.HasPrefix(id, "opencl:") || !strings.Contains(id, ":gpu=") {
		t.Fatalf("version=%q identity=%q, want OpenCL GPU", s.Version(), id)
	}
	if want := os.Getenv("WELVET_OPENCL_PRECISION"); want != "" && want != "auto" && !strings.HasSuffix(id, "precision="+want) {
		t.Fatalf("wrong precision in %q, want %s", id, want)
	}
	x, gy := scalar(3), scalar(2)
	post, err := s.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	checkScalar(t, post, 6)
	pre, post, err := s.ForwardPair(x)
	if err != nil {
		t.Fatal(err)
	}
	checkScalar(t, pre, 6)
	checkScalar(t, post, 6)
	gx, dw, err := s.Backward(x, gy)
	if err != nil {
		t.Fatal(err)
	}
	checkScalar(t, gx, 4)
	checkScalar(t, dw, 6)
	if err := s.ApplySGD(dw, .125); err != nil {
		t.Fatal(err)
	}
	checkWeight(t, l, 2)
	snap, err := s.Weights()
	if err != nil {
		t.Fatal(err)
	}
	if len(snap.Stores) != 1 || !reflect.DeepEqual(snap.Stores[0].F32, []float32{1.25}) {
		t.Fatalf("unexpected snapshot: %+v", snap)
	}
	if err := s.SyncToGo(); err != nil {
		t.Fatal(err)
	}
	checkWeight(t, l, 1.25)
	loss, err := s.TrainMSE(x, scalar(3), parallel.ModeNormalBP, .125)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(loss) || math.Abs(loss-.5625) > 1e-6 {
		t.Fatalf("training loss = %g, want .5625", loss)
	}
	checkWeight(t, l, 1.25)
	if err := s.SyncToGo(); err != nil {
		t.Fatal(err)
	}
	checkWeight(t, l, .6875)
	if err := s.SyncCams(parallel.SyncManual); err != nil {
		t.Fatal(err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Forward(x); !errors.Is(err, errClosed) {
		t.Fatalf("Forward after Close = %v, want closed error", err)
	}
}

func TestGPUFormatNoneSnapshot(t *testing.T) {
	opts := gpuOptions(t)
	for _, dt := range []core.DType{core.DTypeInt16, core.DTypeInt, core.DTypeUint, core.DTypeUintptr} {
		t.Run(dt.String(), func(t *testing.T) {
			l := newDense(t, 2, dt)
			l.Weights.Bias = []float64{.25}
			s, err := Mount(l, opts)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			got, err := s.Weights()
			if err != nil {
				t.Fatal(err)
			}
			if len(got.Stores) != 1 {
				t.Fatalf("snapshot = %+v, want 1 store", got)
			}
			ss := got.Stores[0]
			if ss.DType != dt || ss.Scale != l.Weights.Scale || !bytes.Equal(ss.Native, l.Weights.Native) || !reflect.DeepEqual(ss.Bias, l.Weights.Bias) {
				t.Fatalf("snapshot lost native bytes, dtype, scale, or bias: %+v", ss)
			}
			if err := s.SyncToGo(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestGPURouting(t *testing.T) {
	opts := gpuOptions(t)
	r, err := EnableRouting(opts)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	if _, err := EnableRouting(opts); err == nil {
		t.Fatal("enabled a second OpenCL router")
	}
	l := newDense(t, 2, core.DTypeFloat32)
	x, gy := scalar(3), scalar(2)
	pre, _, err := core.OpenCLForward(l, x)
	if err != nil {
		t.Fatal(err)
	}
	for kind, want := range []float32{4, 6} {
		out, err := core.OpenCLDenseProxy(l, gy, x, pre, kind)
		if err != nil {
			t.Fatal(err)
		}
		checkScalar(t, out, want)
	}
	gx, dw, err := core.OpenCLBackward(l, gy, x)
	if err != nil {
		t.Fatal(err)
	}
	checkScalar(t, gx, 4)
	checkScalar(t, dw, 6)
	if err := core.OpenCLApplySGD(l, dw, .125); err != nil {
		t.Fatal(err)
	}
	checkWeight(t, l, 1.25)
	if err := core.OpenCLTrainCredit(l, gy, x, nil, int(parallel.ModeNormalBP), .125); err != nil {
		t.Fatal(err)
	}
	checkWeight(t, l, .5)
	if got := r.Stats(); got != (RoutingStats{Mounts: 1, Forwards: 1, Backwards: 3, Updates: 1, TrainingSteps: 1}) {
		t.Fatalf("routing stats = %+v", got)
	}
	// Replacing a store with identical bytes must rebind the native session.
	l.Weights = newDense(t, .5, core.DTypeFloat32).Weights
	if _, err := core.OpenCLTrainMSE(l, x, scalar(0), int(parallel.ModeNormalBP), .125); err != nil {
		t.Fatal(err)
	}
	checkWeight(t, l, -.625)
	if got := r.Stats(); got.Mounts != 2 || got.TrainingSteps != 2 {
		t.Fatalf("routing stats after store replacement = %+v", got)
	}
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
	if core.OpenCLRoutingAvailable() {
		t.Fatal("OpenCL remained registered after closing")
	}
}

func TestGPUStackSegmentOverride(t *testing.T) {
	r, err := EnableRouting(gpuOptions(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	first := newDense(t, 2, core.DTypeFloat32)
	second := newDense(t, 4, core.DTypeFloat32)
	stack, err := parallel.NewStack(first, second)
	if err != nil {
		t.Fatal(err)
	}
	stack.Exec.Backend = core.BackendOpenCL
	second.Exec.Backend, second.Exec.BackendPinned = core.BackendCPUTiled, true
	stack.SyncChildExec()
	x, gy := scalar(3), scalar(2)
	pre, post, err := parallel.ForwardStack(stack, x)
	if err != nil {
		t.Fatal(err)
	}
	checkScalar(t, post, 24)
	gx, dw, err := parallel.BackwardStack(stack, gy, x, pre)
	if err != nil {
		t.Fatal(err)
	}
	checkScalar(t, gx, 16)
	if dw == nil || !reflect.DeepEqual(dw.Data, []float32{24, 12}) {
		t.Fatalf("mixed Stack weight gradients = %v, want [24 12]", dw)
	}
	if got := r.Stats(); got != (RoutingStats{Mounts: 1, Forwards: 2, Backwards: 1}) || r.models[first] == nil || r.models[stack] != nil {
		t.Fatalf("mixed Stack must only mount its OpenCL child; stats = %+v", got)
	}
}

func TestGPUFP32RejectsFloat64Training(t *testing.T) {
	opts := gpuOptions(t)
	l := newDense(t, 2, core.DTypeFloat64)
	s, err := Mount(l, opts)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	if !strings.HasSuffix(s.Identity(), "precision=f32") {
		t.Skip("requires FP32 OpenCL arithmetic")
	}
	before := append([]byte(nil), l.Weights.Native...)
	_, err = s.TrainMSE(scalar(1), scalar(0), parallel.ModeNormalBP, .125)
	var status *NativeError
	if !errors.As(err, &status) || status.Code != 2 || !strings.Contains(status.Message, "FP64") {
		t.Fatalf("TrainMSE = %v, want an explicit native FP64 requirement", err)
	}
	if !bytes.Equal(before, l.Weights.Native) {
		t.Fatal("failed explicit training changed the Go store")
	}
}
