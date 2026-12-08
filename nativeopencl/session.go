package nativeopencl

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/parallel"
)

type driver interface {
	forward([]byte) ([]byte, error)
	segment(segmentOp, int, float64, []byte) ([]byte, error)
	train(int, float64, int, []byte) (float64, error)
	export() ([]byte, error)
	sync(int) error
	version() string
	identity() string
	close()
}

// NativeError preserves the status and message returned by the OpenCL ABI.
type NativeError struct {
	Code    int
	Message string
}

func (e *NativeError) Error() string {
	return fmt.Sprintf("nativeopencl: code=%d: %s", e.Code, e.Message)
}

// Options overrides the library path for a session or router.
type Options struct{ LibraryPath string }

// Session owns a native model, weights, and its Line/proxy state. Calls on one
// session serialize. Close discards native updates not synced back to Go.
type Session struct {
	mu      sync.Mutex
	d       driver
	binding binding
}

func libraryName(goos string) string {
	if goos == "windows" {
		return "libwelvet_opencl.dll"
	}
	return "libwelvet_opencl.so"
}

func artifactDir(goos, goarch string) string {
	switch {
	case goos == "linux" && goarch == "amd64":
		return "linux_x86_64"
	case goos == "android" && goarch == "386":
		return "android_x86"
	case goos == "android" && goarch == "amd64":
		return "android_x86_64"
	case goos == "android" && goarch == "arm64":
		return "android_arm64-v8a"
	case goos == "windows" && goarch == "arm64":
		return "windows_arm64"
	case goos == "windows" && goarch == "amd64":
		return "windows_amd64"
	default:
		return ""
	}
}

// DefaultLibraryPath uses WELVET_OPENCL_LIBRARY, a library beside the running
// executable, or the artifact in the Go checkout. Otherwise it lets the
// platform loader search for the soname, including in an Android APK.
func DefaultLibraryPath() string {
	if p := os.Getenv("WELVET_OPENCL_LIBRARY"); p != "" {
		return p
	}
	name := libraryName(runtime.GOOS)
	if exe, err := os.Executable(); err == nil {
		p := filepath.Join(filepath.Dir(exe), name)
		if isLibraryFile(p) {
			return p
		}
	}
	if dir := artifactDir(runtime.GOOS, runtime.GOARCH); dir != "" {
		if _, file, _, ok := runtime.Caller(0); ok {
			p := filepath.Join(filepath.Dir(file), "..", "native", "opencl", dir, name)
			if isLibraryFile(p) {
				return p
			}
		}
	}
	return libraryName(runtime.GOOS)
}

func isLibraryFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

// LibraryPresent reports whether the resolved path exists on disk or a bare
// soname can be opened by the platform loader. It does not check the GPU.
func LibraryPresent() bool {
	p := DefaultLibraryPath()
	if filepath.Base(p) == p {
		return libraryOnLoaderPath(p)
	}
	return isLibraryFile(p)
}

func parseOptions(options []Options) (Options, error) {
	if len(options) > 1 {
		return Options{}, fmt.Errorf("nativeopencl: at most one Options value")
	}
	if len(options) == 1 {
		return options[0], nil
	}
	return Options{}, nil
}

// Mount copies a supported Go layer, Stack, Parallel, or Grid to a persistent
// OpenCL session. A load, initialization, or mount error is returned directly.
func Mount(model any, options ...Options) (*Session, error) {
	opts, err := parseOptions(options)
	if err != nil {
		return nil, err
	}
	if !supported {
		return nil, errUnsupported
	}
	payload, b, err := encodeModel(model)
	if err != nil {
		return nil, err
	}
	return mountDescriptor(opts, payload, b)
}

func mountDescriptor(opts Options, payload []byte, b binding) (*Session, error) {
	path := opts.LibraryPath
	if path == "" {
		path = DefaultLibraryPath()
	}
	d, err := openDriver(path, payload)
	if err != nil {
		return nil, err
	}
	s := &Session{d: d, binding: b}
	runtime.SetFinalizer(s, func(s *Session) { _ = s.Close() })
	return s, nil
}

var errUnsupported = fmt.Errorf("nativeopencl: requires cgo on Linux amd64, Windows amd64/arm64, or Android 386, amd64, or arm64")
var errClosed = fmt.Errorf("nativeopencl: session is closed")

// Version reports the mounted library version, or "" for a closed session.
func (s *Session) Version() string {
	if s == nil {
		return ""
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.d == nil {
		return ""
	}
	return s.d.version()
}

// Identity reports the native OpenCL GPU and active arithmetic precision.
func (s *Session) Identity() string {
	if s == nil {
		return ""
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.d == nil {
		return ""
	}
	return s.d.identity()
}

func encodeTensor(e *encoder, t *core.Tensor[float32]) {
	if t == nil || len(t.Shape) < 1 || len(t.Shape) > 5 {
		e.fail("tensor rank must be 1..5")
		return
	}
	if n := count(t.Shape...); n == 0 || n != len(t.Data) {
		e.fail("tensor shape/data length mismatch or invalid dimensions")
		return
	}
	e.ints(len(t.Shape))
	e.ints(t.Shape...)
	e.put(t.Data)
}

func readVector[T any](r *bytes.Reader) ([]T, error) {
	var n int32
	var zero T
	size := binary.Size(zero)
	if size <= 0 {
		return nil, fmt.Errorf("nativeopencl: invalid vector type")
	}
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil || n < 0 || int(n) > r.Len()/size {
		return nil, fmt.Errorf("nativeopencl: invalid vector length")
	}
	v := make([]T, n)
	if err := binary.Read(r, binary.LittleEndian, v); err != nil {
		return nil, err
	}
	return v, nil
}

func decodeTensor(r *bytes.Reader, allowEmpty bool) (*core.Tensor[float32], error) {
	var rank int32
	if err := binary.Read(r, binary.LittleEndian, &rank); err != nil || rank < 1 || rank > 5 {
		return nil, fmt.Errorf("nativeopencl: invalid output rank")
	}
	shape := make([]int, rank)
	n := 1
	for i := range shape {
		var d int32
		if err := binary.Read(r, binary.LittleEndian, &d); err != nil || d < 0 ||
			(d == 0 && !allowEmpty) || d > maxElements || (d > 0 && n > maxElements/int(d)) {
			return nil, fmt.Errorf("nativeopencl: invalid output shape")
		}
		shape[i] = int(d)
		n *= int(d)
	}
	data, err := readVector[float32](r)
	if err != nil || len(data) != n {
		return nil, fmt.Errorf("nativeopencl: invalid output data")
	}
	return &core.Tensor[float32]{Shape: shape, Data: data}, nil
}

// Forward runs the mounted model and returns an owned Float32 output.
func (s *Session) Forward(input *core.Tensor[float32]) (*core.Tensor[float32], error) {
	if s == nil {
		return nil, errClosed
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.d == nil {
		return nil, errClosed
	}
	var e encoder
	encodeTensor(&e, input)
	if e.err != nil {
		return nil, e.err
	}
	p, err := s.d.forward(e.Bytes())
	if err != nil {
		return nil, err
	}
	r := bytes.NewReader(p)
	out, err := decodeTensor(r, false)
	if err == nil && r.Len() != 0 {
		return nil, fmt.Errorf("nativeopencl: trailing output data")
	}
	return out, err
}

func isFinite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }
func validMode(mode int) bool { return mode >= 0 && mode <= 33 }

// TrainMSE runs one native update (one tick for a Stack Step mode). Grid mesh
// modes may pass a tick count. Line flights and proxy state persist in Session.
// A native training error does not promise rollback.
func (s *Session) TrainMSE(input, target *core.Tensor[float32], mode parallel.TrainMode, lr float64, ticks ...int) (float64, error) {
	if s == nil {
		return 0, errClosed
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.d == nil {
		return 0, errClosed
	}
	n := 1
	if len(ticks) > 1 {
		return 0, fmt.Errorf("nativeopencl: at most one tick count")
	}
	if len(ticks) == 1 {
		n = ticks[0]
	}
	if !validMode(int(mode)) || !isFinite(lr) || n < 1 || n > 4096 {
		return 0, fmt.Errorf("nativeopencl: invalid mode, rate, or tick count")
	}
	var e encoder
	encodeTensor(&e, input)
	encodeTensor(&e, target)
	if e.err != nil {
		return 0, e.err
	}
	return s.d.train(int(mode), lr, n, e.Bytes())
}

// SyncCams applies native CamSync but does not copy weights into Go.
func (s *Session) SyncCams(when parallel.SyncWhen) error {
	if s == nil {
		return errClosed
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.d == nil {
		return errClosed
	}
	if int(when) < 0 || int(when) > 3 {
		return fmt.Errorf("nativeopencl: invalid sync event")
	}
	return s.d.sync(int(when))
}

// Close releases the native model and library handle. It is idempotent.
func (s *Session) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.d != nil {
		s.d.close()
		s.d = nil
		s.binding = binding{}
	}
	runtime.SetFinalizer(s, nil)
	return nil
}
