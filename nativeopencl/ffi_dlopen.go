//go:build cgo && ((linux && amd64) || (android && (386 || amd64 || arm64)))

package nativeopencl

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Keep sibling runtimes' shared C/C++ symbol names local where the loader
// supports it. Android's bionic does not define RTLD_DEEPBIND.
#ifndef RTLD_DEEPBIND
#define RTLD_DEEPBIND 0
#endif

// Model ABI v1 from welvet.opencl/include/welvet_c.h. Keep these declarations
// local so the Go package builds without native SDK headers or link-time libs.
typedef struct { int32_t code; char message[256]; } opencl_status;
typedef struct { uint8_t *data; size_t size; } opencl_blob;
typedef struct welvet_model_session opencl_session;

typedef struct {
	void *handle;
	int32_t (*abi_version)(void);
	const char *(*version)(void);
	const char *(*identity)(void);
	opencl_status (*mount)(const uint8_t *, size_t, opencl_session **);
	opencl_status (*forward)(opencl_session *, const uint8_t *, size_t, opencl_blob *);
	opencl_status (*train)(opencl_session *, int32_t, double, int32_t, const uint8_t *, size_t, double *);
	opencl_status (*export_weights)(opencl_session *, opencl_blob *);
	opencl_status (*sync)(opencl_session *, int32_t);
	void (*release)(opencl_session *);
	void (*free_blob)(opencl_blob *);
	opencl_status (*forward_pair)(opencl_session *, const uint8_t *, size_t, opencl_blob *);
	opencl_status (*backward)(opencl_session *, const uint8_t *, size_t, opencl_blob *);
	opencl_status (*apply_sgd)(opencl_session *, double, const uint8_t *, size_t);
	opencl_status (*dense_proxy)(opencl_session *, int32_t, const uint8_t *, size_t, opencl_blob *);
	opencl_status (*train_credit)(opencl_session *, int32_t, double, const uint8_t *, size_t);
} opencl_lib;

static void opencl_close(opencl_lib *lib) {
	if (lib->handle) dlclose(lib->handle);
	free(lib);
}

static opencl_lib *opencl_open(const char *path, char *message, size_t capacity) {
	opencl_lib *lib = calloc(1, sizeof(*lib));
	if (!lib) {
		snprintf(message, capacity, "out of memory");
		return NULL;
	}
	lib->handle = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
	if (!lib->handle) {
		const char *err = dlerror();
		snprintf(message, capacity, "%s", err ? err : "dlopen failed");
		goto fail;
	}
#define OPTIONAL(field, symbol) lib->field = (__typeof__(lib->field))dlsym(lib->handle, symbol)
#define REQUIRED(field, symbol) do { \
	OPTIONAL(field, symbol); \
	if (!lib->field) { \
		snprintf(message, capacity, "missing symbol: %s", symbol); \
		goto fail; \
	} \
} while (0)
	REQUIRED(abi_version, "welvet_model_abi_version");
	int32_t version = lib->abi_version();
	if (version != 1) {
		snprintf(message, capacity, "unsupported OpenCL model ABI %d (want 1)", (int)version);
		goto fail;
	}
	REQUIRED(version, "welvet_version");
	REQUIRED(identity, "welvet_runtime_identity");
	REQUIRED(mount, "welvet_model_mount");
	REQUIRED(forward, "welvet_model_forward");
	REQUIRED(train, "welvet_model_train_mse");
	REQUIRED(export_weights, "welvet_model_export_weights");
	REQUIRED(sync, "welvet_model_sync");
	REQUIRED(release, "welvet_model_release");
	REQUIRED(free_blob, "welvet_opencl_blob_free");
	OPTIONAL(forward_pair, "welvet_model_forward_pair");
	OPTIONAL(backward, "welvet_model_backward");
	OPTIONAL(apply_sgd, "welvet_model_apply_sgd");
	OPTIONAL(dense_proxy, "welvet_model_dense_proxy");
	OPTIONAL(train_credit, "welvet_model_train_credit");
#undef REQUIRED
#undef OPTIONAL
	return lib;
fail:
	opencl_close(lib);
	return NULL;
}

static opencl_status opencl_mount(opencl_lib *lib, const uint8_t *p, size_t n, opencl_session **s) {
	// Mount initializes the native GPU and returns its native status on failure.
	return lib->mount(p, n, s);
}
static opencl_status opencl_forward(opencl_lib *lib, opencl_session *s, const uint8_t *p, size_t n, opencl_blob *b) {
	return lib->forward(s, p, n, b);
}
static opencl_status opencl_train(opencl_lib *lib, opencl_session *s, int32_t mode, double lr, int32_t ticks, const uint8_t *p, size_t n, double *loss) {
	return lib->train(s, mode, lr, ticks, p, n, loss);
}
static opencl_status opencl_export(opencl_lib *lib, opencl_session *s, opencl_blob *b) {
	return lib->export_weights(s, b);
}
static opencl_status opencl_sync(opencl_lib *lib, opencl_session *s, int32_t event) {
	return lib->sync(s, event);
}
static void opencl_release(opencl_lib *lib, opencl_session *s) { lib->release(s); }
static void opencl_free_blob(opencl_lib *lib, opencl_blob *b) { lib->free_blob(b); }
static const char *opencl_version(opencl_lib *lib) { return lib->version(); }
static const char *opencl_identity(opencl_lib *lib) { return lib->identity(); }

typedef enum {
	segment_forward_pair,
	segment_backward,
	segment_sgd,
	segment_dense_proxy,
	segment_train_credit
} opencl_segment_op;

static opencl_status opencl_segment(opencl_lib *lib, opencl_session *s, opencl_segment_op op, int32_t mode, double lr, const uint8_t *p, size_t n, opencl_blob *b) {
	const char *symbol;
	switch (op) {
	case segment_forward_pair:
		if (lib->forward_pair) return lib->forward_pair(s, p, n, b);
		symbol = "welvet_model_forward_pair";
		break;
	case segment_backward:
		if (lib->backward) return lib->backward(s, p, n, b);
		symbol = "welvet_model_backward";
		break;
	case segment_sgd:
		if (lib->apply_sgd) return lib->apply_sgd(s, lr, p, n);
		symbol = "welvet_model_apply_sgd";
		break;
	case segment_dense_proxy:
		if (lib->dense_proxy) return lib->dense_proxy(s, mode, p, n, b);
		symbol = "welvet_model_dense_proxy";
		break;
	case segment_train_credit:
		if (lib->train_credit) return lib->train_credit(s, mode, lr, p, n);
		symbol = "welvet_model_train_credit";
		break;
	default: {
		opencl_status invalid = {1, "invalid OpenCL segment operation"};
		return invalid;
	}
	}
	opencl_status unsupported = {2, {0}};
	snprintf(unsupported.message, sizeof(unsupported.message), "missing OpenCL segment ABI symbol: %s", symbol);
	return unsupported;
}
*/
import "C"

import (
	"fmt"
	"strings"
	"unsafe"
)

const supported = true

type nativeDriver struct {
	lib     *C.opencl_lib
	session *C.opencl_session
}

func openLibrary(path string) (*C.opencl_lib, error) {
	if strings.IndexByte(path, 0) >= 0 {
		return nil, fmt.Errorf("nativeopencl: library path contains a NUL byte")
	}
	p := C.CString(path)
	defer C.free(unsafe.Pointer(p))
	var message [1024]C.char
	lib := C.opencl_open(p, &message[0], C.size_t(len(message)))
	if lib == nil {
		return nil, fmt.Errorf("nativeopencl: load %q: %s", path, C.GoString(&message[0]))
	}
	return lib, nil
}

func libraryOnLoaderPath(path string) bool {
	lib, err := openLibrary(path)
	if err != nil {
		return false
	}
	C.opencl_close(lib)
	return true
}

func openDriver(path string, payload []byte) (driver, error) {
	lib, err := openLibrary(path)
	if err != nil {
		return nil, err
	}
	var session *C.opencl_session
	err = nativeError(C.opencl_mount(lib, bytePtr(payload), C.size_t(len(payload)), &session))
	if err != nil || session == nil {
		if session != nil {
			C.opencl_release(lib, session)
		}
		C.opencl_close(lib)
		if err == nil {
			err = fmt.Errorf("nativeopencl: mount returned no session")
		}
		return nil, err
	}
	return &nativeDriver{lib: lib, session: session}, nil
}

func bytePtr(p []byte) *C.uint8_t { return (*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(p))) }

func nativeError(s C.opencl_status) error {
	if s.code == 0 {
		return nil
	}
	n := C.strnlen(&s.message[0], C.size_t(len(s.message)))
	return &NativeError{Code: int(s.code), Message: C.GoStringN(&s.message[0], C.int(n))}
}

func (d *nativeDriver) blob(b *C.opencl_blob, status C.opencl_status) ([]byte, error) {
	if b.data != nil {
		defer C.opencl_free_blob(d.lib, b)
	}
	if err := nativeError(status); err != nil {
		return nil, err
	}
	if b.size > 1<<30 || b.size != 0 && b.data == nil {
		return nil, fmt.Errorf("nativeopencl: invalid result blob")
	}
	return C.GoBytes(unsafe.Pointer(b.data), C.int(b.size)), nil
}

func (d *nativeDriver) forward(p []byte) ([]byte, error) {
	var b C.opencl_blob
	status := C.opencl_forward(d.lib, d.session, bytePtr(p), C.size_t(len(p)), &b)
	return d.blob(&b, status)
}

func (d *nativeDriver) segment(op segmentOp, mode int, lr float64, p []byte) ([]byte, error) {
	var nativeOp C.opencl_segment_op
	switch op {
	case forwardPair:
		nativeOp = C.segment_forward_pair
	case backward:
		nativeOp = C.segment_backward
	case applySGD:
		nativeOp = C.segment_sgd
	case denseProxy:
		nativeOp = C.segment_dense_proxy
	case trainCredit:
		nativeOp = C.segment_train_credit
	default:
		return nil, fmt.Errorf("nativeopencl: unknown segment operation %d", op)
	}
	var b C.opencl_blob
	status := C.opencl_segment(d.lib, d.session, nativeOp, C.int32_t(mode), C.double(lr), bytePtr(p), C.size_t(len(p)), &b)
	return d.blob(&b, status)
}

func (d *nativeDriver) train(mode int, lr float64, ticks int, p []byte) (float64, error) {
	var loss C.double
	status := C.opencl_train(d.lib, d.session, C.int32_t(mode), C.double(lr), C.int32_t(ticks), bytePtr(p), C.size_t(len(p)), &loss)
	return float64(loss), nativeError(status)
}

func (d *nativeDriver) export() ([]byte, error) {
	var b C.opencl_blob
	status := C.opencl_export(d.lib, d.session, &b)
	return d.blob(&b, status)
}

func (d *nativeDriver) sync(event int) error {
	return nativeError(C.opencl_sync(d.lib, d.session, C.int32_t(event)))
}

func (d *nativeDriver) version() string  { return C.GoString(C.opencl_version(d.lib)) }
func (d *nativeDriver) identity() string { return C.GoString(C.opencl_identity(d.lib)) }
func (d *nativeDriver) close() {
	C.opencl_release(d.lib, d.session)
	C.opencl_close(d.lib)
}
