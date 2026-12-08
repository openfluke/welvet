//go:build !(cgo && (((linux && amd64) || (android && (386 || amd64 || arm64))) || (windows && (amd64 || arm64))))

package nativeopencl

const supported = false

func libraryOnLoaderPath(string) bool { return false }

func openDriver(path string, payload []byte) (driver, error) {
	return nil, errUnsupported
}
