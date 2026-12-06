package nativeopencl

import (
	"bytes"
	"encoding/binary"
	"fmt"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/gdn"
	"github.com/openfluke/welvet/layers/mamba"
	"github.com/openfluke/welvet/quant"
	"github.com/openfluke/welvet/weights"
)

// StoreSnapshot preserves authoritative native bytes, scale, and Float64 bias.
type StoreSnapshot struct {
	DType      core.DType
	Rows, Cols int
	Scale      float32
	F32        []float32
	Native     []byte
	Bias       []float64
}

// ExtraSnapshot holds operation-specific weights outside weights.Store.
type ExtraSnapshot struct {
	Kind    int
	Weights []float32
}

// Snapshot owns a copy of the native model weights.
type Snapshot struct {
	Stores []StoreSnapshot
	Extras []ExtraSnapshot
}

func decodeSnapshot(p []byte) (Snapshot, error) {
	var out Snapshot
	r := bytes.NewReader(p)
	var magic uint32
	if err := binary.Read(r, binary.LittleEndian, &magic); err != nil || magic != snapshotMagic {
		return out, fmt.Errorf("nativeopencl: unsupported snapshot")
	}
	var n int32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil || n < 0 || n > 1<<16 {
		return out, fmt.Errorf("nativeopencl: invalid snapshot store count")
	}
	for range n {
		var h struct {
			DT, Rows, Cols int32
			Scale          float32
		}
		if err := binary.Read(r, binary.LittleEndian, &h); err != nil {
			return out, err
		}
		s := StoreSnapshot{DType: core.DType(h.DT), Rows: int(h.Rows), Cols: int(h.Cols), Scale: h.Scale}
		var err error
		if s.F32, err = readVector[float32](r); err != nil {
			return out, err
		}
		if s.Native, err = readVector[byte](r); err != nil {
			return out, err
		}
		if s.Bias, err = readVector[float64](r); err != nil {
			return out, err
		}
		out.Stores = append(out.Stores, s)
	}
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil || n < 0 || n > maxNodes {
		return out, fmt.Errorf("nativeopencl: invalid snapshot extra count")
	}
	for range n {
		var kind int32
		if err := binary.Read(r, binary.LittleEndian, &kind); err != nil {
			return out, err
		}
		v, err := readVector[float32](r)
		if err != nil {
			return out, err
		}
		out.Extras = append(out.Extras, ExtraSnapshot{Kind: int(kind), Weights: v})
	}
	if r.Len() != 0 {
		return out, fmt.Errorf("nativeopencl: trailing snapshot data")
	}
	return out, nil
}

func (s *Session) snapshot() (Snapshot, error) {
	if s.d == nil {
		return Snapshot{}, errClosed
	}
	p, err := s.d.export()
	if err != nil {
		return Snapshot{}, err
	}
	return decodeSnapshot(p)
}

// Weights returns a snapshot without changing the original Go model.
func (s *Session) Weights() (Snapshot, error) {
	if s == nil {
		return Snapshot{}, errClosed
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.snapshot()
}

// SyncToGo explicitly copies native parameters into the original Go model.
// All replacements are prepared before any mutation. The caller must not
// concurrently read or mutate the Go model during synchronization.
func (s *Session) SyncToGo() error {
	if s == nil {
		return errClosed
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	snap, err := s.snapshot()
	if err != nil {
		return err
	}
	if len(snap.Stores) != len(s.binding.stores) || len(snap.Extras) != len(s.binding.extras) {
		return fmt.Errorf("nativeopencl: mount/export binding mismatch")
	}
	fresh := make([]*weights.Store, len(snap.Stores))
	for i, v := range snap.Stores {
		old := s.binding.stores[i]
		if old.Rows != v.Rows || old.Cols != v.Cols || old.DType != v.DType ||
			old.Format != quant.FormatNone || !isFinite(float64(v.Scale)) {
			return fmt.Errorf("nativeopencl: incompatible snapshot store at index %d", i)
		}
		var init []float32
		if v.DType == core.DTypeFloat32 {
			if len(v.F32) != count(v.Rows, v.Cols) || len(v.Native) != 0 {
				return fmt.Errorf("nativeopencl: invalid Float32 snapshot store at index %d", i)
			}
			init = v.F32
		} else if len(v.F32) != 0 {
			return fmt.Errorf("nativeopencl: invalid native snapshot store at index %d", i)
		}
		f, err := weights.New(v.Rows, v.Cols, init, v.DType, quant.FormatNone)
		if err != nil {
			return err
		}
		if v.DType != core.DTypeFloat32 {
			if len(v.Native) != len(f.Native) {
				return fmt.Errorf("nativeopencl: invalid native snapshot store length at index %d", i)
			}
			f.Native = v.Native
		}
		f.Scale, f.Bias = v.Scale, v.Bias
		fresh[i] = f
	}
	extras := make([]func(), 0, len(snap.Extras))
	for i, op := range s.binding.extras {
		apply, err := prepareExtra(op, snap.Extras[i])
		if err != nil {
			return err
		}
		extras = append(extras, apply)
	}
	for i, f := range fresh {
		*s.binding.stores[i] = *f
	}
	for _, apply := range extras {
		apply()
	}
	return nil
}

func prepareExtra(op any, v ExtraSnapshot) (func(), error) {
	switch l := op.(type) {
	case *mamba.Layer:
		in, out := l.InProj, l.OutProj
		if in == nil || in.Weights == nil || out == nil || out.Weights == nil {
			return nil, fmt.Errorf("nativeopencl: Mamba projections changed since mount")
		}
		a, b := denseCount(in), denseCount(out)
		off := a + b
		if v.Kind != 18 || a == 0 || b == 0 || len(v.Weights) != off+len(l.ALog)+len(l.DSkip) {
			return nil, fmt.Errorf("nativeopencl: invalid Mamba snapshot")
		}
		return func() {
			copy(l.ALog, v.Weights[off:off+len(l.ALog)])
			copy(l.DSkip, v.Weights[off+len(l.ALog):])
		}, nil
	case *gdn.Layer:
		if v.Kind != 21 {
			return nil, fmt.Errorf("nativeopencl: invalid GDN snapshot kind")
		}
		rest := v.Weights
		blobs := []**quant.Blob{&l.InQKV, &l.InZ, &l.InB, &l.InA, &l.Out}
		fresh := make([]*quant.Blob, len(blobs))
		for i, bp := range blobs {
			b := *bp
			if b == nil || b.Format != quant.FormatNone {
				return nil, fmt.Errorf("nativeopencl: GDN projections changed since mount")
			}
			n := count(b.Rows, b.Cols)
			if n == 0 || n > len(rest) {
				return nil, fmt.Errorf("nativeopencl: invalid GDN projection snapshot")
			}
			var err error
			fresh[i], err = quant.Pack(quant.FormatNone, rest[:n], b.Rows, b.Cols)
			if err != nil {
				return nil, err
			}
			rest = rest[n:]
		}
		dst := [][]float32{l.ConvWeight, l.ALog, l.DtBias, l.NormGamma}
		src := make([][]float32, len(dst))
		for i, d := range dst {
			if len(d) > len(rest) {
				return nil, fmt.Errorf("nativeopencl: invalid GDN extra snapshot")
			}
			src[i], rest = rest[:len(d)], rest[len(d):]
		}
		if len(rest) != 0 {
			return nil, fmt.Errorf("nativeopencl: trailing GDN snapshot weights")
		}
		return func() {
			for i, bp := range blobs {
				*bp = fresh[i]
			}
			for i, d := range dst {
				copy(d, src[i])
			}
		}, nil
	default:
		return nil, fmt.Errorf("nativeopencl: unsupported extra binding %T", op)
	}
}
