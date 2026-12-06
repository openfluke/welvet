package nativeopencl

import (
	"bytes"
	"fmt"

	"github.com/openfluke/welvet/core"
)

type segmentOp uint8

const (
	forwardPair segmentOp = iota
	backward
	applySGD
	denseProxy
	trainCredit
)

func (s *Session) segment(op segmentOp, mode int, lr float64, e *encoder) ([]byte, error) {
	if s == nil {
		return nil, errClosed
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.d == nil {
		return nil, errClosed
	}
	if e.err != nil {
		return nil, e.err
	}
	return s.d.segment(op, mode, lr, e.Bytes())
}

func (s *Session) segmentPair(op segmentOp, x, gradOut *core.Tensor[float32]) (*core.Tensor[float32], *core.Tensor[float32], error) {
	var e encoder
	encodeTensor(&e, x)
	if op == backward {
		encodeTensor(&e, gradOut)
	}
	p, err := s.segment(op, 0, 0, &e)
	if err != nil {
		return nil, nil, err
	}
	r := bytes.NewReader(p)
	a, err := decodeTensor(r, true)
	if err != nil {
		return nil, nil, err
	}
	b, err := decodeTensor(r, true)
	if err != nil {
		return nil, nil, err
	}
	if r.Len() != 0 {
		return nil, nil, fmt.Errorf("nativeopencl: trailing segment result")
	}
	return a, b, nil
}

// ForwardPair returns the pre-activation and output of a mounted segment.
// The segment ABI supports native Stack and Parallel roots, not Grids.
func (s *Session) ForwardPair(x *core.Tensor[float32]) (*core.Tensor[float32], *core.Tensor[float32], error) {
	return s.segmentPair(forwardPair, x, nil)
}

// Backward recomputes the segment tape and returns dInput and dWeights for
// an incoming output gradient, without applying it to the weights.
func (s *Session) Backward(x, gradOut *core.Tensor[float32]) (*core.Tensor[float32], *core.Tensor[float32], error) {
	return s.segmentPair(backward, x, gradOut)
}

// ApplySGD updates the mounted segment's parameters. Call SyncToGo to copy
// them into the original Go model.
func (s *Session) ApplySGD(dw *core.Tensor[float32], lr float64) error {
	if s == nil {
		return errClosed
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.d == nil {
		return errClosed
	}
	if !isFinite(lr) {
		return fmt.Errorf("nativeopencl: invalid SGD rate")
	}
	if dw == nil || len(dw.Data) == 0 {
		return nil
	}
	var e encoder
	encodeTensor(&e, dw)
	if e.err != nil {
		return e.err
	}
	_, err := s.d.segment(applySGD, 0, lr, e.Bytes())
	return err
}

func creditInput(x, gy, pre *core.Tensor[float32]) *encoder {
	var e encoder
	encodeTensor(&e, x)
	encodeTensor(&e, gy)
	e.ints(flag(pre != nil))
	if pre != nil {
		encodeTensor(&e, pre)
	}
	return &e
}

func (s *Session) denseProxy(x, gy, pre *core.Tensor[float32], kind int) (*core.Tensor[float32], error) {
	if kind < 0 || kind > 1 {
		return nil, fmt.Errorf("nativeopencl: invalid Dense proxy kind")
	}
	p, err := s.segment(denseProxy, kind, 0, creditInput(x, gy, pre))
	if err != nil {
		return nil, err
	}
	r := bytes.NewReader(p)
	out, err := decodeTensor(r, true)
	if err == nil && r.Len() != 0 {
		return nil, fmt.Errorf("nativeopencl: trailing Dense proxy result")
	}
	return out, err
}

func (s *Session) trainCredit(x, gy, pre *core.Tensor[float32], mode int, lr float64) error {
	if !validMode(mode) || !isFinite(lr) {
		return fmt.Errorf("nativeopencl: invalid credit mode or rate")
	}
	_, err := s.segment(trainCredit, mode, lr, creditInput(x, gy, pre))
	return err
}
