package graphswapc

import (
	"errors"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/compute/graphswap"
)

var (
	ErrEpochRCUUnknownBucket = graphswap.ErrEpochRCUUnknownBucket
	ErrEpochRCUDriverNil     = graphswap.ErrEpochRCUDriverNil
	ErrLKGNotRecorded        = errors.New("graphswapc: no LKG spec recorded for slot")
)

type EpochKernelNodeParams = graphswap.EpochKernelNodeParams
type EpochRCUDriver = graphswap.EpochRCUDriver
type EpochLaunchReceipt = graphswap.EpochLaunchReceipt
type EpochRCURing = graphswap.EpochRCURing

func NewEpochRCURing(driver EpochRCUDriver, buckets []int) (*EpochRCURing, error) {
	return graphswap.NewEpochRCURing(driver, buckets)
}

type LKGEpochController struct {
	ring *EpochRCURing
	mu   sync.RWMutex
	lkg  map[int]EpochKernelNodeParams
}

func NewLKGEpochController(driver EpochRCUDriver, buckets []int) (*LKGEpochController, error) {
	ring, err := NewEpochRCURing(driver, buckets)
	if err != nil {
		return nil, err
	}
	return &LKGEpochController{
		ring: ring,
		lkg:  make(map[int]EpochKernelNodeParams),
	}, nil
}

func (c *LKGEpochController) Ring() *EpochRCURing {
	return c.ring
}

func (c *LKGEpochController) RecordLKG(params EpochKernelNodeParams) uint64 {
	c.mu.Lock()
	c.lkg[params.Slot] = params
	c.mu.Unlock()
	return c.ring.Publish(params)
}

func (c *LKGEpochController) PublishNext(params EpochKernelNodeParams) uint64 {
	return c.ring.Publish(params)
}

func (c *LKGEpochController) TouchAndLaunch(bucket int, stream uintptr) (EpochLaunchReceipt, error) {
	return c.ring.TouchAndLaunch(bucket, stream)
}

func (c *LKGEpochController) RollbackLKG(slot, bucket int, stream uintptr) (EpochLaunchReceipt, time.Duration, error) {
	start := time.Now()
	c.mu.RLock()
	params, ok := c.lkg[slot]
	c.mu.RUnlock()
	if !ok {
		return EpochLaunchReceipt{}, time.Since(start), ErrLKGNotRecorded
	}
	c.ring.Publish(params)
	rec, err := c.ring.TouchAndLaunch(bucket, stream)
	return rec, time.Since(start), err
}
