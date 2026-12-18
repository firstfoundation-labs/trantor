//go:build unix

package handoff

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"runtime"
	"strings"
	"syscall"
	"time"
)

func soReusePortOpt() (int, bool) {
	switch runtime.GOOS {
	case "linux":
		switch runtime.GOARCH {
		case "amd64", "arm64", "386", "arm", "riscv64", "ppc64", "ppc64le", "s390x", "loong64":
			return 0xf, true
		default:
			return 0, false
		}
	case "darwin", "freebsd", "openbsd", "netbsd", "dragonfly":
		return 0x0200, true
	default:
		return 0, false
	}
}

func platformCapabilities() Capability {
	_, reuseOK := soReusePortOpt()
	modes := []Mode{ModeSCMRights}
	if reuseOK {
		modes = append(modes, ModeReusePort)
	}
	modes = append(modes, ModeGracefulDrain)
	return Capability{
		Platform:       runtime.GOOS,
		SupportedModes: modes,
		PreferredMode:  ModeSCMRights,
		SCMRights:      true,
		ReusePort:      reuseOK,
		ZeroDropFD:     true,
		Reason:         "unix UDS SCM_RIGHTS listener FD handoff available",
	}
}

func newPlatformHandoff() ListenerHandoff {
	return &UnixFDHandoff{}
}

func listenReusePort(ctx context.Context, network, addr string) (*net.TCPListener, bool, error) {
	opt, reuseOK := soReusePortOpt()
	var lc net.ListenConfig
	if reuseOK {
		lc.Control = func(_, _ string, raw syscall.RawConn) error {
			var setErr error
			if err := raw.Control(func(fd uintptr) {
				setErr = syscall.SetsockoptInt(int(fd), syscall.SOL_SOCKET, opt, 1)
			}); err != nil {
				return err
			}
			return setErr
		}
	}
	tcpLn, err := listenTCP(ctx, &lc, network, addr)
	if err != nil {
		return nil, false, err
	}
	return tcpLn, reuseOK, nil
}

type UnixFDHandoff struct {
	DefaultDrainTimeout time.Duration
	Clock               func() time.Time
	epochTracker
}

func (h *UnixFDHandoff) Capabilities() Capability {
	return platformCapabilities()
}

func (h *UnixFDHandoff) Handoff(ctx context.Context, req Request) (HandoffReceipt, error) {
	if ctx == nil {
		return HandoffReceipt{}, fmt.Errorf("%w: nil context", ErrInvalidConfig)
	}
	if req.Listener == nil {
		return HandoffReceipt{}, ErrNilListener
	}
	if strings.TrimSpace(req.SocketPath) == "" {
		return HandoffReceipt{}, fmt.Errorf("%w: socket path required for SCM_RIGHTS handoff", ErrInvalidConfig)
	}
	epoch, err := h.nextEpoch(req.Epoch)
	if err != nil {
		return HandoffReceipt{}, err
	}
	drainTimeout := resolveDrainTimeout(req.DrainTimeout, h.DefaultDrainTimeout)
	startedAt := nowUTC(h.Clock)
	inFlightBefore := sampleInFlight(req.InFlight)

	if err := SendListenerFD(ctx, req.SocketPath, req.Listener, epoch); err != nil {
		return HandoffReceipt{}, err
	}
	return drainAndSeal(ctx, req, epoch, ModeSCMRights, h.Capabilities(), true, startedAt, inFlightBefore, drainTimeout, h.Clock)
}

func SendListenerFD(ctx context.Context, socketPath string, ln *net.TCPListener, epoch uint64) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", ErrInvalidConfig)
	}
	if ln == nil {
		return ErrNilListener
	}
	if strings.TrimSpace(socketPath) == "" {
		return fmt.Errorf("%w: empty socket path", ErrInvalidConfig)
	}

	f, err := ln.File()
	if err != nil {
		return err
	}
	defer f.Close()

	var d net.Dialer
	rawConn, err := d.DialContext(ctx, "unix", socketPath)
	if err != nil {
		return err
	}
	defer rawConn.Close()

	uc, ok := rawConn.(*net.UnixConn)
	if !ok {
		return fmt.Errorf("%w: expected *net.UnixConn", ErrInvalidConfig)
	}
	if deadline, hasDeadline := ctx.Deadline(); hasDeadline {
		_ = uc.SetDeadline(deadline)
	}

	meta, err := json.Marshal(TransferMeta{
		Epoch: epoch,
		Addr:  ln.Addr().String(),
	})
	if err != nil {
		return err
	}
	var hdr [4]byte
	binary.LittleEndian.PutUint32(hdr[:], uint32(len(meta)))
	rights := syscall.UnixRights(int(f.Fd()))
	n, oobn, err := uc.WriteMsgUnix(hdr[:], rights, nil)
	if err != nil {
		return err
	}
	if n != len(hdr) || oobn != len(rights) {
		return fmt.Errorf("deploykit/handoff: short SCM_RIGHTS write (%d/%d)", n, oobn)
	}
	if len(meta) > 0 {
		if _, err := uc.Write(meta); err != nil {
			return err
		}
	}
	var ack [1]byte
	if _, err := io.ReadFull(uc, ack[:]); err != nil {
		return fmt.Errorf("deploykit/handoff: awaiting receiver ack: %w", err)
	}
	if ack[0] != 1 {
		return fmt.Errorf("deploykit/handoff: unexpected receiver ack %d", ack[0])
	}
	return nil
}

func AcceptListenerFD(ctx context.Context, uln *net.UnixListener) (*net.TCPListener, TransferMeta, error) {
	if ctx == nil {
		return nil, TransferMeta{}, fmt.Errorf("%w: nil context", ErrInvalidConfig)
	}
	if uln == nil {
		return nil, TransferMeta{}, fmt.Errorf("%w: nil unix listener", ErrInvalidConfig)
	}

	done := make(chan struct{})
	go func() {
		select {
		case <-ctx.Done():
			_ = uln.SetDeadline(time.Now())
		case <-done:
		}
	}()
	if deadline, hasDeadline := ctx.Deadline(); hasDeadline {
		_ = uln.SetDeadline(deadline)
	}

	uc, err := uln.AcceptUnix()
	close(done)
	if err != nil {
		if ctx.Err() != nil {
			return nil, TransferMeta{}, ctx.Err()
		}
		return nil, TransferMeta{}, err
	}
	defer uc.Close()

	if deadline, hasDeadline := ctx.Deadline(); hasDeadline {
		_ = uc.SetDeadline(deadline)
	}

	var hdr [4]byte
	oob := make([]byte, syscall.CmsgSpace(4))
	n, oobn, _, _, err := uc.ReadMsgUnix(hdr[:], oob)
	if err != nil {
		return nil, TransferMeta{}, err
	}
	if n != len(hdr) {
		return nil, TransferMeta{}, fmt.Errorf("deploykit/handoff: short SCM_RIGHTS header %d", n)
	}
	scms, err := syscall.ParseSocketControlMessage(oob[:oobn])
	if err != nil {
		return nil, TransferMeta{}, err
	}
	fd := -1
	for _, scm := range scms {
		fds, perr := syscall.ParseUnixRights(&scm)
		if perr == nil && len(fds) > 0 {
			fd = fds[0]
			for _, extra := range fds[1:] {
				_ = syscall.Close(extra)
			}
			break
		}
	}
	if fd < 0 {
		return nil, TransferMeta{}, errors.New("deploykit/handoff: missing SCM_RIGHTS fd")
	}

	metaLen := int(binary.LittleEndian.Uint32(hdr[:]))
	if metaLen > 64*1024 {
		_ = syscall.Close(fd)
		return nil, TransferMeta{}, fmt.Errorf("deploykit/handoff: metadata length %d exceeds limit", metaLen)
	}
	var meta TransferMeta
	if metaLen > 0 {
		buf := make([]byte, metaLen)
		if _, err := io.ReadFull(uc, buf); err != nil {
			_ = syscall.Close(fd)
			return nil, TransferMeta{}, err
		}
		if err := json.Unmarshal(buf, &meta); err != nil {
			_ = syscall.Close(fd)
			return nil, TransferMeta{}, err
		}
	}

	file := os.NewFile(uintptr(fd), "deploykit-handoff-tcp-listener")
	if file == nil {
		_ = syscall.Close(fd)
		return nil, TransferMeta{}, errors.New("deploykit/handoff: failed to wrap received fd")
	}
	ln, err := net.FileListener(file)
	_ = file.Close()
	if err != nil {
		return nil, TransferMeta{}, err
	}
	tcpLn, ok := ln.(*net.TCPListener)
	if !ok {
		_ = ln.Close()
		return nil, TransferMeta{}, errors.New("deploykit/handoff: received fd is not a TCP listener")
	}
	if _, err := uc.Write([]byte{1}); err != nil {
		_ = tcpLn.Close()
		return nil, TransferMeta{}, err
	}
	return tcpLn, meta, nil
}

func RecvListenerFD(ctx context.Context, socketPath string) (*net.TCPListener, TransferMeta, error) {
	if ctx == nil {
		return nil, TransferMeta{}, fmt.Errorf("%w: nil context", ErrInvalidConfig)
	}
	if strings.TrimSpace(socketPath) == "" {
		return nil, TransferMeta{}, fmt.Errorf("%w: empty socket path", ErrInvalidConfig)
	}
	_ = os.Remove(socketPath)
	uln, err := net.ListenUnix("unix", &net.UnixAddr{Name: socketPath, Net: "unix"})
	if err != nil {
		return nil, TransferMeta{}, err
	}
	defer func() {
		_ = uln.Close()
		_ = os.Remove(socketPath)
	}()
	return AcceptListenerFD(ctx, uln)
}
