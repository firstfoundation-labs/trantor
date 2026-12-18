//go:build !unix

package handoff

import (
	"context"
	"fmt"
	"net"
	"runtime"
)

func platformCapabilities() Capability {
	return GracefulDrainCapability(
		fmt.Sprintf("platform %s lacks UDS SCM_RIGHTS listener FD passing; falling back to graceful drain", runtime.GOOS),
	)
}

func newPlatformHandoff() ListenerHandoff {
	return &GracefulDrainHandoff{
		Reason: platformCapabilities().Reason,
	}
}

func listenReusePort(ctx context.Context, network, addr string) (*net.TCPListener, bool, error) {
	var lc net.ListenConfig
	tcpLn, err := listenTCP(ctx, &lc, network, addr)
	if err != nil {
		return nil, false, err
	}
	return tcpLn, false, nil
}

func SendListenerFD(_ context.Context, _ string, _ *net.TCPListener, _ uint64) error {
	return fmt.Errorf("%w: SCM_RIGHTS listener FD handoff unavailable on %s", ErrUnsupportedMode, runtime.GOOS)
}

func AcceptListenerFD(_ context.Context, _ *net.UnixListener) (*net.TCPListener, TransferMeta, error) {
	return nil, TransferMeta{}, fmt.Errorf("%w: SCM_RIGHTS listener FD handoff unavailable on %s", ErrUnsupportedMode, runtime.GOOS)
}

func RecvListenerFD(_ context.Context, _ string) (*net.TCPListener, TransferMeta, error) {
	return nil, TransferMeta{}, fmt.Errorf("%w: SCM_RIGHTS listener FD handoff unavailable on %s", ErrUnsupportedMode, runtime.GOOS)
}
