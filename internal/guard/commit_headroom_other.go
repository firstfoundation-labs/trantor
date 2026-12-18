//go:build !windows

package guard

func systemCommitHeadroom() (CommitHeadroomSnapshot, error) {
	return CommitHeadroomSnapshot{Supported: false}, nil
}
