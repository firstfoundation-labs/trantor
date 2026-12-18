//go:build !(cuda && cgo)

package compute

func compilePTXViaNVRTC(src []byte, arch string) ([]byte, error) {
	return nil, errNVRTCUnavailable
}

func compileHeaderlessCubinViaNVRTC(src []byte, arch string, flags []string) ([]byte, []byte, string, error) {
	if err := ValidateHeaderlessCUDA(src); err != nil {
		return nil, nil, "", err
	}
	return nil, nil, "", errNVRTCUnavailable
}
