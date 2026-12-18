package enginekit

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"strings"
	"unicode/utf16"
)

// CanonicalReceiptSchemaV2 identifies the language-independent RFC 8785 JCS receipt hashing scheme.
const CanonicalReceiptSchemaV2 = "trantor.engine.receipt/v2"

// CanonicalizeJSON transforms arbitrary valid JSON into RFC 8785 (JCS) canonical form:
// UTF-16 code-unit sorted object keys, no insignificant whitespace, standard JSON string escaping
// (without HTML escaping of '<', '>', '&'), and ES2015/RFC 8785 number serialization.
func CanonicalizeJSON(raw []byte) ([]byte, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, fmt.Errorf("receipt_jcs: invalid json: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return nil, errors.New("receipt_jcs: trailing json content")
	}
	var buf bytes.Buffer
	if err := writeJCSValue(&buf, v); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// ComputeCanonicalJSONDigest returns "sha256:<hex>" over the RFC 8785 canonicalized JSON.
func ComputeCanonicalJSONDigest(raw []byte) (string, error) {
	canon, err := CanonicalizeJSON(raw)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(canon)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

// ComputeBundleReceiptHashV2 clears ReceiptHash, marshals the receipt, canonicalizes via RFC 8785 JCS,
// and returns "sha256:<hex>".
func ComputeBundleReceiptHashV2(r BundleReceipt) (string, error) {
	r.ReceiptHash = ""
	raw, err := json.Marshal(r)
	if err != nil {
		return "", err
	}
	return ComputeCanonicalJSONDigest(raw)
}

// VerifyReceiptChainV2 validates monotonic sequence numbers, prev-hash linkage, and RFC 8785 JCS v2 hashes.
func VerifyReceiptChainV2(receipts []BundleReceipt) error {
	for i, r := range receipts {
		if r.Seq == 0 {
			return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain_v2", Err: fmt.Errorf("receipt[%d] has invalid seq 0", i)}
		}
		if i == 0 {
			if r.Seq == 1 && r.PrevReceiptHash != "" {
				return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain_v2", Err: fmt.Errorf("genesis receipt[0] has non-empty prev_receipt_hash %q", r.PrevReceiptHash)}
			}
		} else {
			prev := receipts[i-1]
			if r.Seq != prev.Seq+1 {
				return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain_v2", Err: fmt.Errorf("receipt[%d] seq %d != prev seq+1 (%d)", i, r.Seq, prev.Seq+1)}
			}
			if r.PrevReceiptHash != prev.ReceiptHash {
				return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain_v2", Err: fmt.Errorf("receipt[%d] prev_receipt_hash %q != prev receipt_hash %q", i, r.PrevReceiptHash, prev.ReceiptHash)}
			}
		}
		if r.ReceiptHash == "" {
			return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain_v2", Err: fmt.Errorf("receipt[%d] missing receipt_hash", i)}
		}
		expected, err := ComputeBundleReceiptHashV2(r)
		if err != nil {
			return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain_v2", Err: fmt.Errorf("receipt[%d] canonical hash: %w", i, err)}
		}
		if r.ReceiptHash != expected {
			return &Error{Code: CodeInvalid, Op: "bundle.receipt_chain_v2", Err: fmt.Errorf("receipt[%d] hash mismatch: got %s want %s", i, r.ReceiptHash, expected)}
		}
	}
	return nil
}

func writeJCSValue(buf *bytes.Buffer, v any) error {
	switch val := v.(type) {
	case nil:
		buf.WriteString("null")
	case bool:
		if val {
			buf.WriteString("true")
		} else {
			buf.WriteString("false")
		}
	case string:
		writeJCSString(buf, val)
	case json.Number:
		s, err := formatJCSNumber(val.String())
		if err != nil {
			return err
		}
		buf.WriteString(s)
	case float64:
		s, err := formatJCSFloat(val)
		if err != nil {
			return err
		}
		buf.WriteString(s)
	case []any:
		buf.WriteByte('[')
		for i, item := range val {
			if i > 0 {
				buf.WriteByte(',')
			}
			if err := writeJCSValue(buf, item); err != nil {
				return err
			}
		}
		buf.WriteByte(']')
	case map[string]any:
		keys := make([]string, 0, len(val))
		for k := range val {
			keys = append(keys, k)
		}
		sort.Slice(keys, func(i, j int) bool {
			return compareUTF16(keys[i], keys[j]) < 0
		})
		buf.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				buf.WriteByte(',')
			}
			writeJCSString(buf, k)
			buf.WriteByte(':')
			if err := writeJCSValue(buf, val[k]); err != nil {
				return err
			}
		}
		buf.WriteByte('}')
	default:
		return fmt.Errorf("receipt_jcs: unsupported json value type %T", v)
	}
	return nil
}

func compareUTF16(a, b string) int {
	ua := utf16.Encode([]rune(a))
	ub := utf16.Encode([]rune(b))
	n := len(ua)
	if len(ub) < n {
		n = len(ub)
	}
	for i := 0; i < n; i++ {
		if ua[i] < ub[i] {
			return -1
		}
		if ua[i] > ub[i] {
			return 1
		}
	}
	if len(ua) < len(ub) {
		return -1
	}
	if len(ua) > len(ub) {
		return 1
	}
	return 0
}

func writeJCSString(buf *bytes.Buffer, s string) {
	buf.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			buf.WriteString(`\"`)
		case '\\':
			buf.WriteString(`\\`)
		case '\b':
			buf.WriteString(`\b`)
		case '\f':
			buf.WriteString(`\f`)
		case '\n':
			buf.WriteString(`\n`)
		case '\r':
			buf.WriteString(`\r`)
		case '\t':
			buf.WriteString(`\t`)
		default:
			if r < 0x20 {
				fmt.Fprintf(buf, `\u%04x`, r)
			} else {
				buf.WriteRune(r)
			}
		}
	}
	buf.WriteByte('"')
}

func formatJCSNumber(raw string) (string, error) {
	f, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return "", fmt.Errorf("receipt_jcs: invalid number %q: %w", raw, err)
	}
	return formatJCSFloat(f)
}

func formatJCSFloat(f float64) (string, error) {
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return "", fmt.Errorf("receipt_jcs: non-finite number %v", f)
	}
	if f == 0 {
		return "0", nil
	}
	neg := f < 0
	abs := math.Abs(f)
	if abs >= 1e-6 && abs < 1e21 {
		s := strconv.FormatFloat(f, 'f', -1, 64)
		return s, nil
	}
	s := strconv.FormatFloat(f, 'e', -1, 64)
	idx := strings.IndexByte(s, 'e')
	if idx < 0 {
		return s, nil
	}
	mant := s[:idx]
	expStr := s[idx+1:]
	sign := ""
	if strings.HasPrefix(expStr, "+") {
		sign = "+"
		expStr = expStr[1:]
	} else if strings.HasPrefix(expStr, "-") {
		sign = "-"
		expStr = expStr[1:]
	}
	expStr = strings.TrimLeft(expStr, "0")
	if expStr == "" {
		expStr = "0"
	}
	if neg && !strings.HasPrefix(mant, "-") {
		mant = "-" + mant
	}
	return mant + "e" + sign + expStr, nil
}
