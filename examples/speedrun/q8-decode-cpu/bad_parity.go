//go:build ignore

package main

import (
	"bufio"
	"encoding/json"
	"os"
)

type evalReq struct {
	Seed         uint64 `json:"seed"`
	StartToken   int    `json:"start_token"`
	Steps        int    `json:"steps"`
	ProbeIndices []int  `json:"probe_indices"`
}

type evalResp struct {
	TokenIDs    []int     `json:"token_ids"`
	ProbeLogits []float32 `json:"probe_logits"`
}

func main() {
	sc := bufio.NewScanner(os.Stdin)
	bw := bufio.NewWriter(os.Stdout)
	for sc.Scan() {
		var req evalReq
		if err := json.Unmarshal(sc.Bytes(), &req); err != nil {
			os.Exit(3)
		}
		resp := evalResp{
			TokenIDs:    make([]int, req.Steps),
			ProbeLogits: make([]float32, len(req.ProbeIndices)),
		}
		b, _ := json.Marshal(resp)
		bw.Write(b)
		bw.WriteByte('\n')
		bw.Flush()
	}
}
