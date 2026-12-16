// Package cli runs the closed-weight teachers through their vendors' command
// line tools, with every agent tool disabled: the teacher only reads the message
// and answers in the schema.
package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"time"

	"hallucination-judges/annotate/internal/annotation"
)

const callTimeout = 5 * time.Minute

// ErrQuota means the subscription's usage limit was reached, so retrying now is useless.
var ErrQuota = errors.New("usage limit reached")

// Config is a closed-weight teacher, stored in teachers/<name>.json.
type Config struct {
	Backend string `json:"backend"`
	Model   string `json:"model"`
	Effort  string `json:"effort"`
}

type output struct {
	stdout []byte
	stderr string
	err    error
}

func execute(ctx context.Context, dir, input, name string, args ...string) output {
	ctx, cancel := context.WithTimeout(ctx, callTimeout)
	defer cancel()

	var stdout, stderr bytes.Buffer
	command := exec.CommandContext(ctx, name, args...)
	command.Dir = dir
	command.Stdin = strings.NewReader(input)
	command.Stdout = &stdout
	command.Stderr = &stderr
	err := command.Run()
	return output{stdout: stdout.Bytes(), stderr: stderr.String(), err: err}
}

// callError describes a failed call, recognizing the messages of a usage limit.
func callError(name, message string, cause error) error {
	lower := strings.ToLower(message)
	for _, pattern := range []string{"limit reached", "usage limit", "hit your limit", "weekly limit",
		"five hour limit", "rate limit", "rate_limit", "quota", "exhausted"} {
		if strings.Contains(lower, pattern) {
			cause = ErrQuota
		}
	}
	if cause == nil {
		cause = errors.New("call failed")
	}
	return fmt.Errorf("%s: %w: %.500s", name, cause, message)
}

func parseJudgment(name string, answer []byte) (annotation.Judgment, error) {
	if len(answer) == 0 || string(answer) == "null" {
		return annotation.Judgment{}, fmt.Errorf("%s: no structured answer", name)
	}
	var judgment annotation.Judgment
	if err := json.Unmarshal(answer, &judgment); err != nil {
		return annotation.Judgment{}, fmt.Errorf("%s: invalid answer: %w: %.300s", name, err, answer)
	}
	return judgment, nil
}
