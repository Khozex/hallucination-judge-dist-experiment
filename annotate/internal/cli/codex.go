package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"hallucination-judges/annotate/internal/annotation"
	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/prompt"
)

var codexDisabledFeatures = []string{
	"apps", "browser_use", "browser_use_external", "computer_use", "goals", "hooks",
	"image_generation", "in_app_browser", "multi_agent", "plugins", "shell_tool",
	"skill_search", "sleep_tool", "tool_suggest", "unified_exec", "view_image",
}

// Codex runs `codex exec`. Both paths must be absolute.
type Codex struct {
	Config     Config
	SystemPath string
	SchemaPath string
	EmptyDir   string
}

// codexEvent is one line of the output of `codex exec --json`.
type codexEvent struct {
	Type    string `json:"type"`
	Message string `json:"message"`
	Error   struct {
		Message string `json:"message"`
	} `json:"error"`
	Item struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"item"`
	Usage struct {
		InputTokens           int `json:"input_tokens"`
		CachedInputTokens     int `json:"cached_input_tokens"`
		OutputTokens          int `json:"output_tokens"`
		ReasoningOutputTokens int `json:"reasoning_output_tokens"`
	} `json:"usage"`
}

func (c Codex) Annotate(ctx context.Context, example dataset.Example) (annotation.Judgment, annotation.Meta, error) {
	args := []string{"exec",
		"--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
		"-s", "read-only",
		"-m", c.Config.Model,
		"-c", "model_reasoning_effort=" + c.Config.Effort,
		"-c", fmt.Sprintf("model_instructions_file=%q", c.SystemPath),
		"--output-schema", c.SchemaPath,
		"--json",
	}
	for _, feature := range codexDisabledFeatures {
		args = append(args, "--disable", feature)
	}
	args = append(args, "-")

	start := time.Now()
	out := execute(ctx, c.EmptyDir, prompt.User(example).Content, "codex", args...)
	meta := annotation.Meta{
		Model:      c.Config.Model,
		Effort:     c.Config.Effort,
		Backend:    "codex",
		DurationMS: int(time.Since(start).Milliseconds()),
		NumTurns:   1,
	}

	var items []codexEvent
	var problems []string
	for line := range bytes.Lines(out.stdout) {
		var event codexEvent
		if json.Unmarshal(line, &event) != nil {
			continue
		}
		switch event.Type {
		case "item.completed":
			items = append(items, event)
		case "turn.completed":
			meta.InputTokens = event.Usage.InputTokens
			meta.CacheReadTokens = event.Usage.CachedInputTokens
			meta.OutputTokens = event.Usage.OutputTokens
			meta.ThinkingTokens = event.Usage.ReasoningOutputTokens
		case "turn.failed", "error":
			problems = append(problems, event.Error.Message+event.Message)
		}
	}
	if out.err != nil || len(items) == 0 {
		return annotation.Judgment{}, annotation.Meta{}, callError("codex", strings.Join(problems, " | ")+" "+out.stderr, out.err)
	}
	// Anything besides the final message means the model did more than annotate.
	if len(items) != 1 || items[0].Item.Type != "agent_message" {
		return annotation.Judgment{}, annotation.Meta{}, fmt.Errorf("codex: expected only the final message, got %d items", len(items))
	}
	judgment, err := parseJudgment("codex", []byte(items[0].Item.Text))
	return judgment, meta, err
}
