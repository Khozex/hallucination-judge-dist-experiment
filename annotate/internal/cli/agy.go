package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"hallucination-judges/annotate/internal/annotation"
	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/prompt"
)

const agyAgent = "ragtruth-judge"

// agyHeader is kept exactly as it was in the experiment. `finish` is the only
// tool allowed because Antigravity needs it to end the turn.
const agyHeader = `---
name: ragtruth-judge
description: Hallucination annotator for RAGTruth distillation. Generated from distill/prompts/<version>/system.md; do not edit.
tools:
  - finish
mainAgent: true
subagent: false
model: inherit
commandExecutionPolicy: "off"
---
`

// Agy runs `agy -p`, the Antigravity CLI. It has no option for the system prompt,
// which goes in an agent file inside the workspace.
type Agy struct {
	config     Config
	schemaPath string
	workspace  string
}

func NewAgy(config Config, instructions prompt.Instructions, schemaPath, workspace string) (Agy, error) {
	dir := filepath.Join(workspace, ".agents", "agents")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return Agy{}, err
	}
	agent := []byte(agyHeader + instructions.System)
	if err := os.WriteFile(filepath.Join(dir, agyAgent+".md"), agent, 0o644); err != nil {
		return Agy{}, err
	}
	return Agy{config: config, schemaPath: schemaPath, workspace: workspace}, nil
}

type agyResult struct {
	Status           string          `json:"status"`
	Error            string          `json:"error"`
	StructuredOutput json.RawMessage `json:"structured_output"`
	DurationSeconds  float64         `json:"duration_seconds"`
	NumTurns         int             `json:"num_turns"`
	Usage            struct {
		InputTokens     int `json:"input_tokens"`
		OutputTokens    int `json:"output_tokens"`
		ThinkingTokens  int `json:"thinking_tokens"`
		CacheReadTokens int `json:"cache_read_tokens"`
	} `json:"usage"`
}

func (a Agy) Annotate(ctx context.Context, example dataset.Example) (annotation.Judgment, annotation.Meta, error) {
	out := execute(ctx, a.workspace, "", "agy",
		"-p", prompt.User(example).Content,
		"--agent", agyAgent,
		"--model", a.config.Model,
		"--output-format", "json",
		"--json-schema", a.schemaPath,
		"--disable-slash-commands",
		"--print-timeout", callTimeout.String(),
	)

	// Some errors print a line of text before the JSON.
	var result agyResult
	start := max(0, bytes.Index(out.stdout, []byte(`{"conversation_id"`)))
	if err := json.Unmarshal(out.stdout[start:], &result); err != nil {
		return annotation.Judgment{}, annotation.Meta{}, callError("agy", out.stderr+string(out.stdout), out.err)
	}
	if result.Status != "SUCCESS" || out.err != nil {
		return annotation.Judgment{}, annotation.Meta{}, callError("agy", result.Error+" "+out.stderr, out.err)
	}
	if result.NumTurns != 1 {
		return annotation.Judgment{}, annotation.Meta{}, fmt.Errorf("agy: expected 1 turn, got %d", result.NumTurns)
	}
	judgment, err := parseJudgment("agy", result.StructuredOutput)
	return judgment, annotation.Meta{
		Model:           a.config.Model,
		Effort:          a.config.Effort,
		Backend:         "agy",
		DurationMS:      int(result.DurationSeconds * 1000),
		InputTokens:     result.Usage.InputTokens,
		OutputTokens:    result.Usage.OutputTokens,
		ThinkingTokens:  result.Usage.ThinkingTokens,
		CacheReadTokens: result.Usage.CacheReadTokens,
		NumTurns:        result.NumTurns,
	}, err
}
