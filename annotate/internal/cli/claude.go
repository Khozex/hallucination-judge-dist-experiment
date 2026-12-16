package cli

import (
	"context"
	"encoding/json"
	"net/http"

	"hallucination-judges/annotate/internal/annotation"
	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/prompt"
)

// Claude runs `claude -p`. EmptyDir keeps project instructions out of the prompt.
type Claude struct {
	Config       Config
	Instructions prompt.Instructions
	EmptyDir     string
}

type claudeResult struct {
	IsError          bool            `json:"is_error"`
	APIErrorStatus   int             `json:"api_error_status"`
	Result           string          `json:"result"`
	StructuredOutput json.RawMessage `json:"structured_output"`
	TotalCostUSD     float64         `json:"total_cost_usd"`
	DurationMS       int             `json:"duration_ms"`
	Usage            struct {
		InputTokens              int `json:"input_tokens"`
		OutputTokens             int `json:"output_tokens"`
		CacheReadInputTokens     int `json:"cache_read_input_tokens"`
		CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
	} `json:"usage"`
}

func (c Claude) Annotate(ctx context.Context, example dataset.Example) (annotation.Judgment, annotation.Meta, error) {
	out := execute(ctx, c.EmptyDir, prompt.User(example).Content, "claude", "-p",
		"--model", c.Config.Model,
		"--effort", c.Config.Effort,
		"--output-format", "json",
		"--system-prompt", c.Instructions.System,
		"--json-schema", string(c.Instructions.Schema),
		"--tools", "",
		"--setting-sources", "",
		"--strict-mcp-config",
		"--no-session-persistence",
	)

	var result claudeResult
	if err := json.Unmarshal(out.stdout, &result); err != nil {
		return annotation.Judgment{}, annotation.Meta{}, callError("claude", out.stderr+string(out.stdout), out.err)
	}
	if result.APIErrorStatus == http.StatusTooManyRequests {
		return annotation.Judgment{}, annotation.Meta{}, callError("claude", result.Result, ErrQuota)
	}
	if result.IsError || out.err != nil {
		return annotation.Judgment{}, annotation.Meta{}, callError("claude", result.Result+out.stderr, out.err)
	}
	judgment, err := parseJudgment("claude", result.StructuredOutput)
	return judgment, annotation.Meta{
		Model:               c.Config.Model,
		Effort:              c.Config.Effort,
		Backend:             "claude",
		CostUSD:             result.TotalCostUSD,
		DurationMS:          result.DurationMS,
		InputTokens:         result.Usage.InputTokens,
		OutputTokens:        result.Usage.OutputTokens,
		CacheReadTokens:     result.Usage.CacheReadInputTokens,
		CacheCreationTokens: result.Usage.CacheCreationInputTokens,
	}, err
}
