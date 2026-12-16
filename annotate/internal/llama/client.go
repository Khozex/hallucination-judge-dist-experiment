package llama

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// client speaks the HTTP API of llama-server.
type client struct{ url string }

type serverProperties struct {
	ModelPath string `json:"model_path"`
	BuildInfo string `json:"build_info"`
}

type completionRequest struct {
	Prompt      string          `json:"prompt"`
	MaxTokens   int             `json:"n_predict"`
	Stop        []string        `json:"stop,omitempty"`
	JSONSchema  json.RawMessage `json:"json_schema,omitempty"`
	Temperature float64         `json:"temperature"`
	TopK        int             `json:"top_k"`
	CachePrompt bool            `json:"cache_prompt"`
	TopLogprobs int             `json:"n_probs,omitempty"`
}

type completion struct {
	Content         string             `json:"content"`
	TokensPredicted int                `json:"tokens_predicted"`
	TokensEvaluated int                `json:"tokens_evaluated"`
	StopType        string             `json:"stop_type"`
	Tokens          []tokenProbability `json:"completion_probabilities"`
}

type tokenProbability struct {
	Token       string `json:"token"`
	TopLogprobs []struct {
		Token   string  `json:"token"`
		Logprob float64 `json:"logprob"`
	} `json:"top_logprobs"`
}

const stopLimit, stopEndOfTurn = "limit", "eos"

func (c client) properties(ctx context.Context) (serverProperties, error) {
	var properties serverProperties
	err := c.do(ctx, http.MethodGet, "/props", nil, &properties)
	return properties, err
}

func (c client) applyTemplate(ctx context.Context, messages any, args map[string]any) (string, error) {
	var rendered struct {
		Prompt string `json:"prompt"`
	}
	body := map[string]any{"messages": messages, "chat_template_kwargs": args}
	err := c.do(ctx, http.MethodPost, "/apply-template", body, &rendered)
	return rendered.Prompt, err
}

// complete always decodes greedily.
func (c client) complete(ctx context.Context, request completionRequest) (completion, error) {
	request.Temperature, request.TopK, request.CachePrompt = 0, 1, true
	var result completion
	err := c.do(ctx, http.MethodPost, "/completion", request, &result)
	return result, err
}

func (c client) do(ctx context.Context, method, path string, body, out any) error {
	var payload io.Reader
	if body != nil {
		content, err := json.Marshal(body)
		if err != nil {
			return err
		}
		payload = bytes.NewReader(content)
	}
	request, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(c.url, "/")+path, payload)
	if err != nil {
		return err
	}
	request.Header.Set("Content-Type", "application/json")

	response, err := http.DefaultClient.Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	content, err := io.ReadAll(response.Body)
	if err != nil {
		return err
	}
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: HTTP %d: %.300s", path, response.StatusCode, content)
	}
	return json.Unmarshal(content, out)
}
