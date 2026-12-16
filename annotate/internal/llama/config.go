package llama

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
)

// Config describes an open-weight teacher, stored in teachers/<name>.json so the
// annotation can be repeated with the same weights and the same template.
type Config struct {
	Backend     string `json:"backend"`
	Model       string `json:"model"`
	WeightsRepo string `json:"weights_repo"`
	WeightsRev  string `json:"weights_rev"`
	GGUF        string `json:"gguf"`
	GGUFSource  string `json:"gguf_source"`
	GGUFSHA256  string `json:"gguf_sha256"`
	Quant       string `json:"quant"`
	Effort      string `json:"effort"`

	// Chat templates silently fall back to their default effort when the
	// argument is missing, so the rendered prompt is checked for a known text.
	ChatTemplateArgs     map[string]any `json:"chat_template_kwargs"`
	PromptMustContain    string         `json:"prompt_must_contain"`
	PromptMustNotContain string         `json:"prompt_must_not_contain"`

	// ThinkEnd closes the reasoning and AnswerPrefix opens the final answer.
	ThinkEnd     string `json:"think_end"`
	AnswerPrefix string `json:"answer_prefix"`

	// PinDate replaces today's date in templates that print it.
	PinDate string `json:"pin_date"`
}

func LoadConfig(path string) (Config, error) {
	content, err := os.ReadFile(path)
	if err != nil {
		return Config{}, err
	}
	decoder := json.NewDecoder(bytes.NewReader(content))
	decoder.DisallowUnknownFields()

	var config Config
	if err := decoder.Decode(&config); err != nil {
		return Config{}, fmt.Errorf("%s: %w", path, err)
	}
	if config.Model == "" || config.GGUF == "" || config.ThinkEnd == "" {
		return Config{}, fmt.Errorf("%s: model, gguf, and think_end are required", path)
	}
	if config.PromptMustContain == "" && config.PromptMustNotContain == "" {
		return Config{}, fmt.Errorf("%s: no text to check the effort level", path)
	}
	return config, nil
}
