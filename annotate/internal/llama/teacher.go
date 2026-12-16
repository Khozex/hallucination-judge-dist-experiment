// Package llama runs the open-weight teachers on a local llama-server.
package llama

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"regexp"
	"strings"
	"time"

	"hallucination-judges/annotate/internal/annotation"
	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/prompt"
)

const (
	maxAnswerTokens = 2048
	callTimeout     = 30 * time.Minute
)

type Teacher struct {
	config          Config
	client          client
	instructions    prompt.Instructions
	reasoningBudget int
	build           string
}

// New checks that the server is running the weights named in the config.
func New(ctx context.Context, url string, config Config, instructions prompt.Instructions, reasoningBudget int) (*Teacher, error) {
	if reasoningBudget <= 0 {
		return nil, errors.New("the reasoning budget must be positive")
	}
	c := client{url: url}
	properties, err := c.properties(ctx)
	if err != nil {
		return nil, fmt.Errorf("llama-server at %s: %w", url, err)
	}
	if !strings.HasSuffix(properties.ModelPath, config.GGUF) {
		return nil, fmt.Errorf("llama-server loaded %q, but the config asks for %q", properties.ModelPath, config.GGUF)
	}
	return &Teacher{
		config:          config,
		client:          c,
		instructions:    instructions,
		reasoningBudget: reasoningBudget,
		build:           properties.BuildInfo,
	}, nil
}

// Annotate uses two phases, so every teacher has the same room to reason: free
// reasoning up to the budget, and then an answer constrained by the schema. When
// the budget runs out, the reasoning is closed on the model's behalf.
func (t *Teacher) Annotate(ctx context.Context, example dataset.Example) (annotation.Judgment, annotation.Meta, error) {
	ctx, cancel := context.WithTimeout(ctx, callTimeout)
	defer cancel()
	start := time.Now()

	input, err := t.render(ctx, example)
	if err != nil {
		return annotation.Judgment{}, annotation.Meta{}, err
	}
	reasoning, err := t.reason(ctx, input)
	if err != nil {
		return annotation.Judgment{}, annotation.Meta{}, err
	}
	answer, judgment, err := t.answer(ctx, input+reasoning.Content+t.config.ThinkEnd+t.config.AnswerPrefix)
	if err != nil {
		return annotation.Judgment{}, annotation.Meta{}, err
	}

	return judgment, annotation.Meta{
		Model:             t.config.Model,
		Effort:            t.config.Effort,
		Backend:           "llama",
		InputTokens:       reasoning.TokensEvaluated,
		OutputTokens:      reasoning.TokensPredicted + answer.TokensPredicted,
		DurationMS:        int(time.Since(start).Milliseconds()),
		ThinkingTokens:    reasoning.TokensPredicted,
		ThinkingTruncated: reasoning.StopType == stopLimit,
		NumTurns:          1,
		ReasoningBudget:   t.reasoningBudget,
		PTrueToken:        verdictConfidence(answer.Tokens),
		WeightsRepo:       t.config.WeightsRepo,
		WeightsRev:        t.config.WeightsRev,
		GGUFSource:        t.config.GGUFSource,
		GGUFSHA256:        t.config.GGUFSHA256,
		Quant:             t.config.Quant,
		LlamaBuild:        t.build,
	}, nil
}

var currentDate = regexp.MustCompile(`(Current date: )\d{4}-\d{2}-\d{2}`)

// render applies the model's chat template and checks its result.
func (t *Teacher) render(ctx context.Context, example dataset.Example) (string, error) {
	messages := []prompt.Message{{Role: "system", Content: t.instructions.System}, prompt.User(example)}
	input, err := t.client.applyTemplate(ctx, messages, t.config.ChatTemplateArgs)
	if err != nil {
		return "", err
	}
	if t.config.PinDate != "" {
		if !currentDate.MatchString(input) {
			return "", errors.New("pin_date is set, but the template prints no date")
		}
		input = currentDate.ReplaceAllString(input, "${1}"+t.config.PinDate)
	}

	required, forbidden := t.config.PromptMustContain, t.config.PromptMustNotContain
	if !strings.Contains(input, required) || forbidden != "" && strings.Contains(input, forbidden) {
		return "", errors.New("the effort level was not applied to the rendered prompt")
	}
	return input, nil
}

func (t *Teacher) reason(ctx context.Context, input string) (completion, error) {
	reasoning, err := t.client.complete(ctx, completionRequest{
		Prompt:    input,
		MaxTokens: t.reasoningBudget,
		Stop:      []string{t.config.ThinkEnd},
	})
	if err != nil {
		return completion{}, err
	}
	if reasoning.StopType == stopEndOfTurn {
		return completion{}, errors.New("the model ended its turn while reasoning")
	}
	// A blank prefix is not a marker: blank lines also occur inside the reasoning.
	marker := t.config.AnswerPrefix
	if strings.TrimSpace(marker) != "" && strings.Contains(reasoning.Content, marker) {
		return completion{}, errors.New("the model started its answer while reasoning")
	}
	return reasoning, nil
}

func (t *Teacher) answer(ctx context.Context, input string) (completion, annotation.Judgment, error) {
	answer, err := t.client.complete(ctx, completionRequest{
		Prompt:      input,
		MaxTokens:   maxAnswerTokens,
		JSONSchema:  t.instructions.Schema,
		TopLogprobs: 10,
	})
	if err != nil {
		return completion{}, annotation.Judgment{}, err
	}
	if answer.StopType == stopLimit {
		return completion{}, annotation.Judgment{}, fmt.Errorf("the answer exceeded %d tokens", maxAnswerTokens)
	}
	var judgment annotation.Judgment
	if err := json.Unmarshal([]byte(answer.Content), &judgment); err != nil {
		return completion{}, annotation.Judgment{}, fmt.Errorf("invalid answer: %w: %.300s", err, answer.Content)
	}
	return answer, judgment, nil
}

var beforeVerdict = regexp.MustCompile(`"is_hallucinated"\s*:\s*$`)

// verdictConfidence is P(true) / (P(true) + P(false)) at the verdict token, the
// same measure used for the students. It is nil when that token is missing.
func verdictConfidence(tokens []tokenProbability) *float64 {
	var text strings.Builder
	for _, token := range tokens {
		if !beforeVerdict.MatchString(text.String()) {
			text.WriteString(token.Token)
			continue
		}
		var pTrue, pFalse float64
		for _, candidate := range token.TopLogprobs {
			word := strings.TrimSpace(candidate.Token)
			switch {
			case word == "":
			case strings.HasPrefix("true", word):
				pTrue += math.Exp(candidate.Logprob)
			case strings.HasPrefix("false", word):
				pFalse += math.Exp(candidate.Logprob)
			}
		}
		if pTrue+pFalse == 0 {
			return nil
		}
		return new(pTrue / (pTrue + pFalse))
	}
	return nil
}
