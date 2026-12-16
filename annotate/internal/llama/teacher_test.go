package llama

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/prompt"
)

// fakeServer imitates llama-server and records the prompts it completes.
type fakeServer struct {
	rendered  string
	reasoning completion
	answer    completion
	requests  []completionRequest
}

func (s *fakeServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/props":
		json.NewEncoder(w).Encode(serverProperties{ModelPath: "/models/teacher.gguf", BuildInfo: "b1-abc"})
	case "/apply-template":
		json.NewEncoder(w).Encode(map[string]string{"prompt": s.rendered})
	case "/completion":
		var request completionRequest
		json.NewDecoder(r.Body).Decode(&request)
		s.requests = append(s.requests, request)
		if request.JSONSchema == nil {
			json.NewEncoder(w).Encode(s.reasoning)
		} else {
			json.NewEncoder(w).Encode(s.answer)
		}
	}
}

func newFake() *fakeServer {
	answer := completion{TokensPredicted: 30, StopType: "eos"}
	for _, text := range []string{`{"rationale":"x","spans":[],"is_hallucinated":`, "true", `,"hallucination_probability":0.8}`} {
		answer.Content += text
		answer.Tokens = append(answer.Tokens, token(text))
	}
	return &fakeServer{
		rendered:  "<system effort=medium><think>",
		reasoning: completion{Content: "one\n\ntwo", TokensPredicted: 64, TokensEvaluated: 900, StopType: "limit"},
		answer:    answer,
	}
}

func token(text string) tokenProbability {
	var t tokenProbability
	json.Unmarshal([]byte(`{"top_logprobs":[{"token":" true","logprob":-0.5},{"token":"false","logprob":-1.5}]}`), &t)
	t.Token = text
	return t
}

func baseConfig() Config {
	return Config{Model: "teacher", GGUF: "teacher.gguf", PromptMustContain: "effort=medium", ThinkEnd: "</think>", AnswerPrefix: "\n\n"}
}

func start(t *testing.T, fake *fakeServer, config Config) *Teacher {
	t.Helper()
	server := httptest.NewServer(fake)
	t.Cleanup(server.Close)
	instructions := prompt.Instructions{System: "S", Schema: json.RawMessage(`{"type":"object"}`)}
	teacher, err := New(context.Background(), server.URL, config, instructions, 64)
	if err != nil {
		t.Fatal(err)
	}
	return teacher
}

func TestAnnotateClosesReasoningAtTheBudget(t *testing.T) {
	fake := newFake()
	judgment, meta, err := start(t, fake, baseConfig()).Annotate(context.Background(), dataset.Example{})
	if err != nil {
		t.Fatal(err)
	}

	if !judgment.IsHallucinated || judgment.HallucinationProbability != 0.8 {
		t.Errorf("unexpected judgment: %+v", judgment)
	}
	if !meta.ThinkingTruncated || meta.ThinkingTokens != 64 || meta.OutputTokens != 94 || meta.InputTokens != 900 {
		t.Errorf("unexpected token counts: %+v", meta)
	}
	if want := 1 / (1 + math.Exp(-1)); meta.PTrueToken == nil || math.Abs(*meta.PTrueToken-want) > 1e-9 {
		t.Errorf("p_true_token = %v, want %v", meta.PTrueToken, want)
	}
	if first := fake.requests[0]; first.MaxTokens != 64 || first.TopK != 1 || first.Temperature != 0 {
		t.Errorf("unexpected reasoning request: %+v", first)
	}
	if got, want := fake.requests[1].Prompt, "<system effort=medium><think>one\n\ntwo</think>\n\n"; got != want {
		t.Errorf("answer prompt = %q, want %q", got, want)
	}
}

func TestAnnotatePinsTheDate(t *testing.T) {
	fake := newFake()
	fake.rendered += " Current date: 2031-05-06"
	config := baseConfig()
	config.PinDate = "2026-10-22"
	if _, _, err := start(t, fake, config).Annotate(context.Background(), dataset.Example{}); err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(fake.requests[0].Prompt, "Current date: 2026-10-22") {
		t.Errorf("date not pinned: %q", fake.requests[0].Prompt)
	}
}

func TestAnnotateRejects(t *testing.T) {
	cases := map[string]func(*fakeServer, *Config){
		"missing effort":          func(_ *fakeServer, c *Config) { c.PromptMustContain = "effort=high" },
		"forbidden effort":        func(_ *fakeServer, c *Config) { c.PromptMustNotContain = "effort=medium" },
		"no date to pin":          func(_ *fakeServer, c *Config) { c.PinDate = "2026-10-22" },
		"turn ended in reasoning": func(f *fakeServer, _ *Config) { f.reasoning.StopType = "eos" },
		"answer inside reasoning": func(f *fakeServer, c *Config) { c.AnswerPrefix = "<final>"; f.reasoning.Content = "a<final>b" },
		"answer over the limit":   func(f *fakeServer, _ *Config) { f.answer.StopType = "limit" },
		"answer that is not JSON": func(f *fakeServer, _ *Config) { f.answer.Content = "sorry" },
	}
	for name, change := range cases {
		t.Run(name, func(t *testing.T) {
			fake, config := newFake(), baseConfig()
			change(fake, &config)
			if _, _, err := start(t, fake, config).Annotate(context.Background(), dataset.Example{}); err == nil {
				t.Error("expected an error")
			}
		})
	}
}

func TestNewRejectsOtherWeights(t *testing.T) {
	server := httptest.NewServer(newFake())
	defer server.Close()
	config := baseConfig()
	config.GGUF = "other.gguf"
	if _, err := New(context.Background(), server.URL, config, prompt.Instructions{}, 64); err == nil {
		t.Error("expected an error")
	}
}

func TestTeacherConfigsAreValid(t *testing.T) {
	for _, name := range []string{"gptoss", "muse", "qwen38"} {
		if _, err := LoadConfig("../../teachers/" + name + ".json"); err != nil {
			t.Error(err)
		}
	}
}
