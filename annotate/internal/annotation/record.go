package annotation

import (
	"strings"

	"hallucination-judges/annotate/internal/dataset"
)

// Record is one line of data/annotations/<teacher>/<split>.jsonl.
type Record struct {
	ID            string          `json:"id"`
	SourceID      string          `json:"source_id"`
	TaskType      string          `json:"task_type"`
	Split         string          `json:"split"`
	GoldLabel     int             `json:"gold_label"`
	TeacherLabel  int             `json:"teacher_label"`
	Teacher       locatedJudgment `json:"teacher"`
	Consistent    bool            `json:"consistent"`
	SpansNotFound int             `json:"spans_not_found"`
	Meta          Meta            `json:"meta"`
}

// Meta describes how an annotation was produced. Fields that a backend does
// not report are omitted.
type Meta struct {
	Model               string  `json:"model"`
	Effort              string  `json:"effort"`
	PromptSHA256        string  `json:"prompt_sha256"`
	CostUSD             float64 `json:"cost_usd"`
	InputTokens         int     `json:"input_tokens"`
	OutputTokens        int     `json:"output_tokens"`
	CacheReadTokens     int     `json:"cache_read_tokens"`
	CacheCreationTokens int     `json:"cache_creation_tokens"`
	DurationMS          int     `json:"duration_ms"`
	Attempts            int     `json:"attempts"`
	CreatedAt           string  `json:"created_at"`
	Backend             string  `json:"backend"`
	ThinkingTokens      int     `json:"thinking_tokens,omitempty"`
	NumTurns            int     `json:"num_turns,omitempty"`

	// Open-weight teachers only.
	ReasoningBudget   int      `json:"reasoning_budget,omitempty"`
	ThinkingTruncated bool     `json:"thinking_truncated,omitempty"`
	PTrueToken        *float64 `json:"p_true_token,omitempty"`
	WeightsRepo       string   `json:"weights_repo,omitempty"`
	WeightsRev        string   `json:"weights_rev,omitempty"`
	GGUFSource        string   `json:"gguf_source,omitempty"`
	GGUFSHA256        string   `json:"gguf_sha256,omitempty"`
	Quant             string   `json:"quant,omitempty"`
	LlamaBuild        string   `json:"llama_build,omitempty"`
}

// locatedJudgment is a Judgment whose spans carry their position.
type locatedJudgment struct {
	Rationale                string        `json:"rationale"`
	Spans                    []locatedSpan `json:"spans"`
	IsHallucinated           bool          `json:"is_hallucinated"`
	HallucinationProbability float64       `json:"hallucination_probability"`
}

// locatedSpan has byte offsets in the response, or -1 when the teacher did not
// copy the text verbatim.
type locatedSpan struct {
	Span
	Start int `json:"start"`
	End   int `json:"end"`
}

func NewRecord(split string, example dataset.Example, judgment Judgment, meta Meta) Record {
	spans := make([]locatedSpan, len(judgment.Spans))
	notFound := 0
	for i, span := range judgment.Spans {
		spans[i] = locate(span, example.Response)
		if spans[i].Start < 0 {
			notFound++
		}
	}
	return Record{
		ID:           example.ID,
		SourceID:     example.SourceID,
		TaskType:     example.TaskType,
		Split:        split,
		GoldLabel:    example.Label,
		TeacherLabel: judgment.Label(),
		Teacher: locatedJudgment{
			Rationale:                judgment.Rationale,
			Spans:                    spans,
			IsHallucinated:           judgment.IsHallucinated,
			HallucinationProbability: judgment.HallucinationProbability,
		},
		Consistent:    judgment.IsHallucinated == (len(spans) > 0),
		SpansNotFound: notFound,
		Meta:          meta,
	}
}

func locate(span Span, response string) locatedSpan {
	start := strings.Index(response, span.Text)
	if span.Text == "" || start < 0 {
		return locatedSpan{Span: span, Start: -1, End: -1}
	}
	return locatedSpan{Span: span, Start: start, End: start + len(span.Text)}
}
