// Package annotation loads the judgments produced by the teachers.
package annotation

import (
	"fmt"

	"hallucination-judges/annotate/internal/jsonl"
)

// Judgment is a teacher's answer. The field order follows the output schema,
// which puts the rationale before the verdict, and students learn that order.
type Judgment struct {
	Rationale                string  `json:"rationale"`
	Spans                    []Span  `json:"spans"`
	IsHallucinated           bool    `json:"is_hallucinated"`
	HallucinationProbability float64 `json:"hallucination_probability"`
}

type Span struct {
	Text        string `json:"text"`
	Type        string `json:"type"`
	Severity    string `json:"severity"`
	Explanation string `json:"explanation"`
}

// Label is the verdict as RAGTruth codes it: 1 for hallucinated.
func (j Judgment) Label() int {
	if j.IsHallucinated {
		return 1
	}
	return 0
}

type storedRecord struct {
	ID      string   `json:"id"`
	Teacher Judgment `json:"teacher"`
	Meta    struct {
		Model        string `json:"model"`
		PromptSHA256 string `json:"prompt_sha256"`
	} `json:"meta"`
}

// Set holds the judgments of one teacher, all made with the same prompt.
type Set struct {
	Model        string
	PromptSHA256 string
	ByID         map[string]Judgment
}

func Load(path string) (Set, error) {
	records, err := jsonl.Read[storedRecord](path)
	if err != nil {
		return Set{}, err
	}
	if len(records) == 0 {
		return Set{}, fmt.Errorf("%s: no annotations", path)
	}

	first := records[0].Meta
	set := Set{
		Model:        first.Model,
		PromptSHA256: first.PromptSHA256,
		ByID:         make(map[string]Judgment, len(records)),
	}
	for _, r := range records {
		if r.Meta != first {
			return Set{}, fmt.Errorf("%s: id %s was annotated by another model or prompt", path, r.ID)
		}
		if _, repeated := set.ByID[r.ID]; repeated {
			return Set{}, fmt.Errorf("%s: id %s appears twice", path, r.ID)
		}
		set.ByID[r.ID] = r.Teacher
	}
	return set, nil
}
