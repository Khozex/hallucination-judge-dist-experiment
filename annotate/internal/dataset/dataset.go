// Package dataset loads the binary splits written by prepare/.
package dataset

import (
	"cmp"
	"slices"

	"hallucination-judges/annotate/internal/jsonl"
)

type Example struct {
	ID       string `json:"id"`
	SourceID string `json:"source_id"`
	TaskType string `json:"task_type"`
	Prompt   string `json:"prompt"`
	Response string `json:"response"`
	Label    int    `json:"label"`
}

// Load returns the examples in numeric id order.
func Load(path string) ([]Example, error) {
	examples, err := jsonl.Read[Example](path)
	if err != nil {
		return nil, err
	}
	slices.SortFunc(examples, func(a, b Example) int { return compareIDs(a.ID, b.ID) })
	return examples, nil
}

// compareIDs orders numeric ids by value without parsing them.
func compareIDs(a, b string) int {
	return cmp.Or(cmp.Compare(len(a), len(b)), cmp.Compare(a, b))
}
