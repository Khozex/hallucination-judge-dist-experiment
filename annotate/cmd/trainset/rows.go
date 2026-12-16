package main

import (
	"bytes"
	"fmt"

	"hallucination-judges/annotate/internal/annotation"
	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/jsonl"
	"hallucination-judges/annotate/internal/prompt"
)

const validationPercent = 5

type row struct {
	ID           string           `json:"id"`
	SourceID     string           `json:"source_id"`
	TaskType     string           `json:"task_type"`
	GoldLabel    int              `json:"gold_label"`
	TeacherLabel int              `json:"teacher_label"`
	Messages     []prompt.Message `json:"messages"`
}

type verdictOnly struct {
	IsHallucinated bool `json:"is_hallucinated"`
}

func buildRows(examples []dataset.Example, src source, v variant, system prompt.Message) (train, val []row, err error) {
	for _, example := range examples {
		judgment, ok := src.judgments[example.ID]
		if !ok {
			return nil, nil, fmt.Errorf("no annotation for id %s", example.ID)
		}
		answer, err := answerJSON(judgment, v)
		if err != nil {
			return nil, nil, err
		}

		r := row{
			ID:           example.ID,
			SourceID:     example.SourceID,
			TaskType:     example.TaskType,
			GoldLabel:    example.Label,
			TeacherLabel: judgment.Label(),
			Messages:     []prompt.Message{system, prompt.User(example), {Role: "assistant", Content: answer}},
		}
		if inValidation(example.SourceID) {
			val = append(val, r)
		} else {
			train = append(train, r)
		}
	}
	return train, val, nil
}

// inValidation splits by question, so all answers to one question stay together
// and every training set has the same split.
func inValidation(sourceID string) bool {
	return hash(sourceID)%100 < validationPercent
}

func answerJSON(judgment annotation.Judgment, v variant) (string, error) {
	var line []byte
	var err error
	if v == verdict {
		line, err = jsonl.Encode([]verdictOnly{{judgment.IsHallucinated}})
	} else {
		line, err = jsonl.Encode([]annotation.Judgment{judgment})
	}
	return string(bytes.TrimSuffix(line, []byte("\n"))), err
}
