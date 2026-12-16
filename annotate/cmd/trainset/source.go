package main

import (
	"fmt"
	"hash/fnv"

	"hallucination-judges/annotate/internal/annotation"
	"hallucination-judges/annotate/internal/dataset"
)

type variant string

const (
	full    variant = "full"    // the teacher's whole answer, with the rationale
	verdict variant = "verdict" // only {"is_hallucinated": ...}
)

// source is where a student's target answers come from.
type source struct {
	name      string
	variants  []variant
	judgments map[string]annotation.Judgment
}

func teacherSource(name string, set annotation.Set) source {
	return source{name: name, variants: []variant{full, verdict}, judgments: set.ByID}
}

// humanSource has only the verdict, because RAGTruth has no rationale.
func humanSource(examples []dataset.Example) source {
	judgments := make(map[string]annotation.Judgment, len(examples))
	for _, example := range examples {
		judgments[example.ID] = annotation.Judgment{IsHallucinated: example.Label == 1}
	}
	return source{name: "gold", variants: []variant{verdict}, judgments: judgments}
}

func consensusSource(name string, sets [3]annotation.Set, examples []dataset.Example) (source, error) {
	judgments := make(map[string]annotation.Judgment, len(examples))
	for _, example := range examples {
		var votes [3]annotation.Judgment
		for i, set := range sets {
			if set.PromptSHA256 != sets[0].PromptSHA256 {
				return source{}, fmt.Errorf("%s: %s and %s used different prompts", name, sets[0].Model, set.Model)
			}
			vote, ok := set.ByID[example.ID]
			if !ok {
				return source{}, fmt.Errorf("%s: %s has no annotation for id %s", name, set.Model, example.ID)
			}
			votes[i] = vote
		}
		judgments[example.ID] = majority(example.ID, votes)
	}
	return source{name: name, variants: []variant{full, verdict}, judgments: judgments}, nil
}

// majority returns the untouched answer of one teacher that agrees with the
// most voted verdict. The id's hash picks which one, so the choice is
// reproducible and spread across the teachers.
func majority(id string, votes [3]annotation.Judgment) annotation.Judgment {
	positives := 0
	for _, vote := range votes {
		if vote.IsHallucinated {
			positives++
		}
	}
	winner := positives >= 2

	var agreeing []annotation.Judgment
	for _, vote := range votes {
		if vote.IsHallucinated == winner {
			agreeing = append(agreeing, vote)
		}
	}
	return agreeing[hash("majority:"+id)%uint32(len(agreeing))]
}

func hash(text string) uint32 {
	h := fnv.New32a()
	h.Write([]byte(text))
	return h.Sum32()
}
