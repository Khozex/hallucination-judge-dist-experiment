package main

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"sync"
	"testing"
	"testing/synctest"

	"hallucination-judges/annotate/internal/annotation"
	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/jsonl"
)

// scriptedTeacher fails the first `failures[id]` calls for each response.
type scriptedTeacher struct {
	mu       sync.Mutex
	failures map[string]int
	calls    map[string]int
}

func (s *scriptedTeacher) Annotate(_ context.Context, example dataset.Example) (annotation.Judgment, annotation.Meta, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.calls[example.ID]++
	if s.calls[example.ID] <= s.failures[example.ID] {
		return annotation.Judgment{}, annotation.Meta{}, errors.New("scripted failure")
	}
	return annotation.Judgment{IsHallucinated: true}, annotation.Meta{Model: "scripted"}, nil
}

func examples(n int) []dataset.Example {
	list := make([]dataset.Example, n)
	for i := range list {
		list[i].ID = fmt.Sprint(i)
	}
	return list
}

func newRunner(dir string, failures map[string]int, concurrency int) (runner, *scriptedTeacher) {
	s := &scriptedTeacher{failures: failures, calls: map[string]int{}}
	return runner{teacher: s, split: "test", promptSHA256: "abc", concurrency: concurrency, dir: dir}, s
}

func recordsIn(t *testing.T, dir string) map[string]annotation.Record {
	t.Helper()
	records, err := jsonl.Read[annotation.Record](filepath.Join(dir, "test.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	byID := map[string]annotation.Record{}
	for _, record := range records {
		byID[record.ID] = record
	}
	if len(byID) != len(records) {
		t.Errorf("repeated ids: %d records, %d ids", len(records), len(byID))
	}
	return byID
}

func TestRunRetriesAndResumes(t *testing.T) {
	dir := t.TempDir()
	synctest.Test(t, func(t *testing.T) {
		r, _ := newRunner(dir, map[string]int{"3": 2, "5": maxAttempts}, 4)
		if err := r.run(t.Context(), examples(20)); err == nil {
			t.Error("a failed response must be reported")
		}
	})
	first := recordsIn(t, dir)
	if len(first) != 19 || first["3"].Meta.Attempts != 3 || first["3"].Meta.PromptSHA256 != "abc" {
		t.Errorf("unexpected first run: %d records, %+v", len(first), first["3"].Meta)
	}

	r, s := newRunner(dir, nil, 4)
	if err := r.run(t.Context(), examples(20)); err != nil {
		t.Fatal(err)
	}
	if len(s.calls) != 1 || s.calls["5"] != 1 || len(recordsIn(t, dir)) != 20 {
		t.Errorf("the second run should redo only id 5, called %v", s.calls)
	}
}

func TestRunStopsAfterConsecutiveFailures(t *testing.T) {
	dir := t.TempDir()
	always := map[string]int{}
	for _, example := range examples(50) {
		always[example.ID] = maxAttempts
	}
	synctest.Test(t, func(t *testing.T) {
		r, s := newRunner(dir, always, 1)
		if err := r.run(t.Context(), examples(50)); err == nil {
			t.Error("expected an error")
		}
		if len(s.calls) > maxConsecutiveFailures+1 {
			t.Errorf("kept calling after the limit: %d responses", len(s.calls))
		}
	})
}
