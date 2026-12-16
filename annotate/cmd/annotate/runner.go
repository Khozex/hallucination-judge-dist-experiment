package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"path/filepath"
	"sync"
	"time"

	"hallucination-judges/annotate/internal/annotation"
	"hallucination-judges/annotate/internal/cli"
	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/jsonl"
)

const (
	maxAttempts            = 4
	firstRetryDelay        = 5 * time.Second
	maxConsecutiveFailures = 5
)

type teacher interface {
	Annotate(context.Context, dataset.Example) (annotation.Judgment, annotation.Meta, error)
}

type runner struct {
	teacher      teacher
	split        string
	promptSHA256 string
	concurrency  int
	dir          string
}

type failure struct {
	ID        string `json:"id"`
	Attempts  int    `json:"attempts"`
	Error     string `json:"error"`
	CreatedAt string `json:"created_at"`
}

type outcome struct {
	id       string
	record   annotation.Record
	attempts int
	err      error
}

// run annotates what is missing. It returns an error when anything is left to do.
func (r runner) run(ctx context.Context, examples []dataset.Example) error {
	outputPath := filepath.Join(r.dir, r.split+".jsonl")
	pending, err := withoutDone(examples, outputPath)
	if err != nil {
		return err
	}
	log.Printf("%s: %d of %d responses to annotate", outputPath, len(pending), len(examples))

	records, err := jsonl.OpenAppender(outputPath)
	if err != nil {
		return err
	}
	defer records.Close()
	failures, err := jsonl.OpenAppender(filepath.Join(r.dir, r.split+".errors.jsonl"))
	if err != nil {
		return err
	}
	defer failures.Close()

	ctx, stop := context.WithCancelCause(ctx)
	defer stop(nil)

	succeeded, failed, consecutive := 0, 0, 0
	for result := range r.annotateAll(ctx, pending) {
		if errors.Is(result.err, cli.ErrQuota) {
			stop(result.err)
		}
		if ctx.Err() != nil {
			continue // interrupted: the next run redoes these
		}
		if result.err == nil {
			succeeded++
			consecutive = 0
			err = records.Append(result.record)
		} else {
			failed++
			consecutive++
			log.Printf("id %s failed after %d attempts: %v", result.id, result.attempts, result.err)
			err = failures.Append(failure{result.id, result.attempts, result.err.Error(), now()})
		}
		if err != nil {
			stop(err)
		} else if consecutive == maxConsecutiveFailures {
			stop(fmt.Errorf("%d consecutive failures", consecutive))
		}
		if done := succeeded + failed; done%10 == 0 || done == len(pending) {
			log.Printf("%d/%d (%d failed)", done, len(pending), failed)
		}
	}
	if ctx.Err() != nil {
		return fmt.Errorf("stopped after %d annotations: %w", succeeded, context.Cause(ctx))
	}
	if failed > 0 {
		return fmt.Errorf("%d responses failed", failed)
	}
	return nil
}

// annotateAll keeps `concurrency` calls in flight and closes the channel when
// all of them have finished.
func (r runner) annotateAll(ctx context.Context, examples []dataset.Example) <-chan outcome {
	queue := make(chan dataset.Example)
	go func() {
		defer close(queue)
		for _, example := range examples {
			select {
			case queue <- example:
			case <-ctx.Done():
				return
			}
		}
	}()

	outcomes := make(chan outcome)
	var workers sync.WaitGroup
	for range r.concurrency {
		workers.Go(func() {
			for example := range queue {
				outcomes <- r.annotate(ctx, example)
			}
		})
	}
	go func() {
		workers.Wait()
		close(outcomes)
	}()
	return outcomes
}

// annotate retries a failed call, doubling the delay each time.
func (r runner) annotate(ctx context.Context, example dataset.Example) outcome {
	delay := firstRetryDelay
	for attempt := 1; ; attempt++ {
		judgment, meta, err := r.teacher.Annotate(ctx, example)
		if err == nil {
			meta.PromptSHA256 = r.promptSHA256
			meta.Attempts = attempt
			meta.CreatedAt = now()
			return outcome{id: example.ID, record: annotation.NewRecord(r.split, example, judgment, meta), attempts: attempt}
		}
		if attempt == maxAttempts || errors.Is(err, cli.ErrQuota) {
			return outcome{id: example.ID, attempts: attempt, err: err}
		}
		select {
		case <-time.After(delay):
			delay *= 2
		case <-ctx.Done():
			return outcome{id: example.ID, attempts: attempt, err: ctx.Err()}
		}
	}
}

func withoutDone(examples []dataset.Example, path string) ([]dataset.Example, error) {
	type identified struct {
		ID string `json:"id"`
	}
	records, err := jsonl.Read[identified](path)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	done := make(map[string]bool, len(records))
	for _, record := range records {
		done[record.ID] = true
	}

	var pending []dataset.Example
	for _, example := range examples {
		if !done[example.ID] {
			pending = append(pending, example)
		}
	}
	return pending, nil
}

func now() string { return time.Now().UTC().Format(time.RFC3339) }
