// annotate asks a teacher to judge every response of a split. The teacher never
// sees the human label, which is only stored next to its answer. Runs can be
// resumed: responses already in the output file are skipped.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"

	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/prompt"
)

type options struct {
	teacher, split  string
	data            string
	llamaURL        string
	reasoningBudget int
	concurrency     int
	limit           int
}

func main() {
	var opts options
	flag.StringVar(&opts.teacher, "teacher", "", "teacher to run, as named in teachers/ (required)")
	flag.StringVar(&opts.split, "split", "train", "split to annotate: train or test")
	flag.StringVar(&opts.data, "data", "../data", "data directory of the repository")
	flag.StringVar(&opts.llamaURL, "llama-url", "http://127.0.0.1:8080", "address of llama-server")
	flag.IntVar(&opts.reasoningBudget, "reasoning-budget", 2048, "reasoning tokens allowed before the answer")
	flag.IntVar(&opts.concurrency, "concurrency", 1, "simultaneous calls; match the server's parallel slots")
	flag.IntVar(&opts.limit, "limit", 0, "annotate only the first N responses (0 = all)")
	flag.Parse()
	if opts.teacher == "" {
		flag.Usage()
		os.Exit(2)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, opts); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, opts options) error {
	examples, err := dataset.Load(filepath.Join(opts.data, "dataset", opts.split+".jsonl"))
	if err != nil {
		return err
	}
	if opts.limit > 0 {
		examples = examples[:min(opts.limit, len(examples))]
	}
	instructions, err := prompt.LoadInstructions(promptDir)
	if err != nil {
		return err
	}
	scratch, err := os.MkdirTemp("", "annotate-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(scratch)
	teacher, err := openTeacher(ctx, opts, instructions, scratch)
	if err != nil {
		return err
	}

	r := runner{
		teacher:      teacher,
		split:        opts.split,
		promptSHA256: instructions.SHA256,
		concurrency:  opts.concurrency,
		dir:          filepath.Join(opts.data, "annotations", opts.teacher),
	}
	if err := r.run(ctx, examples); err != nil {
		return fmt.Errorf("%w; run again to continue", err)
	}
	return nil
}
