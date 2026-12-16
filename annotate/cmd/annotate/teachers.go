package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"hallucination-judges/annotate/internal/cli"
	"hallucination-judges/annotate/internal/llama"
	"hallucination-judges/annotate/internal/prompt"
)

const promptDir = "prompts/full"

// openTeacher reads teachers/<name>.json and prepares its backend. The scratch
// directory must be empty.
func openTeacher(ctx context.Context, opts options, instructions prompt.Instructions, scratch string) (teacher, error) {
	path := filepath.Join("teachers", opts.teacher+".json")
	content, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var config cli.Config
	if err := json.Unmarshal(content, &config); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	prompts, err := filepath.Abs(promptDir)
	if err != nil {
		return nil, err
	}
	schemaPath := filepath.Join(prompts, "schema.json")

	switch config.Backend {
	case "llama":
		local, err := llama.LoadConfig(path)
		if err != nil {
			return nil, err
		}
		return llama.New(ctx, opts.llamaURL, local, instructions, opts.reasoningBudget)
	case "claude":
		return cli.Claude{Config: config, Instructions: instructions, EmptyDir: scratch}, nil
	case "agy":
		return cli.NewAgy(config, instructions, schemaPath, scratch)
	case "codex":
		return cli.Codex{
			Config:     config,
			SystemPath: filepath.Join(prompts, "system.md"),
			SchemaPath: schemaPath,
			EmptyDir:   scratch,
		}, nil
	}
	return nil, fmt.Errorf("%s: unknown backend %q", path, config.Backend)
}
