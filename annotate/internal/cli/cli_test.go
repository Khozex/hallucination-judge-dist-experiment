package cli

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"hallucination-judges/annotate/internal/annotation"
	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/prompt"
)

const answer = `{"rationale":"x","spans":[],"is_hallucinated":true,"hallucination_probability":0.8}`

type annotator interface {
	Annotate(context.Context, dataset.Example) (annotation.Judgment, annotation.Meta, error)
}

// install puts a fake command in PATH that prints the given output.
func install(t *testing.T, name, stdout string) {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "stdout"), []byte(stdout), 0o644); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\ncat " + filepath.Join(dir, "stdout") + "\n"
	if err := os.WriteFile(filepath.Join(dir, name), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
}

func TestAnnotate(t *testing.T) {
	agy, err := NewAgy(Config{Model: "m"}, prompt.Instructions{}, "schema.json", t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	const codexItem = `{"type":"item.completed","item":{"type":"agent_message","text":"{\"is_hallucinated\":true}"}}` + "\n"

	cases := []struct {
		name, command, stdout string
		teacher               annotator
		wantErr, wantQuota    bool
		wantOutputTokens      int
	}{
		{name: "claude", command: "claude", teacher: Claude{}, wantOutputTokens: 7,
			stdout: `{"structured_output":` + answer + `,"usage":{"output_tokens":7}}`},
		{name: "claude quota", command: "claude", teacher: Claude{}, wantErr: true, wantQuota: true,
			stdout: `{"is_error":true,"api_error_status":429,"result":"slow down"}`},
		{name: "claude without answer", command: "claude", teacher: Claude{}, wantErr: true, stdout: `{"result":"hi"}`},
		{name: "agy", command: "agy", teacher: agy, wantOutputTokens: 7,
			stdout: "warning\n" + `{"conversation_id":"1","status":"SUCCESS","num_turns":1,"structured_output":` + answer + `,"usage":{"output_tokens":7}}`},
		{name: "agy quota", command: "agy", teacher: agy, wantErr: true, wantQuota: true,
			stdout: `{"conversation_id":"1","status":"ERROR","error":"RESOURCE_EXHAUSTED"}`},
		{name: "agy with extra turns", command: "agy", teacher: agy, wantErr: true,
			stdout: `{"conversation_id":"1","status":"SUCCESS","num_turns":2,"structured_output":` + answer + `}`},
		{name: "codex", command: "codex", teacher: Codex{}, wantOutputTokens: 7,
			stdout: codexItem + `{"type":"turn.completed","usage":{"output_tokens":7}}`},
		{name: "codex quota", command: "codex", teacher: Codex{}, wantErr: true, wantQuota: true,
			stdout: `{"type":"turn.failed","error":{"message":"You've hit your limit"}}`},
		{name: "codex with extra items", command: "codex", teacher: Codex{}, wantErr: true, stdout: codexItem + codexItem},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			install(t, c.command, c.stdout)
			judgment, meta, err := c.teacher.Annotate(context.Background(), dataset.Example{})
			if (err != nil) != c.wantErr || errors.Is(err, ErrQuota) != c.wantQuota {
				t.Fatalf("unexpected error: %v", err)
			}
			if err == nil && (!judgment.IsHallucinated || meta.OutputTokens != c.wantOutputTokens) {
				t.Errorf("unexpected result: %+v %+v", judgment, meta)
			}
		})
	}
}
