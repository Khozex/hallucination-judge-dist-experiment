// Package prompt builds the conversation shown to teachers and students, so
// both judge exactly the same input.
package prompt

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"hallucination-judges/annotate/internal/dataset"
)

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Instructions is everything a teacher receives besides the example itself.
type Instructions struct {
	System string
	Schema json.RawMessage // compact, to fit in a command-line argument
	SHA256 string          // identifies the system prompt and the schema together
}

func LoadInstructions(dir string) (Instructions, error) {
	system, err := os.ReadFile(filepath.Join(dir, "system.md"))
	if err != nil {
		return Instructions{}, err
	}
	schema, err := os.ReadFile(filepath.Join(dir, "schema.json"))
	if err != nil {
		return Instructions{}, err
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, schema); err != nil {
		return Instructions{}, fmt.Errorf("%s: invalid schema.json: %w", dir, err)
	}
	return Instructions{
		System: string(system),
		Schema: compact.Bytes(),
		SHA256: fmt.Sprintf("%x", sha256.Sum256(slices.Concat(system, compact.Bytes()))),
	}, nil
}

// System reads the system prompt of a variant directory, such as prompts/full.
func System(dir string) (Message, error) {
	content, err := os.ReadFile(filepath.Join(dir, "system.md"))
	if err != nil {
		return Message{}, err
	}
	return Message{Role: "system", Content: string(content)}, nil
}

// SystemWithSchema appends the output schema to the system prompt, for models
// that were not trained on the format nor given the schema by their backend.
func SystemWithSchema(dir string) (Message, error) {
	system, err := System(dir)
	if err != nil {
		return Message{}, err
	}
	schema, err := os.ReadFile(filepath.Join(dir, "schema.json"))
	if err != nil {
		return Message{}, err
	}
	system.Content += "\n\n## Output format\n\n" +
		"Respond with only a JSON object, with no markdown and no other text, " +
		"that conforms to this JSON Schema:\n\n" + strings.TrimSpace(string(schema)) + "\n"
	return system, nil
}

func User(example dataset.Example) Message {
	return Message{
		Role: "user",
		Content: fmt.Sprintf(
			"<task_type>%s</task_type>\n\n<source_prompt>\n%s\n</source_prompt>\n\n<response>\n%s\n</response>",
			example.TaskType, example.Prompt, example.Response),
	}
}
