// evalset builds the test inputs of the experiment: the same conversation the
// students saw in training, without the answer.
package main

import (
	"flag"
	"fmt"
	"log"
	"path/filepath"

	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/jsonl"
	"hallucination-judges/annotate/internal/prompt"
)

type row struct {
	ID        string           `json:"id"`
	SourceID  string           `json:"source_id"`
	TaskType  string           `json:"task_type"`
	GoldLabel int              `json:"gold_label"`
	Response  string           `json:"response"`
	Messages  []prompt.Message `json:"messages"`
}

func main() {
	data := flag.String("data", "../data", "data directory of the repository")
	prompts := flag.String("prompts", "prompts", "directory with the prompt variants")
	flag.Parse()

	if err := run(*data, *prompts); err != nil {
		log.Fatal(err)
	}
}

func run(data, prompts string) error {
	examples, err := dataset.Load(filepath.Join(data, "dataset", "test.jsonl"))
	if err != nil {
		return err
	}
	full, err := prompt.System(filepath.Join(prompts, "full"))
	if err != nil {
		return err
	}
	verdict, err := prompt.System(filepath.Join(prompts, "verdict"))
	if err != nil {
		return err
	}
	// The untrained model never saw the answer format, so it gets the schema.
	untrained, err := prompt.SystemWithSchema(filepath.Join(prompts, "full"))
	if err != nil {
		return err
	}

	systems := map[string]prompt.Message{"full": full, "verdict": verdict, "untrained": untrained}
	for name, system := range systems {
		path := filepath.Join(data, "evalsets", name+".jsonl")
		if err := jsonl.Write(path, buildRows(examples, system)); err != nil {
			return err
		}
		fmt.Printf("%s: %d responses\n", path, len(examples))
	}
	return nil
}

func buildRows(examples []dataset.Example, system prompt.Message) []row {
	rows := make([]row, len(examples))
	for i, example := range examples {
		rows[i] = row{
			ID:        example.ID,
			SourceID:  example.SourceID,
			TaskType:  example.TaskType,
			GoldLabel: example.Label,
			Response:  example.Response,
			Messages:  []prompt.Message{system, prompt.User(example)},
		}
	}
	return rows
}
