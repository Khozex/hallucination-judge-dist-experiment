// trainset builds the 17 training sets of the experiment. A student copies its
// source of supervision: it receives the same conversation as the teacher and
// learns to produce the same answer. No annotation is filtered or corrected.
package main

import (
	"flag"
	"fmt"
	"log"
	"path/filepath"

	"hallucination-judges/annotate/internal/annotation"
	"hallucination-judges/annotate/internal/dataset"
	"hallucination-judges/annotate/internal/jsonl"
	"hallucination-judges/annotate/internal/prompt"
)

type consensus struct {
	name     string
	teachers [3]string
}

var consensuses = []consensus{
	{name: "majority", teachers: [3]string{"fable", "gemini", "sol"}},
	{name: "majority_open", teachers: [3]string{"gptoss", "muse", "qwen38"}},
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
	examples, err := dataset.Load(filepath.Join(data, "dataset", "train.jsonl"))
	if err != nil {
		return err
	}
	sources, err := loadSources(filepath.Join(data, "annotations"), examples)
	if err != nil {
		return err
	}

	for _, source := range sources {
		for _, variant := range source.variants {
			system, err := prompt.System(filepath.Join(prompts, string(variant)))
			if err != nil {
				return err
			}
			train, val, err := buildRows(examples, source, variant, system)
			if err != nil {
				return fmt.Errorf("%s/%s: %w", source.name, variant, err)
			}
			out := filepath.Join(data, "trainsets", source.name, string(variant))
			if err := jsonl.Write(filepath.Join(out, "train.jsonl"), train); err != nil {
				return err
			}
			if err := jsonl.Write(filepath.Join(out, "val.jsonl"), val); err != nil {
				return err
			}
			fmt.Printf("%-13s %-7s train=%d val=%d\n", source.name, variant, len(train), len(val))
		}
	}
	return nil
}

// loadSources returns the six teachers, the two consensuses, and the human labels.
func loadSources(annotations string, examples []dataset.Example) ([]source, error) {
	var sources []source
	for _, c := range consensuses {
		var sets [3]annotation.Set
		for i, teacher := range c.teachers {
			set, err := annotation.Load(filepath.Join(annotations, teacher, "train.jsonl"))
			if err != nil {
				return nil, err
			}
			sets[i] = set
			sources = append(sources, teacherSource(teacher, set))
		}
		voted, err := consensusSource(c.name, sets, examples)
		if err != nil {
			return nil, err
		}
		sources = append(sources, voted)
	}
	return append(sources, humanSource(examples)), nil
}
