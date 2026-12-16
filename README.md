# Distilling hallucination judges into a small language model

Replication package for a controlled experiment that compares training a small
judge on a single teacher with training it on the majority vote of three
teachers. The judges decide whether a RAG answer is hallucinated, using the QA
subset of [RAGTruth](https://github.com/ParticleMedia/RAGTruth).

## Two ways to use this repository

- **Verify the results.** The data collected in the experiment is the reference:
  the teachers' annotations and the students' answers are stored here, and the
  metrics and statistical tests are computed from them, without a GPU.
- **Repeat the experiment.** The code of every stage is included. A new run will
  not give the same answers, because language models are not fully
  deterministic and the closed-weight ones can change or be discontinued.

## Modules

| Folder | Purpose |
|---|---|
| `data/` | Teachers' annotations, judges' answers, RAGTruth download script, checksums |
| `prepare/` | Builds the binary train and test splits (Rust) |
| `annotate/` | Runs the teachers and builds the training and test inputs (Go) |
| `train/` | Trains the students with QLoRA (Python) |
| `models/` | Training record of each of the 51 students, and checksums of their [weights](#6-run-the-students-on-the-test-split) |
| `evaluate/` | Runs the students on the test split (Python) |
| `analysis/` | Metrics, statistical tests, and result tables (Python) |

## Verify the results

Requires only [uv](https://docs.astral.sh/uv/). No GPU, model, or dataset
download is needed, and it takes less than a minute on a desktop computer.

```bash
cd analysis
uv run python run.py   # rewrites results/
uv run pytest          # tests the metrics and the statistical tests
```

With the locked library versions, `git diff results/` should show no change. The
tables are in [`results/README.md`](results/README.md), and the full values are
in the CSV files next to it.

The input is `data/answers/`: the answers of the 51 students and of the untrained
model to the 875 test responses, with the human label of each one.

| Question | Test | Where |
|---|---|---|
| RQ1 to RQ3 | Paired bootstrap of the difference in F1, resampling questions and training seeds | `analysis/bootstrap.py` |
| RQ1 to RQ3, complementary | Exact McNemar test for each seed | `analysis/significance.py` |
| RQ4 | Mann-Whitney test of AUC = 0.5 | `analysis/significance.py` |
| All | Holm correction within each question (12, 8, 32, and 51 tests) | `analysis/significance.py` |

The compared treatments are listed in `analysis/experiment.py`. An answer that
is not valid JSON counts as not flagged, with zero confidence.

# Repeat the experiment

## 1. Prepare the data

Requires `curl`, `sha256sum`, and a Rust toolchain with the 2024 edition
(1.85 or newer).

```bash
data/download.sh
cargo run --release --manifest-path prepare/Cargo.toml
(cd data && sha256sum --check dataset.sha256)
```

The first command fetches RAGTruth pinned to one commit and checks its hashes.
The second keeps only QA responses whose quality is `good` and labels a
response as hallucinated when it has at least one annotated span. The third
confirms that the result is byte-identical to the data used in the experiment.

| Split | Responses | Hallucinated | Faithful | Dropped for quality |
|---|---|---|---|---|
| train | 4,892 | 1,546 (31.6%) | 3,346 | 142 |
| test | 875 | 160 (18.3%) | 715 | 25 |

## 2. Annotate with the teachers

The annotations collected in the experiment are in `data/annotations/<teacher>/`
and are the reference for every later step. This step documents how they were
obtained, and it is only needed to repeat the experiment with new annotations.
In that case, the checksums of step 3 no longer apply.

Each teacher reads the same instructions (`annotate/prompts/full/`) and judges a
response without seeing the human label. Runs can be interrupted and resumed.

### Open-weight teachers

| Name | Model | Quantization |
|---|---|---|
| `gptoss` | gpt-oss-20b | MXFP4 |
| `muse` | Muse Glimmer 30B | Q4_K_M |
| `qwen38` | Qwen3.8-27B | Q4_K_M |

They run on a pinned llama.cpp; the experiment used a GPU with 24 GB. Requires
`git`, `cmake`, a C++ compiler, CUDA, Python, `uv`, and Go 1.26 or newer.

```bash
cd annotate
open_teachers/setup.sh gptoss   # builds llama.cpp and prepares the weights
open_teachers/serve.sh gptoss 4 # keep it running in another terminal

mv ../data/annotations/gptoss ../data/annotations/gptoss.original
go run ./cmd/annotate -teacher gptoss -split train -concurrency 4
go run ./cmd/annotate -teacher gptoss -split test -concurrency 4
```

Responses already in the output file are skipped, which is why the stored
annotations are moved away first. Add `-limit 10` for a quick trial.

The reasoning of every teacher is capped at 2,048 tokens. The cap was set with
a pilot of 100 training responses per teacher: it is the smallest multiple of
1,024 above the largest 95th percentile of reasoning length.

| Pilot | Median | 95th percentile |
|---|---|---|
| `gptoss` | 596 | 1,251 |
| `muse` | 1,144 | 1,846 |
| `qwen38` | 915 | 1,678 |

### Closed-weight teachers

| Name | Model | Command line tool | Collected |
|---|---|---|---|
| `fable` | `claude-fable-5-1` | `claude` (Claude Code) | 2026-09-26 to 2026-09-30 |
| `gemini` | `gemini-3.8-flash-medium` | `agy` (Antigravity CLI) | 2026-09-27 to 2026-09-30 |
| `sol` | `gpt-6.1-sol` | `codex` (Codex CLI) | 2026-10-01 to 2026-10-02 |

All three used medium effort. Agent tools were disabled, so the model only read
the message and answered in the schema; the exact calls are in
`annotate/internal/cli/`. With the tool installed and signed in, the command is
the same:

```bash
go run ./cmd/annotate -teacher fable -split train -concurrency 4
```

## 3. Build the training sets

Requires Go 1.26 or newer and the teachers' annotations in
`data/annotations/<teacher>/train.jsonl`.

```bash
(cd annotate && go run ./cmd/trainset)
(cd data && sha256sum --check trainsets.sha256)
```

This writes the 17 training sets to `data/trainsets/<source>/<variant>/`:

| Source | Target answer | Variants |
|---|---|---|
| `fable`, `gemini`, `sol`, `gptoss`, `muse`, `qwen38` | the teacher's own answer | `full`, `verdict` |
| `majority` (closed consensus: `fable`, `gemini`, `sol`) | majority vote | `full`, `verdict` |
| `majority_open` (open consensus: `gptoss`, `muse`, `qwen38`) | majority vote | `full`, `verdict` |
| `gold` | RAGTruth human label | `verdict` |

- `full` is the whole answer (rationale, spans, verdict, and probability);
  `verdict` is only `{"is_hallucinated": ...}`.
- In a consensus, the verdict is the one given by at least two of the three
  teachers, and the target is the untouched answer of one teacher that agrees
  with it, chosen by a hash of the response id.
- Every set has the same 4,625 training and 267 validation responses, split by
  question. No annotation is filtered or corrected.

## 4. Build the test inputs

```bash
(cd annotate && go run ./cmd/evalset)
(cd data && sha256sum --check evalsets.sha256)
```

This writes the 875 test responses to `data/evalsets/`, once for each kind of
judge. Only the system prompt changes:

| File | Judge | System prompt |
|---|---|---|
| `full.jsonl` | students trained on the whole answer | the teachers' prompt |
| `verdict.jsonl` | students trained on the verdict | the same prompt, asking only for the verdict |
| `untrained.jsonl` | Qwen3-8B without fine-tuning | the teachers' prompt plus the JSON schema |

## 5. Train the students

Requires `uv` and a GPU. The experiment used rented NVIDIA RTX 4090 cards; each
training took 1.4 to 2.1 hours and at most the memory recorded in
`models/<source>/<variant>/seed<seed>/training.json`.

```bash
cd train
uv run --extra cuda python train.py fable full 42 --max-steps 5 --models /tmp/trial # quick trial
uv run --extra cuda python train.py fable full 42                                   # one student
./train_all.sh cuda                                                                 # all 51
```

Use `rocm` instead of `cuda` on AMD cards. An interrupted training continues from
its last checkpoint when the command is repeated, with slightly different final
weights than an uninterrupted one.

All students start from the same revision of Qwen3-8B and use the same
`train/recipe.json`: 4-bit NF4 with double quantization, LoRA of rank 16, two
epochs, a learning rate of 1e-4 with cosine decay, and an effective batch of 16.
Only the source, the variant, and the seed change. The seed controls the initial
LoRA weights, the order of the examples, and the dropout.

Each `training.json` in this repository describes the original training: the
hashes of its data, which match `data/trainsets.sha256`, the hardware, the
losses, and the library versions. Training again replaces the file.

## 6. Run the students on the test split

Uses the same environment as the training and needs the trained students in
`models/<source>/<variant>/seed<seed>/adapter/`. To use the 51 students of the
experiment instead of training new ones, download
[`models.zip`](https://drive.google.com/file/d/1r-ufur5MSV_MOmzSvFv1BWKRIXXmrpbT/view)
(3.4 GB), then extract and check it at the root of the repository:

```bash
echo "61ab47b5404cea8d1157c97b4dbe949fdc68788cc2036d94439aba4a57cd76f3  models.zip" | sha256sum --check
unzip -o models.zip
(cd models && sha256sum --check --quiet adapters.sha256)
```

```bash
mv data/answers data/answers.original
cd evaluate
uv run --project ../train --extra cuda python evaluate.py fable full 42  # one student
uv run --project ../train --extra cuda python evaluate.py untrained      # Qwen3-8B without fine-tuning
./evaluate_all.sh cuda                                                   # all of them
```

Responses already in the output file are skipped, which is why the stored answers
are moved away first. Add `--limit 10` for a quick trial. After running every
judge, repeat the analysis to get the results of the new run.

Each judge answers once per response, with greedy decoding and at most 1,024 new
tokens. There is no second attempt: an answer that is not valid JSON is stored
as invalid. The confidence is P(true) / (P(true) + P(false)) at the token of the
verdict.

The tests of the answer parser need no GPU:

```bash
cd evaluate && PYTHONPATH=. uv run --no-project --with pytest pytest
```

## License

The code and the data collected in the experiment are under the [MIT License](LICENSE).
The human labels, the response ids, and the passages quoted in the judges' answers
come from [RAGTruth](https://github.com/ParticleMedia/RAGTruth), also under the MIT
License ([notice](data/RAGTRUTH_LICENSE)).
