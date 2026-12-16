use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use anyhow::{Result, bail};
use serde::Deserialize;

use crate::dataset::{Dataset, Example, SPLITS};
use crate::jsonl;

const TASK: &str = "QA";
const GOOD_QUALITY: &str = "good";

#[derive(Deserialize)]
struct Source {
    source_id: String,
    task_type: String,
    prompt: String,
}

#[derive(Deserialize)]
struct Span {
    label_type: String,
}

#[derive(Deserialize)]
struct Response {
    id: String,
    source_id: String,
    model: String,
    labels: Vec<Span>,
    split: String,
    quality: String,
    response: String,
}

pub fn binarize(input: &Path) -> Result<Dataset> {
    let sources = read_sources(&input.join("source_info.jsonl"))?;
    let mut dataset = Dataset::with_splits(&SPLITS);

    let responses_path = input.join("response.jsonl");
    for (line, response) in jsonl::read::<Response>(&responses_path)? {
        let response = response?;
        let Some(split) = dataset.split_mut(&response.split) else {
            bail!(
                "{}:{line}: unknown split {:?}",
                responses_path.display(),
                response.split
            );
        };

        let Some(source) = sources.get(&response.source_id) else {
            bail!(
                "{}:{line}: source_id {:?} has no source_info",
                responses_path.display(),
                response.source_id
            );
        };

        if source.task_type != TASK {
            continue;
        }

        if response.quality != GOOD_QUALITY {
            split.dropped_quality += 1;
            continue;
        }

        split.examples.push(to_example(response, source));
    }

    Ok(dataset)
}

fn to_example(response: Response, source: &Source) -> Example {
    let hallucination_types = hallucination_types(&response.labels);
    let is_hallucinated = !hallucination_types.is_empty();

    Example {
        id: response.id,
        source_id: response.source_id,
        task_type: source.task_type.clone(),
        model: response.model,
        prompt: source.prompt.clone(),
        response: response.response,
        label: u8::from(is_hallucinated),
        is_hallucinated,
        hallucination_types,
    }
}

fn hallucination_types(spans: &[Span]) -> Vec<String> {
    let distinct: BTreeSet<&str> = spans.iter().map(|span| span.label_type.as_str()).collect();

    distinct.into_iter().map(String::from).collect()
}

fn read_sources(path: &Path) -> Result<HashMap<String, Source>> {
    let mut sources = HashMap::new();
    for (_, source) in jsonl::read::<Source>(path)? {
        let source = source?;
        sources.insert(source.source_id.clone(), source);
    }
    Ok(sources)
}
