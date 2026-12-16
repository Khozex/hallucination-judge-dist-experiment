use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::jsonl;

pub const SPLITS: [&str; 2] = ["train", "test"];

#[derive(Serialize)]
pub struct Example {
    pub id: String,
    pub source_id: String,
    pub task_type: String,
    pub model: String,
    pub prompt: String,
    pub response: String,
    pub label: u8,
    pub is_hallucinated: bool,
    pub hallucination_types: Vec<String>,
}

#[derive(Default)]
pub struct Split {
    pub examples: Vec<Example>,
    pub dropped_quality: usize,
}

pub struct Dataset {
    splits: BTreeMap<String, Split>,
}

#[derive(Serialize)]
struct SplitStats {
    total: usize,
    hallucinated: usize,
    clean: usize,
    dropped_quality: usize,
}

impl Dataset {
    pub fn with_splits(names: &[&str]) -> Self {
        let splits = names
            .iter()
            .map(|name| (name.to_string(), Split::default()))
            .collect();
        Dataset { splits }
    }

    pub fn split_mut(&mut self, name: &str) -> Option<&mut Split> {
        self.splits.get_mut(name)
    }
}

pub fn save(out: &Path, dataset: &Dataset) -> Result<()> {
    fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;

    for (name, split) in &dataset.splits {
        jsonl::write(&out.join(format!("{name}.jsonl")), &split.examples)?;
        write_ids(&out.join(format!("{name}_ids.txt")), &split.examples)?;
    }

    let stats: BTreeMap<&str, SplitStats> = dataset
        .splits
        .iter()
        .map(|(name, split)| (name.as_str(), split_stats(split)))
        .collect();
    write_stats(&out.join("stats.json"), &stats)?;
    print_summary(&stats);
    Ok(())
}

fn split_stats(split: &Split) -> SplitStats {
    let hallucinated = split.examples.iter().filter(|e| e.is_hallucinated).count();
    SplitStats {
        total: split.examples.len(),
        hallucinated,
        clean: split.examples.len() - hallucinated,
        dropped_quality: split.dropped_quality,
    }
}

fn write_ids(path: &Path, examples: &[Example]) -> Result<()> {
    let contents: String = examples.iter().map(|e| format!("{}\n", e.id)).collect();
    fs::write(path, contents).with_context(|| format!("writing {}", path.display()))
}

fn write_stats(path: &Path, stats: &BTreeMap<&str, SplitStats>) -> Result<()> {
    let json = serde_json::to_string_pretty(stats)?;
    fs::write(path, json).with_context(|| format!("writing {}", path.display()))
}

fn print_summary(stats: &BTreeMap<&str, SplitStats>) {
    for name in SPLITS {
        let s = &stats[name];
        let percent = 100.0 * s.hallucinated as f64 / s.total as f64;
        println!(
            "{name:<5} total={} hallucinated={} ({percent:.1}%) clean={} dropped_quality={}",
            s.total, s.hallucinated, s.clean, s.dropped_quality
        );
    }
}
