mod cli;
mod dataset;
mod jsonl;
mod ragtruth;

use anyhow::Result;
use clap::Parser;

fn main() -> Result<()> {
    let args = cli::Args::parse();

    let dataset = ragtruth::binarize(&args.input)?;
    dataset::save(&args.out, &dataset)
}
