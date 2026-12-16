use std::path::{Path, PathBuf};

use clap::Parser;

#[derive(Parser)]
#[command(about = "Builds the binary QA train and test splits from RAGTruth")]
pub struct Args {
    #[arg(long = "in", default_value_os_t = repo_path("data/raw/ragtruth"))]
    pub input: PathBuf,

    #[arg(long, default_value_os_t = repo_path("data/dataset"))]
    pub out: PathBuf,
}

fn repo_path(relative: &str) -> PathBuf {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("prepare/ lives inside the repository");
    repo_root.join(relative)
}
