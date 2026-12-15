use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "inkling2", about = "Native Inkling 2 Mini Metal GPU CLI")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Runs hardware-timed Metal GPU roofline benchmarks at exact Inkling 2 Mini dimensions.
    Bench,
    /// Profiles real end-to-end forward and ExactLmHead latencies on an on-disk checkpoint.
    BenchCheckpoint {
        #[arg(long)]
        model: PathBuf,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Bench => inkling2::bench::run_benchmarks()?,
        Command::BenchCheckpoint { model } => inkling2::bench::run_checkpoint_benchmark(&model)?,
    }
    Ok(())
}
