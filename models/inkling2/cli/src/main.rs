use clap::{Parser, Subcommand};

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
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Bench => inkling2::bench::run_benchmarks()?,
    }
    Ok(())
}
