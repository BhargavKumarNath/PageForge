use std::process::ExitCode;
use std::time::Instant;

use pageforge_sim::{run, run_episode, Sabotage};

const USAGE: &str = "usage: pageforge-sim [--seed N] [--steps N] [--shards N]    random episodes on N threads
       pageforge-sim --replay SEED                       one episode, with its event log";

fn main() -> ExitCode {
    let (mut seed, mut steps, mut shards, mut replay) = (1, 1_000_000, 4, None);
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let Some(value) = args.next().and_then(|v| v.parse::<u64>().ok()) else {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        };
        match flag.as_str() {
            "--seed" => seed = value,
            "--steps" => steps = value,
            "--shards" if value > 0 => shards = value,
            "--replay" => replay = Some(value),
            _ => {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            }
        }
    }

    if let Some(seed) = replay {
        let (result, log) = run_episode(seed, Sabotage::None, true);
        for line in log {
            println!("{line}");
        }
        return match result {
            Ok(stats) => {
                println!("\nno violation\n{stats}");
                ExitCode::SUCCESS
            }
            Err(failure) => {
                println!("\nVIOLATION: {}", failure.message);
                ExitCode::FAILURE
            }
        };
    }

    println!("seed {seed}, {steps} steps, {shards} shards");
    let start = Instant::now();
    match run(seed, steps, shards, Sabotage::None) {
        Ok(stats) => {
            println!("{stats}\nno violations in {:.0} s", start.elapsed().as_secs_f64());
            let missing = stats.never_happened();
            if steps >= 100_000 && !missing.is_empty() {
                println!("but some faults never fired: {missing:?}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Err(failure) => {
            println!("VIOLATION: {}", failure.message);
            println!("reproduce: cargo run --release -p pageforge-sim -- --replay {}", failure.seed);
            ExitCode::FAILURE
        }
    }
}
