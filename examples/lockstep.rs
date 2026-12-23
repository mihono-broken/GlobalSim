//! Compare races in lockstep with single ones, and time both.
//!
//!     cargo run --release --example lockstep -- <request.json> [seeds]
//!
//! The request file has one request per line. Any difference ends the program.
//! `VERBOSE=1` also gives the time of each request, and
//! `ONLY_LOCKSTEP=1` runs no single races.
use globalsim::PreparedRace;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let requests = std::fs::read_to_string(args.next().expect("a file with requests")).unwrap();
    let seeds: Vec<i64> = (1..=args.next().map_or(64, |n| n.parse().unwrap())).collect();
    let verbose = std::env::var_os("VERBOSE").is_some();
    let quick = std::env::var_os("ONLY_LOCKSTEP").is_some();
    let (mut single, mut together) = (0., 0.);
    let mut count = 0;
    for (line, request) in requests.lines().enumerate() {
        let mut race = PreparedRace::new(request).unwrap();
        if quick {
            let start = Instant::now();
            assert!(race.outcomes(&seeds).iter().all(Result::is_ok));
            println!("{:.4} ms for a race in lockstep", start.elapsed().as_secs_f64() * 1e3 / seeds.len() as f64);
            continue;
        }
        let start = Instant::now();
        let expected: Vec<_> = seeds.iter().map(|&seed| race.outcome(seed).unwrap()).collect();
        let one = start.elapsed().as_secs_f64();
        single += one;
        let start = Instant::now();
        let outcomes = race.outcomes(&seeds);
        let eight = start.elapsed().as_secs_f64();
        together += eight;
        if verbose { println!("request {line}: {:.2} ms, {:.2} times as fast", one * 1e3 / seeds.len() as f64, one / eight); }
        for ((seed, expected), outcome) in seeds.iter().zip(expected).zip(outcomes) {
            let outcome = outcome.unwrap();
            for (i, (a, b)) in expected.runners.iter().zip(&outcome.runners).enumerate() {
                assert_eq!(a, b, "request {line}, seed {seed}, runner {i}");
            }
            assert_eq!(expected, outcome, "request {line}, seed {seed}");
        }
        count += seeds.len();
    }
    println!("{count} races are equal: {single:.3} s one by one, {together:.3} s in lockstep, {:.2} times as fast", single / together);
}
