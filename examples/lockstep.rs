//! Compare races in lockstep with single ones, and time both.
//!
//!     cargo run --release --example lockstep -- <request.json> [seeds]
//!
//! The request file has one request per line. Any difference ends the program.
//! `SKILLS=1` is for requests with skills. `KEEP_GOING=1`
//! lists all differences. `VERBOSE=1` also gives the time of each request, and
//! `ONLY_LOCKSTEP=1` runs no single races.
use globalsim::PreparedRace;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let requests = std::fs::read_to_string(args.next().expect("a file with requests")).unwrap();
    let seeds: Vec<i64> = (1..=args.next().map_or(64, |n| n.parse().unwrap())).collect();
    let verbose = std::env::var_os("VERBOSE").is_some();
    let skills = std::env::var_os("SKILLS").is_some();
    let keep_going = std::env::var_os("KEEP_GOING").is_some();
    let mut different = 0;
    let quick = std::env::var_os("ONLY_LOCKSTEP").is_some();
    let (mut single, mut together) = (0., 0.);
    let mut count = 0;
    for (line, request) in requests.lines().enumerate() {
        let mut race = PreparedRace::new(request).unwrap();
        if quick {
            let mut others: Vec<_> = (0..if skills { 8 } else { 0 }).map(|_| PreparedRace::new(request).unwrap()).collect();
            for race in &mut others { race.outcome(0).unwrap(); }
            let start = Instant::now();
            if skills {
                for seeds in seeds.chunks(8) {
                    let mut races: Vec<_> = others.iter_mut().zip(seeds.iter().copied()).collect();
                    assert!(globalsim::run_together(&mut races).iter().all(Result::is_ok));
                }
            } else { assert!(race.outcomes(&seeds).iter().all(Result::is_ok)); }
            println!("{:.4} ms for a race in lockstep", start.elapsed().as_secs_f64() * 1e3 / seeds.len() as f64);
            continue;
        }
        let start = Instant::now();
        let expected: Vec<_> = seeds.iter().map(|&seed| race.outcome(seed).unwrap()).collect();
        let one = start.elapsed().as_secs_f64();
        single += one;
        let mut others: Vec<_> = (0..if skills { 8 } else { 0 }).map(|_| PreparedRace::new(request).unwrap()).collect();
        for race in &mut others { race.outcome(0).unwrap(); }
        let start = Instant::now();
        let outcomes = if skills {
            seeds.chunks(8).flat_map(|seeds| {
                let mut races: Vec<_> = others.iter_mut().zip(seeds.iter().copied()).collect();
                globalsim::run_together(&mut races)
            }).collect()
        } else { race.outcomes(&seeds) };
        let eight = start.elapsed().as_secs_f64();
        together += eight;
        if verbose { println!("request {line}: {:.2} ms, {:.2} times as fast", one * 1e3 / seeds.len() as f64, one / eight); }
        for ((seed, expected), outcome) in seeds.iter().zip(expected).zip(outcomes) {
            let outcome = outcome.unwrap();
            if keep_going {
                if expected != outcome {
                    let who: Vec<_> = (0..expected.runners.len()).filter(|&i| expected.runners[i] != outcome.runners[i]).collect();
                    println!("different: request {line}, seed {seed}, runners {who:?}, skills {}", expected.skill_events != outcome.skill_events);
                    different += 1;
                }
                continue;
            }
            for (i, (a, b)) in expected.runners.iter().zip(&outcome.runners).enumerate() {
                assert_eq!(a, b, "request {line}, seed {seed}, runner {i}");
            }
            assert_eq!(expected, outcome, "request {line}, seed {seed}");
        }
        count += seeds.len();
    }
    if different > 0 { println!("{different} of {count} races differ"); std::process::exit(1); }
    println!("{count} races are equal: {single:.3} s one by one, {together:.3} s in lockstep, {:.2} times as fast", single / together);
}
