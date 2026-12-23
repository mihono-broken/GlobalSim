//! Races that differ only in skills, speed or stamina of one runner.
//!
//! Until such a skill activates, the race is the same as without it, as long as
//! it draws the same random numbers. So one race runs without any of the extra
//! skills and watches their conditions. When one would activate, the race that
//! has it goes on from a copy of a moment before and takes its own course. A
//! race whose skills never activate ends like the shared one.
//!
//! Speed and stamina matter for the first time in the last third of a race,
//! unless a skill asks for HP before. Until then, the shared race only keeps
//! count of the HP that each of the others has left. If only stamina differs,
//! they can continue together through a full spurt while all HP tests agree.
//!
//! Races that cannot share a beginning run on their own, with the same result.
use crate::race_solver::{LateStats, PendingSkill, Probe, StartState};
use crate::*;

/// Ticks between two copies of the shared race, while a skill can activate at
/// any time and while only the stats of the others wait to matter.
const COPY_INTERVAL: usize = 48;
const LATE_COPY_INTERVAL: usize = 240;
/// More than a runner covers in a tick, in metres.
const TICK_REACH: f64 = 2.5;

/// One of the races, and the skills of the player that others may not have.
pub struct Variant<'a> {
    pub race: &'a mut PreparedRace,
    pub extra_skills: &'a BTreeSet<String>,
}

/// A race that waits for its extra skills to activate.
struct Member {
    index: usize,
    unique_ids: Rc<BTreeSet<String>>,
    order: Vec<(String, usize, Option<usize>)>,
    /// Its extra skills that were over at the start, such as those that raise a stat.
    spent: Vec<String>,
    late: LateStats,
    /// Which of the followed stats these are, if they are not those of the shared race.
    followed: Option<usize>,
}

/// Races with the same beginning.
struct Family {
    start: StartState,
    /// The skills of the shared race in the places of each member's own.
    spent: Vec<String>,
    race: Race,
    members: Vec<Member>,
    probes: Vec<Probe>,
}

/// Run each variant with `seed`. All requests must be the same but for the
/// skills of the player's runner, and each result is that of
/// [`PreparedRace::outcome`].
pub fn run_variants(variants: &mut [Variant<'_>], seed: i64) -> Vec<Result<RaceOutcome, String>> {
    let mut outcomes: Vec<Option<Result<RaceOutcome, String>>> = variants.iter().map(|_| None).collect();
    let mut families: Vec<Family> = Vec::new();
    for (index, variant) in variants.iter_mut().enumerate() {
        let race = match variant.race.start(seed) {
            Ok(race) => race,
            Err(error) => { outcomes[index] = Some(Err(error)); continue; }
        };
        if let Err(race) = join(&mut families, race, index, variant.extra_skills) {
            outcomes[index] = Some(Ok(variant.race.finish(race)));
        }
    }
    for family in families { family.run(variants, &mut outcomes); }
    outcomes.into_iter().zip(variants).map(|(outcome, variant)| {
        let mut outcome = outcome.expect("every race ends")?;
        variant.race.restore_order(&mut outcome);
        Ok(outcome)
    }).collect()
}

/// Add the race to the family with its beginning, or start a new one. Gives
/// it back if it cannot share one.
fn join(families: &mut Vec<Family>, race: Race, index: usize, extra: &BTreeSet<String>) -> Result<(), Race> {
    let player = race.field.player_horse_index;
    let copyable = race.field.solvers.iter().all(|s| s.borrow().copyable());
    let mut solver = race.field.solvers[player].borrow_mut();
    let order = solver.pending_order();
    let extras = solver.take_pending(extra);
    // The state of `is_activate_any_skill` changes with every check.
    let shares = copyable && !solver.notices_pending_skills() && extras.iter().all(|sk| sk.anyskill_nodes.is_empty());
    if !shares {
        solver.restore_pending(&order, extras);
        drop(solver);
        return Err(race);
    }
    // Skills with another name and the same effect at the start make the same race.
    let spent = if extras.iter().any(|sk| solver.used_skills.contains(&sk.skill_id)) { None } else { solver.spent(extra) };
    drop(solver);
    let spent = spent.unwrap_or_default();
    let start = race.start_state(&spent);
    let late = race.field.solvers[player].borrow().late_stats();
    let member = Member { index, unique_ids: race.unique_ids[player].clone(), order, spent: spent.clone(), late,
        followed: None };
    let probes = extras.into_iter().map(|skill| Probe { race: index, skill });
    match families.iter_mut().find(|family| family.start == start) {
        Some(family) => {
            // Probes can observe the whole history, including ticks before
            // their activation window. Include every member before we start.
            family.race.field.track_lane_timers |= race.field.track_lane_timers;
            family.race.field.skip_skills &= race.field.skip_skills;
            family.members.push(member);
            family.probes.extend(probes);
        }
        None => families.push(Family { start, spent, race, members: vec![member], probes: probes.collect() }),
    }
    Ok(())
}

impl Family {
    fn run(self, variants: &[Variant<'_>], outcomes: &mut [Option<Result<RaceOutcome, String>>]) {
        let Family { mut race, mut members, probes, spent, .. } = self;
        let player = race.field.player_horse_index;
        if let [member] = &members[..] {
            // Nobody shares it, so it has its skills from the start.
            let extras = probes.into_iter().map(|probe| probe.skill).collect();
            race.field.solvers[player].borrow_mut().restore_pending(&member.order, extras);
            outcomes[member.index] = Some(Ok(variants[member.index].race.finish(race)));
            return;
        }
        // Any member's table has the skills that all of them have.
        let shared = &*variants[members[0].index].race;
        race.field.watch(probes);
        let mut late: Vec<LateStats> = Vec::new();
        {
            let mut runner = race.field.solvers[player].borrow_mut();
            let own = runner.late_stats();
            for member in members.iter_mut().filter(|member| member.late != own) {
                let known = late.iter().position(|stats| *stats == member.late);
                member.followed = Some(known.unwrap_or_else(|| { late.push(member.late); late.len() - 1 }));
            }
            runner.follow_late_stats(&late);
        }
        // Where speed starts to matter.
        let last_third = race.course.distance / 24.0 * 16.0;
        let mut copy = race.fork();
        let (mut since_copy, mut copied_late) = (0, false);
        while race.running() && !members.is_empty() {
            let position = race.field.solvers[player].borrow().pos;
            let soon = !late.is_empty() && !copied_late && position + TICK_REACH >= last_third;
            if soon || since_copy >= LATE_COPY_INTERVAL
                || (since_copy >= COPY_INTERVAL && race.field.can_activate(position)) {
                copy = race.fork();
                copied_late |= soon;
                since_copy = 0;
            }
            since_copy += 1;
            shared.with_skills(|| race.tick::<false>());
            let mut leaving = race.field.take_activated();
            if !late.is_empty() && race.field.solvers[player].borrow().late_stats_told_apart() {
                late.clear();
                leaving.extend(members.iter().filter(|member| member.followed.is_some()).map(|member| member.index));
                leaving.sort_unstable();
                leaving.dedup();
            }
            for index in leaving {
                let at = members.iter().position(|member| member.index == index).expect("it still waits");
                let member = members.swap_remove(at);
                // The skills as they were at the copy, like the rest of it.
                let extras: Vec<PendingSkill> = copy.field.watched(index);
                race.field.stop_watching(index);
                let mut own = copy.fork();
                own.field.watch(Vec::new());
                own.set_unique_ids(player, member.unique_ids.clone());
                {
                    let mut runner = own.field.solvers[player].borrow_mut();
                    if let Some(at) = member.followed { runner.take_late_stats(member.late, at); }
                    runner.follow_late_stats(&[]);
                    runner.restore_pending(&member.order, extras);
                }
                own.field.renew_priorities();
                let mut outcome = variants[index].race.finish(own);
                member.rename(&mut outcome, player, &spent);
                outcomes[index] = Some(Ok(outcome));
            }
        }
        if members.is_empty() { return; }
        // The skills of these races never activated.
        let outcome = race.outcome();
        for member in members {
            let mut outcome = outcome.clone();
            member.rename(&mut outcome, player, &spent);
            outcomes[member.index] = Some(Ok(outcome));
        }
    }
}

impl Member {
    /// Put its own spent skills in the places of the shared race's.
    fn rename(&self, outcome: &mut RaceOutcome, player: usize, shared: &[String]) {
        if self.spent == shared { return; }
        for event in outcome.skill_events.iter_mut().filter(|event| event.horse_index == player) {
            let Some(id) = event.skill_id.map(|id| id.to_string()) else { continue };
            if let Some(at) = shared.iter().position(|sid| *sid == id) {
                event.skill_id = self.spent[at].parse().ok();
                event.is_unique = self.unique_ids.contains(&self.spent[at]);
            }
        }
    }
}

impl Race {
    /// A copy that goes on independently.
    fn fork(&self) -> Race {
        let log = Rc::new((*self.log).clone());
        let field = self.field.clone();
        field.rebind();
        let race = Race {
            field,
            log,
            unique_ids: self.unique_ids.clone(),
            retail_runtime: self.retail_runtime,
            dt: self.dt,
            course: self.course,
            course_id: self.course_id,
            start_delays: self.start_delays.clone(),
            parameter_orders: self.parameter_orders.clone(),
            rushing_scores: self.rushing_scores.clone(),
            positioning_scores: self.positioning_scores.clone(),
            score_styles: self.score_styles.clone(),
            finished: self.finished.clone(),
            finished_step: self.finished_step.clone(),
            competition_events: self.competition_events.clone(),
            duel_counts: self.duel_counts.clone(),
            spot_started: self.spot_started.clone(),
            player_last_spurt_t: self.player_last_spurt_t,
            t: self.t,
            active: self.active.clone(),
            remaining: self.remaining,
            prev_pos: self.prev_pos.clone(),
        };
        for i in 0..race.field.n { race.set_hooks(i); }
        race
    }

    fn set_hooks(&self, i: usize) {
        let (activate, deactivate) = log_hooks(&self.log, i, &self.unique_ids[i]);
        let mut solver = self.field.solvers[i].borrow_mut();
        solver.set_on_skill_activate(activate);
        solver.set_on_skill_deactivate(deactivate);
    }

    fn set_unique_ids(&mut self, i: usize, ids: Rc<BTreeSet<String>>) {
        self.unique_ids[i] = ids;
        self.set_hooks(i);
    }

    fn start_state(&self, spent: &[String]) -> StartState {
        let mut state = StartState::default();
        self.field.start_state(&mut state, spent);
        for delay in &self.start_delays { state.number(delay.unwrap_or(-1.)); }
        for ranks in &self.parameter_orders { for &rank in ranks { state.count(rank); } }
        state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The example race with these skills, speed and stamina for its first runner.
    fn race(skills: &[&str], speed: f64, stamina: f64, gates: bool) -> PreparedRace {
        let mut request = json::parse(include_str!("../examples/v77-race.jsonl")).unwrap();
        let Value::Object(root) = &mut request else { panic!() };
        root.insert("playerHorseIndex".into(), json::num(0.));
        // Decoding the whole table takes longer than the race.
        root.remove("dataSignature");
        let Some(Value::Object(table)) = root.get_mut("skillData") else { panic!() };
        table.retain(|id, _| skills.contains(&id.as_str()));
        let Some(Value::Array(horses)) = root.get_mut("horses") else { panic!() };
        for (i, horse) in horses.iter_mut().enumerate() {
            let Value::Object(horse) = horse else { panic!() };
            if gates { horse.insert("gateIndex".into(), json::num(((i * 4 + 5) % 9) as f64)); }
            if i > 0 { continue; }
            horse.insert("speed".into(), json::num(speed));
            horse.insert("stamina".into(), json::num(stamina));
            horse.insert("skills".into(), Value::Array(skills.iter().map(|id| json::num(id.parse().unwrap())).collect()));
        }
        PreparedRace::new(&json::to_string(&request)).unwrap()
    }

    /// Start families of these races with one seed.
    fn families(variants: &[(&[&str], f64, f64)], own: &[&str]) -> Vec<Vec<usize>> {
        let mut families = Vec::new();
        for (index, (skills, speed, stamina)) in variants.iter().enumerate() {
            let extra = skills.iter().filter(|id| !own.contains(id)).map(|id| id.to_string()).collect();
            let race = race(skills, *speed, *stamina, false).start(5).unwrap();
            assert!(join(&mut families, race, index, &extra).is_ok());
        }
        families.iter().map(|family| family.members.iter().map(|member| member.index).collect()).collect()
    }

    #[test]
    fn lane_history_covers_prerequisites_and_variant_probes() {
        // 100051 reads proximity in a prerequisite, 200731 reads passing
        // time, and 100221 reads side blocking. 200331 uses none of them.
        for (skills, track) in [(&[][..], false), (&["200331"], false), (&["100051"], true),
            (&["200731"], true), (&["100221"], true)] {
            let mut prepared = race(skills, 1000., 1000., true);
            let mut start = prepared.start(5).unwrap();
            assert_eq!(start.field.track_lane_timers, track);
            assert_eq!(start.field.skip_skills, skills.is_empty());
            if !track {
                let optimized = prepared.finish(start.fork());
                start.field.track_lane_timers = true;
                start.field.skip_skills = false;
                assert_eq!(optimized, prepared.finish(start));
            }
        }
        let mut families = Vec::new();
        for (i, skills) in [vec![], vec!["100221"]].iter().enumerate() {
            let start = race(skills, 1000., 1000., false).start(5).unwrap();
            let extra = skills.iter().map(|id| id.to_string()).collect();
            assert!(join(&mut families, start, i, &extra).is_ok());
        }
        assert_eq!(families.len(), 1);
        assert!(families[0].race.field.track_lane_timers);
        assert!(!families[0].race.field.skip_skills);
    }

    #[test]
    fn stamina_variants_match_independent_spurts_and_exhaustion() {
        let extra = BTreeSet::new();
        for stamina in [[1300., 1200., 1100.], [1100., 400., 700.], [400., 1100., 500.]] {
            let mut races = stamina.map(|value| race(&[], 1000., value, true));
            let single: Vec<_> = races.iter_mut().map(|r| r.outcome(5)).collect();
            let mut variants: Vec<_> = races.iter_mut().map(|race| Variant { race, extra_skills: &extra }).collect();
            assert_eq!(run_variants(&mut variants, 5), single);
        }
    }

    #[test]
    fn shared_races_have_the_outcomes_of_single_ones() {
        // Final straight, corner, two stats at the start, recovery, a random place, none.
        let sets: [&[&str]; 9] = [&["200331"], &["200331", "100031"], &["200331", "200361"], &["200331", "200151"],
            &["200331", "200011"], &["200331", "200011", "200361"], &["200331", "200451"], &["200331", "200341"], &["200331"]];
        let stats = [(1000., 1000.), (1100., 1000.), (1000., 700.), (900., 1300.)];
        for (gates, seed) in [(false, 12345), (true, 1)] {
            let mut races = Vec::new();
            let mut extra: Vec<BTreeSet<String>> = Vec::new();
            for (k, set) in sets.iter().enumerate() {
                for &(speed, stamina) in &stats[..if k % 4 == 0 { 4 } else { 1 }] {
                    races.push(race(set, speed, stamina, gates));
                    extra.push(set[1..].iter().map(|id| id.to_string()).collect());
                }
            }
            let single: Vec<_> = races.iter_mut().map(|race| race.outcome(seed)).collect();
            let mut variants: Vec<_> = races.iter_mut().zip(&extra)
                .map(|(race, extra_skills)| Variant { race, extra_skills }).collect();
            assert_eq!(run_variants(&mut variants, seed), single);
        }
    }

    #[test]
    fn races_share_a_beginning_if_only_late_stats_or_waiting_skills_differ() {
        let own: &[&str] = &["200361"];
        assert_eq!(families(&[(own, 1000., 1000.), (own, 1200., 800.), (&["200361", "100031"], 1000., 1000.)], own), [vec![0, 1, 2]]);
        // One that raises a stat at the start changes the race from there on,
        // but not the one of another skill that raises it the same way.
        let (right_handed, firm) = ("200011", "200151");
        assert_eq!(families(&[(own, 1000., 1000.), (&["200361", right_handed], 1000., 1000.)], own), [vec![0], vec![1]]);
        let effects = |id: &str| {
            let table = json::parse(include_str!("../examples/v77-race.jsonl")).unwrap();
            json::to_string(table.get("skillData").unwrap().get(id).unwrap().get("alternatives").unwrap().as_array().unwrap()[0].get("effects").unwrap())
        };
        let together = families(&[(&["200361", right_handed], 1000., 1000.), (&["200361", firm], 1000., 1000.)], own).len() == 1;
        assert_eq!(together, effects(right_handed) == effects(firm));
    }
}
