//! Races that differ only in skills of one runner.
//!
//! Until such a skill activates, the race is the same as without it, as long as
//! it draws the same random numbers. So one race runs without any of the extra
//! skills and watches their conditions. When one would activate, the race that
//! has it goes on from a copy of a moment before and takes its own course. A
//! race whose skills never activate ends like the shared one.
//!
//! Races that cannot share a beginning run on their own, with the same result.
use crate::race_solver::{PendingSkill, Probe, StartState};
use crate::*;

/// Ticks between two copies of the shared race.
const COPY_INTERVAL: usize = 48;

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
fn join(families: &mut Vec<Family>, mut race: Race, index: usize, extra: &BTreeSet<String>) -> Result<(), Race> {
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
    let member = Member { index, unique_ids: race.unique_ids[player].clone(), order, spent: spent.clone() };
    let probes = extras.into_iter().map(|skill| Probe { race: index, skill });
    match families.iter_mut().find(|family| family.start == start) {
        Some(family) => {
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
        let mut copy = race.fork();
        let mut ticks = 0;
        while race.running() && !members.is_empty() {
            if ticks % COPY_INTERVAL == 0 && ticks > 0 { copy = race.fork(); }
            ticks += 1;
            shared.with_skills(|| race.tick());
            for index in race.field.take_activated() {
                let at = members.iter().position(|member| member.index == index).expect("it still waits");
                let member = members.swap_remove(at);
                // The skills as they were at the copy, like the rest of it.
                let extras: Vec<PendingSkill> = copy.field.watched(index);
                race.field.stop_watching(index);
                let mut own = copy.fork();
                own.field.watch(Vec::new());
                own.set_unique_ids(player, member.unique_ids.clone());
                own.field.solvers[player].borrow_mut().restore_pending(&member.order, extras);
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
