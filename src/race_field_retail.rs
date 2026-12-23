//! Experimental whole-field order. Ports the reconstructed Python manager;
//! matching it does not establish official-game parity.
use super::*;
use crate::retail_lane::{self, Row};
use crate::retail_rows::{ones, Rows, CAPACITY};

/// Front blocking includes finishers; the side-time counters do not. Both
/// queries observe the same post-skill positions before any runner moves.
fn blocking_sample(owner: usize, rows: &[(f32, f32, bool)], p: retail_lane::BlockParameters)
    -> (Option<(usize, f32)>, bool)
{
    let (position, lane, _) = rows[owner];
    let mut front = None;
    let mut nearest = f32::INFINITY;
    let mut side = false;
    for (i, &(other_position, other_lane, finished)) in rows.iter().enumerate() {
        if i == owner { continue; }
        let gap = other_position - position;
        let lane_gap = other_lane - lane;
        if gap > 0. && gap < p.front_distance && gap < nearest
            && lane_gap.abs() <= retail_lane::front_lane_limit(gap, p)
        {
            front = Some((i, gap));
            nearest = gap;
        }
        if !finished && gap.abs() < p.side_distance && lane_gap.abs() < p.side_lane
            && (lane_gap < 0. || lane_gap > 0.)
        { side = true; }
    }
    (front, side)
}

/// Reverse passing membership for the current ordered movement pass. A row
/// changes only after its owner moves, or after a peer-mutating callback.
#[derive(Clone, Default)]
struct PassingSnapshot {
    outgoing: Vec<u128>,
    incoming: Vec<u128>,
    behind: Vec<u128>,
    /// Whether it has everyone's targets. Only movement changes them.
    ready: bool,
}

impl PassingSnapshot {
    /// Who is behind whom in the rank order, for this tick.
    fn rank(&mut self, order: &[usize]) {
        for masks in [&mut self.outgoing, &mut self.incoming, &mut self.behind] { masks.resize(order.len(), 0); }
        let mut behind = 0_u128;
        for &i in order.iter().rev() {
            self.behind[i] = behind;
            behind |= 1_u128 << i;
        }
    }

    fn rebuild(&mut self, field: &RaceField) {
        for (i, cell) in field.solvers.iter().enumerate() {
            self.update(i, &cell.borrow().retail.as_ref().unwrap().lane.targets);
        }
    }

    fn update(&mut self, owner: usize, targets: &[usize]) {
        let mut mask = 0_u128;
        for &local in targets {
            if local >= self.outgoing.len().saturating_sub(1) { continue; }
            let target = local + usize::from(local >= owner);
            mask |= 1_u128 << target;
        }
        self.set(owner, mask);
    }

    /// `mask` has the field indices of the owner's targets.
    #[inline]
    fn set(&mut self, owner: usize, mask: u128) {
        let mut changed = self.outgoing[owner] ^ mask;
        self.outgoing[owner] = mask;
        while changed != 0 {
            let target = changed.trailing_zeros() as usize;
            self.incoming[target] ^= 1_u128 << owner;
            changed &= changed - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PassingSnapshot;

    #[test]
    fn front_and_side_samples_preserve_ties_boundaries_and_finishers() {
        use super::*;
        let block = retail_lane::BlockParameters {
            front_distance: 2., front_lane: 0.05, side_distance: 1., side_lane: 0.0625,
        };
        let rows = [
            (100., 0.5, false), (101., 0.5, false), (101., 0.5, false),
            (100.25, 0.53125, true), (100., 0.4375, false),
        ];
        for finished in [false, true] {
            let mut rows = rows;
            rows[3].2 = finished;
            let mut side_by_side = Rows { n: rows.len(), ..Default::default() };
            for (i, row) in rows.iter().enumerate() {
                side_by_side.set(i, retail_lane::Horse { point: Row { position: row.0, lane: row.1 }, speed: 0., target: 0. });
            }
            for i in 0..rows.len() {
                assert_eq!(side_by_side.blocking(i, u32::from(finished) << 3, block),
                    blocking_sample(i, &rows, block));
            }
            assert_eq!(blocking_sample(0, &rows, block), (Some((3, 0.25)), !finished));
            rows[3].0 = 102.;
            assert_eq!(blocking_sample(0, &rows, block), (Some((1, 1.)), false));
        }
    }

    #[test]
    fn passing_membership_keeps_owner_exclusion_and_replacements() {
        for n in [1, 2, 9, 18, 64, 65, 128] {
            let mut snapshot = PassingSnapshot {
                outgoing: vec![0; n], incoming: vec![0; n], behind: vec![0; n], ready: false,
            };
            let mut lists = vec![Vec::new(); n];
            for step in 0..n * 5 {
                let owner = step % n;
                lists[owner] = match step % 5 {
                    0 => (0..n.saturating_sub(1)).collect(),
                    1 => vec![0, 0, n, usize::MAX],
                    2 => vec![],
                    _ => vec![n.saturating_sub(2)],
                };
                snapshot.update(owner, &lists[owner]);
                for target in 0..n {
                    let expected = lists.iter().enumerate().fold(0_u128, |mask, (i, list)| {
                        if i != target && list.contains(&(target - usize::from(target > i))) {
                            mask | (1_u128 << i)
                        } else { mask }
                    });
                    assert_eq!(snapshot.incoming[target], expected, "n={n} step={step} target={target}");
                }
            }
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct TickBuffers {
    /// Before anyone moves and before skills, and with the moves so far.
    before: Rows,
    live: Rows,
    /// The same for a field that does not fit into `Rows`.
    roster: Vec<retail_lane::Horse>,
    peers: [Vec<retail_lane::Horse>; 2],
    points: Vec<(f32, f32, bool)>,
    advanced: Vec<(usize, f64)>,
    positions: Vec<f32>,
    lanes: Vec<f32>,
    near_lane: Vec<[bool; 3]>,
    blocking: Vec<retail_lane::BlockingSample>,
    overlap_order: retail_lane::OverlapOrder,
    passing: PassingSnapshot,
}

impl RaceField {
    /// The part of a tick before movement that belongs to skills, for the
    /// runners that have or feel any, as bits. See `lockstep.rs`.
    pub(crate) fn start_skill_tick(&self, dt: f32, busy: u32) {
        self.skill_ticks.set(self.skill_ticks.get() + 1);
        let mut indices = [0; CAPACITY];
        let mut count = 0;
        for i in ones(busy) {
            self.solvers[i].borrow_mut().prepare_retail_tick(dt, Some(self), false);
            indices[count] = i;
            count += 1;
        }
        self.run_retail_skills(&indices[..count]);
        if busy & self.lane_timer_readers == 0 { return; }
        let block = self.retail_block.unwrap();
        let mut points = [(0., 0., false); CAPACITY];
        for (point, s) in points.iter_mut().zip(&self.solvers) {
            let s = s.borrow();
            *point = (s.pos as f32, s.lane as f32, s.pos >= s.course.distance);
        }
        for i in ones(busy & self.lane_timer_readers) {
            let (front, side) = blocking_sample(i, &points[..self.n], block);
            let mut s = self.solvers[i].borrow_mut();
            s.retail.as_mut().unwrap().front_blocker = front;
            s.update_retail_blocking(dt as f64, side);
        }
    }

    /// The part after movement, with the runners that are awake, have started
    /// and whose order bands may change, the ranks
    /// before and after, and the new order. It is [`Self::update`] for the
    /// runners with skills, without the pacemaker. `ran` tells who had not
    /// finished before this tick.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn end_skill_tick(&self, dt: f32, time: f64, [busy, moved, banded]: [u32; 3], before: &[usize], ranks: &[usize], order: &[usize],
        ran: impl Fn(usize) -> bool) {
        if moved & self.lane_timer_readers != 0 {
            for i in ones(moved & self.lane_timer_readers) { self.solvers[i].borrow().update_near_lane_timers(dt as f64, Some(self)); }
        }
        self.prev_rank_of.borrow_mut().copy_from_slice(&before[..self.n]);
        if before[..self.n] != ranks[..self.n] {
            self.rank_of.borrow_mut().copy_from_slice(&ranks[..self.n]);
            self.order.borrow_mut().copy_from_slice(order);
        }
        for i in ones(banded) {
            // The bands read the rank before this pass, as in `update`.
            let s = self.solvers[i].borrow();
            crate::activation_conditions::track_order_bands(&s, time, before[i], &self.order_band_thresholds);
        }
        for i in ones(busy) {
            if before[i] == ranks[i] || !ran(i) { continue; }
            let mut s = self.solvers[i].borrow_mut();
            if before[i] < ranks[i] { s.overtake_target_no_order_down_time = 0.0; continue; }
            let target = order[ranks[i]];
            let now = s.accumulatetime.get();
            let mut cooldowns = self.overtake_cooldowns.borrow_mut();
            if now < *cooldowns.get(&(i, target)).unwrap_or(&-1.0) { continue; }
            cooldowns.insert((i, target), now + 6.0);
            s.overtake_target_no_order_up_time = 0.0;
            s.record_overtakes(1);
        }
        self.flush_skill_effects();
        self.cache_skill_activations();
    }

    fn run_retail_skills(&self, indices: &[usize]) {
        let probing = !self.probes.borrow().is_empty();
        for priority in (0..=i32::from(self.has_priority_one)).rev() {
            for &i in indices {
                let mut s = self.solvers[i].borrow_mut();
                if probing && i == self.player_horse_index {
                    let before = s.activations();
                    self.probe(&s, priority, true);
                    if !s.skip_skill_priority(priority, self) { s.process_skill_priority(Some(priority), Some(self)); }
                    if s.activations() != before { self.probe(&s, priority, false); }
                    continue;
                }
                if !s.skip_skill_priority(priority, self) { s.process_skill_priority(Some(priority), Some(self)); }
            }
        }
        self.flush_skill_effects();
    }

    pub(super) fn step_all_retail(&self, dt: f32, indices: &[usize]) {
        let mut buffers = self.retail_tick.borrow_mut();
        let TickBuffers { before, live, roster, peers, points, advanced, positions, lanes, near_lane, blocking,
            overlap_order, passing } = &mut *buffers;
        let everyone = u32::MAX.checked_shr(CAPACITY as u32 - self.n.min(CAPACITY) as u32).unwrap_or(0);
        points.clear();
        let mut straight = 0_u32;
        let mut any_straight = false;
        let mut any_finished = false;
        // Every lane cache sees the same pre-movement field.
        before.n = self.n.min(CAPACITY);
        for (i, cell) in self.solvers.iter().enumerate() {
            let s = cell.borrow();
            let on_straight = !s.course.corners.is_empty() && s.course.straights.last()
                .is_some_and(|r| r.start <= s.pos && s.pos < r.end);
            any_straight |= on_straight;
            any_finished |= s.pos >= s.course.distance;
            points.push((s.pos as f32, s.lane as f32, on_straight));
            if i >= CAPACITY { continue; }
            straight |= u32::from(on_straight) << i;
            before.set(i, retail_lane::Horse {
                point: Row { position: s.pos as f32, lane: s.lane as f32 },
                speed: s.retail.as_ref().map_or(s.current_speed as f32, |r| r.observed_speed),
                target: s.target_speed as f32,
            });
        }
        let fits = self.n <= CAPACITY && before.finite();
        if !fits {
            roster.clear();
            roster.extend(self.solvers.iter().map(|cell| {
                let s = cell.borrow();
                retail_lane::Horse {
                    point: Row { position: s.pos as f32, lane: s.lane as f32 },
                    speed: s.retail.as_ref().map_or(s.current_speed as f32, |r| r.observed_speed),
                    target: s.target_speed as f32,
                }
            }));
        }
        let block = self.retail_block.unwrap();
        let mut reuse_blocking = fits;
        blocking.resize(self.n, (None, false));
        // Who has a front blocker, and for whom that is known.
        let (mut blocked, mut known) = (0_u32, 0_u32);
        for &i in indices {
            let mut s = self.solvers[i].borrow_mut();
            s.begin_retail_duel_tick(points[i], any_straight);
            if any_straight {
                if fits {
                    let near = s.retail_duel_partners(before, straight, i);
                    s.collect_retail_duel_proximity(ones(near), self.n, dt);
                } else {
                    let near: Vec<_> = s.near_in_final_straight(points, i).collect();
                    s.collect_retail_duel_proximity(near.into_iter(), self.n, dt);
                }
            }
            s.update_retail_lane_max();
            let r = s.retail.as_ref().unwrap();
            let observation = retail_lane::LaneObservation {
                point: Row { position: points[i].0, lane: points[i].1 }, max_lane: r.lane_max,
                force_in_allowed: r.config.empty_in_move && s.phase < 1,
                vision: s.visible_distance() as f32,
            };
            let r = s.retail.as_mut().unwrap();
            reuse_blocking &= r.config.lane.block == block;
            if fits {
                let sample = r.lane.collect_rows(observation, before, i, r.config.lane);
                blocked |= u32::from(sample.0.is_some()) << i;
                known |= 1 << i;
                blocking[i] = sample;
            } else {
                r.lane.collect_roster(observation, roster, i, r.config.lane);
            }
        }
        reuse_blocking &= known == everyone;
        for &i in indices {
            self.solvers[i]
                .borrow_mut()
                .prepare_retail_tick(dt, Some(self), false);
        }
        if !self.skip_skills { self.run_retail_skills(indices); }
        // Skills have now finished their whole-field pass. Keep live rows
        // current in movement order: later runners must see earlier moves.
        // `before` still has the pre-skill observations, while the live rows
        // include immediate stat changes and moves as each runner steps.
        let track = self.track_lane_timers;
        let indexed_passing = track && self.n <= 128;
        if indexed_passing { passing.rank(&self.order.borrow()); }
        let mut finishers = 0_u32;
        if self.skip_skills && reuse_blocking && !any_finished {
            // No skill can change a target speed or move a runner between
            // observation and movement. Both passes start from identical rows.
            *live = *before;
            // The scalar reference reads finish status from the column
            // that the duel pass used for final-straight membership.
            #[cfg(test)] for row in points.iter_mut() { row.2 = false; }
        } else {
            live.n = before.n;
            for (i, cell) in self.solvers.iter().enumerate() {
                let s = cell.borrow();
                let horse = s.retail_live_horse();
                let finished = s.pos >= s.course.distance;
                if indexed_passing && (cfg!(test) || !passing.ready) {
                    passing.update(i, &s.retail.as_ref().unwrap().lane.targets);
                }
                // The lane query included finishers on both sides. Blocking
                // timers exclude finishers on the side and observe post-skill
                // coordinates, so any change invalidates the entire sample.
                reuse_blocking &= !finished && points[i].0 == horse.point.position
                    && points[i].1 == horse.point.lane;
                points[i] = (horse.point.position, horse.point.lane, finished);
                if i >= CAPACITY { continue; }
                finishers |= u32::from(finished) << i;
                live.set(i, horse);
            }
            passing.ready = true;
        }
        let live_fits = self.n <= CAPACITY && (reuse_blocking || live.finite());
        let by_rows = fits && known == everyone;
        for &i in indices {
            let (front, side) = if reuse_blocking {
                blocking[i]
            } else if live_fits {
                live.blocking(i, finishers, block)
            } else {
                blocking_sample(i, points, block)
            };
            #[cfg(test)] assert_eq!((front, side), blocking_sample(i, points, block));
            let mut s = self.solvers[i].borrow_mut();
            #[cfg(test)] {
                assert_eq!(front, self.front_blocker(i, s.pos, s.lane).map(|(j, gap)| (j, gap as f32)));
                let (inner, outer) = self.side_room(i, s.pos, s.lane);
                assert_eq!(side, inner || outer);
            }
            s.retail.as_mut().unwrap().front_blocker = front;
            if track { s.update_retail_blocking(dt as f64, side); }
            s.find_retail_place();
        }
        advanced.clear();
        for &i in indices {
            let (elapsed, dirty) = {
                let mut s = self.solvers[i].borrow_mut();
                let view = if by_rows {
                    retail_lane::Roster::Rows(retail_lane::FieldRows { owner: i, observed: before, live, blocked })
                } else {
                    let [observed, others] = &mut *peers;
                    let place = |j: usize| retail_lane::Horse {
                        point: before.point(j), speed: before.speed[j], target: before.target[j] };
                    observed.clear();
                    observed.extend((0..self.n).filter(|&j| j != i).map(|j| if fits { place(j) } else { roster[j] }));
                    others.clear();
                    others.extend(self.solvers.iter().enumerate().filter(|&(j, _)| j != i)
                        .map(|(_, cell)| cell.borrow().retail_live_horse()));
                    retail_lane::Roster::Peers(retail_lane::Peers { live: others, observed: Some(observed) })
                };
                let elapsed = s.step_forward_retail_with_roster(dt, Some(self), Some(view));
                if i < CAPACITY { live.set(i, s.retail_live_horse()); }
                if indexed_passing {
                    let targets = &s.retail.as_ref().unwrap().lane;
                    match targets.target_bits {
                        Some(bits) if by_rows => {
                            passing.set(i, bits as u128);
                            #[cfg(test)] { let set = passing.outgoing[i]; passing.update(i, &targets.targets); assert_eq!(set, passing.outgoing[i]); }
                        }
                        _ => passing.update(i, &targets.targets),
                    }
                }
                (elapsed, s.retail.as_ref().unwrap().live_roster_dirty)
            };
            if dirty {
                // A callback or an effect may have changed anyone.
                for (j, cell) in self.solvers.iter().enumerate().take(CAPACITY) {
                    live.set(j, cell.borrow().retail_live_horse());
                }
                if indexed_passing { passing.rebuild(self); }
            }
            advanced.push((i, elapsed));
            if !track { continue; }
            let overtake_times = if indexed_passing {
                let s = self.solvers[i].borrow();
                let targeted = passing.incoming[i] & passing.behind[i] != 0;
                let has_targets = passing.outgoing[i] != 0;
                let advance = |value: f64, enabled: bool| if enabled { (value as f32 + dt) as f64 } else { 0. };
                let result = (advance(s.overtake_target_time, targeted),
                    advance(s.overtake_target_no_order_up_time, has_targets),
                    advance(s.overtake_target_no_order_down_time, has_targets));
                #[cfg(test)] assert_eq!(result, self.retail_overtake_times_for(i, dt));
                result
            } else { self.retail_overtake_times_for(i, dt) };
            let mut s = self.solvers[i].borrow_mut();
            (
                s.overtake_target_time,
                s.overtake_target_no_order_up_time,
                s.overtake_target_no_order_down_time,
            ) = overtake_times;
        }
        let moved = |i: usize, lane: f32, flag: bool| {
            let mut s = self.solvers[i].borrow_mut();
            s.lane = lane as f64;
            s.retail.as_mut().unwrap().lane.force_check = flag;
        };
        positions.clear();
        lanes.clear();
        if by_rows {
            // Every runner that moved has left its new place there.
            #[cfg(test)] for (i, cell) in self.solvers.iter().enumerate() {
                let s = cell.borrow();
                assert_eq!((s.pos as f32, s.lane as f32), (live.position[i], live.lane[i]));
            }
            if live.no_overlaps() { moved(0, live.lane[0], false); }
            else { retail_lane::resolve_overlaps_with_order(&live.position[..self.n], &mut live.lane[..self.n], overlap_order, moved); }
        } else {
            for cell in &self.solvers {
                let s = cell.borrow();
                positions.push(s.pos as f32);
                lanes.push(s.lane as f32);
            }
            retail_lane::resolve_overlaps_with_order(positions, lanes, overlap_order, moved);
        }
        let (positions, lanes) = if by_rows { (&live.position[..self.n], &live.lane[..self.n]) } else { (&positions[..], &lanes[..]) };
        // Isolated hypothesis: commit new duel participants before evaluating
        // exits, so a same-tick join can sustain its existing partners.
        if any_straight {
            for &(i, elapsed) in advanced.iter() {
                if elapsed > 0. {
                    self.solvers[i].borrow_mut().prepare_retail_duel_start(elapsed, self);
                }
            }
        }
        for &(i, elapsed) in advanced.iter() {
            // Nobody else can be in a Spot Struggle.
            if elapsed > 0. && matches!(self.strategies[i], Strategy::Nige | Strategy::Oonige) {
                self.solvers[i].borrow_mut().latch_active_spot_cutoff();
            }
        }
        if track {
            // Next to whom each runner is in rank: whether the one ahead is near,
            // the one behind is near, and the one behind is in the wider corridor.
            near_lane.clear();
            near_lane.resize(self.n, [false; 3]);
            for pair in self.order.borrow().windows(2) {
                let (ahead, behind) = (pair[0], pair[1]);
                // One that was behind in rank can be ahead by now, which counts as no gap.
                let gap = (positions[ahead] as f64 - positions[behind] as f64).max(0.0);
                let lane_gap = (lanes[ahead] - lanes[behind]).abs();
                let near = gap <= 2.5 && lane_gap <= 0.0556;
                near_lane[behind][0] = near;
                near_lane[ahead][1] = near;
                // Global Skill.BehindNearParamArray[0], distinct from the narrow timer.
                near_lane[ahead][2] = gap <= 5.0 && lane_gap <= 0.15;
            }
            let (ranks, previous) = (self.rank_of.borrow(), self.prev_rank_of.borrow());
            for &(i, elapsed) in advanced.iter() {
                if !(elapsed > 0.) { continue; }
                let mut s = self.solvers[i].borrow_mut();
                #[cfg(test)] let expected = {
                    let before = s.near_lane_timers();
                    s.update_near_lane_timers(elapsed, Some(self));
                    s.set_near_lane_timers(before)
                };
                s.update_retail_near_lane_timers(elapsed, if ranks[i] == previous[i] { near_lane[i] } else { [false; 3] });
                #[cfg(test)] assert_eq!(s.near_lane_timers(), expected);
                s.update_competition_mechanics(elapsed, Some(self));
            }
        } else {
            for &(i, elapsed) in advanced.iter() {
                if elapsed > 0. {
                    self.solvers[i].borrow_mut().update_competition_mechanics(elapsed, Some(self));
                }
            }
        }
        self.update();
        if !self.skip_skills {
            self.flush_skill_effects();
            self.cache_skill_activations();
        }
    }
}
