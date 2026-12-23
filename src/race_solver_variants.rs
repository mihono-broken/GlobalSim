//! What a runner needs so that races which differ in some of its skills can
//! share their beginning. See `variants.rs`.
use super::*;

/// The state of a race at its start, to compare two races exactly.
#[derive(Default, PartialEq)]
pub(crate) struct StartState(Vec<u64>);

impl StartState {
    pub fn number(&mut self, value: f64) { self.0.push(value.to_bits()); }
    pub fn count(&mut self, value: usize) { self.0.push(value as u64); }
    pub fn text(&mut self, value: &str) {
        self.count(value.len());
        for part in value.as_bytes().chunks(8) {
            self.0.push(part.iter().fold(0, |word, &byte| word << 8 | byte as u64));
        }
    }
    fn effect(&mut self, e: &SkillEffect) {
        for value in [e.base_duration, e.modifier, e.far_modifier] { self.number(value); }
        for value in [e.effect_type as i32, e.value_usage, e.duration_usage, e.additional_activate, e.target,
            e.target_value, e.target_is_debuff as i32] { self.0.push(value as u64); }
    }
}

/// Speed, stamina and what follows from them. Nothing in a race asks for these
/// before its last third, unless a skill does.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct LateStats {
    speed: f64,
    stamina: f64,
    raw_stamina: f64,
    base_target_speed: f64,
    last_spurt_speed: f64,
    /// HP at the start, and its maximum.
    pub hp: (f64, f64),
}

/// A trigger of a skill that the running race leaves out.
#[derive(Clone)]
pub(crate) struct Probe {
    /// The race that has it.
    pub race: usize,
    pub skill: PendingSkill,
}

impl RaceSolver {
    /// Whether copies of this runner can go on independently of each other.
    /// A check that keeps its own state would be shared between them.
    pub(crate) fn copyable(&self) -> bool {
        self.retail.is_some() && self.pacer.is_none()
            && !self.pending_skills.iter().any(|sk| sk.stateful_check || sk.stateful_prerequisite)
    }

    /// Whether another pending skill of this runner can change what it does
    /// before that skill activates. Random activations choose among all
    /// pending skills, and additional activations take turns with them.
    pub(crate) fn notices_pending_skills(&self) -> bool {
        self.pending_skills.iter().flat_map(|sk| &sk.effects).any(|e| e.additional_activate != 0
            || matches!(e.effect_type, SkillType::ActivateRandomSkill | SkillType::ActivateRandomGold))
            || !self.running_skills.is_empty()
    }

    pub(crate) fn late_stats(&self) -> LateStats {
        let h = &self.horse;
        LateStats { speed: h.speed, stamina: h.stamina, raw_stamina: h.raw_stamina,
            base_target_speed: self.base_target_speed[2], last_spurt_speed: self.last_spurt_speed, hp: self.hp.amounts() }
    }

    /// Follow the HP of the others, and note when one of these stats matters.
    pub(crate) fn follow_late_stats(&mut self, others: &[LateStats]) {
        // Later stamina mechanics can also read raw stamina in the last third.
        self.different_late_speed = self.experimental_later_stamina_mechanics || others.iter().any(|other|
            other.speed != self.horse.speed || other.base_target_speed != self.base_target_speed[2]
                || other.last_spurt_speed != self.last_spurt_speed);
        self.hp.follow(others.iter().map(|stats| stats.hp).collect());
        self.late_stats_read.set(false);
    }

    pub(crate) fn late_stats_told_apart(&self) -> bool { self.late_stats_read.get() || self.hp.told_apart() }

    /// Go on with the stats of the other at this place.
    pub(crate) fn take_late_stats(&mut self, stats: LateStats, at: usize) {
        self.horse.speed = stats.speed;
        self.horse.stamina = stats.stamina;
        self.horse.raw_stamina = stats.raw_stamina;
        self.base_target_speed[2] = stats.base_target_speed;
        self.last_spurt_speed = stats.last_spurt_speed;
        self.hp.take_other(at);
    }

    /// The skills of `extra` that activated at the start and have no part in the
    /// race from there on, in the order of their activation. Only their
    /// changes to the stats are left. None if any other of them activated.
    pub(crate) fn spent(&self, extra: &BTreeSet<String>) -> Option<Vec<String>> {
        let mut spent = Vec::new();
        for (id, _, _) in &self.skill_detail_events {
            if extra.contains(id) && !spent.contains(id) { spent.push(id.clone()); }
        }
        let lists = [&self.active_target_speed_skills, &self.active_current_speed_skills, &self.active_accel_skills,
            &self.active_lane_speed_skills, &self.active_aux_skills];
        let over = |id: &String| !lists.iter().any(|list| list.iter().any(|skill| skill.skill_id == *id))
            && !self.pending_skills.iter().any(|sk| sk.skill_id == *id)
            && !self.random_active_details.keys().any(|(sid, _)| sid == id)
            && !self.waiting_skill_cooldowns.values().any(|(sid, _, _)| sid == id);
        // `is_activate_any_skill` can compare the numbers of skills.
        let compared = self.pending_skills.iter().any(|sk| !sk.anyskill_nodes.is_empty());
        (self.running_skills.is_empty() && !compared && spent.iter().all(over)).then_some(spent)
    }

    /// Everything that can differ between two races at their start if only
    /// skills do. The two requests are the same otherwise. The names of `spent`
    /// skills stay out.
    pub(crate) fn start_state(&self, state: &mut StartState, spent: &[String]) {
        let name = |state: &mut StartState, id: &str| match spent.iter().position(|sid| sid == id) {
            Some(at) => { state.count(usize::MAX); state.count(at); }
            None => state.text(id),
        };
        let h = &self.horse;
        for value in [h.power, h.guts, h.wisdom, h.raw_power,
            h.strategy as i32 as f64, self.lane, self.pos, self.start_delay, self.kakari_start, self.min_speed,
            self.target_speed, self.current_speed, self.modifiers_kakari_chance,
            self.modifiers_special_skill_duration_scaling, self.random_any_request, self.random_gold_request,
            self.gate_roll as f64, self.random_lot as f64,
            self.late_corner_overtakes as f64, self.activate_count_heal as f64, self.activate_count_last_frame as f64]
            .into_iter().chain([self.base_target_speed[0], self.base_target_speed[1]]).chain(self.activate_count.map(f64::from))
            .chain([self.modifiers_target_speed, self.modifiers_current_speed, self.modifiers_accel]
                .into_iter().flat_map(|sum| [sum.acc, sum.err]))
        { state.number(value); }
        for &value in &self.section_modifier { state.number(value); }
        if let Some(retail) = &self.retail {
            state.number(retail.force_in_coefficient as f64);
            state.number(retail.pending_hp as f64);
            state.number(retail.delay_remaining as f64);
        }
        for list in [&self.active_target_speed_skills, &self.active_current_speed_skills, &self.active_accel_skills,
            &self.active_lane_speed_skills, &self.active_aux_skills] {
            state.count(list.len());
            for skill in list {
                state.text(&skill.skill_id);
                state.number(skill.modifier);
                state.number(self.timers.get(skill.duration_timer));
            }
        }
        state.count(self.skill_detail_events.len());
        for (id, detail, t) in &self.skill_detail_events {
            name(state, id);
            state.count(*detail);
            state.number(*t);
        }
        for set in [&self.used_skills, &self.activated_green_skills, &self.random_gold_reservations] {
            state.count(set.len());
            for id in set.iter().filter(|id| !spent.contains(id)) { state.text(id); }
            for (at, _) in spent.iter().enumerate().filter(|(_, id)| set.contains(*id)) { state.count(at); }
        }
        state.count(self.running_skills.len());
        state.count(self.waiting_skill_cooldowns.len());
        state.count(self.pending_skills.len());
        for sk in &self.pending_skills {
            state.text(&sk.skill_id);
            state.text(&sk.cooldown_key);
            for value in [sk.detail_index, sk.priority as usize, sk.perspective as usize, sk.rarity as usize,
                sk.has_green_tag as usize, sk.enabled as usize, sk.anyskill_nodes.len(),
                sk.prerequisite.is_some() as usize, sk.prerequisite_satisfied as usize] { state.count(value); }
            for value in [sk.trigger.start, sk.trigger.end, sk.cooldown] { state.number(value); }
            state.count(sk.windows.len());
            for window in &sk.windows { state.number(window.start); state.number(window.end); }
            state.count(sk.effects.len());
            for effect in &sk.effects { state.effect(effect); }
        }
    }

    /// Take the pending details of these skills out, and forget the scan of them.
    pub(crate) fn take_pending(&mut self, skills: &BTreeSet<String>) -> Vec<PendingSkill> {
        let (taken, kept) = std::mem::take(&mut self.pending_skills).into_iter()
            .partition(|sk| skills.contains(&sk.skill_id));
        self.set_pending(kept);
        taken
    }

    fn set_pending(&mut self, skills: Vec<PendingSkill>) {
        self.pending_skills = skills;
        self.skill_scan = SkillScanIndex { pending_len: usize::MAX, ..Default::default() };
    }

    /// The order of the pending details, to put some back later.
    pub(crate) fn pending_order(&self) -> Vec<(String, usize, Option<usize>)> {
        self.pending_skills.iter().map(|sk| (sk.skill_id.clone(), sk.detail_index, sk.random_activation_order)).collect()
    }

    /// Put `extra` details back at their places in `order`. Details that are
    /// no longer pending stay away.
    pub(crate) fn restore_pending(&mut self, order: &[(String, usize, Option<usize>)], extra: Vec<PendingSkill>) {
        let mut left: Vec<Option<PendingSkill>> = std::mem::take(&mut self.pending_skills).into_iter()
            .chain(extra).map(Some).collect();
        let mut skills = Vec::with_capacity(left.len());
        for (id, detail, random_order) in order {
            let found = left.iter_mut().find(|sk| sk.as_ref()
                .is_some_and(|sk| sk.skill_id == *id && sk.detail_index == *detail));
            if let Some(mut sk) = found.and_then(Option::take) {
                sk.random_activation_order = *random_order;
                skills.push(sk);
            }
        }
        self.set_pending(skills);
    }

    /// Give this copy its own race's random numbers.
    pub(crate) fn rebind(&mut self, config: &Rc<RetailRuntimeConfig>) {
        self.retail.as_mut().unwrap().config = config.clone();
        self.hp.rebind(&config.random);
    }

    /// Changes with every activation of a pending skill.
    #[inline]
    pub(crate) fn activations(&self) -> u64 { self.cooldown_generation }

    /// Whether `sk` would activate if this runner had it and its turn came
    /// now. Also true if `turns_unclear` and only its live condition is open.
    pub(crate) fn would_activate(&self, sk: &PendingSkill, field: &RaceField, turns_unclear: bool) -> bool {
        self.pos >= sk.trigger.start && self.pos < sk.trigger.end
            && (sk.prerequisite.is_none() || sk.prerequisite_satisfied)
            && sk.windows.iter().any(|r| r.start <= self.pos && self.pos < r.end)
            && (turns_unclear || (self.skill_cooldown_ready(&sk.cooldown_key) && (sk.extra_condition)(self, Some(field))))
    }

    pub(crate) fn latch_prerequisite(&self, sk: &mut PendingSkill, field: &RaceField) {
        if !sk.prerequisite_satisfied && sk.prerequisite.as_ref().is_some_and(|check| check(self, Some(field))) {
            sk.prerequisite_satisfied = true;
        }
    }
}
