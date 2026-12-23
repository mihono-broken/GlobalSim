//! Eight races at a time.
//!
//! The races have the same course and number of runners and advance tick by tick
//! together. Each place in a vector is one race. All steps do the float32 and
//! float64 operations of `RaceSolver::step_forward_retail_with_roster` and
//! `RaceField::step_all_retail` in the same order, and each race draws from its
//! own random numbers in the order of its runners. So every race ends with the
//! same bits as on its own.
//!
//! What happens rarely or takes a search (a new pace mode, rushing, the spurt plan,
//! starting duels) runs for one race at a time, with the functions of the
//! ordinary engine where there is one.
//!
//! Skills are not written anew. Each race with skills keeps a field of the
//! ordinary engine, whose skill pass runs between observation and movement. It
//! is told where everyone is, and `dress` gives the vectors what its skills
//! change. A runner whose skills cannot start for a while sleeps until the
//! place or time at which one may, or until its rank changes or a skill of
//! another runner reaches it.
pub(crate) use crate::eight::LANES;
use crate::eight::*;
use crate::retail_geometry::{AnimationSegment, CourseGeometry};
use crate::retail_lane::{self, Choice, OverlapOrder, SideRoom, CORRIDOR, CROWD, EDGE, STRAIGHT};
use crate::retail_physics::{bounded_stat, target_speed_indices};
use crate::retail_position_keep as pace;
use crate::retail_random::RetailRandom;
use crate::retail_rows::ones;
use crate::race_solver::{LockstepRunner, RetailRuntimeConfig, SkillEffects, SkillView};
use crate::*;

/// The game's largest field. Larger ones run one by one.
const MOST_RUNNERS: usize = 18;
/// Fewer races than this are faster one by one.
pub(crate) const FEWEST_RACES: usize = 3;
const VISION: f32 = 20.;
/// Tests that round in float64 are first made in float32. Only results closer
/// to the limit than this, far more than the rounding, need the exact test.
const MARGIN: f32 = 1e-5;
const LONGEST: f32 = MAX_RACE_SECONDS as f32;

/// Whether this processor can run races in lockstep, and this build has none
/// of the experiments that only the ordinary engine knows.
pub(crate) fn supported() -> bool {
    !cfg!(any(feature = "experimental-gap-refresh", feature = "experimental-duel-hp", feature = "experimental-spot-cutoff",
        feature = "experimental-pacemaker-staging", feature = "experimental-spot-entry-floor")) &&
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1") && is_x86_feature_detected!("popcnt")
}

/// The first float32 that is not less than `value`, so that a float32 is less
/// than one exactly if it is less than the other.
fn ceiling(value: f64) -> f32 {
    let near = value as f32;
    if near as f64 >= value { near } else { near.next_up() }
}

/// What one runner does alone.
#[derive(Clone)]
struct Runner {
    from: LockstepRunner,
    pace: pace::State,
    /// The runners that this one wants to pass, in the order it noticed them.
    passing: ([u8; MOST_RUNNERS], u8),
    duel_group: Option<usize>,
    spot_exited: bool,
    spot_latched: bool,
    spot_closed: bool,
    spot_started: bool,
    rushing_since: f64,
    finish: Option<(f64, f64)>,
    spurt: retail_spurt::SpurtState,
    /// Bits of the lanes that skills prefer.
    preference: u8,
    fights: i32,
    spurt_time: Option<f64>,
    spurt_distance: Option<f64>,
    hp_empty: bool,
    /// Rushed, and struggled for a spot, while position keep was possible.
    kept_rushing: bool,
    kept_struggling: bool,
}

/// What belongs to a race and not to a runner.
struct Whole {
    /// Shared with the race's own field, whose skills may draw too.
    rng: Rc<RefCell<RetailRandom>>,
    order: Vec<usize>,
    pacemaker: (usize, usize),
    pace_count: usize,
    pace_handed: bool,
    /// Runners with the style `Nige`, and whether spot struggles are possible.
    front_runners: usize,
    spots: bool,
    remaining: usize,
    /// Something rare that only the ordinary engine does.
    left_out: bool,
    skill_events: Vec<LoggedSkill>,
    outcome: Option<(RaceOutcome, Vec<bool>)>,
}

/// A vector for each runner.
type Rows<T> = [T; MOST_RUNNERS];

pub(crate) struct Lockstep {
    n: usize,
    course: &'static CourseData,
    config: Rc<RetailRuntimeConfig>,
    geometry: Rc<CourseGeometry>,
    /// The turn of the course's rotations: none, or the cosine of a half one.
    turn: Option<f32>,
    dt: f32,
    distance: f32,
    ticks: usize,
    /// Of a runner that has moved in every tick.
    time: f32,
    races: [Whole; LANES],
    runners: Vec<[Runner; LANES]>,
    section_starts: [f32; 23],
    straight: (f32, f32),
    any_pairs: bool,
    any_duels: bool,
    overlap: OverlapOrder,
    /// The order of runners in the first width of the course, in which each is compared with the next.
    standing: Vec<usize>,

    pos: Rows<F>,
    lane: Rows<F>,
    speed: Rows<F>,
    target: Rows<F>,
    before_pos: Rows<F>,
    before_lane: Rows<F>,
    before_speed: Rows<F>,
    lane_target: Rows<F>,
    lane_speed: Rows<F>,
    lane_rate: Rows<F>,
    lane_max: Rows<F>,
    stretch_end: Rows<F>,
    world_x: Rows<F>,
    world_z: Rows<F>,
    cooldown: Rows<F>,
    /// The lane outside to aim at from the final corner, or NaN before it.
    outward: Rows<F>,
    force_check: Rows<M>,
    force_in: Rows<F>,
    hp: Rows<F>,
    hp_max: Rows<F>,
    hp_ground: Rows<F>,
    hp_guts: Rows<F>,
    minimum: Rows<F>,
    base_minimum: Rows<F>,
    dashing: Rows<M>,
    finished: Rows<M>,
    /// Finished in this tick.
    crossing: Rows<M>,
    after_goal: Rows<F>,
    delay: Rows<F>,
    rushing: Rows<M>,
    rush_start: Rows<F>,
    pace_rushing: Rows<M>,
    pace_mode: Rows<M>,
    /// The mode is Pace Up or Pace Down, and is Pace Down.
    pace_follows: Rows<M>,
    pace_down: Rows<M>,
    pace_cooldown: Rows<F>,
    pace_interval: Rows<F>,
    pace_end: Rows<F>,
    pace_gap: Rows<F>,
    pace_factor: Rows<F>,
    planned: Rows<M>,
    spurting: Rows<M>,
    spurt_start: Rows<F>,
    spurt_speed: Rows<F>,
    slope_next: Rows<F>,
    slope_end: Rows<F>,
    uphill: Rows<M>,
    downward: Rows<M>,
    slope_up: Rows<F>,
    slope_down: Rows<F>,
    descending: Rows<M>,
    descent_left: Rows<F>,
    section_next: Rows<F>,
    section_speed: Rows<F>,
    middle: Rows<M>,
    late: Rows<M>,
    /// Base acceleration by phase, then the same uphill.
    accelerations: [Rows<F>; 6],
    spot_on: Rows<M>,
    spot_timer: Rows<F>,
    spot_speed: Rows<F>,
    dueling: Rows<M>,
    dueled: Rows<M>,
    duel_speed: Rows<F>,
    duel_accel: Rows<F>,
    rank: Rows<I>,
    /// Before a runner gets here, no race needs a new pacemaker.
    pacemaker_next: F,
    /// The conserve-power ledger of `conserve_power.rs`, for runners with
    /// more than 1,200 power.
    strong: Rows<M>,
    any_strong: bool,
    /// Races with skills, and which places have one.
    fields: [Option<Box<(Race, Rc<SkillTable>)>>; LANES],
    own_skills_f: F,
    /// Runners with modifiers in the vectors below, as bits.
    dressed: [u32; LANES],
    /// Runners that have skills or have felt one, as bits.
    busy: [u32; LANES],
    /// Those of them that have to take part in the next skill pass, and until
    /// where, when and with which rank the others need not.
    awake: [u32; LANES],
    wake_place: Rows<F>,
    wake_time: Rows<F>,
    /// The rank at the last look at the order bands.
    band_rank: Rows<[u32; LANES]>,
    /// What their own lists of visible runners and targets have.
    told: Rows<[(u32, u32); LANES]>,
    effects: SkillEffects,
    /// The speed without the skills that only show in `speed`.
    current: Rows<F>,
    shown: Rows<F>,
    speeds_up: Rows<M>,
    shift: Rows<F>,
    sideways: Rows<F>,
    vision: Rows<F>,
    any_vision: bool,
    goal: Rows<F>,
    moved: Rows<M>,
    lane_time: Rows<F>,
    lane_outward: Rows<M>,
    /// Modifiers in their order of addition.
    target_mods: Vec<Rows<F>>,
    accel_mods: Vec<Rows<F>>,
    shown_mods: Vec<Rows<F>>,
    lateral_mods: Vec<Rows<F>>,
    gauge: Rows<F>,
    gain_elapsed: Rows<F>,
    /// When the next gain is due, or infinity while the clock stands still.
    gain_due: Rows<F>,
    gain_rate: Rows<F>,
    gain_blocked: Rows<M>,
    gain_rushed: Rows<M>,
    gain_struggled: Rows<M>,
    gains_over: Rows<M>,
    /// Rates by the pace: ordinary, and Pace Down.
    gain_rates: [Rows<F>; 2],
    /// No test of this runner's HP would have come out differently with more.
    spare: Rows<M>,
    release_accel: Rows<F>,
    release_timer: Rows<F>,
    any_release: bool,
    /// How long two runners have been close, or -1.
    pairs: Vec<Rows<F>>,

    // Found anew in every tick. Bits are runners.
    visible: Rows<I>,
    catching: Rows<I>,
    targets: Rows<I>,
    front: Rows<I>,
    front_gap: Rows<F>,
    blocked: I,
    can_in: Rows<M>,
    can_out: Rows<M>,
    in_space: Rows<F>,
    out_space: Rows<F>,
    inner: Rows<I>,
    has_inner: Rows<M>,
    /// The runners up to 3 m ahead just inside and just outside.
    crowd_in: Rows<I>,
    crowd_out: Rows<I>,
}

/// A race that has not started, and what another seed and other gates change
/// about it.
pub(crate) struct Start<'a> {
    /// The same race with any seed and gates.
    pub race: &'a Race,
    /// None if it is this seed and these gates.
    pub seeded: Option<retail_initialization::Initialization>,
    /// For each gate from the inside, the place of its runner in `race`.
    pub order: Vec<usize>,
}

impl<'a> Start<'a> {
    /// `seeded` as `PreparedInitialization::initialize` gives it. Without
    /// skills, the seed only sets the random numbers, the start delays, the
    /// sections' speeds and where a runner may rush.
    pub fn new(race: &'a Race, mut seeded: retail_initialization::Initialization, order: Vec<usize>) -> Result<Self, String> {
        let runners: Vec<_> = order.iter().map(|&i| {
            let s = race.field.solvers[i].borrow();
            (s.horse.wisdom as f32, (s.modifiers_kakari_chance * 100.0) as f32)
        }).collect();
        retail_initialization::initialize_sections_and_rushing(&mut seeded, &runners,
            bundled_courses()?.get(&race.course_id.to_string()).ok_or("Missing retail course")?,
            bundled_parameters()?.get("parameters").ok_or("Missing retail parameters")?)?;
        Ok(Start { race, seeded: Some(seeded), order })
    }

    fn runner(&self, i: usize) -> Option<LockstepRunner> {
        let Some(seeded) = &self.seeded else { return self.race.field.solvers[i].borrow().lockstep_runner() };
        let mut runner = self.race.field.solvers[self.order[i]].borrow().lockstep_runner()?;
        runner.stand(&self.race.field.solvers[i].borrow())?;
        runner.seed(seeded.horses.get(i)?);
        Some(runner)
    }
}

/// Run up to eight races that have not started. None if they cannot run
/// together. A race that has to run alone after all, such as one that reaches
/// the time limit, has no outcome. The others also tell for each runner whether
/// it had HP to spare: with more stamina, the race would have been the same.
pub(crate) fn run(races: &[Start<'_>]) -> Option<Vec<Option<(RaceOutcome, Vec<bool>)>>> {
    assert!((1..=LANES).contains(&races.len()));
    if !supported() { return None; }
    let mut together = Lockstep::new(races)?;
    // Safety: `supported` has checked for the features.
    unsafe { together.finish(races.len()) };
    Some(together.races.into_iter().take(races.len()).map(|race| race.outcome).collect())
}

/// [`run`] for races with skills, each with the table of its skills. Movement
/// runs in lockstep, and each race keeps its own field, in which the ordinary
/// engine's skill pass sees where everyone is.
pub(crate) fn run_with_skills(races: Vec<(Race, Rc<SkillTable>)>) -> Option<Vec<Option<RaceOutcome>>> {
    let count = races.len();
    assert!((1..=LANES).contains(&count));
    if !supported() { return None; }
    let mut together = {
        let starts: Vec<_> = races.iter().map(|(race, _)| Start { race, seeded: None, order: Vec::new() }).collect();
        Lockstep::new(&starts)?
    };
    for (lane, (race, table)) in races.into_iter().enumerate() {
        for (i, s) in race.field.solvers.iter().enumerate() {
            let s = s.borrow();
            // A change of a stat sets it.
            s.late_stats_read.set(false);
            together.busy[lane] |= u32::from(s.has_skill_work()) << i;
            together.awake[lane] = together.busy[lane];
        }
        together.fields[lane] = Some(Box::new((race, table)));
        at_mut(std::slice::from_mut(&mut together.own_skills_f))[0][lane] = f32::from_bits(u32::MAX);
        // Its own timer ends a release.
        for row in &mut together.release_timer { at_mut(std::slice::from_mut(row))[0][lane] = f32::NEG_INFINITY; }
    }
    // Safety: `supported` has checked for the features.
    unsafe { together.finish(count) };
    Some(together.races.into_iter().take(count).map(|race| race.outcome.map(|(outcome, _)| outcome)).collect())
}

/// The value itself, in a way that the compiler cannot see through. It makes a
/// store of `pick(new, old)` to where `old` came from a masked store, which
/// takes some processors many times as long as a plain one.
macro_rules! whole {
    ($value:expr) => {{
        let mut value = $value;
        std::arch::asm!("/* {0} */", inout(ymm_reg) value.0, options(pure, nomem, nostack, preserves_flags));
        value
    }};
}

impl Lockstep {
    fn new(starts: &[Start<'_>]) -> Option<Self> {
        // Free places repeat the first race.
        let start = |lane: usize| starts.get(lane).unwrap_or(&starts[0]);
        let race = |lane: usize| start(lane).race;
        let first = race(0);
        let n = first.field.n;
        if n == 0 || n > MOST_RUNNERS { return None; }
        let config = first.field.solvers[0].borrow().lockstep_config()?;
        let geometry = config.geometry.clone()?;
        let turn = match geometry.rotation_fix {
            [0., 0., 0., 1.] => None,
            [0., 1., 0., c] => Some(c),
            _ => return None,
        };
        if geometry.segments.len() != 1001 || geometry.overrun.as_ref()?.segments.len() != 1001 { return None; }
        let block = config.lane.block;
        if !(block.front_distance <= 3. && block.side_distance <= 3.) { return None; }
        let course = first.course;
        let distance = course.distance as f32;
        if starts.iter().map(|start| start.race).any(|race| !race.retail_runtime || race.field.n != n || !std::ptr::eq(race.course, course)
            || race.dt != first.dt || race.t != 0. || race.remaining != n
) { return None; }
        let mut runners: Vec<Vec<Runner>> = Vec::with_capacity(n);
        for i in 0..n {
            runners.push((0..LANES).map(|lane| {
                Some(Runner {
                    from: start(lane).runner(i)?,
                    pace: Default::default(), passing: ([0; MOST_RUNNERS], 0), duel_group: None,
                    spot_exited: false, spot_latched: false, spot_closed: false, spot_started: false,
                    rushing_since: 0., finish: None, spurt: Default::default(), preference: 0, fights: 0, spurt_time: None, spurt_distance: None,
                    hp_empty: false, kept_rushing: false, kept_struggling: false,
                })
            }).collect::<Option<_>>()?);
        }
        let runners: Vec<[Runner; LANES]> = runners.into_iter()
            .map(|row| row.try_into().unwrap_or_else(|_| unreachable!())).collect();
        if (0..LANES).any(|lane| race(lane).field.lockstep_state().is_none()) { return None; }
        let whole = std::array::from_fn(|lane| {
            let race = race(lane);
            let (order, pacemaker, pace_count, pace_handed) = race.field.lockstep_state().unwrap();
            // Everyone stands at the start, so the first gate of the most
            // forward style sets the pace.
            let style = |i: usize| pace::base_style(runners[i][lane].from.style);
            let pacemaker = ((0..n).min_by_key(|&i| style(i)).unwrap(), pacemaker.1);
            let count = |style| race.field.exact_style_count(style);
            Whole {
                rng: match &start(lane).seeded {
                    Some(seeded) => Rc::new(RefCell::new(seeded.rng.clone())),
                    // A free place repeats the race and has its own.
                    None if lane >= starts.len() => {
                        let random = race.field.solvers[0].borrow().lockstep_config().unwrap().random.borrow().clone();
                        Rc::new(RefCell::new(random))
                    }
                    None => race.field.solvers[0].borrow().lockstep_config().unwrap().random.clone(),
                },
                order, pacemaker, pace_count, pace_handed,
                front_runners: count(Strategy::Nige),
                spots: count(Strategy::Nige) > 1 || count(Strategy::Oonige) > 1,
                remaining: n, left_out: false, skill_events: Vec::new(), outcome: None,
            }
        });
        let physics = &config.physics;
        let length = distance / 24.;
        let section_starts = crate::retail_physics::SectionIndex::new(distance).starts?;
        let row = |value: &dyn Fn(&LockstepRunner) -> f32| -> Rows<F> {
            std::array::from_fn(|i| if i < n { F::from(std::array::from_fn(|lane| value(&runners[i][lane].from))) } else { F::zero() })
        };
        let zero = [F::zero(); MOST_RUNNERS];
        let never = [F::splat(f32::INFINITY); MOST_RUNNERS];
        let no = [M::none(); MOST_RUNNERS];
        let none = [I::zero(); MOST_RUNNERS];
        let movement = config.movement;
        let straight = match course.straights.last() {
            Some(last) if !course.corners.is_empty() => (ceiling(last.start), ceiling(last.end)),
            _ => (f32::INFINITY, f32::INFINITY),
        };
        let rank = std::array::from_fn(|i| {
            let mut row = I::zero();
            if i < n {
                for lane in 0..LANES {
                    int_at_mut(std::slice::from_mut(&mut row))[0][lane] = race(lane).field.order_of(i) as u32;
                }
            }
            row
        });
        let minimum = row(&|r| r.base_minimum);
        Some(Lockstep {
            n, course, turn, distance, ticks: 0, time: 0., races: whole,
            dt: first.dt as f32,
            section_starts, straight, any_pairs: false, any_duels: false, overlap: Default::default(),
            standing: OverlapOrder::default().of(&[0.; MOST_RUNNERS][..n]).to_vec(),
            pos: row(&|r| r.position), lane: row(&|r| r.lane), speed: row(&|r| r.speed), target: row(&|r| r.target),
            before_pos: zero, before_lane: zero, before_speed: zero,
            lane_target: row(&|r| r.lane_target), lane_speed: zero,
            lane_rate: row(&|r| ((bounded_stat(r.power) as f64 * movement.power_coefficient as f64
                + movement.speed_add as f64) * movement.base_speed as f64) as f32),
            lane_max: zero, stretch_end: zero,
            world_x: row(&|r| r.world[0]), world_z: row(&|r| r.world[1]),
            cooldown: zero, outward: [F::splat(f32::NAN); MOST_RUNNERS],
            force_check: std::array::from_fn(|i| if i < n {
                M::from_bits((0..LANES).fold(0, |bits, lane| bits | u32::from(runners[i][lane].from.force_check) << lane))
            } else { M::none() }),
            force_in: row(&|r| r.force_in),
            hp: row(&|r| r.hp), hp_max: row(&|r| r.hp_max), hp_ground: row(&|r| r.hp_ground as f32),
            hp_guts: row(&|r| r.hp_guts),
            minimum: [F::splat(3.); MOST_RUNNERS], base_minimum: minimum,
            dashing: [M::all(); MOST_RUNNERS], finished: no, crossing: no, after_goal: zero,
            delay: row(&|r| r.delay), rushing: no,
            rush_start: row(&|r| match r.rushing.start_section {
                None => f32::INFINITY,
                Some((length, section)) => {
                    // The least position whose quotient reaches the section.
                    let mut start = section as f32 * length;
                    while start > 0. && start / length >= section as f32 { start = start.next_down(); }
                    while start / length < section as f32 { start = start.next_up(); }
                    start
                }
            }),
            pace_rushing: no, pace_mode: no, pace_follows: no, pace_down: no,
            pace_cooldown: zero, pace_interval: zero, pace_end: zero, pace_gap: zero,
            pace_factor: [F::splat(1.); MOST_RUNNERS],
            planned: no, spurting: no, spurt_start: never, spurt_speed: zero,
            slope_next: zero, slope_end: never, uphill: no, downward: no, slope_up: zero, slope_down: zero,
            descending: no, descent_left: zero,
            section_next: zero, section_speed: zero, middle: no, late: no,
            accelerations: std::array::from_fn(|k| row(&|r| physics.base_acceleration(crate::retail_physics::Acceleration {
                phase: k % 3, uphill: k >= 3, ..r.acceleration }))),
            spot_on: no, spot_timer: zero, spot_speed: zero,
            dueling: no, dueled: no, duel_speed: zero, duel_accel: zero, rank,
            pacemaker_next: F::zero(),
            strong: std::array::from_fn(|i| if i < n {
                M::from_bits((0..LANES).fold(0, |bits, lane| bits | u32::from(runners[i][lane].from.release.is_some()) << lane))
            } else { M::none() }),
            any_strong: runners.iter().flatten().any(|runner| runner.from.release.is_some()),
            fields: std::array::from_fn(|_| None), own_skills_f: F::zero(),
            dressed: [0; LANES], busy: [0; LANES], awake: [0; LANES], wake_place: never, wake_time: never, band_rank: [[0; LANES]; MOST_RUNNERS], told: [[(u32::MAX, u32::MAX); LANES]; MOST_RUNNERS], effects: Default::default(),
            current: row(&|r| r.speed), shown: row(&|r| r.target), speeds_up: no, shift: zero, sideways: zero,
            vision: [F::splat(VISION); MOST_RUNNERS], any_vision: false, goal: zero, moved: no,
            lane_time: zero, lane_outward: no,
            target_mods: Vec::new(), accel_mods: Vec::new(), shown_mods: Vec::new(), lateral_mods: Vec::new(),
            // The clock starts with the runner.
            gauge: zero, gain_elapsed: [F::splat(-(first.dt as f32)); MOST_RUNNERS], gain_due: [F::splat(1.); MOST_RUNNERS],
            gain_rate: zero, gain_blocked: no, gain_rushed: no, gain_struggled: no, gains_over: no,
            gain_rates: [4.2, 6.7].map(|rate: f32| row(&|r| rate * match r.style { 2 => 0.75, 4 => 0.7, _ => 1. })),
            spare: [M::all(); MOST_RUNNERS], release_accel: zero, release_timer: zero, any_release: false,
            pairs: vec![[F::splat(-1.); MOST_RUNNERS]; n],
            visible: none, catching: none, targets: none, front: none, front_gap: zero, blocked: I::zero(),
            can_in: no, can_out: no, in_space: zero, out_space: zero, inner: none, has_inner: no,
            crowd_in: none, crowd_out: none,
            runners, config, geometry,
        }).filter(|_| length > 0.)
    }

    #[target_feature(enable = "avx2,bmi1,popcnt")]
    unsafe fn finish(&mut self, count: usize) {
        // Repeated races need no result.
        while self.races[..count].iter().any(|race| race.outcome.is_none() && !race.left_out) && self.time < LONGEST {
            let waits = (0..self.n).any(|i| self.delay[i].gt(F::zero()).any());
            match (waits, self.fields.iter().any(Option::is_some)) {
                (true, true) => self.tick::<true, true>(),
                (false, true) => self.tick::<false, true>(),
                (true, false) => self.tick::<true, false>(),
                (false, false) => self.tick::<false, false>(),
            }
        }
    }

    #[inline(always)]
    fn bit(i: usize) -> I { I::splat(1 << i) }

    /// The field before anyone moves: who sees, blocks and catches whom.
    #[target_feature(enable = "avx2,bmi1,popcnt")]
    #[inline]
    unsafe fn observe(&mut self) {
        let n = self.n;
        let block = self.config.lane.block;
        let twenty = F::splat(20.);
        let (zero, one) = (F::zero(), F::splat(1.));
        let (sixteen, fifteen) = (F::splat(16.), F::splat(15.));
        let margin = F::splat(MARGIN);
        let (cone, widening) = (F::splat(0.5 * 0.1111111119389534), F::splat(0.5 * 0.6388888955116272 / VISION));
        let (front_distance, side_distance) = (F::splat(block.front_distance), F::splat(block.side_distance));
        let (front_lane, narrowing) = (F::splat(block.front_lane), F::splat(0.6 / block.front_distance * block.front_lane));
        let side_lane = F::splat(block.side_lane);
        // `Lockstep::new` has checked that both are shorter.
        let three = F::splat(3.);
        let (duel_distance, duel_lane) = (F::splat(self.config.duel_distance), F::splat(self.config.duel_lane));
        let dt = F::splat(self.dt);

        let mut on_straight = [M::none(); MOST_RUNNERS];
        let (from, until) = (F::splat(self.straight.0), F::splat(self.straight.1));
        let mut any = M::none();
        let (inside, none) = (F::splat(0.0001), F::splat(f32::INFINITY));
        for i in 0..n {
            let (pos, lane) = (self.pos[i], self.lane[i]);
            self.before_pos[i] = pos;
            self.before_lane[i] = lane;
            self.before_speed[i] = self.speed[i];
            let moved_on = pos.ge(self.stretch_end[i]).bits();
            if moved_on != 0 { self.enter_stretch(i, moved_on); }
            on_straight[i] = pos.ge(from) & pos.lt(until);
            any = any | on_straight[i];
            self.visible[i] = I::zero();
            self.catching[i] = I::zero();
            self.front_gap[i] = none;
            self.front[i] = I::zero();
            self.can_in[i] = lane.gt(inside);
            self.can_out[i] = lane.lt(self.lane_max[i]);
            self.in_space[i] = lane;
            self.out_space[i] = self.lane_max[i] - lane;
            self.inner[i] = I::zero();
            self.crowd_in[i] = I::zero();
            self.crowd_out[i] = I::zero();
        }
        let pairs = any.any() || self.any_pairs;
        self.any_pairs = any.any();
        for i in 0..n {
            let (pos, lane, speed) = (self.pos[i], self.lane[i], self.speed[i]);
            for j in i + 1..n {
                let gap = self.pos[j] - pos;
                let apart = gap.abs();
                let within = apart.le(twenty);
                if pairs {
                    let near = apart.le(duel_distance) & (self.lane[j] - lane).abs().le(duel_lane)
                        & (on_straight[i] | on_straight[j]);
                    let time = self.pairs[i][j];
                    let next = time.ge(zero).or_zero(time + dt);
                    self.pairs[i][j] = whole!(near.pick(next, F::splat(-1.)));
                }
                if !within.any() { continue; }
                let (ahead, behind) = (gap.gt(zero), gap.lt(zero));
                let lane_gap = self.lane[j] - lane;
                let beside = lane_gap.abs();
                let room = apart * widening + cone - beside;
                let mut seen = within & margin.le(room);
                let unsure = (within & room.abs().lt(margin)).bits();
                for l in ones(unsure) {
                    let (gap, lane_gap) = (at(&[apart])[0][l], at(&[beside])[0][l]);
                    set_mask(&mut seen, l, retail_lane::is_visible(gap, lane_gap, VISION));
                }
                let (me, other) = (Self::bit(i), Self::bit(j));
                self.visible[i] = self.visible[i] | seen.except(behind).or_zero_i(other);
                self.visible[j] = self.visible[j] | seen.except(ahead).or_zero_i(me);
                // A runner is caught within 15 seconds. The product decides
                // most cases, and exactly none of the others wrongly.
                let faster = speed - self.speed[j];
                let closing = faster.abs();
                let mut catch = within & one.le(apart) & apart.le(closing * sixteen);
                if catch.any() {
                    catch = catch.except((apart / closing).gt(fifteen));
                    self.catching[i] = self.catching[i] | (catch & ahead & faster.gt(zero)).or_zero_i(other);
                    self.catching[j] = self.catching[j] | (catch & behind & faster.lt(zero)).or_zero_i(me);
                }
                let crowd = apart.le(three);
                if !crowd.any() { continue; }
                let (inward, outward) = (lane_gap.lt(zero), lane_gap.gt(zero));
                let crowd = crowd & beside.lt(F::splat(CROWD));
                self.crowd_in[i] = self.crowd_in[i] | (crowd & inward).except(behind).or_zero_i(other);
                self.crowd_out[i] = self.crowd_out[i] | (crowd & outward).except(behind).or_zero_i(other);
                self.crowd_in[j] = self.crowd_in[j] | (crowd & outward).except(ahead).or_zero_i(me);
                self.crowd_out[j] = self.crowd_out[j] | (crowd & inward).except(ahead).or_zero_i(me);
                let close = apart.lt(front_distance).except(apart.same(zero));
                let room = front_lane - apart * narrowing - beside;
                let mut fits = close & margin.le(room);
                let unsure = (close & room.abs().lt(margin)).bits();
                for l in ones(unsure) {
                    let (gap, lane_gap) = (at(&[apart])[0][l], at(&[beside])[0][l]);
                    set_mask(&mut fits, l, lane_gap <= retail_lane::front_lane_limit(gap, block));
                }
                if fits.any() {
                    let mine = fits & ahead & apart.lt(self.front_gap[i]);
                    self.front_gap[i] = whole!(mine.pick(apart, self.front_gap[i]));
                    self.front[i] = whole!(mine.pick_i(I::splat(j as i32), self.front[i]));
                    let theirs = fits & behind & apart.lt(self.front_gap[j]);
                    self.front_gap[j] = whole!(theirs.pick(apart, self.front_gap[j]));
                    self.front[j] = whole!(theirs.pick_i(I::splat(i as i32), self.front[j]));
                }
                let side = apart.lt(side_distance);
                if !side.any() { continue; }
                let blocks = beside.lt(side_lane);
                let (inward, outward) = (side & inward, side & outward);
                let mut look = |who: usize, whom: usize, inward: M, outward: M| {
                    self.in_space[who] = self.in_space[who].min(inward.pick(beside, none));
                    self.out_space[who] = self.out_space[who].min(outward.pick(beside, none));
                    let inner = inward & blocks;
                    self.can_in[who] = self.can_in[who].except(inner);
                    self.can_out[who] = self.can_out[who].except(outward & blocks);
                    // The last one counts, and `whom` only grows.
                    self.inner[who] = self.inner[who].max(inner.or_zero_i(I::splat(whom as i32 + 1)));
                };
                look(i, j, inward, outward);
                look(j, i, outward, inward);
            }
        }
        let mut blocked = I::zero();
        for i in 0..n {
            blocked = blocked | self.front_gap[i].lt(none).or_zero_i(Self::bit(i));
            self.has_inner[i] = self.inner[i].nonzero();
            self.inner[i] = self.has_inner[i].or_zero_i(self.inner[i] - I::splat(1));
        }
        self.blocked = blocked;
    }

    #[cold]
    fn enter_stretch(&mut self, i: usize, races: u32) {
        for l in ones(races) {
            let stretch = self.geometry.stretch_at(at(&self.pos)[i][l]);
            at_mut(&mut self.stretch_end)[i][l] = stretch.until;
            at_mut(&mut self.lane_max)[i][l] = stretch.lane_max;
            self.runners[i][l].from.stretch = stretch;
        }
    }

    #[cold]
    fn enter_slope(&mut self, i: usize, races: u32) {
        for l in ones(races) {
            let position = at(&self.pos)[i][l];
            let from = &mut self.runners[i][l].from;
            from.slope.update(position, &self.course.slopes);
            let ends = if from.slope.region.is_some() { from.slope.end } else { f32::INFINITY };
            at_mut(&mut self.slope_next)[i][l] = from.slope.next_start;
            at_mut(&mut self.slope_end)[i][l] = ends;
            let slope = (from.slope.value as f64 / 10000.) as f32;
            let correction = |downhill| self.config.physics.slope_correction(slope, from.power, downhill);
            at_mut(&mut self.slope_up)[i][l] = correction(false);
            at_mut(&mut self.slope_down)[i][l] = correction(true);
            set_mask(&mut self.uphill[i], l, from.slope.value > 0.);
            set_mask(&mut self.downward[i], l, from.slope.value < 0.);
        }
    }

    #[cold]
    fn enter_section(&mut self, i: usize, races: u32) {
        for l in ones(races) {
            let from = &self.runners[i][l].from;
            let (section, phase) = target_speed_indices(at(&self.pos)[i][l], self.distance);
            at_mut(&mut self.section_next)[i][l] = self.section_starts.get(section).copied().unwrap_or(f32::INFINITY);
            at_mut(&mut self.section_speed)[i][l] = from.base_speed[phase] + from.sections[section];
        }
    }

    fn lane_flag(rows: &[M], i: usize, l: usize) -> bool { mask_at(rows)[i][l] != 0 }

    /// The random part of the pace controller, and the end of a mode.
    fn decide_pace(&mut self, i: usize, races: u32) {
        for l in ones(races) {
            let race = &mut self.races[l];
            let position = at(&self.pos)[i][l];
            let rank = int_at(&self.rank)[i][l] as usize;
            let style = self.runners[i][l].from.style;
            let rushing = Self::lane_flag(&self.rushing, i, l);
            let base = pace::base_style(style);
            let later_style_ahead = (0..self.n).any(|j| (int_at(&self.rank)[j][l] as usize) < rank
                && pace::base_style(self.runners[j][l].from.style) > base);
            let leader = race.pacemaker.0;
            let leader_style = self.runners[leader][l].from.style;
            let runner = &mut self.runners[i][l];
            let rushing_mode = rushing.then_some(runner.from.rushing.mode);
            let context = pace::Context {
                distance: self.distance,
                position,
                wisdom: runner.from.wisdom,
                strategy: style,
                rushing_mode,
                phase: Self::lane_flag(&self.middle, i, l) as i32 + Self::lane_flag(&self.late, i, l) as i32,
                rank,
                pacemaker_rank: int_at(&self.rank)[leader][l] as usize,
                pacemaker_style: leader_style,
                pacemaker_gap: at(&self.pos)[leader][l] - position,
                pacemaker_is_self: leader == i,
                later_style_ahead,
                ordinary_nige_count: race.front_runners,
                behind_gap: race.order.get(rank).map(|&j| (position - at(&self.pos)[j][l]).max(0.)),
                has_speed_skill: if self.fields[l].is_some() { Self::lane_flag(&self.speeds_up, i, l) }
                    else { at(&self.spot_speed)[i][l] + at(&self.duel_speed)[i][l] > 0. },
            };
            let state = &mut runner.pace;
            state.style = match rushing_mode {
                Some(1) => 3,
                Some(2) => 2,
                Some(_) => 1,
                None => base,
            };
            state.cooldown = at(&self.pace_cooldown)[i][l];
            state.interval = at(&self.pace_interval)[i][l];
            state.decide(context, &self.config.pace, &mut *race.rng.borrow_mut());
            self.show_pace(i, l);
        }
    }

    /// Copy a pace controller to the vectors.
    fn show_pace(&mut self, i: usize, l: usize) {
        let state = self.runners[i][l].pace;
        at_mut(&mut self.pace_cooldown)[i][l] = state.cooldown;
        at_mut(&mut self.pace_interval)[i][l] = state.interval;
        at_mut(&mut self.pace_factor)[i][l] = state.coefficient;
        at_mut(&mut self.pace_end)[i][l] = state.effect_end;
        at_mut(&mut self.pace_gap)[i][l] = state.exit_gap;
        set_mask(&mut self.pace_mode[i], l, state.mode.is_some());
        set_mask(&mut self.pace_down[i], l, state.mode == Some(pace::Mode::PaceDown));
        set_mask(&mut self.pace_follows[i], l, matches!(state.mode, Some(pace::Mode::PaceDown | pace::Mode::PaceUp)));
    }

    #[cold]
    fn turn_pace(&mut self, i: usize, races: u32) {
        for l in ones(races) {
            let rushing = Self::lane_flag(&self.rushing, i, l);
            let state = &mut self.runners[i][l].pace;
            state.rushing = rushing;
            state.clear();
            state.cooldown = 0.;
            state.interval = 0.;
            set_mask(&mut self.pace_rushing[i], l, rushing);
            self.show_pace(i, l);
        }
    }

    /// Keep the order in which a runner noticed the ones it wants to pass.
    fn note_targets(&mut self, i: usize, races: u32, kept: I, new: I, front: I) {
        let (kept, new, front) = (kept.array(), new.array(), front.array());
        for l in ones(races) {
            let (list, len) = &mut self.runners[i][l].passing;
            let mut count = 0;
            for k in 0..*len as usize {
                if kept[l] >> list[k] & 1 == 1 {
                    list[count] = list[k];
                    count += 1;
                }
            }
            for j in ones(new[l] as u32).chain(ones((front[l] & !(kept[l] | new[l])) as u32)) {
                list[count] = j as u8;
                count += 1;
            }
            *len = count as u8;
        }
    }

    fn step_rushing(&mut self, i: usize, races: u32) {
        for l in ones(races) {
            self.wake(i, l);
            let runner = &mut self.runners[i][l];
            let transition = runner.from.rushing.step(at(&self.pos)[i][l], self.dt, &mut *self.races[l].rng.borrow_mut());
            set_mask(&mut self.rushing[i], l, runner.from.rushing.active);
            if transition != 0 {
                if let Some(own) = &self.fields[l] { own.0.field.solvers[i].borrow_mut().rush(transition == 1, self.time); }
            }
            if transition == 1 {
                at_mut(&mut self.rush_start)[i][l] = f32::INFINITY;
                runner.from.rushing_count += 1;
                runner.rushing_since = self.time as f64;
            } else if transition == -1 {
                self.races[l].skill_events.push(LoggedSkill { ordinal: None, runner: i, skill: None,
                    t: runner.rushing_since, duration: self.time as f64 - runner.rushing_since, unique: false });
            }
        }
    }

    #[cold]
    fn plan_spurt(&mut self, i: usize, races: u32) {
        let physics = &self.config.physics;
        for l in ones(races) {
            let from = &self.runners[i][l].from;
            let rate = physics.hp_state_rate(Default::default());
            let input = retail_spurt::Input {
                distance: self.distance, position: at(&self.pos)[i][l], hp: at(&self.hp)[i][l],
                max_speed: from.spurt_speed, base_speed: from.base_speed[2], wisdom: from.wisdom,
            };
            let cost = |speed| physics.hp_per_second_with_guts_factor(speed, from.hp_speed, from.hp_ground as f32, Some(from.hp_guts), rate);
            let mut spurt = self.runners[i][l].spurt.clone();
            spurt.update(input.position, || {
                let plan = retail_spurt::choose(input, Default::default(), cost, &mut *self.races[l].rng.borrow_mut());
                // Only a full spurt needs no search, which draws random numbers.
                if plan.result != 1 { set_mask(&mut self.spare[i], l, false); }
                plan
            });
            let possible = matches!(spurt.result, 1 | 2) && spurt.start > 0.;
            at_mut(&mut self.spurt_start)[i][l] = if possible { spurt.start } else { f32::INFINITY };
            at_mut(&mut self.spurt_speed)[i][l] = spurt.speed;
            self.runners[i][l].spurt = spurt;
            set_mask(&mut self.planned[i], l, true);
        }
    }

    /// Give the vectors what a runner's skills change.
    fn dress(&mut self, i: usize, l: usize, solver: &mut race_solver::RaceSolver) {
        let mut effects = std::mem::take(&mut self.effects);
        solver.take_skill_effects(&mut effects);
        for (list, rows) in [(&effects.target, &mut self.target_mods), (&effects.accel, &mut self.accel_mods),
            (&effects.shown, &mut self.shown_mods), (&effects.lateral, &mut self.lateral_mods)] {
            while rows.len() < list.len() { rows.push([F::zero(); MOST_RUNNERS]); }
            for (k, row) in rows.iter_mut().enumerate() { at_mut(row)[i][l] = list.get(k).copied().unwrap_or(0.); }
        }
        at_mut(&mut self.release_accel)[i][l] = effects.release;
        at_mut(&mut self.shift)[i][l] = effects.current;
        at_mut(&mut self.sideways)[i][l] = effects.sideways;
        at_mut(&mut self.vision)[i][l] = effects.vision;
        self.any_vision |= effects.vision != VISION;
        at_mut(&mut self.goal)[i][l] = effects.goal;
        set_mask(&mut self.speeds_up[i], l, effects.speeds_up);
        let runner = &mut self.runners[i][l];
        runner.preference = effects.preference;
        if effects.kick != 0. {
            let speed = &mut at_mut(&mut self.current)[i][l];
            *speed = (*speed as f64 + effects.kick) as f32;
        }
        if effects.hp != 0. {
            let hp = &mut at_mut(&mut self.hp)[i][l];
            *hp = (*hp + effects.hp).max(0.).min(at(&self.hp_max)[i][l]);
            if effects.hp > 0. && Self::lane_flag(&self.late, i, l) {
                runner.spurt.pending = true;
                set_mask(&mut self.planned[i], l, false);
            }
        }
        if let Some(end) = effects.rushing_end { runner.from.rushing.forced_remaining = Some(end); }
        self.effects = effects;
    }

    /// Show a runner's skills what it did. `phase` is that of the last tick, if it may be new.
    fn show(&mut self, i: usize, l: usize, phase: Option<usize>, s: &mut race_solver::RaceSolver) {
        let targets = int_at(&self.targets)[i][l];
        let runner = &self.runners[i][l];
        s.show(SkillView {
            speed: at(&self.current)[i][l], observed_speed: at(&self.speed)[i][l], hp: at(&self.hp)[i][l],
            phase: Self::lane_flag(&self.middle, i, l) as i32 + Self::lane_flag(&self.late, i, l) as i32,
            retail_phase: phase,
            spurting: Self::lane_flag(&self.spurting, i, l), spurt: &runner.spurt, fights: runner.fights,
            struggling: Self::lane_flag(&self.spot_on, i, l),
            lane_time: at(&self.lane_time)[i][l], lane_direction: Self::lane_flag(&self.lane_outward, i, l) as i32,
            targets: (self.told[i][l].1 != targets).then_some(targets),
        });
        self.told[i][l].1 = targets;
    }

    /// The skills of one race, between observation and movement.
    fn run_skills(&mut self, l: usize) {
        if self.busy[l] == 0 { return; }
        let Some(own) = self.fields[l].take() else { return };
        let field = &own.0.field;
        let tick = field.skill_tick();
        let sleepers = self.busy[l] & !self.awake[l];
        for i in ones(sleepers) {
            if at(&self.pos)[i][l] < at(&self.wake_place)[i][l] && self.time < at(&self.wake_time)[i][l] { continue; }
            let mut s = field.solvers[i].borrow_mut();
            s.wake(tick);
            // Its phase is still the one it fell asleep with.
            self.show(i, l, None, &mut s);
            self.awake[l] |= 1 << i;
        }
        for i in ones(self.awake[l]) {
            let visible = int_at(&self.visible)[i][l];
            let told = &mut self.told[i][l].0;
            if *told != visible {
                *told = visible;
                field.solvers[i].borrow_mut().see(visible);
            }
        }
        race_solver_builder::with_skills(own.1.clone(), || field.start_skill_tick(self.dt, self.awake[l]));
        let tick = field.skill_tick();
        let mut changes = self.awake[l];
        for i in ones(!self.awake[l] & ((1 << self.n) - 1)) {
            let mut s = field.solvers[i].borrow_mut();
            if self.busy[l] >> i & 1 == 1 { if s.is_awake() { changes |= 1 << i; } }
            else if s.feels_skills() {
                changes |= 1 << i;
                // It has missed the ticks before.
                s.accumulatetime.set(self.time as f64);
            }
        }
        for i in ones(changes) {
            let mut s = field.solvers[i].borrow_mut();
            let has = s.has_modifiers();
            if has || self.dressed[l] >> i & 1 == 1 {
                self.dress(i, l, &mut s);
                self.dressed[l] = self.dressed[l] & !(1 << i) | u32::from(has) << i;
            }
            // The constants of this module come from the stats at the start.
            if s.late_stats_read.get() { self.races[l].left_out = true; }
        }
        self.busy[l] |= changes;
        self.awake[l] = changes;
        // Whoever has had its turn may sleep, except for one that reads timers of every tick.
        if (0..self.n).all(|i| at(&self.delay)[i][l] <= 0.) {
            for i in ones(changes & !field.lane_timer_readers) {
                let place = field.solvers[i].borrow_mut().sleep(tick, field);
                let Some((place, time)) = place else { continue };
                at_mut(&mut self.wake_place)[i][l] = place;
                at_mut(&mut self.wake_time)[i][l] = time;
                self.awake[l] &= !(1 << i);
            }
        }
        self.fields[l] = Some(own);
    }

    /// Wake a runner in the middle of a tick.
    fn wake(&mut self, i: usize, l: usize) {
        if self.busy[l] >> i & 1 == 0 || self.awake[l] >> i & 1 == 1 { return; }
        let Some(own) = &self.fields[l] else { return };
        own.0.field.solvers[i].borrow_mut().wake(own.0.field.skill_tick());
        self.awake[l] |= 1 << i;
    }

    /// Tell the race's own field what has happened in this tick. `before` has
    /// the ranks until now.
    fn end_skills(&mut self, l: usize, before: &Rows<I>) {
        if self.fields[l].is_none() { return; }
        for i in ones(self.busy[l] & !self.awake[l]) {
            if int_at(before)[i][l] != int_at(&self.rank)[i][l] || Self::lane_flag(&self.crossing, i, l) { self.wake(i, l); }
        }
        let own = self.fields[l].take().unwrap();
        let field = &own.0.field;
        let boundaries = retail_physics::phase_boundaries(self.distance);
        for (i, s) in field.solvers.iter().enumerate() {
            s.borrow_mut().stand_at(at(&self.pos)[i][l], at(&self.lane)[i][l]);
        }
        let (mut moved, mut banded) = (0, 0);
        for i in ones(self.busy[l]) {
            // Every rank pass from five seconds on counts, but the same rank again changes nothing.
            let rank = int_at(before)[i][l];
            if self.band_rank[i][l] != rank {
                banded |= 1 << i;
                if self.time >= 5. { self.band_rank[i][l] = rank; }
            }
        }
        for i in ones(self.awake[l]) {
            let mut s = field.solvers[i].borrow_mut();
            if Self::lane_flag(&self.crossing, i, l) { s.end_skills(); }
            let started = at(&self.delay)[i][l] <= 0.;
            moved |= u32::from(started) << i;
            let from = at(&self.before_pos)[i][l];
            let phase = if started { boundaries.iter().filter(|&&boundary| from >= boundary).count() } else { 0 };
            self.show(i, l, Some(phase), &mut s);
        }
        let ranks = |rows: &Rows<I>| -> Rows<usize> { std::array::from_fn(|i| int_at(rows)[i][l] as usize) };
        field.end_skill_tick(self.dt, self.time as f64, [self.awake[l], moved, banded], &ranks(before), &ranks(&self.rank), &self.races[l].order,
            |i| at(&self.before_pos)[i][l] < self.distance);
        own.0.log.place_started(field);
        self.fields[l] = Some(own);
    }

    /// How long runners pass or are passed, for the skills that read it.
    fn time_passing(&self, i: usize) {
        for l in 0..LANES {
            let Some(own) = &self.fields[l] else { continue };
            if self.busy[l] & own.0.field.lane_timer_readers & 1 << i == 0 { continue; }
            let mut s = own.0.field.solvers[i].borrow_mut();
            let rank = int_at(&self.rank)[i][l];
            let targeted = (0..self.n).any(|j| int_at(&self.rank)[j][l] > rank && int_at(&self.targets)[j][l] >> i & 1 == 1);
            let passes = int_at(&self.targets)[i][l] != 0;
            let advance = |value: f64, on: bool| if on { (value as f32 + self.dt) as f64 } else { 0. };
            s.overtake_target_time = advance(s.overtake_target_time, targeted);
            s.overtake_target_no_order_up_time = advance(s.overtake_target_no_order_up_time, passes);
            s.overtake_target_no_order_down_time = advance(s.overtake_target_no_order_down_time, passes);
        }
    }

    /// `release_conserve_power_now`
    #[cold]
    fn release_power(&mut self, i: usize, races: u32) {
        for l in ones(races) {
            self.wake(i, l);
            if let Some(own) = self.fields[l].take() {
                let runner = &self.runners[i][l];
                let mut s = own.0.field.solvers[i].borrow_mut();
                s.release_kept_power(at(&self.gauge)[i][l], runner.kept_struggling, runner.kept_rushing, &own.0.field);
                self.dress(i, l, &mut s);
                drop(s);
                self.fields[l] = Some(own);
                continue;
            }
            let runner = &self.runners[i][l];
            let (mut accel, start) = runner.from.release.unwrap();
            let position = at(&self.pos)[i][l] as f64;
            if position < start {
                // The skill pass of a later tick would release it.
                self.races[l].left_out = true;
                continue;
            }
            let duration = crate::conserve_power::release_duration(at(&self.gauge)[i][l], self.course.distance, self.course.distance_type);
            if position >= self.course.distance || duration < 0.2_f32 as f64 { continue; }
            if runner.kept_struggling { accel *= 0.98; }
            if runner.kept_rushing { accel *= 0.8; }
            at_mut(&mut self.release_accel)[i][l] = accel as f32;
            at_mut(&mut self.release_timer)[i][l] = -(duration as f32);
            self.any_release = true;
        }
    }

    /// `retail_lane::passing_target`
    fn passing(&self, i: usize, l: usize) -> f32 {
        let (pos, lane) = (at(&self.pos), at(&self.lane));
        let seen_pos = at(&self.before_pos);
        let (own, own_lane) = (pos[i][l], lane[i][l]);
        let phase = Self::lane_flag(&self.middle, i, l) as i32 + Self::lane_flag(&self.late, i, l) as i32;
        let side = SideRoom {
            can_in: Self::lane_flag(&self.can_in, i, l), can_out: Self::lane_flag(&self.can_out, i, l),
            in_space: at(&self.in_space)[i][l], out_space: at(&self.out_space)[i][l],
            inner_blocker: None, inner_blocker_index: None,
        };
        let mut choice = Choice::new(own_lane, phase, self.runners[i][l].preference, at(&self.lane_max)[i][l], self.config.lane.block.side_lane, side);
        let visible = int_at(&self.visible)[i][l];
        let clear = |choice: &Choice, candidate: f32, end: f32, low: f32, high: f32| {
            choice.open(candidate) && !ones(visible).any(|j| (own <= pos[j][l]) & (pos[j][l] <= end)
                & (low <= lane[j][l]) & (lane[j][l] <= high))
        };
        let mut nearest = f32::MAX;
        let (list, len) = &self.runners[i][l].passing;
        for &root in &list[..*len as usize] {
            let root = root as usize;
            nearest = nearest.min(pos[root][l]);
            for (direction, crowds) in [(-1., int_at(&self.crowd_in)), (1., int_at(&self.crowd_out))] {
                let mut edge = root;
                loop {
                    let mut next = None;
                    let mut widest = f32::NEG_INFINITY;
                    for j in ones(crowds[edge][l] & !(1 << i)) {
                        if direction * (lane[j][l] - lane[edge][l]) > 0. {
                            // The first of equal lanes stays.
                            let there = direction * lane[j][l];
                            if next.is_none() || there > widest { next = Some(j); widest = there; }
                        }
                    }
                    let Some(next) = next else { break };
                    edge = next;
                }
                let candidate = lane[edge][l] + direction * EDGE;
                if choice.cost(candidate) <= choice.score && clear(&choice, candidate, pos[edge][l] + 0.5, candidate - CORRIDOR, candidate + CORRIDOR) {
                    choice.consider(candidate, Some(seen_pos[root][l]), direction);
                }
            }
        }
        let (straight, low, high) = choice.straight();
        if choice.cost(straight) <= choice.score && clear(&choice, straight, nearest + 3., low, high) { choice.consider(straight, None, 0.); }
        choice.best
    }

    /// Where the course is at these distances, and the way to its outside.
    #[inline(always)]
    unsafe fn places(&self, position: F) -> (F, F, D, D) {
        let course: *const AnimationSegment = self.geometry.segments.as_ptr();
        let distance = F::splat(self.distance);
        let (mut within, mut length) = (position, distance);
        let mut segments = [course; LANES];
        let over = position.gt(distance).bits();
        if over != 0 {
            let overrun = self.geometry.overrun.as_ref().unwrap();
            for l in ones(over) {
                at_mut(std::slice::from_mut(&mut within))[0][l] = (at(&[position])[0][l] - self.distance) % overrun.distance;
                at_mut(std::slice::from_mut(&mut length))[0][l] = overrun.distance;
                segments[l] = overrun.segments.as_ptr();
            }
        }
        let sample = ((within.wide() / length.wide()) * D::splat(1000.)).round();
        let index = sample.truncated();
        let t = sample - index.float();
        let rows = index.array();
        // `Lockstep::new` has checked both animations, which have 1001 samples.
        let rows: [*const AnimationSegment; LANES] = std::array::from_fn(|l| segments[l].add((rows[l] as u32).min(1000) as usize));
        let [x, x_delta, z, z_delta] = columns_f64(rows.map(|row| row.cast()));
        let [q0, q1, q2, q3, d0, d1, d2, d3] = columns_f32(rows.map(|row| row.cast::<f32>().add(8)));
        let wide = t.wide();
        let x = (x + x_delta * wide).round();
        let z = (z + z_delta * wide).round();
        let [qx, qy, qz, qw] = [q0 + d0 * t, q1 + d1 * t, q2 + d2 * t, q3 + d3 * t];
        let norm = (((qx * qx + qy * qy) + qz * qz) + qw * qw).sqrt();
        // The last sample is not normalized.
        let norm = index.same(I::splat(1000)).pick(F::splat(1.), norm);
        let [qx, qy, qz, qw] = [qx / norm, qy / norm, qz / norm, qw / norm];
        let [qx, qy, qz, qw] = match self.turn {
            None => [qx, qy, qz, qw],
            Some(c) => { let c = F::splat(c); [qx * c - qz, qw + qy * c, qz * c + qx, qw * c - qy] }
        };
        let (twice_y, twice_z) = (qy * F::splat(2.), qz * F::splat(2.));
        (x, z, D::splat(1.) - ((qy * twice_y).wide() + (qz * twice_z).wide()),
            (qx * twice_z).wide() - (qw * twice_y).wide())
    }

    /// One tick of all races. `GATE` is set while a runner waits at the start,
    /// and `SKILLS` if a race has a field of its own.
    #[target_feature(enable = "avx2,bmi1,popcnt")]
    unsafe fn tick<const GATE: bool, const SKILLS: bool>(&mut self) {
        let n = self.n;
        let config = self.config.clone();
        let physics = &*config.physics;
        let dt = F::splat(self.dt);
        let (zero, one) = (F::zero(), F::splat(1.));
        let everyone = M::all();
        self.time += self.dt;
        let clock = self.time;
        self.observe();
        let own_skills = M(self.own_skills_f.0);
        if SKILLS {
            if self.any_vision { self.look_further(); }
            for l in 0..LANES { self.run_skills(l); }
            for i in 0..n {
                let mut shown = self.target[i];
                for row in &self.shown_mods { shown = shown + row[i]; }
                self.shown[i] = shown;
            }
        }

        // Constants of the steps below.
        let block = config.lane.block;
        let distance = F::splat(self.distance);
        let section_metres = (self.distance / 24.).floor();
        let pace_from = F::splat(section_metres * (config.pace.start_section - 1.));
        let pace_until = F::splat(section_metres * config.pace.end_section);
        let first_move = self.geometry.first_move_lane_point;
        let corner = F::splat(self.course.corners.last().map_or(f32::INFINITY, |c| c.start as f32));
        let boundaries = retail_physics::phase_boundaries(self.distance);
        let movement = config.movement;
        let lateral = D::splat((movement.acceleration as f64 * movement.base_speed as f64) * self.dt as f64);
        let dash_limit = F::splat(physics.start_dash_speed(self.distance));
        let world_scale = F::splat(self.geometry.distance_to_world);
        let hp_speed = F::splat(physics.course_speed(self.distance));
        let any_spots = self.races.iter().any(|race| race.spots);
        let close = |a: F, b: F| (a - b).abs().lt((F::splat(1e-6) * a.abs().max(b.abs())).max(F::splat(1.1210387714598537e-44)));

        for i in 0..n {
            let pos = self.pos[i];
            let lane = self.lane[i];
            let finished = self.finished[i];
            if finished.any() { self.after_goal[i] = finished.pick(self.after_goal[i] + dt, self.after_goal[i]); }
            if any_spots { self.spot_timer[i] = self.spot_timer[i] + dt; }
            if self.any_release {
                self.release_timer[i] = self.release_timer[i] + dt;
                self.release_accel[i] = self.release_timer[i].lt(zero).or_zero(self.release_accel[i]);
            }
            if self.ticks > 0 {
                let changes = (pos.ge(self.slope_next[i]) | pos.gt(self.slope_end[i])).bits();
                if changes != 0 { self.enter_slope(i, changes); }
            }

            let dashing = self.dashing[i];
            let front = self.front[i];
            let blocked = self.front_gap[i].lt(F::splat(f32::INFINITY));
            let is_blocked = blocked.any();
            let mut minimum = dashing.pick(F::splat(3.), self.base_minimum[i]);
            if is_blocked {
                let theirs = gather(&self.minimum, front);
                minimum = blocked.except(dashing).pick(minimum.min(theirs), minimum);
            }
            minimum = finished.pick(F::splat(5.), minimum);
            self.minimum[i] = minimum;

            // Everything below only changes the races whose runner has started.
            let mut go = everyone;
            let mut fraction = D::splat(1.);
            if GATE {
                let waited = self.delay[i];
                let left = waited.gt(zero).pick(waited - dt, waited);
                go = !(waited.gt(zero) & left.gt(zero));
                fraction = left.lt(zero).pick(left.neg(), dt).wide() / dt.wide();
                self.delay[i] = whole!(go.pick(zero, left));
            }
            macro_rules! set {
                ($place:expr, $value:expr) => {{ let value = $value; $place = if GATE { whole!(go.pick(value, $place)) } else { value }; }};
            }
            macro_rules! set_m {
                ($place:expr, $value:expr) => {{ let value = $value; $place = if GATE { whole!(go.pick_m(value, $place)) } else { value }; }};
            }
            let racing = go.except(finished);

            // Pace
            let turned = ((self.rushing[i] ^ self.pace_rushing[i]) & racing).bits();
            if turned != 0 { self.turn_pace(i, turned); }
            let window = pos.ge(pace_from) & pos.lt(pace_until);
            let mode = self.pace_mode[i] & racing;
            if self.any_strong && window.any() {
                let kept = window & racing & self.strong[i];
                let (rushed, struggled) = ((kept & self.rushing[i]).bits(), (kept & self.spot_on[i]).bits());
                for l in ones(rushed) { self.runners[i][l].kept_rushing = true; }
                for l in ones(struggled) { self.runners[i][l].kept_struggling = true; }
            }
            if (window | mode).any() {
                let mut decide = M::none();
                let waits = (window & racing).except(mode);
                if waits.any() {
                    let timer = self.pace_cooldown[i];
                    let timer = (waits & timer.gt(zero)).pick(timer - dt, timer);
                    self.pace_cooldown[i] = timer;
                    let ready = waits.except(timer.gt(zero));
                    let timer = self.pace_interval[i];
                    let timer = (ready & timer.gt(zero)).pick(timer - dt, timer);
                    decide = ready.except(timer.gt(zero));
                    self.pace_interval[i] = whole!(decide.pick(F::splat(config.pace.interval), timer));
                }
                if mode.any() {
                    // Only the end of a mode needs the pace controller. Those
                    // of front runners have more conditions, which it tests.
                    let leader: [f32; LANES] = std::array::from_fn(|l| at(&self.pos)[self.races[l].pacemaker.0][l]);
                    let own = M::from_bits((0..LANES).fold(0, |bits, l| bits | u32::from(self.races[l].pacemaker.0 == i) << l));
                    let gap = F::from(leader) - pos;
                    let down = self.pace_down[i];
                    let fast = (self.spot_speed[i] + self.duel_speed[i]).gt(zero);
                    let fast = if SKILLS { own_skills.pick_m(self.speeds_up[i], fast) } else { fast };
                    let ends = down.pick_m(own | fast | gap.ge(self.pace_gap[i]),
                        gap.le(self.pace_gap[i]));
                    decide = decide | (mode & (pos.ge(self.pace_end[i]) | ends | !self.pace_follows[i]));
                }
                let decide = decide.bits();
                if decide != 0 { self.decide_pace(i, decide); }
            }
            let pace_down = self.pace_down[i];

            // Whom to pass
            let own_target = self.target[i];
            let own_shown = if SKILLS { self.shown[i] } else { own_target };
            let known = self.targets[i];
            let front_bit = blocked.or_zero_i(front.bit());
            let candidates = self.visible[i] | known;
            let asked = candidates & self.catching[i];
            let mut eligible = I::zero();
            let union = (asked | front_bit).union();
            if union != 0 || known.union() != 0 {
                for j in ones(union) {
                    let bit = Self::bit(j);
                    let (speed, target) = (self.speed[j], if SKILLS { self.shown[j] } else { self.target[j] });
                    let in_front = front_bit.has(bit);
                    let compared = (in_front | self.blocked.has(bit)).pick(speed, target);
                    let ok = compared.lt(own_shown) & (in_front | asked.has(bit));
                    eligible = eligible | ok.or_zero_i(bit);
                }
                let kept = known & eligible;
                let new = (self.visible[i] & eligible).except(kept);
                let next = kept | new | front_bit;
                // The one in front moves to the end if it is not eligible itself.
                let changed = (!next.same(known) | front_bit.except(kept).nonzero()) & go;
                let changed = changed.bits();
                if changed != 0 {
                    self.note_targets(i, changed, kept, new, front_bit);
                    self.targets[i] = if GATE { go.pick_i(next, known) } else { next };
                }
            }
            if SKILLS { self.time_passing(i); }
            let passes = self.targets[i].nonzero();
            {
                let timer = self.cooldown[i];
                let counts = timer.gt(zero).except(passes);
                let next = counts.pick(timer - dt, timer);
                let expired = counts & next.le(zero);
                self.force_check[i] = self.force_check[i] | (expired & go);
                set!(self.cooldown[i], passes.pick(F::splat(config.lane.cooldown), next));
            }

            let rushes = ((self.rushing[i] | pos.ge(self.rush_start[i])) & racing).bits();
            if rushes != 0 { self.step_rushing(i, rushes); }

            // Conserve power
            if self.any_strong {
                let on = (racing & self.strong[i]).except(self.spurting[i]);
                let rushing = self.rushing[i];
                let struggling = self.spot_on[i] & self.spot_timer[i].lt(zero);
                let enters = (rushing.except(self.gain_rushed[i]) | struggling.except(self.gain_struggled[i])) & on;
                let open = on.except(self.gains_over[i]);
                if open.any() {
                    let elapsed = self.gain_elapsed[i] + dt;
                    let due = open & elapsed.ge(self.gain_due[i]);
                    self.gauge[i] = self.gauge[i] + due.or_zero(self.gain_rate[i]);
                    let next = self.gain_due[i] + due.or_zero(one);
                    // The loss for rushing comes after a gain and before the next clock.
                    let gathers = pos.lt(F::splat(section_metres * 10.));
                    self.gains_over[i] = self.gains_over[i] | open.except(gathers);
                    let gathers = open & gathers;
                    self.gain_rate[i] = whole!(gathers.pick(self.pace_down[i].pick(self.gain_rates[1][i], self.gain_rates[0][i]), self.gain_rate[i]));
                    let stops = gathers & (self.pace_mode[i].except(self.pace_down[i]) | rushing | struggling);
                    let resumes = (gathers & self.gain_blocked[i]).except(stops);
                    let next = resumes.pick(F::splat(1.5 + 1.), stops.pick(F::splat(f32::INFINITY), next));
                    self.gain_due[i] = whole!(open.pick(next, self.gain_due[i]));
                    self.gain_elapsed[i] = whole!(open.pick(resumes.pick(zero, elapsed), self.gain_elapsed[i]));
                    self.gain_blocked[i] = (self.gain_blocked[i] | stops).except(resumes);
                }
                if enters.any() {
                    let rushes = enters & rushing.except(self.gain_rushed[i]);
                    let struggles = enters & struggling.except(self.gain_struggled[i]);
                    let left = rushes.pick(self.gauge[i] * F::splat(0.8), self.gauge[i]);
                    self.gauge[i] = whole!(struggles.pick(left * F::splat(0.95), left));
                }
                self.gain_rushed[i] = whole!(on.pick_m(rushing, self.gain_rushed[i]));
                self.gain_struggled[i] = whole!(on.pick_m(struggling, self.gain_struggled[i]));
            }

            // Lane to aim at
            let (middle, late) = (self.middle[i], self.late[i]);
            let has_hp = self.hp[i].gt(zero);
            let (can_in, can_out) = (self.can_in[i], self.can_out[i]);
            let previous = self.lane_target[i];
            if config.empty_in_move {
                let searches = go.except(self.after_goal[i].ge(one));
                let delta = previous - lane;
                let keeps = delta.abs().ge(F::splat(1. / 36.)) & delta.gt(zero).pick_m(can_out, can_in);
                let searches = searches.except(keeps.except(self.force_check[i] | passes));
                if searches.any() {
                    self.force_check[i] = self.force_check[i].except(searches);
                    let known = self.outward[i].same(self.outward[i]);
                    let outward = (searches & pos.ge(corner)).except(known).bits();
                    for l in ones(outward) {
                        let normalized = (at(&self.lane)[i][l] / config.lane.outward_normalize).clamp(0., 1.);
                        at_mut(&mut self.outward)[i][l] = (normalized * config.lane.outward_coefficient
                            + self.races[l].rng.borrow_mut().real(0., config.lane.outward_random)).clamp(0., at(&self.lane_max)[i][l]);
                    }
                    let outward = self.outward[i];
                    let has_outward = outward.same(outward);
                    let passing = searches & (passes | self.cooldown[i].gt(zero))
                        & (late | !(F::splat(first_move - 200.).le(pos) & pos.le(F::splat(first_move))));
                    let step = F::splat(0.05);
                    let mut aim = lane;
                    if !(passing.bits() == searches.bits()) {
                        let mut inner = (self.has_inner[i] & middle).except(late);
                        if inner.any() { inner = inner & (lane - gather(&self.before_lane, self.inner[i])).lt(F::splat(block.side_lane - (1. / 72.))); }
                        if inner.any() {
                            let live = gather(&self.lane, inner.or_zero_i(self.inner[i]));
                            aim = inner.pick((lane + step).min(live + F::splat(block.side_lane)), aim);
                        }
                        aim = can_in.except(late).pick(lane - step, aim);
                        aim = has_outward.pick((outward.gt(lane) & can_out).pick((lane + step).min(outward), lane), aim);
                        aim = pace_down.pick(F::splat(0.18), aim);
                        aim = has_hp.pick(aim, lane);
                        if SKILLS {
                            let goal = self.goal[i];
                            let out = (goal.gt(lane) & can_out).pick(goal.min(lane + step), lane);
                            let to_goal = (goal.lt(lane) & can_in).pick(goal.max(lane - step), out);
                            aim = goal.same(zero).pick(aim, to_goal);
                        }
                    }
                    if passing.any() {
                        let mut way = lane;
                        // Without targets there is only the lane further inside.
                        let shifts = (passing & can_in & lane.gt(F::splat(STRAIGHT))).except(late | passes);
                        if shifts.any() {
                            let aim = lane - F::splat(STRAIGHT);
                            let wide = lane.wide();
                            let low = (wide - D::splat(CORRIDOR as f64) - D::splat(STRAIGHT as f64)).round();
                            let high = (wide + D::splat(CORRIDOR as f64) - D::splat(STRAIGHT as f64)).round();
                            let mut open = shifts & aim.ge(zero) & aim.le(self.lane_max[i]) & (lane - aim).le(self.in_space[i]);
                            for j in ones(open.or_zero_i(self.visible[i]).union()) {
                                let there = self.visible[i].has(Self::bit(j)) & pos.le(self.pos[j])
                                    & low.le(self.lane[j]) & self.lane[j].le(high);
                                open = open.except(there);
                            }
                            way = open.pick(aim, way);
                        }
                        for l in ones((passing & passes).bits()) {
                            let found = self.passing(i, l);
                            at_mut(std::slice::from_mut(&mut way))[0][l] = found;
                        }
                        let (mut outward, mut has_outward) = (outward, has_outward);
                        if SKILLS {
                            let goal = self.goal[i];
                            outward = has_outward.pick(outward, goal);
                            has_outward = has_outward | !goal.same(zero);
                        }
                        let further = has_outward & way.ge(lane) & outward.gt(way);
                        let delta = outward - lane;
                        let further = further & (delta.same(zero) | (can_out & delta.le(self.out_space[i])));
                        way = further.pick(outward, way);
                        aim = passing.pick(way, aim);
                    }
                    self.lane_target[i] = whole!(searches.pick(aim, previous));
                }
            }

            // Last spurt
            let plans = (late & go).except(self.planned[i]).bits();
            if plans != 0 { self.plan_spurt(i, plans); }
            let spurting = late & pos.ge(self.spurt_start[i]);
            let starts = (spurting & go).except(self.spurting[i]).bits();
            if starts != 0 {
                for l in ones(starts) {
                    self.runners[i][l].spurt_time = Some(clock as f64);
                    self.runners[i][l].spurt_distance = Some(at(&self.pos)[i][l] as f64);
                }
                self.spurting[i] = self.spurting[i] | M::from_bits(starts);
                let releases = (M::from_bits(starts) & self.strong[i]).bits();
                if releases != 0 { self.release_power(i, releases); }
            }
            let spurting = self.spurting[i];

            // Downhill
            let downward = self.downward[i] & go;
            if (downward | self.descending[i]).any() {
                let ends = self.descending[i].except(self.downward[i]) & go;
                self.descending[i] = self.descending[i].except(ends);
                let timer = ends.pick(one, self.descent_left[i]);
                let counts = downward & timer.gt(zero);
                self.descent_left[i] = whole!(counts.pick(timer - dt, timer));
                for l in ones(downward.except(counts).bits()) {
                    let roll = self.races[l].rng.borrow_mut().real(0., 100.);
                    let on = Self::lane_flag(&self.descending, i, l);
                    let wisdom = self.runners[i][l].from.wisdom;
                    let on = if on { roll >= config.downhill.end_percent }
                        else { roll < (bounded_stat(wisdom) * config.downhill.wisdom_rate).min(100.) };
                    set_mask(&mut self.descending[i], l, on);
                    at_mut(&mut self.descent_left)[i][l] = 1.;
                }
            }
            let descending = self.descending[i];

            // Speed to aim at
            let sections = (pos.ge(self.section_next[i]) & go).bits();
            if sections != 0 { self.enter_section(i, sections); }
            if any_spots {
                let over = self.spot_on[i] & self.spot_timer[i].ge(zero) & go;
                self.spot_speed[i] = (!over).or_zero(self.spot_speed[i]);
                if SKILLS { for l in ones(over.bits()) { self.compete(i, l, 1); } }
            }
            let forced = F::splat(config.lane.force_in_threshold).le(lane) & self.has_inner[i];
            let forced = if config.empty_in_move { forced.except(middle | late) } else { M::none() };
            let base = spurting.pick(self.spurt_speed[i], self.section_speed[i]);
            let mut target = base * self.pace_factor[i] + forced.or_zero(self.force_in[i]);
            if SKILLS {
                for row in &self.target_mods { target = target + row[i]; }
                target = target + self.moved[i].or_zero(self.sideways[i]);
            }
            target = target + descending.pick(self.slope_down[i], self.slope_up[i]);
            target = target + self.spot_speed[i];
            target = target + self.duel_speed[i];
            target = has_hp.pick(target, minimum);
            target = target.min(F::splat(30.)).max(F::splat(physics.target_min));
            let target = finished.pick(own_target, target);
            set!(self.target[i], target);
            let target = self.target[i];

            let mut cap = F::splat(30.);
            if is_blocked {
                let ratio = (self.front_gap[i] / F::splat(physics.blocking[0])).max(zero).min(one);
                let rate = (D::splat(physics.blocking[1] as f64) + ratio.wide()
                    * D::splat(physics.blocking[2] as f64 - physics.blocking[1] as f64)).round();
                cap = blocked.pick(minimum.max(gather(&self.speed, front) * rate), cap);
            }

            // Sideways
            {
                let max = self.lane_max[i];
                let aim = self.lane_target[i].max(zero).min(max);
                set!(self.lane_target[i], aim);
                let moves = go.except(close(aim, lane));
                if SKILLS {
                    self.moved[i] = self.moved[i].except(go);
                    self.lane_time[i] = (!go.except(moves)).or_zero(self.lane_time[i]);
                }
                if moves.any() {
                    let grown = finished & self.after_goal[i].ge(one);
                    let inward = aim.lt(lane);
                    let early = pos.le(F::splat(first_move)).except(late);
                    let mut rate = self.lane_rate[i];
                    if late.any() {
                        let factor = D::splat(1.) + ((self.rank[i].float() - one).wide()) * D::splat(0.01_f32 as f64);
                        rate = late.pick((rate.wide() * factor).round(), rate);
                    }
                    if early.any() {
                        let factor = D::splat(1.) + (lane / max).wide() * D::splat(movement.outer_coefficient as f64);
                        rate = early.pick((self.lane_rate[i].wide() * factor).round(), rate);
                    }
                    let old = self.lane_speed[i];
                    let next = old.lt(rate).pick((old.wide() + lateral).round().min(rate), (old.wide() - lateral).round().max(rate)).max(zero);
                    let next = grown.pick(old, next);
                    let mut normal = next;
                    if SKILLS {
                        for row in &self.lateral_mods { normal = normal + row[i]; }
                        normal = normal.max(zero);
                    }
                    let normal = normal.min(F::splat(0.6));
                    let still = close(normal, zero).except(grown);
                    let normal = inward.pick((D::splat(0.) - normal.wide() * (D::splat(1.) + lane.wide())).round(), normal);
                    let sideways = grown.pick(inward.pick(dt.neg(), dt), normal);
                    let there = (lane.wide() + dt.wide() * sideways.wide()).round();
                    let there = inward.pick(there.max(aim), there.min(aim)).max(zero).min(max);
                    let stopped = still | there.lt(lane).except(can_in) | there.gt(lane).except(can_out);
                    let moved = moves.except(stopped);
                    self.lane_speed[i] = whole!(moves.pick((moved & close(there, aim)).pick(zero, next), old));
                    self.lane[i] = whole!(moved.pick(there, lane));
                    if SKILLS {
                        self.moved[i] = self.moved[i] | moved.except(there.same(lane));
                        let outward = aim.ge(lane);
                        let same = !(outward ^ self.lane_outward[i]);
                        self.lane_time[i] = self.lane_time[i] + (moved & same).or_zero(dt);
                        self.lane_outward[i] = whole!(moves.pick_m(outward, self.lane_outward[i]));
                    }
                }
            }

            // Forward
            let current = if SKILLS { self.current[i] } else { self.speed[i] };
            let below = current.lt(target);
            let above = current.gt(target);
            let mut accel = {
                let uphill = self.uphill[i];
                let of = |phase: usize| uphill.pick(self.accelerations[phase + 3][i], self.accelerations[phase][i]);
                let base = late.pick(of(2), middle.pick(of(1), of(0)));
                let mut base = base;
                if SKILLS { for row in &self.accel_mods { base = base + row[i]; } }
                let base = base + self.duel_accel[i] + self.release_accel[i];
                let base = dashing.pick(base + F::splat(physics.accel[3]), base).max(zero);
                below.or_zero(base)
            };
            let slowing = late.pick(F::splat(-1.), middle.pick(F::splat(-0.8), F::splat(-1.2)));
            accel = above.pick(pace_down.pick(F::splat(-0.5), slowing), accel);
            accel = has_hp.pick(accel, F::splat(-1.2));
            if finished.any() {
                accel = finished.pick(above.pick(F::splat(-4.), below.or_zero(one)), accel);
            }
            let mut speed = current + accel * dt;
            speed = current.le(target).pick(speed.min(target), speed.max(target));
            speed = dashing.pick(speed.min(dash_limit), speed);
            speed = speed.min(cap).max(minimum);
            let mut actual = speed;
            if SKILLS {
                set!(self.current[i], speed);
                actual = (self.shift[i] + speed).max(minimum).min(cap);
                let mut shown = target;
                for row in &self.shown_mods { shown = shown + row[i]; }
                self.shown[i] = shown;
            }
            set!(self.speed[i], actual);
            let mut stride = actual * dt;
            if GATE { stride = (stride.wide() * fraction).round(); }

            // HP
            {
                let left = self.hp[i];
                let rushing = self.rushing[i];
                let mut rate = pace_down.pick(F::splat(physics.hp_rates[1]), F::splat(physics.hp_rates[0]));
                rate = rushing.pick(F::splat(physics.hp_rates[2]), rate);
                if any_spots {
                    for l in ones((self.spot_on[i] & self.spot_timer[i].lt(zero)).bits()) {
                        let runaway = usize::from(self.runners[i][l].from.style == 5);
                        let kind = if Self::lane_flag(&self.rushing, i, l) { 5 } else { 3 };
                        at_mut(std::slice::from_mut(&mut rate))[0][l] = physics.hp_rates[kind + runaway];
                    }
                }
                rate = descending.pick(rate * F::splat(physics.hp_rates[7]), rate);
                let gap = (speed - hp_speed) + F::splat(physics.hp_drain[0]);
                let square = (gap * gap) / F::splat(physics.hp_drain[1]);
                let mut cost = (square.wide() * D::splat(physics.hp_drain[2] as f64) * rate.wide() * self.hp_ground[i].wide()).round();
                cost = late.pick(cost * self.hp_guts[i], cost);
                let mut rest = left.gt(zero).pick((left - cost * dt).max(zero), left);
                let dash = dashing & racing;
                if dash.any() {
                    let ground = D::from(std::array::from_fn(|l| self.runners[i][l].from.hp_ground));
                    let drain = ((D::splat(20.) * rate.wide()) * ground).round();
                    rest = dash.pick((left - drain * dt).max(zero), rest);
                }
                self.hp[i] = whole!(racing.pick(rest, left));
                let empty = racing.except(self.hp[i].gt(zero)).bits();
                if empty != 0 { 
                    for l in ones(empty) { self.runners[i][l].hp_empty = true; }
                    self.spare[i] = self.spare[i].except(M::from_bits(empty));
                }
            }
            set_m!(self.middle[i], pos.ge(F::splat(boundaries[0])));
            set_m!(self.late[i], pos.ge(F::splat(boundaries[1])));

            // Along the course
            {
                let (x, z, across_x, across_z) = self.places(pos);
                let offset = (self.lane[i] * F::splat(11.25)).wide();
                let x = x + (across_x * offset).round();
                let z = z + (across_z * offset).round();
                let (dx, dz) = ((x - self.world_x[i]).wide(), (z - self.world_z[i]).wide());
                let squared = dx * dx + dz * dz;
                let allowed = stride * world_scale;
                let wide = allowed.wide();
                let long = squared.gt_bits(wide * wide);
                if long != 0 {
                    let moved = squared.sqrt().round();
                    let shorter = (stride.wide() * (wide / moved.wide())).round();
                    stride = (M::from_bits(long) & moved.gt(allowed)).pick(shorter, stride);
                }
                set!(self.world_x[i], x);
                set!(self.world_z[i], z);
                set!(self.pos[i], pos + stride);
            }
            let crosses = self.pos[i].gt(distance).except(finished) & go;
            self.crossing[i] = crosses;
            self.finished[i] = finished | crosses;
            set_m!(self.dashing[i], dashing.except(actual.ge(dash_limit)));
        }

        self.separate();
        if self.any_pairs || self.any_duels { self.duel(); }
        if any_spots {
            for l in 0..LANES { if self.races[l].spots { self.struggle(l); } }
        }
        let before = self.rank;
        self.sort();
        if SKILLS { for l in 0..LANES { self.end_skills(l, &before); } }
        self.ticks += 1;
        for i in 0..n {
            let crosses = self.crossing[i].bits();
            if crosses != 0 { self.arrive(i, crosses); }
        }
    }

    /// Visibility for runners whose skills change how far they see.
    fn look_further(&mut self) {
        self.any_vision = false;
        for i in 0..self.n {
            for l in 0..LANES {
                let vision = at(&self.vision)[i][l];
                if vision == VISION { continue; }
                self.any_vision = true;
                let (pos, lane) = (at(&self.pos), at(&self.lane));
                let seen = (0..self.n).filter(|&j| j != i && retail_lane::is_visible(pos[j][l] - pos[i][l], lane[j][l] - lane[i][l], vision));
                let seen = seen.fold(0, |bits, j| bits | 1 << j);
                int_at_mut(&mut self.visible)[i][l] = seen;
            }
        }
    }

    /// Tell a race's own field that a runner is in a spot struggle (1) or a duel (4), or no longer.
    fn compete(&mut self, i: usize, l: usize, token: u64) {
        self.wake(i, l);
        let Some(own) = &self.fields[l] else { return };
        let speed = at(if token == 1 { &self.spot_speed } else { &self.duel_speed })[i][l];
        let accel = if token == 1 { 0. } else { at(&self.duel_accel)[i][l] };
        let some = |value: f32| (value != 0.).then_some(value);
        own.0.field.solvers[i].borrow_mut().compete(token, some(speed), some(accel));
    }

    /// Move runners apart who stand in the same place.
    #[inline(always)]
    unsafe fn separate(&mut self) {
        let n = self.n;
        let width = F::splat((0.4_f64 / 18.) as f32);
        let (near, one) = (F::splat(0.4), F::splat(1.));
        let first = self.standing[0];
        let mut crowded = !self.lane[first].abs().lt(one);
        for pair in self.standing.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            crowded = crowded | !self.lane[b].abs().lt(one)
                | ((self.pos[b] - self.pos[a]).abs().lt(near) & (self.lane[b] - self.lane[a]).abs().lt(width));
        }
        self.force_check[first] = self.force_check[first] & crowded;
        for l in ones(crowded.bits()) {
            let mut lanes = [0.; MOST_RUNNERS];
            let mut positions = [0.; MOST_RUNNERS];
            for i in 0..n { (positions[i], lanes[i]) = (at(&self.pos)[i][l], at(&self.lane)[i][l]); }
            let (rows, checks) = (at_mut(&mut self.lane), &mut self.force_check);
            retail_lane::resolve_overlaps_with_order(&positions[..n], &mut lanes[..n], &mut self.overlap, |i, lane, flag| {
                rows[i][l] = lane;
                set_mask(&mut checks[i], l, flag);
            });
        }
    }

    /// End duels, and find the races where one may start.
    #[inline(always)]
    unsafe fn duel(&mut self) {
        let n = self.n;
        // The conditions of `start_duel` that need no search, rounded in favor.
        let mut ready = M::none();
        let short: [M; MOST_RUNNERS] = std::array::from_fn(|i| self.hp[i].lt(self.hp_max[i] * F::splat(0.1501)));
        for i in 0..n { self.spare[i] = self.spare[i].except(short[i] & self.dueling[i]); }
        if self.any_pairs {
            let enough: [M; MOST_RUNNERS] = std::array::from_fn(|i| self.hp[i].ge(self.hp_max[i] * F::splat(0.1499)));
            for i in 0..n {
                for j in i + 1..n {
                    let waits = self.pairs[i][j].ge(F::splat(2.));
                    if !waits.any() { continue; }
                    self.spare[i] = self.spare[i].except(short[i] & waits);
                    self.spare[j] = self.spare[j].except(short[j] & waits);
                    let alike = (self.before_speed[i] - self.before_speed[j]).abs().le(F::splat(0.6001));
                    let half = F::splat(self.n.div_ceil(2).max(1) as f32);
                    let first_half = self.rank[i].float().le(half) | self.rank[j].float().le(half);
                    // One must be new, and the other new or still in a duel.
                    let (old, on) = ((self.dueled[i], self.dueled[j]), (self.dueling[i], self.dueling[j]));
                    let new = (!old.0 & (!old.1 | on.1)) | (!old.1 & (!old.0 | on.0));
                    ready = ready | (waits & alike & enough[i] & enough[j] & first_half & new);
                }
            }
        }
        let ready = ready.bits();
        for l in ones(ready) { self.start_duels(l); }
        if !self.any_duels { return; }
        let mut goes_on = M::none();
        for i in 0..n {
            let on = self.dueling[i];
            if !on.any() { continue; }
            let groups = |i: usize| I(std::arch::x86_64::_mm256_loadu_si256(
                std::array::from_fn::<i32, LANES, _>(|l| self.runners[i][l].duel_group.map_or(-1, |g| g as i32)).as_ptr().cast()));
            let own = groups(i);
            let mut near = M::none();
            for j in (0..n).filter(|&j| j != i) {
                let within = self.dueled[j] & (self.pos[j] - self.pos[i]).abs().le(F::splat(5.));
                if within.except(near).any() { near = near | (within & groups(j).same(own)); }
            }
            let low = (self.hp[i] / self.hp_max[i]).lt(F::splat(0.05));
            // `start_duels` has done this where it ran.
            let ends = (on & (low | !near)).except(M::from_bits(ready));
            self.dueling[i] = on.except(ends);
            self.duel_speed[i] = (!ends).or_zero(self.duel_speed[i]);
            self.duel_accel[i] = (!ends).or_zero(self.duel_accel[i]);
            for l in ones(ends.bits()) { self.compete(i, l, 4); }
            goes_on = goes_on | self.dueling[i];
        }
        self.any_duels = goes_on.any();
    }

    /// `prepare_retail_duel_start` and then `update_dueling` for one race.
    fn start_duels(&mut self, l: usize) {
        for i in 0..self.n { if !Self::lane_flag(&self.dueled, i, l) { self.start_duel(i, l); } }
        for i in 0..self.n {
            if !Self::lane_flag(&self.dueling, i, l) {
                if !Self::lane_flag(&self.dueled, i, l) { self.start_duel(i, l); }
                continue;
            }
            let position = |j: usize| at(&self.pos)[j][l] as f64;
            let near = (0..self.n).any(|j| j != i && Self::lane_flag(&self.dueled, j, l)
                && self.runners[j][l].duel_group == self.runners[i][l].duel_group
                && (position(j) - position(i)).abs() <= 5.);
            if !near || at(&self.hp)[i][l] / at(&self.hp_max)[i][l] < 0.05 {
                set_mask(&mut self.dueling[i], l, false);
                at_mut(&mut self.duel_speed)[i][l] = 0.;
                at_mut(&mut self.duel_accel)[i][l] = 0.;
                self.compete(i, l, 4);
            }
        }
    }

    fn start_duel(&mut self, i: usize, l: usize) {
        let position = at(&self.before_pos)[i][l];
        // It has crossed the finish in the last tick.
        let crossing = at(&self.after_goal)[i][l] == self.dt;
        let on_straight = self.straight.0 <= position && position < self.straight.1;
        let stretch = &self.runners[i][l].from.stretch;
        let eligible = on_straight || crossing || (position >= self.distance && stretch.final_corner && stretch.corner == 0);
        if !eligible { return; }
        let half = self.n.div_ceil(2).max(1) as u32;
        let first_half = |i: usize| int_at(&self.rank)[i][l] <= half;
        let enough = |i: usize| (at(&self.hp)[i][l] as f64 / at(&self.hp_max)[i][l] as f64).max(0.) >= 0.15;
        let speed = |i: usize| at(&self.before_speed)[i][l] as f64;
        let mut best: Option<(usize, f32)> = None;
        for j in (0..self.n).filter(|&j| j != i) {
            let time = at(&self.pairs[i.min(j)])[i.max(j)][l];
            if time >= 2. && best.is_none_or(|(_, most)| time > most) && enough(i) && enough(j)
                && (speed(j) - speed(i)).abs() <= 0.6000000238418579 && (first_half(i) || first_half(j)) {
                best = Some((j, time));
            }
        }
        let Some((j, _)) = best else { return };
        let fought = Self::lane_flag(&self.dueled, j, l);
        if fought && !Self::lane_flag(&self.dueling, j, l) { return; }
        let group = self.runners[j][l].duel_group.or(self.runners[i][l].duel_group).unwrap_or(i.min(j));
        for k in [i, j] {
            self.runners[k][l].duel_group.get_or_insert(group);
            if k == j && fought { continue; }
            let guts = self.runners[k][l].from.guts;
            let modifier = |coefficients: [f32; 3]| {
                let power = ((guts * coefficients[0]) as f64).powf(coefficients[1] as f64) as f32;
                power * coefficients[2]
            };
            at_mut(&mut self.duel_speed)[k][l] = modifier(self.config.duel_speed_coefficients);
            at_mut(&mut self.duel_accel)[k][l] = modifier(self.config.duel_accel_coefficients);
            set_mask(&mut self.dueling[k], l, true);
            set_mask(&mut self.dueled[k], l, true);
            self.runners[k][l].fights += 1;
            self.compete(k, l, 4);
        }
        self.any_duels = true;
    }

    /// `latch_active_spot_cutoff` and `update_spot_struggle` for one race.
    fn struggle(&mut self, l: usize) {
        let n = self.n;
        let section = self.course.distance / 24.;
        let front = |s: &Self, i: usize| pace::base_style(s.runners[i][l].from.style) == 1;
        let position = |s: &Self, i: usize| at(&s.pos)[i][l] as f64;
        let lane = |s: &Self, i: usize| at(&s.lane)[i][l] as f64;
        let latch = |s: &mut Self, i: usize| {
            if Self::lane_flag(&s.spot_on, i, l) && at(&s.spot_timer)[i][l] < 0.
                && position(s, i) >= section * race_solver::SPOT_STRUGGLE_END_SECTION {
                s.runners[i][l].spot_latched = true;
            }
        };
        for i in 0..n { if front(self, i) { latch(self, i); } }
        let mut open = false;
        for i in 0..n {
            if !front(self, i) { continue; }
            let style = self.runners[i][l].from.style;
            if self.runners[i][l].spot_started {
                if !Self::lane_flag(&self.spot_on, i, l) { continue; }
                if !self.runners[i][l].spot_exited {
                    self.runners[i][l].spot_exited = (0..n).filter(|&j| j != i).all(|j| {
                        let other = &self.runners[j][l];
                        other.from.style != style || !other.spot_started
                            || (position(self, j) - position(self, i)).abs() > 5.
                            || (lane(self, j) - lane(self, i)).abs() >= 0.416
                    });
                }
                latch(self, i);
                let cutoff = (0..n).any(|j| self.runners[j][l].spot_started && self.runners[j][l].spot_latched);
                if self.runners[i][l].spot_exited || at(&self.spot_timer)[i][l] >= 0. || cutoff {
                    set_mask(&mut self.spot_on[i], l, false);
                    at_mut(&mut self.spot_speed)[i][l] = 0.;
                    self.compete(i, l, 1);
                } else { open = true; }
                continue;
            }
            let group = |s: &Self, j: usize| s.runners[j][l].from.style == style;
            if self.runners[i][l].spot_closed || (0..n).filter(|&j| group(self, j)).count() < 2 { continue; }
            open = true;
            if (0..n).any(|j| group(self, j) && self.runners[j][l].spot_started) { continue; }
            let entry_end = section * race_solver::SPOT_STRUGGLE_CHECK_END_SECTION;
            if (0..n).all(|j| !group(self, j) || position(self, j) >= entry_end) {
                self.runners[i][l].spot_closed = true;
                continue;
            }
            // The order of the last tick.
            let order = &self.races[l].order;
            if position(self, order[0]) < 150. { continue; }
            let leads = order.iter().copied().find(|&j| style == 5 || self.runners[j][l].from.style != 5).unwrap();
            if !group(self, leads) { continue; }
            let (first, first_lane) = (position(self, leads), lane(self, leads));
            let joins: Vec<usize> = (0..n).filter(|&j| group(self, j) && first - position(self, j) <= 3.75
                && (first_lane - lane(self, j)).abs() <= race_solver::SPOT_STRUGGLE_LANE_GAP
                && (j == leads || position(self, j) < entry_end)).collect();
            if joins.len() < 2 || !joins.iter().any(|&j| position(self, j) < entry_end) { continue; }
            for j in joins {
                let (speed, seconds) = self.runners[j][l].from.spot_struggle();
                self.runners[j][l].spot_started = true;
                set_mask(&mut self.spot_on[j], l, true);
                at_mut(&mut self.spot_speed)[j][l] = speed;
                at_mut(&mut self.spot_timer)[j][l] = -seconds as f32;
                self.compete(j, l, 1);
            }
        }
        self.races[l].spots = open;
    }

    /// Ranks and pacemakers.
    #[inline(always)]
    unsafe fn sort(&mut self) {
        let n = self.n;
        let mut ranks = [I::splat(1); MOST_RUNNERS];
        for i in 0..n {
            for j in i + 1..n {
                let passed = self.pos[j].gt(self.pos[i]);
                ranks[i] = ranks[i] - passed.int();
                ranks[j] = ranks[j] - (!passed).int();
            }
        }
        let mut same = M::all();
        for i in 0..n {
            same = same & ranks[i].same(self.rank[i]);
            self.rank[i] = ranks[i];
        }
        let same = same.bits();
        let mut first = self.pos[0];
        for i in 1..n { first = first.max(self.pos[i]); }
        // The pacemaker goes by the order before this one.
        for l in ones(first.ge(self.pacemaker_next).bits()) { self.choose_pacemaker(l); }
        for l in ones(!same & 0xff) {
            for i in 0..n { self.races[l].order[int_at(&ranks)[i][l] as usize - 1] = i; }
        }
    }

    /// `RaceField::update_pacemaker`
    #[inline]
    fn choose_pacemaker(&mut self, l: usize) {
        let race = &self.races[l];
        let config = &self.config.pace;
        let threshold = config.pacemaker_not_forward_count;
        let position = |i: usize| at(&self.pos)[i][l];
        let (mut selected, old_section) = race.pacemaker;
        let restores = race.pace_handed || race.pace_count >= threshold;
        let active: Vec<usize> = race.order.iter().copied().filter(|&i| position(i) < self.distance).collect();
        let Some(&overall) = active.first() else { return };
        let section = target_speed_indices(position(overall), self.distance).0;
        if section as f32 >= config.end_section && !race.pace_handed {
            // Sections only grow.
            at_mut(std::slice::from_mut(&mut self.pacemaker_next))[0][l] = f32::INFINITY;
            return;
        }
        let style = |i: usize| pace::base_style(self.runners[i][l].from.style);
        let forward = active.iter().map(|&i| style(i)).min().unwrap();
        let leader = *active.iter().find(|&&i| style(i) == forward).unwrap();
        let (mut count, mut handed) = (race.pace_count, race.pace_handed);
        let range = config.pacemaker_forward_range;
        let ahead = |i: usize| position(overall) - position(i);
        let mut now = race.pacemaker;
        if section > old_section && (section as f32) < config.end_section {
            if style(overall) == forward && !handed { selected = leader; }
            if (forward > 1 || handed) && ahead(leader) >= range {
                selected = *active.iter().filter(|&&i| ahead(i) < range).min_by_key(|&&i| style(i)).unwrap_or(&overall);
                count = 0;
            }
            if style(overall) != forward {
                count += 1;
                let below = count < threshold;
                if !below || handed {
                    if !below { count = 0; }
                    let candidate = if style(overall) < 3 { overall } else {
                        active.iter().copied().find(|&i| style(i) < style(overall) && ahead(i) <= range).unwrap_or(overall)
                    };
                    if !below || (style(candidate) == forward && forward <= 1) {
                        selected = candidate;
                        if style(candidate) != forward { count = 0; handed = true; }
                    }
                }
            }
            now = (selected, section);
        } else if restores && (style(overall) == forward || (leader != selected
            && active.iter().position(|&i| i == leader) < active.iter().position(|&i| i == selected))) {
            let returning = active.iter().copied().take_while(|&i| i != selected).filter(|&i| style(i) == forward).last();
            now = (returning.unwrap_or(leader), section);
            count = 0;
            handed = false;
        }
        let race = &mut self.races[l];
        (race.pacemaker, race.pace_count, race.pace_handed) = (now, count, handed);
        // Unless a handover is under way, only a new section matters.
        let next = if handed || count >= threshold { 0. }
            else { self.section_starts.get(now.1).copied().unwrap_or(f32::INFINITY) };
        at_mut(std::slice::from_mut(&mut self.pacemaker_next))[0][l] = next;
    }

    #[cold]
    fn arrive(&mut self, i: usize, races: u32) {
        let end = self.time;
        for l in ones(races) {
            let (before, now) = (at(&self.before_pos)[i][l], at(&self.pos)[i][l]);
            self.runners[i][l].finish = Some((end as f64,
                retail_physics::finish_time(end, self.dt, before, now, self.distance) as f64));
            let race = &mut self.races[l];
            race.remaining -= 1;
            if race.remaining > 0 || race.left_out { continue; }
            let runners = (0..self.n).map(|i| {
                let runner = &self.runners[i][l];
                let (finish_time, finish_time_raw) = runner.finish.unwrap();
                RunnerOutcome {
                    finish_order: 0, finish_time, finish_time_raw,
                    hp_empty_on_race: Some(runner.hp_empty),
                    start_delay_time: runner.from.delay as f64,
                    last_spurt_start_distance: if runner.spurt.start > 0. { runner.spurt.start as f64 } else { -1. },
                    actual_last_spurt_start_time: runner.spurt_time,
                    actual_last_spurt_start_distance: runner.spurt_distance,
                    running_style: pace::base_style(runner.from.style) as i32,
                    rushing_start_count: runner.from.rushing_count,
                }
            }).collect::<Vec<_>>();
            let mut outcome = RaceOutcome { runners, skill_events: Vec::new() };
            let mut order: Vec<usize> = (0..self.n).collect();
            order.sort_by(|&a, &b| outcome.runners[a].finish_time_raw.total_cmp(&outcome.runners[b].finish_time_raw));
            for (rank, i) in order.into_iter().enumerate() { outcome.runners[i].finish_order = rank; }
            race.skill_events.sort_by(|a, b| a.t.total_cmp(&b.t));
            outcome.skill_events = race.skill_events.iter().map(|event| SkillEvent { horse_index: event.runner,
                skill_id: None, t: event.t, duration: event.duration, is_unique: false, position: None }).collect();
            if let Some(own) = self.fields[l].take() { outcome.skill_events = own.0.outcome().skill_events; }
            race.outcome = Some((outcome, (0..self.n).map(|i| Self::lane_flag(&self.spare, i, l)).collect()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Value;

    /// A race of `n` runners without skills, whose stats and styles vary with `kind`.
    fn request(course: i32, n: usize, kind: usize) -> Value {
        static BASE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let mut request = json::parse(BASE.get_or_init(|| {
            let mut request = json::parse(include_str!("../examples/v77-race.jsonl")).unwrap();
            let Value::Object(root) = &mut request else { panic!() };
            root.remove("dataSignature");
            root.insert("skillData".into(), json::obj(vec![]));
            json::to_string(&request)
        })).unwrap();
        let Value::Object(root) = &mut request else { panic!() };
        root.insert("courseId".into(), json::num(course as f64));
        let ground = ["Good", "Yielding", "Soft", "Heavy"][kind % 4];
        root.insert("groundCondition".into(), Value::String(ground.into()));
        let styles: &[&str] = [&["Nige"][..], &["Oonige", "Nige", "Oonige"], &["Sasi", "Oikomi"],
            &["Senkou", "Nige", "Oikomi", "Sasi"], &["Senkou"], &["Oonige", "Oikomi", "Senkou"]][kind % 6];
        let mut rng = RetailRandom::new((course as usize * 100 + kind) as i32);
        let horses = (0..n).map(|i| {
            let mut stat = |from, to| json::num(rng.integer(from, to) as f64);
            let row = vec![("speed", stat(500, 1600)), ("stamina", stat(200, 1300)), ("power", stat(400, 1600)),
                ("guts", stat(200, 1300)), ("wisdom", stat(200, 1300)), ("mood", stat(-2, 3))];
            let aptitude = |rng: &mut RetailRandom| Value::String(["S", "A", "B", "D", "G"][rng.integer(0, 5) as usize].into());
            let mut horse = json::obj(row);
            let Value::Object(map) = &mut horse else { panic!() };
            for key in ["distanceAptitude", "surfaceAptitude", "strategyAptitude"] { map.insert(key.into(), aptitude(&mut rng)); }
            map.insert("strategy".into(), Value::String(styles[i % styles.len()].into()));
            map.insert("skills".into(), Value::Array(Vec::new()));
            map.insert("gateIndex".into(), json::num(((i * 5 + kind) % n) as f64));
            horse
        }).collect();
        root.insert("horses".into(), Value::Array(horses));
        request
    }

    fn prepare(request: &Value) -> PreparedRace { PreparedRace::new(&json::to_string(request)).unwrap() }

    const FIELDS: [(i32, usize); 7] = [(10504, 9), (10101, 18), (10606, 12), (10903, 17), (10810, 5), (11103, 16), (10311, 1)];

    #[test]
    fn races_in_lockstep_end_as_on_their_own() {
        if !supported() { return; }
        let mut spared = 0;
        for (kind, (course, n)) in FIELDS.into_iter().cycle().take(18).enumerate() {
            let mut race = prepare(&request(course, n, kind));
            let seeds: Vec<i64> = (0..11).map(|seed| seed * 7919 - 3).collect();
            let runs: Vec<_> = seeds.iter().map(|&seed| GatedRun { race: 0, seed, gates: (0..n as i32)
                .map(|i| (i * 5 + kind as i32) % n as i32).collect() }).collect();
            let gated = run_gated(&mut [&mut race], &runs).expect("a field without skills");
            for ((&seed, outcome), gated) in seeds.iter().zip(race.outcomes(&seeds)).zip(gated) {
                let single = race.outcome(seed).unwrap();
                assert_eq!(outcome.unwrap(), single, "field {kind}, seed {seed}");
                let gated = gated.expect("none of these is left out");
                assert_eq!(gated.outcome, single, "field {kind}, seed {seed}");
                spared += gated.spare_hp.iter().filter(|&&spare| spare).count();
            }
        }
        assert!(spared > 0);
    }

    #[test]
    fn other_gates_give_the_race_of_a_request_with_them() {
        if !supported() { return; }
        for (kind, (course, n)) in FIELDS.into_iter().enumerate() {
            let base = request(course, n, kind);
            let gates = |seed: i64| (0..n as i32).map(|i| (i * 7 + seed as i32) % n as i32).collect::<Vec<_>>();
            let mut race = prepare(&base);
            let runs: Vec<_> = (1..=8).map(|seed| GatedRun { race: 0, seed, gates: gates(seed) }).collect();
            let outcomes = run_gated(&mut [&mut race], &runs).unwrap();
            for (run, outcome) in runs.iter().zip(outcomes) {
                let mut other = base.clone();
                let Value::Object(root) = &mut other else { panic!() };
                let Some(Value::Array(horses)) = root.get_mut("horses") else { panic!() };
                for (horse, &gate) in horses.iter_mut().zip(&run.gates) {
                    let Value::Object(horse) = horse else { panic!() };
                    horse.insert("gateIndex".into(), json::num(gate as f64));
                }
                assert_eq!(outcome.unwrap().outcome, prepare(&other).outcome(run.seed).unwrap(), "field {kind}, seed {}", run.seed);
            }
        }
    }

    #[test]
    fn a_runner_with_hp_to_spare_runs_the_same_race_with_more_stamina() {
        if !supported() { return; }
        let with = |stamina: i32| {
            let mut request = request(10504, 9, 4);
            let Value::Object(root) = &mut request else { panic!() };
            let Some(Value::Array(horses)) = root.get_mut("horses") else { panic!() };
            let Value::Object(horse) = &mut horses[2] else { panic!() };
            horse.insert("stamina".into(), json::num(stamina as f64));
            prepare(&request)
        };
        let mut races: Vec<_> = (400..=1400).step_by(100).map(with).collect();
        let (mut spared, mut short) = (0, 0);
        for seed in 1..=12 {
            let gates: Vec<i32> = (0..9).collect();
            let runs: Vec<_> = (0..races.len()).map(|race| GatedRun { race, seed, gates: gates.clone() }).collect();
            let outcomes = run_gated(&mut races.iter_mut().collect::<Vec<_>>(), &runs).unwrap();
            for pair in outcomes.windows(2) {
                let (less, more) = (pair[0].as_ref().unwrap(), pair[1].as_ref().unwrap());
                if less.spare_hp[2] {
                    spared += 1;
                    assert_eq!(less.outcome, more.outcome);
                } else { short += 1; }
            }
        }
        assert!(spared > 10 && short > 10, "{spared} and {short}");
    }

    /// Every skill of the example's table, ten for each runner of nine.
    #[test]
    fn races_with_skills_end_as_on_their_own() {
        if !supported() { return; }
        let example = json::parse(include_str!("../examples/v77-race.jsonl")).unwrap();
        let Some(Value::Object(table)) = example.get("skillData") else { panic!() };
        let mut ids: Vec<&String> = table.keys().collect();
        let mut rng = RetailRandom::new(5);
        for i in (1..ids.len()).rev() { ids.swap(i, rng.integer(0, i as i32 + 1) as usize); }
        let courses = [10504, 10101, 10606, 10903, 10810, 11103, 10311, 10204, 10701];
        let mut fired = 0;
        for (kind, ids) in ids.chunks(90).enumerate() {
            let mut request = request(courses[kind % courses.len()], 9, kind);
            let Value::Object(root) = &mut request else { panic!() };
            root.insert("skillData".into(), json::obj(Vec::new()));
            let Some(Value::Object(held)) = root.get_mut("skillData") else { panic!() };
            for &id in ids { held.insert(id.clone(), table[id].clone()); }
            let Some(Value::Array(horses)) = root.get_mut("horses") else { panic!() };
            for (horse, ids) in horses.iter_mut().zip(ids.chunks(10)) {
                let Value::Object(horse) = horse else { panic!() };
                horse.insert("skills".into(), Value::Array(ids.iter().map(|id| json::num(id.parse().unwrap())).collect()));
            }
            let mut race = prepare(&request);
            assert!(race.lockstep(&[1, 2, 3]).is_none(), "gates and stamina are for races without skills");
            let seeds: Vec<i64> = (1..=8).collect();
            let started = seeds.iter().map(|&seed| (race.start(seed).unwrap(), race.skills.clone())).collect();
            let together = run_with_skills(started).expect("a field that fits");
            for (&seed, outcome) in seeds.iter().zip(together) {
                let mut outcome = outcome.expect("none of these is left out");
                race.restore_order(&mut outcome);
                assert_eq!(outcome, race.outcome(seed).unwrap(), "field {kind}, seed {seed}");
                fired += outcome.skill_events.iter().filter(|event| event.skill_id.is_some()).count();
            }
        }
        assert!(fired > 1000, "{fired}");
    }
}
