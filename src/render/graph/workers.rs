//! Helper threads that render groups alongside the render thread, in the same quantum
//!
//! The scheduling follows Ardour's process graph. Each quantum, the groups that depend on no other
//! group go on a work queue, the slowest of late first. A thread that takes a group renders it,
//! then counts down each group that depends on it and queues the ones that have all their inputs
//! now. The render thread takes groups too, and returns once every group finished.

use std::cell::{Cell, RefCell, UnsafeCell};
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Once};
use std::thread::JoinHandle;
use std::time::Instant;

use crossbeam_channel::{Receiver, Sender};

use super::groups::GroupPlan;
use super::Graph;
use crate::context::AudioNodeId;
use crate::events::EventDispatch;
use crate::io::workgroup::AudioWorkgroup;
use crate::render::{AudioWorkletGlobalScope, NodeCollection};

/// Queue entry that stops a helper thread
const STOP: usize = usize::MAX;

/// Most groups the work queue holds, a plan with more renders on the render thread alone
pub(super) const MAX_GROUPS: usize = 1024;

/// What the render thread publishes for the helpers before it queues the first group of a quantum
#[derive(Clone, Copy)]
struct Job {
    nodes: *const NodeCollection,
    plan: *const GroupPlan,
    current_frame: u64,
    current_time: f64,
}

struct Shared {
    job: UnsafeCell<Job>,
    /// Groups of this quantum that did not finish yet
    remaining: AtomicUsize,
}

// SAFETY: the render thread writes `job` only while no group of the quantum is queued or being
// rendered: before it queues the first group, and after `remaining` dropped to zero. A helper
// reads it only after it took a group from the queue, which orders the read after the write. The
// pointers in `job` are only followed while the quantum runs, while the render thread keeps the
// node collection and the plan alive and does not touch them mutably.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// How helpers of a real-time context run
#[derive(Clone, Debug)]
pub(crate) struct RealTime {
    /// Audio callback size in frames, for the real-time scheduling period
    pub frames: usize,
    /// Workgroup of the output device's IO thread, for the helpers to join
    pub workgroup: Option<Arc<AudioWorkgroup>>,
}

/// Helper render threads, installed with `Graph::set_workers`
pub(crate) struct Workers {
    queue: Sender<usize>,
    work: Receiver<usize>,
    /// Woken by the thread that finishes the last group of a quantum
    done: (Sender<()>, Receiver<()>),
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    /// The groups that wait for no other group, in the order they were queued last quantum, room
    /// for `MAX_GROUPS` made up front
    roots: RefCell<Vec<usize>>,
    /// Set for real-time helpers until they took the render thread's priority
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    match_render_thread: AtomicBool,
}

impl std::fmt::Debug for Workers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Workers")
            .field("helpers", &self.handles.len())
            .finish_non_exhaustive()
    }
}

impl Workers {
    /// Spawn `helpers` threads, which wait for work until dropped
    ///
    /// With `real_time`, the helpers ask for real-time priority and join the device workgroup,
    /// like the audio callback thread. Offline rendering passes `None`.
    ///
    /// # Panics
    ///
    /// Panics when the operating system cannot spawn a thread.
    pub(crate) fn spawn(
        helpers: usize,
        sample_rate: f32,
        event_sender: &Sender<EventDispatch>,
        real_time: Option<RealTime>,
    ) -> Self {
        let (queue, work) = crossbeam_channel::bounded(MAX_GROUPS + helpers);
        let done = crossbeam_channel::bounded(1);
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(Job {
                nodes: std::ptr::null(),
                plan: std::ptr::null(),
                current_frame: 0,
                current_time: 0.,
            }),
            remaining: AtomicUsize::new(0),
        });

        let handles = (1..=helpers)
            .map(|i| {
                let queue = queue.clone();
                let work = work.clone();
                let shared = Arc::clone(&shared);
                let done = done.0.clone();
                let event_sender = event_sender.clone();
                let real_time = real_time.clone();
                std::thread::Builder::new()
                    .name(format!("web-audio-render-{i}"))
                    .spawn(move || {
                        let workgroup = real_time.as_ref().and_then(|rt| rt.workgroup.clone());
                        // keeps the membership until the helper exits
                        let _member = real_time.as_ref().map(|rt| {
                            promote_to_real_time(rt.frames, sample_rate);
                            crate::io::fast_cores::prefer();
                            join_workgroup(workgroup.as_deref())
                        });
                        helper(&queue, &work, &done, &shared, sample_rate, event_sender);
                    })
                    .expect("Unable to spawn render thread")
            })
            .collect();

        Self {
            queue,
            work,
            done,
            shared,
            handles,
            roots: RefCell::new(Vec::with_capacity(MAX_GROUPS)),
            match_render_thread: AtomicBool::new(real_time.is_some()),
        }
    }

    /// Give each helper the render thread's real-time policy and priority, on Linux
    ///
    /// A helper promotes itself through `audio_thread_priority`, which asks for priority 10 there:
    /// under every interrupt thread of a PREEMPT_RT kernel (50), while the render thread that waits
    /// for it runs at what the backend gave it (65 under `jackd -P 70`). An interrupt then holds up
    /// the render thread through its helper. Called once, from the render thread.
    #[cfg(target_os = "linux")]
    fn take_render_thread_priority(&self) {
        use std::os::unix::thread::JoinHandleExt;
        static WARNED: Once = Once::new();
        // The kernel's flag, which an unprivileged thread cannot clear once set
        const SCHED_RESET_ON_FORK: libc::c_int = 0x4000_0000;

        // The syscalls rather than pthread_getschedparam, whose answer glibc may have cached
        // before the backend raised this thread.
        // SAFETY: pid 0 is the calling thread, and a zeroed sched_param is valid
        let mut param: libc::sched_param = unsafe { std::mem::zeroed() };
        let policy = unsafe { libc::sched_getscheduler(0) } & !SCHED_RESET_ON_FORK;
        let read = unsafe { libc::sched_getparam(0, &mut param) };
        if read != 0 || (policy != libc::SCHED_FIFO && policy != libc::SCHED_RR) {
            return;
        }

        for handle in &self.handles {
            // SAFETY: the helper runs until `Workers` drops, which joins it
            let set = unsafe {
                libc::pthread_setschedparam(
                    handle.as_pthread_t(),
                    policy | SCHED_RESET_ON_FORK,
                    &param,
                )
            };
            if set != 0 {
                WARNED.call_once(|| {
                    log::warn!(
                        "Render helpers keep their priority, the render thread's: error {set}"
                    );
                });
                return;
            }
        }
        log::debug!(
            "Render helpers run at the render thread's priority {}",
            param.sched_priority
        );
    }

    /// Render every group of `plan`, on the helpers and this thread, return when all finished
    pub(super) fn render(
        &self,
        nodes: &NodeCollection,
        plan: &GroupPlan,
        scope: &AudioWorkletGlobalScope,
    ) {
        #[cfg(target_os = "linux")]
        if self.match_render_thread.load(Ordering::Relaxed) {
            self.match_render_thread.store(false, Ordering::Relaxed);
            self.take_render_thread_priority();
        }

        // SAFETY: no group of this quantum is queued yet, so no helper reads the job, see `Shared`
        unsafe {
            *self.shared.job.get() = Job {
                nodes,
                plan,
                current_frame: scope.current_frame,
                current_time: scope.current_time,
            };
        }
        for (pending, group) in plan.pending.iter().zip(&plan.groups) {
            pending.store(group.dependencies, Ordering::Relaxed);
        }
        // a token left by the last quantum would only wake the wait below once for nothing
        let _ = self.done.1.try_recv();
        self.shared
            .remaining
            .store(plan.groups.len(), Ordering::Relaxed);

        let mut roots = self.roots.borrow_mut();
        heaviest_first(plan, &mut roots);
        for &group in roots.iter() {
            // the queue has room for every group, so this does not block
            self.queue.send(group).unwrap();
        }

        // Work too, and sleep while no group is ready, until the last group finished. Spinning
        // holds a core the helpers or the threads they wait for need: at real-time priority on
        // Linux, `yield_now` gives the core to no thread of normal priority. On a Pi 5 at 4
        // threads, a spin then yield read 1830% load against 167% for this wait.
        while self.shared.remaining.load(Ordering::Acquire) > 0 {
            let group = match self.work.try_recv() {
                Ok(group) => Some(group),
                Err(_) => crossbeam_channel::select! {
                    recv(self.work) -> group => group.ok(),
                    recv(self.done.1) -> _ => None,
                },
            };
            if let Some(group) = group {
                work(
                    nodes,
                    plan,
                    group,
                    scope,
                    &self.queue,
                    &self.done.0,
                    &self.shared.remaining,
                );
            }
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        for _ in &self.handles {
            let _ = self.queue.send(STOP);
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Reorder `roots`, the groups that depend on no other group, the slowest lately first
///
/// A long group taken last holds the quantum up while the other threads have nothing left to
/// take. A group moves ahead of the one before it only when it took an eighth longer, so groups
/// of about the same cost keep their place from quantum to quantum, and with it the caches of the
/// core that takes them. When the plan has other such groups, they start in group order. `roots`
/// needs room for every group, it does not grow here.
fn heaviest_first(plan: &GroupPlan, roots: &mut Vec<usize>) {
    // `order` starts with every group that depends on no other group
    let ready = || {
        plan.order
            .iter()
            .take_while(|&&group| plan.groups[group].dependencies == 0)
    };
    if roots.len() != ready().count() || ready().any(|group| !roots.contains(group)) {
        roots.clear();
        roots.extend(ready());
    }
    let cost = |group: usize| plan.cost[group].load(Ordering::Relaxed);
    for next in 1..roots.len() {
        let mut at = next;
        while at > 0 && cost(roots[at]) > cost(roots[at - 1]) + cost(roots[at - 1]) / 8 {
            roots.swap(at, at - 1);
            at -= 1;
        }
    }
}

/// Render `group`, then queue each group that depends on it and has all its inputs now
fn work(
    nodes: &NodeCollection,
    plan: &GroupPlan,
    group: usize,
    scope: &AudioWorkletGlobalScope,
    queue: &Sender<usize>,
    done: &Sender<()>,
    remaining: &AtomicUsize,
) {
    // A panic of a processor is caught per node, so a panic here is a bug in the scheduler. Still
    // count the group down, so the quantum completes instead of the render thread waiting forever.
    let start = Instant::now();
    let rendered = panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: a group is queued once per quantum, after every group it depends on finished
        // (`pending` counts them down with AcqRel). So this thread alone works on it, and the
        // mailboxes it reads were written.
        unsafe { Graph::render_group(nodes, plan, group, scope) }
    }));
    if rendered.is_err() {
        log::error!("Render group {group} panicked");
    }
    // Only this thread works on the group this quantum, the next quantum reads it after `done`
    let cost = &plan.cost[group];
    let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let last = cost.load(Ordering::Relaxed);
    cost.store(last - last / 16 + elapsed / 16, Ordering::Relaxed);

    for &dependent in &plan.groups[group].dependents {
        if plan.pending[dependent].fetch_sub(1, Ordering::AcqRel) == 1 {
            // the queue has room for every group, so this does not block
            queue.send(dependent).unwrap();
        }
    }
    if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
        // a full channel already holds the wake-up
        let _ = done.try_send(());
    }
}

/// Give the calling helper real-time priority, or warn once and carry on at normal priority
fn promote_to_real_time(frames: usize, sample_rate: f32) {
    static WARNED: Once = Once::new();

    // buffer sizes and sample rates are far below u32::MAX
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let promoted = audio_thread_priority::promote_current_thread_to_real_time(
        frames as u32,
        sample_rate as u32,
    );
    match promoted {
        // the thread keeps the priority until it exits
        Ok(_) => log::debug!("Render helper runs at real-time priority"),
        Err(e) => WARNED.call_once(|| {
            log::warn!("Render helpers run at normal priority, real-time priority refused: {e}");
        }),
    }
}

/// Join the device workgroup with the calling helper, or warn once
///
/// Without it, macOS runs real-time helpers on efficiency cores.
fn join_workgroup(workgroup: Option<&AudioWorkgroup>) -> Option<impl Sized + '_> {
    static WARNED: Once = Once::new();

    let member = workgroup?.join();
    match member {
        Some(_) => log::debug!("Render helper joined the audio workgroup"),
        None => {
            WARNED.call_once(|| log::warn!("Render helpers could not join the audio workgroup"))
        }
    }
    member
}

/// Main loop of a helper thread
fn helper(
    queue: &Sender<usize>,
    work_queue: &Receiver<usize>,
    done: &Sender<()>,
    shared: &Shared,
    sample_rate: f32,
    event_sender: Sender<EventDispatch>,
) {
    let mut scope = AudioWorkletGlobalScope {
        current_frame: 0,
        current_time: 0.,
        sample_rate,
        node_id: Cell::new(AudioNodeId(0)),
        event_sender,
    };

    // Same floating point mode as the render thread, so any thread count renders the same samples
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    unsafe {
        // SAFETY: as for the render thread (`src/render/thread.rs`)
        no_denormals::no_denormals(|| helper_loop(queue, work_queue, done, shared, &mut scope));
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    helper_loop(queue, work_queue, done, shared, &mut scope);
}

fn helper_loop(
    queue: &Sender<usize>,
    work_queue: &Receiver<usize>,
    done: &Sender<()>,
    shared: &Shared,
    scope: &mut AudioWorkletGlobalScope,
) {
    // Sleep as soon as the queue is empty, beyond the short backoff inside `recv`. At real-time
    // priority, spinning counts against the time-constraint budget: on macOS at 64 voices per
    // track, a 50 us spin raised missed callbacks from 0.2% to 1.1%, a 3 ms spin to 34%.
    while let Ok(group) = work_queue.recv() {
        if group == STOP {
            break;
        }
        // SAFETY: the job of this quantum was published before the group was queued
        let job = unsafe { *shared.job.get() };
        scope.current_frame = job.current_frame;
        scope.current_time = job.current_time;
        // SAFETY: the quantum is running, see `Shared`
        let (nodes, plan) = unsafe { (&*job.nodes, &*job.plan) };
        work(nodes, plan, group, scope, queue, done, &shared.remaining);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use super::super::groups::Group;
    use super::*;

    /// Groups 1 to 3 wait for nothing, the destination's group 0 waits for them
    fn plan(costs: [u64; 4]) -> GroupPlan {
        let mut plan = GroupPlan::default();
        plan.groups = (0..4).map(|_| Group::default()).collect();
        plan.groups[0].dependencies = 3;
        plan.order = vec![1, 2, 3, 0];
        plan.cost = costs.map(AtomicU64::new).into();
        plan
    }

    #[test]
    fn the_slowest_ready_group_is_queued_first() {
        let mut roots = Vec::with_capacity(MAX_GROUPS);
        let plan = plan([9000, 500, 2000, 500]);
        alloc_counter::deny_alloc(|| heaviest_first(&plan, &mut roots));
        assert_eq!(roots, [2, 1, 3]);
    }

    #[test]
    fn a_group_about_as_slow_keeps_its_place() {
        let mut roots = Vec::with_capacity(MAX_GROUPS);
        heaviest_first(&plan([0, 1000, 1100, 1000]), &mut roots);
        assert_eq!(roots, [1, 2, 3]);

        // the last order stands while the costs stay close
        heaviest_first(&plan([0, 1000, 1500, 1000]), &mut roots);
        assert_eq!(roots, [2, 1, 3]);
        heaviest_first(&plan([0, 1100, 1000, 1000]), &mut roots);
        assert_eq!(roots, [2, 1, 3]);
    }

    #[test]
    fn other_ready_groups_start_in_group_order() {
        let mut roots = Vec::with_capacity(MAX_GROUPS);
        roots.extend([7, 5]);
        heaviest_first(&plan([0, 1000, 1000, 1000]), &mut roots);
        assert_eq!(roots, [1, 2, 3]);
    }
}
