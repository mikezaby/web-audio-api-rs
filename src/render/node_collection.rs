use crate::context::{AudioNodeId, DESTINATION_NODE_ID};
use crate::render::graph::Node;

use std::cell::RefCell;
use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

#[derive(Default)]
pub(super) struct AudioNodeIdHasher(u64);

impl Hasher for AudioNodeIdHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _bytes: &[u8]) {
        panic!("AudioNodeIdHasher only supports u64 keys");
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

pub(super) type AudioNodeIdSet = HashSet<AudioNodeId, BuildHasherDefault<AudioNodeIdHasher>>;

#[derive(Debug)]
pub(crate) struct NodeCollection {
    nodes: Vec<Option<RefCell<Node>>>,
    /// Per node id, whether the node is left out of the render quanta. Apart from the nodes, so a
    /// render passes a sleeping node without touching its memory. Render threads share the
    /// collection, and each sets the flags of the nodes of the groups it renders.
    asleep: Vec<AtomicBool>,
    /// Per node id, the first sample a sleeping node's output held as it fell asleep: a settled
    /// param's value. Its owner reads it here, a few bytes from the flags, rather than through
    /// the param's node, quantum, channel and buffer, each a cache miss on a small core.
    settled: Vec<AtomicU32>,
    /// Whether a render times each node. Changes only between render quanta.
    timing: bool,
}

impl NodeCollection {
    pub fn new() -> Self {
        let mut instance = Self {
            nodes: Vec::with_capacity(64),
            asleep: Vec::with_capacity(64),
            settled: Vec::with_capacity(64),
            timing: false,
        };
        instance.ensure_capacity(64);
        instance
    }

    // NodeCollection is considered empty until the destination is set up
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        let destination_id = DESTINATION_NODE_ID.0 as usize;
        self.nodes[destination_id].is_none()
    }

    #[inline(always)]
    fn ensure_capacity(&mut self, new_len: usize) {
        let len = new_len.max(self.nodes.len());
        self.nodes.resize_with(len, || None);
        self.asleep.resize_with(len, || AtomicBool::new(false));
        self.settled.resize_with(len, || AtomicU32::new(0));
    }

    #[inline(always)]
    pub fn insert(&mut self, index: AudioNodeId, value: RefCell<Node>) {
        let index = index.0 as usize;
        self.ensure_capacity(index + 1);
        self.nodes[index] = Some(value);
        *self.asleep[index].get_mut() = false;
    }

    #[inline(always)]
    pub fn is_asleep(&self, index: AudioNodeId) -> bool {
        self.asleep[index.0 as usize].load(Ordering::Relaxed)
    }

    /// Leaves the node out of the render quanta, keeping `first`, its output's first sample
    #[inline(always)]
    pub fn sleep(&self, index: AudioNodeId, first: f32) {
        let index = index.0 as usize;
        self.settled[index].store(first.to_bits(), Ordering::Relaxed);
        self.asleep[index].store(true, Ordering::Relaxed);
    }

    /// The first sample of a sleeping node's output, as a slice of one; `None` while it renders
    #[inline(always)]
    pub fn settled(&self, index: AudioNodeId) -> Option<&[f32]> {
        let index = index.0 as usize;
        if !self.asleep[index].load(Ordering::Relaxed) {
            return None;
        }
        // SAFETY: `sleep` writes the value as the node falls asleep, on the thread rendering its
        // group, and nothing writes it again until the node renders. Its readers are its owner,
        // rendering in the same group, and only while it sleeps, so no write happens while a
        // slice is held. AtomicU32 has the size and alignment of f32.
        Some(unsafe { std::slice::from_raw_parts(self.settled[index].as_ptr().cast::<f32>(), 1) })
    }

    /// Writes only when the node sleeps, so render threads waking their own nodes do not write
    /// to cache lines another thread reads
    #[inline(always)]
    pub fn wake(&self, index: AudioNodeId) {
        let asleep = &self.asleep[index.0 as usize];
        if asleep.load(Ordering::Relaxed) {
            asleep.store(false, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub fn remove(&mut self, index: AudioNodeId) -> RefCell<Node> {
        self.nodes[index.0 as usize]
            .take()
            .expect("Unable to remove non-existing Node in NodeCollection")
    }

    #[inline(always)]
    pub fn keys(&self) -> impl Iterator<Item = AudioNodeId> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.as_ref().and(Some(AudioNodeId(i as u64))))
    }

    #[inline(always)]
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut RefCell<Node>> {
        self.nodes.iter_mut().filter_map(Option::as_mut)
    }

    #[inline(always)]
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (AudioNodeId, &mut RefCell<Node>)> {
        self.nodes
            .iter_mut()
            .enumerate()
            .filter_map(|(i, v)| v.as_mut().map(|m| (AudioNodeId(i as u64), m)))
    }

    #[inline(always)]
    pub fn timing(&self) -> bool {
        self.timing
    }

    pub fn set_timing(&mut self, on: bool) {
        self.timing = on;
    }

    /// Upper bound of the node ids, for state indexed by id
    #[inline(always)]
    pub fn id_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline(always)]
    pub fn contains(&self, index: AudioNodeId) -> bool {
        self.nodes[index.0 as usize].is_some()
    }

    #[inline(always)]
    pub fn get_mut(&mut self, index: AudioNodeId) -> Option<&mut RefCell<Node>> {
        self.nodes[index.0 as usize].as_mut()
    }

    #[track_caller]
    #[inline(always)]
    pub fn get_unchecked(&self, index: AudioNodeId) -> &RefCell<Node> {
        self.nodes[index.0 as usize].as_ref().unwrap()
    }

    #[track_caller]
    #[inline(always)]
    pub fn get_unchecked_mut(&mut self, index: AudioNodeId) -> &mut Node {
        self.nodes[index.0 as usize].as_mut().unwrap().get_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // regression test for:
    // https://github.com/orottier/web-audio-api-rs/issues/389
    #[test]
    fn test_empty() {
        let nodes = NodeCollection::new();
        assert!(nodes.is_empty());
    }
}
