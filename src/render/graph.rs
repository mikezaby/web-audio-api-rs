//! The audio graph topology and render algorithm

mod groups;
#[cfg(test)]
mod test;
pub(crate) mod workers;

use std::any::Any;
use std::cell::RefCell;
use std::panic::{self, AssertUnwindSafe};
use std::time::{Duration, Instant};

#[cfg(feature = "diagnostics")]
use crate::context::{AudioGraphDiagnostics, AudioGraphEdgeDiagnostics, AudioNodeDiagnostics};
use crate::context::{AudioNodeId, AudioNodeRenderTime};
use smallvec::{smallvec, SmallVec};

use super::node_collection::AudioNodeIdSet;
use super::{Alloc, AudioParamValues, AudioProcessor, AudioRenderQuantum, NodeCollection};
use crate::node::{ChannelConfigInner, ChannelCountMode, ChannelInterpretation};
use crate::render::AudioWorkletGlobalScope;
use groups::{GroupPlan, Mailbox, SyncCell};
use workers::{Workers, MAX_GROUPS};

/// Connection between two audio nodes
struct OutgoingEdge {
    /// index of the current Nodes output port
    self_index: usize,
    /// reference to the other Node
    other_id: AudioNodeId,
    /// index of the other Nodes input port
    other_index: usize,
    /// index of the mailbox carrying this edge to another render group, `usize::MAX` for none
    mailbox: usize,
}

impl std::fmt::Debug for OutgoingEdge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut format = f.debug_struct("OutgoingEdge");
        format
            .field("self_index", &self.self_index)
            .field("other_id", &self.other_id);
        if self.other_index == usize::MAX {
            format.field("other_index", &"HIDDEN");
        } else {
            format.field("other_index", &self.other_index);
        }
        format.finish()
    }
}

/// Renderer Node in the Audio Graph
pub struct Node {
    /// AudioNodeId, to be sent back to the control thread when this node is dropped
    reclaim_id: Option<llq::Node<AudioNodeId>>,
    /// Renderer: converts inputs to outputs
    processor: Box<dyn AudioProcessor>,
    /// Reusable input buffers
    inputs: Vec<AudioRenderQuantum>,
    /// Reusable output buffers, consumed by subsequent Nodes in this graph
    outputs: Vec<AudioRenderQuantum>,
    /// Channel configuration: determines up/down-mixing of inputs
    channel_config: ChannelConfigInner,
    /// Outgoing edges: tuple of outcoming node reference, our output index and their input index
    outgoing_edges: SmallVec<[OutgoingEdge; 2]>,
    /// Indicates if the control thread has dropped this Node
    control_handle_dropped: bool,
    /// Indicates if the node has any incoming connections (for lifecycle management)
    has_inputs_connected: bool,
    /// Indicates if the node can act as a cycle breaker (only DelayNode for now)
    cycle_breaker: bool,
    /// Render group the node was registered in
    render_group: u32,
    /// Render tag the node was registered with
    render_tag: u32,
    /// Buffer pool of its render group
    alloc: Alloc,
    /// Its render time since the last read, counted while the graph times its nodes
    time: RenderTime,
}

/// The render time of a node since the last read
#[derive(Clone, Copy, Debug, Default)]
struct RenderTime {
    total: Duration,
    worst: Duration,
    quanta: u32,
}

impl RenderTime {
    fn add(&mut self, elapsed: Duration) {
        self.total += elapsed;
        self.worst = self.worst.max(elapsed);
        self.quanta += 1;
    }
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Node")
            .field("id", &self.reclaim_id.as_deref())
            .field("processor", &self.processor)
            .field("channel_config", &self.channel_config)
            .field("outgoing_edges", &self.outgoing_edges)
            .field("control_handle_dropped", &self.control_handle_dropped)
            .field("cycle_breaker", &self.cycle_breaker)
            .field("render_group", &self.render_group)
            .field("render_tag", &self.render_tag)
            .finish_non_exhaustive()
    }
}

impl Node {
    /// Render an audio quantum
    fn process(&mut self, params: AudioParamValues<'_>, scope: &AudioWorkletGlobalScope) -> bool {
        self.processor
            .process(&self.inputs[..], &mut self.outputs[..], params, scope)
    }

    /// Determine if this node is done playing and can be removed from the audio graph
    fn can_free(&self, tail_time: bool) -> bool {
        // Only drop when the Control thread has dropped its handle.
        // Otherwise the node can be reconnected/restarted etc.
        if !self.control_handle_dropped {
            return false;
        }

        // When the nodes has no incoming connections:
        if !self.has_inputs_connected {
            // Drop when the processor reports it won't yield output.
            if !tail_time {
                return true;
            }

            // Drop when the node does not have any inputs and outputs
            if self.outgoing_edges.is_empty() {
                return true;
            }
        }

        // Node has no control handle and does have inputs connected.
        // Drop when the processor when it has no outputs connected and does not have side effects
        if !self.processor.has_side_effects() && self.outgoing_edges.is_empty() {
            return true;
        }

        // Otherwise, do not drop the node.
        false
    }

    /// Get the current buffer for AudioParam values
    pub fn get_buffer(&self) -> &AudioRenderQuantum {
        self.outputs.first().unwrap()
    }
}

/// Most emptied input and output lists kept for new nodes
const SPARE_QUANTA: usize = 256;

/// Where the topological sort is with a node
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Visit {
    New,
    /// On the path being visited, a cycle if it shows up again
    OnPath,
    Done,
}

/// Keeps the node order topological as edges are added, so a node or edge added while the
/// graph plays does not re-sort every node (see `Graph::repair_order`)
#[derive(Debug, Default)]
struct OrderRepair {
    /// Each node's index in `ordered`, by node id, `u32::MAX` for none
    positions: Vec<u32>,
    /// The repair that last reached each node id
    seen: Vec<u32>,
    stamp: u32,
    stack: Vec<AudioNodeId>,
    kept: Vec<AudioNodeId>,
    /// The nodes the last repair moved, in their new order
    moved: Vec<AudioNodeId>,
    /// The positions the last repair reordered, `moved` coming last among them
    span: (usize, usize),
}

impl OrderRepair {
    fn position(&self, id: AudioNodeId) -> Option<usize> {
        match self.positions.get(id.0 as usize) {
            Some(&position) if position != u32::MAX => Some(position as usize),
            _ => None,
        }
    }

    /// Positions of `ordered[range]`
    fn number(&mut self, ordered: &[AudioNodeId], range: std::ops::Range<usize>) {
        for index in range {
            let id = ordered[index].0 as usize;
            if self.positions.len() <= id {
                self.positions.resize(id + 1, u32::MAX);
            }
            self.positions[id] = index as u32;
        }
    }

    /// Whether the last repair moved `id`
    fn moved_last(&self, id: AudioNodeId) -> bool {
        !self.moved.is_empty() && self.seen.get(id.0 as usize) == Some(&self.stamp)
    }

    fn renumber(&mut self, ordered: &[AudioNodeId]) {
        self.positions.fill(u32::MAX);
        self.number(ordered, 0..ordered.len());
        self.moved.clear();
    }
}

/// The audio graph
pub(crate) struct Graph {
    /// Processing Nodes
    nodes: NodeCollection,
    /// Buffer pool per render group. A buffer never leaves the nodes of its group, so groups
    /// can render on separate threads, however they are merged.
    pools: Vec<(u32, Alloc)>,
    /// Message channel to notify control thread of reclaimable AudioNodeIds
    reclaim_id_channel: llq::Producer<AudioNodeId>,
    /// Topological ordering of the nodes
    ordered: Vec<AudioNodeId>,
    /// Whether the graph topology changed since `ordered` was computed
    ordered_dirty: bool,
    /// Topological sorting helper, the visit state of each node id
    marked: Vec<Visit>,
    /// Topological sorting helper
    marked_temp: Vec<AudioNodeId>,
    /// Topological sorting helper, boxed to keep `Graph` small to move
    in_cycle: Box<AudioNodeIdSet>,
    /// Topological sorting helper
    cycle_breakers: Vec<AudioNodeId>,
    /// Split of the nodes into render groups, boxed to keep `Graph` small to move
    plan: Box<GroupPlan>,
    /// What keeps `ordered` topological without a re-sort, boxed to keep `Graph` small
    repair: Box<OrderRepair>,
    /// Helper threads rendering groups alongside the render thread, boxed to keep `Graph` small
    workers: Option<Box<Workers>>,
    /// Nodes that ended this quantum, removed once every node rendered
    dropped: Vec<AudioNodeId>,
    /// Emptied input and output lists of removed nodes, reused for new nodes so the render
    /// thread neither frees nor allocates them
    spare_quanta: Vec<Vec<AudioRenderQuantum>>,
}

impl std::fmt::Debug for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Graph")
            .field("nodes", &self.nodes)
            .field("ordered", &self.ordered)
            .finish_non_exhaustive()
    }
}

impl Graph {
    pub fn new(reclaim_id_channel: llq::Producer<AudioNodeId>) -> Self {
        Graph {
            nodes: NodeCollection::new(),
            pools: vec![(0, Alloc::with_capacity(64))],
            reclaim_id_channel,
            ordered: vec![],
            ordered_dirty: false,
            marked: vec![],
            marked_temp: vec![],
            in_cycle: Box::default(),
            cycle_breakers: vec![],
            plan: Box::default(),
            repair: Box::default(),
            workers: None,
            dropped: Vec::with_capacity(64),
            spare_quanta: Vec::with_capacity(SPARE_QUANTA),
        }
    }

    /// Render groups on the helpers too, or on the render thread alone with `None`
    pub fn set_workers(&mut self, workers: Option<Box<Workers>>) {
        self.workers = workers;
    }

    /// Time the rendering of every node from now on, or stop; times start from zero when it starts
    pub fn set_render_timing(&mut self, on: bool) {
        if on && !self.nodes.timing() {
            for node in self.nodes.values_mut() {
                node.get_mut().time = RenderTime::default();
            }
        }
        self.nodes.set_timing(on);
    }

    /// Move the render times of the nodes that rendered into `times`, as far as its capacity
    /// goes, and start counting anew; returns how many found no room
    ///
    /// Allocates nothing: `times` comes with its capacity from the control thread.
    // ponytail: a node removed before the read takes its time with it; keep it per tag if ended
    // sources (one-shot buffer players) turn out to matter
    pub fn read_render_times(&mut self, times: &mut Vec<AudioNodeRenderTime>) -> usize {
        let mut missed = 0;
        for (id, node) in self.nodes.iter_mut() {
            let node = node.get_mut();
            let time = std::mem::take(&mut node.time);
            if time.quanta == 0 {
                continue;
            }
            if times.len() == times.capacity() {
                missed += 1;
                continue;
            }
            times.push(AudioNodeRenderTime {
                id: id.0,
                render_group: node.render_group,
                render_tag: node.render_tag,
                total: time.total,
                worst: time.worst,
                quanta: time.quanta,
            });
        }
        missed
    }

    #[cfg(feature = "diagnostics")]
    pub fn diagnostics(&self) -> AudioGraphDiagnostics {
        let mut edge_count = 0;
        let mut cycle_breakers = Vec::new();
        let mut nodes = Vec::new();

        for id in self.nodes.keys() {
            let node = self.nodes.get_unchecked(id).borrow();
            let outgoing_edges: Vec<_> = node
                .outgoing_edges
                .iter()
                .map(|edge| AudioGraphEdgeDiagnostics {
                    output: edge.self_index,
                    destination: edge.other_id.0,
                    input: (edge.other_index != usize::MAX).then_some(edge.other_index),
                })
                .collect();

            edge_count += outgoing_edges.len();

            if node.cycle_breaker {
                cycle_breakers.push(id.0);
            }

            nodes.push(AudioNodeDiagnostics {
                id: id.0,
                processor: node.processor.name().to_string(),
                inputs: node.inputs.len(),
                outputs: node.outputs.len(),
                input_channels: node
                    .inputs
                    .iter()
                    .map(AudioRenderQuantum::number_of_channels)
                    .collect(),
                output_channels: node
                    .outputs
                    .iter()
                    .map(AudioRenderQuantum::number_of_channels)
                    .collect(),
                channel_config: format!("{:?}", node.channel_config),
                outgoing_edges,
                control_handle_dropped: node.control_handle_dropped,
                has_inputs_connected: node.has_inputs_connected,
                cycle_breaker: node.cycle_breaker,
                has_side_effects: node.processor.has_side_effects(),
                render_group: node.render_group,
            });
        }

        let node_count = nodes.len();

        AudioGraphDiagnostics {
            active: self.is_active(),
            node_count,
            edge_count,
            ordered: self.ordered.iter().map(|id| id.0).collect(),
            in_cycle: self.in_cycle.iter().map(|id| id.0).collect(),
            cycle_breakers,
            nodes,
        }
    }

    /// Check if the graph is fully initialized and can start rendering
    pub fn is_active(&self) -> bool {
        // currently we only require the destination node to be present
        !self.nodes.is_empty()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_node(
        &mut self,
        index: AudioNodeId,
        reclaim_id: llq::Node<AudioNodeId>,
        processor: Box<dyn AudioProcessor>,
        number_of_inputs: usize,
        number_of_outputs: usize,
        channel_config: ChannelConfigInner,
        render_group: u32,
        render_tag: u32,
    ) {
        // todo: pre-allocate the buffers on the control thread

        let alloc = match self.pools.iter().find(|(group, _)| *group == render_group) {
            Some((_, alloc)) => alloc.clone(),
            None => {
                // ponytail: the pool of a new render group is allocated on the render thread
                let alloc = Alloc::with_capacity(16);
                self.pools.push((render_group, alloc.clone()));
                alloc
            }
        };
        alloc.add_node();

        // set input and output buffers to single channel of silence, will be upmixed when
        // necessary
        let mut inputs = self.spare_quanta(number_of_inputs);
        inputs.extend((0..number_of_inputs).map(|_| AudioRenderQuantum::from(alloc.silence())));
        let mut outputs = self.spare_quanta(number_of_outputs);
        outputs.extend((0..number_of_outputs).map(|_| AudioRenderQuantum::from(alloc.silence())));

        self.nodes.insert(
            index,
            RefCell::new(Node {
                reclaim_id: Some(reclaim_id),
                processor,
                inputs,
                outputs,
                channel_config,
                outgoing_edges: smallvec![],
                control_handle_dropped: false,
                has_inputs_connected: false,
                cycle_breaker: false,
                render_group,
                render_tag,
                alloc,
                time: RenderTime::default(),
            }),
        );

        // add to ordered list (some nodes should be processed even if not connected), last:
        // with no edges yet it may render anywhere, and its edges repair the order
        // a node in a render group takes the end of its group's list, or a new group re-sorts
        if self.ordered_dirty {
            return;
        }
        let placed = if self.plan.groups.is_empty() {
            render_group == 0
        } else {
            self.place_in_plan(index, render_group)
        };
        if placed {
            self.ordered.push(index);
            let end = self.ordered.len();
            self.repair.number(&self.ordered, end - 1..end);
        } else {
            self.ordered_dirty = true;
        }
    }

    /// An empty list for `len` quanta, a spare one when there is one
    fn spare_quanta(&mut self, len: usize) -> Vec<AudioRenderQuantum> {
        match self.spare_quanta.iter().position(|v| v.capacity() >= len) {
            Some(index) if len > 0 => self.spare_quanta.swap_remove(index),
            _ => Vec::with_capacity(len),
        }
    }

    pub fn add_edge(&mut self, source: (AudioNodeId, usize), dest: (AudioNodeId, usize)) {
        self.nodes
            .get_unchecked_mut(source.0)
            .outgoing_edges
            .push(OutgoingEdge {
                self_index: source.1,
                other_id: dest.0,
                other_index: dest.1,
                mailbox: usize::MAX,
            });

        // repair the ordering, or void it
        if !self.ordered_dirty {
            let repaired = self.repair_order(source.0, dest.0) && self.plan_edge(source, dest);
            self.ordered_dirty = !repaired;
        }
    }

    /// Keeps `ordered` topological once an edge `x -> y` is in, without re-sorting
    ///
    /// An edge along the order needs nothing. One against it moves what `y` reaches before
    /// `x`'s place to just after `x`, the rest of that span keeping its order: nothing moved
    /// has an edge into the rest of the span, or the rest would have been reached. This is
    /// one side of Pearce and Kelly's repair. False when only a full sort will do: the edge
    /// closes a cycle (a cycle breaker or muting is the sort's to decide), or a node has no
    /// place in the order.
    fn repair_order(&mut self, x: AudioNodeId, y: AudioNodeId) -> bool {
        let repair = &mut *self.repair;
        repair.moved.clear();
        if !self.in_cycle.is_empty() || x == y {
            return false;
        }
        let (Some(px), Some(py)) = (repair.position(x), repair.position(y)) else {
            return false;
        };
        if px < py {
            return true;
        }

        repair.stamp = repair.stamp.wrapping_add(1);
        if repair.stamp == 0 {
            repair.seen.fill(0);
            repair.stamp = 1;
        }
        let stamp = repair.stamp;
        if repair.seen.len() < repair.positions.len() {
            repair.seen.resize(repair.positions.len(), 0);
        }
        repair.seen[y.0 as usize] = stamp;
        repair.stack.clear();
        repair.stack.push(y);
        while let Some(id) = repair.stack.pop() {
            for edge in &self.nodes.get_unchecked(id).borrow().outgoing_edges {
                let next = edge.other_id;
                if next == x {
                    return false;
                }
                match repair.position(next) {
                    Some(position) if position < px => {}
                    Some(_) => continue,
                    None => return false,
                }
                let seen = &mut repair.seen[next.0 as usize];
                if *seen != stamp {
                    *seen = stamp;
                    repair.stack.push(next);
                }
            }
        }

        repair.kept.clear();
        for &id in &self.ordered[py..=px] {
            if repair.seen[id.0 as usize] == stamp {
                repair.moved.push(id);
            } else {
                repair.kept.push(id);
            }
        }
        let span = &mut self.ordered[py..=px];
        let kept = repair.kept.len();
        span[..kept].copy_from_slice(&repair.kept);
        span[kept..].copy_from_slice(&repair.moved);
        repair.number(&self.ordered, py..px + 1);
        repair.span = (py, px);
        true
    }

    pub fn remove_edge(&mut self, source: (AudioNodeId, usize), dest: (AudioNodeId, usize)) {
        self.nodes
            .get_unchecked_mut(source.0)
            .outgoing_edges
            .retain(|edge| {
                edge.other_id != dest.0 || edge.self_index != source.1 || edge.other_index != dest.1
            });

        // Removing an edge cannot invalidate an existing topological order. Re-sort only when
        // this removal may release nodes that were omitted because they are part of a cycle.
        if !self.in_cycle.is_empty() {
            self.ordered_dirty = true;
        }
    }

    pub fn mark_control_handle_dropped(&mut self, index: AudioNodeId) {
        // Issue #92, a race condition can occur for AudioParams. They may have already been
        // removed from the audio graph if the node they feed into was dropped.
        // Therefore, do not assume this node still exists:
        if let Some(node) = self.nodes.get_mut(index) {
            node.get_mut().control_handle_dropped = true;
            // it renders again to find out whether it can be freed
            self.nodes.wake(index);
        }
    }

    pub fn mark_cycle_breaker(&mut self, index: AudioNodeId) {
        self.nodes.get_unchecked_mut(index).cycle_breaker = true;
    }

    pub fn set_channel_count(&mut self, index: AudioNodeId, v: usize) {
        self.nodes.get_unchecked_mut(index).channel_config.count = v;
    }
    pub fn set_channel_count_mode(&mut self, index: AudioNodeId, v: ChannelCountMode) {
        self.nodes
            .get_unchecked_mut(index)
            .channel_config
            .count_mode = v;
    }
    pub fn set_channel_interpretation(&mut self, index: AudioNodeId, v: ChannelInterpretation) {
        self.nodes
            .get_unchecked_mut(index)
            .channel_config
            .interpretation = v;
    }

    pub fn route_message(&mut self, index: AudioNodeId, msg: &mut dyn Any) {
        self.nodes.get_unchecked_mut(index).processor.onmessage(msg);
        self.nodes.wake(index);
    }

    /// Helper function for `order_nodes` - traverse node and outgoing edges
    ///
    /// The return value indicates `cycle_breaker_applied`:
    /// - true: a cycle was found and a cycle breaker was applied, current ordering is invalidated
    /// - false: visiting this leg was successful and no topological changes were applied
    fn visit(
        &self,
        node_id: AudioNodeId,
        marked: &mut [Visit],
        marked_temp: &mut Vec<AudioNodeId>,
        ordered: &mut Vec<AudioNodeId>,
        in_cycle: &mut AudioNodeIdSet,
        cycle_breakers: &mut Vec<AudioNodeId>,
    ) -> bool {
        // If this node is in the cycle detection list, it is part of a cycle!
        if marked[node_id.0 as usize] == Visit::OnPath {
            let pos = marked_temp.iter().position(|&m| m == node_id).unwrap();
            // check if we can find some node that can break the cycle
            let cycle_breaker_node = marked_temp
                .iter()
                .skip(pos)
                .find(|&&node_id| self.nodes.get_unchecked(node_id).borrow().cycle_breaker);

            match cycle_breaker_node {
                Some(&node_id) => {
                    // store node id to clear the node outgoing edges
                    cycle_breakers.push(node_id);

                    return true;
                }
                None => {
                    // Mark all nodes in the cycle
                    in_cycle.extend(marked_temp[pos..].iter().copied());
                    // Do not continue, as we already have visited all these nodes
                    return false;
                }
            }
        }

        // Do not visit nodes multiple times
        if marked[node_id.0 as usize] == Visit::Done {
            return false;
        }

        // Add node to the current cycle detection list
        marked[node_id.0 as usize] = Visit::OnPath;
        marked_temp.push(node_id);

        // Visit outgoing nodes, and call `visit` on them recursively
        for edge in self
            .nodes
            .get_unchecked(node_id)
            .borrow()
            .outgoing_edges
            .iter()
        {
            let cycle_breaker_applied = self.visit(
                edge.other_id,
                marked,
                marked_temp,
                ordered,
                in_cycle,
                cycle_breakers,
            );
            if cycle_breaker_applied {
                return true;
            }
        }

        // Then add this node to the ordered list
        ordered.push(node_id);

        // Finished visiting all nodes in this leg, the node is on top of the cycle detection list
        debug_assert_eq!(marked_temp.last(), Some(&node_id));
        marked_temp.pop();
        marked[node_id.0 as usize] = Visit::Done;

        false
    }

    /// Determine the order of the audio nodes for rendering
    ///
    /// By inspecting the audio node connections, we can determine which nodes should render before
    /// other nodes. For example, in a graph with an audio source, a gain node and the destination
    /// node, at every render quantum the source should render first and after that the gain node.
    ///
    /// Inspired by the spec recommendation at
    /// <https://webaudio.github.io/web-audio-api/#rendering-loop>
    ///
    /// The goals are:
    /// - Perform a topological sort of the graph
    /// - Break cycles when possible (if there is a DelayNode present)
    /// - Mute nodes that are still in a cycle
    /// - For performance: no new allocations (reuse Vecs)
    fn order_nodes(&mut self) {
        // For borrowck reasons, we need the `visit` call to be &self.
        // So move out the bookkeeping Vecs, and pass them around as &mut.
        let mut ordered = std::mem::take(&mut self.ordered);
        let mut marked = std::mem::take(&mut self.marked);
        let mut marked_temp = std::mem::take(&mut self.marked_temp);
        let mut in_cycle = std::mem::take(&mut *self.in_cycle);
        let mut cycle_breakers = std::mem::take(&mut self.cycle_breakers);

        // When a cycle breaker is applied, the graph topology changes and we need to run the
        // ordering again
        loop {
            // Clear previous administration
            ordered.clear();
            marked.clear();
            marked.resize(self.nodes.id_count(), Visit::New);
            marked_temp.clear();
            in_cycle.clear();
            cycle_breakers.clear();

            // Visit all registered nodes, and perform a depth first traversal.
            //
            // We cannot just start from the AudioDestinationNode and visit all nodes connecting to it,
            // since the audio graph could contain legs detached from the destination and those should
            // still be rendered.
            let mut cycle_breaker_applied = false;
            for node_id in self.nodes.keys() {
                cycle_breaker_applied = self.visit(
                    node_id,
                    &mut marked,
                    &mut marked_temp,
                    &mut ordered,
                    &mut in_cycle,
                    &mut cycle_breakers,
                );

                if cycle_breaker_applied {
                    break;
                }
            }

            if cycle_breaker_applied {
                // clear the outgoing edges of the nodes that have been recognized as cycle breaker
                cycle_breakers.iter().for_each(|node_id| {
                    self.nodes
                        .get_unchecked_mut(*node_id)
                        .outgoing_edges
                        .clear();
                });

                continue;
            }

            break;
        }

        // Remove nodes from the ordering if they are part of a cycle. The spec mandates that their
        // outputs should be silenced, but with our rendering algorithm that is not necessary.
        // `retain` leaves the ordering in place
        ordered.retain(|o| !in_cycle.contains(o));

        // The `visit` function adds child nodes before their parent, so reverse the order
        ordered.reverse();

        // Re-instate Vecs
        self.ordered = ordered;
        self.ordered_dirty = false;
        self.marked = marked;
        self.marked_temp = marked_temp;
        *self.in_cycle = in_cycle;
        self.cycle_breakers = cycle_breakers;
        self.repair.renumber(&self.ordered);

        self.plan_groups();
    }

    /// Render a single audio quantum by traversing the node list
    pub fn render(&mut self, scope: &AudioWorkletGlobalScope) -> &AudioRenderQuantum {
        // if the audio graph was changed, determine the new ordering
        if self.ordered_dirty {
            self.order_nodes();
        }

        if self.plan.groups.is_empty() {
            // the flag is read once a quantum, so a render without timing runs the untimed code
            if self.nodes.timing() {
                self.render_ordered::<true>(scope);
            } else {
                self.render_ordered::<false>(scope);
            }
        } else {
            self.render_groups(scope);
        }

        if !self.dropped.is_empty() {
            self.remove_dropped(scope);
        }

        // Return the output buffer of destination node
        &self.nodes.get_unchecked_mut(AudioNodeId(0)).outputs[0]
    }

    /// Process every node, in topological sorted order
    fn render_ordered<const TIMED: bool>(&mut self, scope: &AudioWorkletGlobalScope) {
        for &index in &self.ordered {
            if Self::render_node::<false, TIMED>(&self.nodes, &[], index, scope) {
                self.dropped.push(index);
            }
        }
    }

    /// Render every group in dependency order, then collect the nodes that ended
    ///
    /// Kept out of `render` so the path without groups stays as compact as it was.
    #[inline(never)]
    fn render_groups(&mut self, scope: &AudioWorkletGlobalScope) {
        match &self.workers {
            Some(workers) if (2..=MAX_GROUPS).contains(&self.plan.groups.len()) => {
                workers.render(&self.nodes, &self.plan, scope);
            }
            _ => {
                for &group in &self.plan.order {
                    // SAFETY: one thread renders the groups one after another, in dependency order
                    unsafe { Self::render_group(&self.nodes, &self.plan, group, scope) };
                }
            }
        }

        // Ended nodes leave only now, so the node collection stays the same while groups render
        for group in &mut self.plan.groups {
            self.dropped.append(group.dropped.get_mut());
        }
    }

    /// Deliver the mailboxes of one group, render its nodes and note the ones that ended
    ///
    /// # Safety
    ///
    /// The calling thread must be the only one working on this group, and every group it depends
    /// on must have finished this quantum.
    unsafe fn render_group(
        nodes: &NodeCollection,
        plan: &GroupPlan,
        group: usize,
        scope: &AudioWorkletGlobalScope,
    ) {
        let group = &plan.groups[group];
        for &mailbox in &group.incoming {
            // SAFETY: its producer finished, and only this group delivers it
            unsafe { plan.mailboxes[mailbox].get() }.deliver(nodes);
        }
        // SAFETY: only the thread working on this group touches its drop list
        let dropped = unsafe { group.dropped.get() };
        let mailboxes = &plan.mailboxes;
        if nodes.timing() {
            for &index in &group.ordered {
                if Self::render_node::<true, true>(nodes, mailboxes, index, scope) {
                    dropped.push(index);
                }
            }
        } else {
            for &index in &group.ordered {
                if Self::render_node::<true, false>(nodes, mailboxes, index, scope) {
                    dropped.push(index);
                }
            }
        }
    }

    /// Render one node and pass its outputs along its outgoing edges
    ///
    /// Returns true when the node reached the end of its life, the caller removes it. Without
    /// `GROUPED`, mailboxes and render groups are not looked at, which keeps the path without
    /// groups as it was. Without `TIMED` the clock is not read, nor the node's time touched.
    #[inline(always)]
    fn render_node<const GROUPED: bool, const TIMED: bool>(
        nodes: &NodeCollection,
        mailboxes: &[SyncCell<Mailbox>],
        index: AudioNodeId,
        scope: &AudioWorkletGlobalScope,
    ) -> bool {
        if nodes.is_asleep(index) {
            return false;
        }

        let start = TIMED.then(Instant::now);

        // acquire a mutable borrow of the current processing node
        let mut node = nodes.get_unchecked(index).borrow_mut();

        // let the current node process (catch any panics that may occur)
        let params = AudioParamValues::from(nodes);
        scope.node_id.set(index);
        let (success, tail_time) = {
            // We are abusing AssertUnwindSafe here, we cannot guarantee it upholds.
            // This may lead to logic bugs later on, but it is the best that we can do.
            // The alternative is to crash and reboot the render thread.
            let catch_me = AssertUnwindSafe(|| node.process(params, scope));

            match panic::catch_unwind(catch_me) {
                Ok(tail_time) => (true, tail_time),
                Err(e) => {
                    node.outgoing_edges.clear();
                    scope.report_error(e);
                    (false, false)
                }
            }
        };

        // iterate all outgoing edges, lookup these nodes and add to their input
        node.outgoing_edges
            .iter()
            // audio params are connected to the 'hidden' usize::MAX output, ignore them here
            .filter(|edge| edge.other_index != usize::MAX)
            .for_each(|edge| {
                let signal = &node.outputs[edge.self_index];

                // the other node renders in another group, it picks the signal up from there
                if GROUPED {
                    if let Some(mailbox) = mailboxes.get(edge.mailbox) {
                        // SAFETY: this node is the only producer of the mailbox, and it renders
                        // in the group of the calling thread
                        unsafe { mailbox.get() }.post(signal);
                        return;
                    }
                }

                let mut output_node = nodes.get_unchecked(edge.other_id).borrow_mut();
                nodes.wake(edge.other_id);
                output_node.has_inputs_connected = true;
                let channel_config = &output_node.channel_config.clone();

                if GROUPED && output_node.render_group != node.render_group {
                    // same merged group, other render group: copy into its pool
                    let signal = signal.copy_into(&output_node.alloc);
                    output_node.inputs[edge.other_index].add(&signal, channel_config);
                } else {
                    output_node.inputs[edge.other_index].add(signal, channel_config);
                }
            });

        if let Some(start) = start {
            node.time.add(start.elapsed());
        }

        let can_free = !success || node.can_free(tail_time);

        // Node is not dropped.
        if !can_free {
            // Reset input buffers as they will be summed up in the next render quantum.
            node.inputs
                .iter_mut()
                .for_each(AudioRenderQuantum::make_silent);

            // A node feeding another node's input has to pass its output on every quantum; a
            // hidden edge is read straight from its output
            if !node.has_inputs_connected
                && !node.control_handle_dropped
                && node.processor.is_settled()
                && node
                    .outgoing_edges
                    .iter()
                    .all(|edge| edge.other_index == usize::MAX)
            {
                let first = node
                    .outputs
                    .first()
                    .map_or(0., |output| output.channel_data(0)[0]);
                nodes.sleep(index, first);
            }

            // Reset input state
            node.has_inputs_connected = false;
        }

        can_free
    }

    /// Decommission the nodes that ended this quantum
    ///
    /// Removing nodes and their edges cannot change the order of the others, nor add a dependency
    /// between groups, so the order and the group plan are patched instead of rebuilt. A mailbox
    /// to or from a removed node is no longer written, and delivers nothing.
    fn remove_dropped(&mut self, scope: &AudioWorkletGlobalScope) {
        let dropped = &self.dropped;

        for &index in dropped {
            // Node is dropped, remove it from the node list
            let Node {
                reclaim_id,
                mut processor,
                inputs,
                outputs,
                alloc,
                ..
            } = self.nodes.remove(index).into_inner();
            alloc.remove_node();
            self.reclaim_id_channel.push(reclaim_id.unwrap());
            scope.node_id.set(index);
            processor.before_drop(scope);
            // Here, not on the garbage collector thread: a processor can hold buffers of this
            // thread's pools (a delay line, a lookahead), which only this thread may release
            drop(processor);

            // the buffers go back to their pool, the lists are kept for new nodes
            for mut quanta in [inputs, outputs] {
                quanta.clear();
                if quanta.capacity() > 0 && self.spare_quanta.len() < SPARE_QUANTA {
                    self.spare_quanta.push(quanta);
                }
            }
        }

        // Nodes are only dropped when they do not have incoming connections.
        // But they may have AudioParams feeding into them, these can de dropped too.
        self.nodes.values_mut().for_each(|node| {
            // Check if this node was connected to a dropped node. In that case, it is
            // either an AudioParam or the AudioListener that feeds into a PannerNode.
            // These should be disconnected
            node.get_mut()
                .outgoing_edges
                .retain(|e| !dropped.contains(&e.other_id));
        });

        let nodes = &self.nodes;
        self.ordered.retain(|&index| nodes.contains(index));
        self.repair.renumber(&self.ordered);
        for group in &mut self.plan.groups {
            group.ordered.retain(|&index| nodes.contains(index));
        }

        self.dropped.clear();
    }

    pub fn before_drop(&mut self, scope: &AudioWorkletGlobalScope) {
        self.nodes.iter_mut().for_each(|(id, node)| {
            scope.node_id.set(id);
            node.get_mut().processor.before_drop(scope);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::DESTINATION_NODE_ID;

    #[derive(Debug, Clone)]
    struct TestNode {
        tail_time: bool,
    }

    impl AudioProcessor for TestNode {
        fn process(
            &mut self,
            _inputs: &[AudioRenderQuantum],
            _outputs: &mut [AudioRenderQuantum],
            _params: AudioParamValues<'_>,
            _scope: &AudioWorkletGlobalScope,
        ) -> bool {
            self.tail_time
        }
    }

    fn config() -> ChannelConfigInner {
        ChannelConfigInner {
            count: 2,
            count_mode: crate::node::ChannelCountMode::Explicit,
            interpretation: crate::node::ChannelInterpretation::Speakers,
        }
    }

    fn add_node(graph: &mut Graph, id: u64, node: Box<dyn AudioProcessor>) {
        let id = AudioNodeId(id);
        let reclaim_id = llq::Node::new(id);
        graph.add_node(id, reclaim_id, node, 1, 1, config(), 0, 0);
    }

    fn add_edge(graph: &mut Graph, from: u64, to: u64) {
        graph.add_edge((AudioNodeId(from), 0), (AudioNodeId(to), 0));
    }

    fn add_audioparam(graph: &mut Graph, from: u64, to: u64) {
        graph.add_edge((AudioNodeId(from), 0), (AudioNodeId(to), usize::MAX));
    }

    // regression test for:
    // https://github.com/orottier/web-audio-api-rs/issues/389
    #[test]
    fn test_active() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        assert!(!graph.is_active());
        // graph is active only when AudioDestination is set up
        let node = Box::new(TestNode { tail_time: false });
        add_node(&mut graph, DESTINATION_NODE_ID.0, node.clone());
        assert!(graph.is_active());
    }

    /// Registering a node after connecting an edge (e.g. both in the same batch of control
    /// messages) must not hide that the ordering is stale: all nodes must still be rendered.
    #[test]
    fn test_add_node_after_add_edge_renders_all_nodes() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct CountNode(Arc<AtomicUsize>);

        impl AudioProcessor for CountNode {
            fn process(
                &mut self,
                _inputs: &[AudioRenderQuantum],
                _outputs: &mut [AudioRenderQuantum],
                _params: AudioParamValues<'_>,
                _scope: &AudioWorkletGlobalScope,
            ) -> bool {
                self.0.fetch_add(1, Ordering::SeqCst);
                false
            }
        }

        let mut graph = Graph::new(llq::Queue::new().split().0);
        let calls = Arc::new(AtomicUsize::new(0));
        let node = Box::new(TestNode { tail_time: false });

        add_node(&mut graph, 0, node.clone());
        add_node(&mut graph, 1, Box::new(CountNode(Arc::clone(&calls))));
        add_edge(&mut graph, 1, 0);
        add_node(&mut graph, 2, node);

        let scope = AudioWorkletGlobalScope {
            current_frame: 0,
            current_time: 0.,
            sample_rate: 48000.,
            node_id: std::cell::Cell::new(AudioNodeId(0)),
            event_sender: crossbeam_channel::unbounded().0,
        };
        graph.render(&scope);

        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_add_remove() {
        let mut graph = Graph::new(llq::Queue::new().split().0);

        let node = Box::new(TestNode { tail_time: false });
        add_node(&mut graph, 0, node.clone());
        add_node(&mut graph, 1, node.clone());
        add_node(&mut graph, 2, node.clone());
        add_node(&mut graph, 3, node);

        add_edge(&mut graph, 1, 0);
        add_edge(&mut graph, 2, 1);
        add_edge(&mut graph, 3, 0);

        graph.order_nodes();

        // sorting is not deterministic, but this should uphold:
        assert_eq!(graph.ordered.len(), 4); // all nodes present
        assert_eq!(graph.ordered[3], AudioNodeId(0)); // root node comes last

        let pos1 = graph
            .ordered
            .iter()
            .position(|&n| n == AudioNodeId(1))
            .unwrap();
        let pos2 = graph
            .ordered
            .iter()
            .position(|&n| n == AudioNodeId(2))
            .unwrap();
        assert!(pos2 < pos1); // node 1 depends on node 2

        // Detach node 1 (and thus node 2) from the root node
        graph.remove_edge((AudioNodeId(1), 0), (AudioNodeId(0), 0));
        graph.order_nodes();

        // sorting is not deterministic, but this should uphold:
        assert_eq!(graph.ordered.len(), 4); // all nodes present
        let pos1 = graph
            .ordered
            .iter()
            .position(|&n| n == AudioNodeId(1))
            .unwrap();
        let pos2 = graph
            .ordered
            .iter()
            .position(|&n| n == AudioNodeId(2))
            .unwrap();
        assert!(pos2 < pos1); // node 1 depends on node 2
    }

    #[test]
    fn remove_edge_preserves_acyclic_ordering() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        let node = Box::new(TestNode { tail_time: false });
        add_node(&mut graph, 0, node.clone());
        add_node(&mut graph, 1, node);
        add_edge(&mut graph, 1, 0);
        graph.order_nodes();

        let ordered = graph.ordered.clone();
        graph.remove_edge((AudioNodeId(1), 0), (AudioNodeId(0), 0));

        assert_eq!(graph.ordered, ordered);
    }

    #[test]
    fn remove_edge_invalidates_ordering_with_cycle() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        let node = Box::new(TestNode { tail_time: false });
        add_node(&mut graph, 0, node.clone());
        add_node(&mut graph, 1, node.clone());
        add_node(&mut graph, 2, node);
        add_edge(&mut graph, 1, 2);
        add_edge(&mut graph, 2, 1);
        graph.order_nodes();

        assert!(graph.in_cycle.contains(&AudioNodeId(1)));
        assert!(graph.in_cycle.contains(&AudioNodeId(2)));

        graph.remove_edge((AudioNodeId(2), 0), (AudioNodeId(1), 0));
        assert!(graph.ordered_dirty);

        graph.order_nodes();
        assert!(graph.ordered.contains(&AudioNodeId(1)));
        assert!(graph.ordered.contains(&AudioNodeId(2)));
    }

    #[test]
    fn test_cycle() {
        let mut graph = Graph::new(llq::Queue::new().split().0);

        let node = Box::new(TestNode { tail_time: false });
        add_node(&mut graph, 0, node.clone());
        add_node(&mut graph, 1, node.clone());
        add_node(&mut graph, 2, node.clone());
        add_node(&mut graph, 3, node.clone());
        add_node(&mut graph, 4, node);

        // link 4->2, 2->1, 1->0, 1->2, 3->0
        add_edge(&mut graph, 4, 2);
        add_edge(&mut graph, 2, 1);
        add_edge(&mut graph, 1, 0);
        add_edge(&mut graph, 1, 2);
        add_edge(&mut graph, 3, 0);

        graph.order_nodes();

        let pos0 = graph.ordered.iter().position(|&n| n == AudioNodeId(0));
        let pos1 = graph.ordered.iter().position(|&n| n == AudioNodeId(1));
        let pos2 = graph.ordered.iter().position(|&n| n == AudioNodeId(2));
        let pos3 = graph.ordered.iter().position(|&n| n == AudioNodeId(3));
        let pos4 = graph.ordered.iter().position(|&n| n == AudioNodeId(4));

        // cycle 1<>2 should be removed
        assert_eq!(pos1, None);
        assert_eq!(pos2, None);
        // detached leg from cycle will still be rendered
        assert!(pos4.is_some());
        // a-cyclic part should be present
        assert!(pos3.unwrap() < pos0.unwrap());
    }

    #[test]
    fn test_lifecycle_and_reclaim() {
        let (node_id_producer, mut node_id_consumer) = llq::Queue::new().split();
        let mut graph = Graph::new(node_id_producer);

        let node = Box::new(TestNode { tail_time: false });

        // Destination Node is always node id 0, and should never drop
        add_node(&mut graph, 0, node.clone());

        // AudioListener Node is always node id 1, and should never drop
        add_node(&mut graph, 1, node.clone());

        // Add a regular node at id 3, it has tail time false so after rendering it should be
        // dropped and the AudioNodeId(3) should be reclaimed
        add_node(&mut graph, 2, node.clone());
        // Mark the node as 'detached from the control thread', so it is allowed to drop
        graph
            .nodes
            .get_unchecked_mut(AudioNodeId(2))
            .control_handle_dropped = true;

        // Connect the regular node to the AudioDestinationNode
        add_edge(&mut graph, 2, 0);

        // Render a single quantum
        let scope = AudioWorkletGlobalScope {
            current_frame: 0,
            current_time: 0.,
            sample_rate: 48000.,
            node_id: std::cell::Cell::new(AudioNodeId(0)),
            event_sender: crossbeam_channel::unbounded().0,
        };
        graph.render(&scope);

        // The dropped node should be our regular node, not the AudioListener
        let reclaimed = node_id_consumer
            .pop()
            .expect("should have decommisioned node");
        assert_eq!(reclaimed.0, 2);

        // No other dropped nodes
        assert!(node_id_consumer.pop().is_none());
    }

    #[test]
    fn test_audio_param_lifecycle() {
        let (node_id_producer, mut node_id_consumer) = llq::Queue::new().split();
        let mut graph = Graph::new(node_id_producer);

        let node = Box::new(TestNode { tail_time: false });

        // Destination Node is always node id 0, and should never drop
        add_node(&mut graph, 0, node.clone());

        // AudioListener Node is always node id 1, and should never drop
        add_node(&mut graph, 1, node.clone());

        // Add a regular node at id 3, it has tail time false so after rendering it should be
        // dropped and the AudioNodeId(3) should be reclaimed
        add_node(&mut graph, 2, node.clone());
        // Mark the node as 'detached from the control thread', so it is allowed to drop
        graph
            .nodes
            .get_unchecked_mut(AudioNodeId(2))
            .control_handle_dropped = true;

        // Connect the regular node to the AudioDestinationNode
        add_edge(&mut graph, 2, 0);

        // Add an AudioParam at id 4, it should be dropped alongside the regular node
        let param = Box::new(TestNode { tail_time: true }); // audio params have tail time true
        add_node(&mut graph, 3, param);
        // Mark the node as 'detached from the control thread', so it is allowed to drop
        graph
            .nodes
            .get_unchecked_mut(AudioNodeId(3))
            .control_handle_dropped = true;

        // Connect the audioparam to the regular node
        add_audioparam(&mut graph, 3, 2);

        // Render a single quantum
        let scope = AudioWorkletGlobalScope {
            current_frame: 0,
            current_time: 0.,
            sample_rate: 48000.,
            node_id: std::cell::Cell::new(AudioNodeId(0)),
            event_sender: crossbeam_channel::unbounded().0,
        };

        // render twice
        graph.render(&scope); // node is dropped
        graph.render(&scope); // param is dropped

        // First the regular node should be dropped, then the audioparam
        assert_eq!(node_id_consumer.pop().unwrap().0, 2);
        assert_eq!(node_id_consumer.pop().unwrap().0, 3);

        // No other dropped nodes
        assert!(node_id_consumer.pop().is_none());
    }

    #[test]
    fn test_audio_param_with_signal_lifecycle() {
        let (node_id_producer, mut node_id_consumer) = llq::Queue::new().split();
        let mut graph = Graph::new(node_id_producer);

        let node = Box::new(TestNode { tail_time: false });

        // Destination Node is always node id 0, and should never drop
        add_node(&mut graph, 0, node.clone());

        // AudioListener Node is always node id 1, and should never drop
        add_node(&mut graph, 1, node.clone());

        // Add a regular node at id 3, it has tail time false so after rendering it should be
        // dropped and the AudioNodeId(3) should be reclaimed
        add_node(&mut graph, 2, node.clone());
        // Mark the node as 'detached from the control thread', so it is allowed to drop
        graph
            .nodes
            .get_unchecked_mut(AudioNodeId(2))
            .control_handle_dropped = true;

        // Connect the regular node to the AudioDestinationNode
        add_edge(&mut graph, 2, 0);

        // Add an AudioParam at id 4, it should be dropped alongside the regular node
        let param = Box::new(TestNode { tail_time: true }); // audio params have tail time true
        add_node(&mut graph, 3, param);
        // Mark the node as 'detached from the control thread', so it is allowed to drop
        graph
            .nodes
            .get_unchecked_mut(AudioNodeId(3))
            .control_handle_dropped = true;

        // Connect the audioparam to the regular node
        add_audioparam(&mut graph, 3, 2);

        // Add a source node to feed into the AudioParam
        let signal = Box::new(TestNode { tail_time: true });
        add_node(&mut graph, 4, signal);
        add_edge(&mut graph, 4, 3);
        // Mark the node as 'detached from the control thread', so it is allowed to drop
        graph
            .nodes
            .get_unchecked_mut(AudioNodeId(4))
            .control_handle_dropped = true;

        // Render a single quantum
        let scope = AudioWorkletGlobalScope {
            current_frame: 0,
            current_time: 0.,
            sample_rate: 48000.,
            node_id: std::cell::Cell::new(AudioNodeId(0)),
            event_sender: crossbeam_channel::unbounded().0,
        };

        // render twice
        graph.render(&scope); // node is dropped
        graph.render(&scope); // param is dropped

        // First the regular node should be dropped, then the audioparam
        assert_eq!(node_id_consumer.pop().unwrap().0, 2);
        assert_eq!(node_id_consumer.pop().unwrap().0, 3);

        // No other dropped nodes
        assert!(node_id_consumer.pop().is_none());

        // Render again
        graph.render(&scope); // param signal source is dropped
        assert_eq!(node_id_consumer.pop().unwrap().0, 4);
    }

    #[test]
    fn test_release_orphaned_source_nodes() {
        let (node_id_producer, mut node_id_consumer) = llq::Queue::new().split();
        let mut graph = Graph::new(node_id_producer);

        let node = Box::new(TestNode { tail_time: true });

        // Destination Node is always node id 0, and should never drop
        add_node(&mut graph, 0, node.clone());

        // AudioListener Node is always node id 1, and should never drop
        add_node(&mut graph, 1, node.clone());

        // Add a regular node at id 3, it has tail time true but since we drop the control handle
        // and there aren't any inputs and outputs, it will still be dropped and the AudioNodeId(3)
        // should be reclaimed
        add_node(&mut graph, 2, node);

        // Mark the node as 'detached from the control thread', so it is allowed to drop
        graph
            .nodes
            .get_unchecked_mut(AudioNodeId(2))
            .control_handle_dropped = true;

        // Render a single quantum
        let scope = AudioWorkletGlobalScope {
            current_frame: 0,
            current_time: 0.,
            sample_rate: 48000.,
            node_id: std::cell::Cell::new(AudioNodeId(0)),
            event_sender: crossbeam_channel::unbounded().0,
        };
        graph.render(&scope);

        // The dropped node should be our orphaned node
        let reclaimed = node_id_consumer
            .pop()
            .expect("should have decommisioned node");
        assert_eq!(reclaimed.0, 2);

        // No other dropped nodes
        assert!(node_id_consumer.pop().is_none());
    }

    fn add_grouped_node(graph: &mut Graph, id: u64, group: u32) {
        let id = AudioNodeId(id);
        let node = Box::new(TestNode { tail_time: true });
        graph.add_node(id, llq::Node::new(id), node, 1, 1, config(), group, 0);
    }

    /// Render group id each node renders in, after merging
    fn group_of(graph: &Graph, id: u64) -> u32 {
        let group = graph
            .plan
            .groups
            .iter()
            .find(|group| group.ordered.contains(&AudioNodeId(id)));
        group.unwrap().id
    }

    /// Logs the id of every node it renders for
    #[derive(Debug)]
    struct LogNode(std::sync::Arc<std::sync::Mutex<Vec<u64>>>);

    impl AudioProcessor for LogNode {
        fn process(
            &mut self,
            _inputs: &[AudioRenderQuantum],
            _outputs: &mut [AudioRenderQuantum],
            _params: AudioParamValues<'_>,
            scope: &AudioWorkletGlobalScope,
        ) -> bool {
            self.0.lock().unwrap().push(scope.node_id.get().0);
            true
        }
    }

    #[test]
    fn groups_render_one_after_another() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        let log = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
        for (id, group) in [(0, 0), (1, 1), (2, 1), (3, 2), (4, 2)] {
            let node = Box::new(LogNode(std::sync::Arc::clone(&log)));
            let id = AudioNodeId(id);
            graph.add_node(id, llq::Node::new(id), node, 1, 1, config(), group, 0);
        }
        add_edge(&mut graph, 1, 2);
        add_edge(&mut graph, 2, 0);
        add_edge(&mut graph, 3, 4);
        add_edge(&mut graph, 4, 0);

        let scope = AudioWorkletGlobalScope {
            current_frame: 0,
            current_time: 0.,
            sample_rate: 48000.,
            node_id: std::cell::Cell::new(AudioNodeId(0)),
            event_sender: crossbeam_channel::unbounded().0,
        };
        graph.render(&scope);

        // independent groups in id order, the destination's group last
        assert_eq!(*log.lock().unwrap(), [1, 2, 3, 4, 0]);
    }

    #[test]
    fn group_plan_is_empty_without_groups() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        add_grouped_node(&mut graph, 0, 0);
        add_grouped_node(&mut graph, 1, 0);
        add_edge(&mut graph, 1, 0);
        graph.order_nodes();

        assert!(graph.plan.groups.is_empty());
    }

    #[test]
    fn group_plan_keeps_independent_groups() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        add_grouped_node(&mut graph, 0, 0);
        add_grouped_node(&mut graph, 1, 1);
        add_grouped_node(&mut graph, 2, 1);
        add_grouped_node(&mut graph, 3, 2);
        add_edge(&mut graph, 1, 2);
        add_edge(&mut graph, 2, 0);
        add_edge(&mut graph, 3, 0);
        graph.order_nodes();

        assert_eq!(graph.plan.groups.len(), 3);
        assert_eq!(group_of(&graph, 0), 0);
        assert_eq!(group_of(&graph, 1), 1);
        assert_eq!(group_of(&graph, 2), 1);
        assert_eq!(group_of(&graph, 3), 2);
        // groups 1 and 2 are roots, group 0 waits for both
        let destination = &graph.plan.groups[0];
        assert_eq!(destination.dependencies, 2);
        assert_eq!(graph.plan.order.last(), Some(&0));
    }

    #[test]
    fn group_plan_merges_two_way_dependency() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        add_grouped_node(&mut graph, 0, 0);
        add_grouped_node(&mut graph, 1, 1);
        add_grouped_node(&mut graph, 2, 2);
        add_grouped_node(&mut graph, 3, 1);
        add_grouped_node(&mut graph, 4, 3);
        // 1 -> 2 -> 3 goes from group 1 through group 2 back into group 1
        add_edge(&mut graph, 1, 2);
        add_edge(&mut graph, 2, 3);
        add_edge(&mut graph, 3, 0);
        add_edge(&mut graph, 4, 0);
        graph.order_nodes();

        assert_eq!(graph.plan.groups.len(), 3);
        assert_eq!(group_of(&graph, 1), 1);
        assert_eq!(group_of(&graph, 2), 1);
        assert_eq!(group_of(&graph, 3), 1);
        assert_eq!(group_of(&graph, 4), 3);
    }

    #[test]
    fn group_plan_merges_three_group_cycle() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        add_grouped_node(&mut graph, 0, 0);
        add_grouped_node(&mut graph, 1, 3);
        add_grouped_node(&mut graph, 2, 1);
        add_grouped_node(&mut graph, 3, 2);
        add_grouped_node(&mut graph, 4, 3);
        add_grouped_node(&mut graph, 5, 4);
        // group 3 -> 1 -> 2 -> 3
        add_edge(&mut graph, 1, 2);
        add_edge(&mut graph, 2, 3);
        add_edge(&mut graph, 3, 4);
        add_edge(&mut graph, 4, 0);
        add_edge(&mut graph, 5, 0);
        graph.order_nodes();

        assert_eq!(graph.plan.groups.len(), 3);
        for id in 1..=4 {
            assert_eq!(group_of(&graph, id), 1);
        }
        assert_eq!(group_of(&graph, 5), 4);
    }

    /// Writes 1.0 on its output
    #[derive(Debug)]
    struct OneNode;

    impl AudioProcessor for OneNode {
        fn process(
            &mut self,
            _inputs: &[AudioRenderQuantum],
            outputs: &mut [AudioRenderQuantum],
            _params: AudioParamValues<'_>,
            _scope: &AudioWorkletGlobalScope,
        ) -> bool {
            outputs[0].channel_data_mut(0).fill(1.);
            true
        }
    }

    /// Passes its input buffer through, sharing it
    #[derive(Debug)]
    struct PassNode;

    impl AudioProcessor for PassNode {
        fn process(
            &mut self,
            inputs: &[AudioRenderQuantum],
            outputs: &mut [AudioRenderQuantum],
            _params: AudioParamValues<'_>,
            _scope: &AudioWorkletGlobalScope,
        ) -> bool {
            outputs[0] = inputs[0].clone();
            true
        }
    }

    fn test_scope() -> AudioWorkletGlobalScope {
        AudioWorkletGlobalScope {
            current_frame: 0,
            current_time: 0.,
            sample_rate: 48000.,
            node_id: std::cell::Cell::new(AudioNodeId(0)),
            event_sender: crossbeam_channel::unbounded().0,
        }
    }

    #[test]
    fn a_removed_node_leaves_its_lists_for_the_next() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        add_node(&mut graph, 0, Box::new(TestNode { tail_time: false }));
        add_node(&mut graph, 2, Box::new(TestNode { tail_time: false }));
        add_edge(&mut graph, 2, 0);
        graph
            .nodes
            .get_unchecked_mut(AudioNodeId(2))
            .control_handle_dropped = true;

        graph.render(&test_scope());
        assert!(!graph.nodes.contains(AudioNodeId(2)));
        assert_eq!(graph.spare_quanta.len(), 2);

        add_node(&mut graph, 3, Box::new(TestNode { tail_time: false }));
        assert_eq!(graph.spare_quanta.len(), 0);
        assert_eq!(
            graph.nodes.get_unchecked_mut(AudioNodeId(3)).inputs.len(),
            1
        );
    }

    #[test]
    fn a_dropped_node_leaves_the_group_plan_in_place() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        let nodes: [(u64, u32, Box<dyn AudioProcessor>); 4] = [
            (0, 0, Box::new(PassNode)),
            (1, 1, Box::new(PassNode)),
            (2, 1, Box::new(TestNode { tail_time: false })),
            (3, 2, Box::new(OneNode)),
        ];
        for (id, group, node) in nodes {
            let id = AudioNodeId(id);
            graph.add_node(id, llq::Node::new(id), node, 1, 1, config(), group, 0);
        }
        add_edge(&mut graph, 2, 1);
        add_edge(&mut graph, 1, 0);
        add_edge(&mut graph, 3, 0);
        // node 2 may drop once it rendered
        graph
            .nodes
            .get_unchecked_mut(AudioNodeId(2))
            .control_handle_dropped = true;

        let scope = test_scope();
        graph.render(&scope);

        assert!(!graph.nodes.contains(AudioNodeId(2)));
        // the order and the plan are patched, not cleared for a rebuild
        assert_eq!(graph.ordered.len(), 3);
        assert!(!graph.ordered.contains(&AudioNodeId(2)));
        assert_eq!(graph.plan.groups.len(), 3);
        assert!(graph
            .plan
            .groups
            .iter()
            .all(|group| !group.ordered.contains(&AudioNodeId(2))));

        // and the rest keeps rendering: group 2's signal still reaches the destination
        let output = graph.render(&scope);
        assert_eq!(output.channel_data(0)[0], 1.);
    }

    #[test]
    fn buffers_stay_in_the_pool_of_their_group() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        let nodes: [(u64, u32, Box<dyn AudioProcessor>); 4] = [
            (0, 0, Box::new(PassNode)),
            (1, 1, Box::new(OneNode)),
            (2, 2, Box::new(PassNode)),
            (3, 1, Box::new(PassNode)),
        ];
        for (id, group, node) in nodes {
            let id = AudioNodeId(id);
            graph.add_node(id, llq::Node::new(id), node, 1, 1, config(), group, 0);
        }
        // groups 1 and 2 merge (1 -> 2 -> 1), and feed group 0 through a mailbox
        add_edge(&mut graph, 1, 2);
        add_edge(&mut graph, 2, 3);
        add_edge(&mut graph, 3, 0);

        let scope = test_scope();
        graph.render(&scope);
        graph.render(&scope);

        assert_eq!(graph.plan.groups.len(), 2);
        for id in 0..4 {
            let node = graph.nodes.get_unchecked(AudioNodeId(id)).borrow();
            let pool = &node.alloc;
            assert!(node.inputs.iter().all(|q| q.uses_pool(pool)), "node {id}");
            assert!(node.outputs.iter().all(|q| q.uses_pool(pool)), "node {id}");
            assert_eq!(node.outputs[0].channel_data(0)[0], 1., "node {id}");
        }
    }

    /// Renders once, logging its id, then logs 100 + its id when dropped
    #[derive(Debug)]
    struct EndingNode(std::sync::Arc<std::sync::Mutex<Vec<u64>>>);

    impl AudioProcessor for EndingNode {
        fn process(
            &mut self,
            _inputs: &[AudioRenderQuantum],
            _outputs: &mut [AudioRenderQuantum],
            _params: AudioParamValues<'_>,
            scope: &AudioWorkletGlobalScope,
        ) -> bool {
            self.0.lock().unwrap().push(scope.node_id.get().0);
            false
        }

        fn before_drop(&mut self, scope: &AudioWorkletGlobalScope) {
            self.0.lock().unwrap().push(100 + scope.node_id.get().0);
        }
    }

    #[test]
    fn grouped_removal_waits_for_the_quantum_to_finish() {
        let (node_id_producer, mut node_id_consumer) = llq::Queue::new().split();
        let mut graph = Graph::new(node_id_producer);
        let log = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
        let nodes: [(u64, u32, Box<dyn AudioProcessor>); 3] = [
            (0, 0, Box::new(LogNode(std::sync::Arc::clone(&log)))),
            (1, 1, Box::new(EndingNode(std::sync::Arc::clone(&log)))),
            (2, 2, Box::new(LogNode(std::sync::Arc::clone(&log)))),
        ];
        for (id, group, node) in nodes {
            let id = AudioNodeId(id);
            graph.add_node(id, llq::Node::new(id), node, 1, 1, config(), group, 0);
        }
        add_edge(&mut graph, 1, 0);
        add_edge(&mut graph, 2, 0);
        graph.mark_control_handle_dropped(AudioNodeId(1));

        let scope = test_scope();
        graph.render(&scope);
        assert_eq!(*log.lock().unwrap(), [1, 2, 0, 101]);
        assert_eq!(node_id_consumer.pop().map(|id| id.0), Some(1));

        log.lock().unwrap().clear();
        graph.render(&scope);
        assert_eq!(*log.lock().unwrap(), [2, 0]);
    }

    #[test]
    fn group_plan_keeps_merged_render_groups_apart_in_buffers() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        add_grouped_node(&mut graph, 0, 0);
        add_grouped_node(&mut graph, 1, 0);
        add_grouped_node(&mut graph, 2, 5);
        add_audioparam(&mut graph, 1, 2);
        add_edge(&mut graph, 2, 0);
        graph.order_nodes();

        // one merged group, still planned so edges between render groups copy
        assert_eq!(graph.plan.groups.len(), 1);
        assert_eq!(group_of(&graph, 2), 0);
    }

    #[test]
    fn group_plan_merges_groups_joined_by_param_edges() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        add_grouped_node(&mut graph, 0, 0);
        // the AudioListener (group 0) feeds a PannerNode (group 5) like a param
        add_grouped_node(&mut graph, 1, 0);
        add_grouped_node(&mut graph, 2, 5);
        add_grouped_node(&mut graph, 3, 6);
        add_audioparam(&mut graph, 1, 0);
        add_audioparam(&mut graph, 1, 2);
        add_edge(&mut graph, 2, 0);
        add_edge(&mut graph, 3, 0);
        graph.order_nodes();

        assert_eq!(graph.plan.groups.len(), 2);
        assert_eq!(group_of(&graph, 2), 0);
        assert_eq!(group_of(&graph, 3), 6);
    }

    #[test]
    fn group_plan_orders_stay_topological() {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        // two tracks of three nodes, each fed by a shared source in its own group
        add_grouped_node(&mut graph, 0, 0);
        add_grouped_node(&mut graph, 1, 9);
        for (track, first) in [(1, 2), (2, 5)] {
            for id in first..first + 3 {
                add_grouped_node(&mut graph, id, track);
            }
            add_edge(&mut graph, 1, first);
            add_edge(&mut graph, first, first + 1);
            add_edge(&mut graph, first + 1, first + 2);
            add_edge(&mut graph, first + 2, 0);
        }
        graph.order_nodes();

        let plan = &graph.plan;
        assert_eq!(plan.groups.len(), 4);
        for group in &plan.groups {
            let positions: Vec<_> = group
                .ordered
                .iter()
                .map(|id| graph.ordered.iter().position(|o| o == id).unwrap())
                .collect();
            assert!(positions.windows(2).all(|w| w[0] < w[1]));
        }

        // the shared source renders first, the destination last
        let position = |id| plan.order.iter().position(|&g| plan.groups[g].id == id);
        assert_eq!(position(9), Some(0));
        assert_eq!(position(0), Some(3));
        let shared = &plan.groups[plan.order[0]];
        assert_eq!(shared.dependencies, 0);
        assert_eq!(shared.dependents.len(), 2);
    }

    /// Settles once a quantum renders with a silent input, as an `AudioParam` does
    struct SettleNode {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        settled: bool,
    }

    impl AudioProcessor for SettleNode {
        fn process(
            &mut self,
            inputs: &[AudioRenderQuantum],
            _outputs: &mut [AudioRenderQuantum],
            _params: AudioParamValues<'_>,
            _scope: &AudioWorkletGlobalScope,
        ) -> bool {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.settled = inputs[0].is_silent();
            true
        }

        fn onmessage(&mut self, _msg: &mut dyn Any) {
            self.settled = false;
        }

        fn is_settled(&self) -> bool {
            self.settled
        }
    }

    /// A graph of a destination (0), the node that owns the param (1), and the param (2) in
    /// render group `param_group`; returns how many times the param rendered
    fn settle_graph(param_group: u32) -> (Graph, impl Fn() -> usize) {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut graph = Graph::new(llq::Queue::new().split().0);
        let nodes: [(u64, u32, Box<dyn AudioProcessor>); 3] = [
            (0, 0, Box::new(TestNode { tail_time: false })),
            (1, param_group, Box::new(TestNode { tail_time: true })),
            (
                2,
                param_group,
                Box::new(SettleNode {
                    calls: std::sync::Arc::clone(&calls),
                    settled: false,
                }),
            ),
        ];
        for (id, group, node) in nodes {
            let id = AudioNodeId(id);
            graph.add_node(id, llq::Node::new(id), node, 1, 1, config(), group, 0);
        }
        add_edge(&mut graph, 1, 0);
        add_audioparam(&mut graph, 2, 1);
        let count = move || calls.load(std::sync::atomic::Ordering::SeqCst);
        (graph, count)
    }

    #[test]
    fn a_settled_param_sleeps_until_a_message() {
        let (mut graph, calls) = settle_graph(0);
        let scope = test_scope();
        for _ in 0..3 {
            graph.render(&scope);
        }
        assert_eq!(calls(), 1);

        graph.route_message(AudioNodeId(2), &mut ());
        graph.render(&scope);
        graph.render(&scope);
        assert_eq!(calls(), 2);
    }

    #[test]
    fn an_input_wakes_a_settled_param_every_quantum() {
        let (mut graph, calls) = settle_graph(0);
        let scope = test_scope();
        graph.render(&scope);
        graph.render(&scope);
        assert_eq!(calls(), 1);

        add_node(&mut graph, 3, Box::new(OneNode));
        add_edge(&mut graph, 3, 2);
        for _ in 0..3 {
            graph.render(&scope);
        }
        assert_eq!(calls(), 4);
    }

    #[test]
    fn a_mailbox_wakes_a_settled_param_of_another_group() {
        let (mut graph, calls) = settle_graph(1);
        let scope = test_scope();
        graph.render(&scope);
        graph.render(&scope);
        assert_eq!(calls(), 1);

        let id = AudioNodeId(3);
        graph.add_node(
            id,
            llq::Node::new(id),
            Box::new(OneNode),
            1,
            1,
            config(),
            2,
            0,
        );
        add_edge(&mut graph, 3, 2);
        graph.render(&scope);
        graph.render(&scope);
        assert_eq!(calls(), 3);
        assert_eq!(graph.plan.groups.len(), 3);
    }

    #[test]
    fn a_param_whose_handle_dropped_wakes_to_be_freed() {
        let (mut graph, calls) = settle_graph(0);
        let scope = test_scope();
        graph.render(&scope);
        graph.render(&scope);
        assert_eq!(calls(), 1);

        graph.mark_control_handle_dropped(AudioNodeId(2));
        graph.render(&scope);
        graph.render(&scope);
        // awake, though its owner keeps it
        assert_eq!(calls(), 3);

        graph.mark_control_handle_dropped(AudioNodeId(1));
        graph.nodes.get_unchecked_mut(AudioNodeId(1)).processor =
            Box::new(TestNode { tail_time: false });
        graph.render(&scope);
        graph.render(&scope);
        assert!(!graph.nodes.contains(AudioNodeId(1)));
        assert!(!graph.nodes.contains(AudioNodeId(2)));
    }

    #[test]
    fn a_settled_node_feeding_an_input_keeps_rendering() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut graph = Graph::new(llq::Queue::new().split().0);
        add_node(&mut graph, 0, Box::new(TestNode { tail_time: false }));
        let node = SettleNode {
            calls: std::sync::Arc::clone(&calls),
            settled: false,
        };
        add_node(&mut graph, 1, Box::new(node));
        add_edge(&mut graph, 1, 0);

        let scope = test_scope();
        for _ in 0..3 {
            graph.render(&scope);
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    #[test]
    fn a_reused_id_starts_awake() {
        let (mut graph, calls) = settle_graph(0);
        let scope = test_scope();
        graph.render(&scope);
        graph.render(&scope);
        assert!(graph.nodes.is_asleep(AudioNodeId(2)));

        graph.nodes.remove(AudioNodeId(2));
        add_node(&mut graph, 2, Box::new(TestNode { tail_time: true }));
        assert!(!graph.nodes.is_asleep(AudioNodeId(2)));
        assert_eq!(calls(), 1);
    }

    fn add_node_in(graph: &mut Graph, id: u64, render_group: u32) {
        let id = AudioNodeId(id);
        let node = Box::new(TestNode { tail_time: true });
        graph.add_node(
            id,
            llq::Node::new(id),
            node,
            1,
            1,
            config(),
            render_group,
            0,
        );
    }

    /// Every node in the order once, every edge along it, and the plan what a rebuild from
    /// that order would make: what a full sort and plan give, up to which order
    fn assert_order_and_plan(graph: &Graph) {
        assert!(!graph.ordered_dirty);
        for (index, &id) in graph.ordered.iter().enumerate() {
            assert_eq!(graph.repair.position(id), Some(index), "position of {id:?}");
        }
        if graph.in_cycle.is_empty() {
            let mut nodes: Vec<_> = graph.nodes.keys().map(|id| id.0).collect();
            let mut ordered: Vec<_> = graph.ordered.iter().map(|id| id.0).collect();
            nodes.sort_unstable();
            ordered.sort_unstable();
            assert_eq!(nodes, ordered, "every node once");
            for id in graph.nodes.keys() {
                for edge in &graph.nodes.get_unchecked(id).borrow().outgoing_edges {
                    assert!(
                        graph.repair.position(id) < graph.repair.position(edge.other_id),
                        "{id:?} -> {:?} against the order",
                        edge.other_id
                    );
                }
            }
        }
        graph.assert_plan_matches_order();
    }

    /// Nodes and edges added and edges removed at random, over three render groups: the
    /// order and plan repaired after each change match what a full sort would give
    #[test]
    fn a_repaired_order_and_plan_match_a_full_sort() {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        let (mut repaired, mut sorted) = (0, 0);
        for seed in 0..40 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut graph = Graph::new(llq::Queue::new().split().0);
            add_node_in(&mut graph, 0, 0);
            add_node_in(&mut graph, 1, 1);
            add_node_in(&mut graph, 2, 2);
            add_edge(&mut graph, 1, 0);
            add_edge(&mut graph, 2, 0);
            graph.order_nodes();
            // Edges follow a random rank, so the graph stays acyclic while many run against
            // the order nodes were added in
            let mut rank = vec![rng.random_range(0..1000_u32), 1000, 1000];
            rank[0] = 2000;
            for _ in 0..400 {
                let count = rank.len() as u64;
                match rng.random_range(0..10) {
                    0..=2 => {
                        add_node_in(&mut graph, count, rng.random_range(0..3));
                        rank.push(rng.random_range(0..1000));
                    }
                    3..=7 => {
                        let a = rng.random_range(0..count);
                        let b = rng.random_range(0..count);
                        let cyclic = rng.random_range(0..20) == 0;
                        let (from, to) = if cyclic || rank[a as usize] < rank[b as usize] {
                            (a, b)
                        } else {
                            (b, a)
                        };
                        if from == to {
                            continue;
                        }
                        if rng.random_range(0..6) == 0 {
                            add_audioparam(&mut graph, from, to);
                        } else {
                            add_edge(&mut graph, from, to);
                        }
                    }
                    _ => {
                        let id = AudioNodeId(rng.random_range(0..count));
                        let edge = graph
                            .nodes
                            .get_unchecked(id)
                            .borrow()
                            .outgoing_edges
                            .first()
                            .map(|edge| (edge.self_index, edge.other_id, edge.other_index));
                        if let Some((output, to, input)) = edge {
                            graph.remove_edge((id, output), (to, input));
                        }
                    }
                }
                if graph.ordered_dirty {
                    sorted += 1;
                    graph.order_nodes();
                } else {
                    repaired += 1;
                }
                assert_order_and_plan(&graph);
            }
        }
        // Most changes repair rather than re-sort; a cycle re-sorts every change until it goes
        assert!(
            repaired > 2 * sorted,
            "{repaired} repaired, {sorted} sorted"
        );
    }

    /// A recipe's graph: tracks of 8 voices, each an oscillator, a VCA, a level and a filter
    /// with their params, into a track bus, a master and the destination, the tracks split
    /// over render groups 1 and 2. Returns each voice's oscillator gain, what a stopped
    /// oscillator's new node connects to.
    fn recipe_graph(graph: &mut Graph, tracks: u64) -> Vec<(u64, u32)> {
        let mut next = 0;
        let mut node = |graph: &mut Graph, group: u32| {
            add_node_in(graph, next, group);
            next += 1;
            next - 1
        };
        node(graph, 0); // destination
        let master = node(graph, 0);
        add_edge(graph, master, 0);
        let mut gains = vec![];
        for track in 0..tracks {
            let group = 1 + (track % 2) as u32;
            let bus = node(graph, group);
            for _ in 0..8 {
                let chain: Vec<u64> = (0..5).map(|_| node(graph, group)).collect();
                for pair in chain.windows(2) {
                    add_edge(graph, pair[0], pair[1]);
                }
                add_edge(graph, chain[4], bus);
                gains.push((chain[1], group));
                for owner in [0, 0, 1, 2, 3, 4, 4, 4] {
                    let param = node(graph, group);
                    add_audioparam(graph, param, chain[owner]);
                }
            }
            add_edge(graph, bus, master);
        }
        gains
    }

    #[test]
    #[ignore = "a benchmark: cargo test --release --lib graph_stop_bench -- --ignored --nocapture"]
    fn graph_stop_bench() {
        use std::time::Instant;

        // A stop rebuilds each stopped oscillator: a node and its two params, connected to
        // the gain the old one fed, three oscillators to a period over twenty periods
        for repair in [false, true] {
            let mut graph = Graph::new(llq::Queue::new().split().0);
            let gains = recipe_graph(&mut graph, 15);
            graph.order_nodes();
            let mut next = graph.nodes.keys().map(|id| id.0).max().unwrap() + 1;
            let mut periods = vec![];
            for period in gains.chunks(3).take(20) {
                let start = Instant::now();
                for &(gain, group) in period {
                    let osc = next;
                    add_node_in(&mut graph, osc, group);
                    for param in [osc + 1, osc + 2] {
                        add_node_in(&mut graph, param, group);
                        add_audioparam(&mut graph, param, osc);
                    }
                    add_edge(&mut graph, osc, gain);
                    next += 3;
                }
                if !repair {
                    graph.ordered_dirty = true;
                }
                if graph.ordered_dirty {
                    graph.order_nodes();
                }
                periods.push(start.elapsed().as_secs_f64() * 1e6);
            }
            periods.sort_by(f64::total_cmp);
            println!(
                "{} nodes, {}: per period median {:.1} us, max {:.1} us",
                graph.nodes.keys().count(),
                if repair { "repaired" } else { "full sort" },
                periods[periods.len() / 2],
                periods[periods.len() - 1],
            );
        }
    }

    /// A destination and a source of render tag 7 feeding it
    fn timed_graph() -> Graph {
        let mut graph = Graph::new(llq::Queue::new().split().0);
        add_node(&mut graph, 0, Box::new(TestNode { tail_time: true }));
        let source = AudioNodeId(2);
        let node = Box::new(TestNode { tail_time: true });
        graph.add_node(source, llq::Node::new(source), node, 1, 1, config(), 0, 7);
        add_edge(&mut graph, 2, 0);
        graph
    }

    #[test]
    fn nodes_are_timed_only_while_timing_is_on() {
        let mut graph = timed_graph();
        let mut times = Vec::with_capacity(8);

        graph.render(&test_scope());
        assert_eq!(graph.read_render_times(&mut times), 0);
        assert!(times.is_empty());

        graph.set_render_timing(true);
        graph.render(&test_scope());
        graph.render(&test_scope());
        assert_eq!(graph.read_render_times(&mut times), 0);
        let source = times.iter().find(|time| time.id == 2).unwrap();
        assert_eq!(source.render_tag, 7);
        assert_eq!(source.quanta, 2);
        assert!(source.worst <= source.total);

        // a read counts anew
        times.clear();
        graph.read_render_times(&mut times);
        assert!(times.is_empty());

        graph.set_render_timing(false);
        graph.render(&test_scope());
        graph.read_render_times(&mut times);
        assert!(times.is_empty());
    }

    #[test]
    fn reading_render_times_allocates_nothing_and_counts_the_nodes_without_room() {
        let mut graph = timed_graph();
        graph.set_render_timing(true);
        graph.render(&test_scope());
        graph.render(&test_scope());

        let mut times = Vec::with_capacity(1);
        let missed = alloc_counter::deny_alloc(|| graph.read_render_times(&mut times));

        assert_eq!(times.len(), 1);
        assert_eq!(missed, 1);
    }
}
