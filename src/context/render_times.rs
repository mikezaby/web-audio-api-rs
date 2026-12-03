//! How long each node took to render, see [`AudioContext::set_render_timing`]

use std::time::Duration;

#[allow(unused_imports)] // for docs
use crate::context::{AudioContext, BaseAudioContext};

/// The time one node spent rendering since the last read (non-standard)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct AudioNodeRenderTime {
    /// Internal audio node id, as the diagnostics name it
    pub id: u64,
    /// Render group the node was registered in, see [`BaseAudioContext::set_render_group`]
    pub render_group: u32,
    /// Render tag the node was registered with, see [`BaseAudioContext::set_render_tag`]
    pub render_tag: u32,
    /// Time spent rendering it and passing its outputs on
    pub total: Duration,
    /// The longest of its render quanta
    pub worst: Duration,
    /// How many render quanta it rendered
    pub quanta: u32,
}

/// The render times of the nodes that rendered since the last read (non-standard)
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct AudioRenderTimes {
    /// One entry per node that rendered, in node id order
    pub nodes: Vec<AudioNodeRenderTime>,
    /// Nodes that rendered but found no room in `nodes`: read with a larger capacity
    pub missed: usize,
}
