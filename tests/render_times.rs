use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use web_audio_api::context::{
    AudioContext, AudioContextOptions, AudioRenderTimes, BaseAudioContext,
};
use web_audio_api::node::{AudioNode, AudioScheduledSourceNode};

fn context() -> AudioContext {
    AudioContext::new(AudioContextOptions {
        sink_id: "none".into(),
        ..AudioContextOptions::default()
    })
}

fn read(context: &AudioContext, capacity: usize) -> AudioRenderTimes {
    let (send, receive) = mpsc::channel();
    context.read_render_times(capacity, move |times| send.send(times).unwrap());
    receive.recv_timeout(Duration::from_secs(5)).unwrap()
}

/// An oscillator of render tag 7 playing into the destination
fn play_tagged_oscillator(context: &AudioContext) {
    context.set_render_tag(7);
    let mut oscillator = context.create_oscillator();
    context.set_render_tag(0);
    oscillator.connect(&context.destination());
    oscillator.start();
}

#[test]
fn render_times_name_the_tag_of_each_node() {
    let context = context();
    play_tagged_oscillator(&context);
    context.set_render_timing(true);
    thread::sleep(Duration::from_millis(100));

    let times = read(&context, 64);

    let oscillator = times
        .nodes
        .iter()
        .find(|node| node.render_tag == 7)
        .expect("the oscillator rendered");
    assert!(oscillator.quanta > 0);
    assert!(oscillator.total >= oscillator.worst);
    assert!(oscillator.worst > Duration::ZERO);
    assert_eq!(times.missed, 0);
}

#[test]
fn nothing_is_timed_while_timing_is_off() {
    let context = context();
    play_tagged_oscillator(&context);
    thread::sleep(Duration::from_millis(50));
    assert_eq!(read(&context, 64), AudioRenderTimes::default());

    context.set_render_timing(true);
    thread::sleep(Duration::from_millis(50));
    context.set_render_timing(false);
    // this read takes what was counted while on
    assert!(!read(&context, 64).nodes.is_empty());
    thread::sleep(Duration::from_millis(50));

    assert_eq!(read(&context, 64), AudioRenderTimes::default());
}

#[test]
fn nodes_beyond_the_capacity_are_counted_as_missed() {
    let context = context();
    play_tagged_oscillator(&context);
    context.set_render_timing(true);
    thread::sleep(Duration::from_millis(50));

    let times = read(&context, 1);

    assert_eq!(times.nodes.len(), 1);
    assert!(times.missed > 0);
}
