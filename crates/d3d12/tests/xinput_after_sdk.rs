//! XInput and the Agility SDK's device factory in one process.

#![cfg(windows)]

use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_window::PadReader;
use std::time::Duration;

/// Long enough for XInput's input host to start on its pool thread.
const INPUT_HOST_START: Duration = Duration::from_millis(500);

fn warp() -> Result<GpuContext, String> {
    GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)
}

/// Reads a pad (none on a test machine: centred) and gives XInput's input
/// host time to start.
fn read_and_wait(pads: &mut PadReader) {
    let _ = pads.read();
    std::thread::sleep(INPUT_HOST_START);
    let _ = pads.read();
}

#[test]
fn xinput_started_before_the_device_keeps_the_process() {
    let mut pads = PadReader::default();
    read_and_wait(&mut pads);
    let gpu = require_gpu!(warp());
    read_and_wait(&mut pads);
    drop(gpu);
}

/// The host's order: the runtime is chosen before the window first reads
/// a pad.
#[test]
fn xinput_started_after_the_device_keeps_the_process() {
    let gpu = require_gpu!(warp());
    read_and_wait(&mut PadReader::default());
    drop(gpu);
}
