//! One frame's work, shared by the window's presenter and the offscreen
//! target: wait for a free slot, record the frame into a target, submit
//! (on the queue before returning, for a swapchain to present after).

use super::blit::{Blitter, Target};
use super::commands::Commands;
use super::context::GpuContext;
use super::queue::Submitted;
use anaconda_window::Image;
use windows::core::Interface;

/// The command slots and the blitter of one presenter.
pub struct Renderer {
    commands: Commands,
    blitter: Blitter,
}

impl Renderer {
    /// A renderer with `frames` frames in flight on `gpu`.
    pub fn new(gpu: &GpuContext, frames: usize) -> Result<Renderer, String> {
        Ok(Renderer {
            commands: Commands::new(gpu.device(), frames)?,
            blitter: Blitter::new(gpu.device())?,
        })
    }

    /// Records `frame` into `target` and submits it. With
    /// `before_present`, returns once the submission is on the queue, so a
    /// present made next follows it.
    pub fn draw(
        &mut self,
        gpu: &GpuContext,
        frame: &Image,
        target: &Target,
        before_present: bool,
    ) -> Result<Submitted, String> {
        let queue = gpu.queue();
        let list = self.commands.begin(queue.timeline())?.clone();
        let recorded = self.blitter.record(&list, queue, frame, target);
        // Closed either way: the next begin resets the slot, which an open
        // list would refuse.
        let list = self.commands.close()?;
        recorded?;
        let list = list
            .cast()
            .map_err(|e| format!("a graphics command list is no command list: {e}"))?;
        let submitted = if before_present {
            queue.submit_before_present(vec![list])?
        } else {
            queue.submit(vec![list])?
        };
        self.commands.submitted(submitted.value);
        self.blitter.submitted(submitted.value);
        Ok(submitted)
    }
}
