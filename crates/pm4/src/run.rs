//! Runs a command buffer's packets against a host queue (§5 step 3): what
//! the translator does with each packet it decodes. Register writes become
//! the queue's register state, releases signal their fence, waits go where
//! [`Fences::plan`] puts them, indirect buffers run in place, and any packet
//! not translated yet stops the buffer with an error.

use crate::fences::{FenceId, Fences, WaitPlan};
use crate::{Packet, Packets, Poll, WaitRegMem};
use std::collections::BTreeMap;

/// How deep indirect buffers nest: the main buffer runs one, which may run
/// one more.
const MAX_INDIRECT_DEPTH: usize = 2;

/// The host queue a buffer runs on, and the title memory it reads.
pub trait Target {
    /// Signals `fence` to `value` once the queue's work before it is done.
    fn signal(&self, fence: FenceId, value: u64) -> Result<(), String>;
    /// Holds the queue's later work until `fence` reaches `value`.
    fn gpu_wait(&self, fence: FenceId, value: u64) -> Result<(), String>;
    /// Blocks until `met()` holds, woken by each advance of `writer`.
    fn cpu_wait(&self, writer: Option<FenceId>, met: &dyn Fn() -> bool) -> Result<(), String>;
    /// The dword of title memory at GPU `address`, read now.
    fn read(&self, address: u64) -> u32;
    /// `dwords` dwords of commands at GPU `address`.
    // shortcut: copies the commands; read them in place once a title's
    // indirect buffers are measured to cost.
    fn commands(&self, address: u64, dwords: u32) -> Result<Vec<u32>, String>;
}

/// A queue's translation state across the buffers it runs.
#[derive(Debug, Default)]
pub struct Executor {
    fences: Fences,
    /// Register values by byte address, as the buffers set them.
    registers: BTreeMap<u32, u32>,
}

impl Executor {
    /// Runs every packet of `words` on `target`, stopping at the first one
    /// that cannot run.
    pub fn run(&mut self, words: &[u32], target: &impl Target) -> Result<(), String> {
        self.run_at(words, target, 0)
    }

    /// The value the buffers last set register `address` to.
    pub fn register(&self, address: u32) -> Option<u32> {
        self.registers.get(&address).copied()
    }

    fn run_at(&mut self, words: &[u32], target: &impl Target, depth: usize) -> Result<(), String> {
        for packet in Packets::new(words) {
            let (at, packet) = packet.map_err(|e| e.to_string())?;
            let at_packet = |e: String| format!("dword {at}: {e}");
            match packet {
                Packet::Nop => {}
                Packet::SetRegisters { first, values } => {
                    let addresses = (first..).step_by(4);
                    self.registers.extend(addresses.zip(values.iter().copied()));
                }
                Packet::Release(release) => {
                    if let Some((fence, value)) = self.fences.release(&release) {
                        target.signal(fence, value).map_err(at_packet)?;
                    }
                }
                Packet::Wait(wait) => self.wait(&wait, target).map_err(at_packet)?,
                Packet::IndirectBuffer { address, dwords } => {
                    if depth == MAX_INDIRECT_DEPTH {
                        return Err(at_packet(format!(
                            "indirect buffers nest past {MAX_INDIRECT_DEPTH}"
                        )));
                    }
                    let commands = target.commands(address, dwords).map_err(at_packet)?;
                    self.run_at(&commands, target, depth + 1).map_err(|e| {
                        at_packet(format!("in the indirect buffer at {address:#x}: {e}"))
                    })?;
                }
                Packet::Other { opcode, .. } => {
                    return Err(at_packet(format!(
                        "packet {opcode:#04x} is not translated yet"
                    )));
                }
            }
        }
        Ok(())
    }

    fn wait(&self, wait: &WaitRegMem, target: &impl Target) -> Result<(), String> {
        match (self.fences.plan(wait), wait.poll) {
            (WaitPlan::Met, _) => Ok(()),
            (WaitPlan::Gpu { fence, value }, _) => target.gpu_wait(fence, value),
            (WaitPlan::Cpu, Poll::Memory(address)) => {
                let writer = self.fences.fence_at(address);
                target.cpu_wait(writer, &|| wait.met(target.read(address)))
            }
            // Only this queue's own buffers set its registers, so a register
            // wait not met now never will be.
            (WaitPlan::Cpu, Poll::Register(address)) => {
                let value = self.register(address).unwrap_or(0);
                if wait.met(value) {
                    Ok(())
                } else {
                    Err(format!(
                        "a wait on register {address:#x} (now {value:#x}) would never end"
                    ))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
