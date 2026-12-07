//! A mesh shader's group (docs/shader-draw-form.md §12): two waves of 64
//! lanes that together name up to 128 vertices and 128 primitives.
//!
//! One wave asks for the group's vertices and primitives with
//! `s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)`, their counts in M0; the wave
//! records M0 as its [`alloc`](crate::Wave64::alloc). Every other message,
//! and a second request in one wave, is refused by name.

use crate::Refusal;

/// What the interpreter gives `s_sendmsg` of any message but
/// `MSG_GS_ALLOC_REQ` with no operation or stream.
pub const MESSAGE: Refusal =
    Refusal::Unestablished("a message other than the mesh group's allocation request");

/// What it gives a second allocation request in one wave.
pub const SECOND_ALLOC: Refusal = Refusal::Unestablished("a second allocation request in one wave");
