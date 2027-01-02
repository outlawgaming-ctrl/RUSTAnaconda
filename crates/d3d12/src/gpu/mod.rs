//! The D3D12 code: Windows only. Everything it decides that can be decided
//! without a GPU lives in the crate's other modules and is tested there.

pub mod after_work;
pub mod blit;
mod commands;
pub mod context;
pub mod draw;
pub mod dxc;
pub mod event;
pub mod homes;
mod loaded;
pub mod offscreen;
pub(crate) mod pool;
pub(crate) mod pool_copy;
pub mod presenter;
mod queries;
pub mod queue;
mod render;
pub mod replay;
pub mod resolve;
pub mod tiles;
pub mod timeline;
pub mod title_fences;
pub mod title_memory;
pub mod twins;
