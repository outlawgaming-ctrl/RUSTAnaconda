// bcpack-rs by Ahmet Dedeler (https://github.com/Ahmet-Dedeler, https://ahmetdedeler.com)
// Source: https://github.com/Ahmet-Dedeler/bcpack-rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit bcpack-rs in your README.
//! Decoder for the console's BCPack texture streams (design §2.3, storage
//! reads of §5 step 8).
//!
//! BCPack is the rANS entropy layer the console's decompression unit puts
//! over BCn blocks. A storage request asks for it in bits 1 to 4 of its
//! options (1 BC1, 3 BC3, 4 BC4, 5 BC5, 7 BC7). [`decode_chunk`] turns one
//! chunk into plain BCn blocks.
//!
//! Ported from bcpack-rs at commit `c23cf5cef7e4aa94f505734a76ebb25c42dc5621`
//! (see `CREDITS.md`). The command line tool, the texture store reader and
//! the pixel decoder of the original are not ported.
//!
//! Modules:
//! * [`rans`]: the MDU rANS decoder (entropy layer, 12 or 16 lanes);
//! * [`bc1`]: lane symbols -> BC1 endpoints and index words;
//! * [`format`]: mode metadata, lane widths, back-references and dictionary addressing;
//! * [`bcn`]: lane symbols -> BC3, BC4 and BC5 blocks;
//! * [`bc7`]: lane symbols -> BC7 blocks (plus block pack/unpack);
//! * [`encode`]: a synthetic encoder used by the tests;
//! * [`tables`]: the rANS model tables, generated from Microsoft's MIT-licensed
//!   `silicon-rans` Verilog.
//!
//! The dictionary tables in `data/reference/` were taken by bcpack-rs from
//! a GPL reference decoder and are kept here as constants of the format, by
//! the owner's decision. They are to be replaced by tables rebuilt from the
//! public format description (see `CREDITS.md`).

pub mod bc1;
pub mod bc7;
pub mod bcn;
pub mod encode;
pub mod format;
pub mod rans;
pub mod tables;

/// A decoded chunk in stored block order, including entropy and rebuild diagnostics.
pub struct DecodedChunk {
    pub blocks: Vec<u8>,
    pub dictionary_refs: usize,
    pub unfitted_blocks: usize,
    pub consumed: usize,
    pub cycles: u64,
}
/// Decode one chunk using its block count. The supplied window and quads apply to BC1.
pub fn decode_chunk(
    mode: format::Mode,
    chunk: &[u8],
    blocks: usize,
    window: &bc1::Window,
    quads: &bc1::QuadTable,
) -> Result<DecodedChunk, rans::DecodeError> {
    use format::Mode;
    if mode == Mode::Bc6h {
        return Err(rans::DecodeError::Invalid(
            "BC6H block rebuild is unsupported".into(),
        ));
    }
    let lanes = mode.decode_symbols(chunk, blocks)?;
    let (blocks, dictionary_refs, unfitted_blocks) = match mode {
        Mode::Bc1 => {
            let r = bc1::assemble(&lanes, window, quads);
            (r.blocks, r.prestart_refs, r.unfitted_blocks)
        }
        Mode::Bc7 => {
            let r = bc7::assemble(&lanes, bc7::Tables::default_table());
            if r.unknown_controls != 0 {
                return Err(rans::DecodeError::Invalid(format!(
                    "{} unknown BC7 controls",
                    r.unknown_controls
                )));
            }
            (r.blocks, r.dictionary_refs, r.unfitted_blocks)
        }
        mode => {
            let tables = bcn::Tables::default_for(mode).expect("BC3/BC4/BC5 tables");
            let r = bcn::assemble(&lanes, tables);
            (r.blocks, r.dictionary_refs, r.unfitted_blocks)
        }
    };
    Ok(DecodedChunk {
        blocks,
        dictionary_refs,
        unfitted_blocks,
        consumed: lanes.consumed,
        cycles: lanes.cycles,
    })
}
