//! `bcpack-fit`: the local-only tool of the clean BCPack tables plan (design
//! §2.3, the storage reads of §5 step 8). It reads the player's texture
//! stores, read only, from the folder or file `ANACONDA_BCPACK_STORES`
//! names, and writes its report where `--out` says. A report describes the
//! game, so it stays on the player's machine (DATA-RULES.md).
//!
//! ```text
//! bcpack-fit census --out <file>
//! bcpack-fit window --out <file>
//! bcpack-fit copies --out <file>
//! ```
//!
//! `census` decodes the entropy layer of every BCPack chunk and counts what
//! a clean-room fit of the format's tables can observe ([`census`]).
//! `window` reads the BC1 chunks twice and refits the BC1 preset window
//! from the encoder's endpoint order ([`window`]), and on the first read
//! counts each slot's fields against table-free neighbours ([`smooth`])
//! and its solid blocks against the encoder's single-colour habit
//! ([`solid`]); then it reads them again, a round at a time, to judge
//! whole slot values by every block's order ([`joint`]).
//! `copies` fits the window's differences and levels the same way, then
//! reads the BC1 chunks three times more, on every core, for the values
//! the encoder's copy rule rules out around each slot's seed or fit
//! ([`copies`]): once to find trusted seeds other seeds rule out, then
//! without them around the fits, then around the untrusted slots' seeds.
//!
//! Clean room: the tool never loads the GPL-derived reference tables the
//! plan replaces, or the crate loaders that read them, and
//! never rebuilds a block with a dictionary or window value. The only
//! tables it reads are clean ones: BC1's quad codebook and the measured
//! pair ranks ([`conventions`]), and the measured seed window, whose
//! differences `window` uses for slots no block votes on and which it
//! compares its fit with. A test below fails if its source names anything
//! else.

mod anchors;
mod census;
mod conventions;
mod copies;
mod flat;
mod joint;
mod smooth;
mod solid;
mod spare;
mod store;
mod twins;
mod window;

use anaconda_bcpack::bc1::Window;
use anaconda_bcpack::format::Mode;
use anaconda_bcpack::rans::LaneOutput;
use anaconda_switch::Switches;
use anchors::Anchors;
use census::{Census, Cheapest, ModeCensus, References, MODES, RULES, WINDOWS, WINDOW_SLOTS};
use conventions::{Channel, Conventions};
use flat::Flat;
use serde_json::{json, Value};
use spare::{Range, Spare};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use store::{Codec, Store};
use twins::{ModeTwins, Twins};

/// The switch naming the stores to read.
const STORES: &str = "ANACONDA_BCPACK_STORES";

/// What the command line asks for.
#[derive(Debug, PartialEq, Eq)]
enum Command {
    Census { out: PathBuf },
    Window { out: PathBuf },
    Copies { out: PathBuf },
}

const USAGE: &str =
    "usage: bcpack-fit census|window|copies --out <file>   (stores from ANACONDA_BCPACK_STORES)";

fn parse_args(args: &[String]) -> Result<Command, String> {
    match args {
        [cmd, flag, out] if flag == "--out" => {
            let out = PathBuf::from(out);
            match cmd.as_str() {
                "census" => Ok(Command::Census { out }),
                "window" => Ok(Command::Window { out }),
                "copies" => Ok(Command::Copies { out }),
                _ => Err(USAGE.to_string()),
            }
        }
        _ => Err(USAGE.to_string()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bcpack-fit: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let command = parse_args(args)?;
    let switches = Switches::from_env().map_err(|e| e.to_string())?;
    let stores = switches
        .text(STORES)
        .ok_or_else(|| format!("set {STORES} to the folder of texture stores"))?;
    let (report, out) = match command {
        Command::Census { out } => (census_of(Path::new(stores))?, out),
        Command::Window { out } => (window_of(Path::new(stores))?, out),
        Command::Copies { out } => (copies_of(Path::new(stores))?, out),
    };
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    std::fs::write(&out, text).map_err(|e| format!("writing {}: {e}", out.display()))?;
    eprintln!("bcpack-fit: report written to {}", out.display());
    Ok(())
}

/// How the stores were read.
#[derive(Debug, Default)]
struct Reading {
    stores: u64,
    /// Store files whose header or chunk table was refused, with why.
    refused: Vec<String>,
    /// Chunks per codec.
    chunks: BTreeMap<&'static str, u64>,
    /// BCPack chunks whose virtual size is not whole blocks.
    uneven: u64,
    /// Plain chunks whose data did not inflate.
    plain_failures: u64,
    plain_bytes: u64,
    seconds: [f64; 3],
}

fn codec_name(c: Codec) -> &'static str {
    match c {
        Codec::Stored => "stored",
        Codec::Zlib => "zlib",
        Codec::Packed(m) => m.name(),
        Codec::Unknown(_) => "unknown",
    }
}

/// Chunk `k`'s lanes, or None when its size is not whole blocks or its
/// entropy layer does not decode.
fn decode(store: &Store, k: usize, mode: Mode) -> Result<Option<LaneOutput>, String> {
    let c = store.chunks[k];
    let bb = mode.block_bytes() as u64;
    if c.vlen == 0 || c.vlen % bb != 0 {
        return Ok(None);
    }
    let bytes = store.stored(k)?;
    Ok(mode.decode_symbols(&bytes, (c.vlen / bb) as usize).ok())
}

/// The stores under `root` that open, and how the rest were refused.
fn open_stores(root: &Path) -> Result<(Vec<Store>, Reading), String> {
    let mut reading = Reading::default();
    let mut stores = Vec::new();
    for path in store::store_files(root)? {
        match Store::open(&path) {
            Ok(s) => stores.push(s),
            Err(e) => reading.refused.push(e),
        }
    }
    reading.stores = stores.len() as u64;
    Ok((stores, reading))
}

/// Calls `f` with the lanes of every BC1 chunk and its store's split half
/// (store number modulo 2); returns the chunks that did not decode.
fn each_bc1(stores: &[Store], mut f: impl FnMut(&LaneOutput, usize)) -> Result<u64, String> {
    let mut failed = 0;
    for (s, store) in stores.iter().enumerate() {
        for (k, chunk) in store.chunks.iter().enumerate() {
            if chunk.codec != Codec::Packed(Mode::Bc1) {
                continue;
            }
            match decode(store, k, Mode::Bc1)? {
                Some(lanes) => f(&lanes, s % 2),
                None => failed += 1,
            }
        }
    }
    Ok(failed)
}

/// Like [`each_bc1`], with the stores shared out over up to [`THREADS`]
/// threads (one store is read by one thread): each thread counts into its
/// own `T`, and the counts come back in no set order.
fn each_bc1_par<T: Send>(
    stores: &[Store],
    new: impl Fn() -> T + Sync,
    f: impl Fn(&mut T, &LaneOutput) + Sync,
) -> Result<Vec<T>, String> {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(THREADS));
    let share = || -> Result<T, String> {
        let mut t = new();
        while let Some(store) = stores.get(next.fetch_add(1, Ordering::Relaxed)) {
            for (k, chunk) in store.chunks.iter().enumerate() {
                if chunk.codec != Codec::Packed(Mode::Bc1) {
                    continue;
                }
                if let Some(lanes) = decode(store, k, Mode::Bc1)? {
                    f(&mut t, &lanes);
                }
            }
        }
        Ok(t)
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads).map(|_| scope.spawn(share)).collect();
        // Join every thread before looking at any result.
        let joined: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
        joined
            .into_iter()
            .map(|r| r.map_err(|_| "a reading thread panicked".to_string())?)
            .collect()
    })
}

/// Threads of [`each_bc1_par`] at most.
const THREADS: usize = 8;

/// Rounds of the whole-value judge at most (each a pass over the stores).
const JOINT_ROUNDS: usize = 6;

/// Refits the BC1 window: one pass for the differences, one for the levels,
/// then rounds that judge whole values.
fn window_of(root: &Path) -> Result<Value, String> {
    let (stores, reading) = open_stores(root)?;
    let seed = Window::from_json(window::SEED)?;
    let clock = Instant::now();
    let (mut p1, mut smooth) = (window::Pass1::new(), smooth::Smooth::new());
    let mut solid = solid::Solid::new();
    let failed = each_bc1(&stores, |l, h| {
        p1.add(l, h);
        smooth.add(l, h);
        solid.add(l, h);
    })?;
    let first = clock.elapsed().as_secs_f64();
    let mut p2 = window::Pass2::new(&p1, &seed);
    each_bc1(&stores, |l, h| p2.add(l, h))?;
    let mut report = window::report(&p1, &p2, &seed);
    report["smooth"] = smooth.report();
    // Solid blocks rate the seed and the fit.
    let seeded: Vec<_> = (0..WINDOW_SLOTS)
        .map(|s| seed.fitted[s].then(|| seed.slots[s].map(usize::from)))
        .collect();
    let fitted: Vec<_> = (0..WINDOW_SLOTS)
        .map(|s| (p1.blocks[s] != [0, 0]).then(|| window::fit(&p2, s).value()))
        .collect();
    report["solid"] = solid.report(&[seeded.clone(), fitted.clone()]);
    report["candidates"] = solid.candidates(&fitted, |s, c| p2.profile(s, c, &[0, 1]));
    // Whole values: rounds from the fit until no channel moves.
    let mut base = fitted.clone();
    let mut rounds = 0;
    let judged = loop {
        let mut j = joint::Joint::new(&p1, &base, &[&seeded, &fitted]);
        each_bc1(&stores, |l, h| j.add(l, h))?;
        rounds += 1;
        let next = j.moved();
        if next == base || rounds == JOINT_ROUNDS {
            break j;
        }
        base = next;
    };
    report["joint"] = judged.report(rounds);
    report["reading"] = json!({
        "stores": reading.stores,
        "refused": reading.refused,
        "failed_chunks": failed,
        "seconds": [first, clock.elapsed().as_secs_f64() - first],
    });
    Ok(report)
}

/// Fits the window's differences and levels (two passes, as `window`),
/// then counts the values the copy rule rules out: per channel pair, then
/// around each slot's trusted seed or most excluded pairs (two more
/// passes, on every core).
fn copies_of(root: &Path) -> Result<Value, String> {
    let (stores, reading) = open_stores(root)?;
    let seed = Window::from_json(window::SEED)?;
    let clock = Instant::now();
    let mut p1 = window::Pass1::new();
    let failed = each_bc1(&stores, |l, h| p1.add(l, h))?;
    let mut p2 = window::Pass2::new(&p1, &seed);
    each_bc1(&stores, |l, h| p2.add(l, h))?;
    let first = clock.elapsed().as_secs_f64();
    let seeded: Vec<_> = (0..WINDOW_SLOTS)
        .map(|s| seed.fitted[s].then(|| seed.slots[s].map(usize::from)))
        .collect();
    let fitted: Vec<_> = (0..WINDOW_SLOTS)
        .map(|s| (p1.blocks[s] != [0, 0]).then(|| window::fit(&p2, s).value()))
        .collect();
    let ruled = window::seed_ruled_out(&p1, &seed);
    drop((p1, p2));
    let tally = |frame: &copies::Frame| -> Result<copies::Tally, String> {
        let shares = each_bc1_par(&stores, copies::Tally::new, |t, l| t.add(frame, l))?;
        let mut tally = copies::Tally::new();
        shares.into_iter().for_each(|t| tally.merge(t));
        Ok(tally)
    };
    // Third read: which trusted seeds other seeds rule out.
    let frame = copies::Frame::new(ruled.clone(), seeded.clone(), fitted.clone(), &fitted, &[]);
    let distrusted = tally(&frame)?.distrusted();
    let gone: Vec<usize> = distrusted.iter().map(|d| d.0).collect();
    // Fourth: around the fits without them; fifth: around the seeds.
    let frame = copies::Frame::new(
        ruled.clone(),
        seeded.clone(),
        fitted.clone(),
        &fitted,
        &gone,
    );
    let mut copies = tally(&frame)?.report(&frame, |_| true);
    let frame = copies::Frame::new(ruled, seeded.clone(), fitted, &seeded, &gone);
    let by_seed = tally(&frame)?.report(&frame, |s| !frame.trusted(s));
    copies["distrusted"] = json!(distrusted);
    copies["by_seed"] = by_seed["slots"].clone();
    Ok(json!({
        "copies": copies,
        "reading": {
            "stores": reading.stores,
            "refused": reading.refused,
            "failed_chunks": failed,
            "seconds": [first, clock.elapsed().as_secs_f64() - first],
        },
    }))
}

/// Reads every store under `root`: the BCPack chunks for the census and
/// the anchors of the twin search, then the plain chunks for twins, then
/// confirms the candidates.
fn census_of(root: &Path) -> Result<Value, String> {
    let (stores, mut reading) = open_stores(root)?;
    let (mut census, mut twins) = (Census::default(), Twins::default());
    let clock = Instant::now();
    for (s, store) in stores.iter().enumerate() {
        for (k, chunk) in store.chunks.iter().enumerate() {
            *reading.chunks.entry(codec_name(chunk.codec)).or_default() += 1;
            let Codec::Packed(mode) = chunk.codec else {
                continue;
            };
            if !MODES.contains(&mode) {
                continue;
            }
            reading.uneven += (chunk.vlen % mode.block_bytes() as u64 != 0) as u64;
            match decode(store, k, mode)? {
                Some(lanes) => {
                    census.add(mode, &lanes, s % 2);
                    twins.add_packed(s, k, mode, &lanes);
                }
                None => census.add_failure(mode),
            }
        }
    }
    reading.seconds[0] = clock.elapsed().as_secs_f64();
    for (s, store) in stores.iter().enumerate() {
        for (k, chunk) in store.chunks.iter().enumerate() {
            match store.plain(k) {
                Ok(Some(data)) => {
                    reading.plain_bytes += data.len() as u64;
                    twins.scan_plain(s, chunk.vstart, &data);
                }
                Ok(None) => {}
                Err(_) => reading.plain_failures += 1,
            }
        }
    }
    reading.seconds[1] = clock.elapsed().as_secs_f64() - reading.seconds[0];
    twins.verify(&stores, |s, k| match stores[s].chunks[k].codec {
        Codec::Packed(mode) => decode(&stores[s], k, mode),
        _ => Ok(None),
    })?;
    reading.seconds[2] = clock.elapsed().as_secs_f64() - reading.seconds[0] - reading.seconds[1];
    Ok(report(&census, &twins, &reading))
}

/// The census as JSON: how the stores were read, then per mode the totals
/// and the per-entry counts.
fn report(census: &Census, twins: &Twins, reading: &Reading) -> Value {
    let modes: serde_json::Map<String, Value> = MODES
        .iter()
        .filter_map(|m| {
            let c = census.modes.get(m)?;
            Some((m.name().to_string(), mode_report(c, twins.modes.get(m))))
        })
        .collect();
    json!({
        "reading": {
            "stores": reading.stores,
            "refused": reading.refused,
            "chunks": reading.chunks,
            "uneven_bcpack_chunks": reading.uneven,
            "plain_failures": reading.plain_failures,
            "plain_bytes": reading.plain_bytes,
            "seconds_bcpack_plain_verify": reading.seconds,
        },
        "modes": modes,
    })
}

/// The anchor rule on the BC7 control codes: the ruled codes, then per open
/// code its blocks and its violations per partition.
fn anchor_report(a: &Anchors) -> Value {
    let open: Vec<Value> = a
        .open
        .iter()
        .map(|o| json!({"code": o.code, "mode": o.mode, "tested": o.tested, "violations": o.violations}))
        .collect();
    json!({
        "ruled_tested": a.ruled_tested,
        "ruled_violations": a.ruled_violations,
        "descending_violations": a.descending_violations(),
        "open": open,
    })
}

/// The reference rules: chosen distances, then per rule its counts over all
/// references and per search window.
fn reference_report(r: &References) -> Value {
    let tally =
        |c: &Cheapest| json!({"tested": c.tested, "violations": c.violations, "ties": c.ties});
    let rules: serde_json::Map<String, Value> = RULES
        .iter()
        .zip(&r.rules)
        .map(|(name, t)| {
            let windows: serde_json::Map<String, Value> = WINDOWS
                .iter()
                .zip(&t.windows)
                .map(|(w, c)| (w.to_string(), tally(c)))
                .collect();
            let rule = json!({
                "all": tally(&t.all),
                "nearest_ties": t.nearest_ties,
                "nearest_block_ties": t.nearest_block_ties,
                "windows": windows,
                "better_at": t.better_at,
            });
            (name.to_string(), rule)
        })
        .collect();
    json!({"chosen": r.chosen, "exact": r.exact, "rules": rules})
}

/// Order counts as `[codes used, e0 > e1, e0 == e1, e0 < e1]`, nonzero rows only.
fn order_rows(order: &[[u64; 3]]) -> Value {
    order
        .iter()
        .enumerate()
        .filter(|(_, o)| o.iter().any(|&n| n != 0))
        .map(|(mask, o)| json!([mask, o[0], o[1], o[2]]))
        .collect()
}

fn channel_report(ch: &Channel) -> Value {
    let pairs = |m: &BTreeMap<u32, u64>| -> Vec<Value> {
        m.iter()
            .map(|(&pair, &n)| json!([pair >> 16, pair & 0xFFFF, n]))
            .collect()
    };
    json!({
        "name": ch.name,
        "order": order_rows(&ch.order),
        "order_signed": order_rows(&ch.order_signed),
        "unused": {"code0_only": ch.unused[0], "code1_only": ch.unused[1]},
        "free_pairs": pairs(&ch.free),
        "free_other": ch.free_other,
        "free_pairs_signed": pairs(&ch.free_signed),
        "free_signed_other": ch.free_signed_other,
    })
}

fn conventions_report(c: &Conventions) -> Value {
    let channels: Vec<Value> = c.channels.iter().map(channel_report).collect();
    json!({"tested": c.tested, "channels": channels})
}

fn range_rows(ranges: &[Range]) -> Value {
    ranges
        .iter()
        .enumerate()
        .filter(|(_, r)| r.codes.iter().any(|&n| n != 0))
        .map(|(bits, r)| {
            let last = r.codes.iter().rposition(|&n| n != 0).unwrap_or(0);
            json!({
                "bits": bits,
                "codes": r.codes.iter().sum::<u64>(),
                "beyond": r.beyond(bits as u32),
                "max_code": last,
                "tested": r.tested,
                "wraps": r.wraps,
                "histogram": &r.codes[..=last],
            })
        })
        .collect()
}

fn spare_report(s: &Spare) -> Value {
    json!({"endpoints": range_rows(&s.endpoints), "indices": range_rows(&s.indices)})
}

fn flat_report(t: &Flat) -> Value {
    let ruled: Vec<Value> = t
        .ruled
        .iter()
        .enumerate()
        .filter(|(_, r)| r.tested != 0)
        .map(|(mode, r)| json!({"mode": mode, "tested": r.tested, "breaks": r.breaks, "uncopied": r.uncopied}))
        .collect();
    let open: Vec<Value> = t
        .open
        .iter()
        .map(|o| {
            json!({
                "code": o.code,
                "mode": o.mode,
                "tested": o.tested,
                "breaks": o.breaks,
                "uncopied": o.uncopied,
                "roughness": o.roughness,
                "wins": o.wins,
            })
        })
        .collect();
    json!({"ruled": ruled, "open": open})
}

fn mode_report(c: &ModeCensus, t: Option<&ModeTwins>) -> Value {
    let seen = |v: &[u64]| v.iter().filter(|&&n| n != 0).count();
    let truths = t.map(|t| {
        let entries = |v: &[bool]| v.iter().filter(|&&b| b).count();
        json!({
            "anchored_chunks": t.anchored,
            "candidates": t.candidates,
            "candidates_dropped": t.dropped,
            "candidates_unreadable": t.unreadable,
            "twins": t.twins,
            "endpoint_truths": t.endpoint_truths,
            "index_truths": t.index_truths,
            "endpoint_entries_with_truth": entries(&t.endpoint_entries),
            "index_entries_with_truth": entries(&t.index_entries),
        })
    });
    json!({
        "chunks": c.chunks,
        "failed_chunks": c.failed_chunks,
        "blocks": c.blocks,
        "index_refs": c.index_refs,
        "index_refs_before_chunk": c.index_refs_before,
        "table_free_blocks": c.table_free,
        "reference_rules": reference_report(&c.references),
        "plain_twins": truths,
        "anchor_rule": c.anchors.as_ref().map(anchor_report),
        "conventions": c.conventions.as_ref().map(conventions_report),
        "spare_range": c.spare.as_ref().map(spare_report),
        "flat_rule": c.flat.as_ref().map(flat_report),
        "endpoint_roots": c.endpoint_roots.iter().sum::<u64>(),
        "endpoint_entries_seen": seen(&c.endpoint_roots),
        "index_roots": c.index_roots.iter().sum::<u64>(),
        "index_entries_seen": seen(&c.index_roots),
        "control_codes_seen": seen(&c.controls),
        "per_entry": {
            "endpoint_roots": c.endpoint_roots,
            "index_roots": c.index_roots,
            "controls": c.controls,
            "endpoint_trees": c.endpoint_trees,
            "index_trees": c.index_trees,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_line() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            parse_args(&args(&["census", "--out", "c.json"])),
            Ok(Command::Census {
                out: PathBuf::from("c.json")
            })
        );
        assert_eq!(
            parse_args(&args(&["window", "--out", "w.json"])),
            Ok(Command::Window {
                out: PathBuf::from("w.json")
            })
        );
        assert_eq!(
            parse_args(&args(&["copies", "--out", "k.json"])),
            Ok(Command::Copies {
                out: PathBuf::from("k.json")
            })
        );
        for bad in [
            &[][..],
            &["census"],
            &["census", "--in", "x"],
            &["fit", "--out", "x"],
        ] {
            assert_eq!(parse_args(&args(bad)), Err(USAGE.to_string()), "{bad:?}");
        }
    }

    #[test]
    fn census_of_a_store_with_a_twin() {
        use crate::census::tests::{set_refs, stream};
        use crate::store::tests::{build, scratch};
        use crate::twins::tests::{bc4_chunk, bc4_plain};
        let blocks = 1024;
        let mut lanes = bc4_chunk(blocks);
        set_refs(&mut lanes, Mode::Bc4, 0, 1, 0);
        let packed = stream(Mode::Bc4, &lanes);
        let mut plain: Vec<u8> = (0..4096).map(|i| (i * 31 % 251) as u8).collect();
        plain.extend_from_slice(&bc4_plain(blocks, 42));
        let zlib = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let dir = scratch("census");
        let store = build(&[
            (Mode::Bc4.codec(), packed, 0, blocks as u64 * 8),
            (0x20, zlib, 0, plain.len() as u64),
            (Mode::Bc5.codec(), vec![0xFF; 64], 0, 4096),
        ]);
        std::fs::write(dir.join("s.bin"), store).unwrap();
        let r = census_of(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(r["reading"]["stores"], 1);
        assert_eq!(r["reading"]["chunks"]["zlib"], 1);
        let bc4 = &r["modes"]["bc4"];
        assert_eq!(bc4["chunks"], 1);
        assert_eq!(bc4["blocks"], blocks);
        assert_eq!(bc4["table_free_blocks"], blocks - 2);
        assert_eq!(
            bc4["reference_rules"]["rules"]["bits"]["all"]["tested"],
            blocks - 2
        );
        assert_eq!(bc4["endpoint_roots"], 2);
        assert_eq!(bc4["endpoint_entries_seen"], 1);
        assert_eq!(bc4["plain_twins"]["twins"], 1);
        assert_eq!(bc4["plain_twins"]["endpoint_truths"], 2);
        assert_eq!(r["modes"]["bc5"]["failed_chunks"], 1);
    }

    #[test]
    fn window_of_a_store() {
        use crate::census::tests::{hand_lanes, set_refs, stream};
        use crate::store::tests::{build, scratch};
        // Block 0 starts from window slot 200; the other blocks are
        // table-free, zero endpoints, every pixel code 2. The second chunk
        // does not decode.
        let blocks = 512;
        let mut lanes = hand_lanes(Mode::Bc1, blocks);
        set_refs(&mut lanes, Mode::Bc1, 0, 56, 0);
        let dir = scratch("window");
        let store = build(&[
            (
                Mode::Bc1.codec(),
                stream(Mode::Bc1, &lanes),
                0,
                blocks as u64 * 8,
            ),
            (Mode::Bc1.codec(), vec![0xFF; 64], 0, 4096),
        ]);
        std::fs::write(dir.join("s.bin"), store).unwrap();
        let r = window_of(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(r["reading"]["stores"], 1);
        assert_eq!(r["reading"]["failed_chunks"], 1);
        assert_eq!(r["order"][4], json!([0, blocks - 1, 0]));
        let rows = r["slots"].as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["slot"], 200);
        assert_eq!(rows[0]["blocks"], json!([1, 0]));
        // No block of only code 0: the seed's differences stand in.
        assert_eq!(rows[0]["delta_source"], "seed");
        // Block 1 (zero endpoints) votes for slot 200 at zero.
        assert_eq!(r["smooth"][0]["slot"], 200);
        assert_eq!(r["smooth"][0]["halves"], json!([[0, 0, 0, 0, 0, 0], null]));
        // Every block is solid (code 2): slot 200 sits on the table-free
        // blocks' one cell, zero.
        assert_eq!(r["solid"]["free"][2][0], json!([blocks - 1, 1, 1]));
        assert_eq!(r["solid"]["slots"][0]["value"], json!([0, 0, 0, 0, 0, 0]));
        assert_eq!(r["candidates"][0]["slot"], 200);
        // One block of slot 200: the judge's first round already holds.
        assert_eq!(r["joint"]["rounds"], 1);
        assert_eq!(r["joint"]["slots"][0]["slot"], 200);
    }

    #[test]
    fn copies_of_a_store() {
        use crate::census::tests::{hand_lanes, set, set_refs, stream};
        use crate::store::tests::{build, scratch};
        // Block 0 starts from window slot 200 with R0 + 1, block 1 is
        // table-free with G0 = 2: neither copies. The rest copy zero.
        let blocks = 512;
        let mut lanes = hand_lanes(Mode::Bc1, blocks);
        set_refs(&mut lanes, Mode::Bc1, 0, 56, 0);
        set(&mut lanes, 2, 0, 2);
        set(&mut lanes, 3, 1, 4);
        let dir = scratch("copies");
        let store = build(&[(
            Mode::Bc1.codec(),
            stream(Mode::Bc1, &lanes),
            0,
            blocks as u64 * 8,
        )]);
        std::fs::write(dir.join("s.bin"), store).unwrap();
        let r = copies_of(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(r["reading"]["stores"], 1);
        assert_eq!(r["copies"]["blocks"], json!([blocks, 1, blocks - 2]));
        let rows = r["copies"]["slots"].as_array().unwrap();
        let row = rows.iter().find(|row| row["slot"] == 200).unwrap();
        // No block rules the seed's differences out: slot 200 is trusted.
        assert_eq!(row["trusted"], true);
        assert_eq!(row["centre"], row["seed"]);
        // At least: block 0 is not zero, block 1 is not block 0.
        assert!(row["events"][0].as_u64().unwrap() >= 2);
        assert_eq!(r["copies"]["distrusted"], json!([]));
        assert_eq!(r["copies"]["by_seed"], json!([]));
    }

    /// The clean room's guard: no source file of this tool may name the
    /// shipped tables, the decode that loads them, or the reference data.
    #[test]
    fn never_names_the_shipped_tables() {
        // Spelled in pieces so this test does not name them itself.
        let forbidden = [
            ["default", "_table"].concat(),
            ["default", "_for"].concat(),
            ["DEFAULT", "_"].concat(),
            ["decode", "_chunk"].concat(),
            ["synthetic", "("].concat(),
            ["data/", "reference"].concat(),
        ];
        // The crate data files it may include: the clean ones.
        let data = ["bcpack", "/data/"].concat();
        let allowed = ["bc1_quad_table.json", "measured/"];
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = 0;
        for entry in std::fs::read_dir(&src).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "rs") {
                files += 1;
                let text = std::fs::read_to_string(&path).unwrap();
                for word in &forbidden {
                    assert!(
                        !text.contains(word.as_str()),
                        "{} names {word}",
                        path.display()
                    );
                }
                for (at, _) in text.match_indices(data.as_str()) {
                    let rest = &text[at + data.len()..];
                    assert!(
                        allowed.iter().any(|a| rest.starts_with(a)),
                        "{} reads crate data outside the clean files: {}",
                        path.display(),
                        &rest[..rest.len().min(40)]
                    );
                }
            }
        }
        assert!(
            files >= 3,
            "found {files} source files under {}",
            src.display()
        );
    }
}
