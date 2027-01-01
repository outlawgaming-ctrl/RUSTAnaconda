//! Shader text held once (docs/shader-draw-form.md §12.4 step 66): a draw
//! entry's HLSL is made by the api side, compiled by the host GPU side and
//! queued for a compile worker. Each holds the same [`ShaderText`] (or the
//! `Arc<str>` inside it) instead of a copy, the host keys what it compiled
//! by the text's SHA-256 ([`TextId`]), and the text is dropped once its
//! entry is compiled, its id and length kept.
//!
//! A text made with a way to make it again ([`ShaderText::rebuildable`])
//! is also kept under a bound of bytes: past it the oldest such texts are
//! dropped, and one asked for again is made again on the asking thread
//! ([`text_counts`]). So the texts of entries no draw asks for do not grow
//! the heap for the whole run.
//!
//! What a text is made again from is the api side's: it keeps a copy of the
//! title's shader code ([`KeptCode`]) for the run from the pipeline's create
//! call, shared by every text lowered from it, so a text is made again also
//! after the title freed or reused that code. Releasing a text frees no
//! code (docs/shader-draw-form.md §12.4 step 74).

use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

/// The SHA-256 of an HLSL text: what the host keys compiled entries and
/// made pipelines by, so its maps hold no text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextId([u8; 32]);

impl TextId {
    /// The id of `text`.
    pub fn of(text: &str) -> TextId {
        TextId(Sha256::digest(text.as_bytes()).into())
    }
}

/// Bytes of text the live [`ShaderText`]s hold. A global, as the text is
/// dropped by whichever crate holds its last handle, as the Rust heap's
/// own count is (coding rule 16).
static LIVE: AtomicUsize = AtomicUsize::new(0);
/// Texts dropped for the bound, made again, and not made again so far
/// ([`TextCounts`]).
static EVICTED: AtomicU64 = AtomicU64::new(0);
static REBUILT: AtomicU64 = AtomicU64::new(0);
static LOST: AtomicU64 = AtomicU64::new(0);
/// [`KeptCode`]s alive, and their bytes.
static CODE_KEPT: AtomicU64 = AtomicU64::new(0);
static CODE_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The rebuildable texts held, oldest first: what the bound drops from.
/// An entry whose text is gone is skipped when reached.
static HELD: Mutex<VecDeque<Weak<ShaderText>>> = Mutex::new(VecDeque::new());

/// Bytes of text the [`ShaderText`]s hold now, for the `[measure] memory`
/// line: the draw entries nothing has compiled yet, and those compiling.
pub fn shader_text_bytes() -> usize {
    LIVE.load(Ordering::Relaxed)
}

/// What the bound on shader text has done in a run, for the measure lines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextCounts {
    /// Bytes held now ([`shader_text_bytes`]).
    pub live: usize,
    /// Texts dropped to stay under the bound.
    pub evicted: u64,
    /// Dropped texts asked for again and made again.
    pub rebuilt: u64,
    /// Dropped texts asked for again that could not be made again, or came
    /// out other than they were.
    pub lost: u64,
    /// [`KeptCode`]s alive: the shader code texts are made from, and made
    /// again, compute programs' not lowered yet included.
    pub code_kept: u64,
    /// Their bytes.
    pub code_bytes: usize,
}

/// What the bound on shader text has done so far, read with no lock.
pub fn text_counts() -> TextCounts {
    TextCounts {
        live: shader_text_bytes(),
        evicted: EVICTED.load(Ordering::Relaxed),
        rebuilt: REBUILT.load(Ordering::Relaxed),
        lost: LOST.load(Ordering::Relaxed),
        code_kept: CODE_KEPT.load(Ordering::Relaxed),
        code_bytes: CODE_BYTES.load(Ordering::Relaxed),
    }
}

/// Makes a dropped text again: `None` when it cannot be. Shared, so it is
/// called with no lock held.
pub type Rebuild = Arc<dyn Fn() -> Option<String> + Send + Sync>;

/// A copy of shader code to lower at its first use, or again by a
/// [`Rebuild`], counted in [`TextCounts`] while it lives: the title may
/// free or reuse its own.
pub struct KeptCode(Box<[u8]>);

impl KeptCode {
    /// Keeps a copy of `code`.
    pub fn new(code: &[u8]) -> KeptCode {
        CODE_KEPT.fetch_add(1, Ordering::Relaxed);
        CODE_BYTES.fetch_add(code.len(), Ordering::Relaxed);
        KeptCode(code.into())
    }

    /// The code.
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for KeptCode {
    fn drop(&mut self) {
        CODE_KEPT.fetch_sub(1, Ordering::Relaxed);
        CODE_BYTES.fetch_sub(self.0.len(), Ordering::Relaxed);
    }
}

impl fmt::Debug for KeptCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "KeptCode({} bytes)", self.0.len())
    }
}

/// Where a [`ShaderText`]'s text is.
enum Slot {
    Held(Arc<str>),
    /// Dropped for the bound: made again when asked for.
    Evicted,
    /// Dropped for good once its entry was compiled.
    Released,
}

/// One HLSL text, held once by everyone who needs it and dropped when its
/// entry is compiled ([`ShaderText::release`]).
pub struct ShaderText {
    len: usize,
    id: OnceLock<TextId>,
    /// The text until released or evicted; a compile worker's job may
    /// hold a clone a little longer.
    text: Mutex<Slot>,
    /// How to make the text again, until it is released: only with one
    /// can it be evicted.
    rebuild: Mutex<Option<Rebuild>>,
    /// The bound a rebuildable text is kept under.
    bound: Option<usize>,
    /// Itself, to enter [`HELD`] again once made again.
    me: Weak<ShaderText>,
}

impl ShaderText {
    /// Holds `text`, counted in [`shader_text_bytes`].
    pub fn new(text: impl Into<Arc<str>>) -> ShaderText {
        Self::made(text.into(), None, Weak::new())
    }

    /// Holds `text`, which `rebuild` makes again, among the rebuildable
    /// texts kept under `bound` bytes in all: the oldest others are
    /// evicted until the texts held come under it. The new one is never
    /// evicted here, so one larger than the bound stays.
    pub fn rebuildable(
        text: impl Into<Arc<str>>,
        rebuild: Rebuild,
        bound: usize,
    ) -> Arc<ShaderText> {
        let text = text.into();
        let held = Arc::new_cyclic(|me| Self::made(text, Some((rebuild, bound)), me.clone()));
        held.admit();
        held
    }

    fn made(text: Arc<str>, rebuild: Option<(Rebuild, usize)>, me: Weak<ShaderText>) -> ShaderText {
        LIVE.fetch_add(text.len(), Ordering::Relaxed);
        let (rebuild, bound) = rebuild.unzip();
        ShaderText {
            len: text.len(),
            id: OnceLock::new(),
            text: Mutex::new(Slot::Held(text)),
            rebuild: Mutex::new(rebuild),
            bound,
            me,
        }
    }

    /// The text's length in bytes, also after it was released.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the text is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The text's id, hashed at the first call: on the thread that first
    /// asks for its entry, where the text is read anyway. A text that is
    /// gone and cannot be made again gets an id of its own, matching no
    /// other text's, that is not kept.
    pub fn id(&self) -> TextId {
        if let Some(id) = self.id.get() {
            return *id;
        }
        match self.text() {
            Some(text) => *self.id.get_or_init(|| TextId::of(&text)),
            None => TextId::of(&format!("\0text gone {:p}", self as *const ShaderText)),
        }
    }

    /// The text, or `None` once released; a text evicted for the bound is
    /// made again here, on the calling thread, and held again.
    pub fn text(&self) -> Option<Arc<str>> {
        match &*self.slot() {
            Slot::Held(text) => return Some(Arc::clone(text)),
            Slot::Released => return None,
            Slot::Evicted => {}
        }
        // Made with the lock free: two threads may both make it, the
        // first to store it wins.
        let rebuild = self.rebuild_lock().clone();
        let made = rebuild.and_then(|rebuild| rebuild());
        let made: Option<Arc<str>> = made
            .filter(|text| {
                text.len() == self.len && self.id.get().map_or(true, |id| *id == TextId::of(text))
            })
            .map(Into::into);
        let Some(made) = made else {
            LOST.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        REBUILT.fetch_add(1, Ordering::Relaxed);
        let mut slot = self.slot();
        match &*slot {
            Slot::Held(text) => return Some(Arc::clone(text)),
            Slot::Released => return Some(made),
            Slot::Evicted => {}
        }
        LIVE.fetch_add(self.len, Ordering::Relaxed);
        *slot = Slot::Held(Arc::clone(&made));
        drop(slot);
        self.admit();
        Some(made)
    }

    /// The text if it is held now: `None` once released or while evicted,
    /// as it is never made again here (step 67.13: a caller that only
    /// reads its kind does not lower it again for that).
    pub fn held(&self) -> Option<Arc<str>> {
        match &*self.slot() {
            Slot::Held(text) => Some(Arc::clone(text)),
            Slot::Evicted | Slot::Released => None,
        }
    }

    /// Drops the text, its id and length kept, for good: it is not made
    /// again, so its rebuild goes too. Uncounted from
    /// [`shader_text_bytes`] once, however often it is called.
    pub fn release(&self) {
        self.id();
        drop(self.rebuild_lock().take());
        let was = std::mem::replace(&mut *self.slot(), Slot::Released);
        if matches!(was, Slot::Held(_)) {
            LIVE.fetch_sub(self.len, Ordering::Relaxed);
        }
    }

    /// Drops a held text for the bound, to be made again when asked for.
    fn evict(&self) -> usize {
        let mut slot = self.slot();
        if !matches!(*slot, Slot::Held(_)) {
            return 0;
        }
        let text = std::mem::replace(&mut *slot, Slot::Evicted);
        drop(slot);
        LIVE.fetch_sub(self.len, Ordering::Relaxed);
        EVICTED.fetch_add(1, Ordering::Relaxed);
        drop(text);
        self.len
    }

    /// Enters a rebuildable text as the newest in [`HELD`], then evicts
    /// the oldest others while the texts held are over its bound.
    fn admit(&self) {
        let Some(bound) = self.bound else {
            return;
        };
        let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
        while held.front().is_some_and(|text| text.strong_count() == 0) {
            held.pop_front();
        }
        held.push_back(self.me.clone());
        // Each entry is visited at most once, so the loop ends even when
        // texts that cannot be evicted keep the count over the bound.
        for _ in 0..held.len() {
            if shader_text_bytes() <= bound {
                break;
            }
            let Some(oldest) = held.pop_front() else {
                break;
            };
            if oldest.ptr_eq(&self.me) {
                held.push_back(oldest);
                continue;
            }
            if let Some(oldest) = oldest.upgrade() {
                oldest.evict();
            }
        }
    }

    /// The text's slot, also after a panic poisoned it: a take or a clone
    /// leaves it whole.
    fn slot(&self) -> MutexGuard<'_, Slot> {
        self.text.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The text's rebuild, as [`slot`](Self::slot) is read.
    fn rebuild_lock(&self) -> MutexGuard<'_, Option<Rebuild>> {
        self.rebuild.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Drops every rebuildable text held, as the bound would, to be made again
/// when asked for: what the RAM cap sheds (§12.4 step 67.8). Returns the
/// bytes of text dropped.
pub fn shed() -> usize {
    let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
    held.drain(..)
        .filter_map(|text| text.upgrade())
        .map(|text| text.evict())
        .sum()
}

impl Drop for ShaderText {
    fn drop(&mut self) {
        let slot = self.text.get_mut().unwrap_or_else(PoisonError::into_inner);
        if matches!(slot, Slot::Held(_)) {
            LIVE.fetch_sub(self.len, Ordering::Relaxed);
        }
    }
}

/// Two texts are equal when their contents are.
impl PartialEq for ShaderText {
    fn eq(&self, other: &ShaderText) -> bool {
        self.len == other.len && self.id() == other.id()
    }
}

impl Eq for ShaderText {}

impl fmt::Debug for ShaderText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = match *self.slot() {
            Slot::Held(_) => "held",
            Slot::Evicted => "evicted",
            Slot::Released => "released",
        };
        f.debug_struct("ShaderText")
            .field("len", &self.len)
            .field("text", &state)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A text far longer than any other test's, so the live count's change
    /// can be read while other tests make small texts.
    const LONG: usize = 1 << 20;
    /// Room for other tests' texts meanwhile.
    const NOISE: usize = 1 << 16;
    /// The tests here that read the count, one at a time.
    static COUNTING: Mutex<()> = Mutex::new(());

    /// Whether the count fell by about `bytes` since `before`.
    fn fell_by(before: usize, bytes: usize) -> bool {
        let now = shader_text_bytes();
        now + bytes <= before + NOISE && now + bytes + NOISE >= before
    }

    #[test]
    fn texts_of_the_same_content_share_an_id() {
        let (a, b, c) = (
            ShaderText::new("main"),
            ShaderText::new("main"),
            ShaderText::new("mainx"),
        );
        assert_eq!(a.id(), b.id());
        assert_ne!(a.id(), c.id());
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.id(), TextId::of("main"));
    }

    #[test]
    fn a_release_drops_the_text_once_and_keeps_its_id_and_length() {
        let _one = COUNTING.lock().unwrap_or_else(PoisonError::into_inner);
        let content = "x".repeat(LONG);
        let before = shader_text_bytes();
        let text = ShaderText::new(content.as_str());
        assert!(fell_by(before + LONG, 0), "counted when made");
        // Released before any id was asked for: the id is still the text's.
        text.release();
        assert!(text.text().is_none());
        assert_eq!((text.id(), text.len()), (TextId::of(&content), LONG));
        assert!(fell_by(before + LONG, LONG));
        // A second release and the drop uncount nothing more.
        text.release();
        drop(text);
        assert!(fell_by(before + LONG, LONG));
    }

    #[test]
    fn an_unreleased_text_is_uncounted_when_dropped() {
        let _one = COUNTING.lock().unwrap_or_else(PoisonError::into_inner);
        let before = shader_text_bytes();
        let text = ShaderText::new("y".repeat(LONG));
        let shared = text.text().unwrap();
        drop(text);
        assert!(fell_by(before, 0), "uncounted at the drop");
        // A handle taken before still reads it.
        assert_eq!(shared.len(), LONG);
    }

    #[test]
    fn the_empty_text_has_an_id() {
        let text = ShaderText::new("");
        assert!(text.is_empty());
        assert_eq!(text.id(), TextId::of(""));
        text.release();
        assert!(text.text().is_none());
    }

    /// A rebuildable text of `LONG` copies of `c`, kept under `bound`,
    /// whose rebuild counts into `made` and gives `again`.
    fn rebuildable(
        c: char,
        bound: usize,
        made: &Arc<AtomicU64>,
        again: Option<String>,
    ) -> Arc<ShaderText> {
        let made = Arc::clone(made);
        let rebuild: Rebuild = Arc::new(move || {
            made.fetch_add(1, Ordering::Relaxed);
            again.clone()
        });
        ShaderText::rebuildable(c.to_string().repeat(LONG), rebuild, bound)
    }

    /// Whether `text` holds its text now, without making it again.
    fn held(text: &ShaderText) -> bool {
        text.held().is_some()
    }

    #[test]
    fn past_the_bound_the_oldest_text_is_dropped_and_made_again_when_asked_for() {
        let _one = COUNTING.lock().unwrap_or_else(PoisonError::into_inner);
        let made = Arc::new(AtomicU64::new(0));
        let before = text_counts();
        // Room for one long text and a half.
        let bound = shader_text_bytes() + LONG + LONG / 2;
        let a = rebuildable('a', bound, &made, Some("a".repeat(LONG)));
        let id = a.id();
        assert!(held(&a));
        let b = rebuildable('b', bound, &made, Some("b".repeat(LONG)));
        assert!(!held(&a) && held(&b), "the oldest went for the newest");
        assert!(fell_by(before.live + 2 * LONG, LONG));
        assert_eq!(made.load(Ordering::Relaxed), 0);
        // Asked for again: made again, the same text, and now the newest.
        assert_eq!(a.text().as_deref(), Some("a".repeat(LONG).as_str()));
        assert_eq!((a.id(), made.load(Ordering::Relaxed)), (id, 1));
        assert!(held(&a) && !held(&b));
        let after = text_counts();
        assert!(after.evicted >= before.evicted + 2 && after.rebuilt > before.rebuilt);
        // A released text is not made again.
        a.release();
        assert!(a.text().is_none());
        assert_eq!(made.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn the_newest_text_is_kept_even_alone_above_the_bound() {
        let _one = COUNTING.lock().unwrap_or_else(PoisonError::into_inner);
        let made = Arc::new(AtomicU64::new(0));
        let text = rebuildable('n', 0, &made, None);
        assert!(held(&text));
        // Made again it is the newest again, and kept.
        drop(text);
        let unbuilt = ShaderText::new("z".repeat(LONG));
        let kept = rebuildable('k', 0, &made, None);
        assert!(
            held(&kept),
            "a text with no rebuild is not evicted, and the loop ends"
        );
        assert!(unbuilt.text().is_some());
    }

    #[test]
    fn a_release_drops_the_rebuild_and_the_code_it_keeps() {
        let _one = COUNTING.lock().unwrap_or_else(PoisonError::into_inner);
        let code = Arc::new(KeptCode::new(&[7; LONG]));
        let before = text_counts();
        let kept = Arc::clone(&code);
        let rebuild: Rebuild = Arc::new(move || Some(kept.bytes().len().to_string()));
        let text = ShaderText::rebuildable("t".repeat(LONG), rebuild, usize::MAX);
        drop(code);
        assert_eq!(
            text_counts().code_bytes,
            before.code_bytes,
            "the rebuild holds it"
        );
        text.release();
        let after = text_counts();
        // No other test here keeps code, so the counts are exact.
        assert_eq!(after.code_bytes + LONG, before.code_bytes, "{after:?}");
        assert_eq!(after.code_kept + 1, before.code_kept);
    }

    #[test]
    fn a_shed_drops_every_rebuildable_text_and_keeps_the_others() {
        let _one = COUNTING.lock().unwrap_or_else(PoisonError::into_inner);
        let made = Arc::new(AtomicU64::new(0));
        let kept = ShaderText::new("s".repeat(LONG));
        let a = rebuildable('p', usize::MAX, &made, Some("p".repeat(LONG)));
        let b = rebuildable('q', usize::MAX, &made, Some("q".repeat(LONG)));
        let failing = rebuildable('r', usize::MAX, &Arc::default(), None);
        let before = text_counts();
        assert!(shed() >= 3 * LONG);
        assert!(!held(&a) && !held(&b) && !held(&failing) && held(&kept));
        assert!(fell_by(before.live, 3 * LONG));
        assert!(text_counts().evicted >= before.evicted + 3);
        // A shed text whose rebuild fails is lost, and counted so.
        assert!(failing.text().is_none());
        assert!(text_counts().lost > before.lost);
        // Asked for again, it is made again and held again.
        assert_eq!(a.text().as_deref(), Some("p".repeat(LONG).as_str()));
        assert!(held(&a) && made.load(Ordering::Relaxed) == 1);
        assert!(text_counts().rebuilt > before.rebuilt);
    }

    #[test]
    fn a_text_that_cannot_be_made_again_or_comes_out_other_is_lost() {
        let _one = COUNTING.lock().unwrap_or_else(PoisonError::into_inner);
        let made = Arc::new(AtomicU64::new(0));
        let bound = shader_text_bytes() + LONG + LONG / 2;
        let none = rebuildable('x', bound, &made, None);
        let other = rebuildable('y', bound, &made, Some("Y".repeat(LONG)));
        let id = other.id();
        let _newest = rebuildable('w', bound, &made, None);
        assert!(!held(&none) && !held(&other));
        let lost = text_counts().lost;
        assert!(none.text().is_none());
        assert!(other.text().is_none(), "the same length, another text");
        assert!(text_counts().lost >= lost + 2);
        // The id asked for before stays; one never asked for is its own.
        assert_eq!(other.id(), id);
        assert_ne!(none.id(), other.id());
    }
}
