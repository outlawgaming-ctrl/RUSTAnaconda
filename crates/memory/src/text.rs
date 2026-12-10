//! Shader text held once (docs/shader-draw-form.md §12.4 step 66): a draw
//! entry's HLSL is made by the api side, compiled by the host GPU side and
//! queued for a compile worker. Each holds the same [`ShaderText`] (or the
//! `Arc<str>` inside it) instead of a copy, the host keys what it compiled
//! by the text's SHA-256 ([`TextId`]), and the text is dropped once its
//! entry is compiled, its id and length kept.

use sha2::{Digest, Sha256};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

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

/// Bytes of text the [`ShaderText`]s hold now, for the `[measure] memory`
/// line: the draw entries nothing has compiled yet, and those compiling.
pub fn shader_text_bytes() -> usize {
    LIVE.load(Ordering::Relaxed)
}

/// One HLSL text, held once by everyone who needs it and dropped when its
/// entry is compiled ([`ShaderText::release`]).
pub struct ShaderText {
    len: usize,
    id: OnceLock<TextId>,
    /// The text until released; a compile worker's job may hold a clone a
    /// little longer.
    text: Mutex<Option<Arc<str>>>,
}

impl ShaderText {
    /// Holds `text`, counted in [`shader_text_bytes`].
    pub fn new(text: impl Into<Arc<str>>) -> ShaderText {
        let text: Arc<str> = text.into();
        LIVE.fetch_add(text.len(), Ordering::Relaxed);
        ShaderText {
            len: text.len(),
            id: OnceLock::new(),
            text: Mutex::new(Some(text)),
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
    /// asks for its entry, where the text is read anyway.
    pub fn id(&self) -> TextId {
        *self.id.get_or_init(|| {
            let text = self.held().clone();
            TextId::of(text.as_deref().expect("hashed before the text is released"))
        })
    }

    /// The text, or `None` once released.
    pub fn text(&self) -> Option<Arc<str>> {
        self.held().clone()
    }

    /// Drops the text, its id and length kept; uncounted from
    /// [`shader_text_bytes`] once, however often it is called.
    pub fn release(&self) {
        self.id();
        if self.held().take().is_some() {
            LIVE.fetch_sub(self.len, Ordering::Relaxed);
        }
    }

    /// The text's slot, also after a panic poisoned it: a take or a clone
    /// leaves it whole.
    fn held(&self) -> std::sync::MutexGuard<'_, Option<Arc<str>>> {
        self.text.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for ShaderText {
    fn drop(&mut self) {
        let text = self.text.get_mut().unwrap_or_else(PoisonError::into_inner);
        if text.take().is_some() {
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
        f.debug_struct("ShaderText")
            .field("len", &self.len)
            .field("released", &self.held().is_none())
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
}
