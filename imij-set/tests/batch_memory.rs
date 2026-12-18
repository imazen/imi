//! Batch index traversal streams page validation: peak memory tracks one
//! decoded page plus the matched output, never the level's decoded pages.

use imij::planes::SliceReader;
use imij_set::{EntryMetadata, Reader, Summary, Value, Writer};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;
// SAFETY: arithmetic is saturating-independent atomic accounting only; the
// system allocator performs every real allocation.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn measure<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let out = f();
    (out, PEAK.load(Ordering::Relaxed) - base)
}

#[test]
fn wide_batches_stream_leaf_validation() {
    // Full leaves (256 entries) with enough per-entry metadata that one
    // decoded leaf dominates the batch's transient memory. Packed index
    // pages keep the stored input tiny, so input bytes cannot explain the
    // peak: only decoded page retention can.
    let leaves = 20u64;
    let per_leaf = 256u64;
    let mut writer = Writer::new(Vec::new()).with_packed_index(true).unwrap();
    for key in 0..leaves * per_leaf {
        let mut metadata = EntryMetadata::default();
        metadata.set_filename(Some(format!("entries/item-{key:05}.imi")));
        metadata.insert(
            "description".into(),
            Value::Text("a repeatable metadata string widening each entry".into()),
        );
        writer
            .insert_with_metadata(
                key,
                8,
                0,
                Summary::default(),
                &metadata,
                &mut &[key as u8; 8][..],
            )
            .unwrap();
    }
    let bytes = writer.finish().unwrap().0;
    let mut reader = Reader::open(SliceReader::new(&bytes)).unwrap();

    // Narrow control: four keys inside the first leaf validate one leaf page.
    let narrow_keys = [1u64, 2, 3, 4];
    let (narrow, narrow_peak) = measure(|| reader.get_many(&narrow_keys).unwrap());
    assert!(narrow.iter().all(Option::is_some));

    // Wide batch: the same key count spread across sixteen distinct leaves.
    // Streaming validation peaks near the narrow control; materializing the
    // whole level would cost roughly sixteen times one leaf.
    let wide_keys: Vec<u64> = (0..16).map(|leaf| leaf * per_leaf + 1).collect();
    let (wide, wide_peak) = measure(|| reader.get_many(&wide_keys).unwrap());
    assert!(wide.iter().all(Option::is_some));
    assert!(
        wide_peak < narrow_peak * 3,
        "wide batch must stream leaf validation: narrow={narrow_peak} wide={wide_peak}"
    );
}
