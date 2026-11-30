//! Reads demand evidence (`voxel_path.wgsl` binding 11) back from the GPU a
//! few times a second and clears it, for `crate::demand` in the main world.
use super::*;
use crate::demand::{Evidence, TALLY_BYTES, TALLY_SLOTS};
use std::sync::atomic::{AtomicU8, Ordering};

/// How often the tally is read back and cleared.
const PERIOD: Duration = Duration::from_millis(250);

#[derive(Default)]
pub(super) struct EvidenceReadback {
    /// The mapping in flight: its buffer and 0 pending, 1 mapped, 2 failed.
    pending: Option<(Buffer, Arc<AtomicU8>)>,
    free: Option<Buffer>,
    last: Option<Instant>,
    /// Demand was turned off: what the tally and a readback in flight hold
    /// predates it.
    stopped: bool,
}

impl EvidenceReadback {
    /// Demand is off: the next [`Self::collect`] starts from a cleared tally.
    pub(super) fn stop(&mut self) {
        self.stopped = true;
    }

    /// Delivers a finished readback to `out`, and starts the next one in
    /// `encoder` when the period has passed: copy the tally, then clear it.
    pub(super) fn collect(
        &mut self,
        device: &RenderDevice,
        encoder: &mut wgpu::CommandEncoder,
        tally: &Buffer,
        out: &Mutex<Vec<Evidence>>,
    ) {
        if std::mem::take(&mut self.stopped) {
            self.pending = None;
            encoder.clear_buffer(tally, 0, Some(TALLY_BYTES as u64));
        }
        if let Some((buffer, ready)) = &self.pending {
            match ready.load(Ordering::Acquire) {
                0 => return,
                1 => {
                    let evidence = {
                        let bytes = buffer
                            .slice(..TALLY_BYTES as u64)
                            .get_mapped_range()
                            .expect("the buffer is mapped once map_async completes");
                        decode(&bytes)
                    };
                    buffer.unmap();
                    out.lock().unwrap().push(evidence);
                    self.free = Some(buffer.clone());
                }
                _ => warn_once!("Voxel GI: a demand evidence readback failed to map"),
            }
            self.pending = None;
        }
        if self.last.is_some_and(|last| last.elapsed() < PERIOD) {
            return;
        }
        self.last = Some(Instant::now());
        let buffer = self.free.take().unwrap_or_else(|| {
            device.create_buffer(&BufferDescriptor {
                label: Some("GI demand evidence readback"),
                size: TALLY_BYTES as u64,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        encoder.copy_buffer_to_buffer(tally, 0, &buffer, 0, TALLY_BYTES as u64);
        encoder.clear_buffer(tally, 0, Some(TALLY_BYTES as u64));
        let ready = Arc::new(AtomicU8::new(0));
        let flag = ready.clone();
        encoder.map_buffer_on_submit(
            &buffer,
            wgpu::MapMode::Read,
            ..TALLY_BYTES as u64,
            move |result| {
                flag.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
            },
        );
        self.pending = Some((buffer, ready));
    }
}

fn decode(bytes: &[u8]) -> Evidence {
    let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    Evidence {
        paths: word(1),
        corners: word(2),
        pages: (0..TALLY_SLOTS)
            .map(|slot| 4 + slot * 8)
            .filter(|&base| word(base) != 0)
            .map(|base| {
                let heading = IVec3::new(
                    word(base + 3) as i32,
                    word(base + 4) as i32,
                    word(base + 5) as i32,
                );
                (word(base), word(base + 1), word(base + 2), heading)
            })
            .collect(),
    }
}
