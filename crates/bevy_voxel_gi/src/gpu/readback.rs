//! Owned asynchronous snapshots. A mapping, its staging allocation, and the
//! submitted job travel together; a later dispatch cannot overwrite them.
use super::*;
use std::ops::Range;

pub(crate) struct Readback {
    pub(super) buffer: UploadBuffer,
    #[cfg(test)]
    pub(super) submission: wgpu::SubmissionIndex,
    // Mutex supplies Sync for Bevy resource ownership, but the worker owns the
    // snapshot exclusively and accesses the receiver with get_mut, never locks.
    pub(super) completion: std::sync::Mutex<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    pub(super) submitted: Instant,
    pub(super) layout: ReadbackLayout,
    pub(super) samples: u32,
    pub(super) prepare_ms: f32,
    pub(super) ready: bool,
}

/// Byte ranges of a batch's readback, in order: the CPU's faces, then (with
/// GPU picks) the statistics-mirror count (one uint4) and records and the
/// pick records, then the timed passes' timestamps. Picked faces' statistics
/// are not read back: the mirror catches up with them under a fixed budget.
pub(super) struct ReadbackLayout {
    pub(super) faces: Range<usize>,
    /// Where the statistics mirror's record count is.
    pub(super) mirror_count: usize,
    pub(super) mirror: Range<usize>,
    pub(super) mirror_records: u32,
    pub(super) picks: Range<usize>,
    pub(super) timestamps: Range<usize>,
}

impl ReadbackLayout {
    pub(super) fn new(cpu_faces: usize, picks: u32, mirror_budget: u32, timed_passes: u32) -> Self {
        let faces = 0..cpu_faces * RESULT_BYTES;
        let (mirror_records, mirror_start) = if picks > 0 {
            (mirror_budget.max(1), faces.end + 16)
        } else {
            (0, faces.end)
        };
        let mirror =
            mirror_start..mirror_start + mirror_records as usize * resident::MIRROR_RECORD_BYTES;
        let picks = mirror.end..mirror.end + picks as usize * 16;
        let timestamps = picks.end..picks.end + timed_passes as usize * 16;
        Self {
            mirror_count: faces.end,
            faces,
            mirror,
            mirror_records,
            picks,
            timestamps,
        }
    }
}

impl Readback {
    pub(super) fn poll(&mut self, device: &RenderDevice) -> Result<bool, String> {
        if self.ready {
            return Ok(true);
        }
        device
            .poll(wgpu::PollType::Poll)
            .map_err(|error| error.to_string())?;
        match self
            .completion
            .get_mut()
            .map_err(|error| error.to_string())?
            .try_recv()
        {
            Ok(result) => {
                result.map_err(|error| error.to_string())?;
                self.ready = true;
                Ok(true)
            }
            Err(mpsc::TryRecvError::Empty) if self.submitted.elapsed() < Duration::from_secs(5) => {
                Ok(false)
            }
            Err(error) => Err(format!("GI snapshot mapping unavailable: {error}")),
        }
    }

    /// The independent reference/tests use the same submission and decoder,
    /// with an explicit worker-only wait. Runtime residency only calls poll.
    #[cfg(test)]
    pub(super) fn wait(&mut self, device: &RenderDevice) -> Result<(), String> {
        if self.poll(device)? {
            return Ok(());
        }
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(self.submission.clone()),
                timeout: Some(Duration::from_secs(5)),
            })
            .map_err(|error| error.to_string())?;
        self.completion
            .get_mut()
            .map_err(|error| error.to_string())?
            .recv_timeout(Duration::from_secs(1))
            .map_err(|error| error.to_string())?
            .map_err(|error| error.to_string())?;
        self.ready = true;
        Ok(())
    }
}
