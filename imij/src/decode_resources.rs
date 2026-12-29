//! Admission and cancellation for serial slice and synchronous row decoding.
//!
//! A session shares cumulative input, metadata, unit and work limits across
//! sequential calls. Working bytes are a conservative capacity plan, excluding
//! compressed input, output, allocator overhead and thread stacks; not RSS.
//! [`DecodeSession::decode_reader`] applies it to streamed input; the plain
//! [`crate::decode_reader`], frame and indexed-plane APIs do not inherit it. Cancellation
//! or malformed entropy after reconstruction starts can leave partial output.

#[cfg(feature = "std")]
pub(crate) mod feed;
mod rows;
pub(crate) use rows::AdmittedRows;

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};
use core::ops::{Deref, DerefMut};
#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
use core::sync::atomic::AtomicU64;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::parse::limits::Admission;
use crate::{Error, ImageInfo, Limits};

pub(crate) const DEFAULT_METADATA_BYTES: usize = 16 << 20;

/// Limits for one serial request, possibly decoding multiple images.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct DecodePolicy {
    v4_profile: Option<crate::v4::CodingProfile>,
    structure_only: bool,
    bitmap_checks: bool,
    encoded_checks: bool,
    group_pixels: bool,
    tile_pixels: bool,
    required_scoped_check: Option<(crate::v4::CheckScope, u64)>,
    output: Limits,
    metadata_limits: crate::MetadataLimits,
    input: u64,
    header: u64,
    metadata: u64,
    chunks: u64,
    units: u64,
    work: u64,
    working: u64,
    threads: Option<usize>,
}

impl Default for DecodePolicy {
    fn default() -> Self {
        Self {
            v4_profile: None,
            structure_only: false,
            bitmap_checks: true,
            encoded_checks: true,
            group_pixels: true,
            tile_pixels: true,
            required_scoped_check: None,
            output: Limits::DEFAULT,
            metadata_limits: crate::MetadataLimits::default(),
            input: 1 << 30,
            header: 64 << 10,
            metadata: DEFAULT_METADATA_BYTES as u64,
            chunks: 65_536,
            units: 1_000_000,
            work: 8 << 30,
            working: 256 << 20,
            threads: None,
        }
    }
}

impl DecodePolicy {
    /// Enforce a V4 coding profile on the images this session reads.
    /// The default accepts every supported version and coding.
    pub fn with_v4_profile(mut self, profile: crate::v4::CodingProfile) -> Self {
        self.v4_profile = Some(profile);
        self
    }

    pub(crate) fn with_optional_v4_profile(
        mut self,
        profile: Option<crate::v4::CodingProfile>,
    ) -> Self {
        self.v4_profile = profile;
        self
    }

    /// Verify declared file, bitmap and V4 scoped checks by default.
    /// Disabling them retains format validation, wire-required checks, reference
    /// bindings and any caller-required V4 scope.
    pub fn with_integrity_checks(mut self, verify: bool) -> Self {
        self.output.verify_checksum = verify;
        self.bitmap_checks = verify;
        self.encoded_checks = verify;
        self.with_scoped_pixel_checks(verify, verify)
    }
    /// Select independent V4 pixel-check scopes. Both default to enabled.
    /// Disabling a scope keeps its framing/bounds checks, but does not establish
    /// pixel integrity for that scope. The encoded-object setting is independent.
    /// A caller-required scope stays enabled.
    pub fn with_scoped_pixel_checks(mut self, groups: bool, tiles: bool) -> Self {
        self.group_pixels = groups;
        self.tile_pixels = tiles;
        self
    }

    pub(crate) fn with_bitmap_checks(mut self, verify: bool) -> Self {
        self.bitmap_checks = verify;
        self
    }

    /// Require the given V4 scoped integrity suite at each decoded DATA setup.
    ///
    /// The setup must declare the suite in the selected scope and the build
    /// must support it. This enables verification of that scope even when
    /// selected off by [`Self::with_scoped_pixel_checks`]. A later call
    /// replaces the requirement. Other scopes retain their existing policy.
    ///
    /// Complete decode success verifies the required results for the decoded
    /// image. Rows and caller-owned output remain provisional until success.
    /// Inspection and partial reads do not certify unread data. An unkeyed
    /// checksum does not authenticate the source.
    pub fn with_required_scoped_check(
        mut self,
        scope: crate::v4::CheckScope,
        suite_id: u64,
    ) -> Self {
        self.required_scoped_check = Some((scope, suite_id));
        self
    }

    // Encoded-domain writers/upgrades parse tables without selecting pixel kernels.
    pub(crate) fn for_structure(mut self) -> Self {
        self.structure_only = true;
        self
    }

    pub(crate) fn output_limits(&self) -> Limits {
        self.output
    }
    pub(crate) fn check_probe(
        &self,
        info: &ImageInfo,
        header: usize,
        input: usize,
    ) -> Result<(), Error> {
        if header as u64 > self.header || input as u64 > self.input {
            return Err(Error::TooLarge);
        }
        crate::parse::limits::check_limits(info, &self.output)
    }

    pub(crate) fn cap_working(mut self, max: u64) -> Self {
        self.working = self.working.min(max);
        self
    }

    pub(crate) fn reserve_working(mut self, retained: u64) -> Result<Self, Error> {
        self.working = self.working.checked_sub(retained).ok_or(Error::TooLarge)?;
        Ok(self)
    }

    /// Output limits apply separately to each image, including caller-owned output.
    /// [`Limits::verify_checksum`] also sets whether a file checksum is verified.
    pub fn with_output_limits(mut self, limits: Limits) -> Self {
        self.output = limits;
        self
    }

    /// Cumulative supplied compressed bytes; failed calls retain prior charges.
    pub fn with_max_input_bytes(mut self, max: u64) -> Self {
        self.input = max;
        self
    }

    /// Maximum serialized fixed header bytes per image.
    pub fn with_max_header_bytes(mut self, max: u64) -> Self {
        self.header = max;
        self
    }

    /// Cumulative metadata payload allowance, including compressed expansion.
    pub fn with_max_metadata_bytes(mut self, max: u64) -> Self {
        self.metadata = max;
        self.metadata_limits = self.metadata_limits.with_max_metadata_bytes(max);
        if self.metadata_limits.max_single_chunk_bytes() > max {
            self.metadata_limits = self.metadata_limits.with_max_single_chunk_bytes(max);
        }
        self
    }

    /// Apply a [`crate::SecurityProfile`] preset for O(1) `HEADER_RESOURCE_HINT`
    /// admission and metadata/CBOR bomb limits.
    pub fn with_security_profile(self, profile: crate::SecurityProfile) -> Self {
        self.with_metadata_limits(profile.metadata_limits())
    }

    /// Apply explicit [`crate::MetadataLimits`] for O(1) `HEADER_RESOURCE_HINT`
    /// admission and per-chunk/CBOR bomb limits.
    pub fn with_metadata_limits(mut self, limits: crate::MetadataLimits) -> Self {
        self.metadata_limits = limits;
        self.metadata = limits.max_metadata_bytes();
        self
    }

    /// Current metadata bomb-protection limits.
    pub fn metadata_limits(&self) -> crate::MetadataLimits {
        self.metadata_limits
    }

    /// Cumulative outer chunks, including ignored ancillary records.
    pub fn with_max_chunks(mut self, max: u64) -> Self {
        self.chunks = max;
        self
    }

    /// Cumulative stripe/group records, including nested DC and alpha.
    pub fn with_max_units(mut self, max: u64) -> Self {
        self.units = max;
        self
    }

    /// Cumulative padded sample/table/byte work allowance, not CPU instructions.
    pub fn with_max_work_units(mut self, max: u64) -> Self {
        self.work = max;
        self
    }

    /// Maximum planned live codec capacity per call; output is separately limited.
    pub fn with_max_working_bytes(mut self, max: u64) -> Self {
        self.working = max;
        self
    }

    /// Maximum decode workers for whole-image decode entry points. `None`
    /// (default) uses up to 8 workers (capped by available parallelism and
    /// working-memory headroom); pass `1` to opt out to serial decoding.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads.max(1));
        self
    }

    /// Explicit worker override, if set (`None` uses the automatic 8-thread default).
    pub fn threads(&self) -> Option<usize> {
        self.threads
    }
}

/// Admission counters, including successfully charged portions of failed calls.
/// Open DATA may visit models twice; both actual parsing visits are charged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodeUsage {
    pub input_bytes: u64,
    pub chunks: u64,
    pub metadata_bytes: u64,
    pub units: u64,
    pub work_units: u64,
    pub peak_planned_working_bytes: u64,
}

/// Sequential decode request. `&mut self` excludes simultaneous use of a session.
/// Independent sessions have independent budgets; services must bound their count.
pub struct DecodeSession<C = fn() -> bool> {
    policy: DecodePolicy,
    cancel: Option<C>,
    hash_provider: Option<Arc<dyn crate::HashProvider>>,
    usage: Cell<DecodeUsage>,
    working: Cell<u64>,
    v4_input_admitted: Cell<usize>,
    // Complete-input plans reserve reconstruction work before publishing pixels.
    // Jobs consume this allowance; live-input jobs continue charging as they run.
    v4_work_credit: Cell<u64>,
    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    v4_worker_budget: Option<V4WorkerBudgetSlot>,
    // Lazily allocated only for V4 objects that can outlive their loader.
    retained: RefCell<Option<Arc<AtomicUsize>>>,
    // Lazily allocated reusable V4 decode scratch retained across sequential calls.
    v4_scratch: RefCell<Option<Box<crate::v4::decode::DecodeScratch>>>,
    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    v4_worker_scratches: RefCell<alloc::vec::Vec<crate::v4::decode::DecodeScratch>>,
}

#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
struct V4WorkerBudgetSlot {
    budget: Arc<V4WorkBudget>,
    credit: Cell<u64>,
    peak_working: Cell<u64>,
}

#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
impl Drop for V4WorkerBudgetSlot {
    fn drop(&mut self) {
        let rem = self.credit.get();
        if rem != 0 {
            self.budget.refund(rem);
        }
        let peak = self.peak_working.get();
        if peak != 0 {
            self.budget.record_peak_working(peak);
        }
    }
}

/// Panic- and error-safe borrow of a session's retained V4 parallel worker scratches.
#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
pub(crate) struct V4WorkerScratchGuard<'a, C> {
    session: &'a DecodeSession<C>,
    scratches: alloc::vec::Vec<crate::v4::decode::DecodeScratch>,
}

#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
impl<C> V4WorkerScratchGuard<'_, C> {
    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [crate::v4::decode::DecodeScratch] {
        &mut self.scratches
    }
}

#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
impl<C> Drop for V4WorkerScratchGuard<'_, C> {
    fn drop(&mut self) {
        let mut pool = self.session.v4_worker_scratches.borrow_mut();
        for mut s in self.scratches.drain(..) {
            s.release_charge();
            pool.push(s);
        }
    }
}

/// Panic- and error-safe borrow of a session's retained V4 decode scratch.
pub(crate) struct V4ScratchGuard<'a, C> {
    session: &'a DecodeSession<C>,
    scratch: Option<Box<crate::v4::decode::DecodeScratch>>,
}

impl<C> Deref for V4ScratchGuard<'_, C> {
    type Target = crate::v4::decode::DecodeScratch;
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.scratch.as_deref().unwrap()
    }
}

impl<C> DerefMut for V4ScratchGuard<'_, C> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.scratch.as_deref_mut().unwrap()
    }
}

impl<C> Drop for V4ScratchGuard<'_, C> {
    fn drop(&mut self) {
        if let Some(mut s) = self.scratch.take() {
            s.release_charge();
            let mut slot = self.session.v4_scratch.borrow_mut();
            if slot.is_none() {
                *slot = Some(s);
            }
        }
    }
}

// Workers draw from the same remaining work allowance. The count of queued
// groups does not affect admission, and no worker can overspend it.
#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
pub(crate) struct V4WorkBudget {
    limit: u64,
    spent: AtomicU64,
    peak_working: AtomicU64,
}

#[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
impl V4WorkBudget {
    fn charge_batched(&self, amount: u128) -> Result<u64, Error> {
        // Reserve a local work-unit chunk when ample headroom remains to avoid
        // bouncing this atomic cache line across cores on every group/block.
        // Under tight budgets fall back to exact unbatched charges so one worker
        // never starves another; unused credit is always refunded on Drop.
        const MAX_BATCH: u128 = 1 << 20;
        const BATCH_HEADROOM: u128 = 512 << 10;
        let mut spent = self.spent.load(Ordering::Relaxed);
        loop {
            let rem = u128::from(self.limit.saturating_sub(spent));
            if amount > rem {
                return Err(Error::TooLarge);
            }
            let grant = if rem >= BATCH_HEADROOM {
                (rem / 16).min(MAX_BATCH).max(amount)
            } else {
                amount
            };
            let total = add(spent, grant, self.limit)?;
            match self.spent.compare_exchange_weak(
                spent,
                total,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok((grant - amount) as u64),
                Err(actual) => spent = actual,
            }
        }
    }

    fn refund(&self, unused: u64) {
        self.spent.fetch_sub(unused, Ordering::Relaxed);
    }

    fn record_peak_working(&self, peak: u64) {
        self.peak_working.fetch_add(peak, Ordering::Relaxed);
    }
}

pub(crate) struct Inspection {
    pub info: ImageInfo,
    pub metadata: crate::Metadata,
    pub kind: crate::FrameKind,
    pub count: u64,
    pub loop_count: u32,
}

impl DecodeSession {
    pub fn new(policy: DecodePolicy) -> Self {
        Self::init(policy, None)
    }
}

impl<C: Fn() -> bool + Sync> DecodeSession<C> {
    /// Attach an external [`crate::HashProvider`] for verifying DI-only digest
    /// algorithms (`SHA-256`, `SHA-384`, `SHA-512`), overriding built-ins, or
    /// verifying extension suites (`suite_id >= 16`).
    pub fn with_hash_provider(mut self, provider: Arc<dyn crate::HashProvider>) -> Self {
        self.hash_provider = Some(provider);
        self
    }

    /// The external [`crate::HashProvider`] bound to this session, if any.
    pub fn hash_provider(&self) -> Option<&dyn crate::HashProvider> {
        self.hash_provider.as_deref()
    }

    #[cfg(any(
        feature = "encode",
        all(feature = "std", any(not(target_family = "wasm"), feature = "rayon"))
    ))]
    pub(crate) fn shared_hash_provider(&self) -> Option<Arc<dyn crate::HashProvider>> {
        self.hash_provider.clone()
    }

    pub(crate) fn with_optional_hash_provider(
        mut self,
        provider: Option<Arc<dyn crate::HashProvider>>,
    ) -> Self {
        self.hash_provider = provider;
        self
    }

    pub(crate) fn seed_v4_scratch(&self, scratch: Option<Box<crate::v4::decode::DecodeScratch>>) {
        if let Some(s) = scratch {
            *self.v4_scratch.borrow_mut() = Some(s);
        }
    }

    pub(crate) fn take_v4_scratch(&self) -> Option<Box<crate::v4::decode::DecodeScratch>> {
        self.v4_scratch.borrow_mut().take()
    }

    pub(crate) fn v4_scratch_guard(&self) -> V4ScratchGuard<'_, C> {
        let scratch = self
            .v4_scratch
            .borrow_mut()
            .take()
            .unwrap_or_else(|| Box::new(crate::v4::decode::DecodeScratch::default()));
        V4ScratchGuard {
            session: self,
            scratch: Some(scratch),
        }
    }

    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    pub(crate) fn v4_worker_scratches(&self, count: usize) -> V4WorkerScratchGuard<'_, C> {
        let mut pool = self.v4_worker_scratches.borrow_mut();
        let mut scratches = alloc::vec::Vec::with_capacity(count);
        while scratches.len() < count {
            scratches.push(pool.pop().unwrap_or_default());
        }
        V4WorkerScratchGuard {
            session: self,
            scratches,
        }
    }

    pub(crate) fn output_limits(&self) -> Limits {
        self.policy.output
    }

    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    pub(crate) fn effective_threads(&self) -> usize {
        self.policy
            .threads
            .unwrap_or_else(crate::v4::decode::default_threads)
    }

    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    pub(crate) fn auto_threads(&self) -> bool {
        self.policy.threads.is_none()
    }

    pub(crate) fn v4_profile(&self) -> Option<crate::v4::CodingProfile> {
        self.policy.v4_profile
    }

    pub(crate) fn check_coding_profile(&self, header: &crate::Header) -> Result<(), Error> {
        self.policy
            .v4_profile
            .map_or(Ok(()), |p| p.check_header(header))
    }
    pub(crate) fn resume(policy: DecodePolicy, usage: DecodeUsage, cancel: C) -> Self {
        let session = Self::with_cancel(policy, cancel);
        session.usage.set(usage);
        session
    }

    pub(crate) fn admit_input(&self, data: &[u8]) -> Result<(), Error> {
        self.begin(data)
    }

    pub(crate) fn admission(&self) -> impl Admission + '_ {
        RequestAdmission {
            session: self,
            profile: ExecutionProfile::Serial,
        }
    }

    pub(crate) fn v4_required_scoped_check(&self) -> Option<(crate::v4::CheckScope, u64)> {
        self.policy.required_scoped_check
    }

    pub(crate) fn v4_pixel_checks(&self, scope: crate::v4::CheckScope) -> bool {
        if self
            .v4_required_scoped_check()
            .is_some_and(|(required_scope, _)| required_scope == scope)
        {
            return true;
        }
        match scope {
            crate::v4::CheckScope::GroupPixels => self.policy.group_pixels,
            crate::v4::CheckScope::TilePixels => self.policy.tile_pixels,
            crate::v4::CheckScope::EncodedObject | crate::v4::CheckScope::EncodedTile => {
                self.policy.encoded_checks
            }
        }
    }

    pub(crate) fn verifies_bitmap_checks(&self) -> bool {
        self.policy.bitmap_checks
    }

    pub(crate) fn v4_decodes(&self) -> bool {
        !self.policy.structure_only
    }
    pub(crate) fn v4_models(&self) -> impl Admission + '_ {
        RequestAdmission {
            session: self,
            profile: ExecutionProfile::Models,
        }
    }

    // Geometric descriptor growth, admitting capacity and old/new coexistence.
    // Charge worst-case copy work so tiny-group files cannot hide quadratic
    // reallocation behind a per-record work allowance.
    pub(crate) fn v4_reserve<T>(
        &self,
        values: &mut Vec<T>,
        additional: usize,
    ) -> Result<(), Error> {
        let needed = values
            .len()
            .checked_add(additional)
            .ok_or(Error::TooLarge)?;
        let old = values.capacity();
        if needed <= old {
            return Ok(());
        }
        let capacity = needed.max(old.saturating_mul(2)).max(8);
        let bytes = capacity
            .checked_sub(old)
            .and_then(|n| n.checked_mul(core::mem::size_of::<T>()))
            .ok_or(Error::TooLarge)?;
        self.v4_models().hint(bytes)?;
        let _peak = self.v4_working(old as u128 * core::mem::size_of::<T>() as u128)?;
        self.adapter_work(values.len() as u128 * core::mem::size_of::<T>() as u128)?;
        values
            .try_reserve_exact(capacity - values.len())
            .map_err(|_| Error::TooLarge)
    }

    pub(crate) fn v4_model_scope(&self) -> V4ModelScope<'_, C> {
        V4ModelScope {
            session: self,
            base: self.working.get(),
            active: true,
        }
    }

    pub(crate) fn v4_header_limit(&self) -> u64 {
        self.policy.header
    }

    pub(crate) fn v4_check_input(&self, bytes: usize) -> Result<(), Error> {
        self.check()?;
        if self.v4_input_admitted.get() != 0 {
            return Ok(());
        }
        add(
            self.usage.get().input_bytes,
            bytes as u128,
            self.policy.input,
        )
        .map(|_| ())
    }

    pub(crate) fn v4_verify_mode(&self) -> crate::checksum::Verify {
        if self.policy.output.verify_checksum {
            crate::checksum::Verify::Defer
        } else {
            crate::checksum::Verify::Off
        }
    }

    pub(crate) fn v4_precharged(&self) -> Result<V4AdmittedInput<'_, C>, Error> {
        self.v4_input_admitted.set(
            self.v4_input_admitted
                .get()
                .checked_add(1)
                .ok_or(Error::TooLarge)?,
        );
        Ok(V4AdmittedInput(self))
    }

    pub(crate) fn v4_working(&self, bytes: u128) -> Result<V4Working<'_, C>, Error> {
        self.check()?;
        self.memory(bytes)?;
        Ok(V4Working {
            session: self,
            bytes: bytes as u64,
        })
    }

    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    pub(crate) fn v4_available_working(&self) -> u64 {
        let retained = self
            .retained
            .borrow()
            .as_ref()
            .map_or(0, |n| n.load(Ordering::Relaxed)) as u64;
        self.policy
            .working
            .min(isize::MAX as u64)
            .saturating_sub(self.working.get())
            .saturating_sub(retained)
    }

    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    pub(crate) fn v4_available_work(&self) -> u64 {
        self.policy.work.saturating_sub(self.usage.get().work_units)
    }

    #[cfg(any(
        all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")),
        test
    ))]
    pub(crate) fn v4_worker_policy(
        &self,
        buffers: u128,
        workers: usize,
    ) -> Result<(DecodePolicy, u64), Error> {
        self.check()?;
        let retained = self
            .retained
            .borrow()
            .as_ref()
            .map_or(0, |n| n.load(Ordering::Relaxed)) as u64;
        let available = self
            .policy
            .working
            .min(isize::MAX as u64)
            .checked_sub(self.working.get())
            .and_then(|n| n.checked_sub(retained))
            .ok_or(Error::TooLarge)?;
        let scratch = u128::from(available)
            .checked_sub(buffers)
            .ok_or(Error::TooLarge)?;
        let count = u64::try_from(workers).map_err(|_| Error::TooLarge)?;
        if count == 0 {
            return Err(Error::InvalidInput("V4 worker count"));
        }
        let policy = self
            .policy
            .with_max_input_bytes(0)
            .with_max_working_bytes((scratch / u128::from(count)) as u64)
            .with_max_work_units(self.policy.work.saturating_sub(self.usage.get().work_units));
        // Each worker's hard limit partitions `available - buffers`, so total
        // live working memory can never exceed `available`. Charge `buffers`
        // directly now and fold actual per-worker peaks into
        // `peak_planned_working_bytes` when workers finish.
        Ok((policy, buffers as u64))
    }

    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    pub(crate) fn v4_work_budget(policy: DecodePolicy) -> Arc<V4WorkBudget> {
        Arc::new(V4WorkBudget {
            limit: policy.work,
            spent: AtomicU64::new(0),
            peak_working: AtomicU64::new(0),
        })
    }

    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    pub(crate) fn v4_worker(policy: DecodePolicy, cancel: C, budget: &Arc<V4WorkBudget>) -> Self {
        let mut worker = Self::with_cancel(policy, cancel);
        worker.v4_worker_budget = Some(V4WorkerBudgetSlot {
            budget: Arc::clone(budget),
            credit: Cell::new(0),
            peak_working: Cell::new(0),
        });
        worker
    }

    #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
    pub(crate) fn v4_charge_workers(&self, budget: &V4WorkBudget) -> Result<(), Error> {
        let worker_peak = budget.peak_working.load(Ordering::Relaxed);
        if worker_peak != 0 {
            let retained = self
                .retained
                .borrow()
                .as_ref()
                .map_or(0, |n| n.load(Ordering::Relaxed)) as u64;
            let limit = self.policy.working.min(isize::MAX as u64);
            let total = self
                .working
                .get()
                .saturating_add(retained)
                .saturating_add(worker_peak)
                .min(limit);
            let mut usage = self.usage.get();
            usage.peak_planned_working_bytes = usage.peak_planned_working_bytes.max(total);
            self.usage.set(usage);
        }
        self.charge_work(u128::from(budget.spent.load(Ordering::Relaxed)))
    }

    pub(crate) fn v4_cancel(&self) -> Option<&C> {
        self.cancel.as_ref()
    }

    pub(crate) fn v4_restore(&self, state: V4Resume) -> Result<(), Error> {
        self.usage.set(state.usage);
        self.working.set(state.working);
        self.v4_work_credit.set(state.work_credit);
        *self.retained.borrow_mut() = state.retained;
        self.check()
    }

    pub(crate) fn v4_resume(&self) -> V4Resume {
        V4Resume {
            policy: self.policy,
            hash_provider: self.hash_provider.clone(),
            usage: self.usage.get(),
            working: self.working.get(),
            work_credit: self.v4_work_credit.get(),
            retained: self.retained.borrow().clone(),
        }
    }

    pub(crate) fn adapter_work(&self, bytes: u128) -> Result<(), Error> {
        self.work(bytes)
    }

    pub(crate) fn v4_reserve_work(&self, work: u128) -> Result<(), Error> {
        self.check()?;
        let credit = add(self.v4_work_credit.get(), work, u64::MAX)?;
        self.charge_work(work)?;
        self.v4_work_credit.set(credit);
        Ok(())
    }

    /// Charge a group's upfront and per-row work in a single budget update and
    /// return the previous credit cap so callers can trim unused per-row credit
    /// if the group exits early with an error.
    pub(crate) fn v4_charge_group_work(&self, upfront: u128, per_row: u128) -> Result<u64, Error> {
        let total = upfront.checked_add(per_row).ok_or(Error::TooLarge)?;
        self.work(total)?;
        let cap = self.v4_work_credit.get();
        let credit = add(cap, per_row, u64::MAX)?;
        self.v4_work_credit.set(credit);
        Ok(cap)
    }

    /// Trim any unspent per-row group credit left over after an early error.
    pub(crate) fn v4_trim_work_credit(&self, cap: u64) {
        if self.v4_work_credit.get() > cap {
            self.v4_work_credit.set(cap);
        }
    }

    /// V4 framed-object input, charged once when delivered by its object reader.
    /// This does not reset the request or refund failed/corrupt objects.
    pub(crate) fn v4_object(&self, bytes: usize, unit: bool) -> Result<(), Error> {
        self.v4_input(bytes)?;
        self.v4_object_admitted(bytes, unit)
    }

    pub(crate) fn v4_object_admitted(&self, bytes: usize, unit: bool) -> Result<(), Error> {
        let mut usage = self.usage.get();
        if unit {
            usage.units = add(usage.units, 1, self.policy.units)?;
        }
        self.usage.set(usage);
        self.work(bytes as u128 + 1)
    }

    pub(crate) fn v4_input(&self, bytes: usize) -> Result<(), Error> {
        self.check()?;
        if self.v4_input_admitted.get() != 0 {
            return Ok(());
        }
        let mut usage = self.usage.get();
        usage.input_bytes = add(usage.input_bytes, bytes as u128, self.policy.input)?;
        self.usage.set(usage);
        Ok(())
    }

    pub(crate) fn v4_output(&self, info: &ImageInfo) -> Result<(), Error> {
        self.check()?;
        crate::parse::limits::check_limits(info, &self.policy.output)
    }
    /// Check a known whole-request lower bound without charging future input.
    /// Sequential readers can reject impossible group budgets from setup while
    /// retaining incremental accounting for objects that have actually arrived.
    #[cfg(feature = "std")]
    pub(crate) fn v4_check_units(&self, count: u64) -> Result<(), Error> {
        self.check()?;
        add(self.usage.get().units, u128::from(count), self.policy.units).map(|_| ())
    }

    pub(crate) fn v4_setup(&self, bytes: usize) -> Result<(), Error> {
        self.v4_input(bytes)?;
        self.work(bytes as u128 + 1)
    }

    pub(crate) fn v4_setup_admitted(&self, bytes: usize) -> Result<(), Error> {
        self.work(bytes as u128 + 1)
    }

    /// `cancel` returns true to stop. It is checked at parser and decode-unit
    /// boundaries, including rows of nested lossless images. Supported bitmap
    /// checksum verification also checks every 64 KiB and before success.
    /// No clock is required.
    pub fn with_cancel(policy: DecodePolicy, cancel: C) -> Self {
        Self::init(policy, Some(cancel))
    }

    fn init(policy: DecodePolicy, cancel: Option<C>) -> Self {
        Self {
            policy,
            cancel,
            hash_provider: None,
            usage: Cell::new(DecodeUsage::default()),
            working: Cell::new(0),
            v4_input_admitted: Cell::new(0),
            v4_work_credit: Cell::new(0),
            #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
            v4_worker_budget: None,
            retained: RefCell::new(None),
            v4_scratch: RefCell::new(None),
            #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
            v4_worker_scratches: RefCell::new(alloc::vec::Vec::new()),
        }
    }

    pub fn usage(&self) -> DecodeUsage {
        self.usage.get()
    }

    /// Reset cumulative usage counters while keeping retained decode scratch
    /// buffers warm for the next independent request.
    pub fn reset_usage(&mut self) {
        self.usage.set(DecodeUsage::default());
        self.working.set(0);
        self.v4_work_credit.set(0);
        self.v4_input_admitted.set(0);
    }

    fn begin(&self, data: &[u8]) -> Result<(), Error> {
        self.working.set(0);
        self.v4_work_credit.set(0);
        self.check()?;
        let mut usage = self.usage.get();
        usage.input_bytes = add(usage.input_bytes, data.len() as u128, self.policy.input)?;
        self.usage.set(usage);
        self.work(data.len() as u128)
    }

    /// Adapter metadata inspection uses the same pre-expansion admission as decode.
    pub(crate) fn inspect(
        &mut self,
        data: &[u8],
        keep: impl Fn([u8; 4]) -> Result<bool, Error>,
    ) -> Result<Inspection, Error> {
        self.begin(data)?;
        let f = {
            crate::parse::header::header_version(data)?;
            let _input = self.v4_precharged()?;
            crate::v4::file::parse_file(data, self)?
        };
        let (kind, loop_count, count, _) = crate::frames::sequence_control(&f)?;
        let mut meta = crate::Metadata {
            orientation: f.header.orientation,
            resource_hint: f.header.resource_hint,
            ..Default::default()
        };
        for &(tag, payload) in &f.metadata {
            self.check()?;
            let logical = if tag == *b"mCMP" {
                payload
                    .get(..4)
                    .ok_or(Error::Corrupt("short compressed metadata"))?
                    .try_into()
                    .unwrap()
            } else {
                tag
            };
            if keep(logical)? {
                crate::container::keep_metadata_with_limits(
                    &mut meta,
                    tag,
                    payload,
                    Some(self.policy.metadata_limits),
                )?;
            }
        }
        self.check()?;
        Ok(Inspection {
            info: f.header.info,
            metadata: meta,
            kind,
            count,
            loop_count,
        })
    }

    /// Parse headers and metadata without decoding primary pixels, verifying
    /// any outer `cSUM` under this session's policy and [`crate::HashProvider`].
    pub fn probe(&mut self, data: &[u8]) -> Result<(ImageInfo, crate::Metadata), crate::At<Error>> {
        self.probe_raw(data).map_err(|error| error.traced())
    }

    pub(crate) fn probe_raw(&mut self, data: &[u8]) -> Result<(ImageInfo, crate::Metadata), Error> {
        let insp = self.inspect(data, |_| Ok(true))?;
        Ok((insp.info, insp.metadata))
    }

    /// Decode primary pixels into a new tightly packed, native-endian buffer.
    pub fn decode(&mut self, data: &[u8]) -> Result<(ImageInfo, Vec<u8>), crate::At<Error>> {
        self.decode_raw(data).map_err(|error| error.traced())
    }

    pub(crate) fn decode_raw(&mut self, data: &[u8]) -> Result<(ImageInfo, Vec<u8>), Error> {
        self.begin(data)?;
        crate::parse::header::header_version(data)?;
        let _input = self.v4_precharged()?;
        crate::v4::decode::allocating(data, self)
    }

    /// Decode primary pixels and return all parsed metadata in a single pass
    /// (one container parse, one `cSUM`/`pSUM` check, one pixel decode).
    ///
    /// Pair with [`crate::image_digests_from_decoded`] to verify or sign a
    /// decoded image without parsing or decoding it a second time.
    pub fn decode_with_metadata(
        &mut self,
        data: &[u8],
    ) -> Result<(ImageInfo, Vec<u8>, crate::Metadata), crate::At<Error>> {
        self.decode_with_metadata_raw(data)
            .map_err(|error| error.traced())
    }

    pub(crate) fn decode_with_metadata_raw(
        &mut self,
        data: &[u8],
    ) -> Result<(ImageInfo, Vec<u8>, crate::Metadata), Error> {
        self.begin(data)?;
        crate::parse::header::header_version(data)?;
        let _input = self.v4_precharged()?;
        crate::v4::decode::allocating_with_metadata(data, self)
    }

    /// Decode primary pixels into caller storage. Stride is in bytes. Budget
    /// admission completes before output mutation; later errors are not atomic.
    pub fn decode_into(
        &mut self,
        data: &[u8],
        out: &mut [u8],
        stride: usize,
    ) -> Result<ImageInfo, crate::At<Error>> {
        self.decode_into_raw(data, out, stride)
            .map_err(|error| error.traced())
    }

    pub(crate) fn decode_into_raw(
        &mut self,
        data: &[u8],
        out: &mut [u8],
        stride: usize,
    ) -> Result<ImageInfo, Error> {
        self.begin(data)?;
        crate::parse::header::header_version(data)?;
        let _input = self.v4_precharged()?;
        crate::v4::decode::into(data, out, stride, self).map(|(header, _)| header.info)
    }

    /// Decode primary pixels directly into caller storage using up to `threads`
    /// workers (`threads <= 1` runs serially directly into `out`, reusing this
    /// session's retained decode scratch without an intermediate row-band copy).
    /// Stride is in bytes.
    pub fn decode_into_threads(
        &mut self,
        data: &[u8],
        out: &mut [u8],
        stride: usize,
        threads: usize,
    ) -> Result<ImageInfo, crate::At<Error>> {
        self.decode_into_threads_raw(data, out, stride, threads)
            .map_err(|error| error.traced())
    }

    pub(crate) fn decode_into_threads_raw(
        &mut self,
        data: &[u8],
        out: &mut [u8],
        stride: usize,
        threads: usize,
    ) -> Result<ImageInfo, Error> {
        self.begin(data)?;
        crate::parse::header::header_version(data)?;
        let _input = self.v4_precharged()?;
        crate::v4::decode::run(data, out, stride, self, None, threads.max(1))
            .map(|(header, _)| header.info)
    }

    /// [`Self::decode_into`] reporting each lossless unit to a live `pulse`.
    pub(crate) fn decode_into_observed(
        &mut self,
        data: &[u8],
        out: &mut [u8],
        stride: usize,
        pulse: &dyn how_far::Pulse,
    ) -> Result<ImageInfo, Error> {
        self.begin(data)?;
        crate::parse::header::header_version(data)?;
        pulse.check().map_err(|_| Error::Cancelled)?;
        let _input = self.v4_precharged()?;
        crate::v4::decode::observed(data, out, stride, self, Some(pulse))
            .map(|(header, _)| header.info)
    }

    /// Decode primary pixels one tightly packed native-endian row at a time.
    /// `on_row` receives zero-based indices and only complete rows. Extra caller
    /// storage is untouched. Full image output limits still apply. The complete
    /// slice, including suffix chunks, is validated before the first callback.
    /// Callback errors or cancellation abort without refunding admitted work;
    /// the caller row may be partially written on a late error. Callback work
    /// and allocations belong to the application and are outside this policy.
    pub fn decode_rows<F>(
        &mut self,
        data: &[u8],
        row: &mut [u8],
        on_row: F,
    ) -> Result<ImageInfo, crate::At<Error>>
    where
        F: FnMut(&ImageInfo, u32, &[u8]) -> Result<(), Error>,
    {
        self.decode_rows_raw(data, row, on_row)
            .map_err(|error| error.traced())
    }

    pub(crate) fn decode_rows_raw<F>(
        &mut self,
        data: &[u8],
        row: &mut [u8],
        mut on_row: F,
    ) -> Result<ImageInfo, Error>
    where
        F: FnMut(&ImageInfo, u32, &[u8]) -> Result<(), Error>,
    {
        self.begin(data)?;
        crate::parse::header::header_version(data)?;
        let mut state = self.v4_row_state(alloc::borrow::Cow::Borrowed(data))?;
        let info = state.info().clone();
        let cancel = self.cancel.as_ref();
        let check = || {
            if cancel.is_some_and(|c| c()) {
                Err(Error::Cancelled)
            } else {
                Ok(())
            }
        };
        let result = (|| {
            for y in 0..info.height {
                if !state.next(row, &check)? {
                    return Err(Error::Corrupt("V4 primary image too short"));
                }
                on_row(&info, y, &row[..info.row_bytes()])?;
            }
            self.check()?;
            Ok(info)
        })();
        if let Some(usage) = state.usage() {
            self.usage.set(usage);
        }
        result
    }

    /// Decode a file streamed from `reader`, one tightly packed native-endian
    /// row at a time, under this session's policy. Returns the image info and
    /// metadata as [`crate::decode_reader`] does.
    ///
    /// Unlike the slice methods, input is charged as it is delivered: the
    /// call may consume at most the remaining cumulative input allowance, and
    /// the bytes it consumed stay charged when it fails. Headers, every
    /// chunk, retained metadata (after its bytes arrive), models, records
    /// and planned working memory are admitted from the parsed heads before
    /// the corresponding buffers grow; cancellation is checked at parser,
    /// stripe and row boundaries. Rows are delivered as they decode, so a
    /// later error can follow callbacks; trailing chunks are validated after
    /// the last row. The policy's output limits replace per-call [`Limits`].
    #[cfg(feature = "std")]
    pub fn decode_reader<R, F>(
        &mut self,
        reader: R,
        on_row: F,
    ) -> Result<(ImageInfo, crate::Metadata), crate::At<Error>>
    where
        R: std::io::Read,
        F: FnMut(&ImageInfo, u32, &[u8]) -> Result<(), Error>,
    {
        self.decode_reader_raw(reader, on_row)
            .map_err(|error| error.traced())
    }

    #[cfg(feature = "std")]
    pub(crate) fn decode_reader_raw<R, F>(
        &mut self,
        reader: R,
        mut on_row: F,
    ) -> Result<(ImageInfo, crate::Metadata), Error>
    where
        R: std::io::Read,
        F: FnMut(&ImageInfo, u32, &[u8]) -> Result<(), Error>,
    {
        self.decode_reader_rows(reader, &mut on_row)
    }

    #[cfg(feature = "std")]
    pub(crate) fn decode_reader_rows<R: std::io::Read>(
        &mut self,
        reader: R,
        on_row: &mut (impl crate::read::input::Rows + ?Sized),
    ) -> Result<(ImageInfo, crate::Metadata), Error> {
        self.working.set(0);
        self.check()?;
        let used = self.usage.get().input_bytes;
        let budget = self.policy.input.saturating_sub(used);
        let admission = RequestAdmission {
            session: &*self,
            profile: ExecutionProfile::Rows,
        };
        let (result, consumed) = crate::read::decode_reader_rows_with(
            reader,
            &self.policy.output,
            budget,
            &admission,
            on_row,
        );
        let mut usage = self.usage.get();
        usage.input_bytes = used.saturating_add(consumed);
        self.usage.set(usage);
        let charged = self.work(u128::from(consumed));
        let out = result?;
        charged?;
        Ok(out)
    }

    fn check(&self) -> Result<(), Error> {
        if self.cancel.as_ref().is_some_and(|cancel| cancel()) {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }

    fn memory(&self, bytes: u128) -> Result<(), Error> {
        let next = self.planned_memory(bytes)?;
        self.working.set(next);
        Ok(())
    }

    fn planned_memory(&self, bytes: u128) -> Result<u64, Error> {
        let retained = self
            .retained
            .borrow()
            .as_ref()
            .map_or(0, |n| n.load(Ordering::Relaxed)) as u64;
        let limit = self.policy.working.min(isize::MAX as u64);
        let next = add(self.working.get(), bytes, limit)?;
        let total = add(next, retained as u128, limit)?;
        let mut usage = self.usage.get();
        usage.peak_planned_working_bytes = usage.peak_planned_working_bytes.max(total);
        self.usage.set(usage);
        #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
        if let Some(slot) = &self.v4_worker_budget {
            slot.peak_working.set(slot.peak_working.get().max(total));
        }
        Ok(next)
    }

    fn work(&self, amount: u128) -> Result<(), Error> {
        self.check()?;
        let credit = u128::from(self.v4_work_credit.get());
        if amount <= credit {
            self.v4_work_credit.set((credit - amount) as u64);
            return Ok(());
        }
        self.v4_work_credit.set(0);
        self.charge_work(amount - credit)
    }

    fn charge_work(&self, amount: u128) -> Result<(), Error> {
        let mut usage = self.usage.get();
        usage.work_units = add(usage.work_units, amount, self.policy.work)?;
        #[cfg(all(feature = "std", any(not(target_family = "wasm"), feature = "rayon")))]
        if amount != 0
            && let Some(slot) = &self.v4_worker_budget
        {
            let bc = u128::from(slot.credit.get());
            if amount <= bc {
                slot.credit.set((bc - amount) as u64);
            } else {
                let extra = slot.budget.charge_batched(amount - bc)?;
                slot.credit.set(extra);
            }
        }
        self.usage.set(usage);
        Ok(())
    }
}

fn add(current: u64, amount: u128, limit: u64) -> Result<u64, Error> {
    let total = u128::from(current)
        .checked_add(amount)
        .ok_or(Error::TooLarge)?;
    if total > u128::from(limit) {
        return Err(Error::TooLarge);
    }
    Ok(total as u64)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExecutionProfile {
    Serial,
    Rows,
    Models,
}

/// Transfer the same live retained account across suspended row/feed calls.
/// Counter snapshots alone would forget capacity owned by queued models/jobs.
pub(crate) struct V4Resume {
    policy: DecodePolicy,
    hash_provider: Option<Arc<dyn crate::HashProvider>>,
    usage: DecodeUsage,
    working: u64,
    work_credit: u64,
    retained: Option<Arc<AtomicUsize>>,
}
impl V4Resume {
    pub(crate) fn for_structure(&mut self) {
        self.policy = self.policy.for_structure();
    }

    pub(crate) fn header_limit(&self) -> u64 {
        self.policy.header
    }
    pub(crate) fn nested_policy(&mut self, verify: bool, limits: Option<Limits>) {
        self.policy.output.verify_checksum = verify;
        if let Some(limits) = limits {
            self.policy.output.max_pixels = self.policy.output.max_pixels.min(limits.max_pixels);
            self.policy.output.max_bytes = self.policy.output.max_bytes.min(limits.max_bytes);
        }
    }
    pub(crate) fn session<C: Fn() -> bool + Sync>(&self, cancel: C) -> DecodeSession<C> {
        let mut session = DecodeSession::resume(self.policy, self.usage, cancel);
        session.hash_provider = self.hash_provider.clone();
        session.working.set(self.working);
        session.v4_work_credit.set(self.work_credit);
        *session.retained.borrow_mut() = self.retained.clone();
        session
    }
    /// A positional reader's next region has fresh work/input counters but
    /// shares capacity still owned by retained tables and index state.
    pub(crate) fn request<C: Fn() -> bool + Sync>(
        &self,
        mut policy: DecodePolicy,
        cancel: C,
    ) -> DecodeSession<C> {
        policy.v4_profile = self.policy.v4_profile;
        let mut session = DecodeSession::with_cancel(policy, cancel);
        session.hash_provider = self.hash_provider.clone();
        session.working.set(self.working);
        *session.retained.borrow_mut() = self.retained.clone();
        session
    }
    pub(crate) fn update<C: Fn() -> bool + Sync>(&mut self, session: &DecodeSession<C>) {
        self.usage = session.usage();
        self.retained = session.retained.borrow().clone();
        self.working = session.working.get();
        self.work_credit = session.v4_work_credit.get();
    }
    pub(crate) fn usage(&self) -> DecodeUsage {
        self.usage
    }
}

/// Temporary V4 working capacity; output and retained model tables are separate.
pub(crate) struct V4Working<'s, C> {
    session: &'s DecodeSession<C>,
    bytes: u64,
}

impl<C: Fn() -> bool + Sync> V4Working<'_, C> {
    pub(crate) fn retain(mut self) -> Result<V4Retained, Error> {
        self.session.check()?;
        let bytes = usize::try_from(self.bytes).map_err(|_| Error::TooLarge)?;
        let account = if bytes == 0 {
            None
        } else {
            let mut retained = self.session.retained.borrow_mut();
            let account = retained.get_or_insert_with(|| Arc::new(AtomicUsize::new(0)));
            account.fetch_add(bytes, Ordering::Relaxed);
            Some(Arc::clone(account))
        };
        self.session.working.set(
            self.session
                .working
                .get()
                .checked_sub(self.bytes)
                .ok_or(Error::TooLarge)?,
        );
        self.bytes = 0;
        Ok(V4Retained { account, bytes })
    }
}

/// Model storage follows the final shared owner across workers. It contains
/// no borrow of the (single-threaded) decode session. Atomic pointer width is
/// sufficient because every working admission is bounded by isize::MAX.
#[derive(Default)]
pub(crate) struct V4Retained {
    account: Option<Arc<AtomicUsize>>,
    bytes: usize,
}

impl Drop for V4Retained {
    fn drop(&mut self) {
        if let Some(account) = &self.account {
            let previous = account.fetch_sub(self.bytes, Ordering::Relaxed);
            debug_assert!(previous >= self.bytes);
        }
    }
}

/// Reusable storage and its working-capacity reservation. The caller's shape
/// must cover every buffer that can stay allocated across calls for that key.
pub(crate) struct V4Scratch<T, K> {
    value: T,
    live: Option<(K, Option<V4Retained>)>,
}

impl<T: Default, K> Default for V4Scratch<T, K> {
    fn default() -> Self {
        Self {
            value: T::default(),
            live: None,
        }
    }
}

impl<T, K> V4Scratch<T, K> {
    pub(crate) fn value(&self) -> &T {
        &self.value
    }

    /// Release the active call's retained memory charge while keeping warm
    /// backing buffers intact for the next call with the same shape key.
    pub(crate) fn release_charge(&mut self) {
        if let Some((_, charge)) = &mut self.live {
            *charge = None;
        }
    }
}

impl<T: Default, K: PartialEq> V4Scratch<T, K> {
    pub(crate) fn prepare<C: Fn() -> bool + Sync>(
        &mut self,
        key: K,
        bytes: u128,
        session: &DecodeSession<C>,
    ) -> Result<&mut T, Error> {
        if let Some((old, charge)) = &mut self.live
            && *old == key
        {
            if charge.is_none() {
                match session.v4_working(bytes).and_then(V4Working::retain) {
                    Ok(retained) => *charge = Some(retained),
                    Err(err) => {
                        *self = Self::default();
                        return Err(err);
                    }
                }
            }
            return Ok(&mut self.value);
        }
        // Drop old buffers before refunding their charge or admitting a
        // different shape. Even on a failed decode all live buffers stay charged.
        *self = Self::default();
        self.live = Some((key, Some(session.v4_working(bytes)?.retain()?)));
        Ok(&mut self.value)
    }
}

/// Parsing scopes turn their admitted owned capacities into a movable charge.
/// Failed parses refund live capacity; actual input/work counters remain used.
pub(crate) struct V4ModelScope<'s, C> {
    session: &'s DecodeSession<C>,
    base: u64,
    active: bool,
}

impl<C> V4ModelScope<'_, C> {
    pub(crate) fn commit(mut self) -> Result<V4Retained, Error> {
        let bytes = usize::try_from(
            self.session
                .working
                .get()
                .checked_sub(self.base)
                .ok_or(Error::Corrupt("unbalanced V4 model admission"))?,
        )
        .map_err(|_| Error::TooLarge)?;
        let account = if bytes != 0 {
            let mut retained = self.session.retained.borrow_mut();
            let account = retained.get_or_insert_with(|| Arc::new(AtomicUsize::new(0)));
            account.fetch_add(bytes, Ordering::Relaxed);
            Some(Arc::clone(account))
        } else {
            None
        };
        self.session.working.set(self.base);
        self.active = false;
        Ok(V4Retained { account, bytes })
    }
}

impl<C> Drop for V4ModelScope<'_, C> {
    fn drop(&mut self) {
        if self.active {
            self.session.working.set(self.base);
        }
    }
}

impl<C> Drop for V4Working<'_, C> {
    fn drop(&mut self) {
        self.session
            .working
            .set(self.session.working.get() - self.bytes);
    }
}

struct RequestAdmission<'s, C> {
    session: &'s DecodeSession<C>,
    profile: ExecutionProfile,
}

impl<C: Fn() -> bool + Sync> Admission for RequestAdmission<'_, C> {
    fn decodes(&self) -> bool {
        self.session.v4_decodes()
    }

    fn verifies_bitmap_checks(&self) -> bool {
        self.session.verifies_bitmap_checks()
    }

    fn hash_provider(&self) -> Option<&dyn crate::HashProvider> {
        self.session.hash_provider()
    }

    fn v4_resume(&self) -> V4Resume {
        self.session.v4_resume()
    }
    fn v4_commit(&self, state: V4Resume) -> Result<(), Error> {
        self.session.v4_restore(state)
    }
    fn v4_cancel(&self) -> impl Fn() -> bool + Sync {
        let cancel = self.session.cancel.as_ref();
        move || cancel.is_some_and(|c| c())
    }

    fn check(&self) -> Result<(), Error> {
        self.session.check()
    }

    fn header(&self, info: &ImageInfo, bytes: usize) -> Result<(), Error> {
        self.check()?;
        if bytes as u64 > self.session.policy.header {
            return Err(Error::TooLarge);
        }
        if self.profile != ExecutionProfile::Models {
            crate::parse::limits::check_limits(info, &self.session.policy.output)?;
        }
        self.session.memory(16 * 1024)
    }

    fn coding_profile(&self, header: &crate::Header) -> Result<(), Error> {
        self.session.check_coding_profile(header)
    }

    fn resource_hint(&self, hint: &crate::ResourceHint) -> Result<(), Error> {
        self.check()?;
        self.session.policy.metadata_limits.admit_hint(hint)?;
        if let Some(total) = hint.total_metadata_raw_bytes()
            && total > self.session.policy.metadata
        {
            return Err(Error::TooLarge);
        }
        if let Some(single) = hint.max_single_metadata_raw_bytes()
            && single > self.session.policy.metadata
        {
            return Err(Error::TooLarge);
        }
        Ok(())
    }

    fn metadata_limits(&self) -> Option<crate::MetadataLimits> {
        Some(self.session.policy.metadata_limits)
    }

    fn chunk_start(&self) -> Result<(), Error> {
        self.check()?;
        let mut usage = self.session.usage.get();
        usage.chunks = add(usage.chunks, 1, self.session.policy.chunks)?;
        self.session.usage.set(usage);
        // Borrowed lists/unknown chunk descriptors, including Vec growth.
        self.session.memory(128)
    }

    #[cfg(feature = "std")]
    fn metadata_buffer(&self, encoded: u64, retained: u128) -> Result<(), Error> {
        self.check()?;
        add(
            self.session.usage.get().metadata_bytes,
            retained,
            self.session.policy.metadata,
        )?;
        self.session
            .planned_memory(u128::from(encoded) + retained)
            .map(drop)
    }

    fn chunk(&self, tag: [u8; 4], payload: &[u8]) -> Result<(), Error> {
        self.check()?;
        if tag == *b"aNIM"
            && let Some(profile) = self.session.v4_profile()
        {
            profile.check_sequence()?;
        }
        let retained = match &tag {
            b"DATA" | b"uIDX" | b"pRVW" | b"aNIM" | b"fRAM" | b"pIPG" | b"pREC" | b"pIDX"
            | b"sLOC" | b"cSUM" | b"pSUM" => 0,
            b"mCMP" => {
                let packed = payload
                    .get(4..)
                    .ok_or(Error::Corrupt("short compressed metadata"))?;
                let unpacked = crate::metadata_pack::unpacked_len(packed)?;
                self.session
                    .policy
                    .metadata_limits
                    .check_expansion(packed.len(), unpacked)?;
                unpacked as u128
            }
            b"sMDT" => {
                if let Ok(Some((_, body))) = crate::science::wire::structured_head(payload)
                    && let Ok(unpacked) = crate::metadata_pack::unpacked_len(body)
                {
                    self.session
                        .policy
                        .metadata_limits
                        .check_expansion(body.len(), unpacked)?;
                    (unpacked as u128).max(payload.len() as u128)
                } else {
                    if (payload.len() as u64)
                        > self.session.policy.metadata_limits.max_single_chunk_bytes()
                    {
                        return Err(Error::TooLarge);
                    }
                    payload.len() as u128
                }
            }
            b"cATG" => {
                if payload.first() == Some(&1)
                    && let Some(body) = payload.get(2..)
                    && let Ok(unpacked) = crate::metadata_pack::unpacked_len(body)
                {
                    self.session
                        .policy
                        .metadata_limits
                        .check_expansion(body.len(), unpacked)?;
                    (unpacked as u128).max(payload.len() as u128)
                } else {
                    if (payload.len() as u64)
                        > self.session.policy.metadata_limits.max_single_chunk_bytes()
                    {
                        return Err(Error::TooLarge);
                    }
                    payload.len() as u128
                }
            }
            // Invalid gain-map parsing may temporarily copy before fallback.
            b"gMAP" => {
                if (payload.len() as u64)
                    > self.session.policy.metadata_limits.max_single_chunk_bytes()
                {
                    return Err(Error::TooLarge);
                }
                2 * payload.len() as u128
            }
            _ => {
                if (payload.len() as u64)
                    > self.session.policy.metadata_limits.max_single_chunk_bytes()
                {
                    return Err(Error::TooLarge);
                }
                payload.len() as u128
            }
        };
        let mut usage = self.session.usage.get();
        usage.metadata_bytes = add(usage.metadata_bytes, retained, self.session.policy.metadata)?;
        self.session.usage.set(usage);
        self.session.memory(retained)?;
        self.session.work(retained + 1)
    }

    fn model(&self) -> Result<(), Error> {
        self.check()?;
        self.session.memory(16 * 1024)
    }

    fn v4_model_bytes(&self, bytes: u128) -> Result<(), Error> {
        self.session.work(bytes)?;
        self.session.memory(bytes)
    }

    fn no_rans(&self, info: &ImageInfo, rows: usize, group: usize) -> Result<(), Error> {
        self.check()?;
        if self.profile == ExecutionProfile::Models {
            return Ok(());
        }
        let w = u128::from(info.width);
        let h = u128::from(info.height);
        let gw = if group == 0 { w } else { group as u128 };
        let groups = w.div_ceil(gw);
        let units = groups * h.div_ceil((rows as u128).min(h));
        self.session.memory(32 * units)?;
        self.session.units(units)?;
        self.session
            .work(w * h * (1 + info.bytes_per_pixel() as u128))
    }

    fn lossless(
        &self,
        info: &ImageInfo,
        layout: &crate::coding_layout::Layout,
        lanes: usize,
        rows: usize,
        group: usize,
        palette: bool,
    ) -> Result<(), Error> {
        let w = u128::from(info.width);
        let h = u128::from(info.height);
        let gw = if group == 0 { w } else { group as u128 };
        let groups = w.div_ceil(gw);
        let rows = (rows as u128).min(h);
        let units = groups * h.div_ceil(rows);
        let slots = layout.slot_channel.len() as u128;
        let physical = gw.div_ceil(lanes as u128) * 16;
        let sample = if layout.slot_bits.iter().all(|&b| b <= 16) {
            2
        } else {
            4
        };
        let lut: u128 = layout
            .maps
            .iter()
            .map(|m| {
                crate::v1::OutMap::lut_entries(m, info.sample.word_depth()) as u128
                    * size_of::<u32>() as u128
            })
            .sum();
        let models = slots + u128::from(palette);
        let tables = models * 24 * 1024 + lut;
        if self.profile == ExecutionProfile::Models {
            self.session.memory(tables)?;
            return self.session.work(models * 65536);
        }
        let state = crate::decoder_memory::lossless_state_bytes(
            physical,
            slots,
            sample,
            rows,
            palette,
            info.bytes_per_pixel() as u128,
            gw,
        )?;
        let states = if self.profile == ExecutionProfile::Rows {
            groups
        } else {
            1
        };
        let descriptors = 0u128;
        self.session
            .memory(tables + states * state + descriptors + 32 * units)?;
        self.session.units(units)?;
        self.session
            .work(physical * groups * h * (slots + 1) + models * 65536)
    }

    fn template(
        &self,
        info: &ImageInfo,
        layout: &crate::coding_layout::Layout,
        _lanes: usize,
        _rows: usize,
        group: usize,
        palette: bool,
    ) -> Result<(), Error> {
        if self.profile == ExecutionProfile::Models {
            self.session.memory(crate::template::TABLE_BYTES as u128)?;
            return self.session.work(65536);
        }
        let w = u128::from(info.width);
        let h = u128::from(info.height);
        let gw = if group == 0 { w } else { group as u128 };
        let groups = w.div_ceil(gw);
        let state = crate::decoder_memory::template_state_bytes(
            layout.slot_channel.len() as u128,
            palette,
            info.bytes_per_pixel() as u128,
            gw,
        )?;
        let states = if self.profile == ExecutionProfile::Rows {
            groups
        } else {
            1
        };
        self.session
            .memory(crate::template::TABLE_BYTES as u128 + states * state)?;
        // Up to seven symbols per pixel beyond the ordinary charge's one,
        // and the tables' construction.
        self.session.work(w * h * 6 + 65536)
    }

    fn ac_models(&self, models: u128) -> Result<(), Error> {
        self.session
            .memory(models * crate::lossy::decoder_table_bytes())?;
        self.session
            .work(models * crate::lossy::decoder_table_bytes())
    }

    fn hint(&self, bytes: usize) -> Result<(), Error> {
        self.check()?;
        self.session.memory(bytes as u128)
    }
    fn value_table(&self, entries: usize) -> Result<(), Error> {
        self.check()?;
        self.session
            .memory(entries as u128 * size_of::<u32>() as u128)?;
        self.session.work(entries as u128)
    }
    fn pixel_checksum(&self, info: &ImageInfo) -> Result<(), Error> {
        self.session.work(crate::pixelsum::hash_work(info)?)
    }
}

impl<C: Fn() -> bool + Sync> DecodeSession<C> {
    fn units(&self, count: u128) -> Result<(), Error> {
        let mut usage = self.usage.get();
        usage.units = add(usage.units, count, self.policy.units)?;
        self.usage.set(usage);
        self.work(count)
    }
}

// Fixed-size validated state stays on the stack, avoiding an extra allocation.
// Its size does not depend on untrusted image dimensions or record counts.

/// Full slice input was already charged by begin(); object/unit work still counts.
pub(crate) struct V4AdmittedInput<'a, C>(&'a DecodeSession<C>);
impl<C> Drop for V4AdmittedInput<'_, C> {
    fn drop(&mut self) {
        debug_assert!(self.0.v4_input_admitted.get() != 0);
        self.0
            .v4_input_admitted
            .set(self.0.v4_input_admitted.get() - 1);
    }
}
