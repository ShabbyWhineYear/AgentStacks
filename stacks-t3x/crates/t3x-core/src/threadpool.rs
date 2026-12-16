use std::cell::UnsafeCell;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Detected physical CPU topology (separating Intel hybrid P-cores vs E-cores on Linux).
#[derive(Debug, Clone)]
pub struct CpuTopology {
    pub p_cores: Vec<usize>,
    pub e_cores: Vec<usize>,
    pub all_physical: Vec<usize>,
    pub logical_count: usize,
}

impl CpuTopology {
    pub fn detect() -> Self {
        let logical_count = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        #[cfg(target_os = "macos")]
        {
            let p_n = macos_sysctl_u32(b"hw.perflevel0.physicalcpu\0").unwrap_or(0) as usize;
            let e_n = macos_sysctl_u32(b"hw.perflevel1.physicalcpu\0").unwrap_or(0) as usize;
            if p_n > 0 {
                let p_cores: Vec<usize> = (0..p_n).collect();
                let e_cores: Vec<usize> = (p_n..p_n + e_n).collect();
                let mut all_physical = p_cores.clone();
                all_physical.extend_from_slice(&e_cores);
                return Self {
                    p_cores,
                    e_cores,
                    all_physical,
                    logical_count,
                };
            }
        }

        #[cfg(target_os = "windows")]
        {
            if let Some(topo) = windows_detect_topology(logical_count) {
                return topo;
            }
        }

        let p_set = read_cpu_list("/sys/devices/cpu_core/cpus");
        let e_set = read_cpu_list("/sys/devices/cpu_atom/cpus");

        let mut p_cores = dedup_physical_cores(&p_set);
        let e_cores = dedup_physical_cores(&e_set);

        let mut all_physical = Vec::new();
        if !p_cores.is_empty() || !e_cores.is_empty() {
            all_physical.extend_from_slice(&p_cores);
            all_physical.extend_from_slice(&e_cores);
        } else {
            let full: Vec<usize> = (0..logical_count).collect();
            all_physical = dedup_physical_cores(&full);
            if all_physical.is_empty() {
                all_physical = full;
            }
            p_cores = all_physical.clone();
        }

        Self {
            p_cores,
            e_cores,
            all_physical,
            logical_count,
        }
    }

    /// Preferred physical cores for latency-sensitive online inference:
    /// on Intel hybrid CPUs, P-cores + up to an equal count of E-cores (e.g. 8P+8E = 16 cores)
    /// empirically saturates L3/DDR5 with dynamic work-stealing without ring-bus contention.
    pub fn online_cores(&self, max_threads: Option<usize>) -> Vec<usize> {
        let mut balanced = Vec::new();
        if !self.p_cores.is_empty() {
            balanced.extend_from_slice(&self.p_cores);
            let e_take = self.e_cores.len().min(self.p_cores.len());
            balanced.extend_from_slice(&self.e_cores[..e_take]);
        } else {
            balanced.extend_from_slice(&self.all_physical);
        }
        let n = max_threads.unwrap_or(balanced.len()).clamp(1, balanced.len());
        balanced[..n].to_vec()
    }

    /// All physical cores (P-cores first, then E-cores) for dynamic work-stealing saturation.
    pub fn physical_cores(&self, max_threads: Option<usize>) -> Vec<usize> {
        let base = &self.all_physical;
        let n = max_threads.unwrap_or(base.len()).clamp(1, base.len());
        base[..n].to_vec()
    }
}

fn read_cpu_list(path: &str) -> Vec<usize> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    parse_cpu_list(text.trim())
}

pub fn parse_cpu_list(spec: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in spec.split(',').filter(|s| !s.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                for id in start..=end {
                    out.push(id);
                }
            }
        } else if let Ok(id) = part.trim().parse::<usize>() {
            out.push(id);
        }
    }
    out
}

fn dedup_physical_cores(cpus: &[usize]) -> Vec<usize> {
    let mut seen_groups = BTreeSet::new();
    let mut physical = Vec::new();
    for &cpu in cpus {
        let sib_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/core_cpus_list");
        let alt_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        let key = if Path::new(&sib_path).exists() {
            fs::read_to_string(&sib_path).ok()
        } else {
            fs::read_to_string(&alt_path).ok()
        };
        let norm = key
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| cpu.to_string());
        if seen_groups.insert(norm) {
            physical.push(cpu);
        }
    }
    physical
}

#[cfg(target_os = "linux")]
pub fn pin_current_thread(cpu_id: usize) -> bool {
    // Minimal Linux sched_setaffinity without pulling external libc crate.
    // cpu_set_t is 128 bytes (1024 bits) on Linux x86_64/aarch64.
    if cpu_id >= 1024 {
        return false;
    }
    #[repr(C)]
    struct CpuSet {
        bits: [u64; 16],
    }
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
    }
    let mut set = CpuSet { bits: [0u64; 16] };
    set.bits[cpu_id / 64] |= 1u64 << (cpu_id % 64);
    // SAFETY: valid stack-allocated CpuSet passed to Linux libc sched_setaffinity(0, 128, &set).
    unsafe { sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &set) == 0 }
}

#[cfg(target_os = "macos")]
fn macos_sysctl_u32(name_nul: &[u8]) -> Option<u32> {
    extern "C" {
        fn sysctlbyname(
            name: *const u8,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut val: u32 = 0;
    let mut len: usize = std::mem::size_of::<u32>();
    // SAFETY: valid NUL-terminated sysctl name and stack u32 output pointer.
    let rc = unsafe {
        sysctlbyname(
            name_nul.as_ptr(),
            (&mut val as *mut u32).cast(),
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    if rc == 0 && len == std::mem::size_of::<u32>() {
        Some(val)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
pub fn pin_current_thread(_cpu_id: usize) -> bool {
    // Request Apple Silicon P-core scheduling priority (QOS_CLASS_USER_INTERACTIVE = 0x21).
    extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    // SAFETY: standard macOS libpthread QoS hint for the current thread.
    unsafe { pthread_set_qos_class_self_np(0x21, 0) == 0 }
}

#[cfg(target_os = "windows")]
fn windows_detect_topology(logical_count: usize) -> Option<CpuTopology> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

    extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
        fn GetLastError() -> u32;
    }

    let mut len: u32 = 0;
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len)
    };
    if ok != 0 || unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER || len == 0 {
        return None;
    }

    let mut buf = vec![0u8; len as usize];
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len)
    };
    if ok == 0 {
        return None;
    }

    // Parse SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX entries:
    //   offset  0..4  : Relationship (u32)
    //   offset  4..8  : Size (u32)
    //   offset  8     : Processor.Flags (u8)
    //   offset  9     : Processor.EfficiencyClass (u8)
    //   offset 10..30 : Processor.Reserved ([u8; 20])
    //   offset 30..32 : Processor.GroupCount (u16)
    //   offset 32..   : Processor.GroupMask[0] { Mask: usize, Group: u16, Reserved: [u16; 3] }
    let mut entries: Vec<(u8, usize)> = Vec::new();
    let mut offset = 0usize;
    let total = len as usize;
    let mask_bytes = std::mem::size_of::<usize>();
    let min_rec = 32 + mask_bytes + 2;

    while offset + 8 <= total {
        let rel = u32::from_ne_bytes(buf[offset..offset + 4].try_into().ok()?);
        let size = u32::from_ne_bytes(buf[offset + 4..offset + 8].try_into().ok()?) as usize;
        if size < 8 || offset + size > total {
            break;
        }
        if rel == RELATION_PROCESSOR_CORE && size >= min_rec {
            let eff = buf[offset + 9];
            let group_count = u16::from_ne_bytes(buf[offset + 30..offset + 32].try_into().ok()?);
            if group_count >= 1 {
                let mut mask_arr = [0u8; std::mem::size_of::<usize>()];
                mask_arr.copy_from_slice(&buf[offset + 32..offset + 32 + mask_bytes]);
                let mask = usize::from_ne_bytes(mask_arr);
                let group = u16::from_ne_bytes(
                    buf[offset + 32 + mask_bytes..offset + 32 + mask_bytes + 2]
                        .try_into()
                        .ok()?,
                );
                if group == 0 && mask != 0 {
                    entries.push((eff, mask.trailing_zeros() as usize));
                }
            }
        }
        offset += size;
    }

    if entries.is_empty() {
        return None;
    }

    let max_eff = entries.iter().map(|&(e, _)| e).max().unwrap_or(0);
    let min_eff = entries.iter().map(|&(e, _)| e).min().unwrap_or(0);
    let mut p_cores = Vec::new();
    let mut e_cores = Vec::new();
    for (eff, cpu) in entries {
        if max_eff == min_eff || eff == max_eff {
            p_cores.push(cpu);
        } else {
            e_cores.push(cpu);
        }
    }
    p_cores.sort_unstable();
    e_cores.sort_unstable();
    let mut all_physical = p_cores.clone();
    all_physical.extend_from_slice(&e_cores);
    Some(CpuTopology {
        p_cores,
        e_cores,
        all_physical,
        logical_count,
    })
}

#[cfg(target_os = "windows")]
pub fn pin_current_thread(cpu_id: usize) -> bool {
    if cpu_id >= usize::BITS as usize {
        return false;
    }
    extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadAffinityMask(thread: *mut std::ffi::c_void, mask: usize) -> usize;
    }
    let mask = 1usize << cpu_id;
    // SAFETY: standard Win32 kernel32 thread affinity hint for group-0 logical CPU.
    unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
pub fn pin_current_thread(_cpu_id: usize) -> bool {
    false
}

type TaskFn = unsafe fn(*const (), usize, usize);

struct SharedState {
    num_threads: usize,
    generation: AtomicUsize,
    completed: AtomicUsize,
    shutdown: AtomicBool,
    parked_workers: AtomicUsize,
    task_fn: UnsafeCell<Option<TaskFn>>,
    task_ctx: UnsafeCell<*const ()>,
    park_lock: Mutex<()>,
    park_cv: Condvar,
}

// SAFETY: Access to task_fn/task_ctx is strictly synchronized via `generation` (Release/Acquire)
// and `completed` barrier before the caller returns.
unsafe impl Sync for SharedState {}
unsafe impl Send for SharedState {}

/// P-core pinned zero-syscall spin-barrier worker pool for sub-20ms CPU inference.
/// Workers spin for ~2 ms between back-to-back layer calls, then park on a Condvar (0% idle CPU).
pub struct SpinBarrierPool {
    state: Arc<SharedState>,
    handles: Vec<JoinHandle<()>>,
    pinned_cores: Vec<usize>,
}

impl SpinBarrierPool {
    pub fn new_p_cores(max_threads: Option<usize>) -> Self {
        let topo = CpuTopology::detect();
        let cores = topo.online_cores(max_threads);
        Self::with_cores(cores)
    }

    pub fn new_all_physical_cores(max_threads: Option<usize>) -> Self {
        let topo = CpuTopology::detect();
        let cores = topo.physical_cores(max_threads);
        Self::with_cores(cores)
    }

    pub fn with_cores(cores: Vec<usize>) -> Self {
        let cores = if cores.is_empty() { vec![0] } else { cores };
        let num_threads = cores.len();
        let state = Arc::new(SharedState {
            num_threads,
            generation: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            parked_workers: AtomicUsize::new(0),
            task_fn: UnsafeCell::new(None),
            task_ctx: UnsafeCell::new(std::ptr::null()),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
        });

        let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));
        for tid in 1..num_threads {
            let st = Arc::clone(&state);
            let core_id = cores[tid];
            let h = thread::Builder::new()
                .name(format!("t3x-w{tid}-c{core_id}"))
                .spawn(move || {
                    let _ = pin_current_thread(core_id);
                    worker_loop(st, tid);
                })
                .expect("failed to spawn t3x worker thread");
            handles.push(h);
        }

        // Pin caller thread only when explicitly requested via `pin_caller()`; don't hijack caller unexpectedly.
        Self {
            state,
            handles,
            pinned_cores: cores,
        }
    }

    pub fn pin_caller(&self) -> bool {
        self.pinned_cores
            .first()
            .copied()
            .map(pin_current_thread)
            .unwrap_or(false)
    }

    pub fn num_threads(&self) -> usize {
        self.state.num_threads
    }

    pub fn cores(&self) -> &[usize] {
        &self.pinned_cores
    }

    /// Execute `f(tid, num_threads)` concurrently on caller (tid=0) and all workers (tid=1..N).
    pub fn parallel_for<F>(&self, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let n = self.state.num_threads;
        if n <= 1 {
            f(0, 1);
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            tid: usize,
            n: usize,
        ) {
            let f = &*(ctx as *const F);
            f(tid, n);
        }

        // SAFETY: `f` lives on this stack frame until all workers finish (`completed == n - 1`).
        unsafe {
            *self.state.task_fn.get() = Some(trampoline::<F>);
            *self.state.task_ctx.get() = (&f as *const F) as *const ();
        }

        self.state.completed.store(0, Ordering::Relaxed);
        self.state.generation.fetch_add(1, Ordering::Release);

        if self.state.parked_workers.load(Ordering::Acquire) > 0 {
            let _g = self.state.park_lock.lock().unwrap();
            self.state.park_cv.notify_all();
        }

        // Main thread runs tid = 0
        f(0, n);

        // Spin-wait until all workers complete
        let target = n - 1;
        while self.state.completed.load(Ordering::Acquire) < target {
            std::hint::spin_loop();
        }
    }
}

impl Drop for SpinBarrierPool {
    fn drop(&mut self) {
        self.state.shutdown.store(true, Ordering::Release);
        {
            let _g = self.state.park_lock.lock().unwrap();
            self.state.park_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop(state: Arc<SharedState>, tid: usize) {
    let mut last_gen = 0usize;
    let n = state.num_threads;

    loop {
        let mut spin_start: Option<Instant> = None;
        let mut cur_gen = state.generation.load(Ordering::Acquire);
        while cur_gen == last_gen {
            if state.shutdown.load(Ordering::Acquire) {
                return;
            }
            let start = *spin_start.get_or_insert_with(Instant::now);
            if start.elapsed().as_micros() < 2_000 {
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
            } else {
                state.parked_workers.fetch_add(1, Ordering::AcqRel);
                let mut guard = state.park_lock.lock().unwrap();
                while state.generation.load(Ordering::Acquire) == last_gen
                    && !state.shutdown.load(Ordering::Acquire)
                {
                    guard = state.park_cv.wait(guard).unwrap();
                }
                drop(guard);
                state.parked_workers.fetch_sub(1, Ordering::AcqRel);
                spin_start = None;
            }
            cur_gen = state.generation.load(Ordering::Acquire);
        }

        last_gen = cur_gen;
        // SAFETY: task_fn/task_ctx published with Release before incrementing generation.
        unsafe {
            if let Some(func) = *state.task_fn.get() {
                let ctx = *state.task_ctx.get();
                func(ctx, tid, n);
            }
        }
        state.completed.fetch_add(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn parse_cpu_list_handles_ranges() {
        assert_eq!(parse_cpu_list("0-3,8,10-11"), vec![0, 1, 2, 3, 8, 10, 11]);
    }

    #[test]
    fn spin_pool_parallel_sum_exact() {
        let pool = SpinBarrierPool::new_p_cores(Some(4));
        let sum = AtomicU64::new(0);
        for _ in 0..50 {
            pool.parallel_for(|tid, n| {
                assert!(tid < n);
                sum.fetch_add((tid + 1) as u64, Ordering::Relaxed);
            });
        }
        let n = pool.num_threads() as u64;
        assert_eq!(sum.load(Ordering::SeqCst), 50 * n * (n + 1) / 2);
    }
}
