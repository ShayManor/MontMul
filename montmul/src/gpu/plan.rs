//! Launch planner: picks shared- or global-memory mode, block size and dynamic shared memory
//! for one transform length. The carry scratch (`scratch_bytes`) is its own region and never
//! aliases the vector. The kernels need a whole number of warps and at most 1,024 threads
//! (full-warp shuffles and ballots, one ballot over the warps), and at most 512 in global mode
//! (the global-mode kernels' launch bounds), which every plan satisfies.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The whole vector lives in shared memory: F2 (16n bytes), F1 (8n bytes), then the scratch.
    Shared,
    /// The vector stays in global memory; shared memory holds the scratch and one transform
    /// tile (`global_smem_bytes`).
    Global,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchPlan {
    pub mode: Mode,
    /// Threads per block.
    pub threads: u32,
    /// Dynamic shared memory per block.
    pub smem_bytes: u32,
}

/// Plan for length `n` on a device allowing `max_dyn_smem` bytes of dynamic shared memory per block.
pub fn plan(n: usize, max_dyn_smem: u32, force_global: bool) -> LaunchPlan {
    let half = (n / 2) as u64;
    // One radix-4 butterfly group per thread: measured best on the 3060 at n = 1024, 2048, 4096.
    let shared_threads = (half / 2).clamp(64, SHARED_MAX_THREADS as u64) as u32;
    let shared_bytes = 24 * n as u64 + scratch_bytes(shared_threads) as u64;
    if !force_global && shared_bytes <= max_dyn_smem as u64 {
        return LaunchPlan { mode: Mode::Shared, threads: shared_threads, smem_bytes: shared_bytes as u32 };
    }
    let threads = half.clamp(64, GLOBAL_MAX_THREADS as u64) as u32;
    LaunchPlan { mode: Mode::Global, threads, smem_bytes: global_smem_bytes(n) }
}

/// Dynamic shared memory of global mode at length `n`: the carry scratch of up to 1,024
/// threads, then a transform tile of up to 2^TILE_LOG elements of both fields.
pub fn global_smem_bytes(n: usize) -> u32 {
    TILE_OFFSET + 24 * n.min(1 << TILE_LOG) as u32
}

/// The kernels' `TILE_OFFSET` and `TILE_LOG` (kernels/src/lib.rs), which must match.
const TILE_OFFSET: u32 = 528;
const TILE_LOG: u32 = 12;
const _: () = assert!(TILE_OFFSET == scratch_bytes(1024));
// A tile of a multi-tile transform holds at least 2^(TILE_LOG − 1) elements, a multiple of the
// global block size, which the kernels' DIT tile copy-in relies on.
const _: () = assert!((1u32 << (TILE_LOG - 1)).is_multiple_of(GLOBAL_MAX_THREADS));

/// Most threads per block in shared mode.
const SHARED_MAX_THREADS: u32 = 1024;
/// Most threads per block in global mode (the global kernels' launch bounds).
const GLOBAL_MAX_THREADS: u32 = 512;

/// Bytes of the carry scratch for `threads` threads per block: two u64 per warp and two more.
pub const fn scratch_bytes(threads: u32) -> u32 {
    8 * (2 * threads.div_ceil(32) + 2)
}

/// Maximum blocks per cooperative global-mode team (`TEAM_SYNC_WORDS` = 2 + 256 * 5 = 1,282,
/// aligned to 1,284 in `device.rs` and `kernels/src/lib.rs`).
pub const MAX_TEAM_SIZE: usize = 256;

/// Picks `(num_teams, team_size)` for multi-block cooperative execution in global mode at
/// complex length `n` on `active_slots` slots across `sm_count` SMs, assuming a 48 MiB L2 budget.
pub fn choose_coop_teams(n: usize, active_slots: usize, sm_count: usize) -> (usize, usize) {
    choose_coop_teams_with_l2(n, active_slots, sm_count, 48 << 20)
}

/// Like [`choose_coop_teams`], but scales the concurrent-team L2 residency cap using the
/// device's reported `l2_bytes` (e.g. ~96 MiB on RTX 5090 vs ~48 MiB on L4) and uncapped
/// `MAX_TEAM_SIZE` (fixing the 64-block throttle on high-SM GPUs).
pub fn choose_coop_teams_with_l2(n: usize, active_slots: usize, sm_count: usize, l2_bytes: usize) -> (usize, usize) {
    if n < (1 << (TILE_LOG + 1)) || active_slots == 0 || sm_count <= 1 {
        let t = active_slots.clamp(1, sm_count.max(1));
        return (t, 1);
    }
    let tiles_n = n >> TILE_LOG;
    let tiles_h = if n <= (1 << 22) { tiles_n } else { (n >> (TILE_LOG + 1)).max(1) };
    let chunks_k = (n / 1024).max(1);
    let max_b = tiles_n.min(MAX_TEAM_SIZE).min(sm_count);
    // Keep concurrent teams' working sets + constants inside ~96 B/elem of device L2 cache
    // (at 48 MiB this reproduces `524_288 / n`).
    let l2_elems = (l2_bytes / 96).max(1);
    let max_t = (l2_elems / n).clamp(1, active_slots).min(sm_count);
    let mut best = (1usize, max_b, u64::MAX);
    for t in 1..=max_t {
        let b_max = (sm_count / t).min(max_b);
        for b in 1..=b_max {
            let slot_rounds = active_slots.div_ceil(t) as u64;
            let tile_work = (6 * tiles_n.div_ceil(b) + 3 * tiles_h.div_ceil(b)) as u64;
            let carry_work = ((2 * chunks_k).div_ceil(b) + 3 * chunks_k.div_ceil(b)) as u64;
            let step_cost = 8 * tile_work + carry_work + (b as u64 / 8);
            let total_cost = slot_rounds * step_cost;
            if total_cost < best.2 || (total_cost == best.2 && t * b > best.0 * best.1) {
                best = (t, b, total_cost);
            }
        }
    }
    (best.0, best.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_fits_3060_at_t100k() {
        assert_eq!(plan(4096, 101_376, false), LaunchPlan { mode: Mode::Shared, threads: 1024, smem_bytes: 98_832 });
    }
    #[test]
    fn shared_threads_one_per_radix4_group() {
        assert_eq!(plan(1024, 101_376, false).threads, 256);
        assert_eq!(plan(2048, 101_376, false).threads, 512);
        assert_eq!(plan(256, 101_376, false).threads, 64);
    }
    #[test]
    fn global_when_too_big_for_3060() {
        assert_eq!(plan(8192, 101_376, false), LaunchPlan { mode: Mode::Global, threads: 512, smem_bytes: 98_832 });
    }
    #[test]
    fn global_from_8192_on_5090() {
        // The 5090 (sm_120) allows 101,376 B per block, like the 3060.
        assert_eq!(plan(4096, 101_376, false).mode, Mode::Shared);
        assert_eq!(plan(8192, 101_376, false).mode, Mode::Global);
    }
    #[test]
    fn forced_global_and_tiny() {
        assert_eq!(plan(4096, 101_376, true).mode, Mode::Global);
        assert_eq!(plan(4, 101_376, false), LaunchPlan { mode: Mode::Shared, threads: 64, smem_bytes: 144 });
        assert_eq!(plan(4096, 49_152, false).mode, Mode::Global); // device without opt-in
    }
    #[test]
    fn coop_teams_scales_above_64_on_5090() {
        // 5090 (170 SMs, 96 MiB L2) at n = 131_072 (L = 262_144, 32 tiles): scales team size & teams cleanly.
        let (teams_l4, ts_l4) = choose_coop_teams_with_l2(131_072, 170, 58, 48 << 20);
        let (teams_5090, ts_5090) = choose_coop_teams_with_l2(131_072, 170, 170, 96 << 20);
        assert!(teams_l4 * ts_l4 <= 58 && ts_l4 <= MAX_TEAM_SIZE);
        assert!(teams_5090 * ts_5090 <= 170 && ts_5090 <= MAX_TEAM_SIZE);
        // At large n (1 << 20) where a single slot has 256 tiles, team size is no longer capped at 64.
        let (_t_big, ts_big) = choose_coop_teams_with_l2(1 << 20, 1, 170, 96 << 20);
        assert!(ts_big > 64 && ts_big <= 170, "expected >64 blocks per team on 170-SM GPU, got {ts_big}");
    }
}
