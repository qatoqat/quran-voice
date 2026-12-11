//! GEMM geometry shared by the emitters and the host: CTA tiles, which thread stages which float4
//! of an operand tile, which thread owns which outputs, the grid, and the split-K slices.

/// A CTA tile: bm×bn outputs, bk values of k per stage, `threads` per CTA.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub threads: u32,
}

/// fp16 tensor cores: 4 warps of 64×32 (2×2).
pub const TC: Shape = Shape { bm: 128, bn: 64, bk: 32, threads: 128 };
/// Split fp16 (hi + lo per operand, three MMAs): K stages of 16 so four tiles fit.
pub const TC3: Shape = Shape { bm: 128, bn: 64, bk: 16, threads: 128 };
/// fp32 SIMT: 16×16 threads of 8×4.
pub const SIMT: Shape = Shape { bm: 128, bn: 64, bk: 16, threads: 256 };

/// Rows of k per split-K slice of a weight gradient.
pub const SLICE: usize = 1024;

/// A storage-oriented operand tile, `cols` contiguous, staged as float4 groups: thread t loads
/// groups (t / groups + i·row_step, (t % groups)·4) for i < loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub rows: u32,
    pub cols: u32,
    pub threads: u32,
}

impl Tile {
    pub fn groups(&self) -> u32 {
        self.cols / 4
    }

    pub fn row_step(&self) -> u32 {
        self.threads / self.groups()
    }

    pub fn loads(&self) -> u32 {
        self.rows / self.row_step()
    }

    pub fn map(&self, t: u32, i: u32) -> (u32, u32) {
        (t / self.groups() + i * self.row_step(), t % self.groups() * 4)
    }

    pub fn valid(&self) -> bool {
        let g = self.groups();
        self.cols.is_multiple_of(4) && g.is_power_of_two() && self.threads.is_multiple_of(g) && self.rows.is_multiple_of(self.row_step())
    }
}

/// The tile of operand A (`a`) or B in storage order: k-contiguous storage is mn rows × k cols.
pub fn operand(s: Shape, a: bool, kcontig: bool) -> Tile {
    let mn = if a { s.bm } else { s.bn };
    let (rows, cols) = if kcontig { (mn, s.bk) } else { (s.bk, mn) };
    Tile { rows, cols, threads: s.threads }
}

/// The tensor-core thread's first output (row, col) in the CTA tile, and slot j's offset (j < 64).
pub fn tc_base(tid: u32) -> (u32, u32) {
    let (warp, lane) = (tid / 32, tid % 32);
    ((warp >> 1) * 64 + lane / 4, (warp & 1) * 32 + lane % 4 * 2)
}

pub fn tc_slot(j: u32) -> (u32, u32) {
    let (mt, nt, c) = (j / 16, j / 4 % 4, j % 4);
    (mt * 16 + c / 2 * 8, nt * 8 + c % 2)
}

/// The SIMT thread's first output and slot j's offset (j < 32).
pub fn simt_base(tid: u32) -> (u32, u32) {
    (tid / 16 * 4, tid % 16 * 4)
}

pub fn simt_slot(j: u32) -> (u32, u32) {
    let r = j / 4;
    (r % 4 + r / 4 * 64, j % 4)
}

pub fn grid(s: Shape, m: usize, n: usize, count: usize) -> [u32; 3] {
    [m.div_ceil(s.bm as usize) as u32, n.div_ceil(s.bn as usize) as u32, count as u32]
}

/// (slices, k of the last slice) for a split over `k` rows.
pub fn split_k(k: usize, slice: usize) -> (usize, usize) {
    let count = k.div_ceil(slice).max(1);
    (count, k - (count - 1) * slice)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn covers(rows: u32, cols: u32, cells: impl Iterator<Item = (u32, u32)>) {
        let mut seen = vec![0u8; (rows * cols) as usize];
        for (r, c) in cells {
            assert!(r < rows && c < cols, "({r}, {c}) outside {rows}×{cols}");
            seen[(r * cols + c) as usize] += 1;
        }
        assert!(seen.iter().all(|&s| s == 1), "a cell is owned {:?} times", seen.iter().find(|&&s| s != 1));
    }

    #[test]
    fn staging_covers_every_operand_tile_once() {
        for s in [TC, SIMT] {
            for (a, kc) in [(true, true), (true, false), (false, true), (false, false)] {
                let t = operand(s, a, kc);
                assert!(t.valid(), "{t:?}");
                let cells = (0..t.threads).flat_map(|th| (0..t.loads()).flat_map(move |i| (0..4).map(move |e| (t.map(th, i).0, t.map(th, i).1 + e))));
                covers(t.rows, t.cols, cells);
            }
        }
    }

    #[test]
    fn outputs_cover_the_cta_tile_once() {
        let tc = (0..TC.threads).flat_map(|t| (0..64).map(move |j| (tc_base(t).0 + tc_slot(j).0, tc_base(t).1 + tc_slot(j).1)));
        covers(TC.bm, TC.bn, tc);
        let simt = (0..SIMT.threads).flat_map(|t| (0..32).map(move |j| (simt_base(t).0 + simt_slot(j).0, simt_base(t).1 + simt_slot(j).1)));
        covers(SIMT.bm, SIMT.bn, simt);
    }

    #[test]
    fn grid_and_split() {
        assert_eq!(grid(TC, 129, 64, 3), [2, 1, 3]);
        assert_eq!(grid(SIMT, 1, 65, 1), [1, 2, 1]);
        assert_eq!(split_k(32000, 1024), (32, 256));
        assert_eq!(split_k(1024, 1024), (1, 1024));
        assert_eq!(split_k(0, 1024), (1, 0));
    }
}
