use crate::{
    arena::BoundedArena,
    ffi,
    state::TileState,
    telemetry::{Telemetry, TileMetric},
    types::{MatrixView, PrecisionTier, RuntimeConfig, RuntimeError},
};

pub struct TiledRuntime {
    pub config: RuntimeConfig,
    tiles: Vec<TileState>,
    pub telemetry: Telemetry,
    pub int8_arena: BoundedArena<i8>,
    pub fp32_arena: BoundedArena<f32>,
}

impl TiledRuntime {
    pub fn new(rows: usize, cols: usize, config: RuntimeConfig) -> Result<Self, RuntimeError> {
        config.validate()?;
        let count = rows.div_ceil(config.tile_size) * cols.div_ceil(config.tile_size);
        Ok(Self {
            config,
            tiles: vec![TileState::default(); count],
            telemetry: Telemetry::default(),
            int8_arena: BoundedArena::new(count),
            fp32_arena: BoundedArena::new(count),
        })
    }

    pub fn tile_states(&self) -> &[TileState] {
        &self.tiles
    }

    pub fn matmul(
        &mut self,
        a: &[f32],
        b: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>, RuntimeError> {
        if a.len() != rows * inner {
            return Err(RuntimeError::DimensionMismatch {
                expected: rows * inner,
                actual: a.len(),
                matrix: "left",
            });
        }
        if b.len() != inner * cols {
            return Err(RuntimeError::DimensionMismatch {
                expected: inner * cols,
                actual: b.len(),
                matrix: "right",
            });
        }
        self.matmul_views(
            MatrixView::new(a, rows, inner)?,
            MatrixView::new(b, inner, cols)?,
        )
    }

    pub fn matmul_views(
        &mut self,
        left: MatrixView<'_>,
        right: MatrixView<'_>,
    ) -> Result<Vec<f32>, RuntimeError> {
        if left.cols() != right.rows() {
            return Err(RuntimeError::ShapeMismatch {
                left: (left.rows(), left.cols()),
                right: (right.rows(), right.cols()),
            });
        }
        let a = left.data();
        let b = right.data();
        let rows = left.rows();
        let inner = left.cols();
        let cols = right.cols();
        let expected = rows.div_ceil(self.config.tile_size) * cols.div_ceil(self.config.tile_size);
        if expected != self.tiles.len() {
            return Err(RuntimeError::RuntimeShapeMismatch);
        }
        let mut output = vec![0.0; rows * cols];
        let mut tile_index = 0;
        for r0 in (0..rows).step_by(self.config.tile_size) {
            let r1 = (r0 + self.config.tile_size).min(rows);
            for c0 in (0..cols).step_by(self.config.tile_size) {
                let c1 = (c0 + self.config.tile_size).min(cols);
                let tr = r1 - r0;
                let tc = c1 - c0;
                // B is strided by the full matrix width, so copy the tile into compact row-major storage.
                let mut bt = vec![0.0; inner * tc];
                for k in 0..inner {
                    bt[k * tc..k * tc + tc].copy_from_slice(&b[k * cols + c0..k * cols + c1]);
                }
                let mut at = vec![0.0; tr * inner];
                for r in 0..tr {
                    at[r * inner..r * inner + inner]
                        .copy_from_slice(&a[(r0 + r) * inner..(r0 + r + 1) * inner]);
                }
                let max_a = at.iter().map(|v| v.abs()).fold(0.0, f32::max);
                let max_b = bt.iter().map(|v| v.abs()).fold(0.0, f32::max);
                let sa = if max_a == 0.0 { 1.0 } else { max_a / 127.0 };
                let sb = if max_b == 0.0 { 1.0 } else { max_b / 127.0 };
                let mut qa = vec![0i8; at.len()];
                let mut qb = vec![0i8; bt.len()];
                unsafe {
                    ffi::qdrift_quantize_f32(at.as_ptr(), qa.as_mut_ptr(), qa.len() as _, sa);
                    ffi::qdrift_quantize_f32(bt.as_ptr(), qb.as_mut_ptr(), qb.len() as _, sb);
                }
                let mut quantized = qa;
                quantized.extend_from_slice(&qb);
                let int8_slot = self
                    .int8_arena
                    .allocate(quantized)
                    .map_err(RuntimeError::ArenaCapacityExceeded)?;
                let fp32_slot = self
                    .fp32_arena
                    .allocate(vec![0.0; tr * tc * 2])
                    .map_err(RuntimeError::ArenaCapacityExceeded)?;
                let tile_len = tr * tc;
                let quantized = self.int8_arena.get(int8_slot).expect("allocated INT8 tile");
                let qa = &quantized[..at.len()];
                let qb = &quantized[at.len()..];
                let fp_buffers = self
                    .fp32_arena
                    .get_mut(fp32_slot)
                    .expect("allocated FP32 tile");
                let (reference, candidate) = fp_buffers.split_at_mut(tile_len);
                unsafe {
                    ffi::qdrift_matmul_f32(
                        at.as_ptr(),
                        bt.as_ptr(),
                        reference.as_mut_ptr(),
                        tr as _,
                        inner as _,
                        tc as _,
                    );
                }
                let current_tier = self.tiles[tile_index].precision_tier;
                if current_tier == PrecisionTier::Fp32 {
                    candidate.copy_from_slice(&reference);
                } else {
                    unsafe {
                        ffi::qdrift_matmul_i8(
                            qa.as_ptr(),
                            qb.as_ptr(),
                            candidate.as_mut_ptr(),
                            tr as _,
                            inner as _,
                            tc as _,
                            sa,
                            sb,
                        );
                    }
                }
                let (mut l2, mut max_abs) = (0.0, 0.0);
                unsafe {
                    ffi::qdrift_residual_stats(
                        reference.as_ptr(),
                        candidate.as_ptr(),
                        candidate.len() as _,
                        &mut l2,
                        &mut max_abs,
                    );
                }
                let fp_ratio = self
                    .tiles
                    .iter()
                    .filter(|t| t.precision_tier == PrecisionTier::Fp32)
                    .count() as f32
                    / self.tiles.len().max(1) as f32;
                let can_promote = fp_ratio < self.config.max_fp32_ratio;
                let state = &mut self.tiles[tile_index];
                let observed_ewma = l2 / (candidate.len() as f32).sqrt().max(1.0);
                let transition = state.observe(observed_ewma, max_abs, &self.config, can_promote);
                if let Some(tier) = transition {
                    match tier {
                        PrecisionTier::Fp32 => self.telemetry.promotions += 1,
                        PrecisionTier::Int8 => self.telemetry.demotions += 1,
                    }
                }
                self.telemetry.record(TileMetric {
                    step: self.telemetry.steps,
                    tile_index,
                    tier: state.precision_tier,
                    ewma: state.error.ewma,
                    l2,
                    max_abs,
                });
                for r in 0..tr {
                    output[(r0 + r) * cols + c0..(r0 + r) * cols + c1]
                        .copy_from_slice(&candidate[r * tc..r * tc + tc]);
                }
                self.int8_arena.release(int8_slot);
                self.fp32_arena.release(fp32_slot);
                tile_index += 1;
            }
        }
        self.telemetry.steps += 1;
        self.telemetry.int8_tiles = self
            .tiles
            .iter()
            .filter(|t| t.precision_tier == PrecisionTier::Int8)
            .count();
        self.telemetry.fp32_tiles = self.tiles.len() - self.telemetry.int8_tiles;
        Ok(output)
    }
}
