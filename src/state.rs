use crate::types::{ErrorStats, PrecisionTier, RuntimeConfig};

#[derive(Clone, Debug)]
pub struct TileState {
    pub precision_tier: PrecisionTier,
    pub error: ErrorStats,
    pub high_error_streak: u32,
    pub low_error_streak: u32,
}

impl Default for TileState {
    fn default() -> Self {
        Self {
            precision_tier: PrecisionTier::Int8,
            error: ErrorStats::default(),
            high_error_streak: 0,
            low_error_streak: 0,
        }
    }
}

impl TileState {
    pub fn observe(
        &mut self,
        l2: f32,
        max_abs: f32,
        config: &RuntimeConfig,
        can_promote: bool,
    ) -> Option<PrecisionTier> {
        let alpha = config.ewma_alpha;
        self.error.l2 = l2;
        self.error.max_abs = max_abs;
        self.error.ewma = if self.error.ewma == 0.0 {
            l2
        } else {
            alpha * l2 + (1.0 - alpha) * self.error.ewma
        };
        match self.precision_tier {
            PrecisionTier::Int8 => {
                self.low_error_streak = 0;
                if self.error.ewma > config.epsilon_high {
                    self.high_error_streak += 1;
                } else {
                    self.high_error_streak = 0;
                }
                if self.high_error_streak >= config.promote_after && can_promote {
                    self.precision_tier = PrecisionTier::Fp32;
                    self.high_error_streak = 0;
                    return Some(PrecisionTier::Fp32);
                }
            }
            PrecisionTier::Fp32 => {
                self.high_error_streak = 0;
                if self.error.ewma < config.epsilon_low {
                    self.low_error_streak += 1;
                } else {
                    self.low_error_streak = 0;
                }
                if self.low_error_streak >= config.demote_after {
                    self.precision_tier = PrecisionTier::Int8;
                    self.low_error_streak = 0;
                    return Some(PrecisionTier::Int8);
                }
            }
        }
        None
    }
}
