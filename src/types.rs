#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrecisionTier {
    Int8,
    Fp32,
}

#[derive(Clone, Copy, Debug)]
pub struct RuntimeConfig {
    pub tile_size: usize,
    pub epsilon_high: f32,
    pub epsilon_low: f32,
    pub promote_after: u32,
    pub demote_after: u32,
    pub ewma_alpha: f32,
    pub max_fp32_ratio: f32,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            tile_size: 64,
            epsilon_high: 0.05,
            epsilon_low: 0.01,
            promote_after: 3,
            demote_after: 10,
            ewma_alpha: 0.25,
            max_fp32_ratio: 1.0,
        }
    }
}

impl RuntimeConfig {
    pub fn validate(&self) -> Result<(), RuntimeError> {
        if self.tile_size == 0 || self.promote_after == 0 || self.demote_after == 0 {
            return Err(RuntimeError::InvalidConfig(
                "tile_size and streak limits must be non-zero".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.ewma_alpha) || self.ewma_alpha == 0.0 {
            return Err(RuntimeError::InvalidConfig(
                "ewma_alpha must be in (0, 1]".into(),
            ));
        }
        if self.epsilon_low >= self.epsilon_high {
            return Err(RuntimeError::InvalidConfig(
                "epsilon_low must be below epsilon_high".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.max_fp32_ratio) {
            return Err(RuntimeError::InvalidConfig(
                "max_fp32_ratio must be in [0, 1]".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ErrorStats {
    pub ewma: f32,
    pub l2: f32,
    pub max_abs: f32,
}
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RuntimeError {
    InvalidConfig(String),
    DimensionMismatch {
        expected: usize,
        actual: usize,
        matrix: &'static str,
    },
    ShapeMismatch {
        left: (usize, usize),
        right: (usize, usize),
    },
    RuntimeShapeMismatch,
    ArenaCapacityExceeded(&'static str),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid runtime configuration: {message}"),
            Self::DimensionMismatch {
                expected,
                actual,
                matrix,
            } => write!(
                f,
                "{matrix} buffer has {actual} elements; expected {expected}"
            ),
            Self::ShapeMismatch { left, right } => write!(
                f,
                "matrix shapes cannot be multiplied: {:?} × {:?}",
                left, right
            ),
            Self::RuntimeShapeMismatch => {
                write!(f, "runtime dimensions differ from construction dimensions")
            }
            Self::ArenaCapacityExceeded(name) => write!(f, "{name} arena capacity exceeded"),
        }
    }
}

impl std::error::Error for RuntimeError {}

#[derive(Clone, Copy, Debug)]
pub struct MatrixView<'a> {
    data: &'a [f32],
    rows: usize,
    cols: usize,
}

impl<'a> MatrixView<'a> {
    pub fn new(data: &'a [f32], rows: usize, cols: usize) -> Result<Self, RuntimeError> {
        let expected = rows
            .checked_mul(cols)
            .ok_or(RuntimeError::DimensionMismatch {
                expected: usize::MAX,
                actual: data.len(),
                matrix: "matrix",
            })?;
        if data.len() != expected {
            return Err(RuntimeError::DimensionMismatch {
                expected,
                actual: data.len(),
                matrix: "matrix",
            });
        }
        Ok(Self { data, rows, cols })
    }
    pub fn data(&self) -> &[f32] {
        self.data
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
}
