use quantdrift_core::{
    state::TileState,
    types::{PrecisionTier, RuntimeConfig},
};

#[test]
fn promotion_requires_consecutive_high_errors() {
    let config = RuntimeConfig {
        promote_after: 3,
        ..Default::default()
    };
    let mut tile = TileState::default();
    assert_eq!(tile.observe(1.0, 1.0, &config, true), None);
    assert_eq!(tile.observe(1.0, 1.0, &config, true), None);
    assert_eq!(
        tile.observe(1.0, 1.0, &config, true),
        Some(PrecisionTier::Fp32)
    );
    assert_eq!(tile.precision_tier, PrecisionTier::Fp32);
}

#[test]
fn demotion_requires_consecutive_low_errors() {
    let config = RuntimeConfig {
        promote_after: 1,
        demote_after: 2,
        ewma_alpha: 1.0,
        ..Default::default()
    };
    let mut tile = TileState::default();
    assert_eq!(
        tile.observe(1.0, 1.0, &config, true),
        Some(PrecisionTier::Fp32)
    );
    assert_eq!(tile.observe(0.0, 0.0, &config, true), None);
    assert_eq!(
        tile.observe(0.0, 0.0, &config, true),
        Some(PrecisionTier::Int8)
    );
}
