use quantdrift_core::{MatrixView, RuntimeConfig, RuntimeError, TiledRuntime};
use std::io::Cursor;

#[test]
fn tiled_runtime_matches_simple_f32_reference_closely() {
    let config = RuntimeConfig {
        tile_size: 2,
        epsilon_high: 10.0,
        ..Default::default()
    };
    let mut runtime = TiledRuntime::new(2, 2, config).unwrap();
    let a = [1.0, 2.0, 3.0, 4.0];
    let b = [2.0, 0.0, 1.0, 2.0];
    let output = runtime.matmul(&a, &b, 2, 2, 2).unwrap();
    assert!((output[0] - 4.0).abs() < 0.1);
    assert!((output[1] - 4.0).abs() < 0.1);
    assert!((output[2] - 10.0).abs() < 0.1);
    assert!((output[3] - 8.0).abs() < 0.1);
    assert_eq!(runtime.int8_arena.used(), 0);
    assert_eq!(runtime.fp32_arena.used(), 0);
    assert_eq!(runtime.telemetry.history.len(), 1);
    let mut encoded = Vec::new();
    runtime.telemetry.write_qlog(&mut encoded).unwrap();
    let decoded = quantdrift_core::telemetry::Telemetry::read_qlog(Cursor::new(encoded)).unwrap();
    assert_eq!(decoded.history.len(), 1);
    assert_eq!(decoded.steps, 1);
}

#[test]
fn public_matrix_view_reports_shape_errors_without_panicking() {
    let mut runtime = TiledRuntime::new(2, 2, RuntimeConfig::default()).unwrap();
    let left = MatrixView::new(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let right = MatrixView::new(&[1.0, 2.0, 3.0], 3, 1).unwrap();
    assert!(matches!(
        runtime.matmul_views(left, right),
        Err(RuntimeError::ShapeMismatch { .. })
    ));
}
