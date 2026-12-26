pub mod arena;
pub mod ffi;
pub mod scheduler;
pub mod state;
pub mod telemetry;
pub mod types;

pub use scheduler::TiledRuntime;
pub use types::{MatrixView, PrecisionTier, RuntimeConfig, RuntimeError};

#[cfg(feature = "python")]
mod python {
    use super::{RuntimeConfig, TiledRuntime};
    use numpy::{PyArray2, PyReadonlyArray2};
    use pyo3::{exceptions::PyValueError, prelude::*};

    #[pyclass]
    pub struct PyRuntime {
        runtime: TiledRuntime,
        rows: usize,
        cols: usize,
    }

    #[pymethods]
    impl PyRuntime {
        #[new]
        #[pyo3(signature = (rows, cols, tile_size=64, epsilon_high=0.05, epsilon_low=0.01, promote_after=3, demote_after=10))]
        fn new(
            rows: usize,
            cols: usize,
            tile_size: usize,
            epsilon_high: f32,
            epsilon_low: f32,
            promote_after: u32,
            demote_after: u32,
        ) -> PyResult<Self> {
            let config = RuntimeConfig {
                tile_size,
                epsilon_high,
                epsilon_low,
                promote_after,
                demote_after,
                ..Default::default()
            };
            let runtime = TiledRuntime::new(rows, cols, config)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            Ok(Self {
                runtime,
                rows,
                cols,
            })
        }

        fn matmul<'py>(
            &mut self,
            py: Python<'py>,
            left: PyReadonlyArray2<'_, f32>,
            right: PyReadonlyArray2<'_, f32>,
        ) -> PyResult<Bound<'py, PyArray2<f32>>> {
            let left = left.as_array();
            let right = right.as_array();
            if left.nrows() != self.rows
                || right.ncols() != self.cols
                || left.ncols() != right.nrows()
            {
                return Err(PyValueError::new_err(
                    "input shapes do not match the runtime or each other",
                ));
            }
            let left_data: Vec<f32> = left.iter().copied().collect();
            let right_data: Vec<f32> = right.iter().copied().collect();
            let output = self
                .runtime
                .matmul(&left_data, &right_data, self.rows, left.ncols(), self.cols)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            let rows: Vec<Vec<f32>> = output.chunks(self.cols).map(|row| row.to_vec()).collect();
            PyArray2::from_vec2(py, &rows).map_err(|error| PyValueError::new_err(error.to_string()))
        }

        #[getter]
        fn steps(&self) -> u64 {
            self.runtime.telemetry.steps
        }

        #[getter]
        fn fp32_tiles(&self) -> usize {
            self.runtime.telemetry.fp32_tiles
        }

        #[getter]
        fn int8_tiles(&self) -> usize {
            self.runtime.telemetry.int8_tiles
        }

        fn save_qlog(&self, path: &str) -> PyResult<()> {
            let file = std::fs::File::create(path)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            self.runtime
                .telemetry
                .write_qlog(file)
                .map_err(|error| PyValueError::new_err(error.to_string()))
        }
    }

    #[pymodule]
    pub fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<PyRuntime>()?;
        Ok(())
    }
}
