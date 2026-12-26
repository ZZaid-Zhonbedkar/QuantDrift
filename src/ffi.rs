use std::os::raw::{c_float, c_schar, c_ulong};

unsafe extern "C" {
    pub fn qdrift_matmul_i8(
        a: *const c_schar,
        b: *const c_schar,
        out: *mut c_float,
        rows: c_ulong,
        inner: c_ulong,
        cols: c_ulong,
        scale_a: c_float,
        scale_b: c_float,
    );
    pub fn qdrift_matmul_f32(
        a: *const c_float,
        b: *const c_float,
        out: *mut c_float,
        rows: c_ulong,
        inner: c_ulong,
        cols: c_ulong,
    );
    pub fn qdrift_quantize_f32(
        input: *const c_float,
        output: *mut c_schar,
        len: c_ulong,
        scale: c_float,
    );
    pub fn qdrift_residual_stats(
        reference: *const c_float,
        candidate: *const c_float,
        len: c_ulong,
        l2: *mut c_float,
        max_abs: *mut c_float,
    );
}
