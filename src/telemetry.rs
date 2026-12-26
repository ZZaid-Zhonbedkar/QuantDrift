use crate::types::PrecisionTier;
use std::io::{self, BufRead, Write};

#[derive(Clone, Copy, Debug)]
pub struct TileMetric {
    pub step: u64,
    pub tile_index: usize,
    pub tier: PrecisionTier,
    pub ewma: f32,
    pub l2: f32,
    pub max_abs: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Telemetry {
    pub steps: u64,
    pub promotions: u64,
    pub demotions: u64,
    pub int8_tiles: usize,
    pub fp32_tiles: usize,
    pub history: Vec<TileMetric>,
}

impl Telemetry {
    pub fn record(&mut self, metric: TileMetric) {
        self.history.push(metric);
    }
    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    pub fn write_qlog<W: Write>(&self, mut writer: W) -> io::Result<()> {
        writeln!(writer, "# qdrift-qlog v1")?;
        writeln!(writer, "step,tile,tier,ewma,l2,max_abs")?;
        for metric in &self.history {
            let tier = match metric.tier {
                PrecisionTier::Int8 => "INT8",
                PrecisionTier::Fp32 => "FP32",
            };
            writeln!(
                writer,
                "{},{},{},{:.9},{:.9},{:.9}",
                metric.step, metric.tile_index, tier, metric.ewma, metric.l2, metric.max_abs
            )?;
        }
        Ok(())
    }

    pub fn read_qlog<R: BufRead>(mut reader: R) -> io::Result<Self> {
        let mut header = String::new();
        reader.read_line(&mut header)?;
        if header.trim() != "# qdrift-qlog v1" {
            return Err(invalid_record("unsupported qlog version"));
        }
        let mut columns = String::new();
        reader.read_line(&mut columns)?;
        if columns.trim() != "step,tile,tier,ewma,l2,max_abs" {
            return Err(invalid_record("invalid qlog columns"));
        }
        let mut telemetry = Self::default();
        let mut previous = std::collections::HashMap::new();
        for line in reader.lines() {
            let fields: Vec<_> = line?.split(',').map(str::to_owned).collect();
            if fields.len() != 6 {
                return Err(invalid_record("invalid qlog record"));
            }
            let step = fields[0].parse().map_err(invalid_record)?;
            let tile_index = fields[1].parse().map_err(invalid_record)?;
            let tier = match fields[2].as_str() {
                "INT8" => PrecisionTier::Int8,
                "FP32" => PrecisionTier::Fp32,
                _ => return Err(invalid_record("invalid precision tier")),
            };
            let metric = TileMetric {
                step,
                tile_index,
                tier,
                ewma: fields[3].parse().map_err(invalid_record)?,
                l2: fields[4].parse().map_err(invalid_record)?,
                max_abs: fields[5].parse().map_err(invalid_record)?,
            };
            if let Some(old) = previous.insert(tile_index, tier) {
                if old != tier {
                    match tier {
                        PrecisionTier::Fp32 => telemetry.promotions += 1,
                        PrecisionTier::Int8 => telemetry.demotions += 1,
                    }
                }
            }
            telemetry.steps = telemetry.steps.max(step + 1);
            telemetry.history.push(metric);
        }
        telemetry.fp32_tiles = previous
            .values()
            .filter(|tier| **tier == PrecisionTier::Fp32)
            .count();
        telemetry.int8_tiles = previous.len() - telemetry.fp32_tiles;
        Ok(telemetry)
    }
}

fn invalid_record(message: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}
