//! Spectra, spectrogram, readouts and plot decimation for ADC records, and .npy/.bin loading.
//!
//! The one place the app turns samples into spectra, for live frames and single captures alike.
//! Same method and scaling as `spectrum()` in firmware/adc_capture.py (the board-side helper).

use rustfft::{FftPlanner, num_complex::Complex};

/// ADC samples are 14 bit, MSB-aligned in int16 (as `FULL_SCALE` in firmware/adc_capture.py).
pub const FULL_SCALE: f64 = 32768.0;
pub const FFT_SIZES: [usize; 7] = [1024, 2048, 4096, 8192, 16384, 32768, 65536];

/// The FFT size actually used: `nfft`, or the largest power of two that fits in `n` samples.
pub fn fit_nfft(nfft: usize, n: usize) -> usize {
    if n < 16 { 0 } else { nfft.min(1 << n.ilog2()) }
}

/// Power spectrum of each `nfft`-sample segment (mean removed, Hann window), in units of
/// full scale squared: a full-scale sine reads 1.0 (0 dBFS). `nfft / 2 + 1` bins, DC included.
pub fn segment_powers(samples: &[i16], nfft: usize) -> Vec<Vec<f64>> {
    if nfft < 16 || samples.len() < nfft {
        return Vec::new();
    }
    let window: Vec<f64> =
        (0..nfft).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / nfft as f64).cos()).collect();
    let scale = 2.0 / window.iter().sum::<f64>() / FULL_SCALE;
    let fft = FftPlanner::new().plan_fft_forward(nfft);
    samples
        .chunks_exact(nfft)
        .map(|segment| {
            let mean = segment.iter().map(|&s| s as f64).sum::<f64>() / nfft as f64;
            let mut buffer: Vec<Complex<f64>> =
                segment.iter().zip(&window).map(|(&s, w)| Complex::new((s as f64 - mean) * w, 0.0)).collect();
            fft.process(&mut buffer);
            buffer[..nfft / 2 + 1].iter().map(|c| (c.norm() * scale).powi(2)).collect()
        })
        .collect()
}

/// Segment-averaged power spectrum (Welch, no overlap): averaging lowers the noise on the trace
/// without hiding spurs.
pub fn power_spectrum(samples: &[i16], nfft: usize) -> Vec<f64> {
    let rows = segment_powers(samples, nfft);
    let mut sum = vec![0.0; rows.first().map_or(0, Vec::len)];
    for row in &rows {
        sum.iter_mut().zip(row).for_each(|(s, p)| *s += p);
    }
    sum.iter().map(|s| s / rows.len() as f64).collect()
}

pub fn db(power: f64) -> f64 {
    10.0 * power.max(1e-30).log10()
}

/// Readouts of a record: peak frequency and level (skipping DC) from its power spectrum, rms
/// in dBFS, clipping.
pub struct Readout {
    pub peak_hz: f64,
    pub peak_db: f64,
    pub rms_db: f64,
    pub clipping: bool,
}

pub fn readout(samples: &[i16], rate: f64, nfft: usize, power: &[f64]) -> Readout {
    let peak = (1..power.len()).max_by(|&a, &b| power[a].total_cmp(&power[b])).unwrap_or(0);
    let n = samples.len().max(1) as f64;
    let mean = samples.iter().map(|&s| s as f64).sum::<f64>() / n;
    let rms = (samples.iter().map(|&s| (s as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
    Readout {
        peak_hz: if nfft > 0 { peak as f64 * rate / nfft as f64 } else { f64::NAN },
        peak_db: power.get(peak).map_or(f64::NAN, |&p| db(p)),
        // 0 dB = the rms of a full-scale sine
        rms_db: 20.0 * (rms * 2f64.sqrt() / FULL_SCALE).max(1e-9).log10(),
        clipping: samples.iter().any(|&s| s.unsigned_abs() >= 32760),
    }
}

/// At most `points` plot points: min and max of each bucket, so peaks stay visible.
pub fn decimate(xs: &[f64], ys: &[f64], points: usize) -> Vec<[f64; 2]> {
    let n = ys.len();
    if n <= points || points < 2 {
        return xs.iter().zip(ys).map(|(&x, &y)| [x, y]).collect();
    }
    let bucket = n.div_ceil(points / 2);
    let mut out = Vec::with_capacity(points + 2);
    for start in (0..n).step_by(bucket) {
        let end = (start + bucket).min(n);
        let (mut lo, mut hi) = (start, start);
        for i in start..end {
            if ys[i] < ys[lo] {
                lo = i;
            }
            if ys[i] > ys[hi] {
                hi = i;
            }
        }
        let (a, b) = if lo < hi { (lo, hi) } else { (hi, lo) };
        out.push([xs[a], ys[a]]);
        if b != a {
            out.push([xs[b], ys[b]]);
        }
    }
    out
}

/// Like `decimate`, but only for the points with x in [x0, x1] (xs ascending), plus one point on
/// each side so the line runs to the plot edge. Zoomed in to fewer than `points` samples, every
/// sample is drawn as it is; min/max buckets over the whole record would alias the waveform.
pub fn decimate_visible(xs: &[f64], ys: &[f64], x0: f64, x1: f64, points: usize) -> Vec<[f64; 2]> {
    let lo = xs.partition_point(|&x| x < x0).saturating_sub(1);
    let hi = (xs.partition_point(|&x| x <= x1) + 1).min(xs.len());
    if lo >= hi {
        return Vec::new();
    }
    decimate(&xs[lo..hi], &ys[lo..hi], points)
}

/// int16 samples from a 1-D little-endian int16 `.npy` file, or a raw `.bin` of int16.
pub fn load_samples(path: &str) -> Result<Vec<i16>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let data = if bytes.starts_with(b"\x93NUMPY") {
        npy_payload(&bytes)?
    } else {
        &bytes[..]
    };
    if data.is_empty() || data.len() % 2 != 0 {
        return Err(format!("{path}: expected int16 samples, got {} bytes", data.len()));
    }
    Ok(data.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect())
}

/// Writes equally long blocks of samples as an int16 .npy file (format 1.0), readable with
/// np.load: 1-D for one block, (blocks, n) for several.
pub fn save_npy(path: &std::path::Path, blocks: &[&[i16]]) -> std::io::Result<()> {
    let n = blocks.first().map_or(0, |b| b.len());
    let shape = if blocks.len() == 1 { format!("({n},)") } else { format!("({}, {n})", blocks.len()) };
    let mut header = format!("{{'descr': '<i2', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend((header.len() as u16).to_le_bytes());
    bytes.extend(header.as_bytes());
    bytes.extend(blocks.iter().flat_map(|b| b.iter()).flat_map(|s| s.to_le_bytes()));
    std::fs::write(path, bytes)
}

fn npy_payload(bytes: &[u8]) -> Result<&[u8], String> {
    let bad = || "not a 1-D int16 .npy file (save with np.save(path, x.astype(np.int16)))".to_string();
    let major = *bytes.get(6).ok_or_else(bad)?;
    let (len, start) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        let b = bytes.get(8..12).ok_or_else(bad)?;
        (u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize, 12)
    };
    let header = std::str::from_utf8(bytes.get(start..start + len).ok_or_else(bad)?).map_err(|_| bad())?;
    let compact: String = header.chars().filter(|c| !c.is_whitespace()).collect();
    let one_dim = compact.contains("'shape':(") && compact.contains(",)");
    if !compact.contains("'descr':'<i2'") || compact.contains("'fortran_order':True") || !one_dim {
        return Err(bad());
    }
    Ok(&bytes[start + len..])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f64, rate: f64, amplitude: f64, n: usize) -> Vec<i16> {
        (0..n)
            .map(|i| (amplitude * (2.0 * std::f64::consts::PI * freq * i as f64 / rate).sin()).round() as i16)
            .collect()
    }

    #[test]
    fn spectrum_finds_tone_frequency_and_level() {
        let rate = 2.4576e9;
        let freq = 600.0 * rate / 4096.0; // on a bin
        let x = sine(freq, rate, 0.5 * FULL_SCALE, 16384);
        let p = power_spectrum(&x, 4096);
        assert_eq!(p.len(), 2049);
        let r = readout(&x, rate, 4096, &p);
        assert!((r.peak_hz - freq).abs() < 1.0, "{}", r.peak_hz);
        assert!((r.peak_db - -6.02).abs() < 0.1, "{}", r.peak_db);
        assert!((r.rms_db - -6.02).abs() < 0.1, "{}", r.rms_db);
        assert!(!r.clipping);
        assert_eq!((fit_nfft(65536, 16384), fit_nfft(4096, 5000), fit_nfft(4096, 8)), (16384, 4096, 0));
    }

    /// Same numbers as numpy: firmware.adc_capture.spectrum(x, nfft=1024) for
    /// x = round(1000 * sin(2 pi * 0.1 * k) + 300) over k = 0..2047 gives these levels.
    #[test]
    fn matches_the_python_spectrum() {
        let x: Vec<i16> =
            (0..2048).map(|k| (1000.0 * (2.0 * std::f64::consts::PI * 0.1 * k as f64).sin() + 300.0).round() as i16).collect();
        let p = power_spectrum(&x, 1024);
        let expect = [(0, -78.9883294881224), (102, -31.214151678738137), (103, -32.37399043875223)];
        for (bin, level) in expect {
            assert!((db(p[bin]) - level).abs() < 1e-6, "bin {bin}: {} vs {level}", db(p[bin]));
        }
    }

    #[test]
    fn spectrogram_follows_a_chirp() {
        let (rate, nfft) = (2.4576e9, 1024);
        let n = 64 * nfft;
        // 100 MHz to 1100 MHz across the record
        let x: Vec<i16> = (0..n)
            .map(|i| {
                let t = i as f64 / rate;
                let k = 1e9 / (n as f64 / rate);
                (16000.0 * (2.0 * std::f64::consts::PI * (100e6 * t + 0.5 * k * t * t)).sin()) as i16
            })
            .collect();
        let rows = segment_powers(&x, nfft);
        assert_eq!(rows.len(), 64);
        let peak_mhz = |row: &Vec<f64>| {
            (1..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap() as f64 * rate / nfft as f64 / 1e6
        };
        let (first, last) = (peak_mhz(&rows[0]), peak_mhz(&rows[63]));
        assert!((first - 108.0).abs() < 10.0 && (last - 1092.0).abs() < 10.0, "{first} {last}");
        assert!(rows.windows(2).all(|w| peak_mhz(&w[1]) >= peak_mhz(&w[0])));
    }

    #[test]
    fn decimate_keeps_extremes_and_size() {
        let ys: Vec<f64> = (0..100_000).map(|i| if i == 54_321 { 9.0 } else { (i % 7) as f64 }).collect();
        let xs: Vec<f64> = (0..ys.len()).map(|i| i as f64).collect();
        let pts = decimate(&xs, &ys, 2000);
        assert!(pts.len() <= 2002);
        assert!(pts.iter().any(|p| p[1] == 9.0 && p[0] == 54_321.0));
        assert_eq!(decimate(&xs[..10], &ys[..10], 2000).len(), 10);
    }

    #[test]
    fn decimate_visible_shows_every_sample_when_zoomed_in() {
        let ys: Vec<f64> = (0..65_536).map(|i| ((i % 25) as f64)).collect();
        let xs: Vec<f64> = (0..ys.len()).map(|i| i as f64).collect();
        // 100 samples on screen: all of them, unchanged, plus one neighbour on each side
        let pts = decimate_visible(&xs, &ys, 1000.0, 1099.0, 4000);
        assert_eq!(pts.len(), 102);
        assert!(pts.iter().all(|p| p[1] == ys[p[0] as usize]));
        assert_eq!(pts[1], [1000.0, ys[1000]]);
        // whole record: still bounded by `points`
        assert!(decimate_visible(&xs, &ys, -1.0, 1e9, 4000).len() <= 4002);
        assert!(decimate_visible(&xs, &ys, 1e8, 1e9, 4000).len() <= 1);
    }

    #[test]
    fn loads_npy_and_raw_files() {
        let dir = std::env::temp_dir();
        let header = "{'descr': '<i2', 'fortran_order': False, 'shape': (3,), }";
        let mut npy = b"\x93NUMPY\x01\x00".to_vec();
        let padded = format!("{header:<117}\n");
        npy.extend((padded.len() as u16).to_le_bytes());
        npy.extend(padded.as_bytes());
        npy.extend([1i16, -2, 300].iter().flat_map(|v| v.to_le_bytes()));
        let path = dir.join("rfsoc_lab_test.npy");
        std::fs::write(&path, &npy).unwrap();
        assert_eq!(load_samples(path.to_str().unwrap()).unwrap(), vec![1, -2, 300]);

        let raw = dir.join("rfsoc_lab_test.bin");
        std::fs::write(&raw, [5u8, 0, 255, 255]).unwrap();
        assert_eq!(load_samples(raw.to_str().unwrap()).unwrap(), vec![5, -1]);

        let wrong = header.replace("<i2", "<f8");
        let mut bad = b"\x93NUMPY\x01\x00".to_vec();
        let padded = format!("{wrong:<117}\n");
        bad.extend((padded.len() as u16).to_le_bytes());
        bad.extend(padded.as_bytes());
        bad.extend([0u8; 8]);
        std::fs::write(&path, &bad).unwrap();
        assert!(load_samples(path.to_str().unwrap()).is_err());
    }

    #[test]
    fn saved_npy_loads_back() {
        let path = std::env::temp_dir().join("rfsoc_lab_saved.npy");
        save_npy(&path, &[&[7, -8, 32767]]).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!((bytes.len() - 6) % 64, 0, "header padded to 64 bytes");
        assert_eq!(load_samples(path.to_str().unwrap()).unwrap(), vec![7, -8, 32767]);
        save_npy(&path, &[&[1, 2], &[3, 4]]).unwrap();
        let text = String::from_utf8_lossy(&std::fs::read(&path).unwrap()).to_string();
        assert!(text.contains("'shape': (2, 2)"));
    }
}
