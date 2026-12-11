//! Where the loader's time goes: the stages of `mic_noise` on 2000 rows (`cargo test --release -p qv-data
//! loader_stages -- --ignored --nocapture`).
use super::*;
use std::time::Instant;

#[test]
#[ignore]
fn loader_stages() {
    let n = 2000;
    let norm = (vec![-6.0f32; N_MELS], vec![3.0f32; N_MELS]);
    let mut rng = Rng(5);
    let x: Vec<f32> = (0..n * N_MELS).map(|i| if (i / N_MELS / 20) % 2 == 0 { 1.0 + 0.3 * rng.f() } else { -2.0 + 0.1 * rng.f() }).collect();
    let t = Instant::now();
    let w = noise_wave(0, 500.0, 50.0, (n - 1) * 160 + 528, &mut rng);
    let t_wave = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let band = qv_audio::resample::to_16k(&w, qv_audio::SAMPLE_RATE);
    let t_band = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let rows: Vec<f32> = FBANK.with(|f| f.compute(&band[64..band.len() - 64])).into_iter().map(f32::exp).collect();
    let t_fb = t.elapsed().as_secs_f64();
    let p = power(&x, &norm);
    let t = Instant::now();
    for k in 0..14 {
        std::hint::black_box(contrast(&p, &rows, (k as f32 - 7.0).exp()));
    }
    let t_con = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut y = x.clone();
    mic_noise(&mut y, &norm, &mut rng, 15.0, None, None);
    let t_all = t.elapsed().as_secs_f64();
    let bank = bank::NoiseBank::new(60.0);
    let t = Instant::now();
    let mut y = x.clone();
    mic_noise(&mut y, &norm, &mut rng, 15.0, None, Some(&bank));
    let t_bank = t.elapsed().as_secs_f64();
    let us = |s: f64| s * 1e6 / n as f64;
    println!("per row (us): noise_wave {:.2}, band limit {:.2}, fbank {:.2}, 14 contrasts {:.2}; mic_noise {:.2}, from the bank {:.2}", us(t_wave), us(t_band), us(t_fb), us(t_con), us(t_all), us(t_bank));
}
