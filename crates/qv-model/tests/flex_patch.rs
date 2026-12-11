//! The vendored CPU backend (vendor/burn-flex) runs element loops in parallel above 64K elements and
//! fills random tensors in parallel chunks: same results as the sequential arithmetic, and dropout
//! masks with the right rate.

use burn::prelude::*;
use burn::tensor::{DeviceType, Distribution};

fn device() -> Device {
    Device::enumerate(DeviceType::Flex)[0].clone()
}

fn values(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 250.0).collect()
}

fn tensor(v: &[f32]) -> Tensor<1> {
    Tensor::<1>::from_data(TensorData::new(v.to_vec(), [v.len()]), &device())
}

fn read(t: Tensor<1>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= 1e-6 * y.abs().max(1.0), "element {i}: {x} vs {y}");
    }
}

#[test]
fn parallel_element_loops_match_the_arithmetic() {
    for n in [1000, 65_536, 300_007] {
        let a = values(n);
        let b: Vec<f32> = a.iter().rev().copied().collect();
        close(&read(tensor(&a) + tensor(&b)), &a.iter().zip(&b).map(|(x, y)| x + y).collect::<Vec<_>>());
        close(&read(tensor(&a) * tensor(&b)), &a.iter().zip(&b).map(|(x, y)| x * y).collect::<Vec<_>>());
        close(&read(tensor(&a) * 3.5), &a.iter().map(|x| x * 3.5).collect::<Vec<_>>());
        close(&read(tensor(&a) - 0.25), &a.iter().map(|x| x - 0.25).collect::<Vec<_>>());
        close(&read(tensor(&a).exp()), &a.iter().map(|x| x.exp()).collect::<Vec<_>>());
        close(&read(burn::tensor::activation::sigmoid(tensor(&a))), &a.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect::<Vec<_>>());
    }
}

#[test]
fn parallel_random_fills_have_the_right_rate_and_vary() {
    let n = 1_000_003;
    let a = read(Tensor::<1>::random([n], Distribution::Bernoulli(0.1), &device()));
    let b = read(Tensor::<1>::random([n], Distribution::Bernoulli(0.1), &device()));
    let mean = a.iter().sum::<f32>() / n as f32;
    assert!((mean - 0.1).abs() < 0.002, "Bernoulli(0.1) mean {mean}");
    assert!(a.iter().all(|&x| x == 0.0 || x == 1.0));
    assert_ne!(a, b, "two draws must differ");
    // Chunks are independent: the first two 16K chunks differ.
    assert_ne!(a[..16_384], a[16_384..32_768]);
    let u = read(Tensor::<1>::random([n], Distribution::Default, &device()));
    let mean = u.iter().sum::<f32>() / n as f32;
    assert!((mean - 0.5).abs() < 0.002 && u.iter().all(|&x| (0.0..1.0).contains(&x)), "uniform mean {mean}");
}
