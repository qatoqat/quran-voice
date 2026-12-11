//! Weight averaging: the mean of every parameter over a run's last checkpoints (as v5 was made from
//! steps 1500–3000), usually a little better than the last checkpoint alone.

use anyhow::{Result, ensure};
use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::prelude::*;
use qv_model::{Model, ModelConfig};
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct AverageArgs {
    /// Run folder whose config.json the checkpoints were trained with.
    #[arg(long)]
    pub run: PathBuf,
    /// Where to write the averaged model (.bpk).
    #[arg(long)]
    pub out: PathBuf,
    /// Checkpoints to average.
    #[arg(required = true, num_args = 2..)]
    pub ckpts: Vec<PathBuf>,
}

/// Running sums of every float parameter, in visiting order.
struct Sum {
    sums: Vec<Vec<f32>>,
    at: usize,
}

impl ModuleVisitor for Sum {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let v = param.val().into_data().try_to_vec::<f32>().expect("float parameters are f32");
        match self.sums.get_mut(self.at) {
            Some(s) => s.iter_mut().zip(v).for_each(|(s, x)| *s += x),
            None => self.sums.push(v),
        }
        self.at += 1;
    }
}

/// Replaces every float parameter with its mean, in the same order.
struct SetMean {
    means: Vec<Vec<f32>>,
    at: usize,
    device: Device,
}

impl ModuleMapper for SetMean {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let mean = std::mem::take(&mut self.means[self.at]);
        self.at += 1;
        let device = self.device.clone();
        param.map(|t| {
            let dims = t.dims();
            Tensor::<D>::from_data(TensorData::new(mean, dims), &device)
        })
    }
}

pub fn run(a: AverageArgs) -> Result<()> {
    let cfg = ModelConfig::load(a.run.join("config.json")).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let device = crate::train::device("flex");
    let load = |p: &Path| -> Model { cfg.init(&device).load_file(p) };
    let mut sum = Sum { sums: Vec::new(), at: 0 };
    for c in &a.ckpts {
        ensure!(c.is_file(), "no checkpoint {}", c.display());
        sum.at = 0;
        load(c).visit(&mut sum);
        ensure!(sum.at == sum.sums.len(), "{} has a different set of parameters", c.display());
    }
    let n = a.ckpts.len() as f32;
    let means = sum.sums.into_iter().map(|v| v.into_iter().map(|x| x / n).collect()).collect();
    let model = load(&a.ckpts[0]).map(&mut SetMean { means, at: 0, device: device.clone() });
    model.save_file(&a.out).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    println!("averaged {} checkpoints into {}", a.ckpts.len(), a.out.display());
    Ok(())
}
