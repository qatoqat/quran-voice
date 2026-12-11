use anyhow::Result;
use arrow_array::{Array, RecordBatch, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// Prints the schema, row count and value counts of low-cardinality string columns.
pub fn run(path: &Path) -> Result<()> {
    let b = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path)?)?;
    for f in b.schema().fields() {
        println!("{}: {:?}", f.name(), f.data_type());
    }
    println!("rows: {}", b.metadata().file_metadata().num_rows());
    let mut counts: HashMap<String, BTreeMap<String, usize>> = HashMap::new();
    for batch in b.with_batch_size(512).build()? {
        let batch: RecordBatch = batch?;
        for (i, f) in batch.schema().fields().iter().enumerate() {
            if let Some(s) = batch.column(i).as_any().downcast_ref::<StringArray>() {
                let m = counts.entry(f.name().clone()).or_default();
                for r in 0..s.len() {
                    if m.len() < 60 || m.contains_key(s.value(r)) {
                        *m.entry(s.value(r).chars().take(80).collect()).or_default() += 1;
                    }
                }
            }
        }
    }
    for (k, m) in counts {
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        println!("{k}: {:?}", &v[..v.len().min(12)]);
    }
    Ok(())
}
