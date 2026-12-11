//! The data side of training, free of Burn: data.rs (shards, the corpus, mixing and augmentation,
//! the seeded loader) moved from qv unchanged, `open_corpus` over `DataArgs`, the X6 list and its
//! producer threads, prep of feature shards, and the reference from the quran.com API.
pub mod args;
pub mod corpus;
pub mod data;
pub mod exclude;
pub mod fetch;
pub mod held;
pub mod par;
pub mod prep;
pub mod stages;
pub mod x6;

pub use args::{DataArgs, Flags};
pub use corpus::open_corpus;
