use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// libcuda.so.1 could not be opened (no driver on this machine).
    NoDriver(String),
    /// A driver entry point is missing from the loaded library.
    Symbol(String),
    Cuda {
        call: &'static str,
        code: i32,
        name: String,
        msg: String,
    },
    /// The driver's PTX JIT failed; `log` is its error log.
    Jit {
        code: i32,
        log: String,
    },
    /// A host-side check failed before anything was sent to the device.
    Invalid(String),
    /// The PTX interpreter hit a fault (bad address, misalignment, divergence, unknown instruction).
    Sim(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::NoDriver(e) => write!(f, "no CUDA driver: {e}"),
            Error::Symbol(s) => write!(f, "libcuda has no {s}"),
            Error::Cuda { call, code, name, msg } => write!(f, "{call} failed: {name} ({code}): {msg}"),
            Error::Jit { code, log } => write!(f, "PTX JIT failed ({code}):\n{log}"),
            Error::Invalid(s) => write!(f, "invalid: {s}"),
            Error::Sim(s) => write!(f, "sim: {s}"),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn invalid<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(msg.into()))
}
