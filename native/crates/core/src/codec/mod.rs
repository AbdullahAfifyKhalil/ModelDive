//! Small generic decoders shared by the format readers (FlatBuffers, HDF5, MessagePack, ...).
//! All of them treat their input as untrusted: every read is bounds-checked and errors are values.

pub mod blosc;
pub mod bzip2;
pub mod flatbuf;
pub mod hdf5;
pub mod ubjson;
pub mod msgpack;
pub mod npickle;
pub mod proto;
pub mod sstable;
pub mod szip;
pub mod textproto;
pub mod xml;
pub mod xz;
pub mod zstd;
