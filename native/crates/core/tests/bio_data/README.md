# Bioinformatics fixtures

Synthetic files written by independent Python code from the published specifications (standard
library `zlib`, `bz2`, `lzma`, `struct`; h5py for `.h5ad`), with the expected answers. No patient or
database records.

- `cram30/`, `cram31_csi/`: CRAM 3.0 and 3.1, CRAI, and CSI-indexed BAM, VCF and BED past 512 Mb.
- `interop/`: BAM + BAI, bgzip VCF + TBI, BCF 2.2.
- `tables/`: `.h5ad` (90 cells, 40 genes, made up) and mzML.
