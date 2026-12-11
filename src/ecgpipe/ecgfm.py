"""Learned features: embeddings from the frozen ECG-FM foundation model.

ECG-FM (Wang Lab, 2024) is a 90.9M-parameter transformer pretrained on millions of
ECGs by hiding parts of the signal and learning to fill them in (wav2vec 2.0 style).
We never retrain it; we only read out its internal representation.

Steps for one ECG:
    (2500, 12) at 250 Hz
      -> resample to 500 Hz, the rate ECG-FM was trained on        (5000, 12)
      -> z-score each lead (ECG-FM's own normalisation)
      -> cut into two 5-second segments, ECG-FM's input length    (2, 12, 2500)
      -> encoder output, averaged over time                        (2, 768)
      -> average of the two segments                               (768,)

Requires the separate "fairseq" environment (setup/setup_ecgfm_env.sh), because
fairseq-signals needs older library versions than the main environment.
"""
import os

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

CKPT_REPO = "wanglab/ecg-fm"                          # Hugging Face repository
CKPT_FILE = "mimic_iv_ecg_physionet_pretrained.pt"    # pretrained only: no diagnosis labels used
SEG = 2500                                            # 5 s at 500 Hz
EMB_DIM = 768                                         # size of one embedding


def download_checkpoint(local_dir):
    """Download the pretrained weights once (about 1 GB) and return the local path."""
    from huggingface_hub import hf_hub_download     # imported here: only needed once
    return hf_hub_download(CKPT_REPO, CKPT_FILE, local_dir=str(local_dir))


def preprocess(ecg):
    """(2500, 12) array at 250 Hz -> float32 array (2, 12, 2500) at 500 Hz."""
    # Polyphase resampling by 2/1 doubles the rate with an anti-aliasing filter.
    x = resample_poly(np.asarray(ecg, dtype=np.float64), 2, 1, axis=0)   # (5000, 12)
    # Each lead to mean 0 and standard deviation 1 (small constant avoids division by 0).
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)
    x = x.T                                                              # (12, 5000)
    # First and second 5-second halves, stacked as two separate model inputs.
    return np.stack([x[:, :SEG], x[:, SEG:2 * SEG]]).astype(np.float32)


def load_model(ckpt_path, device="cuda"):
    """Build ECG-FM from its checkpoint, in evaluation mode (no dropout), on the device."""
    # fairseq_signals only exists in the "fairseq" environment, so it is imported inside
    # the function; the rest of the package can still be used without it.
    from fairseq_signals.models import build_model_from_checkpoint
    model = build_model_from_checkpoint(checkpoint_path=str(ckpt_path))
    return model.eval().to(device)


def embed_batch(model, ecgs, device="cuda"):
    """(B, 2500, 12) ECGs -> (B, 768) float32 embeddings."""
    import torch
    # Preprocess every ECG of the batch on the CPU first.
    segs = np.stack([preprocess(e) for e in ecgs])            # (B, 2, 12, 2500)
    B = segs.shape[0]
    # The model sees each 5 s segment as its own sample: 2B inputs of shape (12, 2500).
    src = torch.from_numpy(segs.reshape(B * 2, 12, SEG)).to(device)
    with torch.no_grad():                                     # inference only, no gradients
        out = model.extract_features(src, padding_mask=None)["x"]   # (2B, time steps, 768)
        # Mean over time steps, then mean over the two segments of each ECG.
        emb = out.mean(dim=1).reshape(B, 2, -1).mean(dim=1)
    return emb.float().cpu().numpy()


class WaveformReader:
    """Read single ECGs from an EchoNext waveform .npy file with plain file reads.

    np.load(mmap_mode="r") keeps every page it has touched in memory, so reading the
    16 GB training file that way grew the process until the batch job was killed
    (after about 22k ECGs). Here each row is read with os.pread and the operating
    system is told right away that the pages can be dropped from its cache.
    """

    def __init__(self, path):
        self.fd = os.open(str(path), os.O_RDONLY)            # low-level file handle for pread
        # Parse the .npy header to learn the shape, dtype and where the data starts.
        with open(path, "rb") as f:
            version = np.lib.format.read_magic(f)
            shape, fortran, dtype = np.lib.format._read_array_header(f, version)
            self.offset = f.tell()
        assert not fortran and len(shape) == 4 and shape[1:] == (1, 2500, 12), shape
        self.dtype, self.n = dtype, shape[0]
        self.row_bytes = 2500 * 12 * dtype.itemsize          # bytes of one ECG

    def get(self, row):
        """Return ECG number `row` as a (2500, 12) array."""
        # Rows are stored one after another, so row r starts r * row_bytes after the header.
        pos = self.offset + int(row) * self.row_bytes
        buf = os.pread(self.fd, self.row_bytes, pos)
        assert len(buf) == self.row_bytes, f"short read at row {row}"
        if hasattr(os, "posix_fadvise"):                     # Linux: free the cache pages
            os.posix_fadvise(self.fd, pos, self.row_bytes, os.POSIX_FADV_DONTNEED)
        return np.frombuffer(buf, dtype=self.dtype).reshape(2500, 12)

    def close(self):
        os.close(self.fd)


def embed_split(model, waveform_path, rows, batch=64, device="cuda", progress=True,
                part_dir=None, part_size=5000):
    """Embed the ECGs at the given row numbers of a waveform file -> (len(rows), 768).

    With part_dir, every block of `part_size` ECGs is saved as part_XXXX.npy. If the job
    is killed, a re-run loads the finished parts and continues where it stopped.
    """
    reader = WaveformReader(waveform_path)
    if part_dir is not None:
        os.makedirs(part_dir, exist_ok=True)
    parts = []                                               # finished blocks of embeddings
    for p0 in range(0, len(rows), part_size):
        chunk = rows[p0:p0 + part_size]
        f = None if part_dir is None else os.path.join(part_dir, f"part_{p0 // part_size:04d}.npy")
        # Reuse a finished part from an earlier run.
        if f is not None and os.path.exists(f):
            e = np.load(f)
            if len(e) == len(chunk):
                parts.append(e)
                continue
        # Embed this block batch by batch (64 ECGs per forward pass fits easily on one GPU).
        out = []
        for i in range(0, len(chunk), batch):
            r = chunk[i:i + batch]
            out.append(embed_batch(model, np.stack([reader.get(j) for j in r]), device))
        e = np.concatenate(out)
        if f is not None:
            # Write to a temporary name first, then rename: a crash can never leave a
            # half-written part file that a later run would trust.
            np.save(f + ".tmp.npy", e)
            os.replace(f + ".tmp.npy", f)
        parts.append(e)
        if progress:
            print(f"{p0 + len(chunk)}/{len(rows)}", flush=True)
    reader.close()
    return np.concatenate(parts)


def split_rows(derived_dir, split):
    """Label table of a split: ids, labels and the row of each ECG in the waveform file."""
    return pd.read_csv(f"{derived_dir}/echonext_{split}_valid.csv")
