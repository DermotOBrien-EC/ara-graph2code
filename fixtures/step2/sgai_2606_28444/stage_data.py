"""Host-side staging tool for the S-GAI (arXiv:2606.28444) tabular fixture.

Downloads MNIST, Fashion-MNIST, and CIFAR-10 and writes each split as a
CODE-FREE CSV pixel matrix (one flattened image per row) for Step-2 arm-A
staging. This script is NEVER staged to the reproduction agent; only its
output CSV directory (``--out``) is passed as ``synth --data``.

Design notes (see fixtures/step2/sgai_2606_28444/README.md):

* Pixel intensities are the raw 0-255 values, flattened row-major: MNIST /
  Fashion-MNIST to 784, CIFAR-10 to 3072 (R,G,B planes concatenated, the
  torchvision/`kriz` layout). The paper evaluates "flattened raw pixels".
  They are written in FLOAT form (``128.0``, not ``128``) on purpose: the
  rel-std-v2 anti-hardcode perturbation (execute.py) jitters every numeric cell
  into a fractional, possibly out-of-[0,255] value (``128`` -> ``128.37``,
  ``255`` -> ``260.4``). A module that infers an integer/``uint8`` pixel dtype
  from an integer-looking CSV then crashes or wraps on the perturbed leg, which
  left the anti-hardcode guard INCONCLUSIVE in the first S-GAI run. Presenting
  the pixels as floats nudges the reproduction module to a float dtype, so the
  perturbed values parse and the guard reaches a CONCLUSIVE verdict. The numeric
  magnitude is unchanged (``128.0`` standardises identically to ``128``), so the
  reported init/accuracy is unaffected.
* ONE CSV per dataset, named exactly ``MNIST.csv`` / ``Fashion-MNIST.csv`` /
  ``CIFAR-10.csv`` so the dataset name equals the filename stem (the staged
  brief's ``dataset`` vocabulary) and the exact-key comparator matches. Each
  file holds BOTH splits, distinguished by a non-numeric ``split`` column
  (``train``/``test``); the agent filters it.
* The first two columns (``split``, ``label``) are NON-NUMERIC strings
  (``train``/``test`` and ``class_<k>``). This is deliberate: the rel-std-v2
  anti-hardcode perturbation (execute.py) jitters every *numeric* column, so a
  numeric label/split column would be corrupted (3 -> ~3.5), breaking or
  confounding the perturbed leg. Categorical columns are skipped by the
  perturbation (only the pixel FEATURES move), and classification accuracy is
  invariant to label permutation, so this does not affect reproduction.

Usage (host, sandbox OFF for network):
    .venv-step2/bin/python fixtures/step2/sgai_2606_28444/stage_data.py \
        --out out/fresh_papers/data_sgai
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import pickle
import struct
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

# Pinned SHA-256 of every downloaded artifact (canonical HTTPS sources), keyed by
# "<datasetdir>/<filename>". CIFAR-10 is unpickled, so an unverified download or a
# poisoned cache would be arbitrary-code-execution during staging (Codex review):
# every file is downloaded atomically and hash-verified BEFORE it is trusted
# (cache reuse OR unpickle). An unpinned key is refused rather than trusted.
_EXPECTED_SHA256 = {
    "mnist/train-images-idx3-ubyte.gz": (
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609"
    ),
    "mnist/train-labels-idx1-ubyte.gz": (
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"
    ),
    "mnist/t10k-images-idx3-ubyte.gz": (
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"
    ),
    "mnist/t10k-labels-idx1-ubyte.gz": (
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"
    ),
    "fashion/train-images-idx3-ubyte.gz": (
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84"
    ),
    "fashion/train-labels-idx1-ubyte.gz": (
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"
    ),
    "fashion/t10k-images-idx3-ubyte.gz": (
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073"
    ),
    "fashion/t10k-labels-idx1-ubyte.gz": (
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5"
    ),
    "cifar/cifar-10-python.tar.gz": (
        "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
    ),
}

# Download mirrors. Each entry: (filename, [candidate URLs in preference order]).
_MNIST_BASE = "https://ossci-datasets.s3.amazonaws.com/mnist"
_FASHION_BASES = [
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com",
]
_IDX_NAMES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
_CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


def _hash_key(dst: Path) -> str:
    return f"{dst.parent.name}/{dst.name}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _verify(path: Path, key: str) -> None:
    expected = _EXPECTED_SHA256.get(key)
    if expected is None:
        raise RuntimeError(f"no pinned SHA-256 for {key!r}; refusing to trust it")
    actual = _sha256(path)
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {key}: got {actual}, expected {expected}"
        )


def _download(url: str, dst: Path) -> None:
    """Download ``url`` to ``dst`` atomically, verifying the pinned hash on the
    temp file BEFORE it becomes the trusted cache artifact."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    # URLs come only from the fixed https/http constants above, and every byte is
    # SHA-256-verified against the pin before being trusted (S310: no dynamic scheme).
    req = urllib.request.Request(  # noqa: S310
        url, headers={"User-Agent": "ara-step2-stage/1.0"}
    )
    tmp = dst.parent / (dst.name + ".tmp")
    try:
        with (
            urllib.request.urlopen(req, timeout=120) as resp,  # noqa: S310
            tmp.open("wb") as fh,
        ):
            fh.write(resp.read())
        _verify(tmp, _hash_key(dst))
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def _download_first(urls: list[str], dst: Path) -> None:
    key = _hash_key(dst)
    if dst.exists() and dst.stat().st_size > 0:
        # Never trust a cached file that does not match the pinned hash (a
        # poisoned or partial cache); re-download it.
        if _sha256(dst) == _EXPECTED_SHA256.get(key):
            return
        print(f"    cached {dst.name} failed hash check; re-downloading")
        dst.unlink()
    last: Exception | None = None
    for url in urls:
        try:
            _download(url, dst)
            return
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            last = exc
            print(f"    mirror failed ({exc}); trying next")
    raise RuntimeError(f"all mirrors failed for {dst.name}") from last


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, n, rows, cols = struct.unpack(">IIII", fh.read(16))
        if magic != 2051:
            raise ValueError(f"bad image magic {magic} in {path}")
        buf = fh.read(n * rows * cols)
    return np.frombuffer(buf, dtype=np.uint8).reshape(n, rows * cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, n = struct.unpack(">II", fh.read(8))
        if magic != 2049:
            raise ValueError(f"bad label magic {magic} in {path}")
        buf = fh.read(n)
    return np.frombuffer(buf, dtype=np.uint8)


def _load_idx_dataset(cache: Path, base_urls: dict[str, list[str]]) -> dict:
    files = {}
    for key, name in _IDX_NAMES.items():
        dst = cache / name
        _download_first(base_urls[key], dst)
        files[key] = dst
    return {
        "train_x": _read_idx_images(files["train_images"]),
        "train_y": _read_idx_labels(files["train_labels"]),
        "test_x": _read_idx_images(files["test_images"]),
        "test_y": _read_idx_labels(files["test_labels"]),
    }


def _load_cifar(cache: Path) -> dict:
    tgz = cache / "cifar-10-python.tar.gz"
    _download_first([_CIFAR_URL], tgz)
    train_x, train_y = [], []
    test_x, test_y = None, None
    with tarfile.open(tgz, "r:gz") as tar:
        for member in tar.getmembers():
            base = Path(member.name).name
            if base.startswith("data_batch_"):
                d = pickle.load(tar.extractfile(member), encoding="bytes")  # noqa: S301
                train_x.append(np.asarray(d[b"data"], dtype=np.uint8))
                train_y.append(np.asarray(d[b"labels"], dtype=np.uint8))
            elif base == "test_batch":
                d = pickle.load(tar.extractfile(member), encoding="bytes")  # noqa: S301
                test_x = np.asarray(d[b"data"], dtype=np.uint8)
                test_y = np.asarray(d[b"labels"], dtype=np.uint8)
    return {
        "train_x": np.concatenate(train_x, axis=0),
        "train_y": np.concatenate(train_y, axis=0),
        "test_x": test_x,
        "test_y": test_y,
    }


def _write_dataset_csv(path: Path, data: dict) -> None:
    """Write one dataset (both splits) as a single CSV: columns
    ``split,label,px0..px{D-1}``. ``split`` and ``label`` are non-numeric."""
    d = int(data["train_x"].shape[1])
    header = "split,label," + ",".join(f"px{i}" for i in range(d)) + "\n"
    ntr, nte = int(data["train_x"].shape[0]), int(data["test_x"].shape[0])
    print(f"  writing {path.name}: train {ntr} + test {nte} x {d}")
    with path.open("w") as fh:
        fh.write(header)
        for split, xkey, ykey in (
            ("train", "train_x", "train_y"),
            ("test", "test_x", "test_y"),
        ):
            images, labels = data[xkey], data[ykey]
            n = int(images.shape[0])
            chunk = 5000
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                block = images[start:end]
                lab = labels[start:end]
                lines = [
                    f"{split},class_{int(lab[i])},"
                    + ",".join(f"{v:.1f}" for v in block[i].tolist())
                    for i in range(end - start)
                ]
                fh.write("\n".join(lines))
                fh.write("\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="staged CSV output dir")
    ap.add_argument("--cache", default=None, help="download cache dir")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else out.parent / "data_sgai_cache"

    mnist_urls = {k: [f"{_MNIST_BASE}/{v}"] for k, v in _IDX_NAMES.items()}
    fashion_urls = {
        k: [f"{b}/{v}" for b in _FASHION_BASES] for k, v in _IDX_NAMES.items()
    }

    print("MNIST")
    _write_dataset_csv(
        out / "MNIST.csv", _load_idx_dataset(cache / "mnist", mnist_urls)
    )

    print("Fashion-MNIST")
    _write_dataset_csv(
        out / "Fashion-MNIST.csv", _load_idx_dataset(cache / "fashion", fashion_urls)
    )

    print("CIFAR-10")
    _write_dataset_csv(out / "CIFAR-10.csv", _load_cifar(cache / "cifar"))

    print("done ->", out)


if __name__ == "__main__":
    main()
