"""Reference-disjoint IQA metadata and native subjective-score readers.

No tensor/image dependency is needed to inspect a dataset or reproduce a split.
All scores are converted to higher-is-better quality using a fixed published
scale, never by fitting minima/maxima on validation or test labels.
"""
from __future__ import annotations

import csv
import hashlib
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

DATASETS = ("live", "csiq", "tid2013", "kadid10k")
SCORE_SCALES = {
    "live": (0.0, 100.0, True),
    "csiq": (0.0, 1.0, True),
    "tid2013": (0.0, 9.0, False),
    # The KADID column is called DMOS but ratings run from bad=1 to excellent=5.
    "kadid10k": (1.0, 5.0, False),
}
IMAGE_SUFFIXES = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageRecord:
    dist_path: str
    ref_path: str
    raw_score: float
    score: float
    reference_id: str


def normalize_score(value: float, score_range, lower_better: bool) -> float:
    low, high = map(float, score_range)
    value = float(value)
    if not all(math.isfinite(x) for x in (low, high, value)) or high <= low:
        raise ValueError("Scores and scale bounds must be finite, with high > low.")
    scaled = (value - low) / (high - low)
    # Native LIVE realigned DMOS occasionally lies outside 0..100. Do not clip.
    return 1.0 - scaled if lower_better else scaled


class _Images:
    def __init__(self, root: Path):
        self.root = root
        self._index = None

    def find(self, name: str, folders: Iterable[str] = ()) -> Path:
        name = str(name).strip().replace("\\", "/")
        if not name:
            raise ValueError("Empty image filename in label file.")
        entry = Path(name)
        candidates = [entry] if entry.is_absolute() else [self.root / name]
        candidates += [self.root / folder / name for folder in folders]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        if self._index is None:
            self._index = {}
            for path in self.root.rglob("*"):
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                    self._index.setdefault(path.name.lower(), []).append(path)
        matches = self._index.get(entry.name.lower(), [])
        # Prefer a role-specific folder to disambiguate identical basenames.
        preferred = [p for p in matches if any(
            folder.lower() in [part.lower() for part in p.relative_to(self.root).parts[:-1]]
            for folder in folders
        )]
        matches = preferred or matches
        # Also resolve case-only extension/path differences on Linux.
        if len(matches) > 1 and not entry.is_absolute():
            suffix_matches = [p for p in matches
                              if p.relative_to(self.root).as_posix().lower().endswith(name.lower())]
            matches = suffix_matches or matches
        if len(matches) == 1:
            return matches[0].resolve()
        if len(matches) > 1:
            raise ValueError("Ambiguous image filename %r: %s" % (name, matches))
        raise FileNotFoundError("Image %r was not found below %s (searched %s)." %
                                (name, self.root, list(folders)))


def _label(root: Path, names: Iterable[str]) -> Path:
    names = tuple(names)
    for name in names:
        path = root / name
        if path.is_file():
            return path
    children = {p.name.lower(): p for p in root.iterdir() if p.is_file()}
    for name in names:
        if name.lower() in children:
            return children[name.lower()]
    raise FileNotFoundError(
        "No native label file under %s. Expected one of %s. For a converted "
        "pair CSV, pass --label_file, --score_range LOW HIGH and "
        "--score_direction explicitly; its scale cannot safely be inferred." % (root, names)
    )


def _csv_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        first = sample.splitlines()[0] if sample else ""
        if not first:
            raise ValueError("Empty label file: %s" % path)
        if "\t" in first:
            rows = csv.DictReader(handle, delimiter="\t")
        elif "," in first:
            rows = csv.DictReader(handle)
        elif ";" in first:
            rows = csv.DictReader(handle, delimiter=";")
        else:
            headers = handle.readline().strip().split()
            rows = (dict(zip(headers, line.split())) for line in handle if line.strip())
        for row in rows:
            yield {str(key).strip().lower(): str(value).strip()
                   for key, value in row.items() if key is not None}


def _field(row, keys, path):
    for key in keys:
        if key in row and row[key]:
            return row[key]
    raise ValueError("Missing one of %s in %s; available columns: %s" %
                     (keys, path, list(row)))


def _pair_csv(path: Path):
    for row in _csv_rows(path):
        dist = _field(row, ("dis_image", "dist_img", "distorted_image", "dist_path"), path)
        ref = _field(row, ("ref_image", "ref_img", "reference_image", "ref_path"), path)
        score = float(_field(row, ("rating", "dmos", "mos", "score"), path))
        yield dist, ref, score


def _live_csv(path):
    """Read server LIVE.csv, preserving its original raw dmos column."""
    for row in _csv_rows(path):
        dist = _field(row, ("dis_image", "dist_img", "distorted_image", "dist_path"), path)
        ref = _field(row, ("ref_image", "ref_img", "reference_image", "ref_path"), path)
        score = float(_field(row, ("dmos",), path))
        yield dist, ref, score


def _kadid_csv(path):
    """Prefer preserved raw ratings in the server's rewritten dmos.csv.

    The server copy contains normalized dmos/rating columns alongside the
    original 1..5 values in dmos_original. The public release has only dmos.
    """
    for row in _csv_rows(path):
        dist = _field(row, ("dist_img", "dis_image", "distorted_image", "dist_path"), path)
        ref = _field(row, ("ref_img", "ref_image", "reference_image", "ref_path"), path)
        raw = _field(row, ("dmos_original", "dmos"), path)
        yield dist, ref, float(raw)


def _mat_string(value):
    """Unwrap MATLAB cell strings without relying on fragile [0][i][0] shapes."""
    import numpy as np
    while isinstance(value, np.ndarray):
        if value.size == 1:
            value = value.reshape(-1)[0]
        elif value.dtype.kind in {"U", "S"}:
            return "".join(str(x) for x in value.reshape(-1)).strip()
        else:
            raise ValueError("Unexpected MATLAB reference-name shape: %s" % (value.shape,))
    if isinstance(value, bytes):
        return value.decode("utf-8").strip()
    return str(value).strip()


def _live(root, path, include_reference_copies=False):
    from scipy.io import loadmat
    import numpy as np
    labels = loadmat(path)
    field = "dmos_new" if "dmos_new" in labels else "dmos"
    if field not in labels or "orgs" not in labels:
        raise ValueError("LIVE MAT labels must contain dmos/dmos_new and orgs: %s" % path)
    scores = np.asarray(labels[field]).reshape(-1)
    originals = np.asarray(labels["orgs"]).reshape(-1).astype(bool)
    ref_file = _label(root, ("refnames_all.mat",))
    ref_data = loadmat(ref_file)
    refs = np.asarray(ref_data["refnames_all"]).reshape(-1)
    native_names = ["%s/img%d.bmp" % (kind, n)
                    for kind, count in (("jp2k", 227), ("jpeg", 233), ("wn", 174),
                                        ("gblur", 174), ("fastfading", 174))
                    for n in range(1, count + 1)]
    if not (len(scores) == len(originals) == len(refs) == len(native_names)):
        raise ValueError("LIVE native labels/reference map must describe 982 images.")
    for name, ref, score, original in zip(native_names, refs, scores, originals):
        if include_reference_copies or not original:
            yield name, _mat_string(ref), float(score)


def _csiq_text(path):
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.strip().split()
            if not fields or fields[0].startswith("#"):
                continue
            if len(fields) != 2:
                raise ValueError("Expected image DMOS at %s:%d" % (path, line_number))
            name, raw = fields
            try:
                score = float(raw)
            except ValueError:
                if line_number == 1 and raw.lower() in {"dmos", "score"}:
                    continue
                raise
            basename = Path(name).name
            ref = basename.split(".")[0] + ".png"
            yield name, ref, score


def _csiq_xlsx(path):
    """Read exactly one CSIQ table, preferring the official all_by_image sheet.

    The release duplicates all 866 scores in all_by_distortion. Combining
    sheets would duplicate every image. The workbook's distortion descriptions
    also differ from filenames in the official dst_imgs.zip.
    """
    from openpyxl import load_workbook
    types = {
        "noise": "AWGN", "awgn": "AWGN", "blur": "BLUR",
        "jpeg 2000": "jpeg2000", "jpeg2000": "jpeg2000",
        "jpeg": "jpeg", "contrast": "contrast", "fnoise": "fnoise",
    }
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheets = sorted(book, key=lambda sheet: sheet.title.lower() != "all_by_image")
        for sheet in sheets:
            header = None
            rows = []
            for values in sheet.iter_rows(values_only=True):
                keys = [str(v).strip().lower().replace(" ", "_") if v is not None else "" for v in values]
                if "dmos" in keys and ("image" in keys or "filename" in keys):
                    header = keys
                    continue
                if header is None or not values or all(v is None for v in values):
                    continue
                row = dict(zip(header, values))
                if row.get("dmos") is None:
                    continue
                value = row.get("image", row.get("filename"))
                if isinstance(value, (int, float)) and float(value).is_integer():
                    value = int(value)
                image = str(value).strip()
                if image.lower().endswith(".png") and image.count(".") >= 3:
                    name = image
                    ref = image.split(".")[0] + ".png"
                else:
                    kind = row.get("dst_type", row.get("distortion_type"))
                    level = row.get("dst_lev", row.get("distortion_level"))
                    if kind is None or level is None:
                        raise ValueError("CSIQ workbook needs image/dst_type/dst_lev/dmos columns.")
                    kind = types.get(str(kind).strip().lower(), str(kind).strip())
                    stem = image.rsplit(".", 1)[0] if image.lower().endswith(".png") else image
                    level = int(level) if float(level).is_integer() else level
                    name = "%s.%s.%s.png" % (stem, kind, level)
                    ref = stem + ".png"
                rows.append((name, ref, float(row["dmos"])))
            if rows:
                yield from rows
                return
        raise ValueError("No CSIQ table with image, distortion and DMOS columns found.")
    finally:
        book.close()


def _tid(root, path):
    with path.open("r", encoding="utf-8-sig") as handle:
        lines = [line.split() for line in handle if line.strip()]
    if path.name.lower() == "mos.txt":
        # Official mos.txt has one MOS per distorted image in lexicographic order.
        directory = next((root / name for name in ("distorted_images", "dst_imgs", "distorted")
                          if (root / name).is_dir()), None)
        if directory is None:
            raise FileNotFoundError("TID2013 mos.txt requires a distorted_images or dst_imgs folder.")
        names = sorted(p.name for p in directory.iterdir()
                       if p.is_file() and p.suffix.lower() == ".bmp")
        if len(names) != len(lines) or any(len(fields) != 1 for fields in lines):
            raise ValueError("TID2013 mos.txt/image count mismatch or malformed MOS values.")
        rows = ((name, float(fields[0])) for name, fields in zip(names, lines))
    else:
        def named_rows():
            for fields in lines:
                if len(fields) != 2:
                    raise ValueError("TID2013 labels must contain MOS image-name: %s" % path)
                # Accept both official score/name and name/score exports.
                if Path(fields[0]).suffix.lower() in IMAGE_SUFFIXES:
                    yield fields[0], float(fields[1])
                else:
                    yield fields[1], float(fields[0])
        rows = named_rows()
    for name, score in rows:
        stem = Path(name).name.split("_")[0]
        yield name, stem + ".BMP", score


def load_records(dataset, root, label_file=None, *, score_range=None, lower_better=None,
                 live_reference_policy="exclude"):
    """Read native labels, or an explicitly described converted pair CSV.

    Converted CSV labels require both score_range and lower_better because their
    provenance and direction cannot be inferred from a generic 'rating' field.
    Native labels use the fixed scales in SCORE_SCALES. No labels are clipped.
    LIVE's default "exclude" policy preserves the existing 779-distortion
    protocol. Explicit "keep" retains all label rows, including reference
    copies and DMOS-zero rows; labels are never filtered by their score.
    """
    dataset = dataset.lower()
    if dataset not in DATASETS:
        raise ValueError("Unsupported dataset: %s" % dataset)
    if live_reference_policy not in ("keep", "exclude"):
        raise ValueError("live_reference_policy must be 'keep' or 'exclude'.")
    keep_live_references = dataset == "live" and live_reference_policy == "keep"
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError("Dataset directory does not exist: %s" % root)
    if (score_range is None) != (lower_better is None):
        raise ValueError("Specify both score_range and lower_better, or neither.")
    if label_file:
        path = Path(label_file).expanduser()
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError("Label file does not exist: %s" % path)
    else:
        names = {
            "live": ("dmos.mat", "dmos_realigned.mat", "LIVE.csv"),
            "csiq": ("csiq.DMOS.xlsx", "csiq_label.txt"),
            "tid2013": ("mos_with_names.txt", "mos.txt"),
            "kadid10k": ("dmos.csv",),
        }[dataset]
        try:
            path = _label(root, names)
        except FileNotFoundError:
            # This server keeps only a rounded 1-DMOS CSIQ.csv. Use the
            # unmodified publisher workbook bundled with its provenance.
            bundled = Path(__file__).resolve().parent / "metadata" / "CSIQ" / "csiq.DMOS.xlsx"
            if dataset != "csiq" or not bundled.is_file():
                raise
            path = bundled
    bundled_root = Path(__file__).resolve().parent / "metadata"
    try:
        path.relative_to(bundled_root)
        label_source = "bundled_official_original"
    except ValueError:
        label_source = "explicit" if label_file else "dataset_directory"
    native = True
    if dataset == "live" and path.suffix.lower() == ".mat":
        rows = _live(root, path, include_reference_copies=keep_live_references)
    elif dataset == "live" and path.name.lower() == "live.csv":
        rows = _live_csv(path)
    elif dataset == "csiq" and path.suffix.lower() == ".xlsx":
        rows = _csiq_xlsx(path)
    elif dataset == "csiq" and path.name.lower() == "csiq_label.txt":
        rows = _csiq_text(path)
    elif dataset == "tid2013" and path.name.lower() in {"mos.txt", "mos_with_names.txt"}:
        rows = _tid(root, path)
    elif dataset == "kadid10k" and path.name.lower() == "dmos.csv":
        rows = _kadid_csv(path)
    else:
        native = False
        if score_range is None:
            raise ValueError("Converted labels need explicit --score_range and --score_direction: %s" % path)
        rows = _pair_csv(path)
    scale = SCORE_SCALES[dataset] if score_range is None else (*map(float, score_range), bool(lower_better))
    # Validate the scale even if a malformed file yields no rows.
    normalize_score(scale[0], scale[:2], scale[2])
    images = _Images(root)
    records = []
    seen = set()
    skipped_reference_copies = 0
    retained_reference_copies = 0
    for dist, ref, raw in rows:
        dist_path = images.find(dist, ("dst_imgs", "dst_imgs_all", "distorted_images", "images"))
        ref_path = images.find(ref, ("src_imgs", "refimgs", "reference_images", "images"))
        if dist_path == ref_path:
            if keep_live_references:
                retained_reference_copies += 1
            else:
                skipped_reference_copies += 1
                continue
        # Do not infer LIVE reference copies from score==0: true distortions can
        # have that score. Native LIVE removal is driven by its official orgs.
        if dataset == "live" and (path.name.lower() == "live.csv" or keep_live_references):
            # Audit copies by their actual content, never infer from score=0.
            # In keep mode this only counts them; it does not remove any row.
            try:
                if Path(dist_path).read_bytes() == Path(ref_path).read_bytes():
                    if keep_live_references:
                        if dist_path != ref_path:
                            retained_reference_copies += 1
                    else:
                        skipped_reference_copies += 1
                        continue
            except OSError as exc:
                raise OSError("Could not verify LIVE reference copy %s against %s: %s" %
                              (dist_path, ref_path, exc)) from exc
        identity = str(dist_path).casefold()
        if identity in seen:
            raise ValueError("Duplicate distorted image in labels: %s" % dist_path)
        seen.add(identity)
        try:
            reference_id = ref_path.relative_to(root).as_posix().casefold()
        except ValueError:
            reference_id = ref_path.as_posix().casefold()
        records.append(ImageRecord(str(dist_path), str(ref_path), float(raw),
                                   normalize_score(raw, scale[:2], scale[2]), reference_id))
    if not records:
        raise ValueError("No distorted-image records loaded from %s" % path)
    if dataset == "live" and path.name.lower() == "live.csv" and not keep_live_references:
        if skipped_reference_copies != 203 or len(records) != 779:
            raise ValueError("LIVE.csv must have exactly 203 byte-identical reference copies "
                             "and 779 distorted images; found %d copies and %d distorted rows. "
                             "Refusing to infer originals from normalized scores." %
                             (skipped_reference_copies, len(records)))
    if dataset == "live" and not native and len(records) != 779 and not keep_live_references:
        raise ValueError("Converted LIVE labels must already exclude reference copies "
                         "and contain 779 distorted images; got %d. Prefer LIVE.csv "
                         "with raw dmos or the native MAT/orgs metadata." % len(records))
    records.sort(key=lambda record: (record.reference_id, record.dist_path.casefold()))
    metadata = {
        "dataset": dataset, "root": str(root), "label_file": str(path),
        "label_source": label_source,
        "label_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "native_labels": native,
        "normalization": {"low": scale[0], "high": scale[1], "lower_better": scale[2],
                          "formula": "1 - (raw-low)/(high-low)" if scale[2] else "(raw-low)/(high-low)",
                          "clipped": False},
        "num_images": len(records),
        "num_references": len({r.reference_id for r in records}),
        "raw_score_min": min(r.raw_score for r in records),
        "raw_score_max": max(r.raw_score for r in records),
        "skipped_reference_copies": skipped_reference_copies,
    }
    if keep_live_references:
        metadata.update(live_reference_policy="keep",
                        zero_raw_labels=sum(row.raw_score == 0 for row in records),
                        retained_reference_copies=retained_reference_copies,
                        retained_reference_copies_detection="same_path_or_byte_identical")
    return records, metadata


def split_records(records, seed):
    """Split sorted reference IDs in a local RNG; Hamilton rounding of 7:1:2.

    Fractional ties favor validation, then training, then test. Thus 25
    references produce 17/3/5, 29 produce 20/3/6 and 81 produce 57/8/16.
    Input order and the process-global RNG have no influence on the split.
    """
    refs = sorted({record.reference_id for record in records})
    if len(refs) < 3:
        raise ValueError("At least three reference images are required for train/val/test.")
    rng = random.Random(int(seed))
    rng.shuffle(refs)
    n = len(refs)
    weights = (7, 1, 2)
    counts = [n * weight // 10 for weight in weights]
    priority = {1: 0, 0: 1, 2: 2}
    remainders = sorted(range(3), key=lambda i: (-(n * weights[i] % 10), priority[i]))
    for i in remainders[:n - sum(counts)]:
        counts[i] += 1
    if min(counts) == 0:
        raise ValueError("Too few reference images for nonempty 7:1:2 splits.")
    groups = {}
    start = 0
    ordered_records = sorted(records, key=lambda record: (record.reference_id, record.dist_path.casefold()))
    for name, count in zip(("train", "val", "test"), counts):
        selected = set(refs[start:start + count])
        groups[name] = [record for record in ordered_records if record.reference_id in selected]
        start += count
    return groups


def manifest_rows(records):
    """Return JSON/CSV-ready rows without importing a tensor framework."""
    return [asdict(record) for record in records]
