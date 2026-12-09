"""PIPELINE: Dataset preparation and melody feature extraction."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import zlib
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import pretty_midi
from sklearn.model_selection import GroupShuffleSplit

from .midi import Note

HAND_WRITTEN: dict[str, list[tuple[float, float, int]]] = {
    "twinkle": [
        (0.0, 0.6, 60), (0.6, 1.2, 60), (1.2, 1.8, 67), (1.8, 2.4, 67),
        (2.4, 3.0, 69), (3.0, 3.6, 69), (3.6, 4.8, 67),
        (4.8, 5.4, 65), (5.4, 6.0, 65), (6.0, 6.6, 64), (6.6, 7.2, 64),
        (7.2, 7.8, 62), (7.8, 8.4, 62), (8.4, 9.6, 60),
    ],
    "ode_to_joy": [
        (0.0, 0.5, 64), (0.5, 1.0, 64), (1.0, 1.5, 65), (1.5, 2.0, 67),
        (2.0, 2.5, 67), (2.5, 3.0, 65), (3.0, 3.5, 64), (3.5, 4.0, 62),
        (4.0, 4.5, 60), (4.5, 5.0, 60), (5.0, 5.5, 62), (5.5, 6.0, 64),
        (6.0, 7.0, 64), (7.0, 7.5, 62), (7.5, 8.0, 62),
    ],
    "mary_had_a_little_lamb": [
        (0.0, 0.5, 64), (0.5, 1.0, 62), (1.0, 1.5, 60), (1.5, 2.0, 62),
        (2.0, 2.5, 64), (2.5, 3.0, 64), (3.0, 4.0, 64),
        (4.0, 4.5, 62), (4.5, 5.0, 62), (5.0, 6.0, 62),
        (6.0, 6.5, 64), (6.5, 7.0, 67), (7.0, 8.0, 67),
    ],
    "happy_birthday": [
        (0.0, 0.4, 60), (0.4, 0.8, 60), (0.8, 1.6, 62), (1.6, 2.4, 60),
        (2.4, 3.2, 65), (3.2, 4.8, 64),
        (4.8, 5.2, 60), (5.2, 5.6, 60), (5.6, 6.4, 62), (6.4, 7.2, 60),
        (7.2, 8.0, 67), (8.0, 9.6, 65),
    ],
    "fur_elise_opening": [
        (0.0, 0.3, 76), (0.3, 0.6, 75), (0.6, 1.2, 76), (1.2, 1.5, 75),
        (1.5, 1.8, 76), (1.8, 2.1, 71), (2.1, 2.4, 74), (2.4, 2.7, 72),
        (2.7, 3.6, 69),
    ],
}


def extract_test_melody(row: pd.Series, window_sec: float = 15.0) -> list[Note] | None:
    """Extract skyline melody from a MAESTRO test window."""
    try:
        pm = pretty_midi.PrettyMIDI(row["midi_path"])
    except Exception:
        return None
    all_notes: list[Note] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            if n.start >= row["start_sec"] and n.end <= row["end_sec"]:
                all_notes.append(Note(
                    n.start - row["start_sec"],
                    n.end - row["start_sec"],
                    n.pitch,
                ))
    if len(all_notes) < 10:
        return None
    mel = skyline(all_notes)
    return mel if len(mel) >= 5 else None


def _build_test_melodies_main(config_path: str) -> None:
    import yaml
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    dcfg = cfg["data"]
    out_dir = Path(dcfg["output_dir"]) / "test_melodies"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_target = cfg["generation"]["n_test_melodies"]

    # Save hand-written melodies
    for name, notes_raw in HAND_WRITTEN.items():
        notes = [Note(s, e, p) for s, e, p in notes_raw]
        pm = notes_to_pretty_midi(notes)
        pm.write(str(out_dir / f"handwritten_{name}.mid"))
    print(f"Saved {len(HAND_WRITTEN)} hand-written melodies")

    # Load MAESTRO test split
    manifest_path = Path(dcfg["output_dir"]) / "manifest.csv"
    if not manifest_path.exists():
        print("manifest.csv not found — skipping MAESTRO test melodies")
        print("Run data/filter_maestro.py first.")
        return

    manifest = pd.read_csv(manifest_path)
    test_rows = manifest[manifest["split"] == "test"].reset_index(drop=True)

    # Stratify by style
    saved = 0
    per_style = n_target // 2
    for style in ("baroque", "romantic"):
        style_rows = test_rows[test_rows["style"] == style]
        count = 0
        for _, row in style_rows.iterrows():
            if count >= per_style:
                break
            mel = extract_test_melody(row, dcfg["window_sec"])
            if mel is None:
                continue
            pm = notes_to_pretty_midi(mel)
            fname = f"maestro_{style}_{row['window_id']}.mid"
            pm.write(str(out_dir / fname))
            count += 1
            saved += 1
        print(f"  {style}: {count} melodies saved")

    print(f"Total test melodies: {saved + len(HAND_WRITTEN)} in {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    _build_test_melodies_main(args.config)


def notes_from_pretty_midi(pm, exclude_drums: bool = True) -> list[Note]:
    notes: list[Note] = []
    for inst in pm.instruments:
        if exclude_drums and inst.is_drum:
            continue
        for n in inst.notes:
            notes.append(Note(n.start, n.end, n.pitch, n.velocity))
    return sorted(notes, key=lambda n: n.start)


def split_skyline(notes: list[Note]) -> tuple[list[Note], list[Note]]:
    """Return skyline melody notes and the remaining accompaniment notes."""
    skyline_notes = skyline([
        Note(note.start, note.end, note.pitch, note.velocity) for note in notes
    ])
    melody_keys = {
        (note.start, note.end, note.pitch) for note in skyline_notes
    }
    melody = [
        note for note in notes
        if (note.start, note.end, note.pitch) in melody_keys
    ]
    accompaniment = [
        note for note in notes
        if (note.start, note.end, note.pitch) not in melody_keys
    ]
    return melody, accompaniment


# ---------------------------------------------------------------------------
# Block 1: Key-invariant harmony
# ---------------------------------------------------------------------------

def _tonic_pc(notes: list[Note]) -> int:
    """Estimate tonic pitch class via Krumhansl major profile."""
    profile = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
               2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
    counts = [0.0] * 12
    for n in notes:
        counts[n.pitch % 12] += 1.0
    best_k, best_s = 0, -1e9
    for k in range(12):
        s = sum(counts[(k + i) % 12] * profile[i] for i in range(12))
        if s > best_s:
            best_s, best_k = s, k
    return best_k


def harmony_features(notes: list[Note]) -> dict[str, float]:
    """
    Key-invariant harmony features.
    All pitch-class histograms are rotated so tonic = index 0.
    """
    if not notes:
        return {k: 0.0 for k in [
            "pc_entropy", "non_diatonic_ratio",
            "major_third_rate", "minor_third_rate",
            "major_sixth_rate", "minor_sixth_rate",
            "dom7_rate", "dim7_rate",
        ]}

    tonic = _tonic_pc(notes)
    major_scale = {0, 2, 4, 5, 7, 9, 11}

    counts = np.zeros(12)
    for n in notes:
        counts[(n.pitch - tonic) % 12] += 1.0
    counts /= counts.sum() + 1e-9

    pc_entropy = float(-np.sum(counts * np.log2(counts + 1e-9)))
    non_diatonic = float(sum(counts[i] for i in range(12) if i not in major_scale))

    # Vertical interval rates: look at simultaneous note pairs
    frame_sec = 0.05
    t_end = max(n.end for n in notes)
    frames = int(t_end / frame_sec) + 1
    intervals: list[int] = []
    for f in range(frames):
        t = f * frame_sec
        active = [n.pitch for n in notes if n.start <= t < n.end]
        active.sort()
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                intervals.append((active[j] - active[i]) % 12)

    total = len(intervals) + 1e-9
    major_third = sum(1 for iv in intervals if iv == 4) / total
    minor_third = sum(1 for iv in intervals if iv == 3) / total
    major_sixth = sum(1 for iv in intervals if iv == 9) / total
    minor_sixth = sum(1 for iv in intervals if iv == 8) / total
    dom7 = sum(1 for iv in intervals if iv == 10) / total
    dim7 = sum(1 for iv in intervals if iv == 6) / total

    return {
        "pc_entropy": pc_entropy,
        "non_diatonic_ratio": non_diatonic,
        "major_third_rate": major_third,
        "minor_third_rate": minor_third,
        "major_sixth_rate": major_sixth,
        "minor_sixth_rate": minor_sixth,
        "dom7_rate": dom7,
        "dim7_rate": dim7,
    }


# ---------------------------------------------------------------------------
# Block 2: Texture
# ---------------------------------------------------------------------------

def texture_features(notes: list[Note], melody_notes: list[Note] | None = None) -> dict[str, float]:
    """
    Chord spread, polyphony, and fraction of accompaniment above melody.
    melody_notes: if provided, used to compute skyline_dominance and clash_rate.
    """
    if not notes:
        return {k: 0.0 for k in [
            "mean_chord_spread", "p90_chord_spread",
            "mean_polyphony", "frac_above_melody",
        ]}

    frame_sec = 0.05
    t_end = max(n.end for n in notes)
    frames = int(t_end / frame_sec) + 1

    spreads, polyphonies = [], []
    for f in range(frames):
        t = f * frame_sec
        active = [n.pitch for n in notes if n.start <= t < n.end]
        if active:
            spreads.append(max(active) - min(active))
            polyphonies.append(len(active))

    mean_spread = float(np.mean(spreads)) if spreads else 0.0
    p90_spread = float(np.percentile(spreads, 90)) if spreads else 0.0
    mean_poly = float(np.mean(polyphonies)) if polyphonies else 0.0

    frac_above = 0.0
    if melody_notes:
        above = sum(1 for n in notes
                    for m in melody_notes
                    if abs(n.start - m.start) < frame_sec and n.pitch > m.pitch)
        frac_above = above / (len(notes) + 1e-9)

    return {
        "mean_chord_spread": mean_spread,
        "p90_chord_spread": p90_spread,
        "mean_polyphony": mean_poly,
        "frac_above_melody": frac_above,
    }


# ---------------------------------------------------------------------------
# Block 3: Tempo-invariant rhythm and articulation
# ---------------------------------------------------------------------------

def rhythm_features(notes: list[Note]) -> dict[str, float]:
    """
    Coefficient of variation of IOIs, log-IOI ratio histogram (5 bins),
    and legato/overlap ratio. All tempo-invariant.
    """
    if len(notes) < 2:
        return {k: 0.0 for k in [
            "ioi_cv", "log_ioi_ratio_b0", "log_ioi_ratio_b1",
            "log_ioi_ratio_b2", "log_ioi_ratio_b3", "log_ioi_ratio_b4",
            "legato_ratio",
        ]}

    onsets = sorted(n.start for n in notes)
    iois = [onsets[i + 1] - onsets[i] for i in range(len(onsets) - 1)]
    iois = [x for x in iois if x > 1e-4]  # drop near-zero

    if not iois:
        return {k: 0.0 for k in [
            "ioi_cv", "log_ioi_ratio_b0", "log_ioi_ratio_b1",
            "log_ioi_ratio_b2", "log_ioi_ratio_b3", "log_ioi_ratio_b4",
            "legato_ratio",
        ]}

    ioi_arr = np.array(iois)
    ioi_cv = float(np.std(ioi_arr) / (np.mean(ioi_arr) + 1e-9))

    log_ratios = [math.log(iois[i + 1] / (iois[i] + 1e-9))
                  for i in range(len(iois) - 1)]
    hist, _ = np.histogram(log_ratios, bins=5, range=(-2.0, 2.0), density=True)
    hist = hist / (hist.sum() + 1e-9)

    # Legato: fraction of note pairs where note ends after next note starts
    sorted_notes = sorted(notes, key=lambda n: n.start)
    overlaps = sum(
        1 for i in range(len(sorted_notes) - 1)
        if sorted_notes[i].end > sorted_notes[i + 1].start
    )
    legato_ratio = overlaps / (len(sorted_notes) - 1)

    return {
        "ioi_cv": ioi_cv,
        "log_ioi_ratio_b0": float(hist[0]),
        "log_ioi_ratio_b1": float(hist[1]),
        "log_ioi_ratio_b2": float(hist[2]),
        "log_ioi_ratio_b3": float(hist[3]),
        "log_ioi_ratio_b4": float(hist[4]),
        "legato_ratio": legato_ratio,
    }


# ---------------------------------------------------------------------------
# Combined feature vector
# ---------------------------------------------------------------------------

def extract_all(
    notes: list[Note],
    melody_notes: list[Note] | None = None,
    block: str = "all",
) -> np.ndarray:
    """
    Extract feature vector from accompaniment notes.
    block: 'harmony', 'texture', 'rhythm', or 'all'
    """
    feats: dict[str, float] = {}
    if block in ("harmony", "all"):
        feats.update(harmony_features(notes))
    if block in ("texture", "all"):
        feats.update(texture_features(notes, melody_notes))
    if block in ("rhythm", "all"):
        feats.update(rhythm_features(notes))
    return np.array(list(feats.values()), dtype=np.float32)


# ---------------------------------------------------------------------------
# Distribution metrics
# ---------------------------------------------------------------------------

def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """JSD between two probability distributions (already normalized)."""
    p = p / (p.sum() + 1e-9)
    q = q / (q.sum() + 1e-9)
    m = 0.5 * (p + q)
    def kl(a, b):
        return float(np.sum(a * np.log2(a / (b + 1e-9) + 1e-9)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def wasserstein1(samples_p: np.ndarray, samples_q: np.ndarray) -> float:
    """1-Wasserstein distance between two 1D sample sets."""
    from scipy.stats import wasserstein_distance
    return float(wasserstein_distance(samples_p, samples_q))


# ---------------------------------------------------------------------------
# Additional metrics
# ---------------------------------------------------------------------------

def pitch_class_entropy(notes: list[Note]) -> float:
    counts = np.zeros(12)
    for n in notes:
        counts[n.pitch % 12] += 1.0
    counts /= counts.sum() + 1e-9
    return float(-np.sum(counts * np.log2(counts + 1e-9)))


def fourgram_repetition_rate(notes: list[Note]) -> float:
    """Fraction of 4-grams of pitch intervals that are repeated."""
    pitches = [n.pitch for n in sorted(notes, key=lambda n: n.start)]
    if len(pitches) < 5:
        return 0.0
    intervals = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]
    grams = [tuple(intervals[i:i + 4]) for i in range(len(intervals) - 3)]
    if not grams:
        return 0.0
    from collections import Counter
    counts = Counter(grams)
    repeated = sum(v for v in counts.values() if v > 1)
    return repeated / len(grams)


def skyline_dominance(
    melody_notes: list[Note], accompaniment_notes: list[Note]
) -> float:
    """
    Fraction of melody onsets where the melody pitch is the highest sounding pitch.
    """
    if not melody_notes:
        return 1.0
    dominant = 0
    for m in melody_notes:
        acc_active = [n.pitch for n in accompaniment_notes
                      if n.start <= m.start < n.end]
        if not acc_active or m.pitch >= max(acc_active):
            dominant += 1
    return dominant / len(melody_notes)


def melody_clash_rate(
    melody_notes: list[Note], accompaniment_notes: list[Note],
    semitone_threshold: int = 1,
) -> float:
    """
    Fraction of accompaniment notes that clash with the melody
    (within semitone_threshold semitones, sounding simultaneously).
    """
    if not accompaniment_notes or not melody_notes:
        return 0.0
    clashes = 0
    for a in accompaniment_notes:
        for m in melody_notes:
            if a.start < m.end and a.end > m.start:
                if abs(a.pitch - m.pitch) <= semitone_threshold:
                    clashes += 1
                    break
    return clashes / len(accompaniment_notes)


# ---------------------------------------------------------------------------
# Composer → style mapping
# ---------------------------------------------------------------------------
BAROQUE_COMPOSERS = {"Bach", "Scarlatti", "Handel"}
ROMANTIC_COMPOSERS = {"Chopin", "Liszt"}

def _style(composer: str) -> Optional[str]:
    """Return 'baroque', 'romantic', or None if not in scope."""
    for name in BAROQUE_COMPOSERS:
        if name.lower() in composer.lower():
            return "baroque"
    for name in ROMANTIC_COMPOSERS:
        if name.lower() in composer.lower():
            return "romantic"
    return None


def load_and_filter(csv_path: str) -> pd.DataFrame:
    """Load MAESTRO CSV, drop transcriptions and out-of-scope composers."""
    df = pd.read_csv(csv_path)
    # Drop rows with "/" in canonical_composer (e.g. Bach/Liszt transcriptions)
    df = df[~df["canonical_composer"].str.contains("/", na=False)].copy()
    df["style"] = df["canonical_composer"].apply(_style)
    df = df[df["style"].notna()].copy()
    return df


def cap_performances(df: pd.DataFrame, max_perfs: int, seed: int) -> pd.DataFrame:
    """Keep at most max_perfs performances per (composer, title)."""
    rng = random.Random(seed)
    rows = []
    for _, group in df.groupby(["canonical_composer", "canonical_title"]):
        idxs = list(group.index)
        if len(idxs) > max_perfs:
            idxs = rng.sample(idxs, max_perfs)
        rows.extend(idxs)
    return df.loc[rows].reset_index(drop=True)


def piece_disjoint_split(
    df: pd.DataFrame, seed: int
) -> pd.DataFrame:
    """
    Split by (canonical_composer, canonical_title) so no piece appears in
    more than one split. Ratios: 70/15/15.
    """
    work_ids = (df["canonical_composer"] + " | " + df["canonical_title"]).values

    # First split: 70% train, 30% temp
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, groups=work_ids))

    # Second split: 50/50 on temp → val and test (each ~15% of total)
    temp_df = df.iloc[temp_idx]
    temp_works = work_ids[temp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel, test_rel = next(gss2.split(temp_df, groups=temp_works))

    split = np.empty(len(df), dtype=object)
    split[train_idx] = "train"
    split[temp_idx[val_rel]] = "val"
    split[temp_idx[test_rel]] = "test"
    df = df.copy()
    df["split"] = split
    return df


def cut_windows(
    row: pd.Series,
    midi_dir: str,
    window_sec: float,
    max_windows: int,
    seed: int = 42,
) -> list[dict]:
    """
    Sample non-overlapping windows across the full performance.
    Returns list of dicts with window metadata (no actual MIDI slicing here;
    slicing happens at training time using start_sec / end_sec).
    """
    midi_path = os.path.join(midi_dir, row["midi_filename"])
    duration = float(row["duration"])
    available = int(duration // window_sec)
    n = min(max_windows, available)
    if n == 0:
        return []
    path_seed = seed ^ zlib.crc32(midi_path.encode("utf-8"))
    rng = random.Random(path_seed)
    positions = []
    for bucket in range(n):
        bucket_start = bucket * available // n
        bucket_end = (bucket + 1) * available // n
        positions.append(rng.randrange(bucket_start, bucket_end))
    positions.sort()
    windows = []
    for i in positions:
        windows.append({
            "midi_path": midi_path,
            "start_sec": i * window_sec,
            "end_sec": (i + 1) * window_sec,
            "style": row["style"],
            "split": row["split"],
            "composer": row["canonical_composer"],
            "title": row["canonical_title"],
            "window_id": f"{Path(midi_path).stem}_w{i:02d}",
        })
    return windows


def _filter_maestro_main(config_path: str) -> None:
    import yaml  # only needed at runtime
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    dcfg = cfg["data"]
    csv_path = dcfg["maestro_csv"]
    midi_dir = dcfg["maestro_midi_dir"]
    out_dir = Path(dcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = dcfg["random_seed"]

    print("Loading MAESTRO CSV...")
    df = load_and_filter(csv_path)
    print(f"After filtering: {len(df)} performances")
    print("Composer counts:")
    print(df["canonical_composer"].value_counts().to_string())

    df = cap_performances(df, dcfg["max_perfs_per_work"], seed)
    print(f"After capping {dcfg['max_perfs_per_work']} perfs/work: {len(df)} performances")

    df = piece_disjoint_split(df, seed)

    # Cut windows
    all_windows = []
    for _, row in df.iterrows():
        all_windows.extend(
            cut_windows(
                row, midi_dir, dcfg["window_sec"],
                dcfg["max_windows_per_perf"], seed,
            )
        )

    manifest = pd.DataFrame(all_windows)
    manifest_path = out_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"\nManifest saved to {manifest_path}")

    # Print counts
    counts: dict = {}
    for style in ("baroque", "romantic"):
        counts[style] = {}
        for split in ("train", "val", "test"):
            n = len(manifest[(manifest.style == style) & (manifest.split == split)])
            counts[style][split] = n
            print(f"  {style:10s} {split:5s}: {n:4d} windows")

    with open(out_dir / "split_counts.json", "w") as f:
        json.dump(counts, f, indent=2)
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    _filter_maestro_main(args.config)


def main() -> None:
    """Build MAESTRO manifest or test melodies depending on --test-melodies flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--test-melodies",
        action="store_true",
        help="Build test melody MIDIs from the manifest instead of filtering MAESTRO",
    )
    args = parser.parse_args()
    if args.test_melodies:
        _build_test_melodies_main(args.config)
    else:
        _filter_maestro_main(args.config)


def skyline(notes: Sequence[Note], frame_sec: float = 0.01) -> list[Note]:
    """
    Extract the melody as the highest sounding pitch at each onset.

    Algorithm: for each note onset, if no higher-pitched note is already
    sounding, include this note in the melody. Ties broken by pitch (higher wins).

    Args:
        notes: sequence of Note objects, any order.
        frame_sec: unused (kept for API compatibility); extraction is onset-based.

    Returns:
        List of Note objects forming the skyline melody, sorted by start time.
    """
    if not notes:
        return []

    # Sort by start time, then by pitch descending (highest first at same onset)
    sorted_notes = sorted(notes, key=lambda n: (n.start, -n.pitch))

    melody: list[Note] = []
    # Track the highest pitch currently sounding at each onset
    # We keep a running "ceiling" of active notes
    active: list[Note] = []  # notes currently sounding

    for note in sorted_notes:
        # Remove notes that have ended before this onset
        active = [a for a in active if a.end > note.start]
        # Include this note only if it is the highest at its onset
        if not active or note.pitch >= max(a.pitch for a in active):
            melody.append(note)
        active.append(note)

    return sorted(melody, key=lambda n: n.start)


def skyline_from_pretty_midi(pm_instrument) -> list[Note]:
    """Extract skyline from a pretty_midi Instrument object."""
    notes = [Note(n.start, n.end, n.pitch) for n in pm_instrument.notes]
    return skyline(notes)


def skyline_from_midi_file(midi_path: str) -> list[Note]:
    """
    Load a MIDI file and extract the skyline across all non-drum tracks.
    Returns notes sorted by start time.
    """
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(midi_path)
    all_notes: list[Note] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        all_notes.extend(Note(n.start, n.end, n.pitch) for n in inst.notes)
    return skyline(all_notes)


def notes_to_pretty_midi(notes: list[Note], tempo: float = 120.0) -> "pretty_midi.PrettyMIDI":
    """Convert a list of Note objects to a single-track PrettyMIDI object."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    inst = pretty_midi.Instrument(program=0, name="melody")
    for n in notes:
        inst.notes.append(pretty_midi.Note(
            velocity=80, pitch=n.pitch, start=n.start, end=n.end
        ))
    pm.instruments.append(inst)
    return pm
