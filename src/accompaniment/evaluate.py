"""PIPELINE: Evaluation metrics and classifier workflows."""

from __future__ import annotations
from .train import CACHE_SCHEMA, INVALID_WINDOW_POLICY, SEQUENCE_POLICY
from pathlib import Path
import argparse
import argparse, json, pickle
import hashlib
import json
import numpy as np
import yaml


# Source: src/accompaniment/research/evaluation/evaluate.py
# ---------------------------------------------------------------------------
# Note loading
# ---------------------------------------------------------------------------

def load_notes(midi_path: str) -> list:
    import pretty_midi
    from .midi import Note
    pm = pretty_midi.PrettyMIDI(midi_path)
    notes = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            notes.append(Note(n.start, n.end, n.pitch, n.velocity))
    return notes


def load_window_notes(
    row: dict,
    performance_cache: dict[str, list] | None = None,
) -> list:
    """Slice a manifest window from a performance parsed once per file."""
    midi_path = str(row["midi_path"])
    if performance_cache is not None and midi_path in performance_cache:
        performance_notes = performance_cache[midi_path]
    else:
        performance_notes = load_notes(midi_path)
        if performance_cache is not None:
            performance_cache[midi_path] = performance_notes
    start, end = float(row["start_sec"]), float(row["end_sec"])
    from .midi import Note
    return [
        Note(note.start - start, note.end - start, note.pitch, note.velocity)
        for note in performance_notes
        if note.start >= start and note.end <= end
    ]


def split_by_known_melody(
    all_notes: list,
    melody_notes: list,
    tolerance_sec: float = 0.025,
) -> tuple[list, list, float]:
    """
    Match output melody notes one-to-one by pitch and onset within a tolerance.
    """
    outputs_by_pitch: dict[int, list[tuple[int, object]]] = {}
    for idx, note in sorted(
        enumerate(all_notes), key=lambda item: item[1].start
    ):
        outputs_by_pitch.setdefault(note.pitch, []).append((idx, note))
    melody_by_pitch: dict[int, list] = {}
    for note in sorted(melody_notes, key=lambda item: item.start):
        melody_by_pitch.setdefault(note.pitch, []).append(note)

    matched_indices: set[int] = set()
    matched_melody = []
    for pitch, targets in melody_by_pitch.items():
        candidates = outputs_by_pitch.get(pitch, [])
        candidate_idx = 0
        for target in targets:
            while (
                candidate_idx < len(candidates)
                and candidates[candidate_idx][1].start
                < target.start - tolerance_sec - 1e-9
            ):
                candidate_idx += 1
            if (
                candidate_idx < len(candidates)
                and candidates[candidate_idx][1].start
                <= target.start + tolerance_sec + 1e-9
            ):
                match_idx, match = candidates[candidate_idx]
                matched_indices.add(match_idx)
                matched_melody.append(match)
                candidate_idx += 1

    accompaniment = [
        note for idx, note in enumerate(all_notes) if idx not in matched_indices
    ]
    fraction = len(matched_melody) / len(melody_notes) if melody_notes else float("nan")
    return matched_melody, accompaniment, fraction


# ---------------------------------------------------------------------------
# Bootstrap confidence interval
# ---------------------------------------------------------------------------

def bootstrap_ci(
    values: list[float], stat_fn=np.mean, n: int = 1000, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.array(values)
    stats = [stat_fn(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


# ---------------------------------------------------------------------------
# Memorization: hash-indexed corpus n-gram check
# ---------------------------------------------------------------------------

def build_corpus_ngram_index(
    corpus_notes_list: list[list], n: int = 8
) -> set[tuple[int, ...]]:
    """
    Build a hash set of all pitch-interval n-grams from the corpus.
    Runs in O(total_notes) rather than O(n_generated * n_corpus).
    """
    index: set[tuple[int, ...]] = set()
    for notes in corpus_notes_list:
        pitches = [note.pitch for note in sorted(notes, key=lambda x: x.start)]
        ivs = tuple(pitches[i+1] - pitches[i] for i in range(len(pitches)-1))
        for i in range(len(ivs) - n + 1):
            index.add(ivs[i:i+n])
    return index


def longest_match_against_index(
    gen_notes: list, index: set[tuple[int, ...]], max_n: int = 20
) -> int:
    """Find the longest n-gram in gen_notes that appears in the corpus index."""
    pitches = [n.pitch for n in sorted(gen_notes, key=lambda x: x.start)]
    ivs = tuple(pitches[i+1] - pitches[i] for i in range(len(pitches)-1))
    for n in range(min(max_n, len(ivs)), 0, -1):
        for i in range(len(ivs) - n + 1):
            if ivs[i:i+n] in index:
                return n
    return 0


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / denom
    margin = z * (p*(1-p)/n + z**2/(4*n**2))**0.5 / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def mcnemar_test(correct_a: list[bool], correct_b: list[bool]) -> float:
    from scipy.stats import binom
    b = sum(1 for a, bb in zip(correct_a, correct_b) if a and not bb)
    c = sum(1 for a, bb in zip(correct_a, correct_b) if not a and bb)
    n = b + c
    if n == 0:
        return 1.0
    return min(float(binom.cdf(min(b, c), n, 0.5)) * 2, 1.0)


def wilcoxon_test(x: list[float], y: list[float]) -> float:
    from scipy.stats import wilcoxon
    if len(x) < 2:
        return 1.0
    try:
        _, p = wilcoxon(x, y)
        return float(p)
    except Exception:
        return 1.0


# ---------------------------------------------------------------------------
# Distribution distances
# ---------------------------------------------------------------------------

def compute_jsd_wasserstein(
    gen_notes_list: list[list],
    real_notes_list: list[list],
) -> dict[str, float]:
    """
    Compute JSD and 1-Wasserstein between generated and real distributions
    for: key-normalised pitch class, chord spread, log-IOI ratio, polyphony.
    """
    from .midi import Note
    from .data import harmony_features, texture_features, rhythm_features, jensen_shannon_divergence, wasserstein1, _tonic_pc
    import numpy as np

    def pc_hist(notes_list):
        hists = []
        for notes in notes_list:
            if not notes:
                continue
            tonic = _tonic_pc(notes)
            counts = np.zeros(12)
            for n in notes:
                counts[(n.pitch - tonic) % 12] += 1
            s = counts.sum()
            if s > 0:
                hists.append(counts / s)
        return np.array(hists) if hists else np.zeros((1, 12))

    def spread_samples(notes_list):
        vals = []
        for notes in notes_list:
            tf = texture_features(notes)
            vals.append(tf["mean_chord_spread"])
        return np.array(vals)

    def ioi_samples(notes_list):
        vals = []
        for notes in notes_list:
            rf = rhythm_features(notes)
            vals.append(rf["ioi_cv"])
        return np.array(vals)

    def poly_samples(notes_list):
        vals = []
        for notes in notes_list:
            tf = texture_features(notes)
            vals.append(tf["mean_polyphony"])
        return np.array(vals)

    results = {}

    # Pitch-class JSD (average over all pairs of histograms)
    gen_pc = pc_hist(gen_notes_list)
    real_pc = pc_hist(real_notes_list)
    mean_gen = gen_pc.mean(axis=0)
    mean_real = real_pc.mean(axis=0)
    results["jsd_pitch_class"] = jensen_shannon_divergence(mean_gen, mean_real)

    # 1-Wasserstein on scalar features
    for name, fn in [("chord_spread", spread_samples),
                     ("ioi_cv", ioi_samples),
                     ("polyphony", poly_samples)]:
        g = fn(gen_notes_list)
        r = fn(real_notes_list)
        if len(g) > 0 and len(r) > 0:
            results[f"wasserstein_{name}"] = wasserstein1(g, r)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _evaluation_main(config_path: str) -> None:
    import pandas as pd

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    results_dir = Path(cfg["evaluation"]["results_dir"])
    generation_dir = Path(cfg["generation"].get(
        "output_dir", results_dir / "neural_alignment_v1"
    ))
    evaluation_dir = generation_dir / "evaluation"
    output_paths = (
        evaluation_dir / "evaluation_results.csv",
        evaluation_dir / "evaluation_summary.json",
        evaluation_dir / "figures" / "clf_probs.png",
    )
    existing = [path for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite evaluation output(s): "
            + ", ".join(str(path) for path in existing)
        )
    midi_dir = generation_dir / "midi"
    fig_dir = evaluation_dir / "figures"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    bootstrap_n = cfg["evaluation"]["bootstrap_n"]

    # Load generation manifest
    gen_log_path = generation_dir / "generation_log.csv"
    if not gen_log_path.exists():
        print(f"generation_log.csv not found at {gen_log_path}. Run generate.py first.")
        return
    gen_log = pd.read_csv(gen_log_path)
    gen_log = gen_log[gen_log["status"].isin(("ok", "partial"))].reset_index(drop=True)

    # Load classifier (with class names stored inside)
    clf_path = results_dir / "classifier.pkl"
    if not clf_path.exists():
        print("Classifier not found. Run train_classifier.py first.")
        return
    with open(clf_path, "rb") as f:
        clf_bundle = pickle.load(f)
    clf = clf_bundle["model"]
    class_names = clf_bundle["class_names"]  # e.g. ["baroque", "romantic"]
    baroque_idx = class_names.index("baroque")
    romantic_idx = class_names.index("romantic")

    from .midi import Note
    from .data import extract_all, pitch_class_entropy, fourgram_repetition_rate, skyline_dominance, melody_clash_rate, split_skyline

    rows = []
    generated_note_cache: dict[str, list] = {}
    for _, log_row in gen_log.iterrows():
        stem = log_row["file"]
        mel_id = log_row["melody_id"]
        layer = log_row["layer"]
        style = log_row["style"]

        midi_path = midi_dir / f"{stem}.mid"
        melody_path = midi_dir / f"melody_{mel_id}.mid"

        if not midi_path.exists():
            continue

        midi_key = str(midi_path)
        if midi_key not in generated_note_cache:
            generated_note_cache[midi_key] = load_notes(midi_key)
        all_notes = generated_note_cache[midi_key]
        if not all_notes:
            continue

        # Use known melody for separation (not skyline of output)
        melody_found_fraction = float("nan")
        if melody_path.exists():
            melody_notes = load_notes(str(melody_path))
            melody, accompaniment, melody_found_fraction = split_by_known_melody(
                all_notes, melody_notes
            )
            match_below_threshold = (
                melody_found_fraction < 0.8
                if np.isfinite(melody_found_fraction) else None
            )
            if np.isfinite(melody_found_fraction):
                print(
                    f"  {stem}: melody notes found "
                    f"{melody_found_fraction:.1%}"
                    f"{' — BELOW 80%' if match_below_threshold else ''}"
                )
            else:
                print(f"  {stem}: melody match unavailable (empty reference)")
        else:
            from .data import skyline
            snotes = [Note(n.start, n.end, n.pitch) for n in all_notes]
            mel = skyline(snotes)
            mel_set = {(n.start, n.end, n.pitch) for n in mel}
            melody = [
                n for n in all_notes if (n.start, n.end, n.pitch) in mel_set
            ]
            accompaniment = [
                n for n in all_notes if (n.start, n.end, n.pitch) not in mel_set
            ]
            match_below_threshold = None
            print(f"  {stem}: melody reference missing; skyline fallback used")

        feats = extract_all(accompaniment, melody_notes=melody, block="all")
        clf_pred_idx = clf.predict([feats])[0]
        clf_prob = clf.predict_proba([feats])[0]
        clf_pred_name = class_names[clf_pred_idx]

        # base_amt has style=none — don't score as correct/incorrect
        if style in ("baroque", "romantic"):
            clf_correct = clf_pred_name == style
        else:
            clf_correct = None

        row = {
            "file": stem,
            "layer": layer,
            "mel_id": mel_id,
            "style": style,
            "clf_pred": clf_pred_name,
            "clf_prob_baroque": float(clf_prob[baroque_idx]),
            "clf_prob_romantic": float(clf_prob[romantic_idx]),
            "clf_correct": clf_correct,
            "melody_found_fraction": melody_found_fraction,
            "melody_match_below_80": match_below_threshold,
            "pc_entropy": pitch_class_entropy(accompaniment),
            "fourgram_rep": fourgram_repetition_rate(accompaniment),
            "skyline_dom": (
                skyline_dominance(melody, accompaniment)
                if np.isfinite(melody_found_fraction) and melody_found_fraction >= 0.8
                else np.nan
            ),
            "clash_rate": (
                melody_clash_rate(melody, accompaniment)
                if np.isfinite(melody_found_fraction) and melody_found_fraction >= 0.8
                else np.nan
            ),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(evaluation_dir / "evaluation_results.csv", index=False)
    print(f"Saved {len(df)} rows to {evaluation_dir}/evaluation_results.csv")
    available_matches = df["melody_found_fraction"].dropna()
    if len(available_matches):
        flagged = int((available_matches < 0.8).sum())
        print(
            f"Melody matching summary: mean={available_matches.mean():.1%}, "
            f"below 80%={flagged}/{len(available_matches)}"
        )
    else:
        print("Melody matching summary: no known melody references available")

    # ------------------------------------------------------------------
    # Per-layer accuracy (only for layers with a style label)
    # ------------------------------------------------------------------
    print("\n--- Classifier accuracy by layer (styled outputs only) ---")
    styled = df[df["clf_correct"].notna()].copy()
    styled["clf_correct"] = styled["clf_correct"].astype(bool)
    summary_per_layer = {}
    for layer in styled["layer"].unique():
        sub = styled[styled["layer"] == layer]
        acc = sub["clf_correct"].mean()
        k, n = int(sub["clf_correct"].sum()), len(sub)
        lo, hi = wilson_ci(k, n)
        bs_lo, bs_hi = bootstrap_ci(list(sub["clf_correct"].astype(float)), n=bootstrap_n)
        print(f"  {layer:30s}: acc={acc:.3f} Wilson=[{lo:.3f},{hi:.3f}] "
              f"Bootstrap=[{bs_lo:.3f},{bs_hi:.3f}] n={n}")
        summary_per_layer[layer] = {"accuracy": acc, "wilson_lo": lo, "wilson_hi": hi,
                                    "bootstrap_lo": bs_lo, "bootstrap_hi": bs_hi, "n": n}

    # ------------------------------------------------------------------
    # Paired tests: base_amt vs layer_c_lora (on style probability)
    # ------------------------------------------------------------------
    print("\n--- Paired tests: base_amt vs layer_c_lora ---")
    paired_results = {}
    for style in ("baroque", "romantic"):
        base = df[(df["layer"] == "base_amt")].sort_values("mel_id")
        lc = df[(df["layer"] == "layer_c_lora") & (df["style"] == style)].sort_values("mel_id")
        common = set(base["mel_id"]) & set(lc["mel_id"])
        if len(common) < 2:
            print(f"  {style}: not enough paired samples")
            continue
        base_c = base[base["mel_id"].isin(common)].sort_values("mel_id")
        lc_c = lc[lc["mel_id"].isin(common)].sort_values("mel_id")
        # base_amt has no style label so we can't do McNemar on correctness;
        # use Wilcoxon on style probability shift
        p_wx = wilcoxon_test(
            list(base_c[f"clf_prob_{style}"]),
            list(lc_c[f"clf_prob_{style}"]),
        )
        mean_shift = lc_c[f"clf_prob_{style}"].mean() - base_c[f"clf_prob_{style}"].mean()
        print(f"  {style}: Wilcoxon p={p_wx:.4f}  mean prob shift={mean_shift:+.3f} (n={len(common)})")
        paired_results[style] = {"wilcoxon_p": p_wx, "mean_prob_shift": mean_shift}

    # McNemar between layer_a_scripted and layer_c_lora (both have style labels)
    print("\n--- McNemar: layer_a_scripted vs layer_c_lora ---")
    for style in ("baroque", "romantic"):
        la = styled[(styled["layer"] == "layer_a_scripted") & (styled["style"] == style)].sort_values("mel_id")
        lc = styled[(styled["layer"] == "layer_c_lora") & (styled["style"] == style)].sort_values("mel_id")
        common = set(la["mel_id"]) & set(lc["mel_id"])
        if len(common) < 2:
            continue
        la_c = la[la["mel_id"].isin(common)].sort_values("mel_id")
        lc_c = lc[lc["mel_id"].isin(common)].sort_values("mel_id")
        p_mc = mcnemar_test(list(la_c["clf_correct"]), list(lc_c["clf_correct"]))
        print(f"  {style}: McNemar p={p_mc:.4f} (n={len(common)})")

    # ------------------------------------------------------------------
    # JSD / Wasserstein vs real MAESTRO test distribution
    # ------------------------------------------------------------------
    print("\n--- Distribution distances vs real MAESTRO test set ---")
    manifest_path = Path(cfg["data"]["output_dir"]) / "manifest.csv"
    dist_results = {}
    performance_cache: dict[str, list] = {}
    if manifest_path.exists():
        import pandas as _pd
        manifest = _pd.read_csv(manifest_path)
        for style in ("baroque", "romantic"):
            real_rows = manifest[(manifest["style"] == style) & (manifest["split"] == "test")]
            real_notes_list = []
            for _, rrow in real_rows.iterrows():
                try:
                    notes = load_window_notes(rrow, performance_cache)
                    _melody, accompaniment = split_skyline(notes)
                    real_notes_list.append(accompaniment)
                except Exception as exc:
                    print(f"  Could not load real window {rrow['window_id']}: {exc}")
            if not real_notes_list:
                continue
            for layer in df["layer"].unique():
                sub = df[(df["layer"] == layer) & (df["style"].isin([style, "none"]))]
                gen_notes_list = []
                for _, grow in sub.iterrows():
                    mp = midi_dir / f"{grow['file']}.mid"
                    if mp.exists():
                        try:
                            key_path = str(mp)
                            if key_path not in generated_note_cache:
                                generated_note_cache[key_path] = load_notes(key_path)
                            _melody, accompaniment = split_skyline(
                                generated_note_cache[key_path]
                            )
                            gen_notes_list.append(accompaniment)
                        except Exception as exc:
                            print(f"  Could not load generated file {mp}: {exc}")
                if not gen_notes_list:
                    continue
                dists = compute_jsd_wasserstein(gen_notes_list, real_notes_list)
                key = f"{layer}_{style}"
                dist_results[key] = dists
                print(f"  {layer:30s} {style}: " +
                      " ".join(f"{k}={v:.4f}" for k, v in dists.items()))
    else:
        print("  manifest.csv not found — skipping distribution distances")

    # ------------------------------------------------------------------
    # Memorization check against corpus
    # ------------------------------------------------------------------
    print("\n--- Memorization check ---")
    mem_results = {}
    if manifest_path.exists():
        import pandas as _pd
        manifest = _pd.read_csv(manifest_path)
        corpus_notes_list = []
        for _, rrow in manifest[manifest["split"] == "train"].iterrows():
            try:
                notes = load_window_notes(rrow, performance_cache)
                _melody, accompaniment = split_skyline(notes)
                corpus_notes_list.append(accompaniment)
            except Exception as exc:
                print(f"  Could not load train window {rrow['window_id']}: {exc}")
        if corpus_notes_list:
            print(f"  Building corpus n-gram index ({len(corpus_notes_list)} windows)...")
            corpus_index = build_corpus_ngram_index(corpus_notes_list, n=8)
            print(f"  Index size: {len(corpus_index)} 8-grams")
            gen_files = df[df["layer"] != "layer_a_scripted"]
            matches = []
            for _, grow in gen_files.iterrows():
                mp = midi_dir / f"{grow['file']}.mid"
                if not mp.exists():
                    continue
                try:
                    key_path = str(mp)
                    if key_path not in generated_note_cache:
                        generated_note_cache[key_path] = load_notes(key_path)
                    _melody, gen_accompaniment = split_skyline(
                        generated_note_cache[key_path]
                    )
                    m = longest_match_against_index(
                        gen_accompaniment, corpus_index
                    )
                    matches.append(m)
                except Exception as exc:
                    print(f"  Could not check memorization for {mp}: {exc}")
            if matches:
                mem_results = {
                    "max_shared_ngram": int(max(matches)),
                    "p95_shared_ngram": float(np.percentile(matches, 95)),
                    "n_clips": len(matches),
                }
                print(f"  Max shared n-gram: {mem_results['max_shared_ngram']}")
                print(f"  95th percentile: {mem_results['p95_shared_ngram']:.1f}")
        else:
            print("  No corpus windows loaded")
    else:
        print("  manifest.csv not found — skipping corpus memorization check")

    # ------------------------------------------------------------------
    # Save summary
    # ------------------------------------------------------------------
    summary = {
        "n_files": len(df),
        "per_layer_accuracy": summary_per_layer,
        "paired_tests": paired_results,
        "distribution_distances": dist_results,
        "memorization": mem_results,
    }
    with open(evaluation_dir / "evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {evaluation_dir}/evaluation_summary.json")

    _make_plots(df, fig_dir)


def _make_plots(df, fig_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, metric in zip(axes, ["clf_prob_baroque", "clf_prob_romantic"]):
            for layer in df["layer"].unique():
                for style in ("baroque", "romantic", "none"):
                    sub = df[(df["layer"] == layer) & (df["style"] == style)][metric]
                    if len(sub) == 0:
                        continue
                    label = f"{layer}\n({style})"
                    ax.scatter([label] * len(sub), sub, alpha=0.5, s=20)
            ax.set_title(metric)
            ax.set_ylabel("probability")
            ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        plt.savefig(str(fig_dir / "clf_probs.png"), dpi=120)
        plt.close()
        print(f"Saved {fig_dir}/clf_probs.png")
    except Exception as e:
        print(f"Plot failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    _evaluation_main(args.config)


# Source: src/accompaniment/research/evaluation/nll_eval.py
def _nll_decomposed(
    model, ids_t: torch.Tensor, lbl_t: torch.Tensor, mask_t: torch.Tensor
) -> dict[str, float | int]:
    """Return causal teacher-forced NLL and event-field decompositions."""
    import torch
    from torch.cuda.amp import autocast

    with torch.no_grad(), autocast():
        out = model(input_ids=ids_t, attention_mask=mask_t, labels=lbl_t)

    logits = out.logits
    _, length, _ = logits.shape
    log_probs = torch.nn.functional.log_softmax(logits[:, :-1, :], dim=-1)
    shift_labels = lbl_t[:, 1:].contiguous()
    valid = (shift_labels >= 0) & (mask_t[:, 1:] == 1)
    per_token_nll = -log_probs.gather(
        2, shift_labels.clamp(min=0).unsqueeze(-1)
    ).squeeze(-1)
    per_token_nll = per_token_nll * valid.float()
    valid_count = int(valid.sum().item())
    results: dict[str, float | int] = {
        "total": (
            float(per_token_nll.sum().item() / valid_count)
            if valid_count else float("nan")
        ),
        "valid_tokens": valid_count,
    }

    # The mode token occupies position zero; shifted labels then follow the
    # source event grammar: time, duration, pitch, repeated.
    for metric, phase in (("time", 0), ("duration", 1), ("note", 2)):
        phase_mask = torch.zeros_like(valid)
        phase_mask[:, phase:length - 1:3] = True
        phase_mask &= valid
        count = int(phase_mask.sum().item())
        results[f"{metric}_tokens"] = count
        results[metric] = (
            float((per_token_nll * phase_mask.float()).sum().item() / count)
            if count else float("nan")
        )
    return results


class IncompleteComparisonError(RuntimeError):
    pass


def prepare_examples(
    windows: list[dict],
    control_offset: int,
    seq_len: int,
    mode: str,
    context_groups: int = 170,
) -> list[dict]:
    """Prepare a stable, shared example set once for every model comparison."""
    import random
    from .train import _load_performance_notes, _tokenise_window

    rng = random.Random(42)
    performance_cache = {}
    prepared = []
    for row in windows:
        path = str(row.get("midi_path", "<missing>"))
        try:
            path = str(row["midi_path"])
            if path not in performance_cache:
                performance_cache[path] = _load_performance_notes(path)
            examples = _tokenise_window(
                row,
                control_offset,
                seq_len,
                anticipatory_prob=0.0,
                rng=rng,
                shift=0,
                performance_notes=performance_cache[path],
                mode=mode,
                context_groups=context_groups,
            )
        except Exception as exc:
            raise IncompleteComparisonError(
                f"could not prepare {row.get('window_id', path)} "
                f"for objective {mode}: {type(exc).__name__}: {exc}"
            ) from exc
        if not examples:
            raise IncompleteComparisonError(
                f"window {row.get('window_id', path)} produced no examples "
                f"for objective {mode}"
            )
        window_id = str(row.get("window_id") or (
            f"{path}:{row.get('start_sec')}:{row.get('end_sec')}"
        ))
        window_identity = json.dumps(
            [
                window_id,
                path,
                float(row["start_sec"]),
                float(row["end_sec"]),
            ],
            separators=(",", ":"),
        )
        stable_window_id = (
            f"{window_id}::{hashlib.sha256(window_identity.encode()).hexdigest()[:12]}"
        )
        for chunk_id, (ids, labels, attention) in enumerate(examples):
            valid_tokens = sum(
                label >= 0 and mask
                for label, mask in zip(labels[1:], attention[1:])
            )
            if not valid_tokens:
                raise IncompleteComparisonError(
                    f"{window_id} chunk {chunk_id} has no supervised tokens"
                )
            prepared.append({
                "example_id": f"{stable_window_id}::chunk-{chunk_id:05d}",
                "window_id": window_id,
                "chunk_id": chunk_id,
                "ids": ids,
                "labels": labels,
                "attention": attention,
                "valid_tokens": valid_tokens,
            })
    if not prepared:
        raise IncompleteComparisonError(
            f"no examples prepared for objective {mode}"
        )
    return prepared


def score_prepared_examples(
    model,
    examples: list[dict],
    device: str,
    model_label: str,
) -> list[dict[str, float | int | str]]:
    """Score every prepared example or reject the model comparison."""
    import torch
    scores = []
    for example in examples:
        example_id = example["example_id"]
        try:
            ids_t = torch.tensor([example["ids"]], dtype=torch.long, device=device)
            labels_t = torch.tensor(
                [example["labels"]], dtype=torch.long, device=device
            )
            mask_t = torch.tensor(
                [example["attention"]], dtype=torch.long, device=device
            )
            score = _nll_decomposed(model, ids_t, labels_t, mask_t)
            if score["valid_tokens"] != example["valid_tokens"]:
                raise ValueError(
                    f"token count changed from {example['valid_tokens']} "
                    f"to {score['valid_tokens']}"
                )
        except Exception as exc:
            raise IncompleteComparisonError(
                f"{model_label} failed on {example_id}; comparison incomplete: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        scores.append({
            "example_id": example_id,
            "window_id": example["window_id"],
            "chunk_id": example["chunk_id"],
            **score,
        })
    expected_ids = [example["example_id"] for example in examples]
    actual_ids = [score["example_id"] for score in scores]
    if actual_ids != expected_ids:
        raise IncompleteComparisonError(
            f"{model_label} score IDs do not match prepared comparison examples"
        )
    return scores


def require_matching_examples(
    reference: list[dict], comparison: list[dict], label: str
) -> None:
    reference_ids = [row["example_id"] for row in reference]
    comparison_ids = [row["example_id"] for row in comparison]
    if reference_ids != comparison_ids:
        raise IncompleteComparisonError(
            f"{label} has {len(comparison_ids)} scored examples; expected "
            f"{len(reference_ids)} with identical ordered IDs"
        )


def mean_scores(
    scores: list[dict[str, float | int]],
) -> dict[str, float | int]:
    """Aggregate unequal examples by their number of supervised tokens."""
    if not scores:
        return {}
    result: dict[str, float | int] = {
        "valid_tokens": sum(int(score["valid_tokens"]) for score in scores)
    }
    for metric, count_key in (
        ("total", "valid_tokens"),
        ("time", "time_tokens"),
        ("duration", "duration_tokens"),
        ("note", "note_tokens"),
    ):
        count = sum(int(score.get(count_key, 0)) for score in scores)
        result[f"{metric}_tokens"] = count
        result[metric] = (
            sum(float(score[metric]) * int(score[count_key]) for score in scores
                if int(score.get(count_key, 0)) > 0) / count
            if count else float("nan")
        )
    return result


def _adapter_path(cfg: dict, style: str) -> Path:
    from .neural import resolve_adapter_path

    drive_dir = Path(cfg["training"]["drive_dir"])
    experiment_root = Path(
        cfg["training"].get("experiment_dir")
        or drive_dir / "experiments" / cfg["training"].get(
            "experiment_name", "neural_alignment_v1"
        )
    )
    return resolve_adapter_path(drive_dir, experiment_root, style)


def _nll_main(config_path: str) -> None:
    import torch
    import anticipation.vocab as acfg
    from .train import _sequence_settings, load_windows
    from .neural import load_clean_base

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    manifest_path = str(Path(cfg["data"]["output_dir"]) / "manifest.csv")
    model_name = cfg["model"]["name"]
    seq_len = cfg["training"]["seq_len"]
    context_groups = cfg["training"].get("context_groups", 170)
    invalid_window_policy = cfg["training"].get(
        "invalid_window_policy", INVALID_WINDOW_POLICY
    )
    if invalid_window_policy != INVALID_WINDOW_POLICY:
        raise ValueError(
            f"unsupported invalid_window_policy {invalid_window_policy!r}"
        )
    results_dir = Path(cfg["evaluation"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / "nll_matrix_alignment_v2.json"
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    control_offset = acfg.CONTROL_OFFSET
    limit = cfg["evaluation"].get("nll_test_max_windows")
    windows_by_style = {}
    for style in ("baroque", "romantic"):
        windows = sorted(
            load_windows(manifest_path, style, "test"),
            key=lambda row: (str(row.get("window_id", "")), str(row["midi_path"])),
        )
        windows_by_style[style] = windows if limit is None else windows[:int(limit)]
    print("Test windows: " + json.dumps({
        style: len(windows) for style, windows in windows_by_style.items()
    }))

    prepared_by_objective = {}
    for style, windows in windows_by_style.items():
        for mode in ("unconditional", "conditioned"):
            prepared_by_objective[(style, mode)] = prepare_examples(
                windows, control_offset, seq_len, mode, context_groups
            )

    results = {}
    per_example_scores = {}
    base_scores = {}
    base = load_clean_base(model_name, device)
    base.eval()
    for style in windows_by_style:
        for mode in ("unconditional", "conditioned"):
            key = f"base_{style}_{mode}"
            scores = score_prepared_examples(
                base,
                prepared_by_objective[(style, mode)],
                device,
                model_label=key,
            )
            base_scores[(style, mode)] = scores
            results[key] = mean_scores(scores)
            per_example_scores[key] = scores
    del base

    model_paths = {"base": {"model_identifier": model_name, "adapter_path": None}}
    missing_adapters = []
    for adapter_style in ("baroque", "romantic"):
        adapter_path = _adapter_path(cfg, adapter_style)
        model_paths[f"adapter_{adapter_style}"] = {
            "model_identifier": model_name,
            "adapter_path": str(adapter_path),
        }
        if not adapter_path.exists():
            print(f"  adapter_{adapter_style} not found at {adapter_path}; skipping")
            missing_adapters.append(str(adapter_path))
            continue
        from peft import PeftModel

        fresh = load_clean_base(model_name, device)
        model = PeftModel.from_pretrained(fresh, str(adapter_path))
        model.eval()
        for style in windows_by_style:
            for mode in ("unconditional", "conditioned"):
                key = f"adapter_{adapter_style}_{style}_{mode}"
                scores = score_prepared_examples(
                    model,
                    prepared_by_objective[(style, mode)],
                    device,
                    model_label=key,
                )
                require_matching_examples(
                    base_scores[(style, mode)], scores, key
                )
                results[key] = mean_scores(scores)
                per_example_scores[key] = scores
        del model, fresh

    for key, aggregate in results.items():
        print(f"{key}: {aggregate}")
    comparison_status = (
        "incomplete_missing_adapters" if missing_adapters else "complete"
    )
    output_path.write_text(json.dumps({
        "objective_version": "aligned-v2-paired-unconditional-and-conditioned",
        "aggregation": "supervised-token-weighted",
        "validation_window_limit": limit,
        "model_identifier": model_name,
        "models": model_paths,
        "comparison_status": comparison_status,
        "missing_adapters": missing_adapters,
        "preprocessing": {
            "cache_schema": CACHE_SCHEMA,
            "sequence_policy": SEQUENCE_POLICY,
            "invalid_window_policy": invalid_window_policy,
            "sequence_length": seq_len,
            "context_groups": context_groups,
            "timing": _sequence_settings(control_offset).__dict__,
            "window_selection": "notes-fully-contained-in-manifest-window-v1",
            "pitch_shift": 0,
            "anticipatory_probability": 0.0,
            "seed": 42,
        },
        "example_counts": {
            f"{style}_{mode}": len(examples)
            for (style, mode), examples in prepared_by_objective.items()
        },
        "results": results,
        "per_example_scores": per_example_scores,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    _nll_main(args.config)


# Source: src/accompaniment/interface/cli/evaluate.py
def main(argv: list[str] | None = None) -> None:
    """Run the established generation evaluation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)

    _evaluation_main(args.config)
