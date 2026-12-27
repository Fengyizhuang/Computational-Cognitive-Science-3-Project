# -*- coding: utf-8 -*-
"""CCS3 | py -m pip install pandas
py 01_gaze_preprocessing.py [data_folder] [--workers 1] [--samples]
Place Participant*.zip beside this script or in its data subfolder.
Optional --samples writes compressed, per-participant sample tables.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import re
import sys
import zipfile

try:
    import pandas as pd
except ImportError:
    sys.exit("Install pandas first: py -m pip install pandas")

COLUMNS = dict(zip(
    ["Recording timestamp", "Sensor", "Presented Media name", "Gaze point X",
     "Gaze point Y", "Validity left", "Validity right", "Eye movement type",
     "Eye movement event duration", "Eye movement type index", "Fixation point X",
     "Fixation point Y", "Pupil diameter left", "Pupil diameter right"],
    "timestamp sensor media gaze_x gaze_y valid_left valid_right movement_type event_duration_ms event_id fixation_x fixation_y pupil_left pupil_right".split()
))
KEY = ["participant_id", "item_id", "trial_order", "condition", "stage"]
PATTERN = r"^([A-Z]\d{2})_(1_read|4_review_(noai|correct|incorrect))\.png$"
CONDITIONS = {"correct": "Correct", "incorrect": "Incorrect", "noai": "NoAI"}


def read_samples(path, pid):
    with zipfile.ZipFile(path) as archive:
        files = [n for n in archive.namelist()
                 if n.lower().endswith(".tsv") and "__MACOSX" not in n]
        if len(files) != 1:
            raise ValueError(f"{path.name}: expected one TSV, found {len(files)}")
        with archive.open(files[0]) as stream:
            df = pd.read_csv(stream, sep="\t", encoding="utf-8-sig",
                             usecols=list(COLUMNS), low_memory=False).rename(columns=COLUMNS)
    df = df.loc[df.sensor.eq("Eye Tracker")].copy()
    for col in "timestamp gaze_x gaze_y event_id event_duration_ms fixation_x fixation_y pupil_left pupil_right".split():
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")
    interval = df.timestamp.diff().median()
    if not interval > 0:
        raise ValueError("Invalid sampling interval")
    # Estimate only the portion of a fixation observed on the current screen.
    df["dt_us"] = (df.timestamp.shift(-1) - df.timestamp).fillna(interval).clip(0, 1.5 * interval)
    df["run"] = df.media.fillna("").ne(df.media.shift().fillna("")).cumsum()
    df = df.loc[df.media.str.match(PATTERN, na=False)].copy()
    df[["item_id", "screen", "kind"]] = df.media.str.extract(PATTERN)
    df["participant_id"] = pid
    df["stage"] = df.screen.eq("1_read").map({True: "Stage1", False: "Stage2"})
    pages = df.drop_duplicates("run")
    reads = pages.loc[pages.stage.eq("Stage1"), "item_id"].tolist()
    reviews = pages.loc[pages.stage.eq("Stage2")]
    if len(set(reads)) != 12 or len(reads) != 12 or reviews.item_id.tolist() != reads:
        raise ValueError("Expected 12 unique matched reading and review pages")
    mapping = reviews.set_index("item_id").kind.map(CONDITIONS)
    if sorted(mapping.value_counts().tolist()) != [4, 4, 4]:
        raise ValueError("Unexpected condition counts")
    df["condition"] = df.item_id.map(mapping)
    df["trial_order"] = df.item_id.map(dict(zip(reads, range(1, 13))))
    left, right = df.valid_left.eq("Valid"), df.valid_right.eq("Valid")
    df["valid_gaze"] = (left | right) & df.gaze_x.notna() & df.gaze_y.notna()
    df["on_screen"] = df.gaze_x.between(0, 1919) & df.gaze_y.between(0, 1079)
    df["pupil_mean"] = pd.concat([df.pupil_left.where(left), df.pupil_right.where(right)], axis=1).mean(axis=1)
    df["is_fixation"] = (df.movement_type.eq("Fixation") & df.event_id.notna()
                         & df.fixation_x.notna() & df.fixation_y.notna())
    df["valid_fixation_sample"] = df.is_fixation & df.valid_gaze
    return df


def process(job):
    pid, path, out, save_samples, cutoff = job
    d = read_samples(path, pid)
    q = d.groupby(KEY, sort=False).agg(
        media=("media", "first"), start_timestamp=("timestamp", "min"),
        end_timestamp=("timestamp", "max"), total_samples=("timestamp", "size"),
        valid_samples=("valid_gaze", "sum"), gaze_validity=("valid_gaze", "mean"),
        on_screen_ratio=("on_screen", "mean"), fixation_samples=("is_fixation", "sum"),
        valid_fixation_samples=("valid_fixation_sample", "sum"),
        mean_pupil_diameter=("pupil_mean", "mean")).reset_index()
    q["duration_s"] = (q.end_timestamp - q.start_timestamp) / 1e6
    q["low_validity"] = q.gaze_validity < cutoff
    q["short_review"] = q.stage.eq("Stage2") & q.duration_s.lt(3)
    f = d.loc[d.is_fixation].copy()
    f["sample_end"] = f.timestamp + f.dt_us
    f["duration_ms"] = f.dt_us / 1000
    f["valid_ms"] = f.duration_ms.where(f.valid_gaze, 0)
    # Tobii repeats each event across samples. Split by page before grouping.
    fix = f.groupby(KEY + ["event_id"], sort=False).agg(
        media=("media", "first"), fixation_start=("timestamp", "min"),
        fixation_end=("sample_end", "max"), fixation_x=("fixation_x", "median"),
        fixation_y=("fixation_y", "median"), raw_duration_ms=("event_duration_ms", "first"),
        fixation_duration_ms=("duration_ms", "sum"), valid_fixation_duration_ms=("valid_ms", "sum"),
        n_samples=("timestamp", "size"), n_valid_samples=("valid_gaze", "sum"),
        fixation_validity=("valid_gaze", "mean"), mean_pupil_diameter=("pupil_mean", "mean")
    ).reset_index().sort_values("fixation_start")
    fix["fixation_order"] = fix.groupby(KEY).cumcount() + 1
    fix["on_screen"] = fix.fixation_x.between(0, 1919) & fix.fixation_y.between(0, 1079)
    fix["usable_fixation"] = fix.on_screen & fix.n_valid_samples.gt(0) & fix.fixation_duration_ms.gt(0)
    a = fix.loc[fix.usable_fixation].groupby(KEY).agg(
        fixation_count=("event_id", "size"),
        total_fixation_duration_ms=("fixation_duration_ms", "sum"),
        mean_fixation_duration_ms=("fixation_duration_ms", "mean"),
        median_fixation_duration_ms=("fixation_duration_ms", "median"),
        std_fixation_duration_ms=("fixation_duration_ms", "std"),
        max_fixation_duration_ms=("fixation_duration_ms", "max"),
        first_fixation_duration_ms=("fixation_duration_ms", "first"),
        valid_fixation_duration_ms=("valid_fixation_duration_ms", "sum")
    ).reset_index()
    q["no_fixation"] = ~q.media.isin(fix.loc[fix.usable_fixation, "media"])
    q["quality_pass"] = ~(q.low_validity | q.no_fixation)
    features = q.merge(a, how="left", on=KEY, validate="one_to_one")
    features["fixation_count"] = features.fixation_count.fillna(0).astype(int)
    features["fixations_per_second"] = features.fixation_count / features.duration_s.where(features.duration_s > 0)
    if save_samples:
        d.to_csv(out / "gaze_samples" / f"Participant{pid}.csv.gz", index=False,
                 compression={"method": "gzip", "compresslevel": 1})
    return q, fix, features


def main():
    parser = argparse.ArgumentParser(description="CCS3 gaze preprocessing")
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--samples", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.80)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or args.workers < 1:
        parser.error("Use a threshold from 0 to 1 and at least one worker")
    base = Path(__file__).resolve().parent
    root = args.folder or base
    files = {}
    for p in root.rglob("*"):
        match = re.search(r"Participant\s*(\d+)\.zip$", p.name, re.I)
        if not match or not p.is_file():
            continue
        pid = int(match[1])
        if pid == 8:
            continue
        if pid in files:
            raise ValueError(f"Duplicate P{pid}: {files[pid]} and {p}")
        files[pid] = p
    if not files:
        sys.exit(f"No Participant*.zip in {root}. Place the script beside the ZIP files.")
    if set(files) != set(range(1, 23)) - {8}:
        print("Warning: cohort differs from P1-P22 excluding P8:", sorted(files))
    out = base / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    if args.samples:
        (out / "gaze_samples").mkdir()
    print("Output:", out, flush=True)
    jobs = [(pid, files[pid], out, args.samples, args.threshold) for pid in sorted(files)]
    results, log = [], []
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    try:
        tasks = [pool.submit(process, j) for j in jobs] if pool else jobs
        for job, task in zip(jobs, tasks):
            pid = job[0]
            try:
                result = task.result() if pool else process(task)
                results.append(result)
                log.append(dict(participant_id=pid, status="success", stages=len(result[0]),
                                fixations=len(result[1]), error=""))
                print(f"P{pid}: {len(result[1])} fixation events", flush=True)
            except Exception as exc:
                log.append(dict(participant_id=pid, status="failed", error=repr(exc)))
                print(f"P{pid}: {exc}", flush=True)
    finally:
        if pool:
            pool.shutdown()
        pd.DataFrame(log).to_csv(out / "processing_log.csv", index=False, encoding="utf-8-sig")
    if len(results) != len(jobs):
        sys.exit("Processing failed. See processing_log.csv")
    quality, fix, features = [pd.concat(parts, ignore_index=True) for parts in zip(*results)]
    wide = features.drop(columns=["media", "start_timestamp", "end_timestamp"]).set_index(KEY).unstack("stage")
    wide.columns = [f"{stage.lower()}_{col}" for col, stage in wide.columns]
    wide = wide.reset_index().sort_values(["participant_id", "trial_order"])
    wide["both_stages_valid"] = wide.stage1_quality_pass & wide.stage2_quality_pass
    if len(wide) != 12 * len(files) or fix.duplicated(KEY + ["event_id"]).any():
        raise ValueError("Trial or fixation integrity check failed")

    def summarize(keys):
        return features.groupby(keys).agg(
            n_trials=("item_id", "size"), mean_validity=("gaze_validity", "mean"),
            median_validity=("gaze_validity", "median"), min_validity=("gaze_validity", "min"),
            max_validity=("gaze_validity", "max"), low_validity_trials=("low_validity", "sum"),
            short_reviews=("short_review", "sum"), valid_trials=("quality_pass", "sum"),
            mean_duration_s=("duration_s", "mean"), mean_fixation_count=("fixation_count", "mean"),
            mean_fixation_duration_ms=("mean_fixation_duration_ms", "mean")).reset_index()

    tables = {"gaze_quality": quality, "fixations": fix, "gaze_features_long": features,
              "gaze_features_trial": wide, "quality_summary": summarize(["stage"]),
              "participant_quality_summary": summarize(["participant_id", "stage"]),
              "flagged_trials": features.loc[~features.quality_pass | features.short_review]}
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
    print(tables["quality_summary"].to_string(index=False))
    print(f"Both stages pass at {args.threshold:.0%}: {wide.both_stages_valid.sum()}/{len(wide)}")
    print("Done:", out)


if __name__ == "__main__":
    main()
