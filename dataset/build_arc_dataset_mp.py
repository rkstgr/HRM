from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass
from pathlib import Path
import os
import json
import hashlib
import numpy as np
from glob import glob
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import multiprocessing as mp

from argdantic import ArgParser
from pydantic import BaseModel

from common import PuzzleDatasetMetadata, dihedral_transform


cli = ArgParser()


class DataProcessConfig(BaseModel):
    # ARC-1
    dataset_dirs: List[str] = ["dataset/raw-data/ARC-AGI/data", "dataset/raw-data/ConceptARC/corpus"]
    output_dir: str = "data/arc-aug-1000"

    # ARC-2
    # dataset_dirs: List[str] = ["dataset/raw-data/ARC-AGI-2/data"]
    # output_dir: str = "data/arc-2-aug-1000"

    seed: int = 42
    num_aug: int = 1000
    num_workers: int = -1  # -1 means use all available cores


ARCMaxGridSize = 30
ARCAugmentRetriesFactor = 5


@dataclass
class ARCPuzzle:
    id: str
    examples: List[Tuple[np.ndarray, np.ndarray]]


def arc_grid_to_np(grid: List[List[int]]):
    arr = np.array(grid)

    # Shape check
    assert arr.ndim == 2
    assert arr.shape[0] <= ARCMaxGridSize and arr.shape[1] <= ARCMaxGridSize
    # Element check
    assert np.all((arr >= 0) & (arr <= 9))
    return arr.astype(np.uint8)


def np_grid_to_seq_translational_augment(inp: np.ndarray, out: np.ndarray, do_translation: bool):
    # PAD: 0, <eos>: 1, digits: 2 ... 11
    # Compute random top-left pad
    if do_translation:
        pad_r = np.random.randint(0, ARCMaxGridSize - max(inp.shape[0], out.shape[0]) + 1)
        pad_c = np.random.randint(0, ARCMaxGridSize - max(inp.shape[1], out.shape[1]) + 1)
    else:
        pad_r = pad_c = 0

    # Pad grid
    result = []
    for grid in [inp, out]:
        nrow, ncol = grid.shape
        grid = np.pad(grid + 2, ((pad_r, ARCMaxGridSize - pad_r - nrow), (pad_c, ARCMaxGridSize - pad_c - ncol)), constant_values=0)

        # Add <eos>
        eos_row, eos_col = pad_r + nrow, pad_c + ncol
        if eos_row < ARCMaxGridSize:
            grid[eos_row, pad_c:eos_col] = 1
        if eos_col < ARCMaxGridSize:
            grid[pad_r:eos_row, eos_col] = 1

        result.append(grid.flatten())

    return result


def puzzle_hash(puzzle: dict):
    # Hash the puzzle for checking equivalence
    def _grid_hash(grid: np.ndarray):
        buffer = [x.to_bytes(1) for x in grid.shape]
        buffer.append(grid.tobytes())

        return hashlib.sha256(b"".join(buffer)).hexdigest()

    hashes = []
    for example_type, example in puzzle.items():
        for input, label in example.examples:
            hashes.append(f"{_grid_hash(input)}|{_grid_hash(label)}")

    hashes.sort()
    return hashlib.sha256("|".join(hashes).encode()).hexdigest()


def convert_single_arc_puzzle_worker(args):
    """Worker function for parallel processing"""
    default_name, puzzle, aug_count, dest_mapping, worker_seed = args

    # Set worker-specific random seed
    np.random.seed(worker_seed)

    # Remove "name"
    name = puzzle.pop("name", default_name)

    # Convert
    dests = set(dest_mapping.values())
    converted = {dest: ARCPuzzle(name, []) for dest in dests}
    for example_type, examples in puzzle.items():
        dest = dest_mapping[example_type]
        converted[dest].examples.extend([(arc_grid_to_np(example["input"]), arc_grid_to_np(example["output"])) for example in examples])

    group = [converted]

    # Augment
    if aug_count > 0:
        hashes = {puzzle_hash(converted)}

        for _trial in range(ARCAugmentRetriesFactor * aug_count):
            # Augment plan
            trans_id = np.random.randint(0, 8)
            mapping = np.concatenate([np.arange(0, 1, dtype=np.uint8), np.random.permutation(np.arange(1, 10, dtype=np.uint8))])

            aug_repr = f"t{trans_id}_{''.join(str(x) for x in mapping)}"

            def _map_grid(grid: np.ndarray):
                return dihedral_transform(mapping[grid], trans_id)

            # Check duplicate
            augmented = {dest: ARCPuzzle(f"{name}_{aug_repr}", [(_map_grid(input), _map_grid(label)) for (input, label) in puzzle.examples]) for dest, puzzle in converted.items()}
            h = puzzle_hash(augmented)
            if h not in hashes:
                hashes.add(h)
                group.append(augmented)

            if len(group) >= aug_count + 1:
                break

        if len(group) < aug_count + 1:
            print(f"[Puzzle {name}] augmentation not full, only {len(group)}")

    return group, dests, name


def load_puzzles_arcagi(dataset_path: str, config: DataProcessConfig, base_seed: int):
    train_examples_dest = ("train", "all")
    test_examples_map = {
        "evaluation": [(1.0, ("test", "all"))],
        "_default": [(1.0, ("train", "all"))]
    }

    # Collect all puzzle tasks
    tasks = []
    task_destinations = []

    for subdir in os.scandir(dataset_path):
        if subdir.is_dir():
            # Load all puzzles in this directory
            puzzles = []
            for filename in glob(os.path.join(subdir.path, "*.json")):
                with open(filename, "r") as f:
                    puzzles.append((Path(filename).stem, json.load(f)))

            # Shuffle puzzles deterministically
            rng = np.random.RandomState(base_seed)
            rng.shuffle(puzzles)

            # Assign by fraction
            for idx, (default_name, puzzle) in enumerate(puzzles):
                fraction = idx / len(puzzles)
                test_examples_dest = None
                for f, dest in test_examples_map.get(subdir.name, test_examples_map["_default"]):
                    if fraction < f:
                        test_examples_dest = dest
                        break

                assert test_examples_dest is not None

                dest_mapping = {"train": train_examples_dest, "test": test_examples_dest}
                worker_seed = base_seed + len(tasks)

                tasks.append((default_name, puzzle, config.num_aug, dest_mapping, worker_seed))
                task_destinations.append((train_examples_dest, test_examples_dest))

    print(f"[{dataset_path}] loaded {len(tasks)} puzzles for processing")
    return tasks, task_destinations


def process_results_batch(results_batch):
    """Process a batch of results and return organized data"""
    data = {}

    for group, dests, name in results_batch:
        for dest in dests:
            dest_split, dest_set = dest

            data.setdefault(dest_split, {})
            data[dest_split].setdefault(dest_set, [])
            data[dest_split][dest_set].append([converted[dest] for converted in group])

    return data


def process_group_for_saving(args):
    """Worker function to process a group of puzzles for saving"""
    group, identifier_map, enable_translational_augment, group_seed = args

    np.random.seed(group_seed)

    group_results = {
        "inputs": [],
        "labels": [],
        "puzzle_identifiers": [],
        "num_examples_per_puzzle": []
    }

    for puzzle in group:
        no_aug_id = np.random.randint(0, len(puzzle.examples))
        puzzle_examples = 0

        for _idx_ex, (inp, out) in enumerate(puzzle.examples):
            inp, out = np_grid_to_seq_translational_augment(
                inp, out,
                do_translation=enable_translational_augment and _idx_ex != no_aug_id
            )

            group_results["inputs"].append(inp)
            group_results["labels"].append(out)
            puzzle_examples += 1

        group_results["puzzle_identifiers"].append(identifier_map[puzzle.id])
        group_results["num_examples_per_puzzle"].append(puzzle_examples)

    return group_results


def convert_dataset(config: DataProcessConfig):
    np.random.seed(config.seed)

    # Determine number of workers
    num_workers = config.num_workers if config.num_workers > 0 else mp.cpu_count()
    print(f"Using {num_workers} worker processes")

    # Collect all tasks from all datasets
    all_tasks = []
    base_seed = config.seed

    for dataset_dir in config.dataset_dirs:
        tasks, _ = load_puzzles_arcagi(dataset_dir, config, base_seed)
        all_tasks.extend(tasks)
        base_seed += len(tasks)

    print(f"Total puzzles to process: {len(all_tasks)}")

    # Process puzzles in parallel
    data = {}

    batch_size = 100  # Process results in batches to reduce memory
    processed = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(convert_single_arc_puzzle_worker, task): i for i, task in enumerate(all_tasks)}

        results_batch = []

        for future in as_completed(futures):
            result = future.result()
            results_batch.append(result)
            processed += 1

            if processed % 50 == 0:
                print(f"Processed {processed}/{len(all_tasks)} puzzles...")

            # Process batch when it reaches batch_size
            if len(results_batch) >= batch_size:
                batch_data = process_results_batch(results_batch)

                # Merge into main data structure
                for split_name, split in batch_data.items():
                    data.setdefault(split_name, {})
                    for subset_name, subset in split.items():
                        data[split_name].setdefault(subset_name, [])
                        data[split_name][subset_name].extend(subset)

                results_batch = []

        # Process remaining results
        if results_batch:
            batch_data = process_results_batch(results_batch)
            for split_name, split in batch_data.items():
                data.setdefault(split_name, {})
                for subset_name, subset in split.items():
                    data[split_name].setdefault(subset_name, [])
                    data[split_name][subset_name].extend(subset)

    print(f"✓ All {len(all_tasks)} puzzles processed successfully!")

    # Map global puzzle identifiers (AFTER collecting all data)
    print("Creating puzzle identifier map...")
    num_identifiers = 1  # 0 is blank
    identifier_map = {}
    for split_name, split in data.items():
        for subset_name, subset in split.items():
            for group in subset:
                for puzzle in group:
                    if puzzle.id not in identifier_map:
                        identifier_map[puzzle.id] = num_identifiers
                        num_identifiers += 1

    print(f"Total puzzle IDs (including <blank>): {num_identifiers}")

    # Save data
    print("Saving processed data...")
    for split_name, split in data.items():
        split_dir = os.path.join(config.output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)

        # Check if entire split is already processed
        metadata_file = os.path.join(split_dir, "dataset.json")
        if os.path.exists(metadata_file):
            print(f"✓ Skipping entire split '{split_name}' - already completed")
            continue

        # Translational augmentations
        enable_translational_augment = split_name == "train"

        # Statistics
        total_examples = 0
        total_puzzles = 0
        total_groups = 0

        for subset_name, subset in split.items():
            # Check if this subset already exists
            output_file = os.path.join(split_dir, f"{subset_name}__inputs.npy")
            if os.path.exists(output_file):
                print(f"  ✓ Skipping {split_name}/{subset_name} - already exists")
                # Still need to count for metadata
                existing_indices = np.load(os.path.join(split_dir, f"{subset_name}__puzzle_indices.npy"))
                existing_groups = np.load(os.path.join(split_dir, f"{subset_name}__group_indices.npy"))
                total_examples += existing_indices[-1]
                total_puzzles += len(existing_indices) - 1
                total_groups += len(existing_groups) - 1
                continue

            print(f"  Processing {split_name}/{subset_name} ({len(subset)} groups)...")

            # Prepare tasks for parallel processing
            group_tasks = []
            for group_idx, group in enumerate(subset):
                group_seed = config.seed + group_idx
                group_tasks.append((group, identifier_map, enable_translational_augment, group_seed))

            # Process groups in parallel - but in BATCHES to avoid memory issues
            all_inputs = []
            all_labels = []
            all_puzzle_identifiers = []
            puzzle_indices = [0]
            group_indices = [0]

            puzzle_count = 0

            # Process in batches to manage memory
            batch_size = 50  # Process 50 groups at a time
            num_batches = (len(group_tasks) + batch_size - 1) // batch_size

            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(group_tasks))
                batch_tasks = group_tasks[start_idx:end_idx]

                print(f"    Processing batch {batch_idx + 1}/{num_batches} ({start_idx}-{end_idx} groups)...")

                with ProcessPoolExecutor(max_workers=num_workers) as executor:
                    futures = [executor.submit(process_group_for_saving, task) for task in batch_tasks]

                    for future in futures:
                        group_results = future.result()

                        # Accumulate results
                        all_inputs.extend(group_results["inputs"])
                        all_labels.extend(group_results["labels"])
                        all_puzzle_identifiers.extend(group_results["puzzle_identifiers"])

                        # Build indices
                        for num_examples in group_results["num_examples_per_puzzle"]:
                            puzzle_indices.append(puzzle_indices[-1] + num_examples)
                            puzzle_count += 1
                            total_puzzles += 1
                            total_examples += num_examples

                        group_indices.append(puzzle_count)
                        total_groups += 1

            print(f"    Converting to numpy arrays...")

            # Convert to numpy arrays
            results = {
                "inputs": np.stack(all_inputs, 0),
                "labels": np.stack(all_labels, 0),
                "puzzle_identifiers": np.array(all_puzzle_identifiers, dtype=np.int32),
                "puzzle_indices": np.array(puzzle_indices, dtype=np.int32),
                "group_indices": np.array(group_indices, dtype=np.int32)
            }

            print(f"    Saving files...")
            for k, v in results.items():
                np.save(os.path.join(config.output_dir, split_name, f"{subset_name}__{k}.npy"), v)

            print(f"    ✓ Saved {subset_name}: {total_puzzles} puzzles, {total_examples} examples")

            # Clear memory
            del all_inputs, all_labels, all_puzzle_identifiers, results

        # Metadata
        metadata = PuzzleDatasetMetadata(
            seq_len=ARCMaxGridSize * ARCMaxGridSize,
            vocab_size=10 + 2,  # PAD + EOS + "0" ... "9"

            pad_id=0,
            ignore_label_id=0,

            blank_identifier_id=0,
            num_puzzle_identifiers=num_identifiers,

            total_groups=total_groups,
            mean_puzzle_examples=total_examples / total_puzzles if total_puzzles > 0 else 0,
            sets=list(split.keys())
        )

        # Save metadata as JSON
        with open(os.path.join(config.output_dir, split_name, "dataset.json"), "w") as f:
            json.dump(metadata.model_dump(), f)

    # Save IDs mapping
    print("Saving identifier mapping...")
    with open(os.path.join(config.output_dir, "identifiers.json"), "w") as f:
        ids_mapping = {v: k for k, v in identifier_map.items()}
        json.dump([ids_mapping.get(i, "<blank>") for i in range(num_identifiers)], f)

    print("\n" + "="*60)
    print("✓✓✓ PROCESSING COMPLETED SUCCESSFULLY ✓✓✓")
    print(f"✓✓✓ All data saved to: {config.output_dir} ✓✓✓")
    print("="*60)


@cli.command(singleton=True)
def main(config: DataProcessConfig):
    convert_dataset(config)


if __name__ == "__main__":
    cli()

