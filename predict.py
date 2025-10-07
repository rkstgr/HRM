# predict.py

from typing import List, Dict, Any, Tuple
import json
import os
import yaml
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import pydantic

from pretrain import PretrainConfig, init_train_state, create_dataloader
from dataset.build_arc_dataset import arc_grid_to_np, np_grid_to_seq_translational_augment, ARCMaxGridSize


class PredictConfig(pydantic.BaseModel):
    checkpoint: str
    input: str
    output: str
    max_attempts_per_puzzle: int = 10


def load_test_challenges(filepath: str) -> Dict[str, Any]:
    """Load test challenges from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)


def transform_puzzle_to_model_format(puzzle_data: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """
    Transform a single puzzle (with train and test examples) into model input format.

    Returns:
        Dict with 'inputs', 'labels', 'puzzle_identifiers' as numpy arrays
    """
    all_inputs = []
    all_labels = []

    # Process training examples
    for example in puzzle_data['train']:
        inp = arc_grid_to_np(example['input'])
        out = arc_grid_to_np(example['output'])

        # Transform to sequences (no translation augmentation for inference)
        inp_seq, out_seq = np_grid_to_seq_translational_augment(inp, out, do_translation=False)

        all_inputs.append(inp_seq)
        all_labels.append(out_seq)

    # Process test examples (we don't have outputs, so use zeros as placeholder)
    num_test_examples = len(puzzle_data['test'])
    for example in puzzle_data['test']:
        inp = arc_grid_to_np(example['input'])
        # Use zeros as placeholder output (same size as input)
        out = np.zeros_like(inp)

        inp_seq, out_seq = np_grid_to_seq_translational_augment(inp, out, do_translation=False)

        all_inputs.append(inp_seq)
        all_labels.append(out_seq)

    # Stack into arrays
    inputs = np.stack(all_inputs, axis=0)
    labels = np.stack(all_labels, axis=0)

    # All examples belong to the same puzzle (use ID=1, since 0 is blank)
    puzzle_identifiers = np.ones(len(all_inputs), dtype=np.int32)

    return {
        'inputs': inputs,
        'labels': labels,
        'puzzle_identifiers': puzzle_identifiers,
        'num_test_examples': num_test_examples
    }


def sequence_to_grid(seq: np.ndarray) -> np.ndarray:
    """
    Convert a flat sequence back to a 2D grid.

    Args:
        seq: Flat sequence of shape [900] with PAD=0, EOS=1, digits=2-11

    Returns:
        2D grid with original digit values (0-9)
    """
    # Reshape to 30x30
    grid_2d = seq.reshape(ARCMaxGridSize, ARCMaxGridSize)

    # Find EOS markers to determine actual grid size
    # EOS is marked by value 1
    eos_rows = np.where(np.any(grid_2d == 1, axis=1))[0]
    eos_cols = np.where(np.any(grid_2d == 1, axis=0))[0]

    if len(eos_rows) > 0 and len(eos_cols) > 0:
        nrow = eos_rows[0]
        ncol = eos_cols[0]
    else:
        # No EOS found, find the bounding box of non-pad values
        non_pad = (grid_2d > 1)
        if np.any(non_pad):
            rows = np.where(np.any(non_pad, axis=1))[0]
            cols = np.where(np.any(non_pad, axis=0))[0]
            nrow = rows[-1] + 1 if len(rows) > 0 else ARCMaxGridSize
            ncol = cols[-1] + 1 if len(cols) > 0 else ARCMaxGridSize
        else:
            nrow = ncol = 1

    # Extract the actual grid (excluding padding and EOS)
    grid = grid_2d[:nrow, :ncol]

    # Convert values: 2-11 back to 0-9, everything else to 0
    grid = np.where(grid >= 2, grid - 2, 0)

    return grid.astype(np.uint8)


def run_inference_single(model, batch: Dict[str, torch.Tensor], config: PretrainConfig) -> List[np.ndarray]:
    """
    Run inference on a single batch and return predictions for test examples.

    Returns:
        List of predicted grids (as numpy arrays) for each test example
    """
    with torch.inference_mode():
        # Move batch to device
        batch = {k: v.cuda() for k, v in batch.items()}

        # Initialize carry
        with torch.device("cuda"):
            carry = model.initial_carry(batch)

        # Run inference loop until completion
        while True:
            carry, _, _, preds, all_finish = model(
                carry=carry,
                batch=batch,
                return_keys=["logits"]
            )

            if all_finish:
                break

        # Extract predictions (logits)
        if "logits" in preds:
            # Get argmax predictions
            predictions = preds["logits"].argmax(dim=-1)  # [batch, seq_len]
            predictions = predictions.cpu().numpy()
        else:
            # Fallback: use inputs if no predictions available
            predictions = batch["inputs"].cpu().numpy()

    return predictions


def predict_puzzle(
    model,
    puzzle_data: Dict[str, Any],
    config: PretrainConfig,
    max_attempts: int = 10
) -> List[Dict[str, List[List[int]]]]:
    """
    Predict outputs for a puzzle with multiple attempts.

    Returns:
        List of predictions, one dict per test example with attempt_1 and attempt_2
    """
    # Transform puzzle to model format
    model_input = transform_puzzle_to_model_format(puzzle_data)
    num_test_examples = model_input['num_test_examples']
    num_train_examples = len(puzzle_data['train'])

    # Convert to torch tensors and add batch dimension if needed
    batch = {
        'inputs': torch.from_numpy(model_input['inputs']),
        'labels': torch.from_numpy(model_input['labels']),
        'puzzle_identifiers': torch.from_numpy(model_input['puzzle_identifiers'])
    }

    # Collect unique predictions
    unique_predictions = []
    prediction_hashes = set()

    for attempt_idx in range(max_attempts):
        # Run inference
        predictions = run_inference_single(model, batch, config)

        # Extract test example predictions (last num_test_examples)
        test_predictions = predictions[num_train_examples:]

        # Convert sequences to grids
        grids = [sequence_to_grid(pred) for pred in test_predictions]

        # Check if this prediction is unique
        grids_hash = tuple(tuple(map(tuple, grid.tolist())) for grid in grids)

        if grids_hash not in prediction_hashes:
            prediction_hashes.add(grids_hash)
            unique_predictions.append(grids)

            if len(unique_predictions) >= 2:
                break

    # Format output: one dict per test example
    result = []
    for test_idx in range(num_test_examples):
        if len(unique_predictions) >= 2:
            attempt_dict = {
                "attempt_1": unique_predictions[0][test_idx].tolist(),
                "attempt_2": unique_predictions[1][test_idx].tolist()
            }
        elif len(unique_predictions) == 1:
            # Duplicate the single prediction
            attempt_dict = {
                "attempt_1": unique_predictions[0][test_idx].tolist(),
                "attempt_2": unique_predictions[0][test_idx].tolist()
            }
        else:
            # No predictions (shouldn't happen, but handle gracefully)
            attempt_dict = {
                "attempt_1": [[0, 0], [0, 0]],
                "attempt_2": [[0, 0], [0, 0]]
            }

        result.append(attempt_dict)

    return result


def main():
    parser = argparse.ArgumentParser(description='Run inference on ARC test challenges')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint directory')
    parser.add_argument('--input', type=str, required=True, help='Path to test_challenges.json')
    parser.add_argument('--output', type=str, required=True, help='Path to output submission.json')
    parser.add_argument('--max_attempts_per_puzzle', type=int, default=10, help='Max attempts to find unique predictions')

    args = parser.parse_args()

    # Load config from checkpoint
    checkpoint_path = Path(args.checkpoint)
    config_file = checkpoint_path / "all_config.yaml"

    if not config_file.exists():
        # If checkpoint is a file, look in its directory
        if checkpoint_path.is_file():
            checkpoint_path = checkpoint_path.parent
            config_file = checkpoint_path / "all_config.yaml"

    with open(config_file, "r") as f:
        config = PretrainConfig(**yaml.safe_load(f))

    # Find checkpoint file
    if Path(args.checkpoint).is_file():
        checkpoint_file = args.checkpoint
    else:
        # Find the latest checkpoint in directory
        checkpoints = list(checkpoint_path.glob("step_*"))
        if not checkpoints:
            raise ValueError(f"No checkpoints found in {checkpoint_path}")
        checkpoint_file = str(sorted(checkpoints, key=lambda x: int(x.name.split('_')[1]))[-1])

    print(f"Loading checkpoint: {checkpoint_file}")
    print(f"Using config from: {config_file}")

    # Initialize distributed if needed
    RANK = 0
    WORLD_SIZE = 1
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        RANK = dist.get_rank()
        WORLD_SIZE = dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    # Create dummy dataloader to get metadata
    train_loader, train_metadata = create_dataloader(
        config, "train",
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=config.global_batch_size,
        rank=RANK,
        world_size=WORLD_SIZE
    )

    # Initialize model
    train_state = init_train_state(config, train_metadata, world_size=WORLD_SIZE)

    # Load checkpoint
    try:
        train_state.model.load_state_dict(
            torch.load(checkpoint_file, map_location="cuda"),
            assign=True
        )
    except:
        # Handle torch.compile wrapper
        state_dict = torch.load(checkpoint_file, map_location="cuda")
        # state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
        train_state.model.load_state_dict(state_dict, assign=True)

    train_state.model.eval()

    print("Model loaded successfully")

    # Load test challenges
    test_challenges = load_test_challenges(args.input)
    print(f"Loaded {len(test_challenges)} test challenges")

    # Run predictions
    submission = {}

    for idx, (puzzle_id, puzzle_data) in enumerate(test_challenges.items()):
        print(f"Processing puzzle {idx + 1}/{len(test_challenges)}: {puzzle_id}")

        predictions = predict_puzzle(
            train_state.model,
            puzzle_data,
            config,
            max_attempts=args.max_attempts_per_puzzle
        )

        submission[puzzle_id] = predictions

    # Save submission
    with open(args.output, 'w') as f:
        json.dump(submission, f, indent=2)

    print(f"\nSubmission saved to: {args.output}")

    # Cleanup
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    """
    python predict.py --checkpoint ../hrm-checkpoint-arc --input test_challenges.json --output submission.json
    """
    main()

