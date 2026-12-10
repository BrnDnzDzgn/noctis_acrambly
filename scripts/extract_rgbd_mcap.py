#!/usr/bin/env python3

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from mcap_ros2.reader import read_ros2_messages
from scipy.optimize import linear_sum_assignment


RGB_TOPIC = "/camera/color/image_raw/compressed"
DEPTH_TOPIC = "/camera/depth/image_raw"


def timestamp_ns(msg):
    """Return ROS header timestamp in nanoseconds."""
    stamp = msg.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def load_rgb_message(msg):
    """Decode a ROS CompressedImage into an RGB numpy array."""
    image = Image.open(BytesIO(bytes(msg.data))).convert("RGB")
    return np.asarray(image)


def load_depth_message(msg):
    """Decode a ROS Image with 16UC1 encoding, preserving raw values."""
    if msg.encoding != "16UC1":
        raise ValueError(
            f"Expected 16UC1 depth encoding, got {msg.encoding}"
        )

    dtype = ">u2" if msg.is_bigendian else "<u2"

    depth = np.ndarray(
        shape=(msg.height, msg.width),
        dtype=dtype,
        buffer=msg.data,
        strides=(msg.step, 2),
    )

    return depth.astype(np.uint16, copy=True)


def extract_rgbd(bag_path, rgb_dir, depth_dir, frames, max_time_diff_ms):
    rgb_dir = Path(rgb_dir)
    depth_dir = Path(depth_dir)
    depth_dir.mkdir(parents=True, exist_ok=True)

    requested_frames = sorted(set(frames))

    # Load requested existing RGB images.
    targets = {}

    for frame_id in requested_frames:
        rgb_path = rgb_dir / f"{frame_id}.png"

        if not rgb_path.is_file():
            raise FileNotFoundError(f"RGB image not found: {rgb_path}")

        with Image.open(rgb_path) as image:
            targets[frame_id] = np.asarray(image.convert("RGB"))

    print(f"Reading MCAP: {bag_path}")

    rgb_messages = []
    depth_messages = []

    for record in read_ros2_messages(
        str(bag_path),
        topics=[RGB_TOPIC, DEPTH_TOPIC],
    ):
        msg = record.ros_msg

        if record.channel.topic == RGB_TOPIC:
            rgb_messages.append(msg)
        elif record.channel.topic == DEPTH_TOPIC:
            depth_messages.append(msg)

    print(f"RGB messages: {len(rgb_messages)}")
    print(f"Depth messages: {len(depth_messages)}")

    if not rgb_messages or not depth_messages:
        raise RuntimeError("The bag is missing RGB or depth messages.")

    # Find exact RGB message matches.
    selected = []

    for frame_id, target in targets.items():
        matches = []

        for index, msg in enumerate(rgb_messages):
            image = load_rgb_message(msg)

            if image.shape == target.shape and np.array_equal(image, target):
                matches.append(index)

        if len(matches) != 1:
            raise RuntimeError(
                f"Frame {frame_id}: expected exactly one RGB match, "
                f"found {len(matches)}."
            )

        rgb_msg = rgb_messages[matches[0]]
        selected.append((frame_id, rgb_msg))

        print(f"RGB match: {frame_id} -> message {matches[0]}")

    # Match RGB and depth messages with unique assignments.
    rgb_times = np.array(
        [timestamp_ns(msg) for _, msg in selected],
        dtype=np.int64,
    )
    depth_times = np.array(
        [timestamp_ns(msg) for msg in depth_messages],
        dtype=np.int64,
    )

    costs = np.abs(rgb_times[:, None] - depth_times[None, :])

    rgb_indices, depth_indices = linear_sum_assignment(costs)

    max_difference_ns = max_time_diff_ms * 1_000_000
    matched_count = 0

    print("\nDepth matching results:")

    for rgb_index, depth_index in zip(rgb_indices, depth_indices):
        frame_id, rgb_msg = selected[rgb_index]
        depth_msg = depth_messages[depth_index]

        difference_ns = int(costs[rgb_index, depth_index])
        difference_ms = difference_ns / 1_000_000

        if difference_ns > max_difference_ns:
            print(
                f"REJECTED {frame_id}: timestamp difference "
                f"{difference_ms:.2f} ms exceeds "
                f"{max_time_diff_ms:.2f} ms"
            )
            continue

        depth = load_depth_message(depth_msg)

        if depth.shape != targets[frame_id].shape[:2]:
            raise RuntimeError(
                f"Frame {frame_id}: RGB and depth dimensions differ: "
                f"{targets[frame_id].shape[:2]} vs {depth.shape}"
            )

        output_path = depth_dir / f"{frame_id}.png"

        try:
            Image.fromarray(depth, mode="I;16").save(output_path)
        except OSError as exc:
            raise RuntimeError(f"Could not save {output_path}: {exc}") from exc

        matched_count += 1

        print(
            f"Saved {frame_id}: {output_path} | "
            f"RGB-depth difference: {difference_ms:.2f} ms | "
            f"median depth: {np.median(depth[depth > 0]) if np.any(depth > 0) else 0:.1f}"
        )

    print("\nFinished.")
    print(f"Requested frames: {len(selected)}")
    print(f"Depth images saved: {matched_count}")
    print(f"Depth images rejected: {len(selected) - matched_count}")
    print(f"Output directory: {depth_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract depth images corresponding to existing RGB frames."
    )

    parser.add_argument("--bag", required=True, help="Path to MCAP file")
    parser.add_argument("--rgb-dir", required=True, help="Existing RGB directory")
    parser.add_argument("--depth-dir", required=True, help="Depth output directory")
    parser.add_argument(
        "--frames",
        nargs="+",
        required=True,
        help="RGB frame IDs without extension, e.g. 000000 000001",
    )
    parser.add_argument(
        "--max-time-diff-ms",
        type=float,
        default=50.0,
        help="Maximum allowed RGB-depth timestamp difference (default: 50 ms)",
    )

    args = parser.parse_args()

    extract_rgbd(
        args.bag,
        args.rgb_dir,
        args.depth_dir,
        args.frames,
        args.max_time_diff_ms,
    )


if __name__ == "__main__":
    main()
