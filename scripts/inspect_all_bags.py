
#!/usr/bin/env python3

import argparse
import csv
import math
import shutil
import yaml
import cv2
import numpy as np

from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage


RGB_TOPIC = "/camera/color/image_raw/compressed"
CAMERA_INFO_TOPIC = "/camera/color/camera_info"
DEPTH_TOPIC = "/camera/depth/image_raw"


def read_metadata(metadata_path):
    with open(metadata_path, "r") as f:
        data = yaml.safe_load(f)

    info = data["rosbag2_bagfile_information"]

    duration = info["duration"]["nanoseconds"] / 1e9
    total_messages = info.get("message_count", 0)
    storage_id = info.get("storage_identifier", "mcap")

    topics = {}

    for entry in info.get("topics_with_message_count", []):
        metadata = entry["topic_metadata"]
        topics[metadata["name"]] = {
            "count": entry.get("message_count", 0),
            "type": metadata["type"],
        }

    return duration, total_messages, storage_id, topics


def create_contact_sheet(rgb_dir, frame_count, output_path, samples=12):
    if frame_count == 0:
        return

    indices = np.linspace(
        0, frame_count - 1,
        min(samples, frame_count),
        dtype=int
    )

    cols = 4
    thumb_w = 480
    thumb_h = 270
    label_h = 35
    rows = math.ceil(len(indices) / cols)

    sheet = np.zeros(
        (rows * (thumb_h + label_h), cols * thumb_w, 3),
        dtype=np.uint8
    )

    for i, frame_index in enumerate(indices):
        image_path = rgb_dir / f"{frame_index:06d}.png"
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        h, w = image.shape[:2]
        scale = min(thumb_w / w, thumb_h / h)

        resized = cv2.resize(
            image,
            (int(w * scale), int(h * scale))
        )

        x = (i % cols) * thumb_w
        y = (i // cols) * (thumb_h + label_h)

        x_offset = x + (thumb_w - resized.shape[1]) // 2
        y_offset = y + label_h + (thumb_h - resized.shape[0]) // 2

        sheet[
            y_offset:y_offset + resized.shape[0],
            x_offset:x_offset + resized.shape[1]
        ] = resized

        cv2.putText(
            sheet,
            f"Frame {frame_index}",
            (x + 10, y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    cv2.imwrite(str(output_path), sheet)


def inspect_bag(metadata_path, output_root, samples, overwrite):
    bag_dir = metadata_path.parent
    bag_name = bag_dir.name

    print(f"\n{'=' * 60}")
    print(f"Processing: {bag_name}")
    print(f"Source: {bag_dir}")

    result = {
        "bag": bag_name,
        "path": str(bag_dir),
        "duration_seconds": 0,
        "total_messages": 0,
        "rgb_messages": 0,
        "camera_info_messages": 0,
        "depth_messages": 0,
        "extracted_frames": 0,
        "status": "OK",
    }

    try:
        duration, total_messages, storage_id, topics = read_metadata(
            metadata_path
        )

        result["duration_seconds"] = round(duration, 3)
        result["total_messages"] = total_messages

        result["rgb_messages"] = topics.get(
            RGB_TOPIC, {}
        ).get("count", 0)

        result["camera_info_messages"] = topics.get(
            CAMERA_INFO_TOPIC, {}
        ).get("count", 0)

        result["depth_messages"] = topics.get(
            DEPTH_TOPIC, {}
        ).get("count", 0)

        print(f"Duration: {duration:.2f} seconds")
        print(f"Total messages: {total_messages}")
        print(f"RGB messages: {result['rgb_messages']}")
        print(f"CameraInfo messages: {result['camera_info_messages']}")
        print(f"Depth messages: {result['depth_messages']}")

        if result["rgb_messages"] == 0:
            result["status"] = "NO_RGB_TOPIC"
            return result

        bag_output = output_root / bag_name
        rgb_dir = bag_output / "rgb"

        if bag_output.exists():
            if not overwrite:
                result["status"] = "OUTPUT_EXISTS"
                print(f"Output already exists: {bag_output}")
                print("Use --overwrite to replace it.")
                return result

            shutil.rmtree(bag_output)

        rgb_dir.mkdir(parents=True, exist_ok=True)

        storage_options = rosbag2_py.StorageOptions(
            uri=str(bag_dir),
            storage_id=storage_id
        )

        converter_options = rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr"
        )

        reader = rosbag2_py.SequentialReader()
        reader.open(storage_options, converter_options)

        frame_index = 0
        metadata_path_csv = bag_output / "frames.csv"

        with open(metadata_path_csv, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow([
                "frame",
                "bag_timestamp_ns",
                "image_header_timestamp_ns",
                "filename"
            ])

            while reader.has_next():
                topic, data, bag_timestamp = reader.read_next()

                if topic != RGB_TOPIC:
                    continue

                msg = deserialize_message(data, CompressedImage)

                encoded = np.frombuffer(msg.data, dtype=np.uint8)
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

                if image is None:
                    print(f"Warning: could not decode RGB frame {frame_index}")
                    continue

                filename = f"{frame_index:06d}.png"
                image_path = rgb_dir / filename

                if not cv2.imwrite(str(image_path), image):
                    print(f"Warning: could not save {image_path}")
                    continue

                header_timestamp = (
                    msg.header.stamp.sec * 1_000_000_000
                    + msg.header.stamp.nanosec
                )

                writer.writerow([
                    frame_index,
                    bag_timestamp,
                    header_timestamp,
                    filename
                ])

                frame_index += 1

                if frame_index % 100 == 0:
                    print(f"  Extracted {frame_index} frames...")

        result["extracted_frames"] = frame_index

        create_contact_sheet(
            rgb_dir,
            frame_index,
            bag_output / "contact_sheet.jpg",
            samples
        )

        print(f"Extracted frames: {frame_index}")
        print(f"RGB directory: {rgb_dir}")
        print(f"Contact sheet: {bag_output / 'contact_sheet.jpg'}")

        if frame_index == 0:
            result["status"] = "NO_FRAMES_DECODED"

    except Exception as e:
        result["status"] = f"ERROR: {e}"
        print(f"ERROR: {e}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Extract all RGB frames from ROS 2 bags."
    )

    parser.add_argument(
        "--root",
        default="~/red/data",
        help="Directory containing ROS bags"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Extraction output directory"
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=12,
        help="Number of frames per contact sheet"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing extracted bag folders"
    )

    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]

    input_root = Path(args.root).expanduser().resolve()

    output_root = (
        Path(args.output).expanduser().resolve()
        if args.output
        else repo_root / "datasets" / "rosbag_extracted"
    )

    output_root.mkdir(parents=True, exist_ok=True)

    metadata_files = sorted(input_root.rglob("metadata.yaml"))

    print(f"Input directory: {input_root}")
    print(f"Output directory: {output_root}")
    print(f"Found {len(metadata_files)} bag metadata files.")

    if not metadata_files:
        print("No metadata.yaml files found.")
        return

    results = []

    for metadata_path in metadata_files:
        result = inspect_bag(
            metadata_path,
            output_root,
            args.samples,
            args.overwrite
        )
        results.append(result)

    summary_path = output_root / "bag_summary.csv"

    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("INSPECTION COMPLETE")
    print("=" * 60)
    print(f"Bags found: {len(results)}")
    print(f"Frames extracted: {sum(r['extracted_frames'] for r in results)}")
    print(f"Summary: {summary_path}")
    print(f"Output: {output_root}")


if __name__ == "__main__":
    main()