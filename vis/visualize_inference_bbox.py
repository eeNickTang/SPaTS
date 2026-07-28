import json
import cv2
import os
import argparse
from pathlib import Path

dataset_image_root = {
    'totaltext': 'data/SPaTS/spot/totaltext/test/images',
    'CTW1500': 'data/SPaTS/spot/CTW1500/test/images',
    'icdar2013': 'data/SPaTS/spot/icdar2013/test/images',
    'icdar2015': 'data/SPaTS/spot/icdar2015/test/images',
}


def convert_bbox(box, bbox_format, coord_type, im_w, im_h):
    """
    Convert bbox to absolute pixel coordinates in [x1, y1, x2, y2] format.

    Args:
        box: List of 4 values representing the bbox
        bbox_format: Format of input bbox - 'x1y1x2y2' or 'cx_cy_w_h'
        coord_type: Type of coordinates - 'relative' (0-1) or 'absolute' (pixels)
        im_w: Image width
        im_h: Image height

    Returns:
        Tuple of (x1, y1, x2, y2) in absolute pixel coordinates
    """
    if bbox_format == 'cx_cy_w_h':
        # Format: [cx, cy, w, h] -> convert to [x1, y1, x2, y2]
        # Based on SPaTS demo logic (line 212 in spats.py)
        cx, cy, w, h = box

        if coord_type == 'relative':
            # Values are in [0, 1] range
            # Convert [cx, cy, w, h] to [x, y, w, h] first
            x = max(cx - w / 2, 0)
            y = max(cy - h / 2, 0)
            w = min(w, 1)
            h = min(h, 1)

            # Then scale to absolute coordinates
            x1 = int(x * im_w)
            y1 = int(y * im_h)
            x2 = int((x + w) * im_w)
            y2 = int((y + h) * im_h)
        else:
            # Values are already in absolute coordinates
            x1 = int(max(cx - w / 2, 0))
            y1 = int(max(cy - h / 2, 0))
            x2 = int(min(cx + w / 2, im_w))
            y2 = int(min(cy + h / 2, im_h))

    else:  # bbox_format == 'x1y1x2y2'
        # Format: [x1, y1, x2, y2]
        x1, y1, x2, y2 = box

        if coord_type == 'relative':
            # Scale relative coordinates to absolute
            x1 = int(x1 * im_w)
            y1 = int(y1 * im_h)
            x2 = int(x2 * im_w)
            y2 = int(y2 * im_h)
        else:
            # Already absolute coordinates, just ensure int type
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

    return x1, y1, x2, y2


def visualize_results(json_path, output_dir, max_items_per_dataset=None,
                      bbox_format='x1y1x2y2', coord_type='relative'):
    """
    Visualizes bounding box predictions from a JSON results file.

    Args:
        json_path (str): Path to the input JSON file containing inference results.
        output_dir (str): Directory to save the visualized images.
        max_items_per_dataset (int, optional): Max items to visualize per dataset. Defaults to None (all).
        bbox_format (str): Format of bbox in results - 'x1y1x2y2' or 'cx_cy_w_h'. Default is 'x1y1x2y2'.
        coord_type (str): Type of coordinates - 'relative' (0-1) or 'absolute' (pixels). Default is 'relative'.
    """
    print(f"Loading results from: {json_path}")
    print(f"Bbox format: {bbox_format}, Coordinate type: {coord_type}")
    with open(json_path, 'r') as f:
        results = json.load(f)

    # Create the main output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"Visualizations will be saved to: {output_dir}")

    # Define colors for drawing
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (0, 255, 255), (255, 0, 255), (192, 192, 192), (128, 128, 128),
        (128, 0, 0), (128, 128, 0), (0, 128, 0), (128, 0, 128),
        (0, 128, 128), (0, 0, 128)
    ]

    # Iterate over each dataset in the results file (e.g., 'totaltext', 'CTW1500')
    for dataset_name, items in results.items():
        dataset_output_dir = Path(output_dir) / dataset_name
        dataset_output_dir.mkdir(exist_ok=True)
        print(f"\nProcessing dataset: {dataset_name}...")

        items_to_process = items[:max_items_per_dataset] if max_items_per_dataset is not None else items
        saved_count = 0

        for i, item in enumerate(items_to_process):
            # Skip items with no predicted objects
            if not item.get('objects'):
                continue

            # Construct the full image path
            relative_img_path = item['image']
            image_path = Path(dataset_image_root[dataset_name]) / relative_img_path

            if not image_path.exists():
                print(f"  [Warning] Image not found, skipping: {image_path}")
                continue

            # Load the image
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"  [Warning] Failed to load image, skipping: {image_path}")
                continue

            im_h, im_w = image.shape[:2]

            # Draw each predicted object's bounding box
            for obj_idx, obj in enumerate(item['objects']):
                box = obj.get('position')
                if not box or len(box) != 4:
                    continue

                label = obj.get('content', 'N/A')
                score = obj.get('score', -1.0)
                color = colors[obj_idx % len(colors)]

                # Convert bbox based on format and coordinate type
                x1, y1, x2, y2 = convert_bbox(box, bbox_format, coord_type, im_w, im_h)

                # Ensure coordinates are within image bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(im_w, x2), min(im_h, y2)

                # Scale line thickness with image size
                white_thickness = max(2, int(im_h / 250))  # White border thickness
                color_thickness = max(2, int(im_h / 330))  # Colored box thickness

                # Draw colored bbox with white border
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), white_thickness)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, color_thickness)

                # Prepare text - label only (uppercase)
                text = f"{label}".upper()
                # Scale font inversely with image size so it appears constant on screen
                # Reference: 1080p image -> font_scale 0.8 (adjusted for better visibility)
                font_scale = 1080.0 / im_h * 0.8
                # Ensure font_scale stays within reasonable bounds
                font_scale = max(0.3, min(font_scale, 3.0))
                thickness = max(1, int(font_scale * 2.5))
                (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

                # Position text above bbox (or below if no space)
                if y1 - text_height - 4 < 0:
                    text_y = y2 + text_height + 4
                else:
                    text_y = y1 - 4

                # Draw semi-transparent white background for text
                overlay = image.copy()
                cv2.rectangle(overlay, (x1 - 2, text_y - text_height - 2),
                             (x1 + text_width + 2, text_y + 2), (255, 255, 255), -1)
                cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
                # Draw text
                cv2.putText(image, text, (x1, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

            # Save the visualized image
            output_filename = f"{Path(relative_img_path).stem}_visualized.jpg"
            output_path = dataset_output_dir / output_filename
            cv2.imwrite(str(output_path), image)
            saved_count += 1

        print(f"  Saved {saved_count} visualizations for dataset '{dataset_name}'.")

    print("\nVisualization complete.")


def main(args):
    visualize_results(
        json_path=args.json_path,
        output_dir=args.out_dir,
        max_items_per_dataset=args.max_items,
        bbox_format=args.bbox_format,
        coord_type=args.coord_type
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize bounding box predictions from inference results.")
    parser.add_argument("--json_path", required=True, help="Path to the JSON file with inference results.")
    parser.add_argument("--out_dir", required=True, help="Directory where the output images will be saved.")
    parser.add_argument("--max_items", type=int, default=None, help="Maximum number of images to visualize per dataset. Default is all.")

    # Bbox format and coordinate type options
    parser.add_argument("--bbox_format", type=str, default='x1y1x2y2',
                        choices=['x1y1x2y2', 'cx_cy_w_h'],
                        help="Format of bbox in results: 'x1y1x2y2' (corner format) or 'cx_cy_w_h' (center+wh format). Default is 'x1y1x2y2'.")
    parser.add_argument("--coord_type", type=str, default='relative',
                        choices=['relative', 'absolute'],
                        help="Type of coordinates: 'relative' (values in [0,1]) or 'absolute' (pixel values). Default is 'relative'.")

    parser.add_argument("--debug", action="store_true", help="Enable debug mode.")

    args = parser.parse_args()

    if args.debug:
        import debugpy
        debugpy.listen(('localhost', 30010))
        print("Waiting for debugger to attach...")
        debugpy.wait_for_client()
        print("Debugger attached.")

    main(args)
