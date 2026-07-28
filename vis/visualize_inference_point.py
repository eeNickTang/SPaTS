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


def visualize_results(json_path, output_dir, data_root, max_items_per_dataset=None):
    """
    Visualizes point predictions from a JSON results file.

    Args:
        json_path (str): Path to the input JSON file containing inference results.
        output_dir (str): Directory to save the visualized images.
        data_root (str): The root directory where the dataset images are stored.
        max_items_per_dataset (int, optional): Max items to visualize per dataset. Defaults to None (all).
    """
    print(f"Loading results from: {json_path}")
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
            image_path = Path(dataset_image_root.get(dataset_name, data_root)) / relative_img_path
            
            if not image_path.exists():
                print(f"  [Warning] Image not found, skipping: {image_path}")
                continue

            # Load the image
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"  [Warning] Failed to load image, skipping: {image_path}")
                continue
            
            im_h, im_w = image.shape[:2]

            # Draw each predicted object's point
            for obj_idx, obj in enumerate(item['objects']):
                point = obj.get('position')
                if not point or len(point) != 2:
                    continue

                label = obj.get('content', 'N/A')
                score = obj.get('score', -1.0)
                color = colors[obj_idx % len(colors)]

                # Point format is [x, y] in relative coordinates [0, 1]
                # Convert to absolute pixel coordinates
                x, y = point
                x = int(x * im_w)
                y = int(y * im_h)
                
                # Draw the point
                cv2.circle(image, (x, y), 5, color, -1)

                # Prepare text for label and score
                text = f"{label}: {score:.2f}"
                (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                
                # Draw a filled rectangle for the text background
                # Position text above the point, shifting if it goes off-screen
                text_y = y - 10 if y - 10 > 10 else y + text_height + 10
                cv2.rectangle(image, (x, text_y - text_height - baseline), (x + text_width, text_y + baseline), color, -1)
                
                # Put the text on the image
                cv2.putText(image, text, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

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
        data_root=args.image_root,
        max_items_per_dataset=args.max_items
    )

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize bounding box predictions from inference results.")
    parser.add_argument("--json_path", required=True, help="Path to the JSON file with inference results.")
    parser.add_argument("--image_root", required=True, help="Root directory where dataset images are stored.")
    parser.add_argument("--out_dir", required=True, help="Directory where the output images will be saved.")
    parser.add_argument("--max_items", type=int, default=None, help="Maximum number of images to visualize per dataset. Default is all.")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode.")
    
    args = parser.parse_args()

    if args.debug:
        import debugpy
        debugpy.listen(('localhost', 30010))
        print("Waiting for debugger to attach...")
        debugpy.wait_for_client()
        print("Debugger attached.")

    main(args)
