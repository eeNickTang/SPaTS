python vis/visualize_inference_bbox.py   \
    --json_path output/inference/bbox/spats-spot-2b-grpo-final-totaltext/results_totaltext.json   \
    --out_dir output/visualization/spats-spot-2b-grpo-final-totaltext   \
    --bbox_format cx_cy_w_h \
    --coord_type relative \
    --max_items 200