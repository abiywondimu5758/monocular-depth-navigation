"""
Monocular Depth Estimation Script

Processes images to generate depth maps using Intel DPT-Large model.
"""

import sys
import os

# Add the parent directory to Python path to find the code modules
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
code_dir = os.path.join(parent_dir, 'code')
sys.path.insert(0, code_dir)

import numpy as np
import matplotlib.pyplot as plt
from depth_estimator import DepthEstimator
import cv2
from PIL import Image

# Set up plotting
plt.style.use('default')
plt.rcParams['figure.figsize'] = (12, 8)

def main():
    # Step 1: Initialize Depth Estimator
    estimator = DepthEstimator(model_name="Intel/dpt-large")
    
    # Step 2: Check for sample images
    data_dir = "data"
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    
    sample_images = []
    for file in os.listdir(data_dir):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            sample_images.append(os.path.join(data_dir, file))
    
    print(f"Found {len(sample_images)} sample images:")
    for img_path in sample_images:
        print(f"  - {os.path.basename(img_path)}")
    
    # Step 3: Process sample images
    if sample_images:
        results = []
        
        for i, img_path in enumerate(sample_images[:3]):  # Limit to 3 for demo
            print(f"Processing: {os.path.basename(img_path)}")
            
            try:
                depth_map, original_image = estimator.predict_depth(img_path)
                results.append({
                    'image_path': img_path,
                    'depth_map': depth_map,
                    'original_image': original_image,
                    'mean_depth': np.mean(depth_map),
                    'depth_std': np.std(depth_map)
                })
                
                # Save individual result
                estimator.visualize_depth(
                    depth_map, original_image, 
                    f"demo/depth_result_{i+1}.png"
                )
                plt.close()  # Close the plot
                
                print(f"  Mean depth: {np.mean(depth_map):.3f}, Std: {np.std(depth_map):.3f}")
                
            except Exception as e:
                print(f"  Error: {e}")
        
        # Step 4: Analysis
        if results:
            print(f"\nDepth Analysis Summary:")
            print("-" * 40)
            
            for i, result in enumerate(results):
                img_name = os.path.basename(result['image_path'])
                mean_depth = result['mean_depth']
                depth_std = result['depth_std']
                
                print(f"Image {i+1}: {img_name}")
                print(f"  Mean depth: {mean_depth:.3f} (0=close, 1=far)")
                print(f"  Depth variation: {depth_std:.3f}")
                
                if mean_depth < 0.3:
                    print(f"  Scene appears close-up")
                elif mean_depth > 0.7:
                    print(f"  Scene appears open/distant")
                else:
                    print(f"  Scene appears medium distance")
                
                if depth_std > 0.2:
                    print(f"  High depth variation")
                else:
                    print(f"  Low depth variation")
                print()
            
            # Create comparison visualization
            fig, axes = plt.subplots(2, len(results), figsize=(4*len(results), 8))
            
            for i, result in enumerate(results):
                # Original image
                axes[0, i].imshow(result['original_image'])
                axes[0, i].set_title(f"Original {i+1}")
                axes[0, i].axis('off')
                
                # Depth map
                axes[1, i].imshow(result['depth_map'], cmap='plasma')
                axes[1, i].set_title(f"Depth {i+1}")
                axes[1, i].axis('off')
            
            plt.tight_layout()
            plt.savefig("demo/depth_comparison.png", dpi=300, bbox_inches='tight')
            plt.show()
            
            print("Analysis complete! Check ../demo/depth_comparison.png")
    
    else:
        print("No sample images found. Please add some images to the data/ folder.")
        print("You can download sample indoor images from NYU Depth Dataset or record your own.")

if __name__ == "__main__":
    main()
