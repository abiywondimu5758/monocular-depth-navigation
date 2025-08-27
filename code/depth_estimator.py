"""
Monocular Depth Estimation using MiDaS/DPT
Core module for running depth inference on images and videos
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from transformers import DPTFeatureExtractor, DPTForDepthEstimation
import os


class DepthEstimator:
    def __init__(self, model_name="Intel/dpt-large"):
        """
        Initialize depth estimator with MiDaS/DPT model
        
        Args:
            model_name: HuggingFace model name (default: Intel/dpt-large)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model and feature extractor
        self.feature_extractor = DPTFeatureExtractor.from_pretrained(model_name)
        self.model = DPTForDepthEstimation.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
    def predict_depth(self, image_path):
        """
        Predict depth for a single image
        
        Args:
            image_path: Path to input image
            
        Returns:
            depth_map: Normalized depth map (0-1)
            original_image: Original image as numpy array
        """
        # Load and preprocess image
        image = Image.open(image_path)
        original_image = np.array(image)
        
        # Prepare inputs
        inputs = self.feature_extractor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Predict depth
        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth
            
        # Post-process depth map
        depth_map = predicted_depth.squeeze().cpu().numpy()
        depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
        
        return depth_map, original_image
    
    def predict_depth_video(self, video_path, output_path=None, max_frames=None):
        """
        Predict depth for video frames
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video (optional)
            max_frames: Maximum number of frames to process (optional)
            
        Returns:
            depth_frames: List of depth maps
            original_frames: List of original frames
        """
        cap = cv2.VideoCapture(video_path)
        depth_frames = []
        original_frames = []
        
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            if max_frames and frame_count >= max_frames:
                break
                
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame_rgb)
            
            # Predict depth
            inputs = self.feature_extractor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                predicted_depth = outputs.predicted_depth
                
            depth_map = predicted_depth.squeeze().cpu().numpy()
            depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
            
            depth_frames.append(depth_map)
            original_frames.append(frame_rgb)
            
            frame_count += 1
            
        cap.release()
        return depth_frames, original_frames
    
    def visualize_depth(self, depth_map, original_image=None, save_path=None):
        """
        Visualize depth map with color mapping
        
        Args:
            depth_map: Depth map array
            original_image: Original image for overlay (optional)
            save_path: Path to save visualization (optional)
        """
        plt.figure(figsize=(15, 5))
        
        if original_image is not None:
            # Original image
            plt.subplot(1, 3, 1)
            plt.imshow(original_image)
            plt.title('Original Image')
            plt.axis('off')
            
            # Depth map
            plt.subplot(1, 3, 2)
            plt.imshow(depth_map, cmap='plasma')
            plt.title('Depth Map')
            plt.axis('off')
            
            # Overlay
            plt.subplot(1, 3, 3)
            overlay = self._create_overlay(original_image, depth_map)
            plt.imshow(overlay)
            plt.title('Depth Overlay')
            plt.axis('off')
        else:
            plt.imshow(depth_map, cmap='plasma')
            plt.title('Depth Map')
            plt.axis('off')
            
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def _create_overlay(self, image, depth_map, alpha=0.7):
        """Create depth overlay on original image"""
        # Resize depth map to match image size
        depth_resized = cv2.resize(depth_map, (image.shape[1], image.shape[0]))
        
        # Create color map
        depth_colored = plt.cm.plasma(depth_resized)[:, :, :3]
        
        # Blend with original image
        overlay = alpha * depth_colored + (1 - alpha) * image / 255.0
        return np.clip(overlay, 0, 1)


def main():
    """Example usage"""
    # Initialize estimator
    estimator = DepthEstimator()
    
    # Example with sample image (you'll need to provide your own)
    sample_image_path = "data/sample_image.jpg"
    
    if os.path.exists(sample_image_path):
        depth_map, original_image = estimator.predict_depth(sample_image_path)
        estimator.visualize_depth(depth_map, original_image, "demo/sample_depth_result.png")
    else:
        print(f"Sample image not found at {sample_image_path}")
        print("Please add a sample image to test the depth estimator")


if __name__ == "__main__":
    main()
