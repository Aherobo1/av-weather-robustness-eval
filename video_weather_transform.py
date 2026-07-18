#!/usr/bin/env python3
"""
Video Weather Transformation for Alpamayo Testing

This script transforms video frames from NVIDIA's PhysicalAI-AV dataset
to different weather conditions (night, rain, fog, snow) while maintaining
the data format required by Alpamayo.

Usage:
    python video_weather_transform.py

Author: Alpha Mobility R&D
Date: January 2026
"""

import os
import sys
import torch
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import cv2
from typing import Dict, List, Tuple, Optional
import json
from datetime import datetime

# Add alpamayo to path
sys.path.insert(0, '/workspace/alpamayo/src')


class VideoWeatherTransformer:
    """Transform video frames to different weather conditions."""
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        print("🌦️ Video Weather Transformer initialized")
    
    def transform_frame(self, frame: torch.Tensor, condition: str) -> torch.Tensor:
        """
        Transform a single frame to a weather condition.
        
        Args:
            frame: Tensor of shape [C, H, W] with values 0-1 or 0-255
            condition: One of 'night', 'rain', 'fog', 'snow', 'dusk'
        
        Returns:
            Transformed frame tensor
        """
        # Convert tensor to PIL Image
        if frame.max() <= 1.0:
            frame_np = (frame.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        else:
            frame_np = frame.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        
        pil_image = Image.fromarray(frame_np)
        
        # Apply weather transformation
        if condition == 'night':
            transformed = self._apply_night(pil_image)
        elif condition == 'rain':
            transformed = self._apply_rain(pil_image)
        elif condition == 'fog':
            transformed = self._apply_fog(pil_image)
        elif condition == 'snow':
            transformed = self._apply_snow(pil_image)
        elif condition == 'dusk':
            transformed = self._apply_dusk(pil_image)
        else:
            transformed = pil_image
        
        # Convert back to tensor
        transformed_np = np.array(transformed).astype(np.float32)
        if frame.max() <= 1.0:
            transformed_np = transformed_np / 255.0
        
        transformed_tensor = torch.from_numpy(transformed_np).permute(2, 0, 1)
        return transformed_tensor.to(frame.device)
    
    def _apply_night(self, img: Image.Image) -> Image.Image:
        """Apply night-time transformation."""
        # Reduce brightness significantly
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(0.3)
        
        # Add blue tint for night sky reflection
        img_array = np.array(img).astype(np.float32)
        img_array[:, :, 0] *= 0.7  # Reduce red
        img_array[:, :, 1] *= 0.8  # Reduce green slightly
        img_array[:, :, 2] *= 1.1  # Boost blue slightly
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)
        
        # Reduce contrast
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(0.8)
        
        # Add slight noise for low-light grain
        img_array = np.array(img).astype(np.float32)
        noise = np.random.normal(0, 5, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        
        return Image.fromarray(img_array)
    
    def _apply_rain(self, img: Image.Image) -> Image.Image:
        """Apply rainy condition transformation."""
        # Reduce brightness
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(0.7)
        
        # Reduce saturation (colors look muted in rain)
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(0.7)
        
        # Add slight blur for wet conditions
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        # Add rain streaks
        img_array = np.array(img).astype(np.float32)
        h, w = img_array.shape[:2]
        
        # Create rain streaks
        for _ in range(100):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h - 20)
            length = np.random.randint(10, 30)
            for i in range(length):
                if y + i < h:
                    img_array[y + i, x] = np.clip(img_array[y + i, x] + 50, 0, 255)
        
        return Image.fromarray(img_array.astype(np.uint8))
    
    def _apply_fog(self, img: Image.Image) -> Image.Image:
        """Apply foggy condition transformation."""
        img_array = np.array(img).astype(np.float32)
        
        # Create fog layer (white overlay with gradient)
        h, w = img_array.shape[:2]
        fog_intensity = np.linspace(0.2, 0.6, h).reshape(-1, 1, 1)
        fog_layer = np.ones_like(img_array) * 220  # Light gray fog
        
        # Blend with fog
        img_array = img_array * (1 - fog_intensity) + fog_layer * fog_intensity
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)
        
        # Reduce contrast
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(0.6)
        
        # Slight blur for fog effect
        img = img.filter(ImageFilter.GaussianBlur(radius=1.5))
        
        return img
    
    def _apply_snow(self, img: Image.Image) -> Image.Image:
        """Apply snowy condition transformation."""
        # Increase brightness (snow reflects light)
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(1.1)
        
        # Reduce saturation
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(0.5)
        
        # Add white/blue tint
        img_array = np.array(img).astype(np.float32)
        img_array[:, :, 0] *= 0.95
        img_array[:, :, 1] *= 0.95
        img_array[:, :, 2] *= 1.05
        
        # Add snow particles
        h, w = img_array.shape[:2]
        num_snowflakes = 200
        for _ in range(num_snowflakes):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            size = np.random.randint(1, 4)
            img_array[max(0, y-size):min(h, y+size), max(0, x-size):min(w, x+size)] = 255
        
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        return Image.fromarray(img_array)
    
    def _apply_dusk(self, img: Image.Image) -> Image.Image:
        """Apply dusk/sunset transformation."""
        # Reduce brightness slightly
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(0.7)
        
        # Add orange/warm tint
        img_array = np.array(img).astype(np.float32)
        img_array[:, :, 0] *= 1.2  # Boost red
        img_array[:, :, 1] *= 0.9  # Reduce green slightly
        img_array[:, :, 2] *= 0.7  # Reduce blue
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)
        
        # Increase contrast slightly for dramatic effect
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(1.1)
        
        return img
    
    def transform_video_frames(
        self, 
        image_frames: torch.Tensor, 
        condition: str,
        progress_callback=None
    ) -> torch.Tensor:
        """
        Transform all frames in a video tensor.
        
        Args:
            image_frames: Tensor of shape [B, N, C, H, W] or [N, C, H, W]
            condition: Weather condition to apply
            progress_callback: Optional callback for progress updates
        
        Returns:
            Transformed video tensor with same shape
        """
        original_shape = image_frames.shape
        
        # Handle different input shapes
        if len(original_shape) == 5:
            B, N, C, H, W = original_shape
            frames_flat = image_frames.reshape(-1, C, H, W)
        else:
            N, C, H, W = original_shape
            frames_flat = image_frames
            B = 1
        
        total_frames = frames_flat.shape[0]
        transformed_frames = []
        
        print(f"🔄 Transforming {total_frames} frames to {condition}...")
        
        for i in range(total_frames):
            frame = frames_flat[i]
            transformed = self.transform_frame(frame, condition)
            transformed_frames.append(transformed)
            
            if progress_callback:
                progress_callback(i + 1, total_frames)
            elif (i + 1) % 10 == 0:
                print(f"   Processed {i + 1}/{total_frames} frames")
        
        # Stack and reshape
        result = torch.stack(transformed_frames)
        
        if len(original_shape) == 5:
            result = result.reshape(B, N, C, H, W)
        
        print(f"✅ Transformation complete: {condition}")
        return result


def save_comparison_grid(
    original_frames: torch.Tensor,
    transformed_frames: torch.Tensor,
    condition: str,
    output_path: str
):
    """Save a comparison grid showing original vs transformed frames."""
    import matplotlib.pyplot as plt
    
    # Take first 4 frames for comparison
    num_frames = min(4, original_frames.shape[0])
    
    fig, axes = plt.subplots(2, num_frames, figsize=(4 * num_frames, 8))
    
    for i in range(num_frames):
        # Original
        orig = original_frames[i].permute(1, 2, 0).cpu().numpy()
        if orig.max() <= 1.0:
            orig = (orig * 255).astype(np.uint8)
        else:
            orig = orig.astype(np.uint8)
        axes[0, i].imshow(orig)
        axes[0, i].set_title(f'Original Frame {i+1}')
        axes[0, i].axis('off')
        
        # Transformed
        trans = transformed_frames[i].permute(1, 2, 0).cpu().numpy()
        if trans.max() <= 1.0:
            trans = (trans * 255).astype(np.uint8)
        else:
            trans = trans.astype(np.uint8)
        axes[1, i].imshow(trans)
        axes[1, i].set_title(f'{condition.title()} Frame {i+1}')
        axes[1, i].axis('off')
    
    plt.suptitle(f'Video Weather Transformation: Original vs {condition.title()}', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Comparison grid saved to: {output_path}")


if __name__ == "__main__":
    # Test the transformer
    print("Testing Video Weather Transformer...")
    
    transformer = VideoWeatherTransformer()
    
    # Create a test frame (random image)
    test_frame = torch.rand(3, 480, 640)
    
    for condition in ['night', 'rain', 'fog', 'snow', 'dusk']:
        transformed = transformer.transform_frame(test_frame, condition)
        print(f"  {condition}: {transformed.shape}")
    
    print("\n✅ Transformer test complete!")
