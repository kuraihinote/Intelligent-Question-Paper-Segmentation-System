"""
Utility functions for the Question Paper Processor
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional

def validate_image_path(image_path: str) -> bool:
    """
    Validate if the image path exists and is a valid image file
    
    Args:
        image_path: Path to the image file
        
    Returns:
        True if valid, False otherwise
    """
    if not os.path.exists(image_path):
        return False
    
    valid_extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.bmp', '.gif'}
    return Path(image_path).suffix.lower() in valid_extensions

def create_directory_structure(base_path: str) -> Dict[str, Path]:
    """
    Create the directory structure for organized question storage
    
    Args:
        base_path: Base directory path
        
    Returns:
        Dictionary with folder paths
    """
    base = Path(base_path)
    base.mkdir(exist_ok=True)
    
    folders = {
        'subjective': base / 'subjective',
        'passages': base / 'passages',
        'poems': base / 'poems'
    }
    
    for folder in folders.values():
        folder.mkdir(exist_ok=True)
    
    return folders

def enhance_image_quality(image: np.ndarray) -> np.ndarray:
    """
    Apply additional image enhancement techniques
    
    Args:
        image: Input image array
        
    Returns:
        Enhanced image array
    """
    # Apply bilateral filter for noise reduction while preserving edges
    filtered = cv2.bilateralFilter(image, 9, 75, 75)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(filtered)
    
    return enhanced

def get_image_info(image_path: str) -> Dict:
    """
    Get basic information about the image
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Dictionary with image information
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            return {'error': 'Could not load image'}
        
        height, width = image.shape[:2]
        file_size = os.path.getsize(image_path)
        
        return {
            'width': width,
            'height': height,
            'channels': image.shape[2] if len(image.shape) > 2 else 1,
            'file_size': file_size,
            'format': Path(image_path).suffix.upper(),
            'path': image_path
        }
    except Exception as e:
        return {'error': str(e)}

def clean_text(text: str) -> str:
    """
    Clean and normalize extracted text
    
    Args:
        text: Raw text string
        
    Returns:
        Cleaned text string
    """
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove special characters that might interfere with processing
    text = text.replace('\x00', '')  # Remove null characters
    text = text.replace('\ufeff', '')  # Remove BOM
    
    return text.strip()

def format_question_number(num: str) -> str:
    """
    Format question number consistently
    
    Args:
        num: Question number string
        
    Returns:
        Formatted question number
    """
    try:
        return f"Q{int(num):02d}"
    except (ValueError, TypeError):
        return f"Q{num}"