"""
Batch processing functionality for multiple question papers
"""

import os
import json
from pathlib import Path
from typing import List, Dict
from main import ImprovedQuestionExtractor  
from utils import validate_image_path
import logging

logger = logging.getLogger(__name__)

class BatchProcessor:
    def __init__(self, output_folder: str = "batch_extracted_questions"):
        """
        Initialize batch processor
        
        Args:
            output_folder: Base folder for all batch processing results
        """
        self.processor = ImprovedQuestionExtractor(output_folder)  # <-- FIX: Corrected class name
        self.batch_results = []
        
    def process_folder(self, folder_path: str) -> Dict:
        """
        Process all images in a folder
        
        Args:
            folder_path: Path to folder containing question paper images
            
        Returns:
            Batch processing results
        """
        folder = Path(folder_path)
        if not folder.exists():
            return {'error': f'Folder {folder_path} does not exist'}
        
        # Find all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.bmp', '.gif'}
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(folder.glob(f'*{ext}'))
            image_files.extend(folder.glob(f'*{ext.upper()}'))
        
        if not image_files:
            return {'error': 'No image files found in the folder'}
        
        # Process each image
        results = []
        for image_file in image_files:
            logger.info(f"Processing: {image_file.name}")
            
            result = self.processor.process_document(str(image_file))
            
            if result.get('success'):
                result['status'] = 'success'
            else:
                result['status'] = 'error'
                result['error'] = result.get('message', 'Unknown processing error')
            result['paper_name'] = image_file.name
            results.append(result)
        
        # Save batch summary
        self.save_batch_summary(results, folder.name)
        
        return {
            'total_papers': len(image_files),
            'successful': len([r for r in results if r['status'] == 'success']),
            'failed': len([r for r in results if r['status'] == 'error']),
            'results': results
        }
    
    def save_batch_summary(self, results: List[Dict], batch_name: str):
        """
        Save batch processing summary
        
        Args:
            results: List of processing results
            batch_name: Name for the batch
        """
        summary = {
            'batch_name': batch_name,
            'total_papers': len(results),
            'successful': len([r for r in results if r['status'] == 'success']),
            'failed': len([r for r in results if r['status'] == 'error']),
            'total_questions': sum(r.get('total_questions', 0) for r in results),
            'results': results
        }
        
        # NOTE: self.processor.output_folder is a Path object from main.py
        summary_path = Path(self.processor.output_folder) / f"batch_summary_{batch_name}.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

def main():
    """
    Main function for batch processing
    """
    print("Batch Question Paper Processor")
    print("=" * 50)
    
    folder_path = input("Enter the path to folder containing question papers: ").strip()
    
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' does not exist!")
        return
    
    batch_processor = BatchProcessor()
    results = batch_processor.process_folder(folder_path)
    
    if 'error' in results:
        print(f"❌ Error: {results['error']}")
        return
    
    print(f"\n✅ Batch processing completed!")
    print(f"📊 Total papers: {results['total_papers']}")
    print(f"✅ Successful: {results['successful']}")
    print(f"❌ Failed: {results['failed']}")
    
    if results['failed'] > 0:
        print("\n❌ Failed papers:")
        for result in results['results']:
            if result['status'] == 'error':
                print(f"  - {result['paper_name']}: {result['error']}")

if __name__ == "__main__":
    main()