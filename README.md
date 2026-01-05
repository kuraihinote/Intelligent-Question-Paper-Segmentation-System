# Question Paper Processor

A Python application that automatically detects, extracts, and saves individual questions from uploaded question paper images.

## Features

- **Question Detection**: Automatically identifies individual questions numbered 1, 2, 3, etc.
- **Sub-question Handling**: Includes sub-questions with Roman numerals (i, ii, iii) or alphabets (a, b, c)
- **Passage/Poem Processing**: Detects and extracts complete passages or poems with their associated questions
- **Smart Cropping**: Creates precise image snippets for each question
- **Organized Storage**: Saves questions in categorized folders (subjective, passages, poems)
- **Metadata Generation**: Creates JSON files with question details and structure
- **Batch Processing**: Process multiple question papers at once

## Installation

1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

- **CLI**: `python main.py <path_to_pdf_or_image>`
- **Light UI**: `python ui.py`
