"""
Configuration settings for the Question Paper Processor
"""

# OCR Settings
OCR_CONFIG = {
    'confidence_threshold': 30,
    'y_tolerance': 10,  # Pixels tolerance for same line
    'padding': 20,      # Padding around question snippets
}

# Question Detection Patterns
QUESTION_PATTERNS = {
    'main_question': r'^\s*(?:Q\.|Question\s+)?(\d+)[\.,\)]\s*',
    'sub_question_roman': r'^\s*([ivxlcdm]+)[\.\)]\s*',
    'sub_question_alpha': r'^\s*([a-z])[\.\)]\s*',
    'sub_question_number': r'^\s*\((\d+)\)\s*',
    'passage_start': r'(?i)\b(?:passage|extract|read\s+the\s+following)\b',
    'poem_start': r'(?i)\b(?:poem|verse|stanza)\b',
    'blank_fill': r'_{2,}|\(\s*\)',
    'mcq_option': r'^\s*[A-D][\.\)]\s*'
}

# Processing Settings
PROCESSING_CONFIG = {
    'min_question_length': 10,
    'max_lines_per_question': 50,
    'default_output_folder': 'extracted_questions'
}

# Folder Structure
FOLDER_STRUCTURE = {
    'subjective': 'subjective',
    'passages': 'passages',
    'poems': 'poems'
}
