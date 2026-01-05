import cv2
import numpy as np
import pytesseract
import re
from pathlib import Path
import json
from typing import List, Dict, Optional, Callable
import logging
from pdf2image import convert_from_path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImprovedQuestionExtractor:
    def __init__(
        self,
        output_folder: str = "question_snippets",
        progress_callback: Optional[Callable[[str, int, int], None]] = None
    ):
        self.output_folder = Path(output_folder)
        self.output_folder.mkdir(exist_ok=True)
        self.progress_callback = progress_callback

        self.images_folder = self.output_folder / "images"
        self.text_folder = self.output_folder / "text"
        self.temp_folder = self.output_folder / "temp"

        for folder in [self.images_folder, self.text_folder, self.temp_folder]:
            folder.mkdir(exist_ok=True)

        self.main_question_patterns = [
            r'^\s*(\d+)\s*[\.:,\)\]]\s*',
            r'^\s*Question\s+(\d+)\s*[\.:,\)\]]\s*',
            r'^\s*Q\s*(\d+)\s*[\.:,\)\]]\s*'
        ]

        self.sub_question_patterns = [
            r'^\s*(\([a-d]\)|[a-d][\.\)])\s+',
            r'^\s*(\([GQ]?[ivxlcdmIVXLCDM]+\)|[GQ]?[ivxlcdmIVXLCDM]+[\.\)])\s+'
        ]
        
        self.exclude_patterns = [
            r'^\s*Instructions[:\s]*',
            r'^\s*General Instructions[:\s]*',
            r'^\s*Note[:\s]*',
            r'^\s*Time allowed',
            r'^\s*Maximum Marks',
            r'Candidates must write',
            r'Q\.P\. Code',
            r'Please check that this question',
            r'All questions are compulsory',
            r'SECTION\s*[-A-Z]+',
            r'Subjective Type Questions',
            r'Objective Type Questions',
            r'Employability Skills',
            r'SAMPLE\s+QUESTION\s+PAPER',
            r'^\s*DATA SCIENCE\s*$',
            r'\d+\s*marks\s*for\s*(content|expression)',
            r'Marking\s*[:\-]',
            r'^\s*Class\s+\d+',
            r'^\s*MM\s*[:\s]*\d+',
            r'^\(?OR\)?$',
            r'Sustainable Development Goals'
        ]

        self.ocr_config = r'--oem 3 --psm 6'
        self.dpi = 300
        self.margin = 20
        self.page_separator_height = 30
        self.page_overlap = 40
        self.subquestion_margin = 12
        self.passage_margin = 12
        self.ocr_conf_threshold = 30
        self.debug_mode = True
        self._text_blocks_cache = {}

        self.passage_patterns = [
            r'\bpassage\b',
            r'\bread\s+the\s+following\b',
            r'\bextract\b',
            r'\bcomprehension\b'
        ]
        self.poem_patterns = [
            r'\bpoem\b',
            r'\bpoetry\b',
            r'\bstanza\b',
            r'\bverse\b'
        ]
        self.output_exclude_patterns = [
            r'^\s*SECTION\s*[-A-Z]+\s*$',
            r'^\s*\(?(Subjective|Objective)\s+Type\s+Questions\)?\s*\(?\d*\s*marks\)?\s*$',
            r'^\s*Answer\s+any\s+\d+\s+out\s+of\s+the\s+given\s+\d+\s+questions\b',
            r'^\s*Answer\s+each\s+question\b',
            r'^\s*question\s+in\s+\d+.*\bwords\b',
            r'^\s*Instructions[:\s]*$',
            r'^\s*General Instructions[:\s]*$',
            r'^\s*Q\.P\.\s*Code\b',
            r'^\s*Maximum\s+Marks\b',
            r'^\s*Time\s+allowed\b',
            r'^\s*All\s+questions\s+are\s+compulsory\b'
        ]
        self.footer_patterns = [
            r'^\s*P\.T\.O\.?\s*$',
            r'^\s*(?:[\w\-]+\s+)*Page\s+\d+\s*(?:P\.T\.O\.?)?\s*$'
        ]

    def debug_print(self, message: str, level: str = "INFO"):
        if self.debug_mode:
            print(f"[{level}] {message}")

    def _report_progress(self, stage: str, current: int, total: Optional[int]) -> None:
        if not self.progress_callback:
            return
        safe_total = int(total) if total is not None else 0
        try:
            self.progress_callback(stage, int(current), safe_total)
        except Exception:
            pass

    def is_numbered_subquestion(self, text: str, is_bold: bool) -> bool:
        match = re.match(r'^\s*\(?(\d+)\)?[\.\)]', text)
        if not match:
            return False
        if is_bold:
            return False
        if len(text.strip()) > 250:
            return False
        subq_keywords = [r"\([a-dA-D]\)", r"[a-dA-D]\.", r"\([ivxlcdmIVXLCDM]+\)"]
        for pat in subq_keywords:
            if re.search(pat, text):
                return True
        return True        

    def convert_pdf_to_images(self, pdf_path: str) -> List[str]:
        try:
            self.debug_print(f"Converting PDF to images: {pdf_path}")
            images = convert_from_path(pdf_path, dpi=self.dpi, fmt='PNG')
            image_paths = []
            self._report_progress("convert", 0, len(images))
            for i, image in enumerate(images):
                image_path = self.temp_folder / f"page_{i+1}.png"
                image.save(image_path, 'PNG', dpi=(self.dpi, self.dpi))
                image_paths.append(str(image_path))
                self._report_progress("convert", i + 1, len(images))
            return image_paths
        except Exception as e:
            self.debug_print(f"Error converting PDF: {str(e)}", "ERROR")
            return []

    def should_exclude_text(self, text: str) -> bool:
        return any(re.search(pattern, text, re.IGNORECASE) for pattern in self.exclude_patterns)

    def should_drop_output_line(self, text: str) -> bool:
        if any(re.match(pattern, text, re.IGNORECASE) for pattern in self.footer_patterns):
            return True
        return any(re.match(pattern, text, re.IGNORECASE) for pattern in self.output_exclude_patterns)

    def is_sub_question(self, text: str) -> bool:
        return any(re.match(pattern, text) for pattern in self.sub_question_patterns)

    def is_option_line(self, text: str) -> bool:
        return re.match(r'^\s*(\([A-D]\)|[A-D][\.\)])\s+\S', text) is not None

    def is_main_question_line(self, text: str) -> bool:
        clean_text = re.sub(r'\s+', ' ', text).strip()
        return any(re.match(pattern, clean_text) for pattern in self.main_question_patterns)

    def is_subquestion_start(self, text: str, is_bold: bool) -> bool:
        clean_text = re.sub(r'\s+', ' ', text).strip()
        if self.is_main_question_line(clean_text):
            return False
        if self.is_option_line(clean_text):
            return False
        if self.is_sub_question(clean_text):
            return True
        return self.is_numbered_subquestion(clean_text, is_bold)

    def extract_subquestion_label(self, text: str, fallback: str) -> str:
        patterns = [
            r'^\s*\(?([a-dA-D])\)?[\.:)]?',
            r'^\s*\(?[GQ]?([ivxlcdmIVXLCDM]+)\)?[\.:)]?',
            r'^\s*\(?(\d+)\)?[\.:)]?'
        ]
        for pattern in patterns:
            match = re.match(pattern, text)
            if match:
                label = match.group(1)
                return label.lower() if label.isalpha() else label
        return fallback

    def _safe_suffix(self, label: str, fallback: str) -> str:
        safe = re.sub(r'[^A-Za-z0-9]+', '', label)
        return safe if safe else fallback

    def get_text_blocks(self, image_path: str) -> List[Dict]:
        cached = self._text_blocks_cache.get(image_path)
        if cached is not None:
            return cached
        blocks = self.extract_text_with_positions(image_path)
        self._text_blocks_cache[image_path] = blocks
        return blocks

    def collect_region_blocks(self, image_paths: List[str], region: Dict) -> List[Dict]:
        blocks = []
        for page_idx in range(region['start_page'], region['end_page'] + 1):
            page_blocks = self.get_text_blocks(image_paths[page_idx])
            for block in page_blocks:
                if block['confidence'] < self.ocr_conf_threshold:
                    continue
                y = block['y']
                if page_idx == region['start_page'] and y < region['start_y']:
                    continue
                if page_idx == region['end_page'] and y > region['end_y']:
                    continue
                blocks.append({'page_index': page_idx, 'block': block})
        return sorted(blocks, key=lambda b: (b['page_index'], b['block']['y'], b['block']['x']))

    def _get_page_heights(self, image_paths: List[str]) -> List[int]:
        heights = []
        for img_path in image_paths:
            img = cv2.imread(img_path)
            heights.append(img.shape[0] if img is not None else 1000)
        return heights

    def extract_text_with_positions(self, image_path: str) -> List[Dict]:
        image = cv2.imread(image_path)
        if image is None:
            return []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        data = pytesseract.image_to_data(gray, config=self.ocr_config, output_type=pytesseract.Output.DICT)
        text_blocks = []
        current_line = []
        current_line_top = None

        for i in range(len(data['text'])):
            text = data['text'][i].strip()
            conf = int(data['conf'][i])
            if conf > 20 and text:
                x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                if current_line_top is None or abs(y - current_line_top) < 10:
                    current_line.append({ 'text': text, 'x': x, 'y': y, 'width': w, 'height': h, 'confidence': conf })
                    current_line_top = y if current_line_top is None else current_line_top
                else:
                    block = self._finalize_text_block(current_line, current_line_top, image)
                    text_blocks.append(block)
                    current_line = [{ 'text': text, 'x': x, 'y': y, 'width': w, 'height': h, 'confidence': conf }]
                    current_line_top = y

        if current_line:
            block = self._finalize_text_block(current_line, current_line_top, image)
            text_blocks.append(block)

        return sorted(text_blocks, key=lambda b: b['y'])

    def _finalize_text_block(self, line_words: List[Dict], top: int, image) -> Dict:
        line_text = ' '.join([w['text'] for w in line_words])
        x_min = min(w['x'] for w in line_words)
        x_max = max(w['x'] + w['width'] for w in line_words)
        width = x_max - x_min
        y = top
        height = max(w['height'] for w in line_words)
        confidence = np.mean([w['confidence'] for w in line_words])
        block = {
            'text': line_text,
            'x': x_min,
            'y': y,
            'width': width,
            'height': height,
            'confidence': confidence,
            'is_bold': self._check_boldness(image[y:y+height, x_min:x_min+width])
        }
        return block

    def _check_boldness(self, region) -> bool:
        if region.shape[0] == 0 or region.shape[1] == 0:
            return False
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        black_ratio = np.sum(binary == 0) / (binary.shape[0] * binary.shape[1])
        return black_ratio > 0.15
    
    def find_all_question_starts(self, image_paths: List[str]) -> List[Dict]:
        question_starts = []
        for page_idx, image_path in enumerate(image_paths):
            text_blocks = self.get_text_blocks(image_path)
            for block in text_blocks:
                text = block['text'].strip()
                if block['confidence'] < self.ocr_conf_threshold:
                    continue
                if self.should_exclude_text(text) or self.is_sub_question(text):
                    continue

                matched = False
                clean_text = re.sub(r'\s+', ' ', text).strip()

                for pattern in self.main_question_patterns:
                    match = re.match(pattern, clean_text)
                    if match:
                        qnum = int(match.group(1))
                        remainder = re.sub(pattern, '', clean_text).strip()
                        if len(re.sub(r'[^A-Za-z0-9]', '', remainder)) < 2:
                            continue
                        question_starts.append({
                            'question_number': qnum,
                            'page_index': page_idx,
                            'y_position': block['y'],
                            'x_position': block['x'],
                            'text': clean_text,
                            'is_bold': block['is_bold'],
                            'confidence': block['confidence']
                        })
                        matched = True
                        break

                if block['is_bold'] and not matched:
                    self.debug_print(
                        f"[WARN] BOLD line skipped but didn't match pattern: '{text}' on page {page_idx+1}"
                    )

        question_starts = sorted(question_starts, key=lambda x: (x['page_index'], x['y_position']))
        question_starts = self.normalize_question_numbers(question_starts)

        seen = {}
        unique = []
        for q in question_starts:
            num = q['question_number']
            if num not in seen:
                seen[num] = q
                unique.append(q)
                continue
            current = seen[num]
            if self.is_better_question_start(q, current):
                unique = [uq for uq in unique if uq['question_number'] != num]
                seen[num] = q
                unique.append(q)

        return sorted(unique, key=lambda x: (x['page_index'], x['y_position']))

    def normalize_question_numbers(self, question_starts: List[Dict]) -> List[Dict]:
        if len(question_starts) < 3:
            return question_starts

        counts = {}
        for item in question_starts:
            counts[item['question_number']] = counts.get(item['question_number'], 0) + 1

        for idx in range(1, len(question_starts) - 1):
            prev_num = question_starts[idx - 1]['question_number']
            next_num = question_starts[idx + 1]['question_number']
            current_num = question_starts[idx]['question_number']
            if prev_num < next_num and (next_num - prev_num) == 2:
                expected = prev_num + 1
                if expected not in counts and current_num != expected:
                    self.debug_print(
                        f"[NORMALIZE] Adjusting Q{current_num} to Q{expected} on page "
                        f"{question_starts[idx]['page_index'] + 1}"
                    )
                    question_starts[idx]['question_number'] = expected

        return question_starts

    def is_better_question_start(self, candidate: Dict, current: Dict) -> bool:
        if candidate['is_bold'] != current['is_bold']:
            return candidate['is_bold']
        if candidate.get('confidence', 0) != current.get('confidence', 0):
            return candidate.get('confidence', 0) > current.get('confidence', 0)
        if candidate['page_index'] != current['page_index']:
            return candidate['page_index'] > current['page_index']
        return candidate['y_position'] > current['y_position']

    def calculate_question_boundaries(self, question_starts: List[Dict], image_paths: List[str],
                                      page_heights: Optional[List[int]] = None) -> List[Dict]:
        if page_heights is None:
            page_heights = self._get_page_heights(image_paths)

        question_regions = []
        for idx, start in enumerate(question_starts):
            next_question = question_starts[idx + 1] if idx + 1 < len(question_starts) else None

            region = {
                "question_number": start["question_number"],
                "start_page": start["page_index"],
                "start_y": max(0, start["y_position"] - self.margin),
                "end_page": start["page_index"],
                "end_y": page_heights[start["page_index"]],
                "spans_multiple_pages": False
            }

            if next_question:
                if next_question["page_index"] == start["page_index"]:
                    region["end_page"] = start["page_index"]
                    region["end_y"] = next_question["y_position"] - self.margin
                    region["spans_multiple_pages"] = False

                    self.debug_print(
                        f"[SAME PAGE] Q{start['question_number']} ends at y={region['end_y']}, "
                        f"Q{next_question['question_number']} starts at y={next_question['y_position']}"
                    )
                else:
                    region["end_page"] = next_question["page_index"]
                    region["end_y"] = max(0, next_question["y_position"] - self.margin)
                    region["spans_multiple_pages"] = True

                    self.debug_print(
                        f"[MULTI PAGE] Q{start['question_number']} spans from page "
                        f"{region['start_page'] + 1} to {region['end_page'] + 1}"
                    )
            else:
                region["end_page"] = len(image_paths) - 1
                region["end_y"] = page_heights[-1]
                region["spans_multiple_pages"] = region["end_page"] != region["start_page"]

            if region["end_y"] > page_heights[region["end_page"]]:
                region["end_y"] = page_heights[region["end_page"]]

            self.debug_print(
                f"[FINAL] Q{start['question_number']}: Page {region['start_page'] + 1} "
                f"y={region['start_y']} -> Page {region['end_page'] + 1} y={region['end_y']} "
                f"(spans: {region['spans_multiple_pages']})"
            )
            question_regions.append(region)

        return question_regions

    def find_subquestion_starts(self, region_blocks: List[Dict]) -> List[Dict]:
        starts = []
        for idx, item in enumerate(region_blocks):
            block = item['block']
            text = block['text'].strip()
            if not text:
                continue
            clean_text = re.sub(r'\s+', ' ', text).strip()
            if self.should_exclude_text(clean_text):
                continue
            if self.is_option_line(clean_text):
                continue
            if self.is_subquestion_start(clean_text, block['is_bold']):
                starts.append({
                    'order_index': idx,
                    'page_index': item['page_index'],
                    'y': block['y'],
                    'x': block['x'],
                    'text': clean_text,
                    'is_bold': block['is_bold']
                })
        return starts

    def calculate_subquestion_boundaries(self, subquestion_starts: List[Dict], question_region: Dict,
                                         page_heights: List[int]) -> List[Dict]:
        regions = []
        for idx, start in enumerate(subquestion_starts):
            next_start = subquestion_starts[idx + 1] if idx + 1 < len(subquestion_starts) else None
            start_page = start['page_index']
            start_y = max(0, start['y'] - self.subquestion_margin)
            if start_page == question_region['start_page']:
                start_y = max(start_y, question_region['start_y'])

            if next_start:
                end_page = next_start['page_index']
                end_y = max(0, next_start['y'] - self.subquestion_margin)
                if end_page == question_region['end_page']:
                    end_y = min(end_y, question_region['end_y'])
            else:
                end_page = question_region['end_page']
                end_y = question_region['end_y']

            if start_y >= page_heights[start_page]:
                continue
            if end_y > page_heights[end_page]:
                end_y = page_heights[end_page]
            if start_page == end_page and end_y <= start_y:
                continue

            label = self.extract_subquestion_label(start['text'], f"sub{idx + 1}")
            safe_label = self._safe_suffix(label, f"sub{idx + 1}")
            regions.append({
                'question_number': question_region['question_number'],
                'label': label,
                'safe_label': safe_label,
                'start_page': start_page,
                'start_y': start_y,
                'end_page': end_page,
                'end_y': end_y,
                'spans_multiple_pages': start_page != end_page
            })
        return regions

    def _roman_to_int(self, value: str) -> Optional[int]:
        if not value:
            return None
        roman = value.lower()
        if not re.fullmatch(r'[ivxlcdm]+', roman):
            return None
        mapping = {'i': 1, 'v': 5, 'x': 10, 'l': 50, 'c': 100, 'd': 500, 'm': 1000}
        total = 0
        prev = 0
        for ch in reversed(roman):
            curr = mapping[ch]
            if curr < prev:
                total -= curr
            else:
                total += curr
                prev = curr
        return total if total > 0 else None

    def _int_to_roman(self, value: int) -> str:
        mapping = [
            (1000, 'm'), (900, 'cm'), (500, 'd'), (400, 'cd'),
            (100, 'c'), (90, 'xc'), (50, 'l'), (40, 'xl'),
            (10, 'x'), (9, 'ix'), (5, 'v'), (4, 'iv'), (1, 'i')
        ]
        result = []
        remaining = max(0, value)
        for num, sym in mapping:
            while remaining >= num:
                result.append(sym)
                remaining -= num
        return ''.join(result) if result else 'i'

    def normalize_subquestion_regions(self, regions: List[Dict]) -> List[Dict]:
        if len(regions) < 2:
            return regions

        labels = [r['label'] for r in regions]
        roman_vals = [self._roman_to_int(label) for label in labels]
        alpha_vals = [ord(label) - ord('a') + 1 if re.fullmatch(r'[a-d]', label) else None for label in labels]

        roman_count = sum(v is not None for v in roman_vals)
        alpha_count = sum(v is not None for v in alpha_vals)

        if roman_count >= alpha_count and roman_count > 0:
            needs_norm = roman_count != len(labels) or len(set(roman_vals)) != roman_count
            if needs_norm:
                for idx, region in enumerate(regions):
                    label = self._int_to_roman(idx + 1)
                    region['label'] = label
                    region['safe_label'] = self._safe_suffix(label, f"sub{idx + 1}")
        elif alpha_count > 0:
            needs_norm = alpha_count != len(labels) or len(set(alpha_vals)) != alpha_count
            if needs_norm:
                for idx, region in enumerate(regions):
                    label = chr(ord('a') + idx)
                    region['label'] = label
                    region['safe_label'] = self._safe_suffix(label, f"sub{idx + 1}")

        return regions

    def detect_passage_block(self, question_region: Dict, region_blocks: List[Dict],
                             subquestion_starts: List[Dict], page_heights: List[int]) -> Optional[Dict]:
        passage_type = None
        passage_start = None
        passage_index = None

        for idx, item in enumerate(region_blocks):
            block = item['block']
            text = block['text'].strip()
            if not text:
                continue
            clean_text = re.sub(r'\s+', ' ', text).strip()
            if self.is_subquestion_start(clean_text, block['is_bold']):
                continue
            if any(re.search(pattern, clean_text, re.IGNORECASE) for pattern in self.passage_patterns):
                passage_type = "passage"
                passage_start = item
                passage_index = idx
                break
            if any(re.search(pattern, clean_text, re.IGNORECASE) for pattern in self.poem_patterns):
                passage_type = "poem"
                passage_start = item
                passage_index = idx
                break

        if not passage_type or passage_start is None:
            return None

        end_page = question_region['end_page']
        end_y = question_region['end_y']
        if passage_index is not None:
            for sub in subquestion_starts:
                if sub['order_index'] > passage_index:
                    end_page = sub['page_index']
                    end_y = max(0, sub['y'] - self.passage_margin)
                    if end_page == question_region['end_page']:
                        end_y = min(end_y, question_region['end_y'])
                    break

        start_page = passage_start['page_index']
        start_y = max(0, passage_start['block']['y'] - self.passage_margin)
        if start_page == question_region['start_page']:
            start_y = max(start_y, question_region['start_y'])

        if start_y >= page_heights[start_page]:
            return None
        if end_y > page_heights[end_page]:
            end_y = page_heights[end_page]
        if start_page == end_page and end_y <= start_y:
            return None

        return {
            'type': passage_type,
            'start_page': start_page,
            'start_y': start_y,
            'end_page': end_page,
            'end_y': end_y,
            'spans_multiple_pages': start_page != end_page
        }

    def normalize_question_text(self, text: str, question_number: int) -> str:
        lines = text.splitlines()
        for idx, line in enumerate(lines):
            if not line.strip():
                continue
            match = re.match(r'^\s*(\d+)\s*[\.:,\)\]]\s*(.*)$', line)
            if match:
                tail = match.group(2).strip()
                lines[idx] = f"{question_number}. {tail}".rstrip()
            break
        return "\n".join(lines)

    def normalize_subquestion_text(self, text: str, label: str) -> str:
        lines = text.splitlines()
        for idx, line in enumerate(lines):
            if not line.strip():
                continue
            if re.match(r'^\s*\(?[A-Za-z0-9ivxlcdmIVXLCDM]+\)?[\.\)]', line):
                cleaned = re.sub(r'^\s*\(?[A-Za-z0-9ivxlcdmIVXLCDM]+\)?[\.\)]\s*', '', line)
                lines[idx] = f"({label}) {cleaned}".rstrip()
            break
        return "\n".join(lines)

    def clean_extracted_text(self, text: str) -> str:
        lines = text.splitlines()
        cleaned = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                cleaned.append("")
                continue
            if self.should_drop_output_line(stripped):
                continue
            cleaned.append(line)

        normalized = []
        blank = False
        for line in cleaned:
            if not line.strip():
                if not blank:
                    normalized.append("")
                blank = True
                continue
            blank = False
            normalized.append(line)

        while normalized and not normalized[0].strip():
            normalized.pop(0)
        while normalized and not normalized[-1].strip():
            normalized.pop()

        return "\n".join(normalized)

    def extract_region_snippet(self, image_paths: List[str], region: Dict, output_name: str,
                              suffix: str) -> str:
        start, end = region['start_page'], region['end_page']
        sy, ey = region['start_y'], region['end_y']
        snippet_imgs = []

        for i in range(start, end + 1):
            img = cv2.imread(image_paths[i])
            if img is None:
                continue

            sy_i, ey_i = int(sy), int(ey)

            if i == start and i == end:
                snippet = img[sy_i:ey_i, :]
            elif i == start:
                snippet = img[sy_i:, :]
            elif i == end:
                snippet = img[:ey_i, :]
            else:
                snippet = img

            if snippet.shape[0] > 0 and snippet.shape[1] > 0:
                snippet_imgs.append(snippet)

        if not snippet_imgs:
            return ""

        if len(snippet_imgs) == 1:
            final_img = snippet_imgs[0]
        else:
            max_w = max(s.shape[1] for s in snippet_imgs)
            resized = []
            for s in snippet_imgs:
                if s.shape[1] != max_w:
                    resized.append(cv2.resize(s, (max_w, s.shape[0])))
                else:
                    resized.append(s)

            separator = np.ones((self.page_separator_height, max_w, 3), dtype=np.uint8) * 255
            final_img = resized[0]
            for idx, part in enumerate(resized[1:], start=1):
                if self.page_overlap > 0:
                    overlap_src = resized[idx - 1]
                    overlap_h = min(self.page_overlap, overlap_src.shape[0])
                    overlap = overlap_src[-overlap_h:, :]
                    final_img = np.vstack((final_img, separator, overlap, part))
                else:
                    final_img = np.vstack((final_img, separator, part))

        out_path = self.images_folder / f"{output_name}_{suffix}.png"
        cv2.imwrite(str(out_path), final_img)
        return str(out_path)

    def extract_question_snippet(self, image_paths: List[str], region: Dict, output_name: str) -> str:
        qnum = region['question_number']
        return self.extract_region_snippet(image_paths, region, output_name, f"Q{qnum}")

    def extract_region_text(self, image_paths: List[str], region: Dict) -> str:
        qtext = []
        for i in range(region['start_page'], region['end_page'] + 1):
            img = cv2.imread(image_paths[i])
            if img is None:
                continue

            sy, ey = int(region['start_y']), int(region['end_y'])

            if i == region['start_page'] == region['end_page']:
                roi = img[sy:ey, :]
            elif i == region['start_page']:
                roi = img[sy:, :]
            elif i == region['end_page']:
                roi = img[:ey, :]
            else:
                roi = img
            if roi.shape[0] > 0:
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                text = pytesseract.image_to_string(gray, config=self.ocr_config)
                if text.strip():
                    cleaned = self.clean_extracted_text(text)
                    if cleaned:
                        qtext.append(cleaned)
        return "\n\n[PAGE BREAK]\n\n".join(qtext)

    def extract_question_text(self, image_paths: List[str], region: Dict) -> str:
        return self.extract_region_text(image_paths, region)

    def process_document(self, file_path: str) -> Dict:
        self._text_blocks_cache = {}
        file_path = Path(file_path)
        if file_path.suffix.lower() == '.pdf':
            image_paths = self.convert_pdf_to_images(str(file_path))
        else:
            image_paths = [str(file_path)]
            self._report_progress("convert", 1, 1)

        if not image_paths:
            return {"success": False, "message": "Could not convert PDF to images."}

        page_heights = self._get_page_heights(image_paths)
        question_starts = self.find_all_question_starts(image_paths)
        if not question_starts:
            return {"success": False, "message": "No questions found"}

        question_regions = self.calculate_question_boundaries(question_starts, image_paths, page_heights)
        results = {
            "success": True,
            "total_questions": len(question_regions),
            "questions": []
        }

        output_name = file_path.stem
        self._report_progress("questions", 0, len(question_regions))
        for idx, region in enumerate(question_regions):
            qnum = region['question_number']
            snippet_path = self.extract_question_snippet(image_paths, region, output_name)
            qtext = self.extract_question_text(image_paths, region)
            qtext = self.normalize_question_text(qtext, qnum)
            text_file = self.text_folder / f"{output_name}_Q{qnum}.txt"
            with open(text_file, 'w', encoding='utf-8') as f:
                f.write(f"Question {qnum}\n")
                f.write("=" * 50 + "\n\n")
                f.write(qtext)

            region_blocks = self.collect_region_blocks(image_paths, region)
            subquestion_starts = self.find_subquestion_starts(region_blocks)
            subquestion_regions = self.calculate_subquestion_boundaries(
                subquestion_starts, region, page_heights
            )
            subquestion_regions = self.normalize_subquestion_regions(subquestion_regions)
            passage_info = self.detect_passage_block(region, region_blocks, subquestion_starts, page_heights)

            subquestions = []
            used_labels = {}
            for sub_region in subquestion_regions:
                base_label = sub_region['safe_label']
                count = used_labels.get(base_label, 0) + 1
                used_labels[base_label] = count
                suffix_label = base_label if count == 1 else f"{base_label}_{count}"
                suffix = f"Q{qnum}_{suffix_label}"
                sub_snippet_path = self.extract_region_snippet(image_paths, sub_region, output_name, suffix)
                sub_text = self.extract_region_text(image_paths, sub_region)
                sub_text = self.normalize_subquestion_text(sub_text, sub_region['label'])
                sub_text_file = self.text_folder / f"{output_name}_{suffix}.txt"
                with open(sub_text_file, 'w', encoding='utf-8') as f:
                    f.write(f"Question {qnum} ({sub_region['label']})\n")
                    f.write("=" * 50 + "\n\n")
                    f.write(sub_text)

                subquestions.append({
                    "label": sub_region['label'],
                    "image_path": sub_snippet_path,
                    "text_path": str(sub_text_file),
                    "text_content": sub_text,
                    "spans_multiple_pages": sub_region['spans_multiple_pages']
                })

            passage_data = None
            if passage_info:
                passage_suffix = f"Q{qnum}_{passage_info['type']}"
                passage_snippet_path = self.extract_region_snippet(
                    image_paths, passage_info, output_name, passage_suffix
                )
                passage_text = self.extract_region_text(image_paths, passage_info)
                passage_text_file = self.text_folder / f"{output_name}_{passage_suffix}.txt"
                with open(passage_text_file, 'w', encoding='utf-8') as f:
                    f.write(f"Question {qnum} ({passage_info['type']})\n")
                    f.write("=" * 50 + "\n\n")
                    f.write(passage_text)

                passage_data = {
                    "type": passage_info['type'],
                    "image_path": passage_snippet_path,
                    "text_path": str(passage_text_file),
                    "text_content": passage_text,
                    "spans_multiple_pages": passage_info['spans_multiple_pages']
                }

            results["questions"].append({
                "question_number": qnum,
                "image_path": snippet_path,
                "text_path": str(text_file),
                "text_content": qtext,
                "spans_multiple_pages": region['spans_multiple_pages'],
                "subquestions": subquestions,
                "passage": passage_data
            })
            self._report_progress("questions", idx + 1, len(question_regions))

        with open(self.output_folder / f"{output_name}_summary.json", 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)

        self._report_progress("done", len(question_regions), len(question_regions))
        return results

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        extractor = ImprovedQuestionExtractor(output_folder="question_snippets")
        file_path = sys.argv[1]
        result = extractor.process_document(file_path)
        if result.get('success'):
            print(f"Extracted {result.get('total_questions', 0)} questions")
            for q in result.get('questions', []):
                print(
                    f" - Q{q['question_number']}: Image {Path(q['image_path']).name}, "
                    f"Text {Path(q['text_path']).name}"
                )
        else:
            print(f"Error: {result.get('message', 'Unknown error')}")
    else:
        print("Usage: python main.py <path_to_pdf_or_image>")
