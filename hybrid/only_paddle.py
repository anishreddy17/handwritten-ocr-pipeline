import cv2
import numpy as np
from pathlib import Path
from paddleocr import PaddleOCR
import matplotlib.pyplot as plt

class PaddleWordDetection:
    """
    Step 1: Use PaddleOCR to get word-level bounding boxes
    """
    def __init__(self):
        print("="*70)
        print("STEP 1: PaddleOCR Word-Level Detection")
        print("="*70)
        
        print("\nInitializing PaddleOCR...")
        self.paddle_ocr = PaddleOCR(
            lang='en',
            use_textline_orientation=True
        )
        print("[OK] PaddleOCR loaded")
    
    def order_points(self, pts):
        """Order points: top-left, top-right, bottom-right, bottom-left"""
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect
    
    def crop_word_from_box(self, img, box, padding=5):
        """
        Crop word region from image
        
        Args:
            img: Input image (numpy array)
            box: Bounding box (4 corner points)
            padding: Extra padding in pixels
            
        Returns:
            Cropped word image or None if crop fails
        """
        try:
            box_array = np.array(box, dtype=np.float32)
            rect = self.order_points(box_array)
            
            # Get bounding rectangle with padding
            x_min = int(max(0, rect[:, 0].min() - padding))
            y_min = int(max(0, rect[:, 1].min() - padding))
            x_max = int(min(img.shape[1], rect[:, 0].max() + padding))
            y_max = int(min(img.shape[0], rect[:, 1].max() + padding))
            
            # Crop
            cropped = img[y_min:y_max, x_min:x_max]
            
            if cropped.size == 0:
                return None
            
            return cropped
            
        except Exception as e:
            print(f"    [WARNING] Crop error: {e}")
            return None
    
    def detect_words(self, image_path, save_crops=False, output_dir=None):
        """
        Detect word-level bounding boxes using PaddleOCR
        
        Args:
            image_path: Path to input image
            save_crops: Whether to save individual word crops
            output_dir: Directory to save crops
            
        Returns:
            Dictionary containing:
                - word_boxes: List of bounding boxes
                - word_texts: List of PaddleOCR's recognized text (for reference)
                - word_crops: List of cropped word images
        """
        print(f"\n{'='*70}")
        print(f"Processing: {image_path}")
        print(f"{'='*70}")
        
        # Read image
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        h, w = img.shape[:2]
        print(f"Image size: {w}x{h}")
        
        # Create output directory if needed
        if save_crops and output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"Saving crops to: {output_dir}")
        
        # ==========================================
        # DETECT WORDS WITH PADDLEOCR
        # ==========================================
        print(f"\nDetecting words with PaddleOCR...")
        
        # Use return_word_box=True to get word-level boxes
        result = self.paddle_ocr.ocr(str(image_path), return_word_box=True)
        
        if not result or len(result) == 0:
            print("[WARNING] No text detected")
            return {
                'word_boxes': [],
                'word_texts': [],
                'word_crops': [],
                'image': img
            }
        
        # Extract word boxes and texts
        data = result[0]
        
        # PaddleOCR returns:
        # - text_word: List of lists (lines, then words per line) with recognized text
        # - text_word_region: List of lists (lines, then boxes per line)
        
        paddle_text_words = data['text_word']      # What PaddleOCR recognized
        word_boxes = data['text_word_region']      # Bounding boxes for each word
        
        # Flatten into single list of words
        all_word_boxes = []
        all_paddle_texts = []
        
        for line_words, line_boxes in zip(paddle_text_words, word_boxes):
            for word_text, box in zip(line_words, line_boxes):
                if word_text.strip():  # Skip empty
                    all_word_boxes.append(box)
                    all_paddle_texts.append(word_text)
        
        print(f"[OK] Detected {len(all_word_boxes)} words")
        
        if len(all_word_boxes) == 0:
            print("[WARNING] No words detected")
            return {
                'word_boxes': [],
                'word_texts': [],
                'word_crops': [],
                'image': img
            }
        
        # ==========================================
        # CROP EACH WORD
        # ==========================================
        print(f"\nCropping {len(all_word_boxes)} word regions...")
        
        all_word_crops = []
        valid_boxes = []
        valid_texts = []
        
        for word_idx, (box, paddle_text) in enumerate(zip(all_word_boxes, all_paddle_texts)):
            # Crop word from image
            word_crop = self.crop_word_from_box(img, box, padding=5)
            
            if word_crop is None:
                print(f"  Word {word_idx:3d}: [SKIPPED - empty crop]")
                continue
            
            # Save crop if requested
            if save_crops and output_dir:
                crop_filename = output_dir / f"word_{word_idx:03d}_paddle-{paddle_text}.png"
                cv2.imwrite(str(crop_filename), word_crop)
            
            # Calculate position for later sorting
            box_array = np.array(box, dtype=np.float32)
            y_center = np.mean(box_array[:, 1])
            x_left = np.min(box_array[:, 0])
            
            all_word_crops.append({
                'crop': word_crop,
                'box': box,
                'paddle_text': paddle_text,
                'word_idx': word_idx,
                'y': y_center,
                'x': x_left
            })
            
            valid_boxes.append(box)
            valid_texts.append(paddle_text)
            
            # Show what we got
            crop_h, crop_w = word_crop.shape[:2]
            print(f"  Word {word_idx:3d}: '{paddle_text:20s}' | Size: {crop_w:3d}x{crop_h:2d}px")
        
        print(f"\n[OK] Successfully cropped {len(all_word_crops)} words")
        
        # ==========================================
        # RETURN RESULTS
        # ==========================================
        return {
            'word_boxes': valid_boxes,
            'word_texts': valid_texts,
            'word_crops': all_word_crops,
            'image': img,
            'total_detected': len(all_word_boxes),
            'successful_crops': len(all_word_crops)
        }
    
    def visualize_word_boxes(self, results):
        """
        Visualize detected word boxes on image
        
        Args:
            results: Dictionary returned from detect_words()
        """
        img = results['image'].copy()
        word_crops = results['word_crops']
        
        if len(word_crops) == 0:
            print("[WARNING] No words to visualize")
            return
        
        # Draw boxes
        for word_info in word_crops:
            box = np.array(word_info['box'], dtype=np.int32)
            paddle_text = word_info['paddle_text']
            
            # Draw box
            cv2.polylines(img, [box], True, (0, 255, 0), 2)
            
            # Put text
            x, y = int(box[0][0]), int(box[0][1])
            cv2.putText(
                img,
                paddle_text[:15],  # Truncate long words
                (x, max(y - 10, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1
            )
        
        # Display
        plt.figure(figsize=(15, 10))
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.title(f'PaddleOCR Word Detection ({len(word_crops)} words)')
        plt.tight_layout()
        plt.show()
    
    def save_word_info(self, results, output_path):
        """
        Save detailed word information to text file
        
        Args:
            results: Dictionary returned from detect_words()
            output_path: Path to save text file
        """
        word_crops = results['word_crops']
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("PADDLEOCR WORD DETECTION RESULTS\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Total words detected: {results['total_detected']}\n")
            f.write(f"Successfully cropped: {results['successful_crops']}\n\n")
            
            f.write("="*70 + "\n")
            f.write("WORD DETAILS\n")
            f.write("="*70 + "\n\n")
            
            # Sort by position (top to bottom, left to right)
            sorted_words = sorted(word_crops, key=lambda x: (x['y'], x['x']))
            
            for word_info in sorted_words:
                crop_h, crop_w = word_info['crop'].shape[:2]
                f.write(f"Word {word_info['word_idx']:3d}:\n")
                f.write(f"  Text (PaddleOCR): '{word_info['paddle_text']}'\n")
                f.write(f"  Position: x={word_info['x']:.0f}, y={word_info['y']:.0f}\n")
                f.write(f"  Crop size: {crop_w}x{crop_h}px\n")
                f.write(f"  Box: {word_info['box']}\n")
                f.write("\n")
        
        print(f"[OK] Word info saved to: {output_path}")


def main():
    """
    Test PaddleOCR word detection
    """
    print("="*70)
    print("TESTING: PaddleOCR Word-Level Detection")
    print("="*70)
    
    # ==========================================
    # CONFIGURATION
    # ==========================================
    image_path = r'C:\Users\anish\OneDrive\Desktop\ocr\trocr\test_images\cursive\img3.jpeg'
    output_dir = 'paddle_word_crops'
    
    # ==========================================
    # INITIALIZE DETECTOR
    # ==========================================
    detector = PaddleWordDetection()
    
    # ==========================================
    # DETECT WORDS
    # ==========================================
    results = detector.detect_words(
        image_path,
        save_crops=True,
        output_dir=output_dir
    )
    
    # ==========================================
    # SAVE RESULTS
    # ==========================================
    detector.save_word_info(results, 'paddle_word_detection.txt')
    
    # ==========================================
    # VISUALIZE
    # ==========================================
    detector.visualize_word_boxes(results)
    
    # ==========================================
    # PRINT SUMMARY
    # ==========================================
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"Total words detected: {results['total_detected']}")
    print(f"Successfully cropped: {results['successful_crops']}")
    print(f"Crops saved to: {output_dir}")
    print(f"Word info saved to: paddle_word_detection.txt")


if __name__ == "__main__":
    main()