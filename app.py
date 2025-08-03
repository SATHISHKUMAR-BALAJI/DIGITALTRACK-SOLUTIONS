import os
import cv2
import uuid
from flask import Flask, request, render_template_string, send_from_directory
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import easyocr

# Initialize Flask app
app = Flask(__name__)

# --- Configuration ---
UPLOAD_FOLDER = 'uploads'
STATIC_FOLDER = 'static'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'mp4'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['STATIC_FOLDER'] = STATIC_FOLDER

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

# --- Model Loading ---

# IMPORTANT: Load a YOLOv8 model trained specifically on license plates.
# Replace 'path/to/your/license_plate_model.pt' with your actual model file.
# You can find pre-trained models on platforms like Roboflow or train your own.
try:
    # !!! YOU MUST CHANGE THIS PATH !!!
    model = YOLO("D:\\DIGITAL TRACK SOLUTIONS\\number plate\\license-plate-finetune-v1n.pt") 
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    print("Please make sure you have a valid YOLOv8 model file at the specified path.")
    model = None

# Initialize EasyOCR Reader
# This needs to run only once to load the model into memory
try:
    reader = easyocr.Reader(['en']) 
except Exception as e:
    print(f"Error loading EasyOCR reader: {e}")
    reader = None

# --- Helper Functions ---
def allowed_file(filename):
    """Checks if the file's extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_image(filepath):
    """
    Processes an image to detect license plates and recognize text.
    Returns the path to the annotated image and a list of recognized plate texts.
    """
    if not model or not reader:
        raise ValueError("YOLO model or EasyOCR reader is not loaded.")

    original_image = cv2.imread(filepath)
    if original_image is None:
        raise ValueError("Could not read the image file.")
        
    # Perform detection
    results = model(original_image)
    
    recognized_plates = []
    
    # Iterate over detected boxes
    for result in results:
        for box in result.boxes:
            # Get coordinates [x1, y1, x2, y2]
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy

            # Crop the detected license plate
            plate_crop = original_image[y1:y2, x1:x2]

            # Use EasyOCR to read text from the cropped image
            ocr_result = reader.readtext(plate_crop)
            
            plate_text = ""
            if ocr_result:
                # Concatenate text found in the crop
                plate_text = " ".join([res[1] for res in ocr_result]).strip()
            
            if plate_text:
                recognized_plates.append(plate_text)
                
            # Draw bounding box and the recognized text on the original image
            cv2.rectangle(original_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(original_image, plate_text, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Save the processed image
    filename = os.path.basename(filepath)
    processed_image_path = os.path.join(app.config['STATIC_FOLDER'], filename)
    cv2.imwrite(processed_image_path, original_image)
    
    return filename, recognized_plates


def process_video(filepath):
    """
    Processes a video to detect and track license plates, and recognize text.
    Returns the path to the processed video and a dictionary of tracked plates.
    """
    if not model or not reader:
        raise ValueError("YOLO model or EasyOCR reader is not loaded.")

    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        raise IOError("Cannot open video file")

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Define the codec and create VideoWriter object
    filename = os.path.basename(filepath)
    processed_video_path = os.path.join(app.config['STATIC_FOLDER'], filename)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(processed_video_path, fourcc, fps, (width, height))
    
    tracked_plates = {} # {tracker_id: text}

    # Use YOLOv8 tracking
    # The 'persist=True' argument tells the tracker that the current image or frame is the next in a sequence.
    results_generator = model.track(source=filepath, stream=True, persist=True)
    
    for frame_idx, result in enumerate(results_generator):
        annotated_frame = result.plot() # Get the frame with default bounding boxes
        
        # Check if there are any tracker IDs in the current result
        if result.boxes.id is not None:
            # Get the tracker IDs and corresponding bounding boxes
            tracker_ids = result.boxes.id.cpu().numpy().astype(int)
            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
            
            for box, track_id in zip(boxes, tracker_ids):
                # If this track_id is new, perform OCR
                if track_id not in tracked_plates:
                    x1, y1, x2, y2 = box
                    plate_crop = result.orig_img[y1:y2, x1:x2] # Crop from original image
                    
                    ocr_result = reader.readtext(plate_crop)
                    
                    plate_text = ""
                    if ocr_result:
                        plate_text = " ".join([res[1] for res in ocr_result]).strip()
                    
                    if plate_text:
                         tracked_plates[track_id] = plate_text
                
                # Add our custom text with the recognized plate to the annotated frame
                if track_id in tracked_plates:
                    text_to_display = f"ID: {track_id} - {tracked_plates[track_id]}"
                    x1, y1, _, _ = box
                    cv2.putText(annotated_frame, text_to_display, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        
        out.write(annotated_frame)
    
    cap.release()
    out.release()
    
    # Format tracked_plates for display
    display_plates = [f"ID {tid}: {text}" for tid, text in tracked_plates.items()]
    
    return filename, display_plates


# --- HTML Template ---
HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no">
    <title>Number Plate Recognition</title>
    <style>
        body { font-family: sans-serif; background-color: #f4f4f9; color: #333; margin: 0; padding: 20px; }
        .container { max-width: 900px; margin: auto; background: #fff; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); padding: 30px; }
        h1 { color: #444; border-bottom: 2px solid #5c67f2; padding-bottom: 10px; }
        form { margin-top: 20px; padding: 20px; background-color: #f9f9f9; border-radius: 5px; }
        input[type=file] { border: 1px solid #ddd; padding: 10px; border-radius: 4px; }
        input[type=submit] { padding: 12px 25px; border: none; background-color: #5c67f2; color: white; border-radius: 4px; cursor: pointer; font-size: 16px; }
        input[type=submit]:hover { background-color: #4a54e1; }
        .error { color: #d9534f; font-weight: bold; margin-top: 15px; }
        .result { margin-top: 40px; }
        .result h2 { color: #444; }
        .result-content { display: flex; flex-wrap: wrap; gap: 30px; }
        .media-container { flex: 2; min-width: 300px; }
        .plates-container { flex: 1; min-width: 200px; background-color: #f9f9f9; padding: 20px; border-radius: 5px; }
        img, video { max-width: 100%; height: auto; border-radius: 4px; border: 1px solid #ddd; }
        ul { list-style-type: none; padding: 0; }
        li { background-color: #e9ecef; margin-bottom: 8px; padding: 12px; border-radius: 4px; font-family: monospace; font-size: 1.1em; }
    </style>
</head>
<body>
    <div class="container">
        <h1>YOLOv8 Number Plate Recognition</h1>
        <p>Upload an image or video. The system will detect license plates and use OCR to read them.</p>
        <form method=post enctype=multipart/form-data>
            <input type=file name=file>
            <input type=submit value=Upload>
        </form>
        {% if error %}
            <p class="error"><strong>Error:</strong> {{ error }}</p>
        {% endif %}
        {% if filename %}
            <div class="result">
                <h2>Result</h2>
                <div class="result-content">
                    <div class="media-container">
                        <h3>Processed {{ 'Image' if file_type == 'image' else 'Video' }}</h3>
                        {% if file_type == 'image' %}
                            <img src="{{ url_for('static_file', filename=filename) }}" alt="Processed Image">
                        {% elif file_type == 'video' %}
                            <video controls>
                                <source src="{{ url_for('static_file', filename=filename) }}" type="video/mp4">
                                Your browser does not support the video tag.
                            </video>
                        {% endif %}
                    </div>
                    {% if plates %}
                    <div class="plates-container">
                        <h3>Recognized Plates</h3>
                        <ul>
                            {% for plate in plates %}
                                <li>{{ plate }}</li>
                            {% endfor %}
                        </ul>
                    </div>
                    {% endif %}
                </div>
            </div>
        {% endif %}
    </div>
</body>
</html>
"""

# --- Flask Routes ---
@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template_string(HTML_TEMPLATE, error='No file part')
        
        file = request.files['file']

        if file.filename == '':
            return render_template_string(HTML_TEMPLATE, error='No selected file')

        if file and allowed_file(file.filename):
            if not model or not reader:
                error_msg = ""
                if not model: error_msg += "YOLO model is not loaded. Check server logs for the correct path. "
                if not reader: error_msg += "EasyOCR reader is not loaded."
                return render_template_string(HTML_TEMPLATE, error=error_msg)
            
            ext = file.filename.rsplit('.', 1)[1].lower()
            unique_filename = f"{uuid.uuid4()}.{ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)

            try:
                processed_filename, plates = '', []
                file_type = ''
                if ext in ['png', 'jpg', 'jpeg']:
                    file_type = 'image'
                    processed_filename, plates = process_image(filepath)
                elif ext == 'mp4':
                    file_type = 'video'
                    processed_filename, plates = process_video(filepath)
                else:
                    return render_template_string(HTML_TEMPLATE, error='Unsupported file type')
                
                return render_template_string(HTML_TEMPLATE, filename=processed_filename, file_type=file_type, plates=plates)

            except Exception as e:
                return render_template_string(HTML_TEMPLATE, error=str(e))
                
        else:
            return render_template_string(HTML_TEMPLATE, error='File type not allowed')

    return render_template_string(HTML_TEMPLATE)

@app.route('/static/<path:filename>')
def static_file(filename):
    """Serves files from the static directory."""
    return send_from_directory(app.config['STATIC_FOLDER'], filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
