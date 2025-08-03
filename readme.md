# YOLOv8 License Plate Recognition Web App

This is a Flask web application that uses YOLOv8 for license plate detection and EasyOCR for optical character recognition (OCR) to read the license plate numbers from images and videos.

## Features

-   **Image and Video Support**: Upload PNG, JPG, JPEG, and MP4 files.
-   **License Plate Detection**: Uses a fine-tuned YOLOv8 model to detect license plates in the uploaded media.
-   **License Plate Recognition**: Employs EasyOCR to extract the text from the detected license plates.
-   **Video Tracking**: For video files, the application tracks detected license plates across frames to maintain a consistent ID for each plate.
-   **Web Interface**: A simple and clean web interface to upload files and view the results.
-   **Processed Output**: Displays the original image or video with bounding boxes and recognized text overlaid.

## Prerequisites

-   Python 3.8 or higher
-   A pre-trained YOLOv8 model for license plate detection. This is crucial for the application to work. You can train your own model or find one on platforms like Roboflow.

## Setup and Installation

1.  **Clone the repository or download the source code.**

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required Python libraries:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download a pre-trained YOLOv8 license plate detection model.**
    -   You must obtain a `.pt` model file trained specifically on license plates.
    -   Place the model file in the project's root directory or another location of your choice.

5.  **Update the model path in `app.py`:**
    -   Open the `app.py` file and find the following line:
        ```python
        model = YOLO("D:\\DIGITAL TRACK SOLUTIONS\\number plate\\license-plate-finetune-v1n.pt") 
        ```
    -   **Crucially, you must change this path** to the location of your downloaded `.pt` model file. For example:
        ```python
        model = YOLO("path/to/your/license_plate_model.pt")
        ```

## How to Run the Application

1.  **Make sure you have completed all the setup steps above.**

2.  **Run the Flask application from your terminal:**
    ```bash
    python app.py
    ```

3.  **Open your web browser** and navigate to the following address:
    ```
    http://127.0.0.1:5000
    ```
    Or, if accessing from another device on the same network, use the host's local IP address (e.g., `http://192.168.1.10:5000`).

4.  **Upload an image or video file** using the form on the web page.

5.  **View the results.** The application will process the file and display the output with the detected license plates and recognized text.



## Project Structure
.
├── app.py # The main Flask application file
├── requirements.txt # List of Python dependencies
├── uploads/ # Directory where uploaded files are stored (created automatically)
└── static/ # Directory where processed files are stored (created automatically)


## Notes

-   The first time you run the application, EasyOCR may take some time to download the necessary language models.
-   The performance of the license plate recognition depends heavily on the quality of the YOLOv8 model and the clarity of the input image or video.
-   This application runs in debug mode by default. For a production environment, you should disable debug mode and use a production-ready web server like Gunicorn or Waitress.