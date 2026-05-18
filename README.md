# AI Expense Management System

An AI-powered Streamlit application for scanning receipts, extracting expense information, categorizing transactions, and visualizing expense statistics.

The main entry point of the application is:

```text
app.py
```

---

# Features

- Receipt image scanning
- OCR extraction using EasyOCR + VietOCR
- YOLO-based paper receipt detection
- Electronic receipt processing (MoMo / Techcombank)
- Expense category classification using DistilBERT
- Expense history tracking
- Interactive statistical dashboard with Plotly
- Streamlit web interface

---

# Project Structure

```text
D:\prj_xulianh
│
├── app.py
├── database.py
├── yolo_vietocr2.py
├── requirements.txt
├── expense_history.csv
├── label_encoder.pkl
│
├── final_bill_model/
├── my_train_yolo/
│   └── my_train2/
│       └── weights/
│           ├── best.pt
│           └── last.pt
│
├── imageprocessing/
│   └── image_process/
│       ├── preprocess_main.py
│       ├── main_billdientu.py
│       ├── ocr_runner.py
│       ├── utils.py
│       ├── classifier.py
│       ├── classify_models/
│       ├── saved_models/
│       ├── templates/
│       └── modules/
│
├── anh_demo/
├── output_images/
├── output_results_final/
├── dataset/
├── dataset_CS406/
├── dataset_yolo/
├── source_code_CS406/
└── train_yolo.ipynb
```

---

# Important Note About Large Model Folders

The following folders are not included in the GitHub repository because they exceed GitHub size limitations:

- `final_bill_model`
- `saved_models`

Please download them manually from the following Google Drive links:

## final_bill_model

```text
https://drive.google.com/drive/folders/1n9ZiFr6fZC9xqopCC787HuO8S6rwrMLz?usp=sharing
```

## saved_models

```text
https://drive.google.com/drive/folders/1XLvoFSObA2p98801TsUvbKDxHsA97lOT?usp=sharing
```

After downloading:

- Place `final_bill_model/` in the project root directory.
- Place `saved_models/` inside:

```text
imageprocessing/image_process/
```

---

# Installation

## 1. Clone the Repository

## 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

### Windows

```bash
.\venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

---

# First-Time Startup Notes

The first startup may take some time because:

- EasyOCR initializes OCR models
- VietOCR downloads/cache models
- TensorFlow loads classification models
- YOLO weights are initialized

Always run the application from the project root directory to ensure relative paths work correctly.

---

# Main Processing Pipeline

The application workflow:

1. Initialize Streamlit UI
2. Load YOLO receipt detection model
3. Load DistilBERT expense classification model
4. Load receipt-type classification model
5. Read input receipt images
6. Classify receipt type:
   - paper
   - momo
   - techcombank
7. Process receipts using the appropriate pipeline
8. Save results into `expense_history.csv`
9. Visualize expense statistics with Plotly

---

# Main Components

| File / Folder | Description |
|---|---|
| `app.py` | Main Streamlit application entry point |
| `database.py` | Expense history management using CSV |
| `yolo_vietocr2.py` | Paper receipt OCR pipeline |
| `requirements.txt` | Python dependencies |
| `expense_history.csv` | Expense history storage |
| `label_encoder.pkl` | Expense category label mapping |
| `final_bill_model/` | Fine-tuned DistilBERT model |
| `my_train_yolo/.../best.pt` | YOLO receipt detection weights |
| `anh_demo/` | Demo receipt images |
| `output_images/` | Intermediate/debug images |

---

# imageprocessing/image_process

| File / Folder | Description |
|---|---|
| `preprocess_main.py` | Receipt-type preprocessing pipeline |
| `main_billdientu.py` | Electronic receipt processing |
| `ocr_runner.py` | OCR + information extraction |
| `utils.py` | OCR utilities and image enhancement |
| `classifier.py` | Expense category classifier wrapper |
| `modules/momo_handler.py` | MoMo-specific cropping pipeline |
| `modules/techcombank_handler.py` | Techcombank-specific pipeline |
| `templates/` | OCR templates |
| `saved_models/` | TensorFlow/Keras receipt classifiers |
| `classify_models/` | Joblib classification models |

---

# Required Models and Resources

The following files are required:

```text
my_train_yolo/my_train2/weights/best.pt
final_bill_model/config.json
final_bill_model/model.safetensors
final_bill_model/tokenizer.json
final_bill_model/tokenizer_config.json
final_bill_model/special_tokens_map.json
final_bill_model/vocab.txt
label_encoder.pkl
imageprocessing/image_process/saved_models/DenseNet121_best.keras
imageprocessing/image_process/classify_models/bill_classifier_final.joblib
imageprocessing/image_process/templates/momo/momo_upper.png
imageprocessing/image_process/templates/momo/momo_lower.png
```

---

# Supported Input Formats

The application supports:

- `.jpg`
- `.jpeg`
- `.png`
- `.JPG`
- `.PNG`

You may use:

- `anh_demo/`
- or your own custom folder

---

# Common Issues

## YOLO Weight Not Found

Ensure:

```text
my_train_yolo/my_train2/weights/best.pt
```

exists.

---

## Module Import Errors

Always run:

```bash
streamlit run app.py
```

from the project root directory.

---

## TensorFlow/Keras Model Loading Errors

Check:

```text
imageprocessing/image_process/saved_models/DenseNet121_best.keras
```

and verify TensorFlow compatibility.

---

## OCR Initialization Is Slow

The first startup may take longer because EasyOCR/VietOCR needs to initialize and cache models.

---

## No Expense Statistics Displayed

You must:

1. Open the receipt scanning tab
2. Select an image folder
3. Click the processing button

This generates or updates:

```text
expense_history.csv
```

---

# Technologies Used

- Streamlit
- YOLO
- VietOCR
- EasyOCR
- DistilBERT
- TensorFlow / Keras
- OpenCV
- Plotly
- Pandas

---

# Demo Images

You can test the application quickly using:

```text
anh_demo/
```

---

# Notes

- `dataset/`, `dataset_yolo/`, and training notebooks are not required for inference.
- `output_results_final/` may be generated during debugging or CLI execution.
- The project focuses on Vietnamese receipt understanding and expense analysis.