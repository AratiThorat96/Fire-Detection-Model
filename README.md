# Fire-Detection-Model
AI-powered fire detection web application using Flask, TensorFlow, and MobileNetV2 for image classification.

## Overview

This project is a Flask-based web application that detects the presence of fire in images using a Deep Learning model built with TensorFlow/Keras. The model is trained using MobileNetV2 and can classify uploaded images as either **fire** or **no_fire**.

The application provides an easy-to-use web interface where users can upload an image and instantly receive a prediction along with the confidence score and fire probability.

---

## Features

* Upload images through a web interface
* Fire and No-Fire image classification
* Confidence score display
* Fire probability calculation
* Uploaded image preview
* Deep Learning model based on MobileNetV2
* Flask-powered web application

---

## Project Structure

```text
Fire-Detection-System/
│
├── app.py
├── train_model.py
├── predict_fire.py
├── requirements.txt
├── fire_detection_model.h5
├── class_indices.json
│
├── dataset/
│   ├── fire/
│   └── no_fire/
│
├── static/
│
├── templates/
│   └── index.html
│
└── README.md
```

---

## Technologies Used

* Python
* Flask
* TensorFlow / Keras
* MobileNetV2
* Pillow (PIL)
* HTML/CSS

---

## Model Training

The model is trained using:

* MobileNetV2 as a pre-trained feature extractor
* Transfer Learning
* Binary Classification (Fire / No Fire)

Run the training script:

```bash
python train_model.py
```

After training, the following files are generated:

* `fire_detection_model.h5`
* `class_indices.json`

---

## Installation

### Clone Repository

```bash
git clone https://github.com/your-username/fire-detection-system.git
cd fire-detection-system
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the Flask server:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## How to Use

1. Open the application in your browser.
2. Upload an image.
3. Click the predict button.
4. View:

   * Prediction (Fire / No Fire)
   * Confidence Score
   * Fire Probability
   * Uploaded Image Preview

---

## Command Line Prediction

You can also predict a single image directly from the command line:

```bash
python predict_fire.py image.jpg
```

---

## Requirements

Install the required packages:

```bash
pip install -r requirements.txt
```

Required libraries:

* tensorflow
* flask
* pillow

---

## Future Improvements

* Real-time webcam fire detection
* Video stream fire monitoring
* SMS/Email alert system
* Cloud deployment
* Fire severity estimation

---

## Author

**Arati Sunil Thorat**



---

## License

This project is developed for educational and learning purposes.

