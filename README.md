# CNN-Model-Volume-prediction
This project predicts the volume of liquid inside a bucket using 4 images captured from different angles.
A deep learning regression model is trained to learn the relationship between visual water level patterns and actual volume.

The system works reliably in the range 0.25 L to 16 L for a fixed bucket.

📌 Problem Statement

Measuring liquid volume manually can be slow and inaccurate.
This project automates volume estimation using computer vision and deep learning, without any physical sensors.

🧠 Key Idea

Instead of relying on a single image, the model uses 4 different viewpoints of the same bucket to improve accuracy.

Pipeline:

Capture 4 images from different angles

Extract features from each image using CNN

Average multi-angle features

Predict volume using regression

🚀 Features

✅ Multi-angle image processing (4 images per sample)

✅ CNN regression using ResNet18

✅ Accurate for low volumes (ml-level precision)

✅ Supports 0.25 L → 16 L range

✅ PyTorch training & inference

✅ Optional ONNX export for web / edge deployment

🏗 Model Architecture

Encoder: ResNet18 (pretrained, FC removed)

Feature Fusion: Mean pooling across 4 views

Regressor: Fully connected regression head

4 Images
   ↓
ResNet18 (shared weights)
   ↓
Feature Averaging
   ↓
Regression Head
   ↓
Predicted Volume (Liters)

📂 Project Structure
Volume-prediction-model/
│
├── dataset/                 # Organized volume folders (not included)
├── multi_angle_dataset.py   # Custom dataset loader
├── multi_angle_train.py     # Training script
├── multi_angle_predict.py   # Python inference
├── export_to_onnx.py        # ONNX export script
├── requirements.txt
├── README.md
└── .gitignore

🧪 Dataset Description

Container: Fixed plastic bucket

Angles: 4 different viewpoints per volume

Volume Sampling:

0 – 1 L → 250 ml steps

1 – 5 L → 500 ml steps

5 – 16 L → 1 L steps

Total Images: 92

Label Unit: Liters (float)

📌 Dataset is bucket-specific and not publicly shared.

⚙️ Installation

Create a virtual environment and install dependencies:

pip install -r requirements.txt

🏋️ Training the Model
python multi_angle_train.py


Trains for 40 epochs

Saves model as:

bucket_volume_model.pth

🔍 Python Inference

Predict volume using a folder containing 4 images:

python multi_angle_predict.py


Example output:

3007 ml (3.01 L)

🌐 ONNX Export (Optional)

For deployment on web / edge / real-time systems, export to ONNX:

python export_to_onnx.py


ONNX files are intentionally not stored in this repository.

❗ Important Notes

Model works for one fixed bucket only

Generalization to different containers requires retraining

ONNX export is reproducible and platform-dependent

Virtual environments and model binaries are excluded from GitHub

🔮 Future Improvements

🔹 Support for multiple bucket shapes

🔹 Automatic angle detection

🔹 Video-based volume estimation

🔹 Mobile deployment

🔹 Dataset expansion

👨‍💻 Author

Mohit Kishore
AI / ML Intern
Project built as a hands-on deep learning application using PyTorch.
