# Skin Type Recognition (Dry • Normal • Oily)

## Preface
- Recognizes skin types (dry, normal, oily) from facial images using transfer learning on a strong ImageNet backbone, making it practical for skincare recommendations and dermatology triage.
- Balances ease-of-use and performance: a single notebook covers data prep, augmentation, hyperparameter search, fine-tuning, evaluation, and export to mobile-friendly formats.
- Demonstrates an end-to-end ML pipeline with Keras Tuner for model head and learning rate search, selective layer unfreezing, and thorough metrics (confusion matrix, ROC, precision–recall).
- Targets lightweight deployment by converting the trained Keras model to TensorFlow Lite for on-device inference.

## Installation
- Python ≥ 3.10 recommended.
- Create a virtual environment, then install dependencies:

```bash
pip install tensorflow keras keras-tuner scikit-learn matplotlib seaborn pandas numpy h5py rich
```

- On Apple Silicon/macOS, you may prefer tensorflow-macos and tensorflow-metal.
- Clone/open this repository and use the notebook [skin_type_notebook.ipynb](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb).

## Dataset Preparation
- The notebook expects a base directory with images organized into three classes: dry, normal, oily.
- Directory layout is split into train, valid, test:
  - base_dir/train/{dry,normal,oily}
  - base_dir/valid/{dry,normal,oily}
  - base_dir/test/{dry,normal,oily}
- The notebook includes utilities to:
  - Aggregate images into an “all” folder by category.
  - Split into train/valid/test and move files accordingly.
- Key paths and dataset setup appear here: [skin_type_notebook.ipynb: base_dir and splits](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L644-L656) and [generator creation](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L1340-L1355).

## Model Used
- Backbone: ResNet50V2 with ImageNet weights and no top classifier (include_top=False), input shape 224×224×3.
- See imports and base model init: [imports](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L74-L87) and [base_model](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L1466-L1466).
- Data augmentation with ImageDataGenerator: rotations, shifts, shear, zoom, flips, and rescaling. [augmentation](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L1305-L1315).

## Transfer Learning
- The backbone starts as a frozen feature extractor; selective unfreezing is supported to fine-tune deeper layers:
  - Freeze all layers except the last N when `unfreeze` is provided. [train_model](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L4322-L4330).
- Training setup:
  - Batch size 32, image size 224×224, EPOCHS=50, Adam optimizer.
  - Steps per epoch derived from generator size. [training config](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L4351-L4353) and [invocation](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L5719-L5721).

## Transfer Learning Model Head and Fine-Tune Hyperparameters
- Keras Tuner RandomSearch explores the classification head and learning rate:
  - Head search: choose Flatten vs GlobalAveragePooling2D, optional Dropout (0.25), optional BatchNormalization.
  - Dense layers with hp.Int units:
    - First Dense: 32–1024 (step 32)
    - Second Dense: 32–512 (step 32)
  - Learning rate hp.Float: 1e-6–1e-2 (log scale), with ExponentialDecay scheduler.
- The build function and compile are here: [build_model](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L2700-L2747).
- Tuner setup: [RandomSearch](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L2800-L2804).
- Best hyperparameters discovered (example top results printed): [best_hps print](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L4271-L4275).
  - Best used to rebuild the model: [rebuild with best_hps](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L4251-L4256).
  - One top configuration:
    - global_average_pooling: True
    - dropout: True
    - units ≈ 992 (first Dense)
    - batch_normalization: False
    - learning_rate ≈ 2.49e-05 (with exponential decay)

## Results and Evaluation
- Final test labels mapping: {0: dry, 1: normal, 2: oily}. [labels](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L5945-L5965)
- Classification report on test set (127 images):
  - Accuracy: 0.90
  - Macro avg: precision 0.89 • recall 0.89 • f1 0.89
  - Per-class:
    - dry: precision 0.85 • recall 0.88 • f1 0.86 (support 25)
    - normal: precision 0.90 • recall 0.90 • f1 0.90 (support 52)
    - oily: precision 0.92 • recall 0.90 • f1 0.91 (support 50)
  - See code: [classification_report](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L6110-L6137)
- Validation snapshot example: accuracy ≈ 0.9375, loss ≈ 0.40. [validation output](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L5926-L5929)
- Curves and plots (generated by the notebook and saved in images/):
  - Training vs validation accuracy and loss: [acc_loss.png](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/images/acc_loss.png)
  - Confusion matrix: [cm.png](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/images/cm.png)
  - ROC curve: [roc-curve.png](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/images/roc-curve.png)
  - Precision–Recall curve: [prec-recall.png](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/images/prec-recall.png)

## Usage
- Open the notebook: [skin_type_notebook.ipynb](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb).
- Set `base_dir` to your dataset location and run cells in order:
  - Data aggregation and splitting, augmentation, generator creation.
  - Run Keras Tuner search to pick a strong head and LR.
  - Train with selective unfreezing if needed.
  - Evaluate with the built-in metrics and plots.
  - Optionally export the model to TFLite for on-device use.
- TFLite export helper: [convert_keras_to_tflite](file:///Users/heykalsayid/Desktop/myown/image_recognition/skin-type/skin_type_notebook.ipynb#L475-L486).

## Notes
- Ensure your dataset contains enough images per class to sustain `steps_per_epoch * epochs`; adjust steps or use `.repeat()` if training warns about data running out.
- All configuration lives inside the notebook for transparency and quick experimentation.
