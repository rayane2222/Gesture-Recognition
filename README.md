# Gesture Recognition (STM/MPU)

## A quoi sert le projet

Ce projet implemente une pipeline complete de reconnaissance de gestes a partir d'une webcam.
Il permet de:

- collecter des images annotees par classe (`0` a `5`)
- entrainer un modele **PyTorch** (MobileNetV2)
- tester l'inference en temps reel sur PC (PyTorch ou ONNX Runtime)
- exporter le modele en **ONNX**
- generer un fichier de calibration (`calibration.npz`) pour des workflows d'optimisation/quantification

## Requirements

Environnement recommande:

- Python 3.10+
- Webcam
- (Optionnel) CUDA pour accelerer l'entrainement/inference

Dependances Python:

```bash
pip install torch torchvision opencv-python numpy onnx onnxruntime tqdm matplotlib scikit-learn
```

## Comment prendre en main le projet rapidement

1. Place-toi dans le dossier du projet:

```bash
cd Geste_detection/gesture_recognition
```

2. Collecte des donnees:

```bash
python collect_data/collect_dataset.py
```

Raccourcis utiles:

- `0` a `5`: changer la classe active
- `S`: sauvegarder une image
- `A`: activer/desactiver la capture automatique
- `+` / `-`: regler la vitesse de capture auto
- `Q`: quitter

3. Entrainement du modele:

```bash
python train/train.py
```

Sorties principales:

- `models/gesture_model.pth`
- `models/train_val_accuracy.png`
- `models/confusion_matrix.png`

4. Test temps reel (PyTorch):

```bash
python test_model_pc.py
```

5. Export ONNX:

```bash
python train/export_onnx.py
```

Sortie:

- `models/gesture_model.onnx`

6. Test temps reel (ONNX Runtime):

```bash
python test_onnx_pc.py
```

7. Generation du fichier de calibration (optionnel):

```bash
python make_calib.py
```

Sortie:

- `calibration.npz`

## Structure projet

- `collect_data/collect_dataset.py`: acquisition webcam et sauvegarde des images par classe
- `train/train.py`: entrainement du modele et sauvegarde des artefacts
- `train/export_onnx.py`: conversion du modele `.pth` vers `.onnx`
- `test_model_pc.py`: inference temps reel avec PyTorch
- `test_onnx_pc.py`: inference temps reel avec ONNX Runtime
- `make_calib.py`: creation du fichier `calibration.npz`
- `dataset/`: donnees d'entrainement organisees par classes
- `models/`: modeles et figures generees

## Ressources

- PyTorch: https://pytorch.org/
- TorchVision MobileNetV2: https://pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html
- ONNX: https://onnx.ai/
- ONNX Runtime: https://onnxruntime.ai/
- OpenCV: https://opencv.org/
