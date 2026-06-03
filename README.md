# Face Detection using MTCNN and YOLO

## Overview

This project implements face detection using two deep learning algorithms: MTCNN (Multi-Task Cascaded Convolutional Neural Network) and YOLOv8 (You Only Look Once). The system detects human faces in images, draws bounding boxes around detected faces, and counts the number of faces present.

## Features

* Detect single and multiple faces
* Draw bounding boxes around detected faces
* Count the number of detected faces
* Compare MTCNN and YOLOv8 performance
* Process images uploaded through Google Colab

## Technologies Used

* Python
* OpenCV
* MTCNN
* YOLOv8
* Matplotlib
* Google Colab

## Project Structure

* `mtcnn_face_detection.py` – Face detection using MTCNN
* `yolo_face_detection.py` – Face detection using YOLOv8
* `requirements.txt` – Required Python libraries
* `report/` – Project report and documentation

## Results

* MTCNN provides high face detection accuracy and performs well on small or rotated faces.
* YOLOv8 provides faster detection suitable for real-time applications.
* Both algorithms successfully detect multiple faces in group images.

## Author

Likhitha HN
Machine Learning for Speech, Audio, and Video Analysis
