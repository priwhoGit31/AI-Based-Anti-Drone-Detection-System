# AI-Based Drone Detection System

### Drone Detection and Identification Using YOLOv8 and OpenCV

## Project Overview

This project focuses on developing an AI-based drone detection system using computer vision and deep learning techniques. It uses the YOLOv8 object detection framework to identify drones in video input and visually represent the detected objects using bounding boxes.

The system allows users to select a video file from their local system through a file selection window. Once a video is selected, the application processes its frames and performs drone detection, displaying the detection results.

## Objectives

- Develop a computer vision-based approach for detecting drones in video footage.
- Implement YOLOv8 for object detection.
- Process video frames using OpenCV.
- Identify and localize detected drones using bounding boxes.
- Allow users to select different video files for analysis.

## Technologies Used

- **Python** – Core programming language.
- **YOLOv8** – Deep learning-based object detection.
- **OpenCV** – Video processing and frame handling.
- **Ultralytics** – YOLO model implementation.
- **PyTorch** – Deep learning framework supporting YOLOv8.

## System Workflow

1. Launch the Python application.
2. Select a video file using the file selection dialog.
3. The application loads and reads the selected video.
4. Video frames are processed using OpenCV.
5. YOLOv8 performs object detection on the frames.
6. Detected drones are highlighted using bounding
