#**Moodle group ID:** *44*  
#**Kaggle challenge:** *Deep learning*
#**Kaggle team name (exact):** "*Group_44*"  
#
#**Author 1 (sciper):** Arnault Stähli (313240)  
#**Author 2 (sciper):** Liandro Da Silva Monteiro (352262)   
#**Author 3 (sciper):** Souheil Haddad (345367)  

#To run this code, you need to put the test set images in the folder `./data/test'
#The train models are in the folder `./checkpoints'


import os
import torch
import numpy as np
import cv2
from torchvision import transforms
import pandas as pd

from src.helper_test import SegmentationNeuralNetwork, predict_number_chocolates, ChocolateClassifierMaxed, ChocolateTestDataset, crop_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
path_to_data = './data/test'
checkpoint_path = './checkpoints/best_segmentation_model_2.0.pth'
checkpoint_path_class = './checkpoints/best_classifier_model_2.0.pth'

model = SegmentationNeuralNetwork().to(device)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.eval()
print("Segmentation model loaded.")

test_set = ChocolateTestDataset(path_to_data)

all_crops = []
all_filenames = []

for i, (image, img_name) in enumerate(test_set):
    all_crops = crop_image(image, img_name, model)
    # Create a directory per image to save the crops
    image_dir = os.path.join(path_to_data, img_name.split('.')[0])
    os.makedirs(image_dir, exist_ok=True)
    # Save each crop in the directory
    for j, crop in enumerate(all_crops):
        crop_path = os.path.join(image_dir, f"crop_{j}.jpg")
        crop_bgr = cv2.cvtColor((crop * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(crop_path, crop_bgr)  # Multiply by 255 to convert to uint8 format

model_class = ChocolateClassifierMaxed().to(device)
model_class.load_state_dict(torch.load(checkpoint_path_class, map_location=device))
model_class.eval()
print("Classifier model loaded.")

image_dir
transform_val = transforms.Compose([
    transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet means
                         std=[0.229, 0.224, 0.225])
])

class_names = ['Jelly White', 'Jelly Milk', 'Jelly Black', 'Amandina', 'Crème brulée',
               'Triangolo', 'Tentation noir', 'Comtesse', 'Noblesse', 'Noir authentique',
               'Passion au lait', 'Arabia', 'Stracciatella']

df = pd.DataFrame(columns=['id'] + class_names)

#Iterate over all the directories in ./data/test_tes
for root, dirs, files in os.walk(path_to_data):
    for dir_name in dirs:
        dir_path = os.path.join(root, dir_name)
        df = predict_number_chocolates(model_class, df, transform_val, dir_path)

df.to_csv('./data/test_final.csv', index=False)