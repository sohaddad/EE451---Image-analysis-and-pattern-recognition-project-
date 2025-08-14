import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_SIZE = (256, 256)

class SegmentationNeuralNetwork(nn.Module):
    def __init__(self):
        super(SegmentationNeuralNetwork, self).__init__()
        def conv_block(in_channels, out_channels, use_dropout=False):
          layers = [
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
                ]
          if use_dropout:
            layers.append(nn.Dropout(p=0.3))
          return nn.Sequential(*layers)

        self.enc_conv0 = conv_block(3, 32)
        self.enc_conv1 = conv_block(32, 64)
        self.enc_conv2 = conv_block(64, 128)
        self.enc_conv3 = conv_block(128, 256)
        self.middle = conv_block(256, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec_conv3 = conv_block(512, 256, use_dropout=True)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec_conv2 = conv_block(256, 128, use_dropout=True)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec_conv1 = conv_block(128, 64, use_dropout=True)
        self.up0 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec_conv0 = conv_block(64, 32)
        self.final_conv = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x0 = self.enc_conv0(x)
        x1 = self.enc_conv1(F.max_pool2d(x0, 2))
        x2 = self.enc_conv2(F.max_pool2d(x1, 2))
        x3 = self.enc_conv3(F.max_pool2d(x2, 2))
        xm = self.middle(F.max_pool2d(x3, 2))
        x = self.up3(xm)
        x = torch.cat([x, x3], dim=1)
        x = self.dec_conv3(x)
        x = self.up2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.dec_conv2(x)
        x = self.up1(x)
        x = torch.cat([x, x1], dim=1)
        x = self.dec_conv1(x)
        x = self.up0(x)
        x = torch.cat([x, x0], dim=1)
        x = self.dec_conv0(x)
        x = self.final_conv(x)
        return x

class ChocolateClassifierMaxed(nn.Module):
    def __init__(self, num_classes=13):
        super(ChocolateClassifierMaxed, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)

        self.fc1 = nn.Linear(256 * 5 * 5, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = F.relu(self.conv4(x))
        x = x.view(-1, 256 * 5 * 5)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return x
    
class ChocolateTestDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.JPG')])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # Lire et convertir l'image en RGB
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize avec OpenCV
        image = cv2.resize(image, TARGET_SIZE)

        # Convertir en tensor [C, H, W] et normaliser
        image = TF.to_tensor(image)  # (0–255 → 0–1)
        image = TF.normalize(image, mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0])

        return image, img_name


class ChocolateClassificationDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.jpg')])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (40, 40))
        
        image = torch.from_numpy(image).float() / 255.0
        image = image.permute(2, 0, 1)

        if self.transform:
            image = self.transform(image)

        return image, img_name



def extract_fixed_40x40_crops(image_np, binary_mask, box_size=40):
    """
    Extrait tous les crops de taille 40x40 centrés sur chaque chocolat détecté.

    Args:
        image_np (np.ndarray): Image RGB (H, W, 3) en [0, 1] ou [0, 255].
        binary_mask (torch.Tensor or np.ndarray): masque binaire (H, W), valeurs 0/1.

    Returns:
        List of crops (np.ndarray, shape=(40,40,3))
    """
    if isinstance(binary_mask, torch.Tensor):
        binary_mask = binary_mask.numpy()
    binary_mask_uint8 = (binary_mask * 255).astype(np.uint8)

    _, labels = cv2.connectedComponents(binary_mask_uint8, connectivity=4)
    h_img, w_img, _ = image_np.shape
    crops = []

    for i in range(1, labels.max() + 1):
        ys, xs = np.where(labels == i)
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()

        # Centre
        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2

        half = box_size // 2
        fx_min = max(center_x - half, 0)
        fx_max = min(center_x + half, w_img)
        fy_min = max(center_y - half, 0)
        fy_max = min(center_y + half, h_img)

        crop = image_np[fy_min:fy_max, fx_min:fx_max]

        # If the crop is smaller than box_size, we skip it
        if crop.shape[0] == box_size and crop.shape[1] == box_size:
            crops.append(crop)
        else:
            # Pad the crop with zeros to reach box_size
            padded_crop = np.zeros((box_size, box_size, crop.shape[2]), dtype=crop.dtype)
            padded_crop[:crop.shape[0], :crop.shape[1]] = crop
            crops.append(padded_crop)

    return crops



def separate_touching_objects(binary_mask):
    """Apply watershed algorithm to separate touching objects in a binary mask."""

    # Convert binary mask to uint8
    binary_mask = (binary_mask * 255).astype(np.uint8)

    ## Distance transform
    dist_transform = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
    dist_transform = cv2.normalize(dist_transform, None, 0, 1.0, cv2.NORM_MINMAX)

    # Thresholding to obtain sure centers
    _, sure_fg = cv2.threshold(dist_transform, 0.6, 1.0, cv2.THRESH_BINARY)
    sure_fg = np.uint8(sure_fg * 255)

    # Unknown region between background and objects
    sure_bg = cv2.dilate(binary_mask, np.ones((3, 3), np.uint8), iterations=1)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Marking
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    # Apply watershed
    color_image = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(color_image, markers)

    # Output mask: each component has a value > 1
    new_mask = np.zeros_like(binary_mask)
    new_mask[markers > 1] = 1

    return new_mask

def crop_image(image, img_name, model):
    all_crops = []

    input_tensor = image.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        prob_mask = torch.sigmoid(output).squeeze().cpu().numpy()
        binary_mask = (prob_mask > 0.5).astype(np.uint8)

    # Seperate the touching objects
    separated_mask = separate_touching_objects(binary_mask)

    final_mask = separated_mask

    # Original image in numpy
    image_np = image.permute(1, 2, 0).cpu().numpy()

    # Extract crops
    crops = extract_fixed_40x40_crops(image_np, final_mask)

    # Add to the final list
    all_crops.extend(crops)

    return all_crops


def predict_number_chocolates(model_class, df, transform_val, image_dir):
    all_preds = []
    image_names = []
    test_set_choco = ChocolateClassificationDataset(image_dir, transform=transform_val)
    for i, (image, image_name) in enumerate(test_set_choco):
        image = image.unsqueeze(0).to(device)  # Add batch dimension and move to device
        with torch.no_grad():
            outputs = model_class(image)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        image_names.extend(image_name)
    class_counts = [all_preds.count(i) for i in range(len(df.columns) - 1)]
    # Create a new row with the image name and class counts

    df.loc[len(df)] = [os.path.basename(str(image_dir)).lstrip("L")] + class_counts
    return df