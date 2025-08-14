import random
import shutil
import os
import pandas as pd

def move_to_validation(train_dir, val_dir, val_ratio=0.2):
    """
    Move a percentage of images from the training directory to the validation directory.
    
    Parameters:
    - train_dir (str): Path to the training directory.
    - val_dir (str): Path to the validation directory.
    - val_ratio (float): Proportion of images to move to validation.
    """
    # Ensure the random seed for reproducibility
    random.seed(42)

    # Make sure the validation directory exists
    os.makedirs(val_dir, exist_ok=True)

    # Get list of all image files in the train directory
    all_images = [f for f in os.listdir(train_dir) if os.path.isfile(os.path.join(train_dir, f))]

    # Calculate number of images to move (20%)
    num_val_images = int(len(all_images) * val_ratio)

    # Randomly select images for validation
    val_images = random.sample(all_images, num_val_images)

    # Move selected images
    for img in val_images:
        src_path = os.path.join(train_dir, img)
        dst_path = os.path.join(val_dir, img)
        shutil.move(src_path, dst_path)

    print(f"Moved {len(val_images)} images to {val_dir}")


def create_val_cvs(labels_csv_path, train_dir, val_labels_csv_path):
    """
    Create a CSV file for validation images based on the original labels CSV.

    Parameters:
    - labels_csv_path (str): Path to the original labels CSV file that has to be trasfored in the train labels
    - train_dir (str): Directory containing the training images.
    - val_labels_csv_path (str): Path where the new validation CSV file will be saved.

    """

    # Load the labels CSV
    df = pd.read_csv(labels_csv_path)

    def make_image_filename(csv_name):
        return f"L{csv_name}.JPG"

    # Filter rows where the constructed image filename is still in the train folder
    df['id'] = df['id'].apply(make_image_filename)

    ## Get list of remaining training images
    train_images = set(os.listdir(train_dir))

    ## Filter the DataFrame for only those in the training set
    train_df = df[df['id'].isin(train_images)]
    val_df = df[~df['id'].isin(train_images)]

    ## Save to a new CSV
    train_df.to_csv(labels_csv_path, index=False)
    # Save the validation DataFrame to a new CSV file
    val_df.to_csv(val_labels_csv_path, index=False)
    #
    print(f"Saved train labels to {labels_csv_path}")
    print(f"Saved val labels to {val_labels_csv_path}")