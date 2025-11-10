#!/usr/bin/env python

"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code

Author(s):
Shilpa Thakur (sthakur@wpi.edu)
Dept. of Robotics Engineering
Worcester Polytechnic Institute (WPI)

Instructor(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""

import cv2
import os
import sys
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import numpy as np
import time
from torchvision.transforms import ToTensor
import argparse
from Network.Network import HomographyModel
import shutil
import string
import math as m
from sklearn.metrics import confusion_matrix
from tqdm import tqdm
import torch

# Don't generate pyc codes
sys.dont_write_bytecode = True


# Input and output files path setup.
input_train_image_path = './Data/Train/'
input_val_image_path = './Data/Val/'
input_test_image_path = './Data/Test/Phase2/'
stitching_image_path = '.Data/P1Ph1TestSet/TestSet3/'
supervised_model_checkpoint_path = './Code/Checkpoints/SupervisedHomography_240model.ckpt'
unsupervised_model_checkpoint_path = './Code/Checkpoints/UnSupervisedHomography_9model.ckpt'
outputs_path = './Code/Outputs/'


if torch.cuda.is_available():
    print("Cuda (GPU support) is available and enabled!")
    torch.cuda.empty_cache() # Frees up unused GPU memory before training or validation.
    device = torch.device("cuda")
else:
    print("Cuda (GPU support) is not available :(")
    device = torch.device("cpu")


def get_images(source_path):
    """
    Read all the images in the source folder in alphanumerical order.
    """
    print("\nReading images at ", source_path)

    # Create a list of all the image files in the given source path.
    file_list = [file for file in os.listdir(source_path) if os.path.isfile(os.path.join(source_path, file))]
    
    # Sort the list of files alphanumerically.
    file_list = sorted(file_list, key=lambda x: int(x.split('.')[0]))
    
    # Reading all the images in the source folder and saving a list of their RGB matrix.
    image_list = []
    for file in file_list:
        image = cv2.imread(source_path + file, cv2.IMREAD_GRAYSCALE)
        if image is not None:
            # Read the image in BGR format by default and convert it to RGB format.
            # image_RGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # For RGB images.
            # image_RGB = np.float32(image_RGB / 255) # Normalize the pixel values.
            # image_list.append(image_RGB) # For RGB images.
            
            # Drirectly appending the grayscale image to the list.
            image = np.float32(image / 255) # Normalize the pixel values.
            image_list.append(image)

        else:
            print("Couldn't load the image at: ", file)
    
    return image_list


def preprocess_image(input_images, image_width, image_height, enable_random_flip = False):
    """
    Preprocess the input images
    """
    if image_width is None and image_height is None:
        image_width = 640
        image_height = 480
    elif image_width is None:
        image_width = image_height
    elif image_height is None:
        image_height = image_width

    for i in range(len(input_images)):
        # Resize the image.
        input_images[i] = cv2.resize(input_images[i], (image_width, image_height), interpolation= cv2.INTER_CUBIC)
        # Randomly flip the image vertically and horizontally if enabled.
        if enable_random_flip == True:
            if random.choice([True, False]):
                input_images[i] = cv2.flip(input_images[i], 1) # Horizontal flip.
            if random.choice([True, False]):
                input_images[i] = cv2.flip(input_images[i], 0) # Vertical flip.

    return input_images


def generate_random_patches(input_images, patch_width, patch_height, patch_padding_percentage):
    """
    Randomly crop patches from the input images within the padding from the edges.
    """
    if patch_padding_percentage is None:
        patch_padding_percentage = 10

    if patch_padding_percentage < 0 or patch_padding_percentage > 100:
        raise ValueError("Patch padding percentage should be between 0 and 100.")
    
    image_patches = []
    image_patch_coordinate_list = []
    for image in input_images:
        #image_height, image_width, _ = image.shape # For RGB images.
        image_height, image_width = image.shape # For Grayscale images.

        image_height_padding = int(patch_padding_percentage / 100 * image_height)
        image_width_padding = int(patch_padding_percentage / 100 * image_width)

        if (image_width < patch_width + (image_width_padding * 2)) or (image_height < patch_height + (image_height_padding * 2)):
            raise ValueError("Patch size and padding of " + str(patch_width) + " x " + str(patch_height) + " is larger than the image dimensions of " + str(image) + " x " + str(image) + ".")
        
        x = random.randint(image_width_padding, image_width - patch_width - image_width_padding)
        y = random.randint(image_height_padding, image_height - patch_height - image_height_padding)
        
        cropped_image = np.array(image[y : y + patch_height, x : x + patch_width]) # Image address format: [Y pixels, X pixels]
        image_patches.append(cropped_image)

        patch_coordinates = np.float32([[x, y], # Bottom left coordinates.
                                        [x + patch_width, y], # Bottom right coordinates.
                                        [x + patch_width, y + patch_height], # Top right coordinates.
                                        [x, y + patch_height]]) # Top left coordinates.
        
        image_patch_coordinate_list.append(patch_coordinates)
    
    # Return the list of cropped image patchess (P_A) and their coordinates (C_A).
    return image_patches, image_patch_coordinate_list


def generate_patches(input_image_list, input_cropped_image_coordinates):
    """
    Generate patches from the input images using the given coordinates.
    """
    if len(input_image_list) != len(input_cropped_image_coordinates):
        raise ValueError("Number of images in the list must be same as the number of coordinates.")

    image_patch_list = []
    for image_index in range(len(input_image_list)):
        patch_corners = np.int32(input_cropped_image_coordinates[image_index])
        # print("\nPatch Corners")
        # print(patch_corners)
        cropped_image = np.array(input_image_list[image_index][patch_corners[0][1] : patch_corners[2][1], patch_corners[0][0] : patch_corners[1][0]])
        image_patch_list.append(cropped_image)

    return image_patch_list


def perturb_images(input_image_list, input_cropped_image_coordinates, perturbation_factor, translation_factor):
    """
    Perturb the input images by generating random patches from the images.
    """
    if len(input_image_list) != len(input_cropped_image_coordinates):
        raise ValueError("Number of images in the list must be same as the number of coordinates.")

    if perturbation_factor is None:
        perturbation_factor = 10

    if translation_factor is None:
        translation_factor = 10

    Hba_warped_image_list = []
    Hab_warped_image_list = []
    perturbed_patch_coordinate_list = []
    for image_index in range(len(input_image_list)):
        patch_corners = input_cropped_image_coordinates[image_index]
        # print("Input Patch Corners")
        # print(patch_corners)

        # Random perturbations for each corner
        perturbations = np.random.uniform(-perturbation_factor, perturbation_factor, size = patch_corners.shape)
        perturbed_patch_coordinates = patch_corners + perturbations
        # print("\nPerturbed Patch Coordinates")
        # print(perturbed_patch_coordinates)

        # Random translation vector for all the four corners.
        translation_vector = np.random.uniform(-translation_factor, translation_factor, size = (1,2)) 
        # print("\nTranslation Vector")
        # print(translation_vector)
        perturbed_patch_coordinates = np.float32(perturbed_patch_coordinates + translation_vector)
        perturbed_patch_coordinate_list.append(perturbed_patch_coordinates)
        # print("\nPerturbed Patch Coordinates after Translation")
        # print(perturbed_patch_coordinates)
        
        homography_matrix_ab = cv2.getPerspectiveTransform(patch_corners, perturbed_patch_coordinates)
        # print("\nHomography Matrix AB")
        # print(homography_matrix_ab)
        homography_matrix_ba = np.linalg.inv(homography_matrix_ab)
        # print("\nHomography Matrix BA")
        # print(homography_matrix_ba)

        # Warping images with the original image using Hab transforms.
        Hab_warped_image = cv2.warpPerspective(input_image_list[image_index], homography_matrix_ab, (input_image_list[image_index].shape[1], input_image_list[image_index].shape[0])) 
        Hab_warped_image_list.append(Hab_warped_image)

        # Warping images with the original image using Hba transforms.
        Hba_warped_image = cv2.warpPerspective(input_image_list[image_index], homography_matrix_ba, (input_image_list[image_index].shape[1], input_image_list[image_index].shape[0])) 
        Hba_warped_image_list.append(Hba_warped_image)

    return Hba_warped_image_list, Hab_warped_image_list, perturbed_patch_coordinate_list


def generate_Hba_labels(cropped_patch_coordinates, perturbed_patch_coordinates):
    """
    Calculate the homography matrix.
    """
    if len(cropped_patch_coordinates) != len(perturbed_patch_coordinates):
        raise ValueError("Number of sets of coordinates in the two input lists must be same!")
    
    homographies_with_eight_elements = []
    for i in range(len(cropped_patch_coordinates)):
        cropped_image = cropped_patch_coordinates[i]
        perturbed_patch = perturbed_patch_coordinates[i]

        cropped_image = np.array(cropped_image)
        perturbed_patch = np.array(perturbed_patch)

        # Calculate the homography matrix using 4 point correspondences.
        homography_matrix = cv2.getPerspectiveTransform(cropped_image, perturbed_patch)

        homography_matrix = np.array(homography_matrix).flatten(order = 'F')
        homography_eight_element = homography_matrix[0:8]

        homographies_with_eight_elements.append(homography_eight_element)

    return homographies_with_eight_elements


def generate_H4pt_labels(cropped_patch_coordinates, perturbed_patch_coordinates):
    """
    Calculate the 4 point correspondence.
    """
    if len(cropped_patch_coordinates) != len(perturbed_patch_coordinates):
        raise ValueError("Number of sets of coordinates in the two input lists must be same!")

    H4pt_list = []
    for i in range(len(cropped_patch_coordinates)):
        H4pt = perturbed_patch_coordinates[i] - cropped_patch_coordinates[i]
        H4pt_flattened = H4pt.flatten(order = 'F')
        H4pt_list.append(H4pt_flattened)
    
    H4pt_list = np.array(H4pt_list)

    return H4pt_list


def show_annotated_image(image, image_title = None, annotation_coordinates_1 = None, annotation_coordinates_2 = None, annotation_coordinates_3 = None):
    plt.figure(figsize=(15, 15))
    plt.imshow(image, cmap = 'gray')
    plt.axis("off")

    if annotation_coordinates_1 is not None:
        x_annotate, y_annotate = zip(*annotation_coordinates_1)
        x_annotate = list(x_annotate)
        y_annotate = list(y_annotate)
        x_annotate.append(x_annotate[0])
        y_annotate.append(y_annotate[0])
        plt.plot(x_annotate, y_annotate, label='Ground Truth', linestyle = '-', linewidth = 3, color = 'r')

    if annotation_coordinates_2 is not None:
        x_annotate, y_annotate = zip(*annotation_coordinates_2)
        x_annotate = list(x_annotate)
        y_annotate = list(y_annotate)
        x_annotate.append(x_annotate[0])
        y_annotate.append(y_annotate[0])
        plt.plot(x_annotate, y_annotate, label='Sup. Mod. Pred.', linestyle = '-', linewidth = 3, color = 'y')

    if annotation_coordinates_3 is not None:
        x_annotate, y_annotate = zip(*annotation_coordinates_3)
        x_annotate = list(x_annotate)
        y_annotate = list(y_annotate)
        x_annotate.append(x_annotate[0])
        y_annotate.append(y_annotate[0])
        plt.plot(x_annotate, y_annotate, label='Unsup. Mod. Pred.', linestyle = '-', linewidth = 3, color = 'c')

    legend_font_properties = {'family': 'Times New Roman', 'size': 18}
    plt.legend(loc= 'upper right', fontsize= 'large', shadow= True, fancybox= True, prop= legend_font_properties)
    plt.savefig(outputs_path + image_title + '_Image.png')
    plt.show()
    # plt.close()


def main():
    # Select a sample image (from training set) for homography prediction.
    sample_image_num_list = [0, 1, 2, 3]

    # Model type is Unsupervised if set to 1. Supervised model if set to 2.
    supervised_model = HomographyModel(model_type = 2, input_channels = 2, output_channels = 8).to(device)
    unsupervised_model = HomographyModel(model_type = 1, input_channels = 2, output_channels = 8).to(device)

    # Loading trained model checkpoint.
    supervised_model_checkpoint = torch.load(supervised_model_checkpoint_path)
    supervised_model.load_state_dict(supervised_model_checkpoint['model_state_dict'])
    supervised_model.eval()
    unsupervised_model_checkpoint = torch.load(unsupervised_model_checkpoint_path)
    unsupervised_model.load_state_dict(unsupervised_model_checkpoint['model_state_dict'])
    unsupervised_model.eval()

    # Read all input images in gray scale from the train folder and build a list.
    input_image_list = get_images(input_test_image_path)

    # Preprocess the input images.
    I_A = preprocess_image(input_image_list, 512, 448, enable_random_flip = False) # Resize the images to 512 x 448 pixels.

    # Generate random patches (P_A) and the patch coordinates (C_A) from the input images.
    P_A, C_A = generate_random_patches(I_A, 128, 128, 20) # Patch size of 128 x 128 pixels with padding of 20 % from the edges.

    # Perturb the input images by generating random patches from the images.
    I_B, I_B_inv, C_B = perturb_images(I_A, C_A, 14, 0) # Perturbation of 14 pixels and translation of 0 pixels.

    P_B = generate_patches(I_B, C_A) # Extract patches from warped images.

    dataset_images = np.stack([P_A, P_B], axis = 1)

    dataset_labels = generate_H4pt_labels(C_A, C_B) # homography matrix list using 4 point correspondences.

    for sample_image_num in sample_image_num_list:
        # Pass the selected image (stack) to the CNN model to obtain predicted H4pt.
        image_sample = np.expand_dims(dataset_images[sample_image_num], axis = 0)
        image_tensor_sample = torch.from_numpy(image_sample).to(device)

        print("\nImage num " + str(sample_image_num) + " Ca coordinates:\n", C_A[sample_image_num])
        print("\nImage num " + str(sample_image_num) + " Cb coordinates:\n", C_B[sample_image_num])
        
        Ca4pt = torch.from_numpy(C_A[sample_image_num]).to(device)
        Ca4pt = Ca4pt.reshape(1, 8)

        Orig_image = torch.from_numpy(I_A[sample_image_num]).to(device)
        Orig_image = Orig_image.unsqueeze(0)

        supervised_model_predicted_H4pt = supervised_model(image_tensor_sample)
        supervised_model_predicted_H4pt = supervised_model_predicted_H4pt.detach().cpu().numpy()
        supervised_model_predicted_H4pt = supervised_model_predicted_H4pt.reshape(4, 2)

        unsupervised_model_predicted_Pb, unsupervised_model_predicted_H4pt = unsupervised_model(image_tensor_sample, Ca4pt, Orig_image)
        unsupervised_model_predicted_H4pt = unsupervised_model_predicted_H4pt.detach().cpu().numpy()
        unsupervised_model_predicted_H4pt = unsupervised_model_predicted_H4pt.reshape(4, 2)
        
        # Derive predicted Cb from predicted H4pt.
        supervised_model_predicted_Cb = supervised_model_predicted_H4pt + C_A[sample_image_num]
        unsupervised_model_predicted_Cb = unsupervised_model_predicted_H4pt + C_A[sample_image_num]

        # Annotate Cb ground truth and predicted on Ib plot.
        # show_annotated_image(
        #     I_B[sample_image_num],
        #     "HomographyPlot_Ib_Cb_CbPred_" + str(sample_image_num),
        #     C_B[sample_image_num],
        #     supervised_model_predicted_Cb,
        #     unsupervised_model_predicted_Cb
        #     )
        
        # Annotate Cb ground truth and predicted on Ib_inv plot.
        show_annotated_image(
            I_B_inv[sample_image_num],
            "HomographyPlot_IbInv_Cb_CbPred_" + str(sample_image_num),
            C_B[sample_image_num],
            supervised_model_predicted_Cb,
            unsupervised_model_predicted_Cb
            )
        
        # Annotate Cb ground truth and predicted on Ia plot.
        show_annotated_image(
            I_A[sample_image_num],
            "HomographyPlot_Ia_Cb_CbPred_" + str(sample_image_num),
            C_B[sample_image_num],
            supervised_model_predicted_Cb,
            unsupervised_model_predicted_Cb
            )


if __name__ == "__main__":
    main()
