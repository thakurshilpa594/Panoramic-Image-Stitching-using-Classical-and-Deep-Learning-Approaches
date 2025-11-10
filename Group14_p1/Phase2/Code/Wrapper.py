#!/usr/bin/evn python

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

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import torch
from Network.Network  import *
import random

# Don't generate pyc codes
sys.dont_write_bytecode = True

# Input and output files path setup.
input_train_image_path = './Data/Train/'
input_val_image_path = './Data/Val/'
input_test_image_path = './Data/Test/Phase2/'
stitching_image_path = './Data/Test/P1Ph1TestSet/Phase1/TestSet4/'
suffix = 'TestSet4'

model_checkpoint_path = './Code/Checkpoints/SupervisedHomography_240model.ckpt'
outputs_path = './Code/Outputs/'


if torch.cuda.is_available():
    print("Cuda (GPU support) is available and enabled!")
    device = torch.device("cuda")
else:
    print("Cuda (GPU support) is not available :(")
    device = torch.device("cpu")


def get_images(source_path):
    """
    Read all the images in the source folder in alphanumerical order.
    """
    # Create a list of all the image files in the given source path
    file_list = [file for file in os.listdir(source_path) if os.path.isfile(os.path.join(source_path, file))]
    # Sort the list of files alphanumerically
    file_list = sorted(file_list, key=lambda x: int(x.split('.')[0]))

    # Reading all the images in the source folder and saving a list of their RGB matrix.
    image_list = []
    for file in file_list:
        image = cv2.imread(source_path + file, cv2.IMREAD_GRAYSCALE)
        if image is not None:
            # Read the image in BGR format by default and convert it to RGB format.
            # image_RGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # For RGB images.
            # image_list.append(image_RGB) # For RGB images.
            image_list.append(image)
        else:
            print("Couldn't load the image :( ", file)
    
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


def generate_random_patch(input_images, patch_width, patch_height, patch_padding_percentage):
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
        
        cropped_image = image[y : y + patch_height, x : x + patch_width] # Image address format: [Y pixels, X pixels]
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
        cropped_image = input_image_list[image_index][patch_corners[0][1] : patch_corners[2][1], patch_corners[0][0] : patch_corners[1][0]]
        image_patch_list.append(cropped_image)

    return image_patch_list


def perturb_images(input_image_list, input_cropped_image_coordinates, perturbation_factor, translation_factor):
    """
    Perturb the input images by generating random patches from the images.
    """
    Hba_warped_image_list = []
    Hab_warped_image_list = []
    perturbed_patch_coordinate_list = []
    
    if len(input_image_list) != len(input_cropped_image_coordinates):
        raise ValueError("Number of images in the list must be same as the number of coordinates.")

    if perturbation_factor is None:
        perturbation_factor = 10

    if translation_factor is None:
        translation_factor = 10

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


def H4_points(cropped_image_coordinates, perturbed_patch_coordinates):
    """
    Calculate the homography matrix using 4 point correspondences.
    """
    homography_matrix_with_four_points_list = []
    for i in range(len(cropped_image_coordinates)):
        cropped_image = cropped_image_coordinates[i]
        perturbed_patch = perturbed_patch_coordinates[i]

        cropped_image = np.array(cropped_image)
        perturbed_patch = np.array(perturbed_patch)

        # Calculate the homography matrix using 4 point correspondences.
        homography_matrix = cv2.getPerspectiveTransform(cropped_image, perturbed_patch)
        homography_matrix_with_four_points_list.append(homography_matrix)
        # print("\nHomography Matrix with 4 points")
        # print(homography_matrix_with_four_points_list)

    return homography_matrix_with_four_points_list


def get_warped_image(image1, image2, h_mat):
    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]

    pts1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]])
    pts2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]])
    pts2_ = cv2.perspectiveTransform(pts2.reshape(-1, 1, 2), h_mat).reshape(-1, 2)
    pts = np.concatenate((pts1, pts2_), axis=0)
    [xmin, ymin] = np.int32(pts.min(axis=0))
    [xmax, ymax] = np.int32(pts.max(axis=0))
    t = [-xmin, -ymin]
    Ht = np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]])

    result = cv2.warpPerspective(image1, Ht.dot(h_mat), (xmax - xmin, ymax - ymin), flags=cv2.INTER_LINEAR)

    result_region = result[t[1]:h2 + t[1], t[0]:w2 + t[0]]
    
    if result_region.shape[0] != h2 or result_region.shape[1] != w2:
        result_region = result_region[:h2, :w2]

    result[t[1]:h2 + t[1], t[0]:w2 + t[0]] = image2

    print("result shape: ", result.shape)

    return result


def stitch_image(image1, image2, Hmat):
    height1, width1 = image1.shape[:2]
    height2, width2 = image2.shape[:2]
    transformed_image2 = cv2.warpPerspective(image2, Hmat, (width1 + width2, height1))
    composite_image = np.zeros((height1, width1 + width2, 3), dtype=np.uint8)
    composite_image[0:height1, 0:width1] = image1
    composite_image = cv2.addWeighted(composite_image, 1, transformed_image2, 1, 0)

    return composite_image


def main():
    model = HomographyModel(model_type = 2, input_channels = 2, output_channels = 8).to(device)
    active_model_name = 'SupervisedHomography'
    checkpoint = torch.load(model_checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    """
    Read a set of images for Panorama stitching
    """
    images_for_stitching = get_images(stitching_image_path)
    images_for_stitching = preprocess_image(images_for_stitching, 128, 128, enable_random_flip = False)

    stitched_panaroma = images_for_stitching[0]
    #print("stitched_panaroma", stitched_panaroma)

    pano_image_stack_list = []
    for i in range(len(images_for_stitching) - 1):
        P_A_1 = stitched_panaroma
        P_B_1 = images_for_stitching[i + 1]
        pano_images = np.stack([P_A_1, P_B_1], axis = 1)
        pano_image_stack_list.append(pano_images)
        
    pano_images_tensor_list = torch.tensor(pano_image_stack_list).to(device)
    pano_images_tensor_list = pano_images_tensor_list.float()
    print("pano_images_tensor shape: ", pano_images_tensor_list.shape, pano_images_tensor_list.dtype)
    pano_images_tensor_list = pano_images_tensor_list.permute(0, 2, 1, 3)
    print("pano_images_tensor permute shape: ", pano_images_tensor_list.shape, pano_images_tensor_list.dtype)

    """
    Obtain Homography using Deep Learning Model (Supervised and Unsupervised)
    """
    output_homography_list = model(pano_images_tensor_list)
    output_homography_list = output_homography_list.detach().cpu().numpy()
    # print("Homography list shape", output_homography_list)

    """
	Image Warping + Blending
	Save Panorama output as mypano.png
	"""
    for i in range(len(images_for_stitching)-1):
        image1_corners = np.array([0, 0, 128, 0, 0, 128, 128, 128], dtype=np.float32)
        perturbed_corners = image1_corners + output_homography_list[i].T

        perturbed_corners = perturbed_corners.reshape(-1, 2)
        image1_corners = image1_corners.reshape(-1, 2)

        homography_ab = cv2.getPerspectiveTransform(image1_corners, perturbed_corners)

        stitched_panaroma = get_warped_image(stitched_panaroma, images_for_stitching[i + 1], homography_ab)

        plt.figure(figsize=(15, 15))
        plt.imshow(stitched_panaroma, cmap = 'gray') # For grayscale images.
        # plt.imshow(cv2.cvtColor(stitched_panaroma, cv2.COLOR_BGR2RGB)) # For RGB images.
        plt.axis("off")
        # plt.show()
        plt.savefig(outputs_path + suffix + 'Stitched_' + str(i) + '.png')
        plt.close()


if __name__ == "__main__":
    main()
