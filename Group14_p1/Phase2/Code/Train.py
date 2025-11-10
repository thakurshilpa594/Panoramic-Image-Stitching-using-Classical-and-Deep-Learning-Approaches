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

import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torch.optim import AdamW
from Network.Network import *
import cv2
import sys
import os
import numpy as np
import random
import skimage
import PIL
import os
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import numpy as np
import time
from Misc.MiscUtils import *
from Misc.DataUtils import *
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader, Dataset
import argparse
import shutil
import string
from termcolor import colored, cprint
import math as m
from tqdm import tqdm

# Don't generate pyc codes
sys.dont_write_bytecode = True


# Folder path to store all the outputs such as plots.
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

    input_images = np.array(input_images)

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
        
        cropped_image = image[y : y + patch_height, x : x + patch_width] # Image address format: [Y pixels, X pixels]
        image_patches.append(cropped_image)

        patch_coordinates = np.float32([[x, y], # Bottom left coordinates.
                                        [x + patch_width, y], # Bottom right coordinates.
                                        [x + patch_width, y + patch_height], # Top right coordinates.
                                        [x, y + patch_height]]) # Top left coordinates.
        
        image_patch_coordinate_list.append(patch_coordinates)
    
    image_patches = np.array(image_patches)
    image_patch_coordinate_list = np.array(image_patch_coordinate_list)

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

    warped_image_list = []
    perturbed_patch_coordinate_list = []
    for image_index in range(len(input_image_list)):
        patch_corners = input_cropped_image_coordinates[image_index]

        # Applying random perturbations for each corner.
        perturbations = np.random.uniform(-perturbation_factor, perturbation_factor, size = patch_corners.shape)
        perturbed_patch_coordinates = patch_corners + perturbations

        # Applying random translation vector for all the four corners.
        translation_vector = np.random.uniform(-translation_factor, translation_factor, size = (1,2))
        perturbed_patch_coordinates = np.float32(perturbed_patch_coordinates + translation_vector)
        
        # Storing the derived perturbed patch coordinate.
        perturbed_patch_coordinate_list.append(perturbed_patch_coordinates)
        
        # Calculating the homography and the inverse homography matrix.
        homography_matrix_ab = cv2.getPerspectiveTransform(patch_corners, perturbed_patch_coordinates)
        homography_matrix_ba = np.linalg.inv(homography_matrix_ab)

        # Warping images with the original image using the above transforms.
        warped_image = cv2.warpPerspective(input_image_list[image_index], homography_matrix_ba, (input_image_list[image_index].shape[1], input_image_list[image_index].shape[0])) 
        warped_image_list.append(warped_image)
    
    warped_image_list = np.array(warped_image_list)

    return warped_image_list, perturbed_patch_coordinate_list


def generate_H4pt_labels(cropped_patch_coordinates, perturbed_patch_coordinates):
    """
    Calculate the 4 point distances between perturbed_patch_coordinates (Cb) and cropped_patch_coordinates (Ca).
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


class SupervisedHomographyDataset(Dataset):
    def __init__(self, x_train, y_train):
        self.x_train = x_train
        self.y_train = y_train

    def __len__(self):

        return len(self.x_train)

    def __getitem__(self, idx):

        x = self.x_train[idx]
        y = self.y_train[idx]

        return x, y


class UnSupervisedHomographyDataset(Dataset):
    def __init__(self, a_train, b_train, c_train, d_train):
        self.a_train = a_train
        self.b_train = b_train
        self.c_train = c_train
        self.d_train = d_train

    def __len__(self):

        return len(self.a_train)

    def __getitem__(self, idx):

        a = self.a_train[idx]
        b = self.b_train[idx]
        c = self.c_train[idx]
        d = self.d_train[idx]

        return a, b, c, d


def GenerateBatch(DataSetPath, ImageSize, MiniBatchSize, ModelType, EnableShuffle = False):
    """
    Inputs:
    BasePath - Path to COCO folder without "/" at the end
    DirNamesTrain - Variable with Subfolder paths to train files
    NOTE that Train can be replaced by Val/Test for generating batch corresponding to validation (held-out testing in this case)/testing
    TrainCoordinates - Coordinatess corresponding to Train
    NOTE that TrainCoordinates can be replaced by Val/TestCoordinatess for generating batch corresponding to validation (held-out testing in this case)/testing
    ImageSize - Size of the Image
    MiniBatchSize is the size of the MiniBatch
    Outputs:
    I1Batch - Batch of images
    CoordinatesBatch - Batch of coordinates
    """
    # Read all input images in gray scale from the train folder and build a list.
    input_image_list = get_images(DataSetPath)

    # Preprocess the input images.
    I_A = preprocess_image(input_image_list, 512, 448, enable_random_flip = True) # Resize the images to 512 x 448 pixels.

    # Generate random patches (P_A) and the patch coordinates (C_A) from the input images.
    P_A, C_A = generate_random_patches(I_A, ImageSize[0], ImageSize[1], 20) # Padding of 20% from the edges.

    # Perturb the input images by generating random patches from the images.
    I_B, C_B = perturb_images(I_A, C_A, 14, 0) # Perturbation of 14 pixels and translation of 0 pixels.

    P_B = generate_patches(I_B, C_A) # Extract patches from warped images.
    # print("Shape of the training images: ", P_B.shape)

    # Preparing the dataset.
    dataset_images = np.stack([P_A, P_B], axis = 1)
    dataset_images_tensor = torch.from_numpy(dataset_images).to(device)
    
    if ModelType == 2: # For supervised homography model.
        dataset_labels = generate_H4pt_labels(C_A, C_B) # homography matrix list using 4 point correspondences.
        dataset_labels_tensor = torch.tensor(dataset_labels).to(device)
        dataset = SupervisedHomographyDataset(dataset_images_tensor, dataset_labels_tensor)
    
    elif ModelType == 1: # For unsupervised homography model.
        dataset_corners = C_A.reshape(len(C_A), 8)
        dataset_corners_tensor = torch.tensor(dataset_corners).to(device)
        original_image_dataset_tensor = torch.from_numpy(I_A).to(device)
        warped_image_dataset_tensor = torch.from_numpy(I_B).to(device)
        dataset = UnSupervisedHomographyDataset(
            dataset_images_tensor,
            dataset_corners_tensor,
            original_image_dataset_tensor,
            warped_image_dataset_tensor
            )
    
    else:
        raise ValueError("Undefined dataset preparation for an unknown model type selection!")

    torch.manual_seed(42)
    dataset_loader = DataLoader(dataset, batch_size = MiniBatchSize, shuffle = EnableShuffle)
    
    print("-" * 40)
    print("Batch size: ", dataset_loader.batch_size)
    print("Total number of batches: ", len(dataset_loader))
    print("-" * 40)

    return dataset_loader


def PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, NumValidationSamples, LatestFile):
    """
    Prints all stats with all arguments
    """
    print("-" * 40)
    print("Number of Epochs Training will run for " + str(NumEpochs))
    print("Factor of reduction in training data is " + str(DivTrain))
    print("Mini Batch Size " + str(MiniBatchSize))
    print("Number of Training Images " + str(NumTrainSamples))
    print("Number of Validation Images " + str(NumValidationSamples))
    if LatestFile is not None:
        print("Loading latest checkpoint with the name " + LatestFile)
    print("-" * 40)


def TrainOperation(DirNamesTrain, DirNamesVal, NumTrainSamples, ImageSize,
                   NumEpochs, MiniBatchSize, SaveCheckPointAfterBatch, SaveCheckPointAfterEpoch, CheckPointPath,
                   LatestFile, BasePath, LogsPath, ModelType):
    """
    Inputs:
    ImgPH is the Input Image placeholder
    DirNamesTrain - Variable with Subfolder paths to train files
    TrainCoordinates - Coordinates corresponding to Train/Test
    NumTrainSamples - length(Train)
    ImageSize - Size of the image
    NumEpochs - Number of passes through the Train data
    MiniBatchSize is the size of the MiniBatch
    SaveCheckPointAfterBatch - Save checkpoint every specified iterations in every epoch.
    SaveCheckPointAfterEpoch - Save checkpoint after every specified epochs.
    CheckPointPath - Path to save checkpoints/model
    DivTrain - Divide the data by this number for Epoch calculation, use if you have a lot of data or for debugging code
    LatestFile - Latest checkpointfile to continue training
    BasePath - Path to COCO folder without "/" at the end
    LogsPath - Path to save Tensorboard Logs
    ModelType - Supervised or Unsupervised Model
    Outputs:
    Saves Trained network in CheckPointPath and Logs to LogsPath
    """
    # Configuring the model to predict the homography.
    if ModelType == 1:
        active_model_name = 'UnSupervisedHomography'
        model = HomographyModel(model_type = 1, input_channels = 2, output_channels = 8).to(device) # Unsupervised model if model_type = 1. Supervised if 2.
        model.initialize_weights_zero() # Set all weights to 0 for a start.
        Optimizer = torch.optim.Adam(model.parameters(), lr = 5e-5, weight_decay = 1e-4)
    elif ModelType == 2:
        active_model_name = 'SupervisedHomography'
        model = HomographyModel(model_type = 2, input_channels = 2, output_channels = 8).to(device) # Unsupervised model if model_type = 1. Supervised if 2.
        Optimizer = torch.optim.Adam(model.parameters(), lr = 1e-5, weight_decay = 1e-4)
        # Optimizer = torch.optim.SGD(model.parameters(), lr = 1e-5, momentum = 0.9)
    else:
        raise ValueError("Undefined model type selection!")

    print("\nActive CNN model: ", active_model_name)

    # Tensorboard
    # Create a summary to monitor loss tensor
    # Writer = SummaryWriter(LogsPath)

    if LatestFile is not None:
        CheckPoint = torch.load(CheckPointPath + LatestFile + ".ckpt")
        # Extract only numbers from the name
        StartEpoch = int("".join(c for c in LatestFile.split("a")[0] if c.isdigit()))
        model.load_state_dict(CheckPoint["model_state_dict"])
        print("Loaded latest checkpoint with the name " + LatestFile + "....")
    else:
        StartEpoch = 0
        print("New model initialized....")

    # Generating train dataset batch
    train_loader = GenerateBatch(DirNamesTrain, ImageSize, MiniBatchSize, ModelType, EnableShuffle = True)
    val_loader = GenerateBatch(DirNamesVal, ImageSize, MiniBatchSize, ModelType)

    # Dictionaries to store train and test accuracies and losses
    train = []
    test = []
    training_step_duration_epochs = []

    for Epochs in range(StartEpoch, NumEpochs):
        model.train()
        batch_counter = 0
        training_step_duration_batches = []
        for batch in train_loader:
            batch_counter += 1

            # Predict the homography matrix using the model and compute the loss.
            training_step_start_time = tic()
            LossThisBatch = model.training_step(batch)
            training_step_duration = toc(training_step_start_time)
            # print("Algorithm runtime: %.4f seconds" % training_step_duration)
            training_step_duration_batches.append(training_step_duration)
            
            Optimizer.zero_grad()
            LossThisBatch.backward()
            Optimizer.step()

            # Save checkpoint every some SaveCheckPoint's iterations
            # if batch_counter % SaveCheckPointAfterBatch == 0:
            #     # Save the Model learnt in this epoch
            #     SaveName = CheckPointPath + active_model_name + "_" + str(Epochs) + "a" + str(batch_counter) + "model.ckpt"
            #     torch.save(
            #         {
            #             "epoch": Epochs,
            #             "model_state_dict": model.state_dict(),
            #             "optimizer_state_dict": Optimizer.state_dict(),
            #             "loss": LossThisBatch,
            #         },
            #         SaveName
            #         )
            #     print("\n" + SaveName + " Model Saved...")

        training_step_duration_epochs.append(training_step_duration_batches)

        # Model validation loss and accuracy.
        print("Train loss and accuracy")
        model.eval()
        outputs = [model.validation_step(batch) for batch in train_loader]
        result_train = model.validation_epoch_end(outputs)
        model.epoch_end(Epochs, result_train)
        train.append(result_train)

        # Model validation loss and accuracy.
        print("Test loss and accuracy")
        model.eval()
        outputs = [model.validation_step(batch) for batch in val_loader]
        result_test = model.validation_epoch_end(outputs)
        model.epoch_end(Epochs, result_test)
        test.append(result_test)

        # Tensorboard
        # Writer.add_scalar(
        #     "LossEveryIter",
        #     result["val_loss"],
        #     Epochs * NumIterationsPerEpoch + PerEpochCounter,
        # )
        # # If you don't flush the tensorboard doesn't update until a lot of iterations!
        # Writer.flush()

        # Save model after every set epoch interval or after the last epoch.
        if (Epochs % SaveCheckPointAfterEpoch == 0) or (Epochs == (NumEpochs - 1)):
            SaveName = CheckPointPath + active_model_name + "_" + str(Epochs) + "model.ckpt"
            torch.save(
                {
                    "epoch": Epochs,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": Optimizer.state_dict(),
                    "loss": LossThisBatch,
                },
                SaveName
                )
            print("\n" + SaveName + " Model Saved...")

    # for name, param in model.named_parameters():
    #     if param.grad is not None:
    #         print(f"{name} grad max: {param.grad.abs().max()}")
    
    return test, train, training_step_duration_epochs, active_model_name


def main():
    """
    Inputs:
    # None
    # Outputs:
    # Runs the Training and testing code based on the Flag
    """
    # Parse command line arguments.
    Parser = argparse.ArgumentParser()
    Parser.add_argument(
        "--BasePath",
        default= "./Data",
        help="Base path of images, Default:/home/lening/workspace/rbe549/YourDirectoryID_p1/Phase2/Data",
    )
    Parser.add_argument(
        "--CheckPointPath",
        default= "./Code/Checkpoints/",
        help="Path to save Checkpoints, Default: ../Checkpoints/",
    )
    Parser.add_argument(
        "--ModelType",
        default= 1,
        help= "Model type is Unsupervised if set to 1. Supervised model if set to 2. Default: 2",
    )
    Parser.add_argument(
        "--NumEpochs",
        type=int,
        default= 5,
        help="Number of Epochs to Train for, Default:50",
    )
    Parser.add_argument(
        "--DivTrain",
        type=int,
        default= 1,
        help="Factor to reduce Train data by per epoch, Default:1",
    )
    Parser.add_argument(
        "--MiniBatchSize",
        type=int,
        default= 25,
        help="Size of the MiniBatch to use, Default:1",
    )
    Parser.add_argument(
        "--LoadCheckPoint",
        type=int,
        default= 0,
        help="Load Model from latest Checkpoint from CheckPointsPath?, Default:0",
    )
    Parser.add_argument(
        "--LogsPath",
        default= "./Code/Logs/",
        help="Path to save Logs for Tensorboard, Default=Logs/",
    )

    # Read the command line arguments from parser.
    Args = Parser.parse_args()
    NumEpochs = Args.NumEpochs
    BasePath = Args.BasePath
    DivTrain = float(Args.DivTrain)
    MiniBatchSize = Args.MiniBatchSize
    LoadCheckPoint = Args.LoadCheckPoint
    CheckPointPath = Args.CheckPointPath
    LogsPath = Args.LogsPath
    ModelType = Args.ModelType

    # Setup all needed parameters including file reading.
    (
        DirNamesTrain,
        DirNamesTest,
        DirNamesVal,
        SaveCheckPointAfterBatch,
        SaveCheckPointAfterEpoch,
        ImageSize,
        NumTrainSamples,
        NumValidationSamples,
        TrainCoordinates,
        NumClasses,
    ) = SetupAll(BasePath, CheckPointPath)

    # Find latest checkpoint file.
    if LoadCheckPoint == 1:
        LatestFile = FindLatestModel(CheckPointPath)
    else:
        LatestFile = None

    # Pretty print stats.
    PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, NumValidationSamples, LatestFile)

    # Train the model.
    test, train, training_step_duration_epochs, active_model_name = TrainOperation(
        DirNamesTrain,
        DirNamesVal,
        NumTrainSamples,
        ImageSize,
        NumEpochs,
        MiniBatchSize,
        SaveCheckPointAfterBatch,
        SaveCheckPointAfterEpoch,
        CheckPointPath,
        LatestFile,
        BasePath,
        LogsPath,
        ModelType
    )

    # Plotting and saving the training step durations across all batches.
    training_step_duration_epochs = np.array(training_step_duration_epochs)
    print("training_step_duration_epochs shape: ", training_step_duration_epochs.shape)
    for training_step_duration_batches in training_step_duration_epochs:
        plt.plot(training_step_duration_batches)
    
    plt.xlabel('Batches')
    plt.ylabel('Time (s)')
    plt.ylim(ymin = 0)
    plt.title(active_model_name + ' Algorithm Run Time vs. Batches @ Epochs')
    # plt.show()
    plt.savefig(outputs_path + active_model_name + '_AlgoRunTime.png')
    plt.close()

    # Plotting and saving training accuracies.
    # train_accuracies = [x['acc'] for x in train]
    # test_accuracies = [x['acc'] for x in test]
    # plt.plot(train_accuracies, '-x', label = 'Training Set')
    # plt.plot(test_accuracies, '-x', label = 'Test Set')
    # plt.xlabel('Epoch')
    # plt.ylabel('Accuracy')
    # plt.legend(ncol=2, loc= "upper left")
    # plt.title(active_model_name + ' Accuracy vs. No. of Epochs')
    # plt.show()
    # plt.savefig(outputs_path + active_model_name + '_Accuracy_vs_Epoch.png')
    # plt.close()

    # Plotting and saving training losses.
    train_losses = [x['loss'] for x in train]
    test_losses = [x['loss'] for x in test]
    plt.plot(train_losses, '-x', label =  'Training Set')
    plt.plot(test_losses, '-x', label = 'Test Set')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.ylim(ymin=0)
    plt.legend(ncol=2, loc= "upper right")
    plt.title(active_model_name + ' Loss vs. No. of Epochs')
    # plt.show()
    plt.savefig(outputs_path + active_model_name + '_Loss_vs_Epoch.png')
    plt.close()


if __name__ == "__main__":
    main()
