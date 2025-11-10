"""
CMSC733 Spring 2019: Classical and Deep Learning Approaches for
Geometric Computer Vision
Homework 0: Alohomora: Phase 2 Starter Code


Author(s):
Nitin J. Sanket (nitinsan@terpmail.umd.edu)
PhD Candidate in Computer Science,
University of Maryland, College Park
"""

import os
import cv2
import numpy as np
import random
import skimage
import PIL
import sys

# Don't generate pyc codes
sys.dont_write_bytecode = True


def SetupAll(BasePath, CheckPointPath):
    """
    Inputs:
    BasePath is the base path where Images are saved without "/" at the end
    CheckPointPath - Path to save checkpoints/model
    Outputs:
    DirNamesTrain - Variable with Subfolder paths to train files
    SaveCheckPoint - Save checkpoint every SaveCheckPoint iteration in every epoch, checkpoint saved automatically after every epoch
    ImageSize - Size of the image
    NumTrainSamples - length(Train)
    NumTestRunsPerEpoch - Number of passes of Val data with MiniBatchSize
    Trainabels - Labels corresponding to Train
    NumClasses - Number of classes
    """
    # Setup DirNames.
    DirNamesTrain = BasePath + os.sep + "Train" + os.sep
    DirNamesTest = BasePath + os.sep + "Test" + os.sep
    DirNamesVal = BasePath + os.sep + "Val" + os.sep

    # Read and setup labels.
    LabelsPathTrain = './Code/TxtFiles/LabelsTrain.txt'
    TrainLabels = ReadLabels(LabelsPathTrain)

    # If CheckPointPath doesn't exist make the path.
    if not (os.path.isdir(CheckPointPath)):
        os.makedirs(CheckPointPath)

    # Save checkpoint every SaveCheckPoint iteration in every epoch, checkpoint saved automatically after every epoch
    SaveCheckPointAfterBatch = 100
    SaveCheckPointAfterEpoch = 20
    
    # Number of training samples.
    train_file_list = [file for file in os.listdir(DirNamesTrain) if os.path.isfile(os.path.join(DirNamesTrain, file))] # List of all files in the directory
    NumTrainSamples = len(train_file_list)
    
    # Number of Validation Samples
    validation_file_list = [file for file in os.listdir(DirNamesVal) if os.path.isfile(os.path.join(DirNamesVal, file))] # List of all files in the directory
    NumValidationSamples = len(validation_file_list)

    # Number of passes of Val data with MiniBatchSize
    NumTestRunsPerEpoch = 5

    # Image Input Shape
    # ImageSize = [128, 128, 3] # RGB image.
    ImageSize = [128, 128, 1] # Grayscale image.

    # Number of classes.
    NumClasses = 10

    return (
        DirNamesTrain,
        DirNamesTest,
        DirNamesVal,
        SaveCheckPointAfterBatch,
        SaveCheckPointAfterEpoch,
        ImageSize,
        NumTrainSamples,
        NumValidationSamples,
        TrainLabels,
        NumClasses,
    )


def ReadLabels(LabelsPathTrain):
    if not (os.path.isfile(LabelsPathTrain)):
        print("ERROR: Train Labels do not exist in " + LabelsPathTrain)
        sys.exit()
    else:
        TrainLabels = open(LabelsPathTrain, "r")
        TrainLabels = TrainLabels.read()
        TrainLabels = list(map(float, TrainLabels.split()))

    return TrainLabels


# def SetupDirNames(BasePath):
#     """
#     Inputs:
#     BasePath is the base path where Images are saved without "/" at the end
#     Outputs:
#     Writes a file ./TxtFiles/DirNames.txt with full path to all image files without extension
#     """
#     # DirNamesTrain = ReadDirNames("./TxtFiles/DirNamesTrain.txt")
#     DirNamesTrain = ReadDirNames(BasePath)

#     return DirNamesTrain


# def ReadDirNames(ReadPath):
#     """
#     Inputs:
#     ReadPath is the path of the file you want to read
#     Outputs:
#     DirNames is the data loaded from ./TxtFiles/DirNames.txt which has full path to all image files without extension
#     """
#     # Read text files
#     DirNames = open(ReadPath, "r")
#     DirNames = DirNames.read()
#     DirNames = DirNames.split()

#     return DirNames

