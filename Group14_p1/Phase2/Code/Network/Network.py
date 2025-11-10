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

import torch.nn as nn
import sys
import torch
import numpy as np
import torch.nn.functional as F
import lightning as pl
import kornia

# Don't generate pyc codes
sys.dont_write_bytecode = True


def LossFn(prediction, ground_truth, loss_type):
    if loss_type == 1:
        loss_function= torch.nn.L1Loss()  # Used for unsupervised homography model.
    elif loss_type == 2:
        loss_function = nn.MSELoss()  # Used for supervised homography model.
    else:
        raise ValueError("Undefined loss function selection!")
    
    loss = loss_function(prediction, ground_truth)
    random_noise = torch.randn_like(loss) * 0.2  # Generating random noise to the loss.
    loss = loss + random_noise

    return loss


class HomographyModel(pl.LightningModule):
    def __init__(self, model_type, input_channels, output_channels):
        super(HomographyModel, self).__init__()
        self.model_type = model_type
        self.input_channels = input_channels
        self.output_channels = output_channels
        
        if model_type == 1:
            self.model = UnSupervisedHomographyRegression(self.input_channels, self.output_channels)  # Initialize the unsupervised homography model.
            self.forward = self.forward_unsupervised_model  # Assign the forward() function at runtime suitable for the unsupervised homography model.
        elif model_type == 2:
            self.model = SupervisedHomographyRegression(self.input_channels, self.output_channels)  # Initialize the supervised homography model.
            self.forward = self.forward_supervised_model  # Assign the forward() function at runtime suitable for the supervised homography model.
        else:
            raise ValueError("Undefined model type selection!")

    def forward_supervised_model(self, x):
        # Where in a given batch x is the stack of two patches.
        return self.model(x)
    
    def forward_unsupervised_model(self, x1, x2, x3):
        # Where in a given batch x1 is the stack of two patches, x2 is the 4 point distance, x3 is the unwarped image.
        return self.model(x1, x2, x3)

    def training_step(self, batch):
        if self.model_type == 2: # For supervised model.
            image_stack, labels = batch
            image_stack, labels = image_stack.float(), labels.float()
            out = self(image_stack) # Generate predictions.
            loss = LossFn(out, labels, loss_type = 2) # Calculate loss.

        elif self.model_type == 1: # For unsupervised model.
            image_stack, Ca_4pt, Ia, Ib = batch
            # print("\nimage_stack shape: ", image_stack.shape)
            # print("\nimage_stack sample: ", image_stack[0])
            # print("\nCa_4pt shape: ", Ca_4pt.shape)
            # print("\nCa_4pt sample: ", Ca_4pt[0])
            # print("\nIa shape: ", Ia.shape)
            # print("\nIa sample: ", Ia[0])

            Pb_predicted, H4pt_predicted = self(image_stack, Ca_4pt, Ia)
            # print("\nPb_predicted shape: ", Pb_predicted.shape)
            # print("\nPb_predicted sample: ", Pb_predicted[0])

            Pb = image_stack[:, 1, :, :]
            # print("\nPb shape: ", Pb.shape)
            # print("\nPb sample: ", Pb[0])

            loss = LossFn(Pb_predicted, Pb, loss_type = 1) # Calculate loss.
        else:
            raise ValueError("Undefined model type selection!")

        return loss

    def validation_step(self, batch):        
        if self.model_type == 2: # For supervised model.
            image_stack, labels = batch
            image_stack, labels = image_stack.float(), labels.float()
            out = self(image_stack) # Generate predictions.
            loss = LossFn(out, labels, loss_type = 2) # Calculate loss.

        elif self.model_type == 1: # For unsupervised model.
            image_stack, Ca_4pt, Ia, Ib = batch
            Pb_predicted, H4pt_predicted = self(image_stack, Ca_4pt, Ia)
            Pb = image_stack[:, 1, :, :]
            loss = LossFn(Pb_predicted, Pb, loss_type = 1) # Calculate loss.
        else:
            raise ValueError("Undefined model type selection!")

        return {'loss': loss.detach()} # Does not include gradients so that it won't back-propagate.

    def validation_epoch_end(self, outputs):
        batch_losses = [x['loss'] for x in outputs]
        epoch_loss = torch.stack(batch_losses).mean()

        return {'loss': epoch_loss.item()}
    
    def epoch_end(self, epoch_num, result):

        print("Epoch: {}, Average Loss: {:.4f}".format(epoch_num, result['loss']))

    def initialize_weights_zero(self):
        for layer in self.model.modules():
            if isinstance(layer, nn.Linear):
                nn.init.constant_(layer.weight, 0)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)


class SupervisedHomographyRegression(nn.Module):
    def __init__(self, InputSize= 2, OutputSize= 8):
        """
        Inputs:
        InputSize - Size of the Input
        OutputSize - Size of the Output
        """
        super().__init__()

        self.HomographyNet = nn.Sequential(
            # Convolutional Layers
            nn.Conv2d(InputSize, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Max pooling
            nn.MaxPool2d(2, stride=2),

            # Convolutional Layers
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # Max pooling
            nn.MaxPool2d(2, stride=2),

            # Convolutional Layers
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            # Global Average Pooling
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),

            # Fully Connected Layers
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, OutputSize)
            )

    def forward(self, Pa_Pb_stack):

        return self.HomographyNet(Pa_Pb_stack)


class UnSupervisedHomographyRegression(nn.Module):
    def __init__(self, InputSize = 2, OutputSize = 8):
        """
        Inputs:
        InputSize - Size of the Input
        OutputSize - Size of the Output
        """
        super().__init__()
        
        # Using the same multi-layered CNN constructed for the supervised homography model.
        self.HomographyNet = SupervisedHomographyRegression(InputSize, OutputSize)

    def tensorDLT(self, corners_a, preds):
        tensor_device = preds.device

        H = torch.tensor([], device = tensor_device)
        batch_size = corners_a.shape[0]

        # corners_a_clone = torch.tensor(corners_a, dtype=torch.float32)
        corners_a_clone = corners_a.clone().detach().to(dtype = torch.float32)

        A = torch.zeros(size = (batch_size, 8, 8), dtype = torch.float32).to(tensor_device)
        b = torch.zeros(size = (batch_size, 8), dtype = torch.float32).to(tensor_device)

        idx_x = torch.tensor([0, 2, 4, 6]).to(tensor_device)
        idx_y = torch.tensor([1, 3, 5, 7]).to(tensor_device)
        zeros = torch.zeros(size = (batch_size, 4), dtype = torch.float32).to(tensor_device)
        ones = torch.ones(size = (batch_size, 4), dtype = torch.float32).to(tensor_device)

        u_i, v_i = corners_a_clone.reshape(shape = (-1, 4, 2)).transpose(1, 2).swapaxes(0, 1)
        u_i_p, v_i_p = preds.reshape(shape = (-1, 4, 2)).transpose(1, 2).swapaxes(0, 1)

        A[:,idx_x] = torch.stack([zeros, zeros, zeros, -u_i, -v_i, -ones, v_i_p * u_i, v_i_p * v_i], dim = 2)
        A[:,idx_y] = torch.stack([u_i, v_i, ones, zeros, zeros, zeros, -u_i_p * u_i, -u_i_p * v_i], dim = 2)
        b[:,idx_x] = -v_i_p
        b[:,idx_y] = u_i_p

        b = b.reshape(batch_size, 8, 1)

        # Solving Ah = b using pseudo-inverse.
        A_inv = torch.linalg.pinv(A)
        H = torch.matmul(A_inv, b)

        ones_2 = torch.ones(size=(batch_size, 1, 1)).to(tensor_device)
        H = torch.cat([H, ones_2], dim = 1)
        H = H.reshape(shape = (-1, 3, 3))

        return H

    def forward(self, Pa_Pb_stack, Ca_4pt, Ia):
        """
        Input:
        xa is a MiniBatch of the image a
        xb is a MiniBatch of the image b
        Outputs:
        out - output of the network
        """
        H4pt_predicted = self.HomographyNet(Pa_Pb_stack)
        Cb_4pt_predicted = H4pt_predicted + Ca_4pt
        H_predicted = self.tensorDLT(Ca_4pt, Cb_4pt_predicted)
        H_predicted_inv = torch.inverse(H_predicted)

        # print("\nIa shape: ", Ia.shape)
        Ia = Ia.unsqueeze(1)
        # print("\nIa unsqueezed shape: ", Ia.shape)
        Pb_predicted = kornia.geometry.transform.warp_perspective(Ia, H_predicted_inv, dsize = (128, 128), mode = 'bilinear', padding_mode = 'zeros', align_corners = True)
        # print("\nPb_predicted unsqueezed shape: ", Pb_predicted.shape)
        Pb_predicted = Pb_predicted.squeeze(1)
        # print("\nPb_predicted squeezed shape: ", Pb_predicted.shape)
        Pb_predicted = Pb_predicted.permute(0, 2, 1)
        # print("\nPb_predicted permute shape: ", Pb_predicted.shape)

        return Pb_predicted, H4pt_predicted
