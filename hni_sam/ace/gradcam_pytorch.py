import sys
import argparse
import os
import json
sys.path.append(os.getcwd())
sys.path.insert(0, '../../../')
import torch.nn as nn
import torch
import torchvision.models as models
from matplotlib import pyplot as plt
import cv2
import random
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import ProjectedGradientDescent
import numpy as np
import copy

class GradCAM(object):

    def __init__(self, net, layer_name, img_size):
        self.net = net
        self.layer_name = layer_name
        self.feature = None
        self.gradient = None
        self.net.eval()
        self.handlers = []
        self._register_hook()
        self.img_size = img_size

    def _get_features_hook(self, module, input, output):
        self.feature = output
        # print("feature shape:{}".format(output.size()))

    def _get_grads_hook(self, module, input_grad, output_grad):
        """
        :param input_grad: tuple, input_grad[0]: None
                                   input_grad[1]: weight
                                   input_grad[2]: bias
        :param output_grad:tuple,长度为1
        :return:
        """
        self.gradient = output_grad[0]

    def _register_hook(self):
        for (name, module) in self.net.named_modules():
            if name == self.layer_name:
                self.handlers.append(module.register_forward_hook(self._get_features_hook))
                self.handlers.append(module.register_backward_hook(self._get_grads_hook))

    def remove_handlers(self):
        for handle in self.handlers:
            handle.remove()

    def __call__(self, inputs, index):
        """
        :param inputs: [1,3,H,W]
        :param index: class id
        :return:
        """
        self.net.zero_grad()
        output = self.net(inputs)  # [1,num_classes]
        if index is None:
            index = np.argmax(output.cpu().data.numpy())
        target = output[0][index]
        target.backward()

        gradient = self.gradient[0].cpu().data.numpy()  # [C,H,W]
        weight = np.mean(gradient, axis=(1, 2))  # [C]

        feature = self.feature[0].cpu().data.numpy()  # [C,H,W]

        cam = feature * weight[:, np.newaxis, np.newaxis]  # [C,H,W]
        cam = np.sum(cam, axis=0)  # [H,W]
        cam = np.maximum(cam, 0)  # ReLU

        # 数值归一化
        cam -= np.min(cam)
        cam /= np.max(cam)
        # resize to 224*224
        cam = cv2.resize(cam, (self.img_size,self.img_size), cv2.INTER_LINEAR)
        return cam

class GradCAM(object):
    """
    1: 网络不更新梯度,输入需要梯度更新
    2: 使用目标类别的得分做反向传播
    """

    def __init__(self, net, layer_name, img_size):
        self.net = net
        self.layer_name = layer_name
        self.feature = None
        self.gradient = None
        self.net.eval()
        self.handlers = []
        self._register_hook()
        self.img_size = img_size

    def _get_features_hook(self, module, input, output):
        self.feature = output
        # print("feature shape:{}".format(output.size()))

    def _get_grads_hook(self, module, input_grad, output_grad):
        """
        :param input_grad: tuple, input_grad[0]: None
                                   input_grad[1]: weight
                                   input_grad[2]: bias
        :param output_grad:tuple,长度为1
        :return:
        """
        self.gradient = output_grad[0]

    def _register_hook(self):
        for (name, module) in self.net.named_modules():
            if name == self.layer_name:
                self.handlers.append(module.register_forward_hook(self._get_features_hook))
                self.handlers.append(module.register_backward_hook(self._get_grads_hook))

    def remove_handlers(self):
        for handle in self.handlers:
            handle.remove()

    def __call__(self, inputs, index):
        """
        :param inputs: [1,3,H,W]
        :param index: class id
        :return:
        """
        self.net.zero_grad()
        output = self.net(inputs)  # [1,num_classes]
        #print('output  is :', output)
        if index is None:
            index = np.argmax(output.cpu().data.numpy())
        target = output[0][index]
        target.backward()

        gradient = self.gradient[0].cpu().data.numpy()  # [C,H,W]
        #print('gradient is :', gradient)
        weight = np.mean(gradient, axis=(1, 2))  # [C]

        feature = self.feature[0].cpu().data.numpy()  # [C,H,W]
        #print('feature is :', feature)

        cam = feature * weight[:, np.newaxis, np.newaxis]  # [C,H,W]
        cam = np.sum(cam, axis=0)  # [H,W]
        cam = np.maximum(cam, 0)  # ReLU

        # 数值归一化
        cam -= np.min(cam)
        cam /= np.max(cam)
        # resize to 224*224
        cam = cv2.resize(cam, (self.img_size,self.img_size), cv2.INTER_LINEAR)
        return cam


class PGDPatch(ProjectedGradientDescent):
    """
    Apply Masked PGD to image and video inputs,
    where images are assumed to have shape (NHWC)
    and video are assumed to have shape (NFHWC)
    """

    def __init__(self, estimator, **kwargs):
        super().__init__(estimator=estimator, **kwargs)

    def generate(self, x, y=None, **generate_kwargs):
        video_input = generate_kwargs.get("video_input", False)

        if "ymin" in generate_kwargs:
            ymin = generate_kwargs["ymin"]
        else:
            raise ValueError("generate_kwargs did not define 'ymin'")

        if "xmin" in generate_kwargs:
            xmin = generate_kwargs["xmin"]
        else:
            raise ValueError("generate_kwargs did not define 'xmin'")

        assert x.ndim in [
            4,
            5,
        ], "This attack is designed for images (4-dim) and videos (5-dim)"

        # Ava
        channels_mask = generate_kwargs.get(
            "mask", np.ones(x.shape[-3], dtype=np.float32)
        )
        channels = np.where(channels_mask)[0]

        mask = np.zeros(shape=x.shape[1:], dtype=np.float32)
        if "patch_ratio" in generate_kwargs:
            patch_ratio = generate_kwargs["patch_ratio"]
            # Ava
            ymax = ymin + int(x.shape[-2] * patch_ratio ** 0.5)
            xmax = xmin + int(x.shape[-1] * patch_ratio ** 0.5)
            if video_input:
                mask[:, channels, ymin:ymax, xmin:xmax] = 1.0
            else:
                mask[channels, ymin:ymax, xmin:xmax] = 1.0
        elif "patch_height" in generate_kwargs and "patch_width" in generate_kwargs:
            patch_height = generate_kwargs["patch_height"]
            patch_width = generate_kwargs["patch_width"]
            if video_input:
                # Ava
                mask[
                    :, channels, ymin : ymin + patch_height, xmin : xmin + patch_width
                ] = 1.0
            else:
                mask[
                    channels, ymin : ymin + patch_height, xmin : xmin + patch_width
                ] = 1.0
        else:
            raise ValueError(
                "generate_kwargs did not define 'patch_ratio', or it did not define 'patch_height' and 'patch_width'"
            )
        return super().generate(x, y=y, mask=mask)


class GradCAM_model:
    # Adapted with some modification from https://www.pyimagesearch.com/2020/03/09/grad-cam-visualize-class-activation-maps-with-keras-tensorflow-and-deep-learning/
    def __init__(self, model, device, gradcam_layer=None, img_size=224):
        """
        model: pre-softmax layer (logit layer)
        """
        self.model = model
        self.device_ = device
        if not gradcam_layer is None:
            self.layerName = gradcam_layer
        else:
            self.layerName = self.find_target_layer()
        self.grad_cam = GradCAM(self.model, self.layerName, img_size)


    def find_target_layer(self):
        layer_name = None
        for name, m in self.model.named_modules():
            if isinstance(m, nn.Conv2d):
                layer_name = name
        if layer_name is None:
            raise ValueError("Could not find conv2d layer. Cannot apply GradCAM")
        return layer_name


    def compute_heatmap(self, x, classIdx, keep_percent=80):
        x = x.to(self.device_)
        #print('class_index', classIdx)
        cam = self.grad_cam(x, classIdx)  # cam mask

        cam3 = np.expand_dims(cam, axis=2)
        cam3 = np.tile(cam3, [1, 1, 3])

        #cam = np.where(cam3 > np.median(cam3), 1, 0)
        cam = np.where(cam3 > np.percentile(cam3, 100 - keep_percent), 1, 0)
        return cam3, cam


    def overlay_gradCAM(self, img, cam3, cam):
        new_img = cam * img
        new_img = new_img.astype("uint8")

        cam3 = np.uint8(255 * cam3)
        cam3 = cv2.applyColorMap(cam3, cv2.COLORMAP_JET)
        new_img_concat = 0.3 * cam3 + 0.5 * img
        new_img_concat = (new_img_concat * 255.0 / new_img_concat.max()).astype("uint8")

        return new_img, new_img_concat


    def showCAMs(self, img, x, chosen_class, keep_percent):
        plt.imshow(img.astype("uint8"))
        plt.axis('off')
        plt.show()
        cv2.imwrite('0.png', img.astype("uint8")[:, :, ::-1])

        cam3, cam = self.compute_heatmap(x=x.cuda(), classIdx=chosen_class, keep_percent=keep_percent)
        new_img, new_img_concat = self.overlay_gradCAM(img, cam3, cam)
        plt.imshow(new_img)
        plt.axis('off')
        plt.show()
        cv2.imwrite('1.png', new_img.astype("uint8")[:, :, ::-1])

        new_img_concat = cv2.cvtColor(new_img_concat, cv2.COLOR_BGR2RGB)
        plt.imshow(new_img_concat)
        plt.axis('off')
        plt.show()
        cv2.imwrite('2.png', new_img_concat.astype("uint8")[:, :, ::-1])
