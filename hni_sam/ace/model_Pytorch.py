import argparse
import os
from numpy import imag
import torchvision.models as models
import torch
import torch.nn as nn
import torch.utils.data
import numpy as np
from ace.gradcam_pytorch import GradCAM_model
import torch.nn.functional as F
import json
from ace.model import Xception, GoogleNet, create_model


class Gradient(object):

    def __init__(self, net, layer_name):
        self.net = net
        self.layer_name = layer_name
        self.feature = None
        self.gradient = None
        self.net.eval()
        self.handlers = []
        self._register_hook()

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
        return gradient



class PytorchModelWrapper_public():
    def __init__(self, model_to_run, img_size, labels_path, device, gradcam_layer=None):
        if model_to_run == 'InceptionV3':
            self.model = models.inception_v3(pretrained=True)
        elif model_to_run == 'GoogleNet':
            self.model = create_model('googlenet', pretrained=True, n_class = 23)
        elif model_to_run == 'ResNet152':
            self.model = models.resnet152(pretrained=True)
        elif model_to_run == 'ResNeXt-50-32x4d':
            self.model = models.resnext50_32x4d(pretrained=True)
        elif model_to_run == 'ResNeXt-101-32x8d':
            self.model = models.resnext101_32x8d(pretrained=True)
        elif model_to_run == 'Wide_ResNet-101-2':
            self.model = models.wide_resnet101_2(pretrained=True)
        elif model_to_run == 'Wide_ResNet-50-2':
            self.model = models.wide_resnet50_2(pretrained=True)
        elif model_to_run == 'EfficientNet-B7':
            self.model = models.efficientnet_b7(pretrained=True)
        elif model_to_run == 'regnet_x_32gf':
            self.model = models.regnet_x_32gf(pretrained=True)
        elif model_to_run == 'regnet_y_32gf':
            self.model = models.regnet_y_32gf(pretrained=True)
        elif model_to_run == 'Xception':
            import timm
            self.model = timm.create_model('xception', pretrained=True)
        self.device_ = device
        self.model.to(self.device_)
        self.model.eval()
        self.last_conv_layer = self.find_target_layer()
        self.find_layer_idx()
        self.img_size = img_size
        if not gradcam_layer is None:
            self.gradcam_layer = gradcam_layer
        else:
            self.gradcam_layer = self.find_target_layer()
        self.gradCAM_model = GradCAM_model(self.model, self.device_, gradcam_layer=self.gradcam_layer)
        with open(labels_path, 'r') as f:
            self.discover_class_dict = json.load(f)
        self.labels = {name: i for i, name in enumerate(list(self.discover_class_dict.keys()))}


    def preprocess_single_img(self, img):
      x = np.ascontiguousarray(np.transpose(img, (2, 0, 1)))  # channel first
      x = x[np.newaxis, ...]
      x = torch.tensor(x, requires_grad=True, dtype=torch.float32)
      return x


    def preprocess_imgs(self, imgs):
      x = np.ascontiguousarray(np.transpose(imgs, (0, 3, 1, 2)))  # channel first
      x = torch.tensor(x, requires_grad=True, dtype=torch.float32)
      return x


    def get_image_shape(self):
      return (self.img_size,self.img_size)


    def find_target_layer(self):
      layer_name = None
      for name, m in self.model.named_modules():
          if isinstance(m, nn.Conv2d):
              layer_name = name
      if layer_name is None:
          raise ValueError("Could not find conv2d layer. Cannot apply GradCAM")
      return layer_name



    def run_examples(self, images, BOTTLENECK_LAYER):
      if len(images.shape) == 4:
          images = self.preprocess_imgs(images)
      else:
          images = self.preprocess_single_img(images)

      features = []

      def hook(module, input, output):
          features.append(output.clone().detach())

      if BOTTLENECK_LAYER == 'fc':
          handle = self.model.fc.register_forward_hook(hook)
      else:
          handle = self.layers[self.target_layer_idx[BOTTLENECK_LAYER]].register_forward_hook(hook)
      
      y = self.model(images.to(self.device_))
      handle.remove()
      output = features[0].cpu().data.numpy()
      if len(output.shape) == 4:
          output = np.transpose(output, (0, 2, 3, 1))

      return output


    def label_to_id(self, CLASS_NAME):
      return int(self.labels[CLASS_NAME.replace(' ', '_')])


    def get_gradient(self, activations, CLASS_ID, BOTTLENECK_LAYER, x):
      if len(x.shape) == 4:
          x = self.preprocess_imgs(x)
      else:
          x = self.preprocess_single_img(x)

      compute_gradient = Gradient(self.model, BOTTLENECK_LAYER)
      x = x.to(self.device_)
      gradient = compute_gradient(x, CLASS_ID)
      return -1*np.transpose(gradient, (1, 2, 0))


    def find_layer_idx(self):
      self.layers = {}
      self.target_layer_idx = {}
      for idx, (name, module) in enumerate(self.model.named_modules()):
          self.target_layer_idx[name] = idx
          self.layers[idx] = module


    def get_linears(self, x):
      linear_result = self.run_examples(x, 'fc')
      return linear_result

    def get_preds(self, img):
        with torch.no_grad():
            if len(img.shape) == 2:
                img = np.tile(img, [3, 1, 1])
            if img.shape[0] == 3:
                img = np.transpose(img, (1, 2, 0))
            x = np.float32(img.copy().transpose(2, 0, 1)) / 255
            x = np.ascontiguousarray(x)
            x = x[np.newaxis, ...]
            x = torch.tensor(x, requires_grad=True)
            try:
                preds = self.model(x)
            except:
                preds = self.model(x.to(self.device_))
            preds = F.softmax(preds)
            return img, x, preds


if __name__ == "__main__":
    ResNetWrapper_public()