import os
from os import path as osp
from PIL import Image
import copy
import multiprocessing
from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec
from skimage.segmentation import mark_boundaries
import cv2

from ace.model_Pytorch import *


def make_model(model_to_run, img_size, labels_path, device, gradcam_layer=None):
    """Make an instance of a model.

    Args:
      model_to_run: a string that describes which model to make.
      labels_path: Path to models line separated class names text file.

    Returns:
      a model instance.

    Raises:
      ValueError: If model name is not valid.
    """
    if model_to_run == 'InceptionV3':
        mymodel = InceptionV3Wrapper_public(labels_path=labels_path, gradcam_layer=gradcam_layer)
    elif model_to_run == 'ResNet':
        mymodel = ResNetWrapper_public(labels_path=labels_path, gradcam_layer=gradcam_layer)
    else:
        mymodel = PytorchModelWrapper_public(model_to_run, img_size, labels_path, device, gradcam_layer=gradcam_layer)
    return mymodel


def load_images_from_files(filenames, max_imgs=500, return_filenames=False,
                           do_shuffle=True, run_parallel=True,
                           shape=(224, 224),
                           num_workers=100,
                           resize=True):
    """Return image arrays from filenames.
    Args:
      filenames: locations of image files.
      max_imgs: maximum number of images from filenames.
      return_filenames: return the succeeded filenames or not
      do_shuffle: before getting max_imgs files, shuffle the names or not
      run_parallel: get images in parallel or not
      shape: desired shape of the image
      num_workers: number of workers in parallelization.
    Returns:
      image arrays and succeeded filenames if return_filenames=True.
    """
    imgs = []
    filenames = filenames[:max_imgs]
    if do_shuffle:
        np.random.shuffle(filenames)
    if return_filenames:
        final_filenames = []
    if run_parallel:
        pool = multiprocessing.Pool(num_workers)
        imgs = pool.map(lambda filename: load_image_from_file(filename, shape, resize), filenames)
        if return_filenames:
            final_filenames = [f for i, f in enumerate(filenames)
                               if imgs[i] is not None]
        imgs = [img for img in imgs if img is not None]
    else:
        for filename in filenames:
            img = load_image_from_file(filename, shape, resize)
            if img is not None:
                imgs.append(img)
                if return_filenames:
                    final_filenames.append(filename)
    if return_filenames:
        return np.array(imgs), final_filenames
    else:
        return np.array(imgs)


def load_image_from_file(filename, shape, resize=True):
    """Given a filename, try to open the file. If failed, return None.
    Args:
        filename: location of the image file
        shape: the shape of the image file to be scaled
    Returns:
        the image if succeeds, None if fails.
    Raises:
        exception if the image was not the right shape.
    """
    if not osp.exists(filename):
        print('Cannot find file: {}'.format(filename))
        return None
    try:
        if resize:
            img = np.array(Image.open(filename).resize(shape, Image.BILINEAR))
        else:
            img = np.array(Image.open(filename))
        if not (len(img.shape) == 3 and img.shape[2] == 3):
            return None
        else:
            return img
    except Exception as e:
        print(f'Error with {filename}: {e}')
        return None


def Norm(img, mean = [0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    n_img = copy.deepcopy(img)
    for i in range(3):
        n_img[:,:,i] = (img[:,:,i]-mean[i])/std[i]
    return n_img


def save_concepts(cd, concepts_dir):
    """Saves discovered concept's images or patches.

    Args:
        cd: The ConceptDiscovery instance the concepts of which we want to save
        concepts_dir: The directory to save the concept images
    """
    for concept in cd.dic['concepts']:
        patches_dir = osp.join(concepts_dir, concept + '_patches')
        images_dir = osp.join(concepts_dir, concept)
        patches = cd.dic[concept]['patches']
        images = cd.dic[concept]['images']
        os.makedirs(patches_dir, exist_ok=True)
        os.makedirs(images_dir, exist_ok=True)
        image_numbers = cd.dic[concept]['image_numbers']
        image_addresses, patch_addresses = [], []
        for i in range(len(images)):
            image_name = '0' * int(np.ceil(2 - np.log10(i + 1))) + '{}_{}'.format(i + 1, image_numbers[i])
            patch_addresses.append(os.path.join(patches_dir, image_name + '.png'))
            image_addresses.append(os.path.join(images_dir, image_name + '.png'))
        save_images(patch_addresses, patches)
        save_images(image_addresses, images)


def save_images(addresses, images):
    """Save images in the addresses.

    Args:
        addresses: The list of addresses to save the images as or the address of the
            directory to save all images in. (list or str)
        images: The list of all images in numpy uint8 format.
    """
    if not isinstance(addresses, list):
        image_addresses = []
        for i, image in enumerate(images):
            image_name = '0' * (3 - int(np.log10(i + 1))) + str(i + 1) + '.png'
            image_addresses.append(os.path.join(addresses, image_name))
        addresses = image_addresses
    assert len(addresses) == len(images), 'Invalid number of addresses'
    for address, image in zip(addresses, images):
        Image.fromarray(image).save(address, format='PNG')


def get_acts_from_images(imgs, model, bottleneck_name, bs=32):
    """Run images in the model to get the activations.
    Args:
    imgs: a list of images
    model: a model instance
    bottleneck_name: bottleneck name to get the activation from
    Returns:
    numpy array of activations.
    """
    imgs = np.float32(imgs) / 255.0
    imgs = np.array([Norm(img) for img in imgs])

    output = []
    for i in range(int(imgs.shape[0] / bs) + 1):
        if imgs[i * bs:(i + 1) * bs].shape[0] > 0:
            output.append(model.run_examples(imgs[i * bs:(i + 1) * bs], bottleneck_name))

    output = np.concatenate(output, 0)
    output = np.asarray(output).squeeze()
    return output


def save_ace_report(cd, accs, scores, address):
    """Saves TCAV scores.

    Saves the average CAV accuracies and average TCAV scores of the concepts
    discovered in ConceptDiscovery instance.

    Args:
      cd: The ConceptDiscovery instance.
      accs: The cav accuracy dictionary returned by cavs method of the
        ConceptDiscovery instance
      scores: The tcav score dictionary returned by tcavs method of the
        ConceptDiscovery instance
      address: The address to save the text file in.
    """
    report = '\n\n\t\t\t ---CAV accuracies---'
    bn = cd.bottleneck
    for concept in cd.dic['concepts']:
        report += '\n' + bn + ':' + concept + ':' + str(np.mean(accs[concept]))
    
    with open(address, 'w') as f:
        f.write(report)
    
    report = '\n\n\t\t\t ---TCAV scores---'
    for concept in cd.dic['concepts']:
        pvalue = cd.do_statistical_testings(scores[concept], scores[cd.random_concept])
        report += '\n{}:{}:{},{}'.format(bn, concept, np.mean(scores[concept]), pvalue)
    
    with open(address, 'a') as f:  # 'a' for appending to the file instead of overwriting
        f.write(report)


def plot_concepts(cd, bn, num=10, address=None, mode='diverse', concepts=None):
    """Plots examples of discovered concepts.

    Args:
        cd: The concept discovery instance
        bn: Bottleneck layer name
        num: Number of images to print out of each concept
        address: If not None, saves the output to the address as a .PNG image
        mode: If 'diverse', it prints one example of each of the target class images
          is coming from. If 'radnom', randomly samples exmples of the concept. If
          'max', prints out the most activating examples of that concept.
        concepts: If None, prints out examples of all discovered concepts.
          Otherwise, it should be either a list of concepts to print out examples of
          or just one concept's name

    Raises:
        ValueError: If the mode is invalid.
    """
    if concepts is None:
        concepts = cd.dic['concepts']
    elif not isinstance(concepts, list) and not isinstance(concepts, tuple):
        concepts = [concepts]
    num_concepts = len(concepts)
    plt.rcParams['figure.figsize'] = num * 2.1, 4.3 * num_concepts
    fig = plt.figure(figsize=(num * 2, 4 * num_concepts))
    outer = gridspec.GridSpec(num_concepts, 1, wspace=0., hspace=0.3)
    for n, concept in enumerate(concepts):
        inner = gridspec.GridSpecFromSubplotSpec(
            2, num, subplot_spec=outer[n], wspace=0, hspace=0.1)
        concept_images = cd.dic[concept]['images']
        concept_patches = cd.dic[concept]['patches']
        concept_image_numbers = cd.dic[concept]['image_numbers']
        if mode == 'max':
            idxs = np.arange(len(concept_images))
        elif mode == 'random':
            idxs = np.random.permutation(np.arange(len(concept_images)))
        elif mode == 'diverse':
            idxs = []
            while True:
                seen = set()
                for idx in range(len(concept_images)):
                    if concept_image_numbers[idx] not in seen and idx not in idxs:
                        seen.add(concept_image_numbers[idx])
                        idxs.append(idx)
                if len(idxs) == len(concept_images):
                    break
        else:
            raise ValueError('Invalid mode!')
        idxs = idxs[:num]
        for i, idx in enumerate(idxs):
            ax = plt.Subplot(fig, inner[i])
            ax.imshow(concept_images[idx])
            ax.set_xticks([])
            ax.set_yticks([])
            if i == int(num / 2):
                ax.set_title(concept)
            ax.grid(False)
            fig.add_subplot(ax)
            ax = plt.Subplot(fig, inner[i + num])
            mask = 1 - (np.mean(concept_patches[idx] == float(cd.average_image_value), -1) == 1)
            image = cd.discovery_images[concept_image_numbers[idx]]
            image = cd.discovery_images[concept_image_numbers[idx]]
            ax.imshow(mark_boundaries(image, mask, color=(1, 1, 0), mode='thick'))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(str(concept_image_numbers[idx]))
            ax.grid(False)
            fig.add_subplot(ax)
    plt.suptitle(bn)
    if address is not None:
        fig.savefig(address + '.png')
        plt.clf()
        plt.close(fig)


def plot_target_match_concepts(cd, address=None, num=1, concepts=None):
    """Plots examples of discovered concepts.

    Args:
        cd: The concept discovery instance
        address: If not None, saves the output to the address as a .PNG image
        num: Number of images to print out of each concept
        concepts: If None, prints out examples of all discovered concepts.
            Otherwise, it should be either a list of concepts to print out examples of
            or just one concept's name

    Raises:
        ValueError: If the mode is invalid.
    """
    if concepts is None:
        concepts = list(cd.center_match.keys())
    elif not isinstance(concepts, list) and not isinstance(concepts, tuple):
        concepts = [concepts]
    
    target_concept = concepts
    num_concepts = len(target_concept)
    plt.rcParams['figure.figsize'] = (num_concepts + 1) * 4.3, 2.1 * num
    fig = plt.figure(figsize=(4 * num_concepts, num * 2,))
    outer = gridspec.GridSpec(num, num_concepts + 1, wspace=0., hspace=0.3)

    color_dict = [(0,1,1),  (0.5,1,0), (1,0,0), (1, 0, 1), (0, 0, 0)]
    image = cd.discovery_images[0]
    if image.dtype == np.uint8:
        image = image / 255.0  # Rescale to [0.0, 1.0] if it's not already
    center_points = []
    concepts, patches, save_concepts_dict, center_points_dict = {}, {}, {}, {}

    for n, concept in enumerate(target_concept):
        index = cd.center_match[concept]
        concept_images = cd.dataset[index]
        concept_patches = cd.patches[index]

        ax = plt.Subplot(fig, outer[n+1])
        concepts[concept] = concept_images
        patches[concept] = concept_patches
        save_concepts_dict[concept] = cd.center_match_vector[concept]
        ax.imshow(concept_images)
        ax.set_xticks([])
        ax.set_yticks([])
        title = 'concept-{}'.format(n+1)
        ax.set_title(title, color=color_dict[n])
        ax.grid(False)
        fig.add_subplot(ax)

        mask = 1 - (np.mean(concept_patches == float(cd.average_image_value), -1) == 1)

        contours, cnt = cv2.findContours(cv2.resize(mask.copy(), (224, 224)).astype(np.uint8),
                                         cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        M = cv2.moments(contours[0])
        if M["m00"] == 0:
            center_x, center_y = 112, 112
        else:
            center_x, center_y = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        cv2.circle(image, (center_x, center_y), 10, color_dict[n], -1)
        center_points.append((center_x, center_y))
        center_points_dict[concept] = (center_x, center_y)

    for startpt in center_points:
        for endpt in center_points:
            if not startpt == endpt:
                cv2.line(image, startpt, endpt, (1, 1, 0), 3)

    ax = plt.Subplot(fig, outer[0])
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title('output')
    ax.grid(False)
    fig.add_subplot(ax)

    if address is not None:
        fig.savefig(address)
        plt.clf()
        plt.close(fig)
    img_dict = {'diff': save_concepts_dict, 'center_point': center_points_dict}
    return img_dict
