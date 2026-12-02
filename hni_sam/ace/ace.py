from os import path as osp
from semantic_sam import prepare_image, build_semantic_sam, SemanticSamAutomaticMaskGenerator, plot_results
from tqdm import tqdm
import numpy as np
import multiprocessing
import datetime
import sklearn.cluster as cluster
import scipy.stats as stats

from ace.ace_helpers import *
from tcav import cav


class ConceptDiscovery(object):
    """Discovering and testing concepts of a class.

    For a trained network, it first discovers the concepts as areas of the images
    in the class and then calculates the TCAV score of each concept. It is also
    able to transform images from pixel space into concept space.
    """

    def __init__(self,
                source_dir,
                mask_dir,
                cav_dir,
                model,
                target_class,
                bottleneck,
                segments,
                num_workers=20,
                max_imgs=80,
                min_imgs=20,
                num_random_exp=20,
                average_image_value=117,
                channel_mean=True,
                random_concept='random500_0',
                dataset_type='train',
                discover_dict=None,
                sam_ckpt='models/swint_only_sam_many2many.pth',
                val_index_dir=None):
        """Runs concept discovery for a given class in a trained model.

        For a trained model, the ConceptDiscovery class first performs unsupervised
        concept discovery using examples of one of the classes in the network.

        sam_ckpt: path to the Semantic-SAM (Swin-T) checkpoint used to segment images.
        val_index_dir: only used when dataset_type == 'val'; a folder with one
          sub-folder per WordNet ID whose file names (minus '.npy') list the
          validation images of that class.
        """
        self.source_dir = source_dir
        self.mask_dir = mask_dir
        self.cav_dir = cav_dir
        self.model = model
        self.target_class = target_class
        self.bottleneck = bottleneck
        self.segments = segments
        self.num_workers = num_workers
        self.min_imgs = min_imgs
        self.max_imgs = max_imgs
        self.num_random_exp = num_random_exp
        self.average_image_value = average_image_value
        self.channel_mean = channel_mean
        self.random_concept = random_concept
        self.dataset_type = dataset_type
        self.discover_dict = discover_dict
        self.val_index_dir = val_index_dir

        self.image_shape = model.get_image_shape()[:2]
        self.mask_generators = [SemanticSamAutomaticMaskGenerator(build_semantic_sam(
                                model_type='T',
                                ckpt=sam_ckpt),
                                level=seg) for seg in segments]

        self.activation_dir = cav_dir.replace('cavs', 'acts')
        os.makedirs(self.activation_dir, exist_ok=True)
        self.discovery_images = None

    def create_patches(self, segments, discovery_images=None, discovery_images_paths=None):
        """Creates a set of image patches using superpixel methods.

        This method takes in the concept discovery images and transforms it to a
        dataset made of the patches of those images.
        """
        dataset, image_numbers, patches = [], [], []
        if discovery_images_paths is None:
            self.discovery_images, self.filenames = self.load_concept_imgs(self.target_class, self.max_imgs, return_filenames=True)
        else:
            self.discovery_images, self.filenames = discovery_images, discovery_images_paths
        if self.num_workers:
            pool = multiprocessing.Pool(self.num_workers)
            outputs = pool.map(lambda img_p: self._return_superpixels(img_p), self.filenames)
            for fn, sp_outputs in enumerate(outputs):
                for superpixel, patch in zip(sp_outputs[0], sp_outputs[1]):
                    dataset.append(superpixel)
                    patches.append(patch)
                    image_numbers.append(fn)
        else:
            for fn, img_p in tqdm(enumerate(self.filenames)):
                image_superpixels, image_patches = self._return_superpixels(img_p)
                for superpixel, patch in zip(image_superpixels, image_patches):
                    dataset.append(superpixel)
                    patches.append(patch)
                    image_numbers.append(fn)
        self.dataset, self.patches, self.image_numbers = np.array(dataset), np.array(patches), np.array(image_numbers)

    def load_concept_imgs(self, concept, max_imgs=1300, return_filenames=False):
        """Loads all colored images of a concept.

        Args:
        concept: The name of the concept to be loaded
        max_imgs: maximum number of images to be loaded

        Returns:
        Images of the desired concept or class.
        """
        if self.dataset_type == 'train':
            try:
                concept_dir = os.path.join(self.source_dir, concept)
                img_paths = [osp.join(concept_dir, d) for d in sorted(os.listdir(concept_dir))]
            except:
                concept_dir = os.path.join(self.source_dir, self.discover_dict[concept])
                img_paths = [osp.join(concept_dir, d) for d in sorted(os.listdir(concept_dir))]
        elif self.dataset_type == 'val':
            target_masks_dir = osp.join(self.val_index_dir, self.discover_dict[concept])
            img_paths = [osp.join(self.source_dir, d.replace('.npy', '')) for d in sorted(os.listdir(target_masks_dir))]
        # Notice return filenames: can cause read image shape error
        return load_images_from_files(
            img_paths,
            max_imgs=max_imgs,
            return_filenames=return_filenames,
            do_shuffle=False,
            run_parallel=(self.num_workers > 0),
            shape=(self.image_shape),
            num_workers=self.num_workers)

    def generate_masks(self, image_pth):
        file_name = osp.basename(image_pth)
        mask_pth = osp.join(self.mask_dir, self.target_class, file_name.replace('.JPEG', '.npz'))
        os.makedirs(osp.dirname(mask_pth), exist_ok=True)
        original_image, input_image = prepare_image(image_pth=image_pth)

        if not osp.exists(mask_pth):
            segments = []
            for mask_generator in self.mask_generators:
                segment = mask_generator.generate(input_image)
                segment = [s['segmentation'] for s in segment]
                segments.append(segment)
            segments = np.array(segments)
            np.savez_compressed(mask_pth, segments)
        else:
            with np.load(mask_pth, allow_pickle=True) as data:
                segments = data['arr_0']
        return original_image, segments

    def _return_superpixels(self, fn):
        original_image, segments = self.generate_masks(fn)
        unique_masks = []
        for i in range(len(self.segments)):
            param_masks = []
            for mask in segments[i]:
                if np.mean(mask) > 0.001:
                    unique = True
                    for seen_mask in unique_masks:
                        jaccard = np.sum(seen_mask * mask) / np.sum((seen_mask + mask) > 0)
                        if jaccard > 0.5:
                            unique = False
                            break
                    if unique:
                        param_masks.append(mask)
            unique_masks.extend(param_masks)
        superpixels, patches = [], []
        while unique_masks:
            superpixel, patch = self._extract_patch(original_image, unique_masks.pop())
            superpixels.append(superpixel)
            patches.append(patch)
        return superpixels, patches

    def _extract_patch(self, image, mask):
        """Extracts a patch out of an image.

        Args:
        image: The original image
        mask: The binary mask of the patch area

        Returns:
        image_resized: The resized patch such that its boundaries touches the
            image boundaries
        patch: The original patch. Rest of the image is padded with average value
        """
        mask_expanded = np.expand_dims(mask, -1)
        
        patch = (mask_expanded * image + 
                    (1 - mask_expanded) * float(self.average_image_value))

        ones = np.where(mask == 1)
        h1, h2, w1, w2 = ones[0].min(), ones[0].max(), ones[1].min(), ones[1].max()

        try:
            image = Image.fromarray((patch[h1:h2, w1:w2]).astype(np.uint8))
        except:
            try:
                image = Image.fromarray((patch[:, w1:w2]).astype(np.uint8))
            except:
                try:
                    image = Image.fromarray((patch[h1:h2, :]).astype(np.uint8))
                except:
                    image = Image.fromarray((patch).astype(np.uint8))
        
        image_resized = np.array(image.resize(self.image_shape, Image.BILINEAR))
        patch = Image.fromarray((patch).astype(np.uint8))
        patch_resized = np.array(patch.resize(self.image_shape, Image.BILINEAR))
        return image_resized, patch_resized

    def discover_concepts(self, method='KM', activations=None, param_dicts=None):
        """Discovers the frequent occurring concepts in the target class.

        Args:
            method: Clustering method.
            activations: If activations are already calculated. If not calculates
                        them. Must be a dictionary in the form of {'bn':array, ...}
            param_dicts: For instance for Kmeans {'n_clusters':25}. param_dicts can 
                        also be in the format of param_dict where same parameters 
                        are used for all bottlenecks.
        """
        if param_dicts is None:
            param_dicts = {}
        bn_dic = {}
        if activations is None or self.bottleneck not in activations.keys():
            activations = self._patch_activations(self.dataset, self.bottleneck)
        bn_dic['label'], bn_dic['cost'], centers = self._cluster(activations, method, param_dicts)
        concept_number, bn_dic['concepts'] = 0, []
        for i in range(bn_dic['label'].max() + 1):
            label_idxs = np.where(bn_dic['label'] == i)[0]
            if len(label_idxs) > self.min_imgs:
                concept_costs = bn_dic['cost'][label_idxs]
                concept_idxs = label_idxs[np.argsort(concept_costs)[:self.max_imgs]]
                concept_image_numbers = set(self.image_numbers[label_idxs])
                discovery_size = len(self.discovery_images)
                highly_common_concept = len(concept_image_numbers) > 0.05 * len(label_idxs)
                mildly_common_concept = len(concept_image_numbers) > 0.025 * len(label_idxs)
                mildly_populated_concept = len(concept_image_numbers) > 0.25 * discovery_size
                cond2 = mildly_populated_concept and mildly_common_concept
                non_common_concept = len(concept_image_numbers) > 0.01 * len(label_idxs)
                highly_populated_concept = len(concept_image_numbers) > 0.5 * discovery_size
                cond3 = non_common_concept and highly_populated_concept
                if highly_common_concept or cond2 or cond3:
                    concept_number += 1
                    concept = '{}_concept{}'.format(self.target_class, concept_number)
                    bn_dic['concepts'].append(concept)
                    bn_dic[concept] = {
                        'images': self.dataset[concept_idxs],
                        'patches': self.patches[concept_idxs],
                        'image_numbers': self.image_numbers[concept_idxs]
                    }
                    bn_dic[concept + '_center'] = centers[i] # most important, we store the center of all 25 concept
        bn_dic.pop('label', None)
        bn_dic.pop('cost', None)
        self.dic = bn_dic ## The main dictionary of the ConceptDiscovery class.

    def _patch_activations(self, imgs, bottleneck, bs=32, channel_mean=None):
        """Returns activations of a list of imgs.

        Args:
            imgs: List/array of images to calculate the activations of
            bottleneck: Name of the bottleneck layer of the model where activations
                are calculated
            bs: The batch size for calculating activations. (To control computational
                cost)
            channel_mean: If true, the activations are averaged across channel.

        Returns:
            The array of activations
        """
        imgs = np.float32(imgs) / 255.0
        imgs = np.array([Norm(img) for img in imgs])

        if channel_mean is None:
            channel_mean = self.channel_mean
        if self.num_workers:
            pool = multiprocessing.Pool(self.num_workers)
            output = pool.map(
                lambda i: self.model.run_examples(imgs[i * bs:(i + 1) * bs], bottleneck),
                np.arange(int(imgs.shape[0] / bs) + 1))
        else:
            output = []
            for i in range(int(imgs.shape[0] / bs) + 1):
                if imgs[i * bs:(i + 1) * bs].shape[0] > 0:
                    output.append(
                        self.model.run_examples(imgs[i * bs:(i + 1) * bs], bottleneck))
        output = np.concatenate(output, 0)
        if channel_mean and len(output.shape) > 3:
            output = np.mean(output, (1, 2))
        else:
            output = np.reshape(output, [output.shape[0], -1])
        return output

    def _cluster(self, acts, method='KM', param_dict=None):
        """Runs unsupervised clustering algorithm on concept actiavtations.

        Args:
            acts: activation vectors of datapoints points in the bottleneck layer.
                E.g. (number of clusters,) for Kmeans
            method: clustering method. We have:
                'KM': Kmeans Clustering
                'AP': Affinity Propagation
                'SC': Spectral Clustering
                'MS': Mean Shift clustering
                'DB': DBSCAN clustering method
            param_dict: Contains superpixl method's parameters. If an empty dict is
                        given, default parameters are used.

        Returns:
            asg: The cluster assignment label of each data points
            cost: The clustering cost of each data point
            centers: The cluster centers. For methods like Affinity Propagetion
            where they do not return a cluster center or a clustering cost, it
            calculates the medoid as the center  and returns distance to center as
            each data points clustering cost.

        Raises:
            ValueError: if the clustering method is invalid.
        """
        if param_dict is None:
            param_dict = {}
        centers = None
        if method == 'KM':
            n_clusters = param_dict.pop('n_clusters', 25)
            km = cluster.KMeans(n_clusters)
            d = km.fit(acts)
            centers = km.cluster_centers_
            d = np.linalg.norm(np.expand_dims(acts, 1) - np.expand_dims(centers, 0), ord=2, axis=-1)
            asg, cost = np.argmin(d, -1), np.min(d, -1)
        elif method == 'AP':
            damping = param_dict.pop('damping', 0.5)
            ca = cluster.AffinityPropagation(damping)
            ca.fit(acts)
            centers = ca.cluster_centers_
            d = np.linalg.norm(np.expand_dims(acts, 1) - np.expand_dims(centers, 0), ord=2, axis=-1)
            asg, cost = np.argmin(d, -1), np.min(d, -1)
        elif method == 'MS':
            ms = cluster.MeanShift(n_jobs=self.num_workers)
            asg = ms.fit_predict(acts)
        elif method == 'SC':
            n_clusters = param_dict.pop('n_clusters', 25)
            sc = cluster.SpectralClustering(n_clusters=n_clusters, n_jobs=self.num_workers)
            asg = sc.fit_predict(acts)
        elif method == 'DB':
            eps = param_dict.pop('eps', 0.5)
            min_samples = param_dict.pop('min_samples', 20)
            sc = cluster.DBSCAN(eps, min_samples, n_jobs=self.num_workers)
            asg = sc.fit_predict(acts)
        else:
            raise ValueError('Invalid Clustering Method!')
        if centers is None:  ## If clustering returned cluster centers, use medoids
            centers = np.zeros((asg.max() + 1, acts.shape[1]))
            cost = np.zeros(len(acts))
            for cluster_label in range(asg.max() + 1):
                cluster_idxs = np.where(asg == cluster_label)[0]
                cluster_points = acts[cluster_idxs]
                pw_distances = metrics.euclidean_distances(cluster_points)
                centers[cluster_label] = cluster_points[np.argmin(
                    np.sum(pw_distances, -1))]
                cost[cluster_idxs] = np.linalg.norm(
                    acts[cluster_idxs] - np.expand_dims(centers[cluster_label], 0),
                    ord=2,
                    axis=-1)
        return asg, cost, centers

    def cavs(self, min_acc=0., ow=True):
        """Calculates cavs for all discovered concepts.

        This method calculates and saves CAVs for all the discovered concepts
        versus all random concepts in all the bottleneck layers

        Args:
        min_acc: Delete discovered concept if the average ResNet_pytorch accuracy
            of the CAV is less than min_acc
        ow: If True, overwrites an already calcualted cav.

        Returns:
        A dictionary of ResNet_pytorch accuracy of linear boundaries orthogonal
        to cav vectors
        """
        acc = {}
        concepts_to_delete = []
        bn = self.bottleneck

        if self.discovery_images is None:
            self.discovery_images = self.load_concept_imgs(self.target_class, self.max_imgs)

        randoms = ['random500_{}'.format(i) for i in np.arange(self.num_random_exp)]
        for rnd in randoms:
            self.dic[rnd] = []  

        for concept in self.dic['concepts']:
            concept_imgs = self.dic[concept]['images']
            concept_acts = get_acts_from_images(concept_imgs, self.model, bn, bs=32)

            acc[concept] = self._concept_cavs(bn, concept, concept_acts, ow=ow)

            if np.mean(acc[concept]) < min_acc:
                concepts_to_delete.append((bn, concept))

            target_class_acts = get_acts_from_images(self.discovery_images, self.model, bn, bs=32)
            acc[self.target_class] = self._concept_cavs(bn, self.target_class, target_class_acts, ow=ow)

            rnd_acts = self._random_concept_activations(bn, self.random_concept)
            acc[self.random_concept] = self._concept_cavs(bn, self.random_concept, rnd_acts, ow=ow)
        for bn, concept in concepts_to_delete:
            self.delete_concept(bn, concept)
        return acc

    def _concept_cavs(self, bn, concept, activations, randoms=None, ow=True):
        """Calculates CAVs of a concept versus all the random counterparts.

        Args:
        bn: bottleneck layer name
        concept: the concept name
        activations: activations of the concept in the bottleneck layer
        randoms: None if the class random concepts are going to be used
        ow: If true, overwrites the existing CAVs

        Returns:
        A dict of cav accuracies in the form of {'bottleneck layer':
        {'concept name':[list of accuracies], ...}, ...}
        """
        if randoms is None:
            randoms = [
                'random500_{}'.format(i) for i in np.arange(self.num_random_exp)
            ]
        
        if self.num_workers:
            pool = multiprocessing.Pool(20)
            accs = pool.map(
                lambda rnd: self._calculate_cav(concept, rnd, bn, activations, ow),
                randoms)
        else:
            accs = []
            for rnd in randoms:
                accs.append(self._calculate_cav(concept, rnd, bn, activations, ow))
        return accs

    def _calculate_cav(self, c, r, bn, act_c, ow, directory=None):
        """Calculates a single cav for a concept and a one random counterpart.

        Args:
        c: concept name
        r: random concept name
        bn: the layer name
        act_c: activation matrix of the concept in the 'bn' layer
        ow: overwrite if CAV already exists
        directory: to save the generated CAV

        Returns:
        The accuracy of the CAV
        """
        if directory is None:
            directory = self.cav_dir
        
        act_r = self._random_concept_activations(bn, r)
        
        cav_instance = cav.get_or_train_cav([c, r],
                                            bn, {
                                                c: {
                                                    bn: act_c
                                                },
                                                r: {
                                                    bn: act_r
                                                }
                                            },
                                            cav_dir=directory,
                                            overwrite=ow)

        return cav_instance.accuracies['overall']

    def _random_concept_activations(self, bottleneck, random_concept):
        """Wrapper for computing or loading activations of random concepts.

        Takes care of making, caching (if desired) and loading activations.

        Args:
        bottleneck: The bottleneck layer name
        random_concept: Name of the random concept e.g. "random500_0"

        Returns:
        A nested dict in the form of {concept:{bottleneck:activation}}
        """
        rnd_acts_path = osp.join(self.activation_dir, 'acts_{}_{}'.format(random_concept, bottleneck))
        if not osp.exists(rnd_acts_path):
            rnd_imgs = self.load_concept_imgs(random_concept, self.max_imgs)
            acts = get_acts_from_images(rnd_imgs, self.model, bottleneck, bs=32)
            with open(rnd_acts_path, 'wb') as f:
                np.save(f, acts, allow_pickle=False)
            del acts
            del rnd_imgs
        return np.load(rnd_acts_path, allow_pickle=False).squeeze()

    def tcavs(self, test=False, sort=True, tcav_score_images=None):
        """Calculates TCAV scores for all discovered concepts and sorts concepts.

        This method calculates TCAV scores of all the discovered concepts for
        the target class using all the calculated cavs. It later sorts concepts
        based on their TCAV scores.

        Args:
        test: If true, perform statistical testing and removes concepts that don't
            pass
        sort: If true, it will sort concepts in each bottleneck layers based on
            average TCAV score of the concept.
        tcav_score_images: Target class images used for calculating tcav scores.
            If None, the target class source directory images are used.

        Returns:
        A dictionary of the form {'bottleneck layer':{'concept name':
        [list of tcav scores], ...}, ...} containing TCAV scores.
        """

        tcav_scores = {}
        randoms = ['random500_{}'.format(i) for i in np.arange(self.num_random_exp)]
        if tcav_score_images is None:  # Load target class images if not given
            raw_imgs = self.load_concept_imgs(self.target_class, 2 * self.max_imgs)
            tcav_score_images = raw_imgs[-self.max_imgs:]
        gradients = self._return_gradients(tcav_score_images)
        bn = self.bottleneck
        for concept in self.dic['concepts'] + [self.random_concept]:
            def t_func(rnd):
                return self._tcav_score(bn, concept, rnd, gradients)

            if self.num_workers:
                pool = multiprocessing.Pool(self.num_workers)
                tcav_scores[concept] = pool.map(lambda rnd: t_func(rnd), randoms)
            else:
                tcav_scores[concept] = [t_func(rnd) for rnd in randoms]

        if test:
            self.test_and_remove_concepts(tcav_scores)
        if sort:
            self._sort_concepts(tcav_scores)
        return tcav_scores

    def _return_gradients(self, images):
        """For the given images calculates the gradient tensors.

        Args:
        images: Images for which we want to calculate gradients.

        Returns:
        A dictionary of images gradients in all bottleneck layers.
        """

        gradients = {}
        class_id = self.model.label_to_id(self.target_class)
        bn = self.bottleneck
        bn_grads = np.zeros((len(images), np.prod(self.model.run_examples(np.zeros((1, self.image_shape[0], self.image_shape[1], 3)), bn).shape[1:])))
        for i, image in enumerate(images):
            bn_grads[i] = self.model.get_gradient(None, [class_id], bn, image).reshape(-1)
        gradients[bn] = bn_grads
        return gradients

    def _tcav_score(self, bn, concept, rnd, gradients):
        """Calculates and returns the TCAV score of a concept.

        Args:
        bn: bottleneck layer
        concept: concept name
        rnd: random counterpart
        gradients: Dict of gradients of tcav_score_images

        Returns:
        TCAV score of the concept with respect to the given random counterpart
        """
        vector = self.load_cav_direction(concept, rnd, bn)
        prod = np.sum(gradients[bn] * vector, -1)
        return np.mean(prod < 0)

    def load_cav_direction(self, c, r, bn, directory=None):
        """Loads an already computed cav.

        Args:
        c: concept name
        r: random concept name
        bn: bottleneck layer
        directory: where CAV is saved

        Returns:
        The cav instance
        """
        if directory is None:
            directory = self.cav_dir
        cav_key = cav.CAV.cav_key([c, r], bn, 'linear', .01)
        cav_path = osp.join(self.cav_dir, cav_key.replace('/', '.') + '.pkl')
        vector = cav.CAV.load_cav(cav_path).cavs[0]
        return np.expand_dims(vector, 0) / np.linalg.norm(vector, ord=2)

    def _sort_concepts(self, scores):
        """Sorts concepts based on their TCAV scores.

        Args:
        scores: TCAV scores for concepts.
        """
        tcavs = []
        for concept in self.dic['concepts']:
            tcavs.append(np.mean(scores[concept]))
        concepts = []
        for idx in np.argsort(tcavs)[::-1]:
            concepts.append(self.dic['concepts'][idx])
        self.dic['concepts'] = concepts

    def do_statistical_testings(self, i_ups_concept, i_ups_random):
        """Conducts ttest to compare two set of samples.

        In particular, if the means of the two samples are staistically different.

        Args:
        i_ups_concept: samples of TCAV scores for concept vs. randoms
        i_ups_random: samples of TCAV scores for random vs. randoms

        Returns:
        p value
        """
        min_len = min(len(i_ups_concept), len(i_ups_random))
        _, p = stats.ttest_rel(i_ups_concept[:min_len], i_ups_random[:min_len])
        return p

    def test_and_remove_concepts(self, tcav_scores):
        """Performs statistical testing for all discovered concepts.

        Using TCAV socres of the discovered concepts versurs the random_counterpart
        concept, performs statistical testing and removes concepts that do not pass

        Args:
        tcav_scores: Calculated dicationary of tcav scores of all concepts
        """
        concepts_to_delete = []
        bn = self.bottleneck
        for concept in self.dic['concepts']:
            pvalue = self.do_statistical_testings(
                tcav_scores[concept], tcav_scores[self.random_concept]
            )
            print(pvalue)
            if pvalue > 0.01:
                concepts_to_delete.append(concept)
        for concept in concepts_to_delete:
            self.delete_concept(concept)

    def delete_concept(self, concept):
        """Removes a discovered concepts if it's not already removed.

        Args:
        bn: Bottleneck layer where the concepts is discovered.
        concept: concept name
        """
        print("\n\n\n is this ever get called \n\n\n")
        self.dic.pop(concept, None)
        if concept in self.dic['concepts']:
            self.dic['concepts'].pop(self.dic['concepts'].index(concept))

    def match_cos_diff(self, center_dict, activations=None): 
        # Step 0: Preprocess
        if activations is None: 
            bn_activations = self._patch_activations(self.dataset, self.bottleneck)
        else:
            bn_activations = activations

        center_match = {}
        center_match_vector = {}
        '''log the error'''
        center_match_error = {}

        used_concept_index = []
        for con_index in center_dict.keys(): 
            center_value = center_dict[con_index]
            err = self.my_cos_similarity(bn_activations, center_value)
            error_list = list(np.argsort(err)[::-1]) 
            img_index = error_list[0]
            center_match[str(con_index)] = img_index
            center_match_vector[str(con_index)] = center_value - bn_activations[img_index]
            center_match_error[str(con_index)] = err[img_index]
        self.center_match = center_match
        self.center_match_vector = center_match_vector
        self.center_match_error = center_match_error

    def my_cos_similarity(self, patches, center):
        squared_patches = np.square(patches)
        sumed_patches = np.sum(squared_patches, 1)
        root_patches = np.sqrt(sumed_patches)

        sumed_center = np.sum(np.square(center))
        root_center = np.sqrt(sumed_center)

        numerator = np.matmul(patches, center)
        denominator = root_patches * root_center
        cosine_list = np.true_divide(numerator, denominator)
        return cosine_list
