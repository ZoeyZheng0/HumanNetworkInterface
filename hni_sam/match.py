'''This script discover concepts given images for each class. 
And store the detected concept and position as node and edge features which can be used to form graphs.
Note: For intra-class contrastive learning, we form positive samples and negative semples for each class (eij)
'''

import sys
import argparse
import os
from os import path as osp
import pickle
import torch
from tqdm import tqdm
import json
import numpy as np

import ace.ace_helpers as ace_helpers
from ace.ace import ConceptDiscovery


def read_centers(concept_dict, working_dir, save_flag):
    center_path = osp.join(working_dir, save_flag, 'centers', 'centers.pth')
    if not osp.exists(center_path):
        print('Start reading centers...')
        center_dict = {}
        os.makedirs(osp.dirname(center_path), exist_ok=True)
        for target_class in tqdm(concept_dict.keys()):
            dct = {}
            target_prior_knowledge_path = osp.join(working_dir, 'output_cam', target_class, 'concepts', 'all_concept_dict.pkl')
            with open(target_prior_knowledge_path, 'rb') as fp: 
                target_prior_knowledge = pickle.load(fp)
                for i in range(len(concept_dict[target_class])):
                    concept_index = concept_dict[target_class][i]
                    key = target_class + '_concept' + str(concept_index) + '_center'
                    dct[concept_index] = target_prior_knowledge[key]
                center_dict[target_class] = dct
        torch.save(center_dict, center_path)
    else:
        center_dict = torch.load(center_path)
    return center_dict


def read_classes(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)
    return data


def main(args):
    concept_dict = read_classes(args.concepts_path)
    center_dict = read_centers(concept_dict, args.working_dir, args.save_flag)
    discover_dict = read_classes(args.labels_path)
    class_list = list(concept_dict.keys())

    if args.dataset == 'train':
        source_dir = osp.join(args.source_dir, 'train')
        mask_dir = osp.join(args.mask_dir, 'train')
    else:
        source_dir = osp.join(args.source_dir, 'val')
        mask_dir = osp.join(args.mask_dir, 'val')
    
    # Initialization of pretrained model
    segments = [[3], [1, 2, 4, 5, 6]]
    mymodel = ace_helpers.make_model(args.model, args.img_size, args.labels_path, torch.device('cuda:0'))
    
    # Match the concept for each class
    for start_cls, target_class in tqdm(enumerate(class_list)):
        if start_cls < args.start_match_class:
            continue

        saved_concept_dict = {}
        saved_concept_file = osp.join(args.working_dir, args.save_flag, args.dataset, 'match_dict', target_class, 'googlenet_diff_acts_with_center.pth')
        if osp.exists(saved_concept_file):
            continue

        print(f'{target_class} start')
        cavs_dir = osp.join(args.working_dir, 'output_cam', target_class, 'cavs')
        cd = ConceptDiscovery(source_dir, mask_dir, cavs_dir,
                                mymodel, target_class, args.bottleneck, segments, args.num_parallel_workers,
                                args.max_imgs, args.min_imgs, random_concept='random_discovery', 
                                dataset_type=args.dataset, discover_dict=discover_dict,
                                sam_ckpt=args.sam_ckpt, val_index_dir=args.val_index_dir)

        # Step 1: Read the image paths
        os.makedirs(osp.dirname(saved_concept_file), exist_ok=True)
        test_imgs, cd.filenames = cd.load_concept_imgs(target_class, args.max_imgs, return_filenames=True)

        for test_img, filename in zip(test_imgs, cd.filenames):
            # Step 2: Create the patches
            cd.create_patches(segments, test_img[np.newaxis, :], [filename])
            if cd.dataset.shape[0] < 4:
                print('not enough patches')
                continue

            # Step 3: Compute activations of patches
            bn_activations = cd._patch_activations(cd.dataset, cd.bottleneck)

            # Step 3: Match the concept            
            img_cls_dct = {}
            for match_class in class_list:
                cd.match_cos_diff(center_dict=center_dict[match_class], activations=bn_activations)
                save_class_name = match_class if match_class == target_class else (target_class + '2' + match_class)
                img_address = os.path.join(args.working_dir, args.save_flag, args.dataset, 'img2vec', target_class, save_class_name + '_detect_img')
                os.makedirs(img_address, exist_ok=True)
                img_dict = ace_helpers.plot_target_match_concepts(cd, osp.join(img_address, osp.basename(filename)))
                img_cls_dct[match_class] = img_dict
            saved_concept_dict[osp.basename(filename).split('.')[0]] = img_cls_dct
        torch.save(saved_concept_dict, saved_concept_file)

        del cd 
        torch.cuda.empty_cache()


def parse_arguments(argv):
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument('--dataset', type=str, default='train')
    parser.add_argument('--source_dir', type=str, default='/path/to/ILSVRC/Data/CLS-LOC')
    parser.add_argument('--mask_dir', type=str, default='/path/to/data/segments')
    parser.add_argument('--val_index_dir', type=str, default='/path/to/data/val_binarymasks/mask')
    parser.add_argument('--working_dir', type=str, default='result')
    parser.add_argument('--save_flag', type=str, default='match_cos_diff')
    parser.add_argument('--num_parallel_workers', type=int, default=0)
    parser.add_argument('--max_imgs', type=int, default=1300)
    parser.add_argument('--min_imgs', type=int, default=40)
    parser.add_argument('--start_match_class', type=int, default=0)

    # Model
    parser.add_argument('--model', type=str, default='GoogleNet')
    parser.add_argument('--bottleneck', type=str, default='feature.16')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--labels_path', type=str, default='configs/vehicle.json')
    parser.add_argument('--concepts_path', type=str, default='configs/vehicle_concepts_corrected.json')
    parser.add_argument('--sam_ckpt', type=str, default='models/swint_only_sam_many2many.pth')

    return parser.parse_args(argv)


if __name__ == '__main__':
    main(parse_arguments(sys.argv[1:]))
