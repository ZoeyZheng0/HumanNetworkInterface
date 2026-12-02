"""
For each class, extract the concept and store them in corresponding folder
"""

import sys
import argparse
import torch  
from tqdm import tqdm
import json
import os
from os import path as osp
import pickle

import ace.ace_helpers as ace_helpers
from ace.ace import ConceptDiscovery


def read_classes(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)
    return list(data.keys())


def create_paths(cls, folder_name, args):
    cls_dir = osp.join(args.working_dir, folder_name,'output_cam', cls)
    discovered_concepts_dir = osp.join(cls_dir, 'concepts')
    image_dir = osp.join(cls_dir, 'images')
    cavs_dir = osp.join(cls_dir, 'cavs')
    result_dir = osp.join(args.working_dir, folder_name, 'concept_visualization')
    os.makedirs(discovered_concepts_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(cavs_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)
    cluster_save_path = osp.join(discovered_concepts_dir, 'all_concept_dict.pkl')
    return discovered_concepts_dir, image_dir, cavs_dir, cluster_save_path, result_dir


def main(args):
    segments = [[3], [1, 2, 4, 5, 6]]
    classes = read_classes(args.labels_path)
    folder_name = f'{args.model}_segment{len(segments)}_cluster{args.n_clusters}_img{args.max_imgs}/{args.bottleneck}'

    # Initialization of pretrained model
    mymodel = ace_helpers.make_model(args.model, args.img_size, args.labels_path, torch.device('cuda:0'))
    
    for start_cls, cls in tqdm(enumerate(classes)):
        if start_cls < args.start_disc_class:
            continue
        print(f'Start discovering concept of {cls}...')
        discovered_concepts_dir, image_dir, cavs_dir, cluster_save_path, result_dir = create_paths(cls, folder_name, args)
        cd = ConceptDiscovery(args.source_dir, args.mask_dir, cavs_dir,
                                mymodel, cls, args.bottleneck, segments, args.num_parallel_workers,
                                args.max_imgs, args.min_imgs, sam_ckpt=args.sam_ckpt)

        if not osp.exists(cluster_save_path):
            # Step 1: Create the patches
            print('Creating the dataset of image patches')
            cd.create_patches(segments)
            ace_helpers.save_images(image_dir, cd.discovery_images)

            # Step 2: Cluster the concept
            print(f'Discovering concepts')
            cd.discover_concepts(method='KM', param_dicts={'n_clusters': args.n_clusters})
            with open(cluster_save_path, 'wb') as f:
                pickle.dump(cd.dic, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            del cd.dataset  # Free memory
            del cd.patches
            del cd.image_numbers

        else:
            with open(cluster_save_path, 'rb') as f:
                cd.dic = pickle.load(f)
        ace_helpers.save_concepts(cd, discovered_concepts_dir)
        
        # Step 3: Calculating CAVs and TCAV scores
        print(f'Calculating CAVs and TCAV scores of {cls}')
        cav_accuraciess = cd.cavs(min_acc=-1*float('inf'))
        scores = cd.tcavs(test=False)
        ace_helpers.save_ace_report(cd, cav_accuraciess, scores, osp.join(cavs_dir, 'ace_results.txt'))
        if args.use_TCAV:
                cd.test_and_remove_concepts(scores)

        # Step 4: Plot examples of discovered concepts
        print(f'Plotting examples of discovered concepts of {cls}')
        ace_helpers.plot_concepts(cd, cd.bottleneck, address=osp.join(result_dir, cls))

        del cd 
        torch.cuda.empty_cache()


def parse_arguments(argv):
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument('--source_dir', type=str, default='/path/to/data/200')
    parser.add_argument('--mask_dir', type=str, default='/path/to/data/segments/train')
    parser.add_argument('--working_dir', type=str, default='result')
    parser.add_argument('--num_parallel_workers', type=int, default=0)
    parser.add_argument('--start_disc_class', type=int, default=0)

    # Model
    parser.add_argument('--model', type=str, default='GoogleNet')
    parser.add_argument('--bottleneck', type=str, default='feature.16')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--labels_path', type=str, default='configs/vehicle.json')
    parser.add_argument('--sam_ckpt', type=str, default='models/swint_only_sam_many2many.pth')

    # Cluster
    parser.add_argument('--n_clusters', type=int, default=25)
    parser.add_argument('--max_imgs', type=int, default=80)
    parser.add_argument('--min_imgs', type=int, default=30)

    # TCAV
    parser.add_argument('--use_TCAV', type=bool, default=False)

    return parser.parse_args(argv)


if __name__ == '__main__':
    main(parse_arguments(sys.argv[1:]))
