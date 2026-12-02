'''
This script trains the graph reasoning network (GRN) on the detected concepts
'''

import argparse
import shutil
from torch.nn import Linear, Parameter
from mpl_toolkits.axes_grid1 import host_subplot
from torch_geometric.utils import add_self_loops
from torch_geometric.nn import MessagePassing
from matplotlib import pyplot as plt
import os
from torch_geometric.data import Data
import numpy as np
import random
from torch_geometric.data import InMemoryDataset
import torch.nn as nn
from torch_geometric.data import DataLoader
import torch.nn.functional as F
import torch
from torch.utils.data import random_split
from image_folder import make_dataset
import logging
from os import path as osp
import json


parser = argparse.ArgumentParser(description='Train the graph reasoning network on the matched concepts.')
parser.add_argument('--labels_path', type=str, default='configs/vehicle.json')
parser.add_argument('--concepts_path', type=str, default=None,
                    help='defaults to <labels_path>_concepts_corrected.json')
parser.add_argument('--match_dir', type=str,
                    default='result/GoogleNet_segment2_cluster25_img200/feature.16/match_cos_diff_4con',
                    help='output folder of match.py, i.e. <working_dir>/<save_flag>')
parser.add_argument('--lr', type=float, default=0.0001)
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--load_ck', type=int, default=0, help='resume from the checkpoint of this epoch')
parser.add_argument('--recreate_dataset', action='store_true', help='rebuild the cached graph datasets')
parser.add_argument('--log_file', type=str, default='train_grn.log')
args = parser.parse_args()

logging.basicConfig(filename=args.log_file,
                            filemode='w',
                            format='%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s',
                            datefmt='%D:%H:%M:%S',
                            level=logging.INFO)

num_feature = 1024
seed = 0
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True


def read_classes(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)
    return data


labels_path = args.labels_path
concepts_path = args.concepts_path or labels_path.replace('.json', '_concepts_corrected.json')
train_root = osp.join(args.match_dir, 'train')
test_root = osp.join(args.match_dir, 'val')
general_concept_train = osp.join(train_root, 'match_dict')
general_concept_val = osp.join(test_root, 'match_dict')

discover_class_dict = read_classes(labels_path)
concept_dict = read_classes(concepts_path)
class_list = list(discover_class_dict.keys())
test_class_list = class_list

recreate_dataset = args.recreate_dataset
load_ck = args.load_ck
lr = args.lr
general_node_num = 4  # concept nodes per class graph
num_edges = general_node_num * (general_node_num - 1)  # fully connected, no self-loops
batch_size = args.batch_size

name = f'general{general_node_num}'
train_name = train_root.split('/')[-2]+"_class_"+str(len(class_list))+"_lr_"+str(lr)+'_'+str(name)
test_name = test_root.split('/')[-2]+"_class_"+str(len(class_list))+"_lr_"+str(lr)+'_'+str(name)
train_dataset_root = os.path.join(train_root.replace('img2vec', 'train_%s' % train_name), 'vec2graph')
save_root = train_dataset_root.replace('vec2graph', 'model_test_%s' % (test_name))


'''dataset class'''
class VR_graph(InMemoryDataset):
    def __init__(self, root, general_root, train_class_list, train_name, transform=None, pre_transform=None,):
        self.train_class_list = train_class_list
        self.root = root
        self.general_root = general_root
        self.train_name = train_name

        super(VR_graph, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        
    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return [os.path.join(self.root.replace('img2vec', 'train_%s' % self.train_name), 'vec2graph', 'GNN_%s.dataset' % self.train_name)]

    def download(self):
        pass
    '''useful for utils'''
    
    def read(self, fp):
        file_name = 'googlenet_diff_acts_with_center.pth'
        diff_path = os.path.join(fp, file_name)
        logging.info(f'load {diff_path}')
        diff = torch.load(diff_path)
        return diff

    def _get_class_eij(self, cls):
        """for each img, concat all 3 potential class into x, edge, edge_attr, y use img label"""
        '''fill in our wanted node'''
        graph_data_list = []
        cate = self.train_class_list[cls]

        cell_graph_dict = {object: None for object in self.train_class_list}
        cell_edge_dict = {object: None for object in self.train_class_list}
        
        diff1 = self.read(os.path.join(self.general_root, cate))
        for fp in list(diff1.keys()):
            fname = osp.basename(fp).split('.')[0]
            diff1[fname] = diff1.pop(fp)
        img_id_list = list(diff1.keys())
        print(f'{cls}: {len(img_id_list)} images')
        for img_id in img_id_list:
            for i, match_cls in enumerate(discover_class_dict.keys()):
                graph = {}
                center_points = []
                for j in range(general_node_num):
                    general_diff, general_center = diff1[img_id][match_cls]['diff'][str(concept_dict[match_cls][j])], diff1[img_id][match_cls]['center_point'][str(concept_dict[match_cls][j])]
                    graph[j] = general_diff
                    center_points.append(general_center)
                '''x, y'''
                x = torch.ones((len(graph), num_feature))  # (4, 1024)
                for n, vec in enumerate(graph.values()):
                     x[n] = torch.FloatTensor(vec)
                # label of each category
                y = torch.FloatTensor([cls])
                '''edge_index'''
                source_nodes = []
                target_nodes = []
                start_choice = [n for n in range(len(graph))]
                for startpt in start_choice:
                     # do not set loop
                    end_choice = start_choice.copy()
                    end_choice.remove(startpt)
                    for endpt in end_choice:
                        source_nodes.append(startpt)
                        target_nodes.append(endpt)
                edge = torch.tensor(
                    [source_nodes, target_nodes], dtype=torch.long)
                '''edge_feature'''
                '''1 edge feature extraction'''
                edge_feature = {}
                # general_center = list(general_center.values())[0]
                for i, startpt in enumerate(center_points):
                    edge_feature[i] = {}
                    for j, endpt in enumerate(center_points):
                        if not startpt == endpt:
                            edge_feature[i][j] = tuple(np.concatenate((np.array(startpt), np.array(endpt))) / 224)
                e_all = torch.zeros(
                        (len(edge_feature), len(edge_feature), 4))  # (4, 4, 4)
                for startpt, startpt_values in edge_feature.items():
                    for endpt, endpt_values in startpt_values.items():
                        e_all[startpt][endpt] = torch.tensor(
                                endpt_values)
                '''2 get edge_feature form edge_index'''
                e = []
                for index, source_p in enumerate(source_nodes):
                    target_p = target_nodes[index]
                    e.append(np.array(e_all[source_p][target_p]))
                e = torch.Tensor(e)
                cell_graph_dict[match_cls] = x  # store in a dict
                cell_edge_dict[match_cls] = e
            data = Data(x=torch.stack([cell_graph_dict[object] for object in self.train_class_list], 1),  # (num_nodes, num_classes, 1024)
                                edge_attr=torch.stack(
                                    [cell_edge_dict[object] for object in self.train_class_list], 1),
                                edge_index=edge, y=y)
            graph_data_list.append(data)
        return graph_data_list  
        
    def process(self):
        graph_data_list = []
        for label in range(len(self.train_class_list)):
            data = self._get_class_eij(label)
            graph_data_list += data
        logging.info(len(graph_data_list))
        data, slices = self.collate(graph_data_list)
        
        os.makedirs(osp.dirname(self.processed_paths[0]), exist_ok=True)
        torch.save((data, slices), self.processed_paths[0])


class VR_graph_compute_class_mean_vector_all(InMemoryDataset):
    def __init__(self, root, potential_class, transform=None, pre_transform=None):
        self.potential_class = potential_class
        super(VR_graph_compute_class_mean_vector_all, self).__init__(
            root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        self.root = root

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return_path = os.path.join(self.root.replace(
            'img2vec', 'vec2graph'), self.potential_class + '_g2v.dataset')
        return [return_path]

    def download(self):
        pass
    '''useful for utils'''

    def read_txt(self, path):
        f = open(path, 'r')
        b = f.read()
        pos_graph = eval(b)
        f.close()
        return pos_graph

    def choose_graph(self, list_mix):
        while 1:
            pos_graph_path = random.choice(list_mix)
            if '_graph.' in pos_graph_path:
                return pos_graph_path
    '''process for contrastive loss'''

    def process(self):
        data_list = []
        source_root = self.root
        class_path = source_root + '/' + \
            self.potential_class.replace(
                '_Object', '2Object') + '_detect_graph'
        class_g_path = make_dataset(class_path)
        """Yields pair data"""

        positive = True
        for index, graph_path in enumerate(class_g_path):
            if '_graph.' in graph_path:
                class_1_graph_1 = self.read_txt(graph_path)
                class_1_x_1 = torch.ones(
                    (len(class_1_graph_1), num_feature))  # (4, 512)
                for n, vec in enumerate(class_1_graph_1.values()):
                    class_1_x_1[n] = torch.LongTensor(vec)
                # this is just a place holder, will correct later
                class_1_y_1 = torch.FloatTensor([1])
                source_nodes = []
                target_nodes = []
                start_choice = [n for n in range(len(class_1_graph_1))]
                for startpt in start_choice:
                    # do not set loop
                    end_choice = start_choice.copy()
                    end_choice.remove(startpt)
                    for endpt in end_choice:
                        source_nodes.append(startpt)
                        target_nodes.append(endpt)
                class_1_edge_index_1 = torch.tensor(
                    [source_nodes, target_nodes], dtype=torch.long)

                '''edge_feature'''
                '''1 edge feature extraction'''
                edge_path = graph_path.replace('_graph.', '_edge.')
                edge_feature = self.read_txt(edge_path)
                e_all = torch.zeros(
                    (len(edge_feature), len(edge_feature), 4))  # (4, 4, 4)
                for startpt, startpt_values in edge_feature.items():
                    for endpt, endpt_values in startpt_values.items():
                        e_all[startpt][endpt] = torch.tensor(endpt_values)
                '''2 get edge_feature form edge_index'''
                e = []
                for index, source_p in enumerate(source_nodes):
                    target_p = target_nodes[index]
                    e.append(np.array(e_all[source_p][target_p]))
                e = torch.Tensor(e)
                class_1_data_1 = Data(
                    x=class_1_x_1, edge_attr=e, edge_index=class_1_edge_index_1, y=class_1_y_1)

                data_list.append(class_1_data_1)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


'''Graph model class'''
class MyGCNConv_eij_adap_batch(MessagePassing):
    def __init__(self, in_channels, out_channels, in_edge_features, out_edge_features, device='cuda:0'):
        # "Add" aggregation (Step 5).
        super(MyGCNConv_eij_adap_batch, self).__init__(aggr='add')
        self.lin = torch.nn.Linear(in_channels, out_channels)
        self.lin_edge = torch.nn.Linear(in_edge_features, out_edge_features)
        self.bn_edge = torch.nn.BatchNorm1d(out_edge_features)
        self.lin_message = torch.nn.Linear(
            out_channels + out_edge_features, out_channels)
        self.device = device

    def forward(self, x, edge_attr, edge_index, eij, self_eij, batch_size, First=False):
        # x has shape [N, in_channels]
        # edge_index has shape [2, E]

        # Step 1: Add self-loops to the adjacency matrix.
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        if First:
            edge_attr = torch.cat((edge_attr, torch.zeros(
                (batch_size * self_eij.shape[0], 4)).to(self.device)))  # same as add_self_loop
        # Step 2: Linearly transform node feature matrix.
        x = self.lin(x)
        edge_attr = self.lin_edge(edge_attr)
        edge_attr = self.bn_edge(edge_attr)

        # Step 4-5: Start propagating messages.
        return edge_attr, self.propagate(edge_index, x=x, norm=torch.cat((eij.repeat(batch_size), self_eij.repeat(batch_size))), edge_attr=edge_attr)

    def message(self, x_j, norm, edge_attr):
        # logging.debug(x_j.shape)
        # logging.debug(norm.view(-1, 1).shape)
        # Step 4: Normalize node features.
        # use eij first and only on the node feature
        after_eij = norm.view(-1, 1) * x_j
        # then concate the edgefeature as input
        all_feature = torch.cat((after_eij, edge_attr), dim=1)
        return self.lin_message(all_feature)


class MyGCNNet_shareW_adap_batch(torch.nn.Module):
    def __init__(self, num_feature, train_class_list):
        self.train_class_list = train_class_list
        super(MyGCNNet_shareW_adap_batch, self).__init__()
        num_features = num_feature  # change when dataset change
        dim = 1024
        edge_features = 4
        dim_edge_features = 10

        '''GCN_eij'''
        for i in range(len(self.train_class_list)):
            # one learnable weight per directed edge and per self-loop
            setattr(self, 'eij_'+str(i), Parameter(torch.Tensor(num_edges)))
            torch.nn.init.normal(getattr(self, 'eij_'+str(i)), mean=0, std=1)

            setattr(self, 'self_eij_'+str(i), Parameter(torch.Tensor(general_node_num)))
            torch.nn.init.normal(
                getattr(self, 'self_eij_'+str(i)), mean=0, std=1)

        self.conv1 = MyGCNConv_eij_adap_batch(num_features, dim, edge_features, dim_edge_features)
        self.bn1 = torch.nn.BatchNorm1d(dim)  # only do on edge feature

        self.fc1 = Linear((dim * general_node_num + dim_edge_features * num_edges) * len(self.train_class_list), dim*2)
        self.fc2 = Linear(dim * 2, dim)
        self.fc3 = Linear(dim, len(self.train_class_list))

        self.weight1 = torch.randn(1, device = 'cuda:0', dtype=torch.float32)
        self.weight2 = torch.randn(1, device = 'cuda:0', dtype=torch.float32)

    def forward_eij(self, x, edge_attr, edge_index, batch, idx_eij):
        '''both x and edge_attr been updated'''
        eij = getattr(self, 'eij_'+str(idx_eij))
        self_eij = getattr(self, 'self_eij_'+str(idx_eij))
        edge_attr, x = self.conv1(x, edge_attr, edge_index, eij, self_eij, self.batch_size, First=True)
        x = F.relu(x)
        x = self.bn1(x)
        # logging.info(x.shape)
        '''add a normalization'''
        '''use concatenete for both x and edge feature'''
        x = x.view(int(batch.max().item() + 1), -
                   1)  # (Num of graph, feature_dim * Num of node) (batchsize, 128)
        # logging.info(x.shape)
        edge_attr = edge_attr[0: edge_index.shape[-1]
                              ].view(int(batch.max().item() + 1), -1)
        # (Num of graph, 128+60)
        graph_vector = torch.cat((x, edge_attr), dim=1)
        graph_vector = F.normalize(graph_vector, p=2, dim=1)
        return graph_vector
    
    def forward(self, x):  # adjust more layers
        x = F.prelu(self.fc1(x), self.weight1)
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.prelu(self.fc2(x), self.weight2)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.fc3(x)
        return x, F.log_softmax(x, dim=-1)
    

'''util functions'''
def reshape_and_split_tensor(tensor, n_splits):
    """Reshape and split a 2D tensor along the last dimension.

    Args:
      tensor: a [num_examples, feature_dim] tensor.  num_examples must be a
        multiple of `n_splits`.
      n_splits: int, number of splits to split the tensor into.

    Returns:
      return left and right
    """
    feature_dim = list(tensor.size())[-1]
    # feature dim must be known, otherwise you can provide that as an input
    assert isinstance(feature_dim, int)
    tensor_after = torch.reshape(tensor, (-1, feature_dim * n_splits))
    return torch.split(tensor_after, feature_dim, dim=1)


def plot_acc_loss(loss_log_package):
    train_loss = loss_log_package['train_loss']
    classify_loss, intra_loss = loss_log_package['classify_loss_log'], loss_log_package['intra_loss_log']
    test_acc, train_acc = loss_log_package['test_acc'], loss_log_package['train_acc']
    host = host_subplot(111)  # row=1 col=1 first pic
    # ajust the right boundary of the plot window
    plt.subplots_adjust(right=0.8)

    # set labels
    host.set_xlabel("batchs")
    host.set_ylabel("training-loss")

    # plot curves
    p1, = host.plot(range(len(train_loss)), train_loss, label="train_loss")
    p2, = host.plot(range(len(classify_loss)),
                    classify_loss, label="classify_loss_log")
    p3, = host.plot(range(len(intra_loss)), intra_loss, label="intra_loss_log")
    p4, = host.plot(range(len(test_acc)), test_acc, label="test_acc")
    p5, = host.plot(range(len(train_acc)), train_acc, label="train_acc")

    # set location of the legend,
    # 1->rightup corner, 2->leftup corner, 3->leftdown corner
    # 4->rightdown corner, 5->rightmid ...
    host.legend(loc=5)

    # set label color
    host.axis["left"].label.set_color(p1.get_color())
    host.axis["left"].label.set_color(p2.get_color())
    host.axis["left"].label.set_color(p3.get_color())
    host.axis["left"].label.set_color(p4.get_color())
    host.axis["left"].label.set_color(p5.get_color())

    plt.draw()
    plt.show()


def show_eij(eij, self_eij, num_node, normalize=False):
    eij = eij.reshape((num_node, num_node - 1)).cpu().detach().numpy()
    self_eij = self_eij.cpu().detach().numpy()
    new_eij = np.zeros((num_node, num_node))
    for index, row in enumerate(eij):
        if normalize:
            new_eij[index] = np.insert(row, index, 0, 0)  # diagnal = 0
        else:
            new_eij[index] = np.insert(row, index, self_eij[index], 0)
    if normalize:
        new_eij = F.normalize(torch.tensor(new_eij), p=1,
                              dim=0).detach().numpy()
    return new_eij


def predict_output(data, model_share, train_class_list):
    x_list = data.x.split(1, 1)  # get Object_A, ambu, Object_C respectively
    # get Object_A, ambu, Object_C respectively
    edge_list = data.edge_attr.split(1, 1)

    output_dict = {}
    for i in range(len(train_class_list)):
        output_dict[i] = model_share.forward_eij(
            x_list[i].squeeze(), edge_list[i].squeeze(), data.edge_index, data.batch, i)

    all_class = torch.cat(list(output_dict.values()), dim=1)
    # logging.info(f'{output_dict[i].shape}, all cls {all_class.shape}')
    x, output = model_share.forward(all_class)
    return x, output, output_dict


'''train and test'''


def train_share(epoch, model_share, optimizer_share, train_class_list, train_dataset, train_loader, device, My_Contrastive_Loss, loss_log_package):
    model_share.train()

    if epoch % 25 == 0:  # lower the learning rate every 3 epoch
        '''logging.info eij'''
        for i in range(len(train_class_list)):
            eij = getattr(model_share, 'eij_' + str(i))
            self_eij = getattr(model_share, 'self_eij_' + str(i))
            # logging.info('eij for %s\n'%train_class_list[i], show_eij(eij, self_eij, 4))

        for param_group in optimizer_share.param_groups:
            param_group['lr'] = 0.8 * param_group['lr']

    loss_all = 0
    # remember the loss and visualize them
    for batch_index, data in enumerate(train_loader):
        data = data.to(device)
        optimizer_share.zero_grad()

        x, output, output_dict = predict_output(data, model_share, class_list)
        classify_loss = F.nll_loss(output, (data.y).long())

        # intra_class
        intra_left_tensor = []
        intra_right_tensor = []
        for idx, i in enumerate([int(i) for i in data.y.cpu().numpy()]):
            intra_left_tensor.extend(
                [output_dict[i][idx].unsqueeze(0), output_dict[i][idx].unsqueeze(0)])
            neg_i = [i for i in range(len(class_list))]
            neg_i.remove(i)
            neg_i = random.sample(neg_i, 2)
            intra_right_tensor.extend([output_dict[neg_i[0]][idx].unsqueeze(
                0), output_dict[neg_i[1]][idx].unsqueeze(0)])

        intra_left_tensor = torch.cat(intra_left_tensor)
        intra_right_tensor = torch.cat(intra_right_tensor)
        intra_pair_label = torch.zeros(2 * len(data.y)).to(device)
        intra_loss = My_Contrastive_Loss(
            intra_left_tensor, intra_right_tensor, intra_pair_label)

        # loss = classify_loss + intra_loss
        loss = classify_loss
        loss.backward()
        loss_all += loss.item() * data.num_graphs
        optimizer_share.step()
        '''store the loss'''
        loss_log_package['classify_loss_log'].append(
            classify_loss.item() * data.num_graphs / len(train_dataset))
        # loss_log_package['intra_loss_log'].append(intra_loss.item() * data.num_graphs / len(train_dataset))
        loss_log_package['intra_loss_log'].append(0)
    return loss_all / len(train_dataset)


def test(model_share, test_loader, device, train_class_list):
    model_share.eval()
    correct = 0
    # pre_y = []
    # y = []
    for data in test_loader:
        data = data.to(device)
        x, output, output_dict = predict_output(
            data, model_share, train_class_list)
        pred = output.max(dim=1)[1]
        correct += pred.eq(data.y).sum().item()
        # pre_y.append(int(pred.cpu().numpy()[0]))
    # result = confusion_matrix(y, pre_y)
    return 100 * correct / len(test_loader.dataset)


def test_all_cls(model_share, test_loader, device, train_class_list):
    model_share.eval()
    correct = 0
    cls_correct, cls_total, cls_accu = {}, {}, {}
    for cls in range(len(train_class_list)):
        cls_correct[cls] = 0
        cls_total[cls] = 0

    for data in test_loader:
        data = data.to(device)
        x, output, output_dict = predict_output(data, model_share, train_class_list)
        pred = output.max(dim=1)[1]  # Get the predicted labels for the batch

        correct += pred.eq(data.y).sum().item()  # Count overall correct predictions

        # Increment cls_correct and cls_total for each label in the batch
        for label, prediction in zip(data.y, pred):
            if prediction == label:
                cls_correct[int(label)] += 1
            cls_total[int(label)] += 1
        
    for cls in range(len(train_class_list)):
        cls_accu[train_class_list[cls]] = cls_correct[cls] / cls_total[cls]
        
    return 100 * correct / len(test_loader.dataset), cls_accu


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss
    Takes embeddings of two samples and a target label == 1 if samples are from the same class and label == 0 otherwise
    """

    def __init__(self, margin):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
        self.eps = 1e-9

    def forward(self, output1, output2, target, size_average=True):
        distances = (output2 - output1).pow(2).sum(1)  # squared distances
        losses = 0.5 * (target.float() * distances +
                        (1 + -1 * target).float() * F.relu(self.margin - (distances + self.eps).sqrt()).pow(2))
        loss = losses.mean() if size_average else losses.sum()
        return loss
            
                
def main():
    train_epoch = args.epochs + 1
    save_model_epoch = 1
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    os.makedirs(train_dataset_root, exist_ok=True)
    test_dataset_root = os.path.join(test_root.replace('img2vec', 'train_%s' % (train_name)), 'vec2graph')
    os.makedirs(test_dataset_root, exist_ok=True)

    if recreate_dataset:
        train_dataset_dir = os.path.join(
            train_dataset_root, 'GNN_%s.dataset' % (train_name))
        if os.path.exists(train_dataset_dir):
            os.remove(train_dataset_dir)

        test_dataset_dir = os.path.join(
            test_dataset_root, 'GNN_%s.dataset' % (train_name))
        if os.path.exists(test_dataset_dir):
            os.remove(test_dataset_dir)

    train_dataset = VR_graph(root=train_root, general_root=general_concept_train, train_name=train_name,
                             train_class_list=class_list).shuffle()  # this root will not be used
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    logging.info(f'start process val: {len(train_dataset)}')
    test_dataset = VR_graph(root=test_root, general_root=general_concept_val, train_name=test_name,
                             train_class_list=class_list)  # this root will not be used
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    _, test_dataset1 = random_split(train_dataset, [len(train_dataset)-4096, 4096], generator=torch.Generator().manual_seed(seed))
    test_dataloader1 = DataLoader(test_dataset1, batch_size=batch_size, shuffle=False)
    
    '''use only one'''
    '''share W seperate eij'''
    model_share = MyGCNNet_shareW_adap_batch(num_feature, class_list)
    if load_ck > 0:
        ck_dir = os.path.join(
            save_root, 'model_GNN_%s_epoch.pt' % str(load_ck))
        model_share.load_state_dict(torch.load(ck_dir))
    else:
        shutil.rmtree(save_root, ignore_errors=True)
        os.makedirs(save_root, exist_ok=True)
    model_share = model_share.to(device)

    optimizer_share = torch.optim.Adam(model_share.parameters(), lr=lr)

    '''store the loss to logging.info'''
    loss_log_package = {'train_loss': [0], 'classify_loss_log': [0], 'intra_loss_log': [0], 'test_acc': [0], 'train_acc': [0]}
    My_Contrastive_Loss = ContrastiveLoss(3)
    # My_Contrastive_Loss = ContrastiveLoss(2)

    logging.info('start train')
    best_acc = 0
    for epoch in range(load_ck+1, train_epoch):
        '''train_share'''
        model_share.batch_size = batch_size
        train_loss = train_share(epoch, model_share, optimizer_share, class_list,
                                 train_dataset, train_loader, device, My_Contrastive_Loss, loss_log_package)

        '''save model'''
        if epoch % save_model_epoch == 0:
            '''draw the loss'''
            model_share.batch_size = 1
            acc, acc_cls = test_all_cls(model_share, test_dataloader, device, class_list)
            logging.debug(f'val50 test_acc {acc:.2f}')
            loss_log_package['test_acc'].append(acc)
            
            model_share.batch_size = batch_size
            train300_acc, _ = test_all_cls(model_share, test_dataloader1, device, class_list)
            logging.debug(f'train300 test_acc {train300_acc:.2f}')
            loss_log_package['test_acc'].append(train300_acc)
            
            if acc >= best_acc:
                best_acc = acc
                logging.info('Epoch: {:03d}, Train300 Acc: {:.3f}, Test Acc: {:.3f}, Train Loss: {:.7f}\n'.format(
                    epoch, train300_acc, acc, train_loss))
                
                save_name = os.path.join(
                    save_root, 'model_GNN_{}_epoch.pt'.format(epoch))
                torch.save(model_share.state_dict(), os.path.join(save_root, save_name))

                logging.info(acc_cls)
                
            # plot_acc_loss(loss_log_package)

            with open(os.path.join(save_root, 'accuracy.txt'), 'a') as f:
                f.write('Epoch: {:03d}, Train300 Acc: {:.3f}, Test Acc: {:.3f}, Train Loss: {:.7f}\n'.format(
                    epoch, train300_acc, acc, train_loss))


if __name__ == '__main__':
    main()
