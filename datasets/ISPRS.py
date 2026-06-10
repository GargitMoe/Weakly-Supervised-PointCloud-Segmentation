#
#
#      0=================================0
#      |    Kernel Point Convolutions    |
#      0=================================0
#
#
# ----------------------------------------------------------------------------------------------------------------------
#
#      Class handling S3DIS dataset.
#      Implements a Dataset, a Sampler, and a collate_fn
#
# ----------------------------------------------------------------------------------------------------------------------
#
#      Hugues THOMAS - 11/06/2018
#


# ----------------------------------------------------------------------------------------------------------------------
#
#           Imports and global variables
#       \**********************************/
#

# Common libs
import os
import time
import numpy as np
import pickle
import torch
import math
from multiprocessing import Lock


# OS functions
from os import listdir
from os.path import exists, join, isdir

# Dataset parent class
from datasets.common import PointCloudDataset
from torch.utils.data import Sampler, get_worker_info
from utils.mayavi_visu import *

from datasets.common import grid_subsampling
from utils.config import bcolors


# ----------------------------------------------------------------------------------------------------------------------
#
#           Dataset class definition
#       \******************************/
def pc_normalize(pc):
    centorid=np.mean(pc,axis=0)
    pc=pc-centorid
    m=np.max(np.sqrt(np.sum(pc**2,axis=1)))
    pc=pc / m
    return pc

class ISPRSDataset(PointCloudDataset):
    """Class to handle S3DIS dataset."""

    def __init__(self, config, set='training', use_potentials=True, load_data=True):
        """
        This dataset is small enough to be stored in-memory, so load all point clouds here
        """
        PointCloudDataset.__init__(self, 'ISPRS')

        ############
        # Parameters
        ############

        # Dict from labels to names
        # self.label_to_names = {0: 'ceiling',
        #                        1: 'floor',
        #                        2: 'wall',
        #                        3: 'beam',
        #                        4: 'column',
        #                        5: 'window',
        #                        6: 'door',
        #                        7: 'chair',
        #                        8: 'table',
        #                        9: 'bookcase',
        #                        10: 'sofa',
        #                        11: 'board',
        #                        12: 'clutter'}

        # self.label_to_names = {0: 'terrain',
        #                        1: 'construction',
        #                        2: 'urbanasset',
        #                        3: 'vegetation',
        #                        4: 'vehicle'}
        # self.label_to_names = {0: 'unlabels',
        #                        1: 'Powerline',
        #                        2: 'Low vegetation',
        #                        3: 'surface',
        #                        4: 'Car',
        #                        5: 'Fence',
        #                        6: 'Roof',
        #                        7: 'Facade',
        #                        8: 'shurb',
        #                        9: 'Tree'
        #                        }
        # self.label_to_names = {0: 'Ground',
        #                        1: 'Building',
        #                        2: 'Tree',
        #                        3: 'Low_evg',
        #                        4: 'Artifact'}
        self.label_to_names = {0: 'Powerline',
                               1: 'Low vegetation',
                               2: 'surface',
                               3: 'Car',
                               4: 'Fence',
                               5: 'Roof',
                               6: 'Facade',
                               7: 'shurb',
                               8: 'Tree'
                               }
        # Initialize a bunch of variables concerning class labels
        self.init_labels()

        # List of classes ignored during training (can be empty)
        self.ignored_labels = np.array([])

        # Dataset folder
        # self.path = 'Data/S3DIS/Stanford3dDataset_v1.2_Aligned_Version'
        # self.path = 'Data/swiss3dcities/Medium'
        self.path ='/root/Desktop/KPConv-PyTorch/Data/Vaihingen3D_RGB/Area_1'
        # self.path='Data/LASDU/original_ply_1'

        # Type of task conducted on this dataset
        self.dataset_task = 'cloud_segmentation'
        
        ##############################弱监督可调参数，意思是无标注点占多少比例，0.9意思是有90%的点为-1标注。
        self.weak_label_prob=0.996
        # Update number of class and data task in configuration
        config.num_classes = self.num_classes - len(self.ignored_labels)
        config.dataset_task = self.dataset_task

        # Parameters from config
        self.config = config

        # Training or test set
        self.set = set

        # Using potential or random epoch generation
        self.use_potentials = use_potentials

        # Path of the training files
        self.train_path = 'original_ply'

        # List of files to process
        ply_path = join(self.path, self.train_path)

        # Proportion of validation scenes
        # self.cloud_names = ['Area_1', 'Area_2', 'Area_3', 'Area_4', 'Area_5', 'Area_6']
        # self.cloud_names = ['1_Davos_16_34556_-23105',
        #                     '2_Davos_16_34557_-23104',
        #                     '3_Davos_16_34557_-23105',
        #                     '4_Davos_16_34558_-23104',
        #                     '5_Davos_16_34558_-23105',
        #                     '6_Zug_16_34307_-23001',
        #                     '7_Zug_16_34307_-23002',
        #                     '8_Zug_16_34308_-23001',
        #                     '9_Zug_16_34308_-23002',
        #                     '10_Zug_16_34320_-23004',
        #                     '11_Zurich_16_34317_-22952',
        #                     '12_Zurich_16_34318_-22950',
        #                     '13_Zurich_16_34318_-22951',
        #                     '14_Zurich_16_34319_-22951',
        #                     '15_Zurich_16_34319_-22952',
        #                     '16_Zurich_16_34322_-22951']
        # self.cloud_names = ['section_1',
        #                     'section_2',
        #                     'section_3',
        #                     'section_4'
        #                     ]
        self.cloud_names = ['Vaihingen3D_training','Vaihingen3D_test'
                            ]
        # self.all_splits = [0, 1, 2, 3, 4, 5]
        # self.validation_split = 4
        # self.all_splits = [0, 1, 2, 3, 4, 5,6,7,8,9,10,11,12,13,14,15]
        # self.validation_split = [4,9,14,5,10,15]
        self.all_splits = [0, 1]
        # self.all_splits = [1, 0, 0, 1]  # lasdu
        self.validation_split = 1
        # self.validation_split = 13
        # Number of models used per epoch
        if self.set == 'training':
            self.epoch_n = config.epoch_steps * config.batch_num
        elif self.set in ['validation', 'test', 'ERF']:
            self.epoch_n = config.validation_size * config.batch_num
        else:
            raise ValueError('Unknown set for S3DIS data: ', self.set)

        # Stop data is not needed
        if not load_data:
            return

        ###################
        # Prepare ply files
        ###################

        self.prepare_ISPRS_ply()

        ################
        # Load ply files
        ################

        # List of training files
        self.files = []
        for i, f in enumerate(self.cloud_names):
            if self.set == 'training':
                if self.all_splits[i] not in [self.validation_split]:
                    self.files += [join(ply_path, f + '.ply')]
            elif self.set in ['validation', 'test', 'ERF']:
                if self.all_splits[i] in [self.validation_split]:
                    self.files += [join(ply_path, f + '.ply')]
            else:
                raise ValueError('Unknown set for S3DIS data: ', self.set)
        print('The set is ' + str(self.set))

        if self.set == 'training':
            self.cloud_names = [f for i, f in enumerate(self.cloud_names)
                                if self.all_splits[i] not in [self.validation_split]]
        elif self.set in ['validation', 'test', 'ERF']:
            self.cloud_names = [f for i, f in enumerate(self.cloud_names)
                                if self.all_splits[i] in [self.validation_split]]

        if 0 < self.config.first_subsampling_dl <= 0.01:
            raise ValueError('subsampling_parameter too low (should be over 1 cm')
        print('The files are ' + str(self.cloud_names))
        # Initiate containers
        self.input_trees = []
        self.input_colors = []
        self.input_labels = []
        self.pot_trees = []
        self.num_clouds = 0
        self.test_proj = []
        self.train_proj = []
        self.validation_labels = []
        self.train_labels = []

        # Start loading
        self.load_subsampled_clouds()

        ############################
        # Batch selection parameters
        ############################

        # Initialize value for batch limit (max number of points per batch).
        self.batch_limit = torch.tensor([1], dtype=torch.float32)
        self.batch_limit.share_memory_()

        # Initialize potentials
        if use_potentials:
            self.potentials = []
            self.min_potentials = []
            self.argmin_potentials = []
            for i, tree in enumerate(self.pot_trees):
                self.potentials += [torch.from_numpy(np.random.rand(tree.data.shape[0]) * 1e-3)]
                min_ind = int(torch.argmin(self.potentials[-1]))
                self.argmin_potentials += [min_ind]
                self.min_potentials += [float(self.potentials[-1][min_ind])]
                print('self.min_potentials',self.min_potentials)
            # Share potential memory
            self.argmin_potentials = torch.from_numpy(np.array(self.argmin_potentials, dtype=np.int64))
            self.min_potentials = torch.from_numpy(np.array(self.min_potentials, dtype=np.float64))
            self.argmin_potentials.share_memory_()
            self.min_potentials.share_memory_()
            for i, _ in enumerate(self.pot_trees):
                self.potentials[i].share_memory_()

            self.worker_waiting = torch.tensor([0 for _ in range(config.input_threads)], dtype=torch.int32)
            self.worker_waiting.share_memory_()
            self.epoch_inds = None
            self.epoch_i = 0

        else:
            self.potentials = None
            self.min_potentials = None
            self.argmin_potentials = None
            self.epoch_inds = torch.from_numpy(np.zeros((2, self.epoch_n), dtype=np.int64))
            self.epoch_i = torch.from_numpy(np.zeros((1,), dtype=np.int64))
            self.epoch_i.share_memory_()
            self.epoch_inds.share_memory_()

        self.worker_lock = Lock()

        # For ERF visualization, we want only one cloud per batch and no randomness
        if self.set == 'ERF':
            self.batch_limit = torch.tensor([1], dtype=torch.float32)
            self.batch_limit.share_memory_()
            np.random.seed(42)

        return

    def __len__(self):
        """
        Return the length of data here
        """
        return len(self.cloud_names)

    def __getitem__(self, batch_i):
        """
        The main thread gives a list of indices to load a batch. Each worker is going to work in parallel to load a
        different list of indices.
        """

        if self.use_potentials:
            return self.potential_item(batch_i)
        else:
            return self.random_item(batch_i)

    def potential_item(self, batch_i, debug_workers=False):

        t = [time.time()]

        # Initiate concatanation lists
        p_list = []
        f_list = []
        l_list = []
        i_list = []
        pi_list = []
        ci_list = []
        s_list = []
        R_list = []
        batch_n = 0
        failed_attempts=0
        info = get_worker_info()
        if info is not None:
            wid = info.id
        else:
            wid = None

        while True:

            t += [time.time()]

            if debug_workers:
                message = ''
                for wi in range(info.num_workers):
                    if wi == wid:
                        message += ' {:}X{:} '.format(bcolors.FAIL, bcolors.ENDC)
                    elif self.worker_waiting[wi] == 0:
                        message += '   '
                    elif self.worker_waiting[wi] == 1:
                        message += ' | '
                    elif self.worker_waiting[wi] == 2:
                        message += ' o '
                print(message)
                self.worker_waiting[wid] = 0

            with self.worker_lock:

                if debug_workers:
                    message = ''
                    for wi in range(info.num_workers):
                        if wi == wid:
                            message += ' {:}v{:} '.format(bcolors.OKGREEN, bcolors.ENDC)
                        elif self.worker_waiting[wi] == 0:
                            message += '   '
                        elif self.worker_waiting[wi] == 1:
                            message += ' | '
                        elif self.worker_waiting[wi] == 2:
                            message += ' o '
                    print(message)
                    self.worker_waiting[wid] = 1

                # Get potential minimum
                cloud_ind = int(torch.argmin(self.min_potentials))
                point_ind = int(self.argmin_potentials[cloud_ind])

                # Get potential points from tree structure
                pot_points = np.array(self.pot_trees[cloud_ind].data, copy=False)

                # Center point of input region
                center_point = pot_points[point_ind, :].reshape(1, -1)

                # Add a small noise to center point
                if self.set != 'ERF':
                    center_point += np.random.normal(scale=self.config.in_radius / 10, size=center_point.shape)

                # Indices of points in input region
                pot_inds, dists = self.pot_trees[cloud_ind].query_radius(center_point,
                                                                         r=self.config.in_radius,
                                                                         return_distance=True)

                d2s = np.square(dists[0])
                pot_inds = pot_inds[0]

                # Update potentials (Tukey weights)
                if self.set != 'ERF':
                    tukeys = np.square(1 - d2s / np.square(self.config.in_radius))
                    tukeys[d2s > np.square(self.config.in_radius)] = 0
                    self.potentials[cloud_ind][pot_inds] += tukeys
                    min_ind = torch.argmin(self.potentials[cloud_ind])
                    self.min_potentials[[cloud_ind]] = self.potentials[cloud_ind][min_ind]
                    self.argmin_potentials[[cloud_ind]] = min_ind

            t += [time.time()]

            # Get points from tree structure
            points = np.array(self.input_trees[cloud_ind].data, copy=False)


            # Indices of points in input region
            input_inds = self.input_trees[cloud_ind].query_radius(center_point,
                                                                  r=self.config.in_radius)[0]

            t += [time.time()]

            # Number collected
            n = input_inds.shape[0]
            # Safe check for empty spheres
            if n < 2:
                failed_attempts += 1
                if failed_attempts > 100 * self.config.batch_num:
                    raise ValueError('It seems this dataset only containes empty input spheres')
                continue

            # Collect labels and colors
            input_points = (points[input_inds] - center_point).astype(np.float32)
            input_colors = self.input_colors[cloud_ind][input_inds]
            if self.set in ['test', 'ERF']:
                input_labels = np.zeros(input_points.shape[0])
            else:
                input_labels = self.input_labels[cloud_ind][input_inds]
                input_labels = np.array([self.label_to_idx.get(l, -1) for l in input_labels])

            t += [time.time()]

            # Data augmentation
            input_points, scale, R = self.augmentation_transform(input_points)

            # Color augmentation
            if np.random.rand() > self.config.augment_color:
                input_colors *= 0

            # Get original height as additional feature
            input_features = np.hstack((input_colors, input_points[:, 2:] + center_point[:, 2:])).astype(np.float32)

            t += [time.time()]

            # Stack batch
            p_list += [input_points]
            f_list += [input_features]
            l_list += [input_labels]
            pi_list += [input_inds]
            i_list += [point_ind]
            ci_list += [cloud_ind]
            s_list += [scale]
            R_list += [R]

            # Update batch size
            batch_n += n

            # In case batch is full, stop
            if batch_n > int(self.batch_limit):
                break

            # Randomly drop some points (act as an augmentation process and a safety for GPU memory consumption)
            # if n > int(self.batch_limit):
            #    input_inds = np.random.choice(input_inds, size=int(self.batch_limit) - 1, replace=False)
            #    n = input_inds.shape[0]

        ###################
        # Concatenate batch
        ###################

        stacked_points = np.concatenate(p_list, axis=0)
        features = np.concatenate(f_list, axis=0)
        labels = np.concatenate(l_list, axis=0)
        point_inds = np.array(i_list, dtype=np.int32)
        cloud_inds = np.array(ci_list, dtype=np.int32)
        input_inds = np.concatenate(pi_list, axis=0)
        stack_lengths = np.array([pp.shape[0] for pp in p_list], dtype=np.int32)
        scales = np.array(s_list, dtype=np.float32)
        rots = np.stack(R_list, axis=0)

        # Input features
        stacked_features = np.ones_like(stacked_points[:, :1], dtype=np.float32)
        if self.config.in_features_dim == 1:
            pass
        elif self.config.in_features_dim == 4:
            stacked_features = np.hstack((stacked_features, features[:, :3]))
        elif self.config.in_features_dim == 5:
            stacked_features = np.hstack((stacked_features, features))

        else:
            raise ValueError('Only accepted input dimensions are 1, 4 and 7 (without and with XYZ)')

        #######################
        # Create network inputs
        #######################
        #
        #   Points, neighbors, pooling indices for each layers
        #

        t += [time.time()]

        # Get the whole input list
        input_list = self.segmentation_inputs(stacked_points,
                                              stacked_features,
                                              labels,
                                              stack_lengths)

        t += [time.time()]

        # Add scale and rotation for testing
        input_list += [scales, rots, cloud_inds, point_inds, input_inds]

        if debug_workers:
            message = ''
            for wi in range(info.num_workers):
                if wi == wid:
                    message += ' {:}0{:} '.format(bcolors.OKBLUE, bcolors.ENDC)
                elif self.worker_waiting[wi] == 0:
                    message += '   '
                elif self.worker_waiting[wi] == 1:
                    message += ' | '
                elif self.worker_waiting[wi] == 2:
                    message += ' o '
            print(message)
            self.worker_waiting[wid] = 2

        t += [time.time()]

        return input_list

    def random_item(self, batch_i):

        # Initiate concatanation lists
        p_list = []
        f_list = []
        l_list = []
        i_list = []
        pi_list = []
        ci_list = []
        s_list = []
        R_list = []
        batch_n = 0

        while True:

            with self.worker_lock:

                # Get potential minimum
                cloud_ind = int(self.epoch_inds[0, self.epoch_i])
                point_ind = int(self.epoch_inds[1, self.epoch_i])

                # Update epoch indice
                self.epoch_i += 1
                if self.epoch_i >= int(self.epoch_inds.shape[1]):
                    self.epoch_i -= int(self.epoch_inds.shape[1])
                

            # Get points from tree structure
            points = np.array(self.input_trees[cloud_ind].data, copy=False)

            # Center point of input region
            center_point = points[point_ind, :].reshape(1, -1)

            # Add a small noise to center point
            if self.set != 'ERF':
                center_point += np.random.normal(scale=self.config.in_radius / 10, size=center_point.shape)

            # Indices of points in input region
            input_inds = self.input_trees[cloud_ind].query_radius(center_point,
                                                                  r=self.config.in_radius)[0]

            # Number collected
            n = input_inds.shape[0]

            # Collect labels and colors
            input_points = (points[input_inds] - center_point).astype(np.float32)
            input_colors = self.input_colors[cloud_ind][input_inds]
            if self.set in ['test', 'ERF']:
                input_labels = np.zeros(input_points.shape[0])
            else:
                input_labels = self.input_labels[cloud_ind][input_inds]
                input_labels = np.array([self.label_to_idx[l] for l in input_labels])

            # Data augmentation
            input_points, scale, R = self.augmentation_transform(input_points)

            # Color augmentation
            if np.random.rand() > self.config.augment_color:
                input_colors *= 0

            # Get original height as additional feature
            input_features = np.hstack((input_colors, input_points[:, 2:] + center_point[:, 2:])).astype(np.float32)

            # Stack batch
            p_list += [input_points]
            f_list += [input_features]
            l_list += [input_labels]
            pi_list += [input_inds]
            i_list += [point_ind]
            ci_list += [cloud_ind]
            s_list += [scale]
            R_list += [R]

            # Update batch size
            batch_n += n

            # In case batch is full, stop
            if batch_n > int(self.batch_limit):
                break

            # Randomly drop some points (act as an augmentation process and a safety for GPU memory consumption)
            # if n > int(self.batch_limit):
            #    input_inds = np.random.choice(input_inds, size=int(self.batch_limit) - 1, replace=False)
            #    n = input_inds.shape[0]

        ###################
        # Concatenate batch
        ###################

        stacked_points = np.concatenate(p_list, axis=0)
        features = np.concatenate(f_list, axis=0)
        labels = np.concatenate(l_list, axis=0)
        point_inds = np.array(i_list, dtype=np.int32)
        cloud_inds = np.array(ci_list, dtype=np.int32)
        input_inds = np.concatenate(pi_list, axis=0)
        stack_lengths = np.array([pp.shape[0] for pp in p_list], dtype=np.int32)
        scales = np.array(s_list, dtype=np.float32)
        rots = np.stack(R_list, axis=0)

        # Input features
        stacked_features = np.ones_like(stacked_points[:, :1], dtype=np.float32)
        if self.config.in_features_dim == 1:
            pass
        elif self.config.in_features_dim == 4:
            stacked_features = np.hstack((stacked_features, features[:, :3]))
        elif self.config.in_features_dim == 5:
            stacked_features = np.hstack((stacked_features, features))
        else:
            raise ValueError('Only accepted input dimensions are 1, 4 and 7 (without and with XYZ)')

        #######################
        # Create network inputs
        #######################
        #
        #   Points, neighbors, pooling indices for each layers
        #

        # Get the whole input list
        input_list = self.segmentation_inputs(stacked_points,
                                              stacked_features,
                                              labels,
                                              stack_lengths)

        # Add scale and rotation for testing
        input_list += [scales, rots, cloud_inds, point_inds, input_inds]

        return input_list

    def prepare_ISPRS_ply(self):

        print('\nPreparing ply files')
        t0 = time.time()

        # Folder for the ply files
        ply_path = join(self.path, self.train_path)
        if not exists(ply_path):
            makedirs(ply_path)

        for cloud_name in self.cloud_names:

            # Pass if the cloud has already been computed
            cloud_file = join(ply_path, cloud_name + '.ply')
            if exists(cloud_file):
                continue
            # cloud_folder=join(self.path,cloud_name)
            # sub_cloud_folder=os.listdir(cloud_folder)
            # j=0
            # data=np.empty((0,7))
            # for i in sub_cloud_folder:
            #     cloud_ply=join(cloud_folder,i)
            #     ply_data=read_ply(cloud_ply)
            #     num_verts=ply_data['x'].shape[0]
            #     vertices=np.zeros(shape=[num_verts,7])
            #     points=np.vstack((ply_data['x'],ply_data['y'],ply_data['z'])).T
            #     vertices[:,:3]=points
            #     colors=np.vstack((ply_data['red'],ply_data['green'],ply_data['blue'])).T
            #     vertices[:,3:6]=colors
            #     vertices[:,6]=j
            #     j=j+1
            #     # data=np.vstack((data,vertices[:vertices.shape[0]:int(vertices.shape[0]/8192),:]))
            #     data = np.vstack((data, vertices))
            # write_ply(cloud_file,data,['x', 'y', 'z', 'red', 'green', 'blue', 'class'])
            cloud_file = join(ply_path, cloud_name + '.ply')
            cloud_floder = join(self.path, cloud_name + '.ply')
            original_ply = read_ply(cloud_floder)

            cloud_x = original_ply['x']
            cloud_y = original_ply['y']
            cloud_z = original_ply['z']
            # ADD FEATURE
            red = original_ply['red']
            green = original_ply['green']
            blue = original_ply['blue']

            label = original_ply['class']


            cloud_x = cloud_x - (cloud_x.min())
            cloud_y = cloud_y - (cloud_y.min())
            cloud_z = cloud_z - (cloud_z.min())
            cloud_x = cloud_x.reshape(len(cloud_x), 1)
            cloud_y = cloud_y.reshape(len(cloud_y), 1)
            cloud_z = cloud_z.reshape(len(cloud_z), 1)
            label = label.reshape(len(label), 1)
            cloud_x = cloud_x.astype(np.float32)
            cloud_y = cloud_y.astype(np.float32)
            cloud_z = cloud_z.astype(np.float32)

            # red=red-(red.min())
            # green=green-(green.min())
            # blue=blue-(blue.min())
            red = red.reshape(len(red), 1)
            green = green.reshape(len(red), 1)
            blue = blue.reshape(len(red), 1)
            red = red.astype(np.uint8)
            green = green.astype(np.uint8)
            blue = blue.astype(np.uint8)

            label = label.astype(np.int32)
            cloud_points = np.hstack((cloud_x, cloud_y, cloud_z))
            cloud_color = np.hstack((red, green, blue))
            # print(cloud_points[:,3])
            # cloud_points[:,:3]=pc_normalize(cloud_points[:,:3])

            write_ply(cloud_file, [cloud_points,cloud_color, label],
                      ['x', 'y', 'z', 'red', 'green', 'blue', 'class'])

        print('Done in {:.1f}s'.format(time.time() - t0))
        return

    def load_subsampled_clouds(self):

        # Parameter
        dl = self.config.first_subsampling_dl
        
        # Create path for files
        tree_path = join(self.path, 'input_{:.3f}'.format(dl))
        if not exists(tree_path):
            makedirs(tree_path)

        ##############
        # Load KDTrees
        ##############

        for i, file_path in enumerate(self.files):

            # Restart timer
            t0 = time.time()
             # Get cloud name
            cloud_name = self.cloud_names[i]
            #如果全监督，则按照原样，如果弱监督，则在下面创建新的弱监督文件夹
            if self.weak_label_prob==0:
            # Name of the input files
                KDTree_file = join(tree_path, '{:s}_KDTree.pkl'.format(cloud_name))
                sub_ply_file = join(tree_path, '{:s}.ply'.format(cloud_name))
            elif self.config.activeLearning == False:
                weaktree_path = join(tree_path, 'NoMinweakLabelInput_{:.3f}'.format(self.weak_label_prob))
                if not exists(weaktree_path):
                    makedirs(weaktree_path)
                KDTree_file = join(weaktree_path, '{:s}_KDTree.pkl'.format(cloud_name))
                sub_ply_file = join(weaktree_path, '{:s}.ply'.format(cloud_name))
                if self.set == 'training':
                    sub_origin_ply_file = join(weaktree_path, '{:s}_NoMin_Origin.ply'.format(cloud_name))
                
                ##如果主动学习有效，则再创建新的文件夹，且读取熵值文件
            elif self.config.activeLearning == True and self.config.UsingEntropyToAL==True:
                # 新增熵值文件路径（假设熵值文件存放在entropy目录）
                entropy_ply_file = join(self.path, 'entropy', f'Vaihingen3D_training_entropy_90.ply')

                # 读取熵值数据（新增）
                if exists(entropy_ply_file):
                    entropy_data = read_ply(entropy_ply_file)
                    sub_entropy = entropy_data['entropy']
                else:
                    raise FileNotFoundError(f"熵值文件缺失: {entropy_ply_file}")
                weaktreeAL_path = join(tree_path, 'weakLabelALEntropy28Input_{:.3f}'.format(self.weak_label_prob))
                if not exists(weaktreeAL_path):
                    makedirs(weaktreeAL_path)
                KDTree_file = join(weaktreeAL_path, '{:s}_KDTree.pkl'.format(cloud_name))
                sub_ply_file = join(weaktreeAL_path, '{:s}.ply'.format(cloud_name))
            elif self.config.activeLearning == True and self.config.UsingMarginToAL==True:
                # 新增熵值文件路径（假设熵值文件存放在entropy目录）
                margin_ply_file = join(self.path, 'margin', f'Vaihingen3D_training_margin_90.ply')

                # 读取熵值数据（新增）
                if exists(margin_ply_file):
                    margin_data = read_ply(margin_ply_file)
                    sub_margin = margin_data['margin']
                else:
                    raise FileNotFoundError(f"边界文件缺失: {margin_ply_file}")
                weaktreeAL_path = join(tree_path, 'weakLabelInput_{:.3f}'.format(self.weak_label_prob))
                if not exists(weaktreeAL_path):
                    makedirs(weaktreeAL_path)
                KDTree_file = join(weaktreeAL_path, '{:s}_KDTree.pkl'.format(cloud_name))
                sub_ply_file = join(weaktreeAL_path, '{:s}.ply'.format(cloud_name))
            elif self.config.activeLearning == True and self.config.UsingTODToAL==True:
                # 新增熵值文件路径（假设熵值文件存放在entropy目录）
                TOD_ply_file = join(self.path, 'TOD_KL', f'Vaihingen3D_training_tod_0.5%.ply')
                # TOD_ply_file = join(self.path, 'Complexity', f'TOD32_Com_scene_combined_0.5_0.5.ply')

                # 读取熵值数据（新增）
                if exists(TOD_ply_file):
                    TOD_data = read_ply(TOD_ply_file)
                    sub_TOD = TOD_data['tod']
                else:
                    raise FileNotFoundError(f"TOD文件缺失: {TOD_ply_file}")
                weaktreeAL_path = join(tree_path, 'NoMinweakLabelInput_{:.3f}'.format(self.weak_label_prob))
                if not exists(weaktreeAL_path):
                    makedirs(weaktreeAL_path)
                KDTree_file = join(weaktreeAL_path, '{:s}_KDTree.pkl'.format(cloud_name))
                sub_ply_file = join(weaktreeAL_path, '{:s}.ply'.format(cloud_name))
            elif self.config.activeLearning == True and self.config.UsingComplexityToAL==True:
                # 新增熵值文件路径（假设熵值文件存放在entropy目录）
                Com_ply_file = join(self.path, 'Complexity', f'TOD32_Com_scene_combined_0.5_0.5.ply')

                # 读取熵值数据（新增）
                if exists(Com_ply_file):
                    TOD_data = read_ply(Com_ply_file)
                    sub_Com = TOD_data['uncertainty']
                else:
                    raise FileNotFoundError(f"不确定性文件缺失: {Com_ply_file}")
                weaktreeAL_path = join(tree_path, 'weakLabelALComFix100%_Input_{:.3f}'.format(self.weak_label_prob))
                if not exists(weaktreeAL_path):
                    makedirs(weaktreeAL_path)
                KDTree_file = join(weaktreeAL_path, '{:s}_KDTree.pkl'.format(cloud_name))
                sub_ply_file = join(weaktreeAL_path, '{:s}.ply'.format(cloud_name))
            # Check if inputs have already been computed
            if exists(KDTree_file):
                print('\nFound KDTree for cloud {:s}, subsampled at {:.3f}'.format(cloud_name, dl))

                # read ply with data
                data = read_ply(sub_ply_file)
                if self.set=='training':
                    data_origin=read_ply(sub_origin_ply_file)
                sub_points=  np.vstack((data['x'], data['y'], data['z'])).T
                ##颜色只有原本的文件里有，AL的新文件里没有颜色
                if self.set=='training':
                    sub_colors = np.vstack((data_origin['red'], data_origin['green'], data_origin['blue'])).T
                else:
                    sub_colors = np.vstack((data['red'], data['green'], data['blue'])).T
                sub_labels = data['class']

                # Read pkl with search tree
                with open(KDTree_file, 'rb') as f:
                    search_tree = pickle.load(f)

            else:
                print('\nPreparing KDTree for cloud {:s}, subsampled at {:.3f}'.format(cloud_name, dl))

                # Read ply file
                data = read_ply(file_path)
                points = np.vstack((data['x'], data['y'], data['z'])).T.astype(np.float32)
                colors = np.vstack((data['red'], data['green'], data['blue'])).T.astype(np.uint8)
                labels = data['class'].astype(np.int32)

                # Subsample cloud
                sub_points, sub_colors, sub_labels = grid_subsampling(points,
                                                                      features=colors,
                                                                      labels=labels,
                                                                      sampleDl=dl)

                # Rescale float color and squeeze label
                sub_colors = sub_colors / 255
                sub_labels = np.squeeze(sub_labels)
                # # Get chosen neighborhoods
                # search_tree = KDTree(sub_points, leaf_size=10)
                # #search_tree = nnfln.KDTree(n_neighbors=1, metric='L2', leaf_size=10)
                # #search_tree.fit(sub_points)

                # # Save KDTree
                # with open(KDTree_file, 'wb') as f:
                #     pickle.dump(search_tree, f)
                # # Save ply
                #     write_ply(sub_ply_file,
                #             [sub_points, sub_colors, sub_labels],
                #             ['x', 'y', 'z', 'red', 'green', 'blue', 'class'])
                if self.weak_label_prob > 0 and self.set == 'training' and self.config.UsingEntropyToAL==True:
                    # ================== 基于熵值的主动学习策略（40% 高熵 + 60% 随机） ==================
                    # 参数配置
                    min_keep_per_class = 10  # 每个类别至少保留点数
                    high_entropy_ratio = 0.2  # 高熵点占比（20% 高熵 + 80% 随机）
                    np.random.seed(42)
                    # 初始化有效标签掩码
                    valid_mask = np.zeros(len(sub_labels), dtype=bool)

                    # 按类别处理
                    unique_classes = np.unique(sub_labels)
                    for cls in unique_classes:
                        if cls == -1:
                            continue
                        
                        # 获取当前类别的所有点索引
                        cls_indices = np.where(sub_labels == cls)[0]
                        if len(cls_indices) == 0:
                            continue
                        
                        # 计算需要保留的数量
                        original_keep = int(len(cls_indices) * (1 - self.weak_label_prob))
                        target_keep = max(min_keep_per_class, original_keep)
                        
                        # 获取当前类别的熵值
                        cls_entropy = sub_entropy[cls_indices]
                        
                        # 计算熵值的 95% 分位数，去掉最高 5% 的熵值（避免极端高熵点）
                        upper_entropy_threshold = np.percentile(cls_entropy, 95)
                        valid_entropy_indices = cls_indices[cls_entropy <= upper_entropy_threshold]
                        
                        # 重新获取过滤后的熵值
                        cls_entropy_filtered = sub_entropy[valid_entropy_indices]

                        # 按熵值排序（降序）
                        sorted_indices = valid_entropy_indices[np.argsort(-cls_entropy_filtered)]

                        # 计算高熵 & 随机点数量
                        num_high_entropy = int(target_keep * high_entropy_ratio)
                        num_random = target_keep - num_high_entropy

                        # 选择高熵点（前 num_high_entropy 个）
                        high_entropy_indices = sorted_indices[:num_high_entropy]

                        # 选择随机点（在剩余的点中随机抽取）
                        remaining_indices = np.setdiff1d(valid_entropy_indices, high_entropy_indices)
                        if len(remaining_indices) >= num_random:
                            random_indices = np.random.choice(remaining_indices, num_random, replace=False)
                        else:
                            random_indices = remaining_indices  # 如果剩余点数不足，选全部

                        # 合并选择的点
                        keep_indices = np.concatenate([high_entropy_indices, random_indices])
                        valid_mask[keep_indices] = True

                    # 应用掩码（将未选中的点标记为-1）
                    sub_labels[~valid_mask] = -1

                    # 打印统计信息
                    total_valid = np.sum(valid_mask)
                    print(f"主动学习(基于20%熵值与80%随机）保留点数: {total_valid}/{len(sub_labels)} ({total_valid/len(sub_labels):.1%})")
                elif self.weak_label_prob > 0 and self.set == 'training' and self.config.UsingMarginToAL==True:
                    # ================== 基于 Margin 的主动学习策略（40% 低 Margin + 60% 随机） ==================
                    # 参数配置
                    min_keep_per_class = 10  # 每个类别至少保留点数
                    low_margin_ratio = 0.4  # 低 Margin 点占比（40% 低 Margin + 60% 随机）

                    # 初始化有效标签掩码
                    valid_mask = np.zeros(len(sub_labels), dtype=bool)

                    # 按类别处理
                    unique_classes = np.unique(sub_labels)
                    for cls in unique_classes:
                        if cls == -1:
                            continue
                        
                        # 获取当前类别的所有点索引
                        cls_indices = np.where(sub_labels == cls)[0]
                        if len(cls_indices) == 0:
                            continue
                        
                        # 计算需要保留的数量
                        original_keep = int(len(cls_indices) * (1 - self.weak_label_prob))
                        target_keep = max(min_keep_per_class, original_keep)
                        
                        # 获取当前类别的 Margin 值
                        cls_margin = sub_margin[cls_indices]
                        
                        # 计算 Margin 值的 5% 分位数，去掉最低 5% 的 Margin（避免极端低 Margin 点）
                        lower_margin_threshold = np.percentile(cls_margin, 15)
                        valid_margin_indices = cls_indices[cls_margin >= lower_margin_threshold]
                        
                        # 重新获取过滤后的 Margin 值
                        cls_margin_filtered = sub_margin[valid_margin_indices]

                        # 按 Margin 值排序（升序，越小越不确定）
                        sorted_indices = valid_margin_indices[np.argsort(cls_margin_filtered)]

                        # 计算低 Margin & 随机点数量
                        num_low_margin = int(target_keep * low_margin_ratio)
                        num_random = target_keep - num_low_margin

                        # 选择低 Margin 点（前 num_low_margin 个）
                        low_margin_indices = sorted_indices[:num_low_margin]

                        # 选择随机点（在剩余的点中随机抽取）
                        remaining_indices = np.setdiff1d(valid_margin_indices, low_margin_indices)
                        if len(remaining_indices) >= num_random:
                            random_indices = np.random.choice(remaining_indices, num_random, replace=False)
                        else:
                            random_indices = remaining_indices  # 如果剩余点数不足，选全部

                        # 合并选择的点
                        keep_indices = np.concatenate([low_margin_indices, random_indices])
                        valid_mask[keep_indices] = True

                    # 应用掩码（将未选中的点标记为 -1）
                    sub_labels[~valid_mask] = -1

                    # 打印统计信息
                    total_valid = np.sum(valid_mask)
                    print(f"主动学习（基于边缘采样）保留点数: {total_valid}/{len(sub_labels)} ({total_valid/len(sub_labels):.1%})")
                elif self.weak_label_prob > 0 and self.set == 'training' and self.config.UsingTODToAL == True:

                    method = getattr(self.config, "TODMethod", 1)  # 默认为1

                    if method == 1:
                        # ================== 配置1：基于 TOD 的主动学习策略（40% 高 TOD + 60% 随机） ==================
                        # 参数配置
                        min_keep_per_class = 10  # 每个类别至少保留点数
                        high_TOD_ratio = 0  # 高 TOD 点占比（40% 高 TOD + 60% 随机）

                        # 初始化有效标签掩码
                        valid_mask = np.zeros(len(sub_labels), dtype=bool)

                        # 按类别处理
                        unique_classes = np.unique(sub_labels)
                        for cls in unique_classes:
                            if cls == -1:
                                continue
                            
                            # 获取当前类别的所有点索引
                            cls_indices = np.where(sub_labels == cls)[0]
                            if len(cls_indices) == 0:
                                continue
                            
                            # 计算需要保留的数量
                            original_keep = int(len(cls_indices) * (1 - self.weak_label_prob))
                            target_keep = max(min_keep_per_class, original_keep)
                            
                            # 获取当前类别的 TOD 值
                            cls_TOD = sub_TOD[cls_indices]
                            
                            # 计算 TOD 值的 95% 分位数，去掉最高 5% 的 TOD（避免极端高 TOD 点）
                            upper_TOD_threshold = np.percentile(cls_TOD, 95)  
                            valid_TOD_indices = cls_indices[cls_TOD <= upper_TOD_threshold]
                            
                            # 重新获取过滤后的 TOD 值
                            cls_TOD_filtered = sub_TOD[valid_TOD_indices]

                            # 按 TOD 值排序（降序，越大越不稳定）
                            sorted_indices = valid_TOD_indices[np.argsort(-cls_TOD_filtered)]

                            # 计算高 TOD & 随机点数量
                            num_high_TOD = int(target_keep * high_TOD_ratio)
                            num_random = target_keep - num_high_TOD

                            # 选择高 TOD 点（前 num_high_TOD 个）
                            high_TOD_indices = sorted_indices[:num_high_TOD]

                            # 选择随机点（在剩余的点中随机抽取）
                            remaining_indices = np.setdiff1d(valid_TOD_indices, high_TOD_indices)
                            if len(remaining_indices) >= num_random:
                                random_indices = np.random.choice(remaining_indices, num_random, replace=False)
                            else:
                                random_indices = remaining_indices  # 如果剩余点数不足，选全部

                            # 合并选择的点
                            keep_indices = np.concatenate([high_TOD_indices, random_indices])
                            valid_mask[keep_indices] = True

                        # 应用掩码（将未选中的点标记为 -1）
                        sub_labels[~valid_mask] = -1

                        # 打印统计信息
                        total_valid = np.sum(valid_mask)
                        print(f"[Method=1] (20%高TOD+80%随机) 保留点数: {total_valid}/{len(sub_labels)} "
                            f"({total_valid/len(sub_labels):.1%})")

                    elif method == 2:
                        # ================== 配置2：100%TOD + 贪心距离阈值=7 ==================
                        min_keep_per_class = 10  # 每类至少保留点数
                        dist_threshold = 5.0  # 贪心选点的最小距离阈值

                        #暂时先尝试不使用最高值过滤
                        valid_mask = np.zeros(len(sub_labels), dtype=bool)

                        coords = sub_points

                        unique_classes = np.unique(sub_labels)
                        for cls in unique_classes:
                            if cls == -1:
                                continue

                            cls_indices = np.where(sub_labels == cls)[0]
                            if len(cls_indices) == 0:
                                continue

                            # 计算需要保留数量
                            original_keep = int(len(cls_indices) * (1 - self.weak_label_prob))
                            target_keep = max(min_keep_per_class, original_keep)

                            # TOD按照降序
                            cls_TOD = sub_TOD[cls_indices]
                            sort_local = np.argsort(-cls_TOD)  # 从大到小
                            sorted_idx = cls_indices[sort_local]

                            selected = []
                            for idx in sorted_idx:
                                if len(selected) < target_keep:
                                    if len(selected) == 0:
                                        selected.append(idx)
                                    else:
                                        c = coords[idx]
                                        sel_coords = coords[selected]
                                        dist_min = np.min(np.sqrt(np.sum((sel_coords - c)**2, axis=1)))
                                        if dist_min > dist_threshold:
                                            selected.append(idx)
                                else:
                                    break
                            
                            valid_mask[selected] = True

                        sub_labels[~valid_mask] = -1
                        total_valid = np.sum(valid_mask)
                        print(f"[Method=2] (100%TOD+贪心, dist=6) 保留点数: {total_valid}/{len(sub_labels)} "
                            f"({total_valid/len(sub_labels):.1%})")

                    else:
                        # 如果没有匹配到method==1或2，就不做改动或任何处理
                        print(f"[Warning] config.MyActiveMethod={method}, 没有任何TOD主动学习方法为{method}")
                # elif self.weak_label_prob > 0 and self.set == 'training' and self.config.UsingComplexityToAL == True:
                #     # ============ 参数配置 ============
                #     min_keep_per_class = 10  # 每个类别至少保留点数
                #     high_complex_ratio = 1.0  

                #     # 初始化有效标签掩码
                #     valid_mask = np.zeros(len(sub_labels), dtype=bool)

                #     # 按类别处理
                #     unique_classes = np.unique(sub_labels)
                #     for cls in unique_classes:
                #         if cls == -1:
                #             continue  # 跳过无效标注
                        
                #         # 获取当前类别的所有点索引
                #         cls_indices = np.where(sub_labels == cls)[0]
                #         if len(cls_indices) == 0:
                #             continue
                        
                #         # 计算本类别需要保留的总数
                #         original_keep = int(len(cls_indices) * (1 - self.weak_label_prob))
                #         target_keep = max(min_keep_per_class, original_keep)
                        
                #         # 获取当前类别的复杂度
                #         # 你之前把复杂度存到 sub_Com 里，比如sub_Com[i]对应第i个点的complexity
                #         cls_complex_vals = sub_Com[cls_indices]

                #         # ==> 不再做 5%最高值剔除，只是直接按复杂度排序（降序或升序）
                #         # 通常我们想选“复杂度较大”的点,则使用降序
                #         sorted_indices = cls_indices[np.argsort(-cls_complex_vals)]
                        
                #         # 计算"高复杂度"数量
                #         num_high_complex = int(target_keep * high_complex_ratio)
                #         num_random = target_keep - num_high_complex  # 若high_complex_ratio <1 可能仍需要随机
                        
                #         # 选择高复杂度点（前 num_high_complex 个）
                #         high_cmp_indices = sorted_indices[:num_high_complex]

                #         # 若你想再加一点随机
                #         # (当 high_complex_ratio=1 就不会进来)
                #         remaining_indices = np.setdiff1d(sorted_indices, high_cmp_indices)
                #         if len(remaining_indices) >= num_random:
                #             random_indices = np.random.choice(remaining_indices, num_random, replace=False)
                #         else:
                #             random_indices = remaining_indices  # 若剩余点不足就全选
                        
                #         # 合并这两部分
                #         keep_indices = np.concatenate([high_cmp_indices, random_indices])
                #         valid_mask[keep_indices] = True

                #     # 应用掩码（将未选中的点标记为 -1）
                #     sub_labels[~valid_mask] = -1

                #     # 打印统计信息
                #     total_valid = np.sum(valid_mask)
                #     kept_ratio = total_valid / len(sub_labels)
                #     print(f"主动学习(基于Complexity)保留点数: {total_valid}/{len(sub_labels)} "
                #         f"({kept_ratio:.1%})")

                
                
                ####以下是基于固定初始标注文件中一定比例，再混入随机，保证对比公平。
                elif self.weak_label_prob > 0 and self.set == 'training' and self.config.UsingComplexityToAL == True:
                    Previous_ply_file = join(tree_path, 'weakLabelInput_{:.3f}'.format(self.weak_label_prob), f'Vaihingen3D_training.ply')
                    # 1) 读取你之前标注的文件(例如 'prev_label_file.ply')，取出sub_previous_label
                    #    其中 class 字段表示之前部分标注(≥0), 未标注(-1), ...
                    prev_data = read_ply(Previous_ply_file)
                    sub_previous_label = prev_data['class']  # shape(N,) 旧标注

                    # ============== 第一步: 对旧标注按类随机保留80%, 其余改回 -1 ==============
                    keep_ratio = 1
                    min_keep_old = 1         # 每类最少保留旧标注, 可视需要调
                    seed_1 = 42
                    # random.seed(seed_1)
                    np.random.seed(seed_1)

                    old_classes = np.unique(sub_previous_label)
                    for c in old_classes:
                        if c == -1:
                            continue
                        c_inds = np.where(sub_previous_label == c)[0]
                        if len(c_inds) == 0:
                            continue
                        
                        keep_count = int(len(c_inds)* keep_ratio)           #在每个类的原数量中保留80%，原本有10个那就保留8个
                        keep_count = min(keep_count, len(c_inds))      # 边界处理
                        if keep_count < min_keep_old:
                            keep_count = min_keep_old if min_keep_old < len(c_inds) else len(c_inds)

                        shuffled = np.random.permutation(c_inds)
                        fix_keep = shuffled[:keep_count]
                        fix_drop = shuffled[keep_count:]
                        # 把 fix_drop 改回 -1
                        sub_previous_label[fix_drop] = -1

                    # 2) 现在 sub_previous_label 里保留了 80%原标注, 其余 -1
                    #    接下来用 "sub_labels(真实GT) + sub_com(复杂度)" 在 sub_previous_label==-1 的点里选

                    # 初始化有效标签掩码(这一步是给 sub_labels 用？看你之前代码)
                    valid_mask = np.zeros(len(sub_labels), dtype=bool)

                    # ============ 参数配置 ============
                    min_keep_per_class = 10*(1-keep_ratio)  # 每个类别至少保留点数(第二步)
                    high_complex_ratio = 1.0

                    # 按类别处理
                    unique_classes = np.unique(sub_labels)
                    for cls in unique_classes:
                        if cls == -1:
                            continue  # 跳过不存在的类别，sub_labels读的是全监督文件，按理说不会有，只是一个异常处理
                        
                        # 这里要选的是 "还未标注" 的点 => sub_previous_label == -1
                        c_mask = (sub_labels == cls) & (sub_previous_label == -1) #在最初的标注中没被标注且属于当前类所有点
                        c_all_mask = (sub_labels == cls)
                        cls_all_indices = np.where(c_all_mask)[0]
                        cls_indices = np.where(c_mask)[0]
                        if len(cls_indices) == 0:
                            continue
                        
                        # 计算 target_keep,cls_all_indices只在这时候影响数量，但是取下标还是不一样
                        original_keep = int(len(cls_all_indices) * ((1 - self.weak_label_prob)*(1-keep_ratio)))
                        target_keep = max(min_keep_per_class, original_keep)
                        
                        # 获取当前类别的复杂度
                        cls_complex_vals = sub_Com[cls_indices]

                        # 降序排序(复杂度大的优先选)
                        sorted_indices = cls_indices[np.argsort(-cls_complex_vals)]
                        
                        # 计算"高复杂度"数量
                        num_high_complex = int(target_keep)
                        # num_random = target_keep - num_high_complex  # 若 ratio<1 才需要随机

                        high_cmp_indices = sorted_indices[:num_high_complex]
                        # remain_indices = np.setdiff1d(sorted_indices, high_cmp_indices)
                        # if len(remain_indices) >= num_random:
                        #     random_indices = np.random.choice(remain_indices, num_random, replace=False)
                        # else:
                        #     random_indices = remain_indices

                        # keep_indices = np.concatenate([high_cmp_indices, random_indices])
                        valid_mask[high_cmp_indices] = True

                    new_label = sub_previous_label.copy()
                    newly_selected = np.where(valid_mask)[0]
                    new_label[newly_selected] = sub_labels[newly_selected]

                    # 打印统计信息
                    total_valid = np.count_nonzero(new_label != -1)
                    kept_ratio = total_valid / len(new_label)
                    print(f"最终保留标注点数: {total_valid}/{len(new_label)} ({kept_ratio:.1%})")

                # if self.weak_label_prob > 0 and self.set == 'training' and self.config.UsingComplexityToAL == True:
                #     # 计算极端值阈值：排除 sub_Com 中最高 2% 的点
                #     threshold = np.percentile(sub_Com, 98)
                    
                #     high_complex_ratio = 1.0  # 如果设为1.0，则完全按照复杂度排序，不混入随机
                #     # 初始化有效标签掩码
                #     valid_mask = np.zeros(len(sub_labels), dtype=bool)
                    
                #     if self.config.UsingGlobalAL:  # 全局选择分支
                #         # 过滤掉全局极端值点
                #         candidate_indices = np.where(sub_Com < threshold)[0]
                #         # 对过滤后的候选点按复杂度降序排序
                #         sorted_indices = candidate_indices[np.argsort(-sub_Com[candidate_indices])]
                #         # 全局保留点数目标
                #         target_keep = int(len(sub_labels) * (1 - self.weak_label_prob))
                #         num_high_complex = int(target_keep * high_complex_ratio)
                #         num_random = target_keep - num_high_complex
                        
                #         # 选择高复杂度点
                #         high_cmp_indices = sorted_indices[:num_high_complex]
                #         # 剩余候选点中随机选择
                #         remaining_indices = sorted_indices[num_high_complex:]
                #         if num_random > 0 and len(remaining_indices) >= num_random:
                #             random_indices = np.random.choice(remaining_indices, num_random, replace=False)
                #         else:
                #             random_indices = remaining_indices
                        
                #         # 合并选择结果
                #         keep_indices = np.concatenate([high_cmp_indices, random_indices])
                #         valid_mask[keep_indices] = True

                #     else:  # 按类别选择分支
                #         min_keep_per_class = 10  # 每个类别至少保留点数
                #         unique_classes = np.unique(sub_labels)
                #         for cls in unique_classes:
                #             if cls == -1:
                #                 continue  # 跳过无效标注
                            
                #             # 获取当前类别所有点索引
                #             cls_indices = np.where(sub_labels == cls)[0]
                #             # 对当前类别排除极端值点（全局的阈值）
                #             cls_indices = cls_indices[sub_Com[cls_indices] < threshold]
                #             if len(cls_indices) == 0:
                #                 continue
                            
                #             # 计算本类别需要保留的点数
                #             original_keep = int(len(cls_indices) * (1 - self.weak_label_prob))
                #             target_keep = max(min_keep_per_class, original_keep)
                            
                #             # 获取当前类别的复杂度，并按降序排序
                #             cls_complex_vals = sub_Com[cls_indices]
                #             sorted_indices = cls_indices[np.argsort(-cls_complex_vals)]
                            
                #             num_high_complex = int(target_keep * high_complex_ratio)
                #             num_random = target_keep - num_high_complex
                            
                #             # 选择高复杂度点
                #             high_cmp_indices = sorted_indices[:num_high_complex]
                #             # 从剩余中随机选择部分
                #             remaining_indices = np.setdiff1d(sorted_indices, high_cmp_indices)
                #             if num_random > 0 and len(remaining_indices) >= num_random:
                #                 random_indices = np.random.choice(remaining_indices, num_random, replace=False)
                #             else:
                #                 random_indices = remaining_indices
                            
                #             # 合并结果并更新掩码
                #             keep_indices = np.concatenate([high_cmp_indices, random_indices])
                #             valid_mask[keep_indices] = True

                    # # 将未选中的点标记为 -1
                    # sub_labels[~valid_mask] = -1

                    # # 打印统计信息
                    # total_valid = np.sum(valid_mask)
                    # kept_ratio = total_valid / len(sub_labels)
                    # print(f"主动学习(基于Complexity)保留点数: {total_valid}/{len(sub_labels)} ({kept_ratio:.1%})")
                 
                # Get chosen neighborhoods
                search_tree = KDTree(sub_points, leaf_size=10)

                # Save KDTree
                with open(KDTree_file, 'wb') as f:
                    pickle.dump(search_tree, f)
                    
                ##使用固定随机点+混合时，用new_label
                # Save ply
                if self.set=='training' and self.config.UsingComplexityToAL == True:
                    write_ply(sub_ply_file,
                            [sub_points, sub_colors, new_label],
                            ['x', 'y', 'z', 'red', 'green', 'blue', 'class'])
                else:
                # Save ply
                    write_ply(sub_ply_file,
                            [sub_points, sub_colors, sub_labels],
                            ['x', 'y', 'z', 'red', 'green', 'blue', 'class'])

               
                    

            # Fill data containers
            self.input_trees += [search_tree]
            self.input_colors += [sub_colors]
            self.input_labels += [sub_labels]

            size = sub_colors.shape[0] * 4 * 7
            print('{:.1f} MB loaded in {:.1f}s'.format(size * 1e-6, time.time() - t0))

        ############################
        # Coarse potential locations
        ############################

        # Only necessary for validation and test sets
        if self.use_potentials:
            print('\nPreparing potentials')

            # Restart timer
            t0 = time.time()

            pot_dl = self.config.in_radius / 10
            cloud_ind = 0

            for i, file_path in enumerate(self.files):

                # Get cloud name
                cloud_name = self.cloud_names[i]
                ##如果全监督，则在treepath下创建KDtree，如果不是全监督，则在之前treepath下的弱监督创建KDTree
                if self.weak_label_prob==0:
                # Name of the input files
                    coarse_KDTree_file = join(tree_path, '{:s}_coarse_KDTree.pkl'.format(cloud_name))
                elif self.config.activeLearning == False:
                    coarse_KDTree_file = join(weaktree_path, '{:s}_coarse_KDTree.pkl'.format(cloud_name))
                elif self.config.activeLearning == True:
                    coarse_KDTree_file = join(weaktreeAL_path, '{:s}_coarse_KDTree.pkl'.format(cloud_name))
                # Check if inputs have already been computed
                if exists(coarse_KDTree_file):
                    # Read pkl with search tree
                    with open(coarse_KDTree_file, 'rb') as f:
                        search_tree = pickle.load(f)

                else:
                    # Subsample cloud
                    sub_points = np.array(self.input_trees[cloud_ind].data, copy=False)
                    coarse_points = grid_subsampling(sub_points.astype(np.float32), sampleDl=pot_dl)

                    # Get chosen neighborhoods
                    search_tree = KDTree(coarse_points, leaf_size=10)

                    # Save KDTree
                    with open(coarse_KDTree_file, 'wb') as f:
                        pickle.dump(search_tree, f)

                # Fill data containers
                self.pot_trees += [search_tree]
                cloud_ind += 1

            print('Done in {:.1f}s'.format(time.time() - t0))

        ######################
        # Reprojection indices
        ######################

        # Get number of clouds
        self.num_clouds = len(self.input_trees)
        
        # ###如果使用伪标签生成，同样需要一个训练集的reproject文件(实际上完全不需要)
        # if self.set =='training':

        #     print('\nPreparing reprojection indices for Pseudo label')

        #     # Get validation/test reprojection indices
        #     for i, file_path in enumerate(self.files):

        #         # Restart timer
        #         t0 = time.time()

        #         # Get info on this cloud
        #         cloud_name = self.cloud_names[i]

        #         # File name for saving
        #         if self.weak_label_prob==0:
        #             proj_file = join(tree_path, '{:s}_proj.pkl'.format(cloud_name))
        #         else:
        #             proj_file = join(weaktree_path, '{:s}_proj.pkl'.format(cloud_name))
        #         # Try to load previous indices
        #         if exists(proj_file):
        #             with open(proj_file, 'rb') as f:
        #                 proj_inds, labels = pickle.load(f)
        #         else:
        #             data = read_ply(file_path)
        #             points = np.vstack((data['x'], data['y'], data['z'])).T
        #             labels = data['class']

        #             # Compute projection inds
        #             idxs = self.input_trees[i].query(points, return_distance=False)
        #             #dists, idxs = self.input_trees[i_cloud].kneighbors(points)
        #             proj_inds = np.squeeze(idxs).astype(np.int32)

        #             # Save
        #             with open(proj_file, 'wb') as f:
        #                 pickle.dump([proj_inds, labels], f)

        #         self.train_proj += [proj_inds]
        #         self.train_labels += [labels]
        #         print('{:s} done in {:.1f}s'.format(cloud_name, time.time() - t0))
        # Only necessary for validation and test sets
        if self.set in ['validation', 'test']:

            print('\nPreparing reprojection indices for testing')

            # Get validation/test reprojection indices
            for i, file_path in enumerate(self.files):

                # Restart timer
                t0 = time.time()

                # Get info on this cloud
                cloud_name = self.cloud_names[i]

                # File name for saving
                if self.weak_label_prob==0:
                    proj_file = join(tree_path, '{:s}_proj.pkl'.format(cloud_name))
                elif self.config.activeLearning == False:
                    proj_file = join(weaktree_path, '{:s}_proj.pkl'.format(cloud_name))
                elif self.config.activeLearning == True:
                    proj_file = join(weaktreeAL_path, '{:s}_proj.pkl'.format(cloud_name))
                # Try to load previous indices
                if exists(proj_file):
                    with open(proj_file, 'rb') as f:
                        proj_inds, labels = pickle.load(f)
                else:
                    data = read_ply(file_path)
                    points = np.vstack((data['x'], data['y'], data['z'])).T
                    labels = data['class']

                    # Compute projection inds
                    idxs = self.input_trees[i].query(points, return_distance=False)
                    #dists, idxs = self.input_trees[i_cloud].kneighbors(points)
                    proj_inds = np.squeeze(idxs).astype(np.int32)

                    # Save
                    with open(proj_file, 'wb') as f:
                        pickle.dump([proj_inds, labels], f)

                self.test_proj += [proj_inds]
                self.validation_labels += [labels]
                print('{:s} done in {:.1f}s'.format(cloud_name, time.time() - t0))

        print()
        return

    def load_evaluation_points(self, file_path):
        """
        Load points (from test or validation split) on which the metrics should be evaluated
        """

        # Get original points
        data = read_ply(file_path)
        return np.vstack((data['x'], data['y'], data['z'])).T


# ----------------------------------------------------------------------------------------------------------------------
#
#           Utility classes definition
#       \********************************/


class ISPRSSampler(Sampler):
    """Sampler for ISPRS"""

    def __init__(self, dataset: ISPRSDataset):
        Sampler.__init__(self, dataset)

        # Dataset used by the sampler (no copy is made in memory)
        self.dataset = dataset

        # Number of step per epoch
        if dataset.set == 'training':
            self.N = dataset.config.epoch_steps
        else:
            self.N = dataset.config.validation_size

        return

    def __iter__(self):
        """
        Yield next batch indices here. In this dataset, this is a dummy sampler that yield the index of batch element
        (input sphere) in epoch instead of the list of point indices
        """

        if not self.dataset.use_potentials:

            # Initiate current epoch ind
            self.dataset.epoch_i *= 0
            self.dataset.epoch_inds *= 0

            # Initiate container for indices
            all_epoch_inds = np.zeros((2, 0), dtype=np.int32)

            # Number of sphere centers taken per class in each cloud
            num_centers = self.N * self.dataset.config.batch_num
            random_pick_n = int(np.ceil(num_centers / (self.dataset.num_clouds * self.dataset.config.num_classes)))


            # Choose random points of each class for each cloud
            for cloud_ind, cloud_labels in enumerate(self.dataset.input_labels):
                epoch_indices = np.empty((0,), dtype=np.int32)
                for label_ind, label in enumerate(self.dataset.label_values):
                    if label not in self.dataset.ignored_labels:
                        label_indices = np.where(np.equal(cloud_labels, label))[0]
                        if len(label_indices) <= random_pick_n:
                            epoch_indices = np.hstack((epoch_indices, label_indices))
                        elif len(label_indices) < 50 * random_pick_n:
                            new_randoms = np.random.choice(label_indices, size=random_pick_n, replace=False)
                            epoch_indices = np.hstack((epoch_indices, new_randoms.astype(np.int32)))
                        else:
                            rand_inds = []
                            while len(rand_inds) < random_pick_n:
                                rand_inds = np.unique(np.random.choice(label_indices, size=5 * random_pick_n, replace=True))
                            epoch_indices = np.hstack((epoch_indices, rand_inds[:random_pick_n].astype(np.int32)))

                # Stack those indices with the cloud index
                epoch_indices = np.vstack((np.full(epoch_indices.shape, cloud_ind, dtype=np.int32), epoch_indices))

                # Update the global indice container
                all_epoch_inds = np.hstack((all_epoch_inds, epoch_indices))

            # Random permutation of the indices
            random_order = np.random.permutation(all_epoch_inds.shape[1])
            all_epoch_inds = all_epoch_inds[:, random_order].astype(np.int64)


            # Update epoch inds
            self.dataset.epoch_inds += torch.from_numpy(all_epoch_inds[:, :num_centers])

        # Generator loop
        for i in range(self.N):
            yield i

    def __len__(self):
        """
        The number of yielded samples is variable
        """
        return self.N

    def fast_calib(self):
        """
        This method calibrates the batch sizes while ensuring the potentials are well initialized. Indeed on a dataset
        like Semantic3D, before potential have been updated over the dataset, there are cahnces that all the dense area
        are picked in the begining and in the end, we will have very large batch of small point clouds
        :return:
        """

        # Estimated average batch size and target value
        estim_b = 0
        target_b = self.dataset.config.batch_num

        # Calibration parameters
        low_pass_T = 10
        Kp = 100.0
        finer = False
        breaking = False

        # Convergence parameters
        smooth_errors = []
        converge_threshold = 0.1

        t = [time.time()]
        last_display = time.time()
        mean_dt = np.zeros(2)

        for epoch in range(10):
            for i, test in enumerate(self):

                # New time
                t = t[-1:]
                t += [time.time()]

                # batch length
                b = len(test)

                # Update estim_b (low pass filter)
                estim_b += (b - estim_b) / low_pass_T

                # Estimate error (noisy)
                error = target_b - b

                # Save smooth errors for convergene check
                smooth_errors.append(target_b - estim_b)
                if len(smooth_errors) > 10:
                    smooth_errors = smooth_errors[1:]

                # Update batch limit with P controller
                self.dataset.batch_limit += Kp * error

                # finer low pass filter when closing in
                if not finer and np.abs(estim_b - target_b) < 1:
                    low_pass_T = 100
                    finer = True

                # Convergence
                if finer and np.max(np.abs(smooth_errors)) < converge_threshold:
                    breaking = True
                    break

                # Average timing
                t += [time.time()]
                mean_dt = 0.9 * mean_dt + 0.1 * (np.array(t[1:]) - np.array(t[:-1]))

                # Console display (only one per second)
                if (t[-1] - last_display) > 1.0:
                    last_display = t[-1]
                    message = 'Step {:5d}  estim_b ={:5.2f} batch_limit ={:7d},  //  {:.1f}ms {:.1f}ms'
                    print(message.format(i,
                                         estim_b,
                                         int(self.dataset.batch_limit),
                                         1000 * mean_dt[0],
                                         1000 * mean_dt[1]))

            if breaking:
                break

    def calibration(self, dataloader, untouched_ratio=0.9, verbose=False, force_redo=False):
        """
        Method performing batch and neighbors calibration.
            Batch calibration: Set "batch_limit" (the maximum number of points allowed in every batch) so that the
                               average batch size (number of stacked pointclouds) is the one asked.
        Neighbors calibration: Set the "neighborhood_limits" (the maximum number of neighbors allowed in convolutions)
                               so that 90% of the neighborhoods remain untouched. There is a limit for each layer.
        """

        ##############################
        # Previously saved calibration
        ##############################

        print('\nStarting Calibration (use verbose=True for more details)')
        t0 = time.time()

        redo = force_redo

        # Batch limit
        # ***********

        # Load batch_limit dictionary
        batch_lim_file = join(self.dataset.path, 'batch_limits.pkl')
        if exists(batch_lim_file):
            with open(batch_lim_file, 'rb') as file:
                batch_lim_dict = pickle.load(file)
        else:
            batch_lim_dict = {}

        # Check if the batch limit associated with current parameters exists
        if self.dataset.use_potentials:
            sampler_method = 'potentials'
        else:
            sampler_method = 'random'
        key = '{:s}_{:.3f}_{:.3f}_{:d}'.format(sampler_method,
                                               self.dataset.config.in_radius,
                                               self.dataset.config.first_subsampling_dl,
                                               self.dataset.config.batch_num)
        if not redo and key in batch_lim_dict:
            self.dataset.batch_limit[0] = batch_lim_dict[key]
        else:
            redo = True

        if verbose:
            print('\nPrevious calibration found:')
            print('Check batch limit dictionary')
            if key in batch_lim_dict:
                color = bcolors.OKGREEN
                v = str(int(batch_lim_dict[key]))
            else:
                color = bcolors.FAIL
                v = '?'
            print('{:}\"{:s}\": {:s}{:}'.format(color, key, v, bcolors.ENDC))

        # Neighbors limit
        # ***************

        # Load neighb_limits dictionary
        neighb_lim_file = join(self.dataset.path, 'neighbors_limits.pkl')
        if exists(neighb_lim_file):
            with open(neighb_lim_file, 'rb') as file:
                neighb_lim_dict = pickle.load(file)
        else:
            neighb_lim_dict = {}

        # Check if the limit associated with current parameters exists (for each layer)
        neighb_limits = []
        for layer_ind in range(self.dataset.config.num_layers):

            dl = self.dataset.config.first_subsampling_dl * (2**layer_ind)
            if self.dataset.config.deform_layers[layer_ind]:
                r = dl * self.dataset.config.deform_radius
            else:
                r = dl * self.dataset.config.conv_radius

            key = '{:.3f}_{:.3f}'.format(dl, r)
            if key in neighb_lim_dict:
                neighb_limits += [neighb_lim_dict[key]]

        if not redo and len(neighb_limits) == self.dataset.config.num_layers:
            self.dataset.neighborhood_limits = neighb_limits
        else:
            redo = True

        if verbose:
            print('Check neighbors limit dictionary')
            for layer_ind in range(self.dataset.config.num_layers):
                dl = self.dataset.config.first_subsampling_dl * (2**layer_ind)
                if self.dataset.config.deform_layers[layer_ind]:
                    r = dl * self.dataset.config.deform_radius
                else:
                    r = dl * self.dataset.config.conv_radius
                key = '{:.3f}_{:.3f}'.format(dl, r)

                if key in neighb_lim_dict:
                    color = bcolors.OKGREEN
                    v = str(neighb_lim_dict[key])
                else:
                    color = bcolors.FAIL
                    v = '?'
                print('{:}\"{:s}\": {:s}{:}'.format(color, key, v, bcolors.ENDC))

        if redo:

            ############################
            # Neighbors calib parameters
            ############################

            # From config parameter, compute higher bound of neighbors number in a neighborhood
            hist_n = int(np.ceil(4 / 3 * np.pi * (self.dataset.config.deform_radius + 1) ** 3))

            # Histogram of neighborhood sizes
            neighb_hists = np.zeros((self.dataset.config.num_layers, hist_n), dtype=np.int32)

            ########################
            # Batch calib parameters
            ########################

            # Estimated average batch size and target value
            estim_b = 0
            target_b = self.dataset.config.batch_num
            
            # Expected batch size order of magnitude
            # expected_N = 100000
            expected_N = 120000

            # Calibration parameters. Higher means faster but can also become unstable
            # Reduce Kp and Kd if your GP Uis small as the total number of points per batch will be smaller 
            low_pass_T = 100
            Kp = expected_N / 200
            Ki = 0.001 * Kp
            Kd = 5 * Kp
            finer = False
            stabilized = False

            # Convergence parameters
            smooth_errors = []
            converge_threshold = 0.1

            # Loop parameters
            last_display = time.time()
            i = 0
            breaking = False
            error_I = 0
            error_D = 0
            last_error = 0

            debug_in = []
            debug_out = []
            debug_b = []
            debug_estim_b = []

            #####################
            # Perform calibration
            #####################

            # number of batch per epoch 
            sample_batches = 999
            for epoch in range((sample_batches // self.N) + 1):
                for batch_i, batch in enumerate(dataloader):

                    # Update neighborhood histogram
                    counts = [np.sum(neighb_mat.numpy() < neighb_mat.shape[0], axis=1) for neighb_mat in batch.neighbors]
                    hists = [np.bincount(c, minlength=hist_n)[:hist_n] for c in counts]
                    neighb_hists += np.vstack(hists)

                    # batch length
                    b = len(batch.cloud_inds)

                    # Update estim_b (low pass filter)
                    estim_b += (b - estim_b) / low_pass_T

                    # Estimate error (noisy)
                    error = target_b - b
                    error_I += error
                    error_D = error - last_error
                    last_error = error


                    # Save smooth errors for convergene check
                    smooth_errors.append(target_b - estim_b)
                    if len(smooth_errors) > 30:
                        smooth_errors = smooth_errors[1:]

                    # Update batch limit with P controller
                    self.dataset.batch_limit += Kp * error + Ki * error_I + Kd * error_D

                    # Unstability detection
                    if not stabilized and self.dataset.batch_limit < 0:
                        Kp *= 0.1
                        Ki *= 0.1
                        Kd *= 0.1
                        stabilized = True

                    # finer low pass filter when closing in
                    if not finer and np.abs(estim_b - target_b) < 1:
                        low_pass_T = 100
                        finer = True

                    # Convergence
                    if finer and np.max(np.abs(smooth_errors)) < converge_threshold:
                        breaking = True
                        break

                    i += 1
                    t = time.time()

                    # Console display (only one per second)
                    if verbose and (t - last_display) > 1.0:
                        last_display = t
                        message = 'Step {:5d}  estim_b ={:5.2f} batch_limit ={:7d}'
                        print(message.format(i,
                                             estim_b,
                                             int(self.dataset.batch_limit)))

                    # Debug plots
                    debug_in.append(int(batch.points[0].shape[0]))
                    debug_out.append(int(self.dataset.batch_limit))
                    debug_b.append(b)
                    debug_estim_b.append(estim_b)

                if breaking:
                    break

            # Plot in case we did not reach convergence
            if not breaking:
                import matplotlib.pyplot as plt

                print("ERROR: It seems that the calibration have not reached convergence. Here are some plot to understand why:")
                print("If you notice unstability, reduce the expected_N value")
                print("If convergece is too slow, increase the expected_N value")

                plt.figure()
                plt.plot(debug_in)
                plt.plot(debug_out)

                plt.figure()
                plt.plot(debug_b)
                plt.plot(debug_estim_b)

                plt.show()

                a = 1/0


            # Use collected neighbor histogram to get neighbors limit
            cumsum = np.cumsum(neighb_hists.T, axis=0)
            percentiles = np.sum(cumsum < (untouched_ratio * cumsum[hist_n - 1, :]), axis=0)
            self.dataset.neighborhood_limits = percentiles


            if verbose:

                # Crop histogram
                while np.sum(neighb_hists[:, -1]) == 0:
                    neighb_hists = neighb_hists[:, :-1]
                hist_n = neighb_hists.shape[1]

                print('\n**************************************************\n')
                line0 = 'neighbors_num '
                for layer in range(neighb_hists.shape[0]):
                    line0 += '|  layer {:2d}  '.format(layer)
                print(line0)
                for neighb_size in range(hist_n):
                    line0 = '     {:4d}     '.format(neighb_size)
                    for layer in range(neighb_hists.shape[0]):
                        if neighb_size > percentiles[layer]:
                            color = bcolors.FAIL
                        else:
                            color = bcolors.OKGREEN
                        line0 += '|{:}{:10d}{:}  '.format(color,
                                                         neighb_hists[layer, neighb_size],
                                                         bcolors.ENDC)

                    print(line0)

                print('\n**************************************************\n')
                print('\nchosen neighbors limits: ', percentiles)
                print()

            # Save batch_limit dictionary
            if self.dataset.use_potentials:
                sampler_method = 'potentials'
            else:
                sampler_method = 'random'
            key = '{:s}_{:.3f}_{:.3f}_{:d}'.format(sampler_method,
                                                   self.dataset.config.in_radius,
                                                   self.dataset.config.first_subsampling_dl,
                                                   self.dataset.config.batch_num)
            batch_lim_dict[key] = float(self.dataset.batch_limit)
            with open(batch_lim_file, 'wb') as file:
                pickle.dump(batch_lim_dict, file)

            # Save neighb_limit dictionary
            for layer_ind in range(self.dataset.config.num_layers):
                dl = self.dataset.config.first_subsampling_dl * (2 ** layer_ind)
                if self.dataset.config.deform_layers[layer_ind]:
                    r = dl * self.dataset.config.deform_radius
                else:
                    r = dl * self.dataset.config.conv_radius
                key = '{:.3f}_{:.3f}'.format(dl, r)
                neighb_lim_dict[key] = self.dataset.neighborhood_limits[layer_ind]
            with open(neighb_lim_file, 'wb') as file:
                pickle.dump(neighb_lim_dict, file)


        print('Calibration done in {:.1f}s\n'.format(time.time() - t0))
        return


class ISPRSCustomBatch:
    """Custom batch definition with memory pinning for S3DIS"""

    def __init__(self, input_list):

        # Get rid of batch dimension
        input_list = input_list[0]

        # Number of layers
        L = (len(input_list) - 7) // 5

        # Extract input tensors from the list of numpy array
        ind = 0
        self.points = [torch.from_numpy(nparray) for nparray in input_list[ind:ind+L]]
        ind += L
        self.neighbors = [torch.from_numpy(nparray) for nparray in input_list[ind:ind+L]]
        ind += L
        self.pools = [torch.from_numpy(nparray) for nparray in input_list[ind:ind+L]]
        ind += L
        self.upsamples = [torch.from_numpy(nparray) for nparray in input_list[ind:ind+L]]
        ind += L
        self.lengths = [torch.from_numpy(nparray) for nparray in input_list[ind:ind+L]]
        ind += L
        self.features = torch.from_numpy(input_list[ind])
        ind += 1
        self.labels = torch.from_numpy(input_list[ind])
        ind += 1
        self.scales = torch.from_numpy(input_list[ind])
        ind += 1
        self.rots = torch.from_numpy(input_list[ind])
        ind += 1
        self.cloud_inds = torch.from_numpy(input_list[ind])
        ind += 1
        self.center_inds = torch.from_numpy(input_list[ind])
        ind += 1
        self.input_inds = torch.from_numpy(input_list[ind])

        return

    def pin_memory(self):
        """
        Manual pinning of the memory
        """

        self.points = [in_tensor.pin_memory() for in_tensor in self.points]
        self.neighbors = [in_tensor.pin_memory() for in_tensor in self.neighbors]
        self.pools = [in_tensor.pin_memory() for in_tensor in self.pools]
        self.upsamples = [in_tensor.pin_memory() for in_tensor in self.upsamples]
        self.lengths = [in_tensor.pin_memory() for in_tensor in self.lengths]
        self.features = self.features.pin_memory()
        self.labels = self.labels.pin_memory()
        self.scales = self.scales.pin_memory()
        self.rots = self.rots.pin_memory()
        self.cloud_inds = self.cloud_inds.pin_memory()
        self.center_inds = self.center_inds.pin_memory()
        self.input_inds = self.input_inds.pin_memory()

        return self

    def to(self, device):

        self.points = [in_tensor.to(device) for in_tensor in self.points]
        self.neighbors = [in_tensor.to(device) for in_tensor in self.neighbors]
        self.pools = [in_tensor.to(device) for in_tensor in self.pools]
        self.upsamples = [in_tensor.to(device) for in_tensor in self.upsamples]
        self.lengths = [in_tensor.to(device) for in_tensor in self.lengths]
        self.features = self.features.to(device)
        self.labels = self.labels.to(device)
        self.scales = self.scales.to(device)
        self.rots = self.rots.to(device)
        self.cloud_inds = self.cloud_inds.to(device)
        self.center_inds = self.center_inds.to(device)
        self.input_inds = self.input_inds.to(device)

        return self

    def unstack_points(self, layer=None):
        """Unstack the points"""
        return self.unstack_elements('points', layer)

    def unstack_neighbors(self, layer=None):
        """Unstack the neighbors indices"""
        return self.unstack_elements('neighbors', layer)

    def unstack_pools(self, layer=None):
        """Unstack the pooling indices"""
        return self.unstack_elements('pools', layer)

    def unstack_elements(self, element_name, layer=None, to_numpy=True):
        """
        Return a list of the stacked elements in the batch at a certain layer. If no layer is given, then return all
        layers
        """

        if element_name == 'points':
            elements = self.points
        elif element_name == 'neighbors':
            elements = self.neighbors
        elif element_name == 'pools':
            elements = self.pools[:-1]
        else:
            raise ValueError('Unknown element name: {:s}'.format(element_name))

        all_p_list = []
        for layer_i, layer_elems in enumerate(elements):

            if layer is None or layer == layer_i:

                i0 = 0
                p_list = []
                if element_name == 'pools':
                    lengths = self.lengths[layer_i+1]
                else:
                    lengths = self.lengths[layer_i]

                for b_i, length in enumerate(lengths):

                    elem = layer_elems[i0:i0 + length]
                    if element_name == 'neighbors':
                        elem[elem >= self.points[layer_i].shape[0]] = -1
                        elem[elem >= 0] -= i0
                    elif element_name == 'pools':
                        elem[elem >= self.points[layer_i].shape[0]] = -1
                        elem[elem >= 0] -= torch.sum(self.lengths[layer_i][:b_i])
                    i0 += length

                    if to_numpy:
                        p_list.append(elem.numpy())
                    else:
                        p_list.append(elem)

                if layer == layer_i:
                    return p_list

                all_p_list.append(p_list)

        return all_p_list


def ISPRSCollate(batch_data):
    return ISPRSCustomBatch(batch_data)


# ----------------------------------------------------------------------------------------------------------------------
#
#           Debug functions
#       \*********************/


def debug_upsampling(dataset, loader):
    """Shows which labels are sampled according to strategy chosen"""


    for epoch in range(10):

        for batch_i, batch in enumerate(loader):

            pc1 = batch.points[1].numpy()
            pc2 = batch.points[2].numpy()
            up1 = batch.upsamples[1].numpy()

            print(pc1.shape, '=>', pc2.shape)
            print(up1.shape, np.max(up1))

            pc2 = np.vstack((pc2, np.zeros_like(pc2[:1, :])))

            # Get neighbors distance
            p0 = pc1[10, :]
            neighbs0 = up1[10, :]
            neighbs0 = pc2[neighbs0, :] - p0
            d2 = np.sum(neighbs0 ** 2, axis=1)

            print(neighbs0.shape)
            print(neighbs0[:5])
            print(d2[:5])

            print('******************')
        print('*******************************************')

    _, counts = np.unique(dataset.input_labels, return_counts=True)
    print(counts)


def debug_timing(dataset, loader):
    """Timing of generator function"""

    t = [time.time()]
    last_display = time.time()
    mean_dt = np.zeros(2)
    estim_b = dataset.config.batch_num
    estim_N = 0

    for epoch in range(10):

        for batch_i, batch in enumerate(loader):
            # print(batch_i, tuple(points.shape),  tuple(normals.shape), labels, indices, in_sizes)

            # New time
            t = t[-1:]
            t += [time.time()]

            # Update estim_b (low pass filter)
            estim_b += (len(batch.cloud_inds) - estim_b) / 100
            estim_N += (batch.features.shape[0] - estim_N) / 10

            # Pause simulating computations
            time.sleep(0.05)
            t += [time.time()]

            # Average timing
            mean_dt = 0.9 * mean_dt + 0.1 * (np.array(t[1:]) - np.array(t[:-1]))

            # Console display (only one per second)
            if (t[-1] - last_display) > -1.0:
                last_display = t[-1]
                message = 'Step {:08d} -> (ms/batch) {:8.2f} {:8.2f} / batch = {:.2f} - {:.0f}'
                print(message.format(batch_i,
                                     1000 * mean_dt[0],
                                     1000 * mean_dt[1],
                                     estim_b,
                                     estim_N))

        print('************* Epoch ended *************')

    _, counts = np.unique(dataset.input_labels, return_counts=True)
    print(counts)


def debug_show_clouds(dataset, loader):


    for epoch in range(10):

        clouds = []
        cloud_normals = []
        cloud_labels = []

        L = dataset.config.num_layers

        for batch_i, batch in enumerate(loader):

            # Print characteristics of input tensors
            print('\nPoints tensors')
            for i in range(L):
                print(batch.points[i].dtype, batch.points[i].shape)
            print('\nNeigbors tensors')
            for i in range(L):
                print(batch.neighbors[i].dtype, batch.neighbors[i].shape)
            print('\nPools tensors')
            for i in range(L):
                print(batch.pools[i].dtype, batch.pools[i].shape)
            print('\nStack lengths')
            for i in range(L):
                print(batch.lengths[i].dtype, batch.lengths[i].shape)
            print('\nFeatures')
            print(batch.features.dtype, batch.features.shape)
            print('\nLabels')
            print(batch.labels.dtype, batch.labels.shape)
            print('\nAugment Scales')
            print(batch.scales.dtype, batch.scales.shape)
            print('\nAugment Rotations')
            print(batch.rots.dtype, batch.rots.shape)
            print('\nModel indices')
            print(batch.model_inds.dtype, batch.model_inds.shape)

            print('\nAre input tensors pinned')
            print(batch.neighbors[0].is_pinned())
            print(batch.neighbors[-1].is_pinned())
            print(batch.points[0].is_pinned())
            print(batch.points[-1].is_pinned())
            print(batch.labels.is_pinned())
            print(batch.scales.is_pinned())
            print(batch.rots.is_pinned())
            print(batch.model_inds.is_pinned())

            show_input_batch(batch)

        print('*******************************************')

    _, counts = np.unique(dataset.input_labels, return_counts=True)
    print(counts)


def debug_batch_and_neighbors_calib(dataset, loader):
    """Timing of generator function"""

    t = [time.time()]
    last_display = time.time()
    mean_dt = np.zeros(2)

    for epoch in range(10):

        for batch_i, input_list in enumerate(loader):
            # print(batch_i, tuple(points.shape),  tuple(normals.shape), labels, indices, in_sizes)

            # New time
            t = t[-1:]
            t += [time.time()]

            # Pause simulating computations
            time.sleep(0.01)
            t += [time.time()]

            # Average timing
            mean_dt = 0.9 * mean_dt + 0.1 * (np.array(t[1:]) - np.array(t[:-1]))

            # Console display (only one per second)
            if (t[-1] - last_display) > 1.0:
                last_display = t[-1]
                message = 'Step {:08d} -> Average timings (ms/batch) {:8.2f} {:8.2f} '
                print(message.format(batch_i,
                                     1000 * mean_dt[0],
                                     1000 * mean_dt[1]))

        print('************* Epoch ended *************')

    _, counts = np.unique(dataset.input_labels, return_counts=True)
    print(counts)
