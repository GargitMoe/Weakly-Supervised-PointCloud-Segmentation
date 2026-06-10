#
#
#      0=================================0
#      |    Kernel Point Convolutions    |
#      0=================================0
#
#
# ----------------------------------------------------------------------------------------------------------------------
#
#      Class handling the training of any model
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


# Basic libs
import torch
import torch.nn as nn
import numpy as np
import pickle
import os
from os import makedirs, remove
from os.path import exists, join
import time
import sys
from datetime import datetime, timedelta, timezone
# PLY reader
from utils.ply import read_ply, write_ply

# Metrics
from utils.metrics import IoU_from_confusions, fast_confusion, metrics
from utils.config import Config
from sklearn.neighbors import KDTree

from models.blocks import KPConv

# 获取当前UTC时间，并转换为东八区
utc_time = datetime.now(timezone.utc)
east8_time = utc_time.astimezone(timezone(timedelta(hours=8)))
# 生成时间字符串
time_str = east8_time.strftime('results/LogPL_%Y-%m-%d_%H-%M-%S')
# ----------------------------------------------------------------------------------------------------------------------
#
#           Trainer Class
#       \*******************/
#


class ModelTrainer:

    # Initialization methods
    # ------------------------------------------------------------------------------------------------------------------

    def __init__(self, net, config, chkp_path=None, finetune=False, on_gpu=True):
        """
        Initialize training parameters and reload previous model for restore/finetune
        :param net: network object
        :param config: configuration object
        :param chkp_path: path to the checkpoint that needs to be loaded (None for new training)
        :param finetune: finetune from checkpoint (True) or restore training from checkpoint (False)
        :param on_gpu: Train on GPU or CPU
        """

        ############
        # Parameters
        ############
        self.path ='/root/Desktop/KPConv-PyTorch/Data/Vaihingen3D_RGB/Area_1'
                # Parameter
        dl = config.first_subsampling_dl
        
        # Create path for files
        self.tree_path = join(self.path, 'input_{:.3f}'.format(dl))
        # Epoch index
        self.epoch = 0
        self.step = 0
        self.usingCurrentPL=0
        # Optimizer with specific learning rate for deformable KPConv
        deform_params = [v for k, v in net.named_parameters() if 'offset' in k]
        other_params = [v for k, v in net.named_parameters() if 'offset' not in k]
        deform_lr = config.learning_rate * config.deform_lr_factor
        self.optimizer = torch.optim.SGD([{'params': other_params},
                                          {'params': deform_params, 'lr': deform_lr}],
                                         lr=config.learning_rate,
                                         momentum=config.momentum,
                                         weight_decay=config.weight_decay)

        # Choose to train on CPU or GPU
        if on_gpu and torch.cuda.is_available():
            self.device = torch.device("cuda:0")
        else:
            self.device = torch.device("cpu")
        net.to(self.device)

        ##########################
        # Load previous checkpoint
        ##########################

        if (chkp_path is not None):
            if finetune:
                checkpoint = torch.load(chkp_path)
                net.load_state_dict(checkpoint['model_state_dict'])
                net.train()
                print("Model restored and ready for finetuning.")
            else:
                checkpoint = torch.load(chkp_path)
                net.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.epoch = checkpoint['epoch']
                net.train()
                print("Model and training state restored.")

        # Path of the result folder
        if config.saving:
            if config.saving_path is None:
                config.saving_path = time_str
            if not exists(config.saving_path):
                makedirs(config.saving_path)
            config.save()

        return

    # Training main method
    # ------------------------------------------------------------------------------------------------------------------

    def train(self, net, training_loader, val_loader, config):
        """
        Train the model on a particular dataset.
        """
        acc_threshold=0.99
        active_added = False
        ################
        # Initialization
        ################
        print("Generate PL?",config.GeneratePseudoLabel)
        if config.saving:
            # Training log file
            with open(join(config.saving_path, 'training.txt'), "w") as file:
                file.write('epochs steps out_loss offset_loss train_accuracy time\n')

            # Killing file (simply delete this file when you want to stop the training)
            PID_file = join(config.saving_path, 'running_PID.txt')
            if not exists(PID_file):
                with open(PID_file, "w") as file:
                    file.write('Launched with PyCharm')

            # Checkpoints directory
            checkpoint_directory = join(config.saving_path, 'checkpoints')
            if not exists(checkpoint_directory):
                makedirs(checkpoint_directory)
        else:
            checkpoint_directory = None
            PID_file = None

        # Loop variables
        t0 = time.time()
        t = [time.time()]
        last_display = time.time()
        mean_dt = np.zeros(1)
    
        # Start training loop
        for epoch in range(config.max_epoch):
            epoch_acc=0
            # Remove File for kill signal
            if epoch == config.max_epoch - 1 and exists(PID_file):
                remove(PID_file)

            self.step = 0
            for i,batch in enumerate(training_loader):

                # Check kill signal (running_PID.txt deleted)
                if config.saving and not exists(PID_file):
                    continue

                ##################
                # Processing batch
                ##################

                # New time
                t = t[-1:]
                t += [time.time()]

                if 'cuda' in self.device.type:
                    batch.to(self.device)
                # zero the parameter gradients
                self.optimizer.zero_grad()

                # Forward pass
                outputs = net(batch, config)
                ###  config.GeneratePseudoLabel is a boolean
                #只有初始状态且生成过动态伪标签才开始使用伪标签,直接整合用新的损失
                loss = net.NewLossCurrentPseudoLabelAL(outputs, batch.labels, batch.input_inds, self.epoch, config)
                ###在初始训练时，不使用任何伪标签。
                # loss = net.EachBatchPseudoloss(outputs, batch.labels)
                acc = net.accuracy(outputs, batch.labels)
                
                t += [time.time()]

                # Backward + optimize
                loss.backward()
                weak_label_mask = (batch.labels == -1)  # mask for weakly labeled points (-1 indicates weak label)
                weak_label_count = weak_label_mask.sum().item()  # count the number of weak labels in this batch
                total_label_count = batch.labels.shape[0]  # total number of labels in the batch
                weak_label_percentage = (weak_label_count / total_label_count) * 100  # percentage of weak labels

                # Print information about weak labels every N batches (e.g., every 10th batch)
                if i % 100 == 0:  # 每 100 个批次打印一次
                    print(f"Training Batch {i}: {weak_label_count}/{total_label_count} ({weak_label_percentage:.2f}%) weakly labeled points")
                if config.grad_clip_norm > 0:
                    #torch.nn.utils.clip_grad_norm_(net.parameters(), config.grad_clip_norm)
                    torch.nn.utils.clip_grad_value_(net.parameters(), config.grad_clip_norm)
                self.optimizer.step()

                
                torch.cuda.empty_cache()
                torch.cuda.synchronize(self.device)

                t += [time.time()]

                # Average timing
                if self.step < 2:
                    mean_dt = np.array(t[1:]) - np.array(t[:-1])
                else:
                    mean_dt = 0.9 * mean_dt + 0.1 * (np.array(t[1:]) - np.array(t[:-1]))

                # Console display (only one per second)
                if (t[-1] - last_display) > 1.0:
                    last_display = t[-1]
                    message = 'e{:03d}-i{:04d} => L={:.3f} acc={:3.0f}% / t(ms): {:5.1f} {:5.1f} {:5.1f})'
                    print(message.format(self.epoch, self.step,
                                         loss.item(),
                                         100*acc,
                                         1000 * mean_dt[0],
                                         1000 * mean_dt[1],
                                         1000 * mean_dt[2]))

                # Log file
                if config.saving:
                    with open(join(config.saving_path, 'training.txt'), "a") as file:
                        message = '{:d} {:d} {:.3f} {:.3f} {:.3f} {:.3f}\n'
                        file.write(message.format(self.epoch,
                                                  self.step,
                                                  net.output_loss,
                                                  net.reg_loss,
                                                  acc,
                                                  t[-1] - t0))

                epoch_acc=epoch_acc+acc
                self.step += 1

            ##############
            # End of epoch
            ##############
            # if config.GeneratePseudoLabel:
            #     if acc>acc_threshold:
            #         consecutive_counter+=1
            #     else:
            #         consecutive_counter=0
            # Check kill signal (running_PID.txt deleted)
            if config.saving and not exists(PID_file):
                break

            # Update learning rate
            if self.epoch in config.lr_decays:
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] *= config.lr_decays[self.epoch]
            
            avgepoch_acc = epoch_acc/500
            print("Epoch avg ACC:",avgepoch_acc)
            if config.GeneratePseudoLabel is True and avgepoch_acc>acc_threshold and self.epoch>69:
                self.Generate_CurrentPseudoLabel(net, training_loader, config)
                self.usingCurrentPL=1
            if (self.epoch+1) % 10== 0 and self.epoch<40:
                self.Generate_TrainingPreds(net, training_loader, config)
            # Update epoch
            if epoch == 11 and not active_added and config.UsingStepActiveLearning:
                print("[AL] Recomputing Uncertainty (TOD-KL + Complexity) and Updating Labels...")
                
                def entropy_from_probs(p, eps=1e-9):
                    """p 已经是 softmax 后的概率 (N, C)"""
                    p = np.clip(p, eps, 1.0)
                    return -(p * np.log(p)).sum(1)          # (N,)

                def FPS(xyz, M, init_idx=None):
                    """XYZ‑FPS，无参版本"""
                    N = xyz.shape[0]
                    sel = np.zeros(M, dtype=np.int64)
                    dist = np.full(N, 1e10)
                    sel[0] = np.random.randint(0, N) if init_idx is None else init_idx
                    for i in range(1, M):
                        d = ((xyz - xyz[sel[i-1]])**2).sum(1)
                        dist = np.minimum(dist, d)
                        sel[i] = np.argmax(dist)
                    return sel

                def compute_kl_divergence(p_t, p_t_T, epsilon=1e-10):
                    p_t = np.clip(p_t, epsilon, 1.0)
                    p_t_T = np.clip(p_t_T, epsilon, 1.0)
                    return np.sum(p_t * np.log(p_t / p_t_T), axis=1)

                # 计算 TOD-KL 结果 (read multiple pred PLYs)
                tod_values = None
                epochs = list(range(10, 31, 10))
                base_epoch = epochs[0]
                pred_dir = config.saving_path  #这里实际上还没有，这里指的是每十轮preds的文件，实际上是更上一层，就是训练日志，所以这里可以改为saving_path?
                #注意到日志输出在：time_str = east8_time.strftime('results/LogPL_%Y-%m-%d_%H-%M-%S'),    且 config.saving_path = time_str
                pred_files = [f for f in os.listdir(os.path.join(pred_dir, f"train_preds_{base_epoch}")) if f.endswith('.ply')]

                for file in pred_files:
                    for i in range(len(epochs)-1):
                        data_t = read_ply(os.path.join(pred_dir, f"train_preds_{epochs[i]}", file))
                        data_t_T = read_ply(os.path.join(pred_dir, f"train_preds_{epochs[i+1]}", file))
                        cls_names = sorted([n for n in data_t.dtype.names if n.startswith('cls')], key=lambda x: int(x[3:]))
                        probs_t = np.vstack([data_t[n] for n in cls_names]).T
                        probs_t_T = np.vstack([data_t_T[n] for n in cls_names]).T

                        kl_val = compute_kl_divergence(probs_t, probs_t_T)
                        if tod_values is None:
                            tod_values = kl_val
                        else:
                            tod_values += kl_val

                    # 读取 complexity
                    complexity_dir = '/root/Desktop/KPConv-PyTorch/Data/Vaihingen3D_RGB/Area_1/Complexity'
                    cmp_file = os.path.join(complexity_dir, file.replace('.ply', '_complexity_32.ply'))  ##还没有complexity_dir，但应该直接一个绝对地址即可
                    #/root/Desktop/KPConv-PyTorch/Data/Vaihingen3D_RGB/Area_1/Complexity
                    cmp_data = read_ply(cmp_file)
                    cmp_vals = cmp_data['complexity']

                    # 加权融合
                    tod_norm = (tod_values - tod_values.min()) / (tod_values.max() - tod_values.min() + 1e-12)
                    cmp_norm = (cmp_vals - cmp_vals.min()) / (cmp_vals.max() - cmp_vals.min() + 1e-12)
                    final_uncertainty = 0.7 * tod_norm + 0.3 * cmp_norm
                    full_label_path = '/root/Desktop/KPConv-PyTorch/Data/Vaihingen3D_RGB/Area_1/input_0.400/Vaihingen3D_training.ply'
                    # prev_label_path = '/root/Desktop/KPConv-PyTorch/Data/Vaihingen3D_RGB/Area_1/input_0.400/weakLabelInput_0.999/Vaihingen3D_training.ply'
                    prev_label_path_tree = join(self.tree_path, 'NoMinweakLabelInput_{:.3f}'.format(config.weak_label_prob))
                    prev_label_path = join(prev_label_path_tree, 'Vaihingen3D_training.ply')
                    # 读取 prev_label 和 gt_label
                    full_label = read_ply(full_label_path)['class']  #这个是绝对地址/root/Desktop/KPConv-PyTorch/Data/Vaihingen3D_RGB/Area_1/input_0.400/Vaihingen3D_training.ply
                    prev_label = read_ply(prev_label_path)['class']  #其实我希望不同比例的prev_label_path不一样，
                    #self.path ='/root/Desktop/KPConv-PyTorch/Data/Vaihingen3D_RGB/Area_1'
                    #tree_path = join(self.path, 'input_{:.3f}'.format(dl))
                    #是类似这样的：weaktreeAL_path = join(tree_path, 'weakLabelInput_{:.3f}'.format(self.weak_label_prob))

                    # 修改主动学习标签选择部分
                    new_label = -np.ones_like(prev_label)  # 初始化为全-1
                    np.random.seed(42)

                    # 1. 首先从prev_label中保持每类50%的基础标注
                    remaining_points = []  # 存储所有未被选中的点
                    total_new_points = 0  # 记录总共需要通过不确定性选择的点数

                    # 对prev_label中的每个类别进行处理(问题来了，prev_label中没有任何0标注的点，那么0标注就不会被读取，但0类别会作为候选点吗？)
                    for cls in np.unique(prev_label):
                        if cls == -1:  # 跳过未标注点
                            continue
                        
                        # 获取该类别在prev_label中的所有点
                        cls_mask = (prev_label == cls)
                        cls_points = np.where(cls_mask)[0]
                        
                        if len(cls_points) == 0:
                            continue
                            
                        # 计算需要保留的点数（50%，但至少5个）
                        n_keep = max(0, int(len(cls_points) * 0.5))
                        # n_keep = int(len(cls_points) * 0.5)
                        # 随机选择要保留的点
                        selected_indices = np.random.choice(cls_points, size=n_keep, replace=False)
                        
                        # 保存选中点的标签
                        new_label[selected_indices] = full_label[selected_indices]
                        
                        total_new_points += (len(cls_points) - n_keep)
                    candidate_mask = (prev_label == -1) & (new_label == -1)  ##按理说0会作为候选点在此处
                    candidate_indices = np.where(candidate_mask)[0]

                    # 2. 在所有未标注点中根据不确定性全局选择
                    if total_new_points > 0:
                        sel_uncertainty = final_uncertainty[candidate_indices]
                        sel_inds = candidate_indices[np.argsort(-sel_uncertainty)[:total_new_points]]
                        new_label[sel_inds] = full_label[sel_inds]
                    # 主动学习补齐机制：确保每个类别至少有10个点
                    min_points_per_class = 10
                    all_classes = np.unique(full_label)

                    for cls in all_classes:
                        if cls == -1:
                            continue

                        # 当前类别的已标注点数量
                        current_count = np.sum(new_label == cls)

                        if current_count < min_points_per_class:

                            # 找到该类别中未被标注的所有点索引
                            candidate_cls_indices = np.where((full_label == cls) & (new_label == -1))[0]

                            if len(candidate_cls_indices) == 0:
                                print(f"[Warning] 类别 {cls} 无可用点用于补齐")
                                continue

                            # 计算不确定性，从高到低排序
                            sorted_cls_indices = candidate_cls_indices[np.argsort(-final_uncertainty[candidate_cls_indices])]

                            # 选出需要补齐的点
                            n_fill = min(min_points_per_class - current_count, len(sorted_cls_indices))
                            fill_indices = sorted_cls_indices[:n_fill]

                            # 添加标注
                            new_label[fill_indices] = cls

                            print(f"[补齐] 类别 {cls} 补充了 {n_fill} 个点，最终达到 {current_count + n_fill} 个标注点")

                    # 打印统计信息
                    print("\n主动学习标注统计:")
                    print(f"总点数: {len(new_label)}")
                    n_base = np.sum(new_label != -1) - len(selected_points) if 'selected_points' in locals() else np.sum(new_label != -1)
                    print(f"基础标注点数: {n_base}")
                    print(f"不确定性选择点数: {len(selected_points) if 'selected_points' in locals() else 0}")
                    print("\n各类别统计:")
                    for c in np.unique(prev_label):
                        if c == -1:
                            continue
                        orig_count = np.sum(prev_label == c)
                        kept_count = np.sum(new_label == c)
                        print(f"类别 {c}: {kept_count}/{orig_count} ({kept_count/orig_count:.2%})")

                    # 创建新 PLY (overwrite for dataset reload)
                    updated_label_path_tree = join(self.tree_path, 'NoMinweakLabelInput_{:.3f}'.format(config.weak_label_prob))
                    updated_label_path = join(updated_label_path_tree, 'Vaihingen3D_training_AL_0.5Warm_Min10_PL.ply')
                    coords = read_ply(prev_label_path)
                    write_ply(updated_label_path,
                            [coords['x'], coords['y'], coords['z'], new_label],
                            ['x', 'y', 'z', 'class'])
                    print("[AL] Label file updated:", updated_label_path) 
                    # new_label = read_ply(config.updated_label_path)['class']
                    # training_loader.dataset.input_labels = new_label  #我不太确定这是否真的能赋值，不过确实每次潜能值采样是从input_labels这个成员中取值的
                    active_added = True
            self.epoch += 1

            # Saving
            if config.saving:
                # Get current state dict
                save_dict = {'epoch': self.epoch,
                             'model_state_dict': net.state_dict(),
                             'optimizer_state_dict': self.optimizer.state_dict(),
                             'saving_path': config.saving_path}

                # Save current state of the network (for restoring purposes)
                checkpoint_path = join(checkpoint_directory, 'current_chkp.tar')
                torch.save(save_dict, checkpoint_path)

                # Save checkpoints occasionally
                if (self.epoch + 1) % config.checkpoint_gap == 0:
                    checkpoint_path = join(checkpoint_directory, 'chkp_{:04d}.tar'.format(self.epoch + 1))
                    torch.save(save_dict, checkpoint_path)

            # Validation
            net.eval()
            self.validation(net, val_loader, config)
            
            net.train()

        print('Finished Training')
        return

    # Validation methods
    # ------------------------------------------------------------------------------------------------------------------

    def validation(self, net, val_loader, config: Config):

        if config.dataset_task == 'classification':
            self.object_classification_validation(net, val_loader, config)
        elif config.dataset_task == 'segmentation':
            self.object_segmentation_validation(net, val_loader, config)
        elif config.dataset_task == 'cloud_segmentation':
            self.cloud_segmentation_validation(net, val_loader, config)
        elif config.dataset_task == 'slam_segmentation':
            self.slam_segmentation_validation(net, val_loader, config)
        else:
            raise ValueError('No validation method implemented for this network type')

    def object_classification_validation(self, net, val_loader, config):
        """
        Perform a round of validation and show/save results
        :param net: network object
        :param val_loader: data loader for validation set
        :param config: configuration object
        """

        ############
        # Initialize
        ############

        # Choose validation smoothing parameter (0 for no smothing, 0.99 for big smoothing)
        val_smooth = 0.95

        # Number of classes predicted by the model
        nc_model = config.num_classes
        softmax = torch.nn.Softmax(1)

        # Initialize global prediction over all models
        if not hasattr(self, 'val_probs'):
            self.val_probs = np.zeros((val_loader.dataset.num_models, nc_model))

        #####################
        # Network predictions
        #####################

        probs = []
        targets = []
        obj_inds = []

        t = [time.time()]
        last_display = time.time()
        mean_dt = np.zeros(1)

        # Start validation loop
        for batch in val_loader:

            # New time
            t = t[-1:]
            t += [time.time()]

            if 'cuda' in self.device.type:
                batch.to(self.device)

            # Forward pass
            outputs = net(batch, config)

            # Get probs and labels
            probs += [softmax(outputs).cpu().detach().numpy()]
            targets += [batch.labels.cpu().numpy()]
            obj_inds += [batch.model_inds.cpu().numpy()]
            torch.cuda.synchronize(self.device)

            # Average timing
            t += [time.time()]
            mean_dt = 0.95 * mean_dt + 0.05 * (np.array(t[1:]) - np.array(t[:-1]))

            # Display
            if (t[-1] - last_display) > 1.0:
                last_display = t[-1]
                message = 'Validation : {:.1f}% (timings : {:4.2f} {:4.2f})'
                print(message.format(100 * len(obj_inds) / config.validation_size,
                                     1000 * (mean_dt[0]),
                                     1000 * (mean_dt[1])))

        # Stack all validation predictions
        probs = np.vstack(probs)
        targets = np.hstack(targets)
        obj_inds = np.hstack(obj_inds)

        ###################
        # Voting validation
        ###################

        self.val_probs[obj_inds] = val_smooth * self.val_probs[obj_inds] + (1-val_smooth) * probs

        ############
        # Confusions
        ############

        validation_labels = np.array(val_loader.dataset.label_values)

        # Compute classification results
        C1 = fast_confusion(targets,
                            np.argmax(probs, axis=1),
                            validation_labels)

        # Compute votes confusion
        C2 = fast_confusion(val_loader.dataset.input_labels,
                            np.argmax(self.val_probs, axis=1),
                            validation_labels)


        # Saving (optionnal)
        if config.saving:
            print("Save confusions")
            conf_list = [C1, C2]
            file_list = ['val_confs.txt', 'vote_confs.txt']
            for conf, conf_file in zip(conf_list, file_list):
                test_file = join(config.saving_path, conf_file)
                if exists(test_file):
                    with open(test_file, "a") as text_file:
                        for line in conf:
                            for value in line:
                                text_file.write('%d ' % value)
                        text_file.write('\n')
                else:
                    with open(test_file, "w") as text_file:
                        for line in conf:
                            for value in line:
                                text_file.write('%d ' % value)
                        text_file.write('\n')

        val_ACC = 100 * np.sum(np.diag(C1)) / (np.sum(C1) + 1e-6)
        vote_ACC = 100 * np.sum(np.diag(C2)) / (np.sum(C2) + 1e-6)
        print('Accuracies : val = {:.1f}% / vote = {:.1f}%'.format(val_ACC, vote_ACC))

        return C1

    def cloud_segmentation_validation(self, net, val_loader, config, debug=False):
        """
        Validation method for cloud segmentation models
        """

        ############
        # Initialize
        ############

        t0 = time.time()

        # Choose validation smoothing parameter (0 for no smothing, 0.99 for big smoothing)
        val_smooth = 0.95
        softmax = torch.nn.Softmax(1)

        # Do not validate if dataset has no validation cloud
        if val_loader.dataset.validation_split not in val_loader.dataset.all_splits:
            return

        # Number of classes including ignored labels
        nc_tot = val_loader.dataset.num_classes

        # Number of classes predicted by the model
        nc_model = config.num_classes

        #print(nc_tot)
        #print(nc_model)

        # Initiate global prediction over validation clouds
        if not hasattr(self, 'validation_probs'):
            self.validation_probs = [np.zeros((l.shape[0], nc_model))
                                     for l in val_loader.dataset.input_labels]
            self.val_proportions = np.zeros(nc_model, dtype=np.float32)
            i = 0
            for label_value in val_loader.dataset.label_values:
                if label_value not in val_loader.dataset.ignored_labels:
                    self.val_proportions[i] = np.sum([np.sum(labels == label_value)
                                                      for labels in val_loader.dataset.validation_labels])
                    i += 1

        #####################
        # Network predictions
        #####################

        predictions = []
        targets = []

        t = [time.time()]
        last_display = time.time()
        mean_dt = np.zeros(1)


        t1 = time.time()

        # Start validation loop
        for i, batch in enumerate(val_loader):

            # New time
            t = t[-1:]
            t += [time.time()]

            if 'cuda' in self.device.type:
                batch.to(self.device)

            # Forward pass
            outputs = net(batch, config)

            # Get probs and labels
            
            ###这里就获取的输出的结果。
            stacked_probs = softmax(outputs).cpu().detach().numpy()
            labels = batch.labels.cpu().numpy()
            lengths = batch.lengths[0].cpu().numpy()
            in_inds = batch.input_inds.cpu().numpy()
            cloud_inds = batch.cloud_inds.cpu().numpy()
            torch.cuda.synchronize(self.device)
            # Get predictions and labels per instance
            # ***************************************
            # Use np.unique to count labels
            unique_labels, counts = np.unique(labels, return_counts=True)
            label_distribution = dict(zip(unique_labels, counts))

            # Check the proportion of invalid labels (-1)
            invalid_labels = label_distribution.get(-1, 0)  # Count how many -1 labels (invalid labels)
            total_labels = labels.shape[0]
            invalid_percentage = (invalid_labels / total_labels) * 100

            # Print label statistics every N batches (e.g., every 10th batch)
            if i % 10 == 0:
                print(f"[Validation Batch {i}] Label Distribution: {label_distribution}")
                print(f"[Validation Batch {i}] Invalid labels (-1): {invalid_labels}/{total_labels} ({invalid_percentage:.2f}%)")
            i0 = 0
            for b_i, length in enumerate(lengths):

                # Get prediction
                target = labels[i0:i0 + length]
                probs = stacked_probs[i0:i0 + length]
                inds = in_inds[i0:i0 + length]
                c_i = cloud_inds[b_i]

                # Update current probs in whole cloud
                self.validation_probs[c_i][inds] = val_smooth * self.validation_probs[c_i][inds] \
                                                   + (1 - val_smooth) * probs

                # Stack all prediction for this epoch
                predictions.append(probs)
                targets.append(target)
                i0 += length

            # Average timing
            t += [time.time()]
            mean_dt = 0.95 * mean_dt + 0.05 * (np.array(t[1:]) - np.array(t[:-1]))

            # Display
            if (t[-1] - last_display) > 1.0:
                last_display = t[-1]
                message = 'Validation : {:.1f}% (timings : {:4.2f} {:4.2f})'
                print(message.format(100 * i / config.validation_size,
                                     1000 * (mean_dt[0]),
                                     1000 * (mean_dt[1])))

        t2 = time.time()

        # Confusions for our subparts of validation set
        Confs = np.zeros((len(predictions), nc_tot, nc_tot), dtype=np.int32)
        for i, (probs, truth) in enumerate(zip(predictions, targets)):

            # Insert false columns for ignored labels
            for l_ind, label_value in enumerate(val_loader.dataset.label_values):
                if label_value in val_loader.dataset.ignored_labels:
                    probs = np.insert(probs, l_ind, 0, axis=1)

            # Predicted labels
            preds = val_loader.dataset.label_values[np.argmax(probs, axis=1)]

            # Confusions
            Confs[i, :, :] = fast_confusion(truth, preds, val_loader.dataset.label_values).astype(np.int32)


        t3 = time.time()

        # Sum all confusions
        C = np.sum(Confs, axis=0).astype(np.float32)

        # Remove ignored labels from confusions
        for l_ind, label_value in reversed(list(enumerate(val_loader.dataset.label_values))):
            if label_value in val_loader.dataset.ignored_labels:
                C = np.delete(C, l_ind, axis=0)
                C = np.delete(C, l_ind, axis=1)

        # Balance with real validation proportions
        C *= np.expand_dims(self.val_proportions / (np.sum(C, axis=1) + 1e-6), 1)


        t4 = time.time()

        # Objects IoU
        IoUs = IoU_from_confusions(C)
        PRE, REC, F1, IoU, ACC,OA = metrics(C)
        t5 = time.time()

        # Saving (optionnal)
        if config.saving:

            # Name of saving file
            test_file = join(config.saving_path, 'val_IoUs.txt')

            # Line to write:
            line = ''
            for IoU in IoUs:
                line += '{:.3f} '.format(IoU)
            line = line + '\n'

            # Write in file
            if exists(test_file):
                with open(test_file, "a") as text_file:
                    text_file.write(line)
            else:
                with open(test_file, "w") as text_file:
                    text_file.write(line)

            # Save potentials
            if val_loader.dataset.use_potentials:
                pot_path = join(config.saving_path, 'potentials')
                if not exists(pot_path):
                    makedirs(pot_path)
                files = val_loader.dataset.files
                for i, file_path in enumerate(files):
                    pot_points = np.array(val_loader.dataset.pot_trees[i].data, copy=False)
                    cloud_name = file_path.split('/')[-1]
                    pot_name = join(pot_path, cloud_name)
                    pots = val_loader.dataset.potentials[i].numpy().astype(np.float32)
                    write_ply(pot_name,
                            [pot_points.astype(np.float32), pots],
                            ['x', 'y', 'z', 'pots'])

        t6 = time.time()

        # Print instance mean
        mIoU = 100 * np.mean(IoUs)
        print('{:s} mean IoU = {:.1f}%'.format(config.dataset, mIoU))
        print('{:s} OA = {:.1f}%'.format(config.dataset, 100 * np.mean(OA)))
        print('{:s} F1 = {:.1f}%'.format(config.dataset, 100 * np.mean(F1)))
        # Save predicted cloud occasionally
        if config.saving and (self.epoch + 1) % config.checkpoint_gap == 0:
            val_path = join(config.saving_path, 'val_preds_{:d}'.format(self.epoch + 1))
            if not exists(val_path):
                makedirs(val_path)
            files = val_loader.dataset.files
            for i, file_path in enumerate(files):

                # Get points
                points = val_loader.dataset.load_evaluation_points(file_path)
                print("validation points length", points.shape[0])
                # Get probs on our own ply points
                sub_probs = self.validation_probs[i]

                # Insert false columns for ignored labels
                for l_ind, label_value in enumerate(val_loader.dataset.label_values):
                    if label_value in val_loader.dataset.ignored_labels:
                        sub_probs = np.insert(sub_probs, l_ind, 0, axis=1)
                print("validation sub_probs length",sub_probs.shape[0])
                # Get the predicted labels
                sub_preds = val_loader.dataset.label_values[np.argmax(sub_probs, axis=1).astype(np.int32)]

                # Reproject preds on the evaluations points
                preds = (sub_preds[val_loader.dataset.test_proj[i]]).astype(np.int32)
                print("validation preds length",preds.shape[0])
                # Path of saved validation file
                cloud_name = file_path.split('/')[-1]
                val_name = join(val_path, cloud_name)

                # Save file
                labels = val_loader.dataset.validation_labels[i].astype(np.int32)
                write_ply(val_name,
                          [points, preds, labels],
                          ['x', 'y', 'z', 'preds', 'class'])

        return

    def slam_segmentation_validation(self, net, val_loader, config, debug=True):
        """
        Validation method for slam segmentation models
        """

        ############
        # Initialize
        ############

        t0 = time.time()

        # Do not validate if dataset has no validation cloud
        if val_loader is None:
            return

        # Choose validation smoothing parameter (0 for no smothing, 0.99 for big smoothing)
        val_smooth = 0.95
        softmax = torch.nn.Softmax(1)

        # Create folder for validation predictions
        if not exists (join(config.saving_path, 'val_preds')):
            makedirs(join(config.saving_path, 'val_preds'))

        # initiate the dataset validation containers
        val_loader.dataset.val_points = []
        val_loader.dataset.val_labels = []

        # Number of classes including ignored labels
        nc_tot = val_loader.dataset.num_classes

        #####################
        # Network predictions
        #####################

        predictions = []
        targets = []
        inds = []
        val_i = 0

        t = [time.time()]
        last_display = time.time()
        mean_dt = np.zeros(1)


        t1 = time.time()

        # Start validation loop
        for i, batch in enumerate(val_loader):

            # New time
            t = t[-1:]
            t += [time.time()]

            if 'cuda' in self.device.type:
                batch.to(self.device)

            # Forward pass
            outputs = net(batch, config)

            # Get probs and labels
            stk_probs = softmax(outputs).cpu().detach().numpy()
            lengths = batch.lengths[0].cpu().numpy()
            f_inds = batch.frame_inds.cpu().numpy()
            r_inds_list = batch.reproj_inds
            r_mask_list = batch.reproj_masks
            labels_list = batch.val_labels
            torch.cuda.synchronize(self.device)

            # Get predictions and labels per instance
            # ***************************************

            i0 = 0
            for b_i, length in enumerate(lengths):

                # Get prediction
                probs = stk_probs[i0:i0 + length]
                proj_inds = r_inds_list[b_i]
                proj_mask = r_mask_list[b_i]
                frame_labels = labels_list[b_i]
                s_ind = f_inds[b_i, 0]
                f_ind = f_inds[b_i, 1]

                # Project predictions on the frame points
                proj_probs = probs[proj_inds]

                # Safe check if only one point:
                if proj_probs.ndim < 2:
                    proj_probs = np.expand_dims(proj_probs, 0)

                # Insert false columns for ignored labels
                for l_ind, label_value in enumerate(val_loader.dataset.label_values):
                    if label_value in val_loader.dataset.ignored_labels:
                        proj_probs = np.insert(proj_probs, l_ind, 0, axis=1)

                # Predicted labels
                preds = val_loader.dataset.label_values[np.argmax(proj_probs, axis=1)]

                # Save predictions in a binary file
                filename = '{:s}_{:07d}.npy'.format(val_loader.dataset.sequences[s_ind], f_ind)
                filepath = join(config.saving_path, 'val_preds', filename)
                if exists(filepath):
                    frame_preds = np.load(filepath)
                else:
                    frame_preds = np.zeros(frame_labels.shape, dtype=np.uint8)
                frame_preds[proj_mask] = preds.astype(np.uint8)
                np.save(filepath, frame_preds)

                # Save some of the frame pots
                if f_ind % 20 == 0:
                    seq_path = join(val_loader.dataset.path, 'sequences', val_loader.dataset.sequences[s_ind])
                    velo_file = join(seq_path, 'velodyne', val_loader.dataset.frames[s_ind][f_ind] + '.bin')
                    frame_points = np.fromfile(velo_file, dtype=np.float32)
                    frame_points = frame_points.reshape((-1, 4))
                    write_ply(filepath[:-4] + '_pots.ply',
                              [frame_points[:, :3], frame_labels, frame_preds],
                              ['x', 'y', 'z', 'gt', 'pre'])

                # Update validation confusions
                frame_C = fast_confusion(frame_labels,
                                         frame_preds.astype(np.int32),
                                         val_loader.dataset.label_values)
                val_loader.dataset.val_confs[s_ind][f_ind, :, :] = frame_C

                # Stack all prediction for this epoch
                predictions += [preds]
                targets += [frame_labels[proj_mask]]
                inds += [f_inds[b_i, :]]
                val_i += 1
                i0 += length

            # Average timing
            t += [time.time()]
            mean_dt = 0.95 * mean_dt + 0.05 * (np.array(t[1:]) - np.array(t[:-1]))

            # Display
            if (t[-1] - last_display) > 1.0:
                last_display = t[-1]
                message = 'Validation : {:.1f}% (timings : {:4.2f} {:4.2f})'
                print(message.format(100 * i / config.validation_size,
                                     1000 * (mean_dt[0]),
                                     1000 * (mean_dt[1])))

        t2 = time.time()

        # Confusions for our subparts of validation set
        Confs = np.zeros((len(predictions), nc_tot, nc_tot), dtype=np.int32)
        for i, (preds, truth) in enumerate(zip(predictions, targets)):

            # Confusions
            Confs[i, :, :] = fast_confusion(truth, preds, val_loader.dataset.label_values).astype(np.int32)

        t3 = time.time()

        #######################################
        # Results on this subpart of validation
        #######################################

        # Sum all confusions
        C = np.sum(Confs, axis=0).astype(np.float32)

        # Balance with real validation proportions
        C *= np.expand_dims(val_loader.dataset.class_proportions / (np.sum(C, axis=1) + 1e-6), 1)

        # Remove ignored labels from confusions
        for l_ind, label_value in reversed(list(enumerate(val_loader.dataset.label_values))):
            if label_value in val_loader.dataset.ignored_labels:
                C = np.delete(C, l_ind, axis=0)
                C = np.delete(C, l_ind, axis=1)

        # Objects IoU
        IoUs = IoU_from_confusions(C)

        #####################################
        # Results on the whole validation set
        #####################################

        t4 = time.time()

        # Sum all validation confusions
        C_tot = [np.sum(seq_C, axis=0) for seq_C in val_loader.dataset.val_confs if len(seq_C) > 0]
        C_tot = np.sum(np.stack(C_tot, axis=0), axis=0)

        if debug:
            s = '\n'
            for cc in C_tot:
                for c in cc:
                    s += '{:8.1f} '.format(c)
                s += '\n'
            print(s)

        # Remove ignored labels from confusions
        for l_ind, label_value in reversed(list(enumerate(val_loader.dataset.label_values))):
            if label_value in val_loader.dataset.ignored_labels:
                C_tot = np.delete(C_tot, l_ind, axis=0)
                C_tot = np.delete(C_tot, l_ind, axis=1)

        # Objects IoU
        val_IoUs = IoU_from_confusions(C_tot)

        t5 = time.time()

        # Saving (optionnal)
        if config.saving:

            IoU_list = [IoUs, val_IoUs]
            file_list = ['subpart_IoUs.txt', 'val_IoUs.txt']
            for IoUs_to_save, IoU_file in zip(IoU_list, file_list):

                # Name of saving file
                test_file = join(config.saving_path, IoU_file)

                # Line to write:
                line = ''
                for IoU in IoUs_to_save:
                    line += '{:.3f} '.format(IoU)
                line = line + '\n'

                # Write in file
                if exists(test_file):
                    with open(test_file, "a") as text_file:
                        text_file.write(line)
                else:
                    with open(test_file, "w") as text_file:
                        text_file.write(line)

        # Print instance mean
        mIoU = 100 * np.mean(IoUs)
        print('{:s} : subpart mIoU = {:.1f} %'.format(config.dataset, mIoU))
        mIoU = 100 * np.mean(val_IoUs)
        print('{:s} :     val mIoU = {:.1f} %'.format(config.dataset, mIoU))

        t6 = time.time()

        # Display timings
        if debug:
            print('\n************************\n')
            print('Validation timings:')
            print('Init ...... {:.1f}s'.format(t1 - t0))
            print('Loop ...... {:.1f}s'.format(t2 - t1))
            print('Confs ..... {:.1f}s'.format(t3 - t2))
            print('IoU1 ...... {:.1f}s'.format(t4 - t3))
            print('IoU2 ...... {:.1f}s'.format(t5 - t4))
            print('Save ...... {:.1f}s'.format(t6 - t5))
            print('\n************************\n')

        return


    def Generate_TrainingPreds(self, net, train_loader, config, debug=False):
        """
        Generate pseudo-labels for the training set and save them as .ply files with point probabilities.
        """
        # Initialize
        softmax = torch.nn.Softmax(1)
        # Parameter
        dl = 0.400
        path ='/root/Desktop/KPConv-PyTorch/Data/Vaihingen3D_RGB/Area_1'
        # Create path for files
        tree_path = join(path, 'input_{:.3f}'.format(dl))    
        weaktree_path = join(tree_path, 'weakLabelInput_0.999') 
        sub_ply_file = join(weaktree_path, 'Vaihingen3D_training.ply')
        # Number of classes predicted by the model
        nc_model = config.num_classes

        # Initialize global predictions over training clouds
        if not hasattr(self, 'train_probs'):
            self.train_probs = [np.zeros((l.shape[0], nc_model)) for l in train_loader.dataset.input_labels]

        # Network predictions
        predictions = []
        targets = []
        # Start the training loop
        for i, batch in enumerate(train_loader):

            if 'cuda' in self.device.type:
                batch.to(self.device)

            # Forward pass
            outputs = net(batch, config)
            # Get probs
            stacked_probs = softmax(outputs).cpu().detach().numpy()
            labels = batch.labels.cpu().numpy()
            lengths = batch.lengths[0].cpu().numpy()
            in_inds = batch.input_inds.cpu().numpy()
            cloud_inds = batch.cloud_inds.cpu().numpy()
            i0 = 0
            for b_i, length in enumerate(lengths):

                # Get prediction
                target = labels[i0:i0 + length]
                probs = stacked_probs[i0:i0 + length]
                inds = in_inds[i0:i0 + length]
                c_i = cloud_inds[b_i]
                
                # Update current probabilities in whole cloud
                self.train_probs[c_i][inds] = probs

                # Stack all predictions for this epoch
                predictions.append(probs)
                i0 += length
        # print("PL predictions",len(predictions))
        # Saving (optional)
        if config.saving:
            print("train_probs shape",self.train_probs[0].shape)
            # print("c_i",c_i)
            # print("inds length", inds.shape[0])
            # Name of saving file
            train_path = join(config.saving_path, 'train_preds_{:d}'.format(self.epoch+1))
            if not exists(train_path):
                makedirs(train_path)
            # files = train_loader.dataset.files
            # print("files path",files)
            sub_ply_files=[sub_ply_file]
            for i, file_path in enumerate(sub_ply_files):

                # 获取所有点的xyz,但这里是读的是orignal ply，所以是70万个点,但是不是应该读的是44万个点的那个ply吗？
                points = train_loader.dataset.load_evaluation_points(file_path)
                # 获取预测概率
                sub_probs = self.train_probs[i]
                print("sub_probs length",sub_probs.shape[0])
                # Insert false columns for ignored labels
                for l_ind, label_value in enumerate(train_loader.dataset.label_values):
                    if label_value in train_loader.dataset.ignored_labels:
                        sub_probs = np.insert(sub_probs, l_ind, 0, axis=1)  
                        ##这里重新映射回70万个点，但不太合理。故注释      
                # probs = (sub_probs[train_loader.dataset.train_proj[i]])
                # if points.shape[0]!=probs.shape[0]:
                #     print("points length", points.shape[0])
                #     print("probs length", probs.shape[0])
                #     print(f"warning, points and probs are not equal")
                cloud_name = file_path.split('/')[-1]
                train_name = join(train_path, cloud_name)

            # # 写入ply
            # labels = train_loader.dataset.validation_labels[i].astype(np.int32)
            
            ##只使用sub probs，因为标注和训练全在sub_clouds上，而不是初始维度上。
            probs_split = [sub_probs[:, i] for i in range(sub_probs.shape[1])]
            # probs_split = [probs[:, i] for i in range(probs.shape[1])]
            for class_idx, probs_class in enumerate(probs_split):
                print(f"Probability for class {class_idx} (point 0): {probs_class[0]}")
            write_ply(train_name,
                        [points] + probs_split,
                        ['x', 'y', 'z'] + [f'cls{i}' for i in range(probs.shape[1])])

            print(f"Pseudo-labels generated and saved successfully for epoch {self.epoch+1}.")
    
    def entropy_from_probs(p, eps=1e-9):
        """p 已经是 softmax 后的概率 (N, C)"""
        p = np.clip(p, eps, 1.0)
        return -(p * np.log(p)).sum(1)          # (N,)
    
    def fps(xyz, M, init_idx=None):
        """XYZ‑FPS，无参版本"""
        N = xyz.shape[0]
        sel = np.zeros(M, dtype=np.int64)
        dist = np.full(N, 1e10)
        sel[0] = np.random.randint(0, N) if init_idx is None else init_idx
        for i in range(1, M):
            d = ((xyz - xyz[sel[i-1]])**2).sum(1)
            dist = np.minimum(dist, d)
            sel[i] = np.argmax(dist)
        return sel

    def Generate_CurrentPseudoLabel(self, net, train_loader, config, debug=False):
        """
        1) 前向推理整个 train_loader, 更新 self.train_probs 中各子云点的概率.
        2) 收集所有点的 max_prob, 计算全局阈值 threshold (文中所说的动态均值).
        3) 根据该阈值, 对 max_prob < threshold 的点记为 -1, 否则取 argmax 类别为其伪标签.
        4) 最终只把 (x, y, z, pseudo_label) 写到 .ply 文件, 不再输出所有 cls 列.
        """

        softmax = torch.nn.Softmax(dim=1)
        dl = 0.400
        path ='/root/Desktop/KPConv-PyTorch/Data/Vaihingen3D_RGB/Area_1'
        tree_path = join(path, 'input_{:.3f}'.format(dl))
        weaktree_path = join(tree_path, 'weakLabelInput_0.999')
        sub_ply_file = join(weaktree_path, 'Vaihingen3D_training.ply')

        nc_model = config.num_classes

        # 若尚未初始化 self.train_probs, 则初始化为 [N, nc_model] for each subcloud
        # 其中 l.shape[0] 即该子云的点数 (下采样后).
        if not hasattr(self, 'train_probs'):
            self.train_probs = [np.zeros((l.shape[0], nc_model)) for l in train_loader.dataset.input_labels]

        # ---------- 1) Network forward：填充 self.train_probs ----------
        net.eval()
        for i, batch in enumerate(train_loader):
            if 'cuda' in self.device.type:
                batch.to(self.device)

            outputs = net(batch, config)
            stacked_probs = softmax(outputs).cpu().detach().numpy()  # shape [total_batch_points, num_classes]

            lengths = batch.lengths[0].cpu().numpy()   # 每个 subcloud block 的点数
            in_inds = batch.input_inds.cpu().numpy()   # 该 batch 中每点对应 全局cloud 的索引
            cloud_inds = batch.cloud_inds.cpu().numpy()# 该 batch 中每点属于哪个子云
            i0 = 0
            for b_i, length in enumerate(lengths):
                probs = stacked_probs[i0 : i0 + length]  # 本 block 的概率
                inds  = in_inds[i0 : i0 + length]
                c_i   = cloud_inds[b_i]

                # 将本 block 的概率写入 train_probs[c_i] 的相应位置
                self.train_probs[c_i][inds] = probs
                i0 += length

        # ---------- 2) 计算全局阈值: 收集所有子云的 max_prob ----------
        all_max_probs = []
        for i, sub_probs in enumerate(self.train_probs):
            maxp = sub_probs.max(axis=1)  # shape [Npoints_in_subcloud]
            all_max_probs.append(maxp)
        all_max_probs = np.concatenate(all_max_probs, axis=0)  # 汇总
        threshold = all_max_probs.mean()
        print(f"[Generate_CurrentPseudoLabel] Global threshold (avg max_prob) = {threshold:.4f}")

        # ---------- 3) 对每个子云, 用 argmax 和 threshold 生成 pseudo_label ----------
        train_path = join(config.saving_path, 'train_preds_current')
        makedirs(train_path, exist_ok=True)

        sub_ply_files = [sub_ply_file]  # 如果有多个子云文件, 这里放所有文件路径
        for i, file_path in enumerate(sub_ply_files):

            # 读下采样点云的 xyz (44 万点, 与 train_probs[i] 对应)
            points = train_loader.dataset.load_evaluation_points(file_path)
            sub_probs = self.train_probs[i]  # shape [Nsub, nc_model]

            # 断言形状匹配, 避免你提到的"70万 vs 44万"问题
            if points.shape[0] != sub_probs.shape[0]:
                raise ValueError(f"points({points.shape[0]}) vs sub_probs({sub_probs.shape[0]}) mismatch")

            max_probs = sub_probs.max(axis=1)      # [Nsub]
            argmax_lbl= sub_probs.argmax(axis=1)   # [Nsub]

            # 若 max_prob < threshold, 则伪标签 = -1
            pseudo_label = argmax_lbl.copy()
            pseudo_label[max_probs < threshold] = -1

            # ---------- 4) 只写 x,y,z + pseudo_label 列 ----------
            pseudo_label_col = pseudo_label.astype(np.int32)
            out_name = file_path.split('/')[-1]  # e.g. "Vaihingen3D_training.ply"
            out_ply  = join(train_path, out_name)

            # 组合要写的 data
            # points shape [Nsub, 3], pseudo_label_col shape [Nsub]
            write_ply(out_ply,
                    [points, pseudo_label_col],
                    ['x', 'y', 'z', 'pseudo_label'])

            valid_count = (pseudo_label_col != -1).sum()
            # print(f"File {out_name}: {valid_count} valid pseudo-labels out of {pseudo_label_col.size}")

        print(f"[Generate_CurrentPseudoLabel] Pseudo-labels (with threshold={threshold:.3f}) saved to {train_path}")
    
    
    def compute_TOD_KL_and_combine_with_complexity(self, config, complexity_dir, alpha=0.7):
        """
        计算 TOD-KL + Complexity 的加权不确定性图
        输出字段：['x', 'y', 'z', 'uncertainty']
        """
        from ply import read_ply, write_ply
        import numpy as np
        import os

        def compute_kl_divergence(p_t, p_t_T, epsilon=1e-10):
            p_t = np.clip(p_t, epsilon, 1.0)
            p_t_T = np.clip(p_t_T, epsilon, 1.0)
            return np.sum(p_t * np.log(p_t / p_t_T), axis=1)

        print(" 开始计算 TOD-KL 与 Complexity 融合不确定性图...")

        input_dir = os.path.join(config.saving_path)
        output_dir = os.path.join(config.saving_path, "tod_preds")
        os.makedirs(output_dir, exist_ok=True)

        epoch_list = [10, 20, 30, 40, 50]
        base_epoch = epoch_list[0]
        base_path = os.path.join(input_dir, f"train_preds_{base_epoch}")
        files = [f for f in os.listdir(base_path) if f.endswith('.ply')]

        for file in files:
            tod_values = None

            for i in range(len(epoch_list) - 1):
                ep1 = epoch_list[i]
                ep2 = epoch_list[i + 1]

                f1 = os.path.join(input_dir, f"train_preds_{ep1}", file)
                f2 = os.path.join(input_dir, f"train_preds_{ep2}", file)

                if not os.path.exists(f1) or not os.path.exists(f2):
                    print(f"[跳过] 缺失文件: {f1} 或 {f2}")
                    continue

                data1 = read_ply(f1)
                data2 = read_ply(f2)

                x, y, z = data1['x'], data1['y'], data1['z']
                cls_names = sorted([n for n in data1.dtype.names if n.startswith('cls')],
                                key=lambda x: int(x[3:]))
                probs1 = np.vstack([data1[c] for c in cls_names]).T
                probs2 = np.vstack([data2[c] for c in cls_names]).T

                kl = compute_kl_divergence(probs1, probs2)
                tod_values = kl if tod_values is None else tod_values + kl

            # === 读取 Complexity ===
            cmp_file = os.path.join(complexity_dir, file.replace(".ply", "_complexity.ply"))
            if not os.path.exists(cmp_file):
                print(f"[跳过] Complexity 文件不存在: {cmp_file}")
                continue
            cmp_data = read_ply(cmp_file)
            cmp_vals = cmp_data['complexity']

            # === 归一化 TOD 和 Complexity ===
            tod_norm = (tod_values - np.min(tod_values)) / (np.max(tod_values) - np.min(tod_values) + 1e-12)
            cmp_norm = (cmp_vals - np.min(cmp_vals)) / (np.max(cmp_vals) - np.min(cmp_vals) + 1e-12)

            # === 加权融合
            uncertainty = alpha * tod_norm + (1 - alpha) * cmp_norm

            # === 输出
            out_path = os.path.join(output_dir, f"{os.path.splitext(file)[0]}_uncertainty.ply")
            write_ply(out_path,
                    [x.astype(np.float32), y.astype(np.float32), z.astype(np.float32), uncertainty.astype(np.float32)],
                    ['x', 'y', 'z', 'uncertainty'])
            print(f"写入: {out_path}")

        print(f"\n TOD-KL + Complexity 图计算完成，结果保存至: {output_dir}")




































