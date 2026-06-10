#
#
#      0=================================0
#      |    Kernel Point Convolutions    |
#      0=================================0
#
#
# ----------------------------------------------------------------------------------------------------------------------
#
#      Define network architectures
#
# ----------------------------------------------------------------------------------------------------------------------
#
#      Hugues THOMAS - 06/03/2020
#

from models.blocks import *
import numpy as np
import os
from os.path import exists, join
from utils.ply import read_ply, write_ply
def p2p_fitting_regularizer(net):

    fitting_loss = 0
    repulsive_loss = 0

    for m in net.modules():

        if isinstance(m, KPConv) and m.deformable:

            ##############
            # Fitting loss
            ##############

            # Get the distance to closest input point and normalize to be independant from layers
            KP_min_d2 = m.min_d2 / (m.KP_extent ** 2)

            # Loss will be the square distance to closest input point. We use L1 because dist is already squared
            fitting_loss += net.l1(KP_min_d2, torch.zeros_like(KP_min_d2))

            ################
            # Repulsive loss
            ################

            # Normalized KP locations
            KP_locs = m.deformed_KP / m.KP_extent

            # Point should not be close to each other
            for i in range(net.K):
                other_KP = torch.cat([KP_locs[:, :i, :], KP_locs[:, i + 1:, :]], dim=1).detach()
                distances = torch.sqrt(torch.sum((other_KP - KP_locs[:, i:i + 1, :]) ** 2, dim=2))
                rep_loss = torch.sum(torch.clamp_max(distances - net.repulse_extent, max=0.0) ** 2, dim=1)
                repulsive_loss += net.l1(rep_loss, torch.zeros_like(rep_loss)) / net.K

    return net.deform_fitting_power * (2 * fitting_loss + repulsive_loss)


class KPCNN(nn.Module):
    """
    Class defining KPCNN
    """

    def __init__(self, config):
        super(KPCNN, self).__init__()

        #####################
        # Network opperations
        #####################

        # Current radius of convolution and feature dimension
        layer = 0
        r = config.first_subsampling_dl * config.conv_radius
        in_dim = config.in_features_dim
        out_dim = config.first_features_dim
        self.K = config.num_kernel_points

        # Save all block operations in a list of modules
        self.block_ops = nn.ModuleList()

        # Loop over consecutive blocks
        block_in_layer = 0
        for block_i, block in enumerate(config.architecture):

            # Check equivariance
            if ('equivariant' in block) and (not out_dim % 3 == 0):
                raise ValueError('Equivariant block but features dimension is not a factor of 3')

            # Detect upsampling block to stop
            if 'upsample' in block:
                break

            # Apply the good block function defining tf ops
            self.block_ops.append(block_decider(block,
                                                r,
                                                in_dim,
                                                out_dim,
                                                layer,
                                                config))


            # Index of block in this layer
            block_in_layer += 1

            # Update dimension of input from output
            if 'simple' in block:
                in_dim = out_dim // 2
            else:
                in_dim = out_dim


            # Detect change to a subsampled layer
            if 'pool' in block or 'strided' in block:
                # Update radius and feature dimension for next layer
                layer += 1
                r *= 2
                out_dim *= 2
                block_in_layer = 0

        self.head_mlp = UnaryBlock(out_dim, 1024, False, 0)
        self.head_softmax = UnaryBlock(1024, config.num_classes, False, 0, no_relu=True)

        ################
        # Network Losses
        ################

        self.criterion = torch.nn.CrossEntropyLoss()
        self.deform_fitting_mode = config.deform_fitting_mode
        self.deform_fitting_power = config.deform_fitting_power
        self.deform_lr_factor = config.deform_lr_factor
        self.repulse_extent = config.repulse_extent
        self.output_loss = 0
        self.reg_loss = 0
        self.l1 = nn.L1Loss()

        return

    def forward(self, batch, config):

        # Save all block operations in a list of modules
        x = batch.features.clone().detach()

        # Loop over consecutive blocks
        for block_op in self.block_ops:
            x = block_op(x, batch)

        # Head of network
        x = self.head_mlp(x, batch)
        x = self.head_softmax(x, batch)

        return x

    def loss(self, outputs, labels):
        """
        Runs the loss on outputs of the model
        :param outputs: logits
        :param labels: labels
        :return: loss
        """

        # Cross entropy loss
        self.output_loss = self.criterion(outputs, labels)

        # Regularization of deformable offsets
        if self.deform_fitting_mode == 'point2point':
            self.reg_loss = p2p_fitting_regularizer(self)
        elif self.deform_fitting_mode == 'point2plane':
            raise ValueError('point2plane fitting mode not implemented yet.')
        else:
            raise ValueError('Unknown fitting mode: ' + self.deform_fitting_mode)

        # Combined loss
        return self.output_loss + self.reg_loss

    @staticmethod
    def accuracy(outputs, labels):
        """
        Computes accuracy of the current batch
        :param outputs: logits predicted by the network
        :param labels: labels
        :return: accuracy value
        """

        predicted = torch.argmax(outputs.data, dim=1)
        total = labels.size(0)
        correct = (predicted == labels).sum().item()

        return correct / total


class KPFCNN(nn.Module):
    """
    Class defining KPFCNN
    """

    def __init__(self, config, lbl_values, ign_lbls):
        super(KPFCNN, self).__init__()

        ############
        # Parameters
        ############

        # Current radius of convolution and feature dimension
        layer = 0
        r = config.first_subsampling_dl * config.conv_radius
        in_dim = config.in_features_dim
        out_dim = config.first_features_dim
        self.K = config.num_kernel_points
        self.C = len(lbl_values) - len(ign_lbls)

        #####################
        # List Encoder blocks
        #####################

        # Save all block operations in a list of modules
        self.encoder_blocks = nn.ModuleList()
        self.encoder_skip_dims = []
        self.encoder_skips = []
        self.pseudo_labels = {}
        self.last_pseudo_epoch = -1
        self.last_logged_epoch = -1
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        # Loop over consecutive blocks
        for block_i, block in enumerate(config.architecture):

            # Check equivariance
            if ('equivariant' in block) and (not out_dim % 3 == 0):
                raise ValueError('Equivariant block but features dimension is not a factor of 3')

            # Detect change to next layer for skip connection
            if np.any([tmp in block for tmp in ['pool', 'strided', 'upsample', 'global']]):
                self.encoder_skips.append(block_i)
                self.encoder_skip_dims.append(in_dim)

            # Detect upsampling block to stop
            if 'upsample' in block:
                break

            # Apply the good block function defining tf ops
            self.encoder_blocks.append(block_decider(block,
                                                    r,
                                                    in_dim,
                                                    out_dim,
                                                    layer,
                                                    config))

            # Update dimension of input from output
            if 'simple' in block:
                in_dim = out_dim // 2
            else:
                in_dim = out_dim

            # Detect change to a subsampled layer
            if 'pool' in block or 'strided' in block:
                # Update radius and feature dimension for next layer
                layer += 1
                r *= 2
                out_dim *= 2

        #####################
        # List Decoder blocks
        #####################

        # Save all block operations in a list of modules
        self.decoder_blocks = nn.ModuleList()
        self.decoder_concats = []

        # Find first upsampling block
        start_i = 0
        for block_i, block in enumerate(config.architecture):
            if 'upsample' in block:
                start_i = block_i
                break

        # Loop over consecutive blocks
        for block_i, block in enumerate(config.architecture[start_i:]):

            # Add dimension of skip connection concat
            if block_i > 0 and 'upsample' in config.architecture[start_i + block_i - 1]:
                in_dim += self.encoder_skip_dims[layer]
                self.decoder_concats.append(block_i)

            # Apply the good block function defining tf ops
            self.decoder_blocks.append(block_decider(block,
                                                    r,
                                                    in_dim,
                                                    out_dim,
                                                    layer,
                                                    config))

            # Update dimension of input from output
            in_dim = out_dim

            # Detect change to a subsampled layer
            if 'upsample' in block:
                # Update radius and feature dimension for next layer
                layer -= 1
                r *= 0.5
                out_dim = out_dim // 2

        self.head_mlp = UnaryBlock(out_dim, config.first_features_dim, False, 0)
        self.head_softmax = UnaryBlock(config.first_features_dim, self.C, False, 0, no_relu=True)

        ################
        # Network Losses
        ################

        # List of valid labels (those not ignored in loss)
        self.valid_labels = np.sort([c for c in lbl_values if c not in ign_lbls])

        # Choose segmentation loss
        if len(config.class_w) > 0:
            class_w = torch.from_numpy(np.array(config.class_w, dtype=np.float32))
            self.criterion = torch.nn.CrossEntropyLoss(weight=class_w, ignore_index=-1)
        else:
            self.criterion = torch.nn.CrossEntropyLoss(ignore_index=-1)
        self.deform_fitting_mode = config.deform_fitting_mode
        self.deform_fitting_power = config.deform_fitting_power
        self.deform_lr_factor = config.deform_lr_factor
        self.repulse_extent = config.repulse_extent
        self.output_loss = 0
        self.reg_loss = 0
        self.l1 = nn.L1Loss()

        return

    def forward(self, batch, config):

        # Get input features
        x = batch.features.clone().detach()

        # Loop over consecutive blocks
        skip_x = []
        for block_i, block_op in enumerate(self.encoder_blocks):
            if block_i in self.encoder_skips:
                skip_x.append(x)
            x = block_op(x, batch)

        for block_i, block_op in enumerate(self.decoder_blocks):
            if block_i in self.decoder_concats:
                x = torch.cat([x, skip_x.pop()], dim=1)
            x = block_op(x, batch)

        # Head of network
        x = self.head_mlp(x, batch)
        x = self.head_softmax(x, batch)

        return x
    def NewLossPseudoLabel(self, outputs, labels, input_inds, epoch, config):
        # if not hasattr(self, 'pseudo_labels'):
        
        #在第一轮，开始使用生成的伪标签，之后每隔30轮重新加载伪标签
        if epoch % 30 == 0 :  # load the latest pseudo labels
            if self.last_pseudo_epoch!= epoch:
                self.load_pseudo_labels(epoch,config)
                self.last_pseudo_epoch=epoch
            ##如果不需要更新伪标签，则使用上次加载的伪标签
        elif epoch > 29:
            if epoch != self.last_logged_epoch:
                print(f"Using pseudo-labels from epoch {(epoch // 30) * 30}")
                self.last_logged_epoch = epoch  # 更新为当前epoch
        #target保持原样
        target = - torch.ones_like(labels, device=labels.device)
        
        for i, c in enumerate(self.valid_labels):
            target[labels == c] = i
            
        if hasattr(self, 'pseudo_labels') and self.pseudo_labels:
            cloud_name='Vaihingen3D_training.ply' #每次生成预测都只有这个ply文件，没有别的场景
            # 获取该点云对应的伪标签张量（GPU）
            if cloud_name in self.pseudo_labels:
                pseudo_tensor = self.pseudo_labels[cloud_name]  # shape: [N]
                
                # 提取当前batch的点索引对应的伪标签
                batch_pseudo = pseudo_tensor[input_inds].to(labels.device)  # shape: [B]
                
                # 生成掩码：真实标签无效（-1）且伪标签有效（≠-1）
                mask = (labels == -1) & (batch_pseudo != -1)
                
                # 应用伪标签
                target[mask] = batch_pseudo[mask]
            # #取出字典pseudo_labels中对应文件的向量。
            # for i, cloud_name in enumerate(self.pseudo_labels):
            #     pseudo_label = self.pseudo_labels[cloud_name]  
            #     #取相同索引的伪标签
            #     for idx, point_idx in enumerate(input_inds):  #input_inds是当前batch的点的索引。如[22311,15678,5882,1111,6789],此时point_idx为该点在整个ply内的索引。
            #         if labels[idx] == -1 and pseudo_label[point_idx] is not None:  # No true label, use pseudo-label 若该点不存在真值标签，则使用伪标签替代它
            #             target[idx] = pseudo_label[point_idx]  
        # Reshape to have a minibatch size of 1
        outputs = torch.transpose(outputs, 0, 1)
        outputs = outputs.unsqueeze(0)
        target = target.unsqueeze(0)

        # Cross entropy loss
        self.output_loss = self.criterion(outputs, target)

        # Regularization of deformable offsets
        if self.deform_fitting_mode == 'point2point':
            self.reg_loss = p2p_fitting_regularizer(self)
        elif self.deform_fitting_mode == 'point2plane':
            raise ValueError('point2plane fitting mode not implemented yet.')
        else:
            raise ValueError('Unknown fitting mode: ' + self.deform_fitting_mode)

        # Combined loss
        return self.output_loss + self.reg_loss
    
    ##加载之前保存的伪标签文件
    def load_pseudo_labels(self, epoch, config):
        
        self.pseudo_labels = {}  
        total_valid = 0  # 统计整个epoch中有效伪标签的总数量
        
        # 获取伪标签文件
        train_path = join(config.saving_path, 'train_preds_{:d}'.format(epoch))
        device = self.device
        # 如果不存在该文件夹，抛出警告
        if not os.path.exists(train_path):
            print(f"Warning: Pseudo-labels directory for epoch {epoch} not found.")
            return
        
        # 加载ply
        files = os.listdir(train_path)
        for file in files:
            # 加载内部的每一个ply，但ISPRS只有一个ply可以被加载
            file_path = join(train_path, file)
            data = read_ply(file_path)
            
            # 提取所有以'cls'开头的字段名称（按顺序）
            cls_names = [name for name in data.dtype.names if name.startswith('cls')]
            cls_names.sort(key=lambda x: int(x[3:]))  # 按数字排序
            
            #  将概率字段转换为浮点型二维数组
            pred_probs_np = np.vstack([data[name] for name in cls_names]).T.astype(np.float32)

            # 将 pred_probs 转换为 PyTorch 张量
            pred_probs = torch.from_numpy(pred_probs_np).float().to(device)

            # 直接在目标设备上创建张量
            pseudo_tensor = torch.full((len(data),), -1, dtype=torch.long, device=device)
            # # 初始化伪标签字典
            # self.pseudo_labels[file] = [None] * len(data)
            # 向量化操作替代循环
            max_probs, pseudo_labels = torch.max(pred_probs, dim=1)
            valid_mask = max_probs > 0.95
            pseudo_tensor[valid_mask] = pseudo_labels[valid_mask].long()
            # # 遍历每个点，设置伪标签
            # for i, prob in enumerate(pred_probs):
            #     max_prob = np.max(prob)
            #     if max_prob > 0.95:
            #         # self.pseudo_labels[file][i] = int(np.argmax(prob))
            #         pseudo_tensor[i] = np.argmax(prob)
            #     # else:
            #     #     self.pseudo_labels[file][i] = None  # 显式标记为None
            self.pseudo_labels[file] = pseudo_tensor
            valid = (pseudo_tensor != -1).sum().item()
            print(f"File {file}: {valid} valid labels (device={device})")
            # # 输出当前文件的伪标签有效性信息
            # print(f"File {file}: {file_valid} valid pseudo-labels (max_prob > 0.9)")
        print("伪标签设备:", pseudo_tensor.device)
        # # 全局检查：如果整个epoch无有效伪标签，触发警告
        # if total_valid == 0:
        #     print(f"\n[WARNING] Epoch {epoch}: No valid pseudo-labels (all points have max_prob ≤ 0.9).")
        #     print("Possible causes:")
        #     print("  1. Model confidence is too low (adjust threshold or check training).")
        #     print("  2. Pseudo-label files may be corrupted.\n")
        # else:
        #     print(f"\nEpoch {epoch}: Loaded {total_valid} valid pseudo-labels.\n")
        
    def NewLossCurrentPseudoLabelAL(self, outputs, labels, input_inds, epoch, config):
        """结合动态伪标签和主动学习标签的损失函数"""
        # 初始化target全为-1 
        target = -torch.ones_like(labels, device=labels.device)
        
        # 1. 首先使用真实标签
        for i, c in enumerate(self.valid_labels):
            target[labels == c] = i
            # === 记录：未加入主动学习前的标注占比 ===
        num_before = (target != -1).sum().item()
        total = target.numel()
        ratio_before = num_before / total
        
        # 2. 如果是第52轮之后,加载并使用主动学习标签
        if epoch > 31 and config.UsingStepActiveLearning:
            if not hasattr(self, 'al_labels'):
                self.al_labels = self.load_active_learning_labels(config)
                
            if self.al_labels is not None:
                # 提取当前batch对应的主动学习标签
                batch_al = self.al_labels[input_inds].to(labels.device)
                # 对原本是无标签(-1)的点使用主动学习标签
                mask = (labels == -1) & (batch_al != -1)
                target[mask] = batch_al[mask]
            # === 记录：加入主动学习后的标注占比 ===
            num_after = (target != -1).sum().item()
            ratio_after = num_after / total
            print(f"[Log] Epoch {epoch} | 标注前（真实标签）占比: {ratio_before:.2%} ({num_before}/{total})")
            print(f"[Log] Epoch {epoch} | 标注后（含主动学习标签）占比: {ratio_after:.2%} ({num_after}/{total})")

        # 3. 最后使用动态伪标签填充剩余的无标签点
        if epoch > 70 and config.GeneratePseudoLabel:
            self.load_Currentpseudo_labels(epoch, config)
            cloud_name = 'Vaihingen3D_training.ply'
            if hasattr(self, 'pseudo_labels') and self.pseudo_labels :
                if cloud_name in self.pseudo_labels:
                    pseudo_tensor = self.pseudo_labels[cloud_name]
                    batch_pseudo = pseudo_tensor[input_inds].to(labels.device)
                    # 只对还未被标注的点使用伪标签
                    mask = (target == -1) & (batch_pseudo != -1)
                    target[mask] = batch_pseudo[mask]
        
        # 重整形状并计算损失
        outputs = torch.transpose(outputs, 0, 1)
        outputs = outputs.unsqueeze(0)
        target = target.unsqueeze(0)
        
        # 交叉熵损失
        self.output_loss = self.criterion(outputs, target)
        
        # 正则化损失
        if self.deform_fitting_mode == 'point2point':
            self.reg_loss = p2p_fitting_regularizer(self)
        else:
            raise ValueError('Unknown fitting mode: ' + self.deform_fitting_mode)
            
        return self.output_loss + self.reg_loss
    
    def load_Currentpseudo_labels(self, epoch, config):
        """
        从 'train_preds_{epoch}/xxx.ply' 中加载伪标签。
        注意: 这些 ply 只含 'x,y,z,pseudo_label' 列，已经在写文件阶段根据阈值筛选完成。
        """
        self.pseudo_labels = {}
        total_valid = 0  # 统计整个epoch中有效伪标签的总数

        # 伪标签所在的目录
        train_path = join(config.saving_path, 'train_preds_current')
        device = self.device

        # 若目录不存在，警告并返回
        if not os.path.exists(train_path):
            print(f"Warning: Pseudo-labels directory not found.")
            return

        files = os.listdir(train_path)
        if not files:
            print(f"No .ply files found in {train_path}")
            return

        for file in files:
            # 仅假设有一个主 ply，或者多 ply 也可以遍历
            file_path = join(train_path, file)
            data = read_ply(file_path)

            # 假设生成时写的是 'pseudo_label' 这一列
            if 'pseudo_label' not in data.dtype.names:
                print(f"Warning: 'pseudo_label' column not found in {file_path}. Skipped.")
                continue

            # 读出 pseudo_label 数组
            pseudo_array = data['pseudo_label']  # shape: [N], int
            # 转为 torch long tensor
            pseudo_tensor = torch.from_numpy(pseudo_array.astype(np.int64)).to(device)

            # 统计一下有效标签数量
            valid_mask = (pseudo_tensor != -1)
            valid_count = valid_mask.sum().item()
            total_valid += valid_count

            # 存到 self.pseudo_labels dict
            self.pseudo_labels[file] = pseudo_tensor

            print(f"File {file}: {valid_count} valid pseudo-labels (device={device})")

        # print(f"Loaded pseudo-labels for epoch {epoch}. Total valid pseudo-labels: {total_valid}")
        if total_valid == 0:
            print("Warning: all points are -1 (no valid pseudo-label).")
    def load_active_learning_labels(self, config):
        """加载主动学习生成的标签文件"""
        al_label_path = '/root/Desktop/KPConv-PyTorch/Data/Vaihingen3D_RGB/Area_1/input_0.400/weakLabelInput_0.999/Vaihingen3D_training_AL_0.5Warm_Min10_FPS.ply'
        if not os.path.exists(al_label_path):
            print("[AL] Warning: Active learning label file not found")
            return None
            
        data = read_ply(al_label_path)
        al_labels = data['class']  # shape: [N]
        # 转为PyTorch tensor并移至GPU
        al_tensor = torch.from_numpy(al_labels.astype(np.int64)).to(self.device)
        return al_tensor
    def loss(self, outputs, labels):
        """
        Runs the loss on outputs of the model
        :param outputs: logits
        :param labels: labels
        :return: loss
        """

        # Set all ignored labels to -1 and correct the other label to be in [0, C-1] range
        target = - torch.ones_like(labels)
        for i, c in enumerate(self.valid_labels):
            target[labels == c] = i

        # Reshape to have a minibatch size of 1
        outputs = torch.transpose(outputs, 0, 1)
        outputs = outputs.unsqueeze(0)
        target = target.unsqueeze(0)
        # print('output设备', outputs.device)
        # print('target设备', target.device)
        # Cross entropy loss
        self.output_loss = self.criterion(outputs, target)

        # Regularization of deformable offsets
        if self.deform_fitting_mode == 'point2point':
            self.reg_loss = p2p_fitting_regularizer(self)
        elif self.deform_fitting_mode == 'point2plane':
            raise ValueError('point2plane fitting mode not implemented yet.')
        else:
            raise ValueError('Unknown fitting mode: ' + self.deform_fitting_mode)

        # Combined loss
        return self.output_loss + self.reg_loss
    def EachBatchPseudoloss(self, outputs, labels):
        # print("outputs shape", outputs.shape)
        # 原始标签处理：将有效标签映射到[0, C-1]，无效标签设为-1
        target = -torch.ones_like(labels, device=labels.device)
        for i, c in enumerate(self.valid_labels):
            target[labels == c] = i
        
        # --- 动态生成伪标签（仅在训练阶段且允许生成时执行）---
        with torch.no_grad():  # 防止伪标签生成影响梯度
            pred_probs = torch.softmax(outputs, dim=1)
                
            max_probs, pseudo_labels = torch.max(pred_probs, dim=1)
                
            # 生成掩码：仅当原标签无效且概率>阈值时使用伪标签
            valid_pseudo_mask = (max_probs > 0.95) & (labels == -1)
                
            # 替换无效标签位置的target值为伪标签
            target[valid_pseudo_mask] = pseudo_labels[valid_pseudo_mask]

        # --- 调整输出形状适配CrossEntropyLoss ---
        outputs = torch.transpose(outputs, 0, 1)  # [C, B] => [B, C]
        outputs = outputs.unsqueeze(0)            # [B, C] => [1, B, C]
        target = target.unsqueeze(0)              # [B] => [1, B]

        # 交叉熵损失（自动应用预设的类别权重和ignore_index=-1）
        self.output_loss = self.criterion(outputs, target)

        # 正则化项（保持原有逻辑）
        if self.deform_fitting_mode == 'point2point':
            self.reg_loss = p2p_fitting_regularizer(self)
        else:
            raise ValueError('Unsupported fitting mode: ' + self.deform_fitting_mode)

        return self.output_loss + self.reg_loss
    def accuracy(self, outputs, labels):
        """
        Computes accuracy of the current batch, ignoring -1 labels.
        :param outputs: logits predicted by the network
        :param labels: ground-truth labels
        :return: accuracy value
        """
        
        # Create a mask to filter out -1 labels
        valid_mask = labels != -1

        # Ensure there are valid labels to avoid division by zero
        if valid_mask.sum().item() == 0:
            return 0.0  # If no valid labels, return accuracy as 0 (or you could return `None`)

        # Convert labels to target indices (mapping label values to 0,1,...,C-1)
        target = - torch.ones_like(labels)  # Default to -1 (ignored)
        for i, c in enumerate(self.valid_labels):
            target[labels == c] = i

        # Apply valid mask
        target = target[valid_mask]
        predicted = torch.argmax(outputs.data, dim=1)[valid_mask]

        # Compute accuracy only on valid labels
        correct = (predicted == target).sum().item()
        total = valid_mask.sum().item()

        return correct / total





















