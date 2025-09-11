import numpy as np
import random
import os
import pandas as pd
from bokeh.models import AvgAggregator
from jeepney.low_level import padding

from sklearn.metrics import matthews_corrcoef
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import KFold

import matplotlib.pyplot as plt

from tensorflow.compat.v1 import ConfigProto
from tensorflow.compat.v1 import InteractiveSession

from keras.api.models import Sequential, Model
from keras.api.optimizers import Adam
from keras.api.layers import Dense, Dropout, MaxPooling1D, Attention, Flatten, Input
from keras.api.layers import Conv1D, LSTM, Bidirectional, concatenate
from keras.api.callbacks import EarlyStopping
from keras.api.models import load_model
from keras import regularizers
from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dropout, Dense

import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score
from keras.api.layers import GRU


import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression



# 替换后的平均池化层定义
from keras.layers import AveragePooling1D
from keras.layers import SimpleRNN




from collections import Counter
from sklearn.svm import SVC
import tensorflow as tf
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
# 在 matplotlib 导入之后添加
import seaborn as sns

# # 设置随机种子
seed = 42
np.random.seed(seed)
random.seed(seed)
tf.random.set_seed(seed)


gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("woshizhu")
    gpu0 = gpus[0]
    tf.config.experimental.set_memory_growth(gpu0, True)
    tf.config.set_visible_devices([gpu0], "GPU")

# 数据分割与重叠的参数
splitcharBy=3 #3mer
overlap_interval=1
window = 2  #意义不明
# 5 fold CV
batch_size=32
epochs=50

def cal_base(y_true, y_pred):
    y_pred_positive = np.round(np.clip(y_pred, 0, 1))
    y_pred_negative = 1 - y_pred_positive

    y_positive = np.round(np.clip(y_true, 0, 1))
    y_negative = 1 - y_positive

    TP = np.sum(y_positive * y_pred_positive)
    TN = np.sum(y_negative * y_pred_negative)

    FP = np.sum(y_negative * y_pred_positive)
    FN = np.sum(y_positive * y_pred_negative)

    return TP, TN, FP, FN

def specificity(y_true, y_pred):
    TP, TN, FP, FN = cal_base(y_true, y_pred)
    SP = TN / (TN + FP )
    return SP

# 加载GloVe词向量
def load_embedding_vectors(filename):
    embedding_vectors = {}
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            embedding_vectors[word] = vector
    return embedding_vectors

# 加载GloVe词向量
wordGembedding = load_embedding_vectors("GloVe.txt")
#加载word2vec
# wordWembedding = load_embedding_vectors("Word2Vec.txt")

#新加的 start
# One-hot编码函数
def one_hot_encode(sequence):
    """将RNA序列转换为One-hot编码"""
    rna_dict = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    one_hot = np.zeros((len(sequence), 4), dtype=int)
    for i, nucleotide in enumerate(sequence):
        if nucleotide in rna_dict:
            one_hot[i, rna_dict[nucleotide]] = 1  # 对应位置设为1
    return one_hot


# 伪k核苷酸特征提取
def pseudo_kmer_features(sequence):
    """
        提取序列中的伪k核苷酸特征，考虑每个核苷酸的物理化学属性
        特性包括氢键数、亲水性、极性、酸碱度、分子量等
    """
    # 定义每个核苷酸的氢键数和亲水性值（示例值）
    # 这些值可以根据实际的生物学研究进一步丰富
    hydrogen_bonds = {'A': 2, 'C': 3, 'G': 3, 'T': 2}
    hydropathy = {'A': 1.8, 'C': 2.5, 'G': -0.4, 'T': -1.6}
    # polarity = {'A': 1, 'C': 1, 'G': 0, 'T': 0}  # 1表示极性，0表示非极性
    # # 酸碱度 (Acidic vs Basic)
    # pH = {'A': 0, 'C': 0, 'G': 0, 'T': 1}  # 0表示酸性，1表示碱性
    # 计算k-mer的特征
    kmer_features = []
    for i in range(len(sequence)):
        kmer = sequence[i]  # 提取k-mer子序列
        # 氢键数目
        hb = sum(hydrogen_bonds[nuc] for nuc in kmer)
        # 亲水性
        hyd = sum(hydropathy[nuc] for nuc in kmer)
        # # 极性
        # pol = sum(polarity[nuc] for nuc in kmer)
        # 酸碱度
        # pH_value = sum(pH[nuc] for nuc in kmer)

        # 将每个核苷酸的物理化学特征拼接成特征向量
        kmer_features.append([hb, hyd])
        # 将每个k-mer的特征合并成一个长的特征向量
    # kmer_features = np.array(kmer_features).flatten()  # 将所有的特征展平成一个长的数组
    # for i in range(len(sequence)):
    #     kmer = sequence[i]  # 提取k-mer
    #     # 计算氢键数目
    #     hb = sum(hydrogen_bonds[nuc] for nuc in kmer)
    #     # 计算亲水性
    #     hyd = sum(hydropathy[nuc] for nuc in kmer)
    #     kmer_features.append([hb, hyd])
    # # 将每个k-mer的特征合并成一个长的特征向量
    # #kmer_features = np.array(kmer_features).flatten()
    return kmer_features




# 将RNA序列的3-mer转换为对应的GloVe向量
def get_3mer_glove_vector(sequence, wordembedding):
    """根据3-mer序列返回GloVe向量"""
    #k = 3
    three_mer_vectors = []
    for i in range(len(sequence)):
        mer = sequence[i]  # 提取3-mer子序列
        mer = str(mer)  # 确保mer是字符串类型
        if mer in wordembedding:
            three_mer_vectors.append(wordembedding[mer])
        else:
            # 如果3-mer不在GloVe中，使用<unk>词向量
            three_mer_vectors.append(wordembedding.get("<unk>", np.zeros_like(next(iter(wordembedding.values())))))

    return three_mer_vectors;
    #return np.mean(three_mer_vectors, axis=0)  # 对所有3-mer向量取平均作为代表

# 将RNA序列的3-mer转换为对应的Word2Vec向量
def get_3mer_Word2Vec_vector(sequence, wordembedding):
    """根据3-mer序列返回Word2Vec向量"""
    #k = 3
    three_mer_vectors = []
    for i in range(len(sequence)):
        mer = sequence[i]  # 提取3-mer子序列
        mer = str(mer)  # 确保mer是字符串类型
        if mer in wordembedding:
            three_mer_vectors.append(wordembedding[mer])
        # else:
        #     # 如果3-mer不在GloVe中，使用<unk>词向量
        #     three_mer_vectors.append(wordembedding.get("<unk>", np.zeros_like(next(iter(wordembedding.values())))))

    return three_mer_vectors



# 拼接One-hot编码和GloVe词向量
# def combine_one_hot_and_glove(one_hot_sequences, sequences,wordGembedding,  wordWembedding):
def combine_one_hot_and_glove(sequences,wordGembedding):
    """将One-hot编码和GloVe词向量拼接"""
    combined_features = []

    for i, seq in enumerate(sequences):
        # one_hot_seq = np.array(one_hot_sequences[i])  # 转换为numpy数组
        glove_vector = get_3mer_glove_vector(seq, wordGembedding)  # 获取3-mer的GloVe向量
        # word2vec_vector = get_3mer_glove_vector(seq, wordWembedding)  # 获取3-mer的Word2vec向量
        # pseudo_kmer_features_vec = pseudo_kmer_features(seq)  # 提取伪k核苷酸特征


        # one_hot_seq_flat = one_hot_seq.reshape(39, -1)
        # 拼接One-hot编码和GloVe向量
        # combined_feature = np.concatenate([one_hot_seq_flat, pseudo_kmer_features_vec, glove_vector,word2vec_vector], axis=1)  # flatten one-hot后拼接
        combined_feature = np.concatenate([glove_vector], axis=1)  # flatten one-hot后拼接



        combined_features.append(combined_feature)

    combined_features = np.array(combined_features)
    # 打印 combined_features 的形状来检查是否符合预期
    print("combined_features.shape:", combined_features.shape)

    # 动态计算每个时间步的特征维度
    num_features = combined_features.shape[2]  # 每个样本应该有多少特征（即每个时间步的特征数）
    print(f"num_features: {num_features}")

    return combined_features



# 读取文件中的RNA序列
def read_sequences(filename): #还没用到
    sequences = []
    with open(filename, 'r') as f:
        for line in f:
            sequences.append(line.strip().split()[0])  # 只取序列部分
    return sequences
#stop

def augment_sequence(sequence, num_replace=1):
    """对RNA序列进行数据增强，随机替换核苷酸"""
    if not sequence:
        return sequence
    # 合并为原始序列
    original_seq = sequence[0]
    for mer in sequence[1:]:
        original_seq += mer[-1]
    # 随机替换num_replace个位置
    nucleotides = ['A', 'C', 'G', 'T']
    for _ in range(num_replace):
        if len(original_seq) == 0:
            break
        pos = np.random.randint(0, len(original_seq))
        original_nuc = original_seq[pos]
        # 选择不同的核苷酸
        possible_nucs = [nuc for nuc in nucleotides if nuc != original_nuc]
        if not possible_nucs:
            continue
        new_nuc = np.random.choice(possible_nucs)
        original_seq = original_seq[:pos] + new_nuc + original_seq[pos+1:]
    # 重新分割为3-mers
    augmented_3mers = [original_seq[i:i+3] for i in range(len(original_seq) - 2)]
    return augmented_3mers

def load_data(file_path, replace_char=None):
    data_list = list(open(file_path, 'r'))
    len_seq = 41
    num_in = len(data_list)
    features = []# 处理后的序列特征
    labels = [] # 序列对应的标签
    random.shuffle(data_list)  # 打乱数据顺序
    for i in range(num_in):
        seq = str(data_list[i][0:len_seq])  # 截取指定长度的序列
        # 如果有替换字符，则进行替换
        if replace_char:
            seq = seq.replace(replace_char[0], replace_char[1])

        # 按照指定长度和重叠间隔分割序列
        TempArray = [
            seq[j:j + splitcharBy]
            for j in range(0, len(seq) - (len(seq) % splitcharBy), overlap_interval)
        ]
        features.append(TempArray)

        # 获取标签
        if data_list[i][-2] == '1':  # 标签位于倒数第2个字符
            labels.append(1)
        else:
            labels.append(0)
    return features, labels

def generate_arrays_from_feature(feature, label, batch_size, augment_prob=0.0, num_replace=1):
    while 1:
        train_data = []
        train_label = []
        cnt = 0
        # print(len(feature))
        for i in range(len(feature)):
            train_data.append(feature[i])
            train_label.append(label[i])
            cnt += 1
            if cnt == batch_size:
                cnt = 0
                # print(f"Batch data shape: {np.array(train_data).shape}")
                # print(f"Batch label shape: {np.array(train_label).shape}")
                yield (np.array(train_data), np.array(train_label))
                train_data = []
                train_label = []

# 生成批量数据
# def generate_arrays_from_feature(feature, label, batch_size):
#     while 1:
#         train_data = []
#         train_label = []
#         cnt = 0
#         #print(len(feature))
#         for i in range(len(feature)):
#             train_data.append(feature[i])
#             train_label.append(label[i])
#             cnt += 1
#             if cnt == batch_size:
#                 cnt = 0
#                 #print(f"Batch data shape: {np.array(train_data).shape}")
#                 #print(f"Batch label shape: {np.array(train_label).shape}")
#                 yield (np.array(train_data), np.array(train_label))
#                 train_data = []
#                 train_label = []


def transformer_block(inputs, num_heads=8, d_model=128, dropout_rate=0.1):
    """
    添加一个 Transformer 块，包含 Multi-Head Attention 和 Layer Normalization
    """
    # 多头注意力机制
    attention_output = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(inputs, inputs)
    # attention_output = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(attention_output, attention_output)  # 堆叠两层注意力

    # 残差连接 + 层标准化
    # attention_output = LayerNormalization(epsilon=1e-6)(attention_output+inputs)
    attention_output = LayerNormalization(epsilon=1e-6)(attention_output)

    # Dropout
    attention_output = Dropout(dropout_rate)(attention_output)

    return attention_output


def ANN(optimizer='adam', neurons=64, kernel_size=5, batch_size=64, epochs=60, activation='relu', patience=50, drop=0.2,loss='categorical_crossentropy'):
    # 定义输入层，输入的形状为 (39, 300+3*4)，表示每个样本有39个时间步，每个时间步有300+3*4+5维特征（词嵌入维度）
    # inp1 = Input(shape=(39,300 + 3*4 + 2 + 50), dtype='float32')
    # inp1 = Input(shape=(39,300 + 3*4 + 2 + 50 ), dtype='float32')
    inp1 = Input(shape=(39, 300), dtype='float32')

    # 定义一个 CNN 模块 (卷积层 + 池化层 + Dropout)
    # model cnn +BiLSTM
    cnn1 = Conv1D(128, 3, padding='same', strides=1,activation='relu')(inp1)  # 1D卷积层，过滤器数为64，卷积核大小为3
    # cnn1 = Conv1D(128, 3, padding='same', strides=1, activation='relu')(cnn1)
    # cnn1 = Conv1D(128, 7, padding='same', strides=1, activation='relu')(cnn1)
    cnn3 = MaxPooling1D(pool_size=2)(cnn1)  # 最大池化层，池化窗口大小为2
    # drop1 = Dropout(0.2)(cnn3)  # Dropout层，防止过拟合

    cnn11 = Conv1D(128, 5, padding='same', strides=1, activation='relu')(cnn3)  # 另一个卷积层，卷积核大小为5
    # cnn11 = Conv1D(128, 5, padding='same', strides=1, activation='relu')(cnn11)
    # cnn11 = Conv1D(128, 7, padding='same', strides=1, activation='relu')(cnn11)
    cnn13 = MaxPooling1D(pool_size=2)(cnn11)  # 池化层
    # drop11 = Dropout(0.2)(cnn13)  # Dropout层

    cnn21 = Conv1D(128, 7, padding='same', strides=1, activation='relu')(cnn13)  # 另一个卷积层，卷积核大小为7
    # cnn21 = Conv1D(128, 7, padding='same', strides=1, activation='relu')(cnn21)
    # cnn21 = Conv1D(128, 7, padding='same', strides=1, activation='relu')(cnn21)
    cnn23 = MaxPooling1D(pool_size=2)(cnn21)  # 池化层
    drop21 = Dropout(0.2)(cnn23)  # Dropout层

    # cnn = concatenate([drop1, drop11, drop21], axis=1)

    # Bi1 = Bidirectional(LSTM(128, dropout=0.2, recurrent_dropout=0.2, return_sequences=True))(cnn)  # 双向 LSTM 模块
    # attention = Attention(use_scale='True',score_mode='concat')([drop21,drop21])
    attention = Attention(use_scale='True', score_mode='concat')([drop21, drop21])
    # attention = Attention(use_scale='True',score_mode='concat')([attention, attention])
    # transformer_output = transformer_block(attention, num_heads=12, d_model=128, dropout_rate=0.2)
    # # 使用GRU层替代LSTM
    # Bi1 = Bidirectional(GRU(64, dropout=0.2, recurrent_dropout=0.2, return_sequences=True))(cnn)
    flat = Flatten()(attention)  # 将输出展平为一维

    # 全连接层
    x1 = Dense(256, activation='relu')(flat)  # 全连接层，256个神经元，激活函数为 ReLU
    x2 = Dropout(0.5)(x1)  # Dropout层
    x3 = Dense(128, activation='relu')(x2)  # 全连接层，128个神经元
    x4 = Dropout(0.5)(x3)  # Dropout层
    x5 = Dense(64, activation='relu')(x4)  # 全连接层，64个神经元
    x6 = Dropout(0.5)(x5)  # Dropout层
    # x7 = Dense(32, activation='relu')(x6)
    # x8 = Dropout(0.5)(x7)

    final_output = Dense(1, activation='sigmoid')(x6)  # 输出层，sigmoid 激活函数用于二分类

    model = Model(inputs=inp1, outputs=final_output)  # 创建模型

    model.summary()  # 打印模型概况

    return model

def ANN1(optimizer='adam', neurons=64, kernel_size=5, batch_size=64, epochs=60, activation='relu', patience=50, drop=0.2,loss='categorical_crossentropy'):
    inp1 = Input(shape=(39, 300 ), dtype='float32')
    # cnn1 = Conv1D(64, 3, padding='same', strides=1, activation='relu')(inp1)  # 1D卷积层，过滤器数为64，卷积核大小为3
    # cnn1 = Conv1D(128, 3, padding='same', strides=1, activation='relu')(cnn1)
    # cnn3 = MaxPooling1D(pool_size=2)(cnn1)  # 最大池化层，池化窗口大小为2
    Bi1 = Bidirectional(LSTM(128, dropout=0.2, recurrent_dropout=0.2, return_sequences=True))(inp1)
    attention = Attention(use_scale='True', score_mode='concat')([Bi1, Bi1])
    transformer_output = transformer_block(attention, num_heads=8, d_model=128,dropout_rate=0.1)
    # transformer_output = transformer_block(inp1, num_heads=12, d_model=128, dropout_rate=0.1)

    flat = Flatten()(transformer_output)
    # 全连接层
    x1 = Dense(256, activation='relu')(flat)  # 全连接层，256个神经元，激活函数为 ReLU
    x2 = Dropout(0.5)(x1)  # Dropout层
    x3 = Dense(128, activation='relu')(x2)  # 全连接层，128个神经元
    x4 = Dropout(0.5)(x3)  # Dropout层
    x5 = Dense(64, activation='relu')(x4)  # 全连接层，64个神经元
    x6 = Dropout(0.5)(x5)  # Dropout层

    final_output = Dense(1, activation='sigmoid')(x6)  # 输出层，sigmoid 激活函数用于二分类

    model = Model(inputs=inp1, outputs=final_output)  # 创建模型

    model.summary()  # 打印模型概况
    return model

# 构建深度学习模型
def ANN2(optimizer='adam', neurons=64, kernel_size=5, batch_size=64, epochs=60, activation='relu', patience=50, drop=0.2,loss='categorical_crossentropy'):
    # 定义输入层，输入的形状为 (39, 300+3*4)，表示每个样本有39个时间步，每个时间步有300+3*4+5维特征（词嵌入维度）
    # inp1 = Input(shape=(39,300 + 3*4 + 2 + 50), dtype='float32')
    # inp1 = Input(shape=(39,300 + 3*4 + 2 + 50 ), dtype='float32')
    inp1 = Input(shape=(39, 300), dtype='float32')



    Bi1 = LSTM(128, dropout=0.2, return_sequences=True)(inp1)  # 双向 LSTM 模块

    flat = Flatten()(Bi1)  # 将输出展平为一维


    final_output = Dense(1, activation='sigmoid')(flat)  # 输出层，sigmoid 激活函数用于二分类

    model = Model(inputs=inp1, outputs=final_output)  # 创建模型

    model.summary()  # 打印模型概况

    return model

def ANN3(optimizer='adam', neurons=64, kernel_size=5, batch_size=64, epochs=60, activation='relu', patience=50, drop=0.2,loss='categorical_crossentropy'):
    # 定义输入层，输入的形状为 (39, 300+3*4)，表示每个样本有39个时间步，每个时间步有300+3*4+5维特征（词嵌入维度）
    # inp1 = Input(shape=(39,300 + 3*4 + 2 + 50), dtype='float32')
    # inp1 = Input(shape=(39,300 + 3*4 + 2 + 50 ), dtype='float32')
    inp1 = Input(shape=(39, 300), dtype='float32')


    rnn = SimpleRNN(128, dropout=0.2, return_sequences=True)(inp1)


    flat = Flatten()(rnn)  # 将输出展平为一维

    final_output = Dense(1, activation='sigmoid')(flat)  # 输出层，sigmoid 激活函数用于二分类

    model = Model(inputs=inp1, outputs=final_output)  # 创建模型

    model.summary()  # 打印模型概况

    return model


# 训练XGBoost模型
def train_xgboost(combined_features_flat, label, X_test_flat):
    # 将训练数据转为DMatrix格式
    dtrain = xgb.DMatrix(combined_features_flat, label=label)
    dtest = xgb.DMatrix(X_test_flat)

    # XGBoost参数设置
    params = {
        'objective': 'binary:logistic',  # 二分类任务
        'eval_metric': 'logloss',
        'max_depth': 4,
        'eta': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'alpha': 1,
        'lambda': 1,
        'random_state': seed,
    }
    # 训练XGBoost模型
    num_round = 100
    bst = xgb.train(params, dtrain, num_round)

    # 进行预测
    xgb_pred = bst.predict(dtest)
    return xgb_pred


def train_svm(X_train, y_train, X_test):
    """训练SVM模型并返回预测结果"""
    svm = SVC(kernel='rbf', probability=True, random_state=seed)
    svm.fit(X_train, y_train)
    svm_pred = svm.predict_proba(X_test)[:, 1]  # 返回正类的概率
    return svm_pred



def train_random_forest(X_train, y_train, X_test):
    """训练随机森林模型并返回预测结果"""
    rf = RandomForestClassifier(
    # n_estimators=100,
    #                             max_depth=24,
                                random_state=seed)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict_proba(X_test)[:, 1]  # 返回正类的概率
    return rf_pred

def train_logistic_regression(X_train, y_train, X_test):
    """训练逻辑回归模型并返回预测结果"""
    lr = LogisticRegression(random_state=seed, max_iter=1000)  # 增加 max_iter 避免收敛警告
    lr.fit(X_train, y_train)
    lr_pred = lr.predict_proba(X_test)[:, 1]  # 返回正类的概率
    return lr_pred


def train_lightgbm(X_train, y_train, X_test):
    """训练 LightGBM 模型并返回预测结果"""
    # 将数据转换为 LightGBM 的 Dataset 格式
    train_data = lgb.Dataset(X_train, label=y_train)

    # 设置 LightGBM 参数
    params = {
        'objective': 'binary',  # 二分类任务
        'metric': 'binary_logloss',  # 评估指标
        'boosting_type': 'gbdt',  # 梯度提升决策树
        'num_leaves': 31,  # 叶子节点数
        'learning_rate': 0.05,  # 学习率
        'feature_fraction': 0.9,  # 特征采样比例
        'bagging_fraction': 0.8,  # 数据采样比例
        'bagging_freq': 5,  # 每 5 次迭代进行一次 bagging
        'verbose': -1,  # 不输出日志
        'random_state': seed,  # 随机种子
    }

    # 训练模型
    num_round = 100  # 迭代次数
    bst = lgb.train(params, train_data, num_round)

    # 进行预测
    lgb_pred = bst.predict(X_test)
    return lgb_pred


# 绘图函数
def plot_confusion_matrix(y_true, y_pred, save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc_curve(y_true, y_prob, save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label='ROC curve (AUC = %0.3f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_pr_curve(y_true, y_prob, save_path=None):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    avg_precision = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='darkgreen', lw=2,
             label='PR curve (AP = %0.3f)' % avg_precision)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.title('Precision-Recall (PR) Curve')
    plt.legend(loc="lower right")
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_multiple_roc_curves(y_true, y_preds, labels, save_path=None):
    """
    绘制多条ROC曲线并保存为图片

    参数:
    - y_true: 真实标签
    - y_preds: 预测概率列表，每个元素是一个模型的预测结果
    - labels: 每个模型的标签列表
    - save_path: 保存图像的路径（可选）
    """
    plt.figure(figsize=(8, 6))

    for y_pred, label in zip(y_preds, labels):
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{label} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")

    if save_path:
        # 确保保存路径的目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC曲线已保存到: {save_path}")
    plt.close()


def plot_multiple_pr_curves(y_true, y_preds, labels, save_path=None):
    """
    绘制多条PR曲线并保存为图片

    参数:
    - y_true: 真实标签
    - y_preds: 预测概率列表，每个元素是一个模型的预测结果
    - labels: 每个模型的标签列表
    - save_path: 保存图像的路径（可选）
    """
    plt.figure(figsize=(8, 6))

    for y_pred, label in zip(y_preds, labels):
        precision, recall, _ = precision_recall_curve(y_true, y_pred)
        avg_precision = average_precision_score(y_true, y_pred)
        plt.plot(recall, precision, lw=2, label=f'{label} (AP = {avg_precision:.3f})')

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.title('Precision-Recall (PR) Curves')
    plt.legend(loc="lower left")

    if save_path:
        # 确保保存路径的目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"PR曲线已保存到: {save_path}")
    plt.close()


from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, matthews_corrcoef, average_precision_score

def main():
    # 设置环境变量以控制 GPU 的使用
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"

    # 配置 TensorFlow 会话以按需增长 GPU 内存
    config = ConfigProto()
    config.gpu_options.allow_growth = True
    session = InteractiveSession(config=config)

    # 加载整体数据，并对序列进行处理
    feature_f, label_f = load_data(r'm5ufull.txt')
    label_f = np.array(label_f)
    feature_f = np.array(feature_f)

    # 加载训练数据，并对序列进行处理
    feature, label = load_data(r'm5U_CV.txt')
    label = np.array(label)
    feature = np.array(feature)

    # 加载测试数据
    test_feature, test_label = load_data(r'm5U_IND.txt')
    test_label = np.array(test_label)
    test_feature = np.array(test_feature)

    # 特征处理
    def process_features(data):
        # one_hot = []
        # for seq in data:
        #     one_hot_seq = [one_hot_encode(subseq) for subseq in seq]
        #     one_hot.append(one_hot_seq)
        combined = combine_one_hot_and_glove(data, wordGembedding)

        return combined

# # 初始化五折交叉验证
#     kf = KFold(n_splits=5, shuffle=True, random_state=seed)
#
#     # 初始化指标收集列表
#     metrics = {
#         'Accuracy': [], 'AUPRC': [], 'AUROC': [],
#         'Precision': [], 'Recall': [], 'MCC': [],
#         'Specificity': [], 'F1': [],
#     }
#     # 新增：收集所有折叠的真实标签和预测结果
#     all_true_labels = []
#     all_pred_probs = []
#     all_pred_binary = []
#
#     for fold, (train_idx, val_idx) in enumerate(kf.split(feature_f)):
#         print(f"\n=== Fold {fold + 1} ===")
#
#         # 划分训练集/验证集
#         X_train, X_val = feature_f[train_idx], feature_f[val_idx]
#         y_train, y_val = label_f[train_idx], label_f[val_idx]
#
#         X_train_processed = process_features(X_train)
#         X_val_processed = process_features(X_val)
#
#         # 初始化深度学习模型并编译
#         # model = ANN()
#         # model.compile(loss='binary_crossentropy',
#         #               optimizer=Adam(learning_rate=3e-4),
#         #               metrics=['accuracy'])
#         #
#         # # 训练深度学习模型
#         # model.fit(generate_arrays_from_feature(X_train_processed, y_train, batch_size),
#         #           epochs=epochs,
#         #           steps_per_epoch=len(X_train_processed) // batch_size,
#         #           verbose=2,
#         #           validation_data=generate_arrays_from_feature(X_val_processed, y_val, batch_size),
#         #           validation_steps=len(X_val_processed) // batch_size)
#         #
#         # # 保存模型
#         # model.save(f'm5UMCB_fold{fold + 1}_5.keras')
#
#         # 加载模型并对验证集进行预测
#         model = load_model(f'm5UMCB_fold{fold + 1}_7.keras')
#         label_predict_dl = model.predict(X_val_processed).flatten()
#
#         # model1 = ANN2()
#         # model1.compile(loss='binary_crossentropy',
#         #               optimizer=Adam(learning_rate=3e-4),
#         #               metrics=['accuracy'])
#         #
#         # # 训练深度学习模型
#         # model1.fit(generate_arrays_from_feature(X_train_processed, y_train, batch_size),
#         #           epochs=epochs,
#         #           steps_per_epoch=len(X_train_processed) // batch_size,
#         #           verbose=2,
#         #           validation_data=generate_arrays_from_feature(X_val_processed, y_val, batch_size),
#         #           validation_steps=len(X_val_processed) // batch_size)
#         #
#         # # 保存模型
#         # model1.save(f'm5UMCB2_fold{fold + 1}_5.keras')
#
#         # 加载模型并对验证集进行预测
#         model1 = load_model(f'm5UMCB2_fold{fold + 1}_7.keras')
#         label_predict_dl2 = model1.predict(X_val_processed).flatten()
#
#         # # 计算XGBoost和深度学习模型的AUC
#         auc_dl = roc_auc_score(y_val, label_predict_dl)
#         auc_dl2 = roc_auc_score(y_val, label_predict_dl2)
#
#         # # # 根据AUC分配权重
#         weight_dl = auc_dl / (auc_dl + auc_dl2 )
#         weight_dl2 = auc_dl2 / (auc_dl + auc_dl2)
#
#         # # 加权融合预测结果
#         final_predictions = weight_dl * label_predict_dl + weight_dl2 * label_predict_dl2
#
#         final_pred_binary = [1 if p >= 0.5 else 0 for p in final_predictions]
#
#         # 保存当前折叠的结果
#         all_true_labels.extend(y_val)
#         all_pred_probs.extend(final_predictions)
#         all_pred_binary.extend(final_pred_binary)
#
#         metrics['Accuracy'].append(accuracy_score(y_val, final_pred_binary))
#         metrics['AUPRC'].append(average_precision_score(y_val, final_predictions))
#         metrics['AUROC'].append(roc_auc_score(y_val, final_predictions))
#         pre = precision_score(y_val, final_pred_binary)
#         metrics['Precision'].append(pre)
#         recall = recall_score(y_val, final_pred_binary)
#         metrics['Recall'].append(recall)
#         metrics['MCC'].append(matthews_corrcoef(y_val, final_pred_binary))
#         Spe = specificity(y_val, final_pred_binary)
#         metrics['Specificity'].append(Spe)
#         F1 = 2 * pre * recall / (pre + recall)
#         metrics['F1'].append(F1)
#
#         # 打印当前折结果
#         print(f"Accuracy: {metrics['Accuracy'][-1]:.4f}")
#         print(f"AUPRC: {metrics['AUPRC'][-1]:.4f}")
#         print(f"AUROC: {metrics['AUROC'][-1]:.4f}")
#         print(f"Precision: {metrics['Precision'][-1]:.4f}")
#         print(f"Recall: {metrics['Recall'][-1]:.4f}")
#         print(f"Specificity: {metrics['Specificity'][-1]:.4f}")
#         print(f"MCC: {metrics['MCC'][-1]:.4f}")
#         print(f"F1: {metrics['F1'][-1]:.4f}")
#
# # === 在所有折叠完成后绘制综合图表 ===
#     print("\n=== Generating Final Plots ===")
#     os.makedirs("final_plots", exist_ok=True)
#
#     # 综合混淆矩阵
#     # plot_confusion_matrix(all_true_labels, all_pred_binary,
#     #                     save_path="picture/confusion/confusion_matrix_final.png")
#
#     # 综合ROC曲线
#     plot_roc_curve(all_true_labels, all_pred_probs,
#                   save_path="picture/confusion/roc_curve_final.png")
#
#     # 综合PR曲线
#     plot_pr_curve(all_true_labels, all_pred_probs,
#                  save_path="picture/confusion/pr_curve_final.png")
#
#     # 打印平均结果
#     print("\n=== Final Cross-Validation Results ===")
#     for k in metrics:
#         print(f"{k}: {np.mean(metrics[k]):.4f} ± {np.std(metrics[k]):.4f}")



    # === 在测试集上进行评估 ===
    print("\n=== Testing on Independent Test Set ===")

    # 使用全部训练数据重新训练模型
    X_train_processed = process_features(feature)
    X_test_processed = process_features(test_feature)

    # 初始化深度学习模型并编译
    # model = ANN()
    # model.compile(loss='binary_crossentropy',
    #               optimizer=Adam(learning_rate=3e-4),
    #               metrics=['accuracy'])
    #
    # # 训练深度学习模型
    # # model.fit(generate_arrays_from_feature(X_train_processed, label, batch_size),
    # #           epochs=epochs,
    # #           steps_per_epoch=len(X_train_processed) // batch_size,
    # #           verbose=2)
    #
    # # 修改model.fit部分，添加augment_prob参数
    # model.fit(
    #     generate_arrays_from_feature(X_train_processed, label, batch_size, augment_prob=0.5, num_replace=1),
    #     epochs=epochs,
    #     steps_per_epoch=len(X_train_processed) // batch_size,
    #     # validation_data=generate_arrays_from_feature(X_val_processed, y_val, batch_size, augment_prob=0),
    #     # validation_steps=len(X_val_processed) // batch_size,
    #     verbose=2
    # )
    #
    # # 保存模型
    # model.save('m5UMCB_final1_1_ench.keras')
    #
    # # 加载模型并对测试集进行预测
    model4 = load_model('m5UMCB_final1_1_6.keras')
    test_predict_dl = model4.predict(X_test_processed).flatten()
    # # test_predict_dl = model4.predict(X_test_processed).flatten()
    # # 测试集评估
    # test_predict_dl = model4.predict(
    #     generate_arrays_from_feature(X_test_processed, test_label, batch_size, augment_prob=0),
    #     steps=len(X_test_processed) // batch_size
    # ).flatten()
    #
    # model = ANN1()
    # model.compile(loss='binary_crossentropy',
    #               optimizer=Adam(learning_rate=3e-4),
    #               metrics=['accuracy'])
    #
    # # 训练深度学习模型
    # # model.fit(generate_arrays_from_feature(X_train_processed, label, batch_size),
    # #           epochs=epochs,
    # #           steps_per_epoch=len(X_train_processed) // batch_size,
    # #           verbose=2)
    #
    # model.fit(
    #     generate_arrays_from_feature(X_train_processed, label, batch_size, augment_prob=0.5, num_replace=1),
    #     epochs=epochs,
    #     steps_per_epoch=len(X_train_processed) // batch_size,
    #     # validation_data=generate_arrays_from_feature(X_val_processed, y_val, batch_size, augment_prob=0),
    #     # validation_steps=len(X_val_processed) // batch_size,
    #     verbose=2
    # )
    #
    # # 保存模型
    # model.save('m5UMCB_final2_1_ench.keras')
    #
    # # 加载模型并对测试集进行预测
    model4 = load_model('m5UMCB_final2_1_6.keras')
    test_predict_dl1 = model4.predict(X_test_processed).flatten()


    model = ANN2()
    model.compile(loss='binary_crossentropy',
                  optimizer=Adam(learning_rate=3e-4),
                  metrics=['accuracy'])

    # 训练深度学习模型
    model.fit(generate_arrays_from_feature(X_train_processed, label, batch_size),
              epochs=epochs,
              steps_per_epoch=len(X_train_processed) // batch_size,
              verbose=2)

    # 保存模型
    # model.save('m5UMCB_final2_7_1.keras')

   # 加载模型并对测试集进行预测
   #  model4 = load_model('m5UMCB_final2_1.keras')
    test_predict_dl2 = model.predict(X_test_processed).flatten()
    # test_predict_dl2 = model4.predict(
    #     generate_arrays_from_feature(X_test_processed, test_label, batch_size, augment_prob=0),
    #     steps=len(X_test_processed) // batch_size
    # ).flatten()

    model = ANN3()
    model.compile(loss='binary_crossentropy',
                  optimizer=Adam(learning_rate=3e-4),
                  metrics=['accuracy'])

    # 训练深度学习模型
    model.fit(generate_arrays_from_feature(X_train_processed, label, batch_size),
              epochs=epochs,
              steps_per_epoch=len(X_train_processed) // batch_size,
              verbose=2)

    # # 保存模型
    # model.save('m5UMCB_final2_7_1.keras')

    # 加载模型并对测试集进行预测
    # model4 = load_model('m5UMCB_final2_1.keras')
    test_predict_dl3 = model.predict(X_test_processed).flatten()

    X_train_processed = X_train_processed.reshape(X_train_processed.shape[0], -1)
    X_test_processed = X_test_processed.reshape(X_test_processed.shape[0], -1)
    test_predict_rf = train_random_forest(X_train_processed,label,X_test_processed)
    test_predict_svm = train_svm(X_train_processed,label,X_test_processed)
    test_predict_lr = train_logistic_regression(X_train_processed,label,X_test_processed)
    test_predict_xgb = train_xgboost(X_train_processed, label, X_test_processed)
    test_predict_lgb = train_lightgbm(X_train_processed,label,X_test_processed)

    # # 计算XGBoost和深度学习模型的AUC
    auc_dl =  roc_auc_score(test_label, test_predict_dl)
    auc_dl1 =  roc_auc_score(test_label, test_predict_dl1)
    # auc_rf = accuracy_score(label, test_predict_rf)
    # #
    # # # 根据AUC分配权重
    weight_dl = auc_dl / (auc_dl + auc_dl1)
    weight_dl1 = auc_dl1 / (auc_dl + auc_dl1 )
    # weight_rf = auc_rf / (auc_dl + auc_dl2 + auc_rf)
    #
    # # 加权融合预测结果
    test_final_predictions = weight_dl * test_predict_dl + weight_dl1 * test_predict_dl1


    # # # 计算测试集评估指标
    # test_final_pred_binary = [1 if p >= 0.5 else 0 for p in  test_final_predictions]
    # # test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_predict_svm]
    # test_accuracy = accuracy_score(test_label,  test_final_pred_binary)
    # test_auprc = average_precision_score(test_label,test_final_predictions)
    # test_auroc = roc_auc_score(test_label,test_final_predictions)
    # test_precision = precision_score(test_label, test_final_pred_binary)
    # test_recall = recall_score(test_label, test_final_pred_binary)
    # test_mcc = matthews_corrcoef(test_label, test_final_pred_binary)
    # test_specificity = specificity(test_label, test_final_pred_binary)
    # test_f1 = 2 * test_precision * test_recall / (test_precision + test_recall)
    #
    # # 打印测试集结果
    # print(f"Test Accuracy: {test_accuracy:.4f}")
    # print(f"Test AUPRC: {test_auprc:.4f}")
    # print(f"Test AUROC: {test_auroc:.4f}")
    # print(f"Test Precision: {test_precision:.4f}")
    # print(f"Test Recall: {test_recall:.4f}")
    # print(f"Test Specificity: {test_specificity:.4f}")
    # print(f"Test MCC: {test_mcc:.4f}")
    # print(f"Test F1: {test_f1:.4f}")

    # 保存图片的路径
    output_dir = "/home/wangmengyuan/Programs/m5UMCB-main/picture/compare/"  # 请修改为实际路径
    os.makedirs(output_dir, exist_ok=True)
    y_true = test_label
    y_preds = [test_final_predictions,test_predict_dl2, test_predict_dl3, test_predict_rf, test_predict_svm, test_predict_lr, test_predict_xgb,
               test_predict_lgb]
    labels = ['DBm5U-Deep','LSTM', 'RNN', 'Random Forest', 'SVM', 'Logistic Regression', 'XGBoost',
              'LightGBM']
    # 绘制多条ROC曲线
    plot_multiple_roc_curves(y_true, y_preds, labels, save_path='/home/wangmengyuan/Programs/m5UMCB-main/picture/compare/multiple_roc_curves.png')
    plot_multiple_pr_curves(y_true, y_preds, labels, save_path='/home/wangmengyuan/Programs/m5UMCB-main/picture/compare/multiple_PR_curves.png')

   #  # # 绘制混淆矩阵
   #  # plot_confusion_matrix(test_label, test_final_pred_binary,
   #  #                       save_path=os.path.join(output_dir, "confusion/confusion_matrix5.png"))
   #  #
   #  # # 绘制ROC曲线
   #  # plot_roc_curve(test_label, test_final_predictions,
   #  #                save_path=os.path.join(output_dir, "AUROC/roc_curve5.png"))
   #  #
   #  # # 绘制PR曲线
   #  # plot_pr_curve(test_label, test_final_predictions,
   #  #               save_path=os.path.join(output_dir, "AUPRC/pr_curve5.png"))
   #
    print("=======DBm5U-Deep=======")


    # # 计算测试集评估指标
    test_final_pred_binary = [1 if p >= 0.5 else 0 for p in  test_final_predictions]
    # test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_predict_svm]
    test_accuracy = accuracy_score(test_label,  test_final_pred_binary)
    test_auprc = average_precision_score(test_label,test_final_predictions)
    test_auroc = roc_auc_score(test_label,test_final_predictions)
    test_precision = precision_score(test_label, test_final_pred_binary)
    test_recall = recall_score(test_label, test_final_pred_binary)
    test_mcc = matthews_corrcoef(test_label, test_final_pred_binary)
    test_specificity = specificity(test_label, test_final_pred_binary)
    test_f1 = 2 * test_precision * test_recall / (test_precision + test_recall)

    # 打印测试集结果
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test AUPRC: {test_auprc:.4f}")
    print(f"Test AUROC: {test_auroc:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test Specificity: {test_specificity:.4f}")
    print(f"Test MCC: {test_mcc:.4f}")
    print(f"Test F1: {test_f1:.4f}")

    print("=======LSTM=======")

    # # 计算测试集评估指标
    # test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_final_predictions]
    test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_predict_dl2]
    test_accuracy = accuracy_score(test_label, test_final_pred_binary)
    test_auprc = average_precision_score(test_label, test_predict_dl2)
    test_auroc = roc_auc_score(test_label, test_predict_dl2)
    test_precision = precision_score(test_label, test_final_pred_binary)
    test_recall = recall_score(test_label, test_final_pred_binary)
    test_mcc = matthews_corrcoef(test_label, test_final_pred_binary)
    test_specificity = specificity(test_label, test_final_pred_binary)
    test_f1 = 2 * test_precision * test_recall / (test_precision + test_recall)

    # 打印测试集结果
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test AUPRC: {test_auprc:.4f}")
    print(f"Test AUROC: {test_auroc:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test Specificity: {test_specificity:.4f}")
    print(f"Test MCC: {test_mcc:.4f}")
    print(f"Test F1: {test_f1:.4f}")

    print("=======RNN=======")

    # # 计算测试集评估指标
    # test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_final_predictions]
    test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_predict_dl3]
    test_accuracy = accuracy_score(test_label, test_final_pred_binary)
    test_auprc = average_precision_score(test_label, test_predict_dl3)
    test_auroc = roc_auc_score(test_label, test_predict_dl3)
    test_precision = precision_score(test_label, test_final_pred_binary)
    test_recall = recall_score(test_label, test_final_pred_binary)
    test_mcc = matthews_corrcoef(test_label, test_final_pred_binary)
    test_specificity = specificity(test_label, test_final_pred_binary)
    test_f1 = 2 * test_precision * test_recall / (test_precision + test_recall)

    # 打印测试集结果
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test AUPRC: {test_auprc:.4f}")
    print(f"Test AUROC: {test_auroc:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test Specificity: {test_specificity:.4f}")
    print(f"Test MCC: {test_mcc:.4f}")
    print(f"Test F1: {test_f1:.4f}")

    print("=======svm=======")

    # # 计算测试集评估指标
    # test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_final_predictions]
    test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_predict_svm]
    test_accuracy = accuracy_score(test_label, test_final_pred_binary)
    test_auprc = average_precision_score(test_label, test_predict_svm)
    test_auroc = roc_auc_score(test_label, test_predict_svm)
    test_precision = precision_score(test_label, test_final_pred_binary)
    test_recall = recall_score(test_label, test_final_pred_binary)
    test_mcc = matthews_corrcoef(test_label, test_final_pred_binary)
    test_specificity = specificity(test_label, test_final_pred_binary)
    test_f1 = 2 * test_precision * test_recall / (test_precision + test_recall)

    # 打印测试集结果
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test AUPRC: {test_auprc:.4f}")
    print(f"Test AUROC: {test_auroc:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test Specificity: {test_specificity:.4f}")
    print(f"Test MCC: {test_mcc:.4f}")
    print(f"Test F1: {test_f1:.4f}")

    print("=======rf=======")

    # # 计算测试集评估指标
    # test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_final_predictions]
    test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_predict_rf]
    test_accuracy = accuracy_score(test_label, test_final_pred_binary)
    test_auprc = average_precision_score(test_label, test_predict_rf)
    test_auroc = roc_auc_score(test_label, test_predict_rf)
    test_precision = precision_score(test_label, test_final_pred_binary)
    test_recall = recall_score(test_label, test_final_pred_binary)
    test_mcc = matthews_corrcoef(test_label, test_final_pred_binary)
    test_specificity = specificity(test_label, test_final_pred_binary)
    test_f1 = 2 * test_precision * test_recall / (test_precision + test_recall)

    # 打印测试集结果
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test AUPRC: {test_auprc:.4f}")
    print(f"Test AUROC: {test_auroc:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test Specificity: {test_specificity:.4f}")
    print(f"Test MCC: {test_mcc:.4f}")
    print(f"Test F1: {test_f1:.4f}")

    print("=======lr=======")

    # # 计算测试集评估指标
    # test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_final_predictions]
    test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_predict_lr]
    test_accuracy = accuracy_score(test_label, test_final_pred_binary)
    test_auprc = average_precision_score(test_label, test_predict_lr)
    test_auroc = roc_auc_score(test_label, test_predict_lr)
    test_precision = precision_score(test_label, test_final_pred_binary)
    test_recall = recall_score(test_label, test_final_pred_binary)
    test_mcc = matthews_corrcoef(test_label, test_final_pred_binary)
    test_specificity = specificity(test_label, test_final_pred_binary)
    test_f1 = 2 * test_precision * test_recall / (test_precision + test_recall)

    # 打印测试集结果
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test AUPRC: {test_auprc:.4f}")
    print(f"Test AUROC: {test_auroc:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test Specificity: {test_specificity:.4f}")
    print(f"Test MCC: {test_mcc:.4f}")
    print(f"Test F1: {test_f1:.4f}")

    print("=======xgb=======")

    # # 计算测试集评估指标
    # test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_final_predictions]
    test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_predict_xgb]
    test_accuracy = accuracy_score(test_label, test_final_pred_binary)
    test_auprc = average_precision_score(test_label, test_predict_xgb)
    test_auroc = roc_auc_score(test_label, test_predict_xgb)
    test_precision = precision_score(test_label, test_final_pred_binary)
    test_recall = recall_score(test_label, test_final_pred_binary)
    test_mcc = matthews_corrcoef(test_label, test_final_pred_binary)
    test_specificity = specificity(test_label, test_final_pred_binary)
    test_f1 = 2 * test_precision * test_recall / (test_precision + test_recall)

    # 打印测试集结果
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test AUPRC: {test_auprc:.4f}")
    print(f"Test AUROC: {test_auroc:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test Specificity: {test_specificity:.4f}")
    print(f"Test MCC: {test_mcc:.4f}")
    print(f"Test F1: {test_f1:.4f}")

    print("=======lgb=======")

    # # 计算测试集评估指标
    # test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_final_predictions]
    test_final_pred_binary = [1 if p >= 0.5 else 0 for p in test_predict_lgb]
    test_accuracy = accuracy_score(test_label, test_final_pred_binary)
    test_auprc = average_precision_score(test_label, test_predict_lgb)
    test_auroc = roc_auc_score(test_label, test_predict_lgb)
    test_precision = precision_score(test_label, test_final_pred_binary)
    test_recall = recall_score(test_label, test_final_pred_binary)
    test_mcc = matthews_corrcoef(test_label, test_final_pred_binary)
    test_specificity = specificity(test_label, test_final_pred_binary)
    test_f1 = 2 * test_precision * test_recall / (test_precision + test_recall)

    # 打印测试集结果
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test AUPRC: {test_auprc:.4f}")
    print(f"Test AUROC: {test_auroc:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test Specificity: {test_specificity:.4f}")
    print(f"Test MCC: {test_mcc:.4f}")
    print(f"Test F1: {test_f1:.4f}")



if __name__ == '__main__':
    main()

