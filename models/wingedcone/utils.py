import numpy as np
import pickle
import torch
import random


class DataRecorder():
    def __init__(self, capality=None, flag_save=False, filepath = r'./'):
        self.flag_save = flag_save  # 若为真，则会在database第一次满了和以后每更新一轮的时候进行保存
        self.filepath = filepath    # 数据保存的路径

        self.database = {}          # 数据库
        self.empty_flag = True
        self.full_flag = False
        self.number_data = 0        # 接收到的数据总数，不等于数据库中的数据数量
        self.number_update = 0      # database更新完一轮的次数
        self.capality = capality    # 数据库的容量

    def data_add(self, data_name, data_vector):
        if self.empty_flag == True:
            for name, data in zip(data_name, data_vector):
                self.database[name] = np.array(data).reshape((1, -1))
            self.empty_flag = False
        else:
            if self.full_flag == False:
                for name, data in zip(data_name, data_vector):
                    self.database[name] = np.vstack(( self.database[name], np.array(data).reshape((1, -1)) ))
            else:
                for name, data in zip(data_name, data_vector):
                    self.database[name] = np.vstack(( self.database[name], np.array(data).reshape((1, -1)) ))
                    self.database[name] = self.database[name][1:, :]  # 先进先出

        self.number_data += 1

        flag_updata_finish = False  # database是否更新完一轮
        if not self.capality == None:
            if self.number_data >= self.capality:
                self.full_flag = True

            if np.abs(self.number_data % self.capality) < 1e-2 and self.number_data > 0:
                flag_updata_finish = True
                self.number_update += 1

            if flag_updata_finish and self.flag_save:
                # 保存当前的database
                filename = self.filepath + str(self.number_update) + '.txt'
                self.dictionary_save(self.database, filename)

        return flag_updata_finish

    def dictionary_save(self, dict, filename):
        # 字典变量保存
        keys_list = list(dict.keys())
        file = open(filename, 'w')  # 写入会覆盖

        for key in keys_list:
            s = key + ' '
            file.write(s)

            data = dict[key].ravel().tolist()
            s = str(data).replace('[', '').replace(']', '')  # 去除[],这两行代码按数据不同，可以选择
            s = s.replace("'", '').replace(',', '') + '\n'  # 去除单引号，逗号，每行末尾追加换行符
            file.write(s)

        file.close()
        print("dictionary save successfully")

    def dictionary_read(self, filename):
        # 字典变量读取
        file = open(filename, 'r')

        dict = {}
        arr = []
        while 1:
            s = file.readline()
            if s == '':
                break
            s = s.splitlines()[0]  # 去掉末尾的换行符
            s = s.split(' ')  # 按空格分割
            index = 0
            for ss in s:
                if index == 0:
                    key = ss
                else:
                    if ss != '':
                        arr.append(float(ss))
                index += 1
            dict[key] = np.array(arr)
            arr = []

        file.close()

        return dict

def save_pickle(data, file_name, flag_show=True):
    # 将data保存成pkl文件
    f = open(file_name, 'wb')
    pickle.dump(data, f)
    f.close()
    if flag_show:
        print(file_name + ' save successfully')

def load_pickle(file_name, flag_show=True):
    # pkl文件读取
    f = open(file_name, 'rb+')
    data = pickle.load(f)
    f.close()
    if flag_show:
        print(file_name + ' load successfully')

    return data

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
