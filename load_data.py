import os
import torch

import numpy as np
import lightning as l
import torch.utils.data as data
from InversionNet import InversionNet


class SeismicDataModule(data.Dataset):
    def __init__(self, pargs, stage="fit", min_max_value=[]) -> None:
        self.pargs = pargs
        self.path = self.pargs.path
        self.min_max_value = min_max_value
        self.size_data = self.pargs.size_data
        
        self.name_ivest4diff = self.pargs.name_ivest4diff
        self.x_path = os.path.join(self.path, "x_" + stage)
        self.y_path = os.path.join(self.path, "y_" + stage)

        self.x_img_paths = np.array([
            os.path.join(self.x_path, file) for file in os.listdir(self.x_path)
        ])
        self.y_img_paths = np.array([
            os.path.join(self.y_path, file) for file in os.listdir(self.y_path)
        ])
        
        self.x_length = len(self.x_img_paths)
        self.y_length = len(self.y_img_paths)
        
        assert self.x_length == self.y_length
        
        np.random.seed(42)
        len_data = np.random.randint(low=0, high=self.x_length, size=(self.size_data, ))
        
        self.x_img_paths = self.x_img_paths[len_data]
        self.y_img_paths = self.y_img_paths[len_data]
        

        if self.min_max_value:
            self.min_x, self.max_x, self.min_y, self.max_y = min_max_value
        else:
            self.min_x, self.max_x = self._min_max_seach(self.x_img_paths)
            self.min_y, self.max_y = self._min_max_seach(self.y_img_paths)

        if self.name_ivest4diff:
            self.modification_scaler = lambda x: self._inversionnet_model(
                x, self.min_x, self.max_x, self.name_ivest4diff
            )
        else:
            self.modification_scaler = lambda x: self._min_max_scaler(
                x, self.min_x, self.max_x
            )

    def _inversionnet_model(self, x, min_x, max_x):
        x = self._min_max_scaler(x, min_x, max_x)
        model = InversionNet()
        model.eval()
        model_path = os.path.join(self.name_ivest4diff)

        model_weights = torch.load(model_path, map_location="cpu", weights_only=False)

        model.load_state_dict(model_weights["model"])
        x = model(x.unsqueeze(0)).squeeze(0)
        return x

    def _min_max_seach(self, paths):
        min_val = np.inf
        max_val = -np.inf

        for p in paths:
            arr = np.load(p, mmap_mode="r")
            min_val = np.min([min_val, arr.min()])
            max_val = np.max([max_val, arr.max()])
        return torch.tensor([min_val, max_val], dtype=torch.float32)

    def _min_max_scaler(self, x, min_x, max_x):
        x_std = (x - min_x) / (max_x - min_x + 1e-6)
        return x_std * 2 - 1

    def __len__(self) -> int:
        return len(self.x_img_paths)

    def __getitem__(self, item) -> tuple:
        assert self.x_img_paths[item].split("/")[-1] == self.y_img_paths[item].split("/")[-1]
        x = torch.from_numpy(np.load(self.x_img_paths[item]))
        y = torch.from_numpy(np.load(self.y_img_paths[item]))

        x = self.modification_scaler(x)
        y = self._min_max_scaler(y, self.min_y, self.max_y)

        return x, y


class SeismicDataModuleL(l.LightningDataModule):
    def __init__(
        self,
        pargs,
        min_max_value=[],
    ):
        super().__init__()
        self.pargs = pargs
        self.path = self.pargs.path
        self.min_max_value = min_max_value

        self.batch_size_train = self.pargs.batch_size_train
        self.batch_size_test = self.pargs.batch_size_test

        self.shuffle_train = self.pargs.shuffle_train
        self.shuffle_test = self.pargs.shuffle_test
        self.shuffle_predict = self.pargs.shuffle_predict

    def setup(self, stage):
        self.data = SeismicDataModule(
            self.pargs,
            stage=stage,
            min_max_value=self.min_max_value,
        )

    def train_dataloader(self):
        return data.DataLoader(
            self.data,
            batch_size=self.batch_size_train,
            shuffle=self.shuffle_train,
            drop_last=True,
        )

    def test_dataloader(self):
        return data.DataLoader(
            self.data,
            batch_size=self.batch_size_test,
            shuffle=self.shuffle_test,
            drop_last=True,
        )

    def predict_dataloader(self):
        return data.DataLoader(
            self.data,
            batch_size=1,
            shuffle=self.shuffle_predict,
            drop_last=False,
        )
