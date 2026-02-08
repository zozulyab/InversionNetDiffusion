import lightning as l
from InversionNet import InversionNet
import torch.optim as optim
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR
from utils import save_img


class TrainInversionNetModul(l.LightningModule):
    def __init__(self, pargs):
        super().__init__()
        self.pargs = pargs
        self.lr = self.pargs.lr
        self.gamma = self.pargs.gamma
        self.scheduler_epoch = self.pargs.scheduler_epoch

        self.model = InversionNet()
        self.loss_func = nn.MSELoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch):
        l1_loss, l2_loss = self._common_step(batch)
        self.log("l1_loss_train", l1_loss, logger=True, on_step=True, on_epoch=True, prog_bar=True)
        self.log("l2_loss_train", l2_loss, logger=True, on_step=True, on_epoch=True, prog_bar=False)

        return l2_loss

    def test_step(self, batch):
        l1_loss, l2_loss = self._common_step(batch)
        self.log("l1_loss_test", l1_loss, logger=True, on_step=True, on_epoch=True, prog_bar=False)
        self.log("l2_loss_test", l2_loss, logger=True, on_step=True, on_epoch=True, prog_bar=False)

        return l2_loss

    def predict_step(self, batch):
        x, y = batch
        y_pred = self(x)
        return y_pred, y

    def _common_step(self, batch):
        x, y = batch
        self.last_x = x.detach()
        self.last_y = y.detach()
        y_pred = self.forward(x)
        l1_loss = nn.functional.l1_loss(y_pred, y)
        l2_loss = self.loss_func(y_pred, y)
        return l1_loss, l2_loss
    
    def on_train_epoch_end(self):
        x = self.last_x.to(self.device)
        y = self.last_y.to(self.device)
        
        self.eval()
        y_pred = self(x)
        image = save_img(y, 
                     y_pred,
                    )
                    
        self.logger.experiment.log_image(
            run_id=self.logger.run_id,
            image=image,
            artifact_file=f"velocity_maps/epoch_{self.current_epoch}.png"
        )
        self.train()

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=self.lr)
        scheduler = StepLR(
            optimizer,
            step_size=self.scheduler_epoch,
            gamma=self.gamma,
        )

        return [optimizer], [scheduler]
