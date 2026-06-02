import lightning as l
from Diffusion import UNet
import torch.nn as nn
import torch
from tqdm import tqdm
import torch.optim as optim
from utils import save_img
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts


class TrainDiffusionModule(l.LightningModule):
    def __init__(self, pargs):
        super().__init__()
        self.pargs = pargs
        self.lr = self.pargs.lr
        self.model = UNet()
        self.loss_func = nn.MSELoss()

        self.num_noise_steps = self.pargs.num_noise_steps
        self.beta_min = self.pargs.beta_min
        self.beta_max = self.pargs.beta_max
        self.sf = self.pargs.sf
        self.img_save = self.pargs.img_save

    def forward(self, x, y, t):
        return self.model(x, y, t)

    def _f(self, t):
        a = ((t/self.num_noise_steps) + self.sf) / (1 + self.sf) * torch.pi / 2
        if type(t) == int:
            a = torch.tensor(a)
        return torch.cos(a) ** 2

    def _alpha_hat(self, t):
        return self._f(t) / self._f(0)

    def _beta(self, t):
        beta = 1. - self._alpha_hat(t) / self._alpha_hat(t-1)
        return torch.clip(beta, self.beta_min, self.beta_max)
    
    def _alpha(self, t):
        return 1. - self._beta(t)

    def _noise_maps_batch(self, x, t):
        alpha_hat = self._alpha_hat(t)
        mu = torch.sqrt(alpha_hat).view(-1, 1, 1, 1).to(self.device)
        sigma = torch.sqrt(1 - alpha_hat).view(-1, 1, 1, 1).to(self.device)

        standard_normal_noise = torch.randn_like(x)
        noised_maps_batch = mu * x + sigma * standard_normal_noise
        return noised_maps_batch, standard_normal_noise
    
    def _get_timestams_batch(self):
        return torch.randint(low=1, high=self.num_noise_steps+1, size=(self.batch_size,), device=self.device)

    def training_step(self, batch):
        x, y = batch
        real_map = nn.functional.pad(x, [-3, -3, -3, -3]).to(self.device)
        state_map = nn.functional.pad(y, [-3, -3, -3, -3]).to(self.device)
        
        self.batch_size, self.img_size = real_map.shape[0], real_map.shape[2]

        self.last_state_map = state_map.detach()
        self.last_real_map = real_map.detach()

        t = self._get_timestams_batch()
        noised_maps, target_noise = self._noise_maps_batch(real_map, t)
        pred_noise = self(noised_maps, state_map, t)

        loss = self.loss_func(pred_noise, target_noise)
        self.log("loss_train", loss, logger=True, on_step=True, on_epoch=True, prog_bar=True)

        return loss
    
    def _sampling_step(self, last_state_map):
        x = torch.randn(
            (self.batch_size, 1, self.img_size, self.img_size),
            device=self.device,
        )
    
        for t_i in tqdm(range(self.num_noise_steps, 0, -1)):
            t = torch.full((self.batch_size,), t_i, device=self.device, dtype=torch.long)
            with torch.inference_mode():
                pred_noise = self(x, last_state_map, t)

            alpha = self._alpha(t).view(-1, 1, 1, 1)
            alpha_hat = self._alpha_hat(t).view(-1, 1, 1, 1)
            beta = self._beta(t).view(-1, 1, 1, 1)

            x = (1 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1 - alpha_hat)) * pred_noise)

            if t_i > 1:
                x = x + beta.sqrt() * torch.randn_like(x)

        return x

    def on_train_epoch_end(self):
        if self.img_save and self.current_epoch % 2 == 0:
            last_state_map = self.last_state_map.to(self.device)
            last_real_map = self.last_real_map.to(self.device)
            generated_images = self._sampling_step(last_state_map)
            image = save_img(last_real_map, 
                         generated_images,
                         last_state_map
                        )
                        
            self.logger.experiment.log_image(
                run_id=self.logger.run_id,
                image=image,
                artifact_file=f"velocity_maps/epoch_{self.current_epoch}.png"
            )
    
    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=self.lr)
        scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=9_000,
                T_mult=2,
                eta_min=1e-6
                )
        
        return [optimizer], [scheduler]

