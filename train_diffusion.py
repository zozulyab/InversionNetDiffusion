import argparse
import lightning as l
from load_data import SeismicDataModuleL
from pytorch_lightning.loggers import MLFlowLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from pretrain_diffusion import TrainDiffusionModule
import torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("-p", "--path", type=str, default="dataset")
    parser.add_argument("-btrain", "--batch_size_train", type=int, default=32)
    parser.add_argument("-btest", "--batch_size_test", type=int, default=8)
    parser.add_argument("-shtest", "--shuffle_train", type=bool, default=True)
    parser.add_argument("-shtrain", "--shuffle_test", type=bool, default=True)
    parser.add_argument("-shpredict", "--shuffle_predict", type=bool, default=False)
    parser.add_argument("-nid", "--name_ivest4diff", type=str, default="")

    parser.add_argument("-l", "--lr", type=float, default=1e-3)
    parser.add_argument("-nns", "--num_noise_steps", type=int, default=1000)
    parser.add_argument("-bmin", "--beta_min", type=float, default=1e-4)
    parser.add_argument("-bmax", "--beta_max", type=float, default=0.999)
    parser.add_argument("-s", "--sf", type=float, default=0.008)
    parser.add_argument("-is", "--img_save", type=bool, default=True)

    parser.add_argument("-e", "--epochs", type=int, default=50)
    parser.add_argument(
        "-sdr", "--save_dir_logger", type=str, default="ML_flow_server"
    )
    parser.add_argument(
        "-sdc", "--save_dir_checkpoints", type=str, default="checkpoints"
    )
    parser.add_argument("-drd", "--default_root_dir", type=str, default="./")
    parser.add_argument("-es", "--epoch_save", type=int, default=1)
    parser.add_argument("-d", "--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("-pr", "--precision", type=int, choices=[16, 32], default=32)

    parser.add_argument("-rn", "--run_name", type=str, default="2")

    pargs = parser.parse_args()

    model = TrainDiffusionModule(pargs)
    dataset = SeismicDataModuleL(pargs, min_max_value=[torch.tensor(1500.), torch.tensor(4500.), torch.tensor(-1.), torch.tensor(1.)])

    logger = MLFlowLogger(
        save_dir=pargs.save_dir_logger,
        experiment_name="Diffusion",
        run_name=pargs.run_name,
        tags={"batch_size_train": pargs.batch_size_train, 
              "name_ivest4diff": pargs.name_ivest4diff, 
              "lr": pargs.lr, 
              "num_noise_steps":pargs.num_noise_steps, 
              "beta_min": pargs.beta_min,
              "beta_max": pargs.beta_max,
              "s": pargs.sf,
              "device": pargs.device,
              "precision": pargs.precision,
              },
        #         run_id="a8fdba9e71af40409b485972a00790dc"
    )

    checkpoint_cb = ModelCheckpoint(
        dirpath=pargs.save_dir_checkpoints,
        save_top_k=-1,
        save_last=True,
        every_n_epochs=pargs.epoch_save,
    )

    trainer = l.Trainer(
        accelerator=pargs.device,
        precision=pargs.precision,
        max_epochs=pargs.epochs,
        default_root_dir=pargs.default_root_dir,
        callbacks=[checkpoint_cb],
        logger=logger,
        log_every_n_steps=1,
        enable_checkpointing=False,
    )

    trainer.fit(
        model,
        dataset,
        #         ckpt_path="lightning/checkpoints/diffusion/last.ckpt",
    )
    
# mlflow server --backend-store-uri "ML_flow_server" --default-artifact-root 5000
