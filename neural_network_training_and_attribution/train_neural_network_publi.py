print('Running imports...')
import os
import os
os.environ["MKL_THREADING_LAYER"] = "GNU"
import torch # lon

from lightning.pytorch import seed_everything, loggers
import wandb
from lightning import Trainer
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
import torch.nn as nn
from ml_module_rain_minimal.models.neuralnetworks import CNN_MLP
from ml_module_rain_minimal.data.datamodule import MyDataLoader
from ml_module_rain_minimal.models.lightning import ExtremeRainPredictor
from ml_module_rain_minimal.models.callbacks import get_checkpoint_callback, BestF1Callback

def main():
    torch.set_float32_matmul_precision('medium')
    seed_everything(42, workers=True)
    
    dataloader = MyDataLoader(batch_size=512)
    dataloader.print_infos()
    NN = CNN_MLP()

    wandb_logger = loggers.WandbLogger(project="WCD_GuillaumeCastel_2026", 
                                        save_dir="/Data/gfi/users/rogui7909/wanbd_logs/",
                                        dir="/Data/gfi/users/rogui7909/wanbd_logs/wandb",
                                        )
    wandb_logger.experiment # Initialize wandb
    
    callbacks = [EarlyStopping(monitor="val/loss", mode="min", patience=5), 
                    get_checkpoint_callback(wandb_logger),
                    ]    
    
    accelerator = 'gpu' if torch.cuda.is_available() else 'cpu'
    
    trainer = Trainer(limit_train_batches=1.0, 
                      max_epochs=100, 
                      logger=wandb_logger, 
                      log_every_n_steps=1, default_root_dir="/Data/gfi/users/rogui7909/lightning_checkpoint/",
                      callbacks=callbacks, deterministic=False,
                      accelerator=accelerator, devices=1)
    loss = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 19.0]))  # Adjust weights for class imbalance
    lightning_model = ExtremeRainPredictor(
                            NN, 
                            learning_rate= 0.0001, 
                            lr_scheduler = 'step',
                            loss_fn = loss,
                            )
    trainer.fit(lightning_model,dataloader.train_loader, dataloader.val_loader)
    lightning_model.eval()
    lightning_model.model.eval()
    with torch.no_grad():
        trainer.test(lightning_model, dataloaders=dataloader.val_loader)
    wandb.finish()


if __name__ == "__main__":
    main()

