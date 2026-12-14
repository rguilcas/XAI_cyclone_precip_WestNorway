import glob
from ml_module_rain_minimal.data.datamodule import MyDataLoader
from ml_module_rain_minimal.models.neuralnetworks import CNN_MLP
from ml_module_rain_minimal.models.lightning import ExtremeRainPredictor
import torch
import torch.nn as nn




class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, input, target):
        ce = nn.functional.cross_entropy(input, target, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * self.alpha * ce).mean()
    
def load_trained_model(run_id):
    checkpoints_path = '/Data/gfi/users/rogui7909/data/NN_outputs/checkpoints/'
    weights_NN_file = glob.glob(f"{checkpoints_path}/{run_id}-best*")[0]
    state_dict = torch.load(weights_NN_file, weights_only=True)

    dataloader = MyDataLoader()
    dataloader.print_infos()
    NN = CNN_MLP()
    loss = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 19.0]))  # Adjust weights for class imbalance
    # loss = FocalLoss(alpha=0.25, gamma=2.0)  # Use Focal Loss for class imbalance
    lightning_model = ExtremeRainPredictor(NN, 
                            learning_rate=0.0001, 
                            lr_scheduler ='step',
                            loss_fn = loss,)
    lightning_model.load_state_dict(state_dict['state_dict'])
    lightning_model.eval()
    return dataloader, lightning_model

    
    