import numpy as np
import torch
import wandb
from utils import AverageMeter
from tqdm import tqdm



def train_one_epoch(config,model, train_loader, loss_fn, optimizer, metric, epoch=1,unl_loader=None,method="labeled",lambda_=1.0):
    model.train()
    loss_train = AverageMeter()
    metric.reset()

    with tqdm(train_loader, unit="batch", desc=f'Epoch: {epoch+1}/{config["epochs"]}', bar_format='{desc:<16}{percentage:3.0f}%|{bar:70}{r_bar}') as tqdm_dataloader:
       
        for data in tqdm_dataloader:
            if method in ["labeled","teacher"]:
                inputs, targets, _, _ = data
            elif method in ["labeled_unl"]:
                inputs, targets, _, _ = data
                inputs_unl, targets_unl, _, _ = next(iter(unl_loader))
                inputs_unl, targets_unl = inputs_unl.to(config['device']), targets_unl.to(config['device'])
            elif method in ["ppi_adapt","ppi++"]:
                inputs, targets, _, _, pseudo = data
                inputs_unl, pseudo_unl, _, _ = next(iter(unl_loader))
                pseudo_unl = pseudo_unl.view(-1,1)
                pseudo = pseudo.view(-1,1)
                inputs_unl, pseudo_unl,pseudo = inputs_unl.to(config['device']), pseudo_unl.to(config['device']),pseudo.to(config['device'])
            inputs, targets = inputs.to(config['device']), targets.to(config['device'])
            outputs = model(inputs)
            if method in ["labeled","teacher"]:
                loss = loss_fn(outputs, targets)
            elif method in ["labeled_unl"]:
                outputs_unl = model(inputs_unl)
                loss = loss_fn(outputs, targets) + loss_fn(outputs_unl, targets_unl)
            elif method in ['ppi++']:
                outputs_unl = model(inputs_unl)
                loss = loss_fn(outputs, targets) + lambda_*(loss_fn(outputs_unl, pseudo_unl) - loss_fn(outputs, pseudo))               
            else:
                raise ValueError(f"Unknown method: {method}")
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            loss_train.update(loss.item(), n=len(targets))
            metric.update(outputs, targets)

            tqdm_dataloader.set_postfix(loss=loss_train.avg, metric=metric.compute().item())
        
        del outputs
        torch.cuda.empty_cache()
        return model, loss_train.avg, metric.compute().item()


def validation(config,model, valid_loader, loss_fn, metric,r2_metric=None):
    model.eval()
    loss_valid = AverageMeter()

    metric.reset()

    with tqdm(valid_loader, unit="batch", desc=f'Evaluating... ', 
              bar_format='{desc:<16}{percentage:3.0f}%|{bar:70}{r_bar}') as tqdm_dataloader:

        with torch.no_grad():
            for i, (inputs, targets, _, _) in enumerate(tqdm_dataloader):
                inputs, targets = inputs.to(config['device']), targets.to(config['device'])

                outputs = model(inputs)

                loss = loss_fn(outputs, targets)
                loss_valid.update(loss.item(), n=len(targets))
                metric.update(outputs, targets)
                if r2_metric is not None:
                    r2_metric.update(outputs, targets)
                
    del outputs
    if r2_metric is not None:
        r2_res = r2_metric.compute().item()
    else:
        r2_res = None
    torch.cuda.empty_cache()
    return loss_valid.avg, metric.compute().item(),r2_res



def train_model_adapt(config,model, train_loader, unl_loader, criterion, optimizer, device, num_epochs=10, scheduler=None, name="ppi_adapt", test_loader=None, lambda_lr=0.0001, lambda_init=1.0,metric=None):
    def compute_grad(model,criterion, x, y):
        model.zero_grad()
        output = model(x).squeeze()
        loss = criterion(output, y)
        loss.backward()
        return torch.cat([p.grad.view(-1) for p in model.parameters() if p.requires_grad]), loss.item()

    def set_grad(model, grad):
        offset = 0
        for param in model.parameters():
            if param.requires_grad:
                layer_dim = param.numel()
                param.grad = grad[offset:offset + layer_dim].detach().clone().view(param.size())
                offset += layer_dim
    model.to(device)
    pp_weight = torch.nn.Parameter(torch.tensor(lambda_init))
    pp_weight_optimizer = torch.optim.SGD([pp_weight], lr=lambda_lr)
    A = 1e-9
    pp_weight_list = []

    train_losses = []
    for epoch in range(num_epochs):
        running_loss = 0.0
        model.train()
        with tqdm(train_loader, unit="batch", desc=f'Epoch: {epoch+1}/{config["epochs"]}', bar_format='{desc:<16}{percentage:3.0f}%|{bar:70}{r_bar}') as tqdm_dataloader:
        
            for data in tqdm_dataloader:
                inputs, targets, _, _,pseudo = data
                inputs, targets, pseudo = inputs.to(device), targets.to(device), pseudo.to(device)
                targets = targets.view(-1)
                inputs_unl, targets_unl, _, _ = next(iter(unl_loader)) 
                inputs_unl, targets_unl = inputs_unl.to(device), targets_unl.to(device)  
                g_labeled, loss_labeled = compute_grad(model,criterion, inputs, targets)
                g_unlabeled, loss_unlabeled = compute_grad(model,criterion,inputs_unl, targets_unl)
                g_pseudo_labeled, loss_pseudo_labeled = compute_grad(model,criterion,inputs, pseudo)

                epoch_loss = loss_labeled + pp_weight.detach().clone() * (loss_unlabeled - loss_pseudo_labeled)
                g_correction = g_unlabeled - g_pseudo_labeled
                # Construct prediction-powered gradient estimate
                g_pp = g_labeled + pp_weight * g_correction
                # Set gradient of model
                set_grad(model,g_pp)
                # Update model using pp gradient
                optimizer.step()
                pp_weight_loss = torch.sum(g_pp ** 2)
                pp_weight_loss.backward()
                pp_weight_optimizer.step()
                pp_weight_optimizer.zero_grad()
                pp_weight_list.append(pp_weight.item())
                with torch.no_grad():
                    pp_weight.clamp_(0, 1)  # Clamp the parameter in-place to [0, 1]
                pp_weight_list.append(pp_weight.item())
                running_loss += epoch_loss
        train_losses.append(running_loss / len(train_loader))
        wandb.log({f'train_loss':(running_loss / len(train_loader)),f"Epoch":epoch,
                   f"loss_labeled": loss_labeled,
                    f"loss_unlabeled": loss_unlabeled,f"loss_pseudo_labeled": loss_pseudo_labeled,f"pp_weight":pp_weight.item()})
        
        if test_loader is not None:
            loss_valid, metric_valid,_ = validation(config,model,test_loader,criterion,metric)
            wandb.log({f'validation_loss': loss_valid,'validation_metric':metric_valid})
        if scheduler is not None:
            scheduler.step(running_loss)
    return model, np.average(train_losses), metric.compute().item()