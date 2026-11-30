import torch
import torch.nn.functional as F

def calc_accuracy(model, data_loader, device, num_batches=None):
    model.eval()
    correct, total=0,0
    num_batches=len(data_loader) if num_batches is None else min(num_batches, len(data_loader))

    with torch.no_grad():
        for i, (inputs, targets) in enumerate(data_loader):
            if i>=num_batches:
                break

            inputs, targets = inputs.to(device), targets.to(device)

            logits = model(inputs)[:, -1, :]
            preds = torch.argmax(logits, dim=-1)

            correct += (preds == targets).sum().item()
            total += targets.size(0)

    return correct/total if total>0 else 0.0



def calc_loss(model, data_loader, device, num_batches=None):
    model.eval()
    total_loss=0.0
    num_batches=len(data_loader) if num_batches is None else min(num_batches, len(data_loader))

    with torch.no_grad():
        for i, (inputs, targets) in enumerate(data_loader):
            if i>=num_batches:
                break
            
            inputs, targets = inputs.to(device), targets.to(device)

            logits = model(inputs)[:, -1, :]

            loss = F.cross_entropy(logits, targets)
            total_loss += loss.item()

    return total_loss/ num_batches if num_batches > 0 else 0.0

    

        