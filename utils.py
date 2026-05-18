import torch

def calculate_accuracy(predictions, labels):

    _, predicted = torch.max(
        predictions,
        1
    )

    correct = (
        predicted == labels
    ).sum().item()

    accuracy = correct / labels.size(0)

    return accuracy