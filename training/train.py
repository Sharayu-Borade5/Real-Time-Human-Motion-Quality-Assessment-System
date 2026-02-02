def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0
    for seq, score in loader:
        seq, score = seq.to(device), score.to(device)
        pred = model(seq)
        loss = score_loss(pred, score)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)
