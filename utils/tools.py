import torch


def adjust_learning_rate(optimizer, epoch, args):
    if args.lradj == 'type3':
        lr = args.learning_rate if epoch < 3 else args.learning_rate * (0.8 ** (epoch - 3))
    elif args.lradj == 'type3slow':
        lr = args.learning_rate if epoch < 10 else args.learning_rate * (0.94 ** (epoch - 10))
    elif args.lradj == 'fits':
        lr = args.learning_rate * (0.95 ** (epoch - 1))
    elif args.lradj == 'constant':
        lr = args.learning_rate
    else:
        raise ValueError(f"unknown lradj {args.lradj!r}")
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, patience=7):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None or score >= self.best_score:
            if self.best_score is not None:
                self.counter = 0
            self.best_score = score
            torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
            print('Validation loss decreased to {:.6f}. Saving model ...'.format(val_loss))
        else:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
