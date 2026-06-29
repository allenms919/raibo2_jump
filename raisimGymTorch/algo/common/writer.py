from torch.utils.tensorboard import SummaryWriter
import wandb


class WriterWrapper:
    def __init__(self, writer='tensorboard', kwargs=None):
        self.writer = writer
        if self.writer == 'tensorboard':
            self.wrapper = SummaryWriter(**kwargs)
        elif self.writer == 'wandb':
            self.wrapper = wandb
        else:
            raise NotImplementedError

    def log(self, contents, step=None):
        if isinstance(self.wrapper, SummaryWriter):
            for tag, data in contents.items():
                if isinstance(data, dict):
                    self.wrapper.add_scalars(tag, data, global_step=step)
                else:
                    self.wrapper.add_scalar(tag, data, global_step=step)
        else:
            wandb.log(contents, step=step)
